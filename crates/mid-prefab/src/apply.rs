// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "apply.rs"
// ============================================================================
//! [`PrefabLibrary::apply`]: an instance's changes written into a prefab.

use std::collections::{HashMap, HashSet};

use mid_ecs::{described_handle, ClonePlan, Entity, World};
use mid_reflect::{Reflect, Value};

use crate::capture::unused;
use crate::compose::{added_nodes, adopt, reference, renumber, snapshot, taken_ids};
use crate::instance::{instance_root, Chosen, Item, Scope, Tree, FRESH, PLACEMENT};
use crate::library::PrefabLibrary;
use crate::member::PrefabInstance;
use crate::prefab::{Node, Prefab, PrefabError};
use crate::record::{inside, outside, Record};
use crate::reference::{under, Change, Override, PrefabRef};
use crate::resolve::{addresses, described_index, resolve, Source, Types};

/// Where an instance's changes are written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApplyTo {
    /// The instance's own prefab. A change inside a nested prefab becomes an
    /// override here.
    Own,
    /// The base of that prefab, which is a variant.
    Base,
    /// The prefab nested at this address.
    Nested(String),
}

impl ApplyTo {
    /// `{to: "own"}`, `{to: "base"}` or `{to: "nested", at}`.
    #[must_use]
    pub fn to_value(&self) -> Value {
        let to = |name: &str| ("to", Value::Str(name.to_string()));
        match self {
            ApplyTo::Own => Value::map([to("own")]),
            ApplyTo::Base => Value::map([to("base")]),
            ApplyTo::Nested(at) => Value::map([to("nested"), ("at", Value::Str(at.clone()))]),
        }
    }
}

/// One change to write, with what writing it may need.
struct Write {
    change: Override,
    /// The component as it is now.
    whole: Option<Value>,
    /// For a removed component: whether something still requires it.
    required: bool,
    /// For a removed node: the addresses below it.
    below: Vec<String>,
}

/// The prefab being written, and where it stands in the instance.
struct Target {
    source: Source,
    /// The address of the nested prefab and the id of its root.
    at: Option<(String, String)>,
}

impl Target {
    /// An address of the instance, in the prefab's own terms.
    fn local(&self, address: &str) -> Option<String> {
        match &self.at {
            None => Some(address.to_string()),
            Some((at, root)) => inside(at, root, address),
        }
    }

    /// The reverse of [`Target::local`].
    fn global(&self, address: &str) -> String {
        match &self.at {
            None => address.to_string(),
            Some((at, root)) => outside(at, root, address),
        }
    }
}

/// The addresses of an instance that the prefab being written has nodes for. A
/// handle to anything else cannot be said there.
struct Reach {
    nodes: HashSet<String>,
}

impl Reach {
    fn new(record: &Record, to: &ApplyTo) -> Self {
        let of = |nodes: &[Node]| nodes.iter().map(|n| n.id.clone()).collect();
        let nodes = match to {
            ApplyTo::Own => of(&record.nodes),
            ApplyTo::Base => record
                .base
                .as_ref()
                .map_or_else(HashSet::new, |base| of(&base.nodes)),
            ApplyTo::Nested(at) => record
                .nodes
                .iter()
                .map(|n| n.id.clone())
                .filter(|a| a == at || under(a, at))
                .collect(),
        };
        Reach { nodes }
    }
}

/// An instance read for applying.
struct Prepared {
    root: Entity,
    record: Record,
    tree: Tree,
    chosen: Chosen,
    /// Ids the instance's own prefab uses.
    taken: HashSet<String>,
}

/// Every nested prefab of `record`, by its address in the instance.
fn links<'r>(record: &'r Record, at: Option<&str>, out: &mut Vec<(String, &'r Record)>) {
    for (inner, sub) in &record.links {
        let address = match at {
            Some(at) => format!("{at}/{inner}"),
            None => inner.clone(),
        };
        links(sub, Some(&address), out);
        out.push((address, sub));
    }
}

fn first(address: &str) -> &str {
    address.split('/').next().unwrap_or(address)
}

/// Whether an item can be written into the prefab nested at `at`.
fn fits_nested(at: &str, item: &Item) -> bool {
    let node = item.change.node.as_str();
    if under(node, at) {
        return true;
    }
    // Where the nested prefab stands, and whether it is there at all, belong
    // to the prefab around it.
    node == at
        && match item.change.change.component() {
            Some(component) => !PLACEMENT.contains(&component),
            None => false,
        }
}

impl PrefabLibrary {
    fn prepare(
        &self,
        world: &World,
        types: Types<'_>,
        entity: Entity,
        scope: &Scope,
    ) -> Result<Prepared, PrefabError> {
        let root = instance_root(world, entity).ok_or(PrefabError::NotAnInstance(entity))?;
        let instance = world
            .get::<PrefabInstance>(root)
            .ok_or(PrefabError::NotAnInstance(entity))?;
        let record =
            Record::from_json(&instance.record).map_err(|_| PrefabError::NotAnInstance(entity))?;
        let link = reference(self, &record.source)?;
        let own = self
            .lookup(&link)
            .ok_or_else(|| PrefabError::NoSuchPrefab(link.name.clone()))?;
        let taken = taken_ids(own, self, types)?;
        let tree = Tree::read(world, types.plan, types.registry, root, true, taken.clone())?;
        let chosen = tree.chosen(types, scope)?;
        Ok(Prepared {
            root,
            record,
            tree,
            chosen,
            taken,
        })
    }

    /// The places the changes `scope` chooses can be written, the instance's
    /// own prefab first, then nested ones from the deepest, then the base.
    /// Empty if there is nothing to write. With more than one, a tool asks
    /// which.
    ///
    /// # Errors
    /// As [`PrefabLibrary::apply`].
    pub fn apply_targets(
        &self,
        world: &World,
        entity: Entity,
        scope: &Scope,
    ) -> Result<Vec<ApplyTo>, PrefabError> {
        let registry = world.type_registry().ok_or(PrefabError::NoRegistry)?;
        let plan = ClonePlan::new(registry);
        let types = Types {
            plan: &plan,
            registry,
        };
        let p = self.prepare(world, types, entity, scope)?;
        if p.chosen.items.is_empty() && p.chosen.added.is_empty() {
            return Ok(Vec::new());
        }
        let parents: Vec<&str> = p
            .chosen
            .added
            .iter()
            .filter_map(|&i| p.tree.live.described[i].parent)
            .map(|parent| p.tree.address[parent].as_str())
            .collect();

        let mut out = vec![ApplyTo::Own];
        let mut nested = Vec::new();
        links(&p.record, None, &mut nested);
        nested.sort_by(|a, b| {
            let depth = |s: &str| s.matches('/').count();
            depth(&b.0).cmp(&depth(&a.0)).then_with(|| a.0.cmp(&b.0))
        });
        for (at, _) in nested {
            let changes = p.chosen.items.iter().all(|item| fits_nested(&at, item));
            let added = parents.iter().all(|a| *a == at || under(a, &at));
            if changes && added {
                out.push(ApplyTo::Nested(at));
            }
        }
        if let Some(base) = &p.record.base {
            let has = |a: &str| base.position(a).is_some();
            let changes = p.chosen.items.iter().all(|item| has(&item.change.node));
            if changes && parents.iter().all(|a| has(a)) {
                out.push(ApplyTo::Base);
            }
        }
        Ok(out)
    }

    /// Writes the changes `scope` chooses of the instance `entity` is part of
    /// into the prefab `to` names, and returns how many changes and added
    /// nodes that was. The root's transform and name stay the instance's own.
    ///
    /// Only what was changed on this instance since it was spawned is written,
    /// whatever has happened to the prefab since. Entities added under it
    /// become nodes (a placed prefab stays a link) and part of the instance.
    /// Writing into a nested prefab or the base also takes away the overrides
    /// outside it that would hide the change.
    ///
    /// # Errors
    /// [`PrefabError::NotAnInstance`], [`PrefabError::NoSuchPrefab`],
    /// [`PrefabError::Invalid`] for a target the changes do not fit, or a
    /// result that would not be a valid prefab. Nothing changes then.
    pub fn apply(
        &mut self,
        world: &mut World,
        entity: Entity,
        scope: &Scope,
        to: &ApplyTo,
    ) -> Result<usize, PrefabError> {
        let outcome = {
            let registry = world.type_registry().ok_or(PrefabError::NoRegistry)?;
            let plan = ClonePlan::new(registry);
            let types = Types {
                plan: &plan,
                registry,
            };
            let prepared = self.prepare(world, types, entity, scope)?;
            self.clone().written(prepared, types, to)?
        };
        let Some(done) = outcome else {
            return Ok(0);
        };
        *self = done.library;
        adopt(world, &done.tree, &done.joined, &done.record.source.name);
        world.insert(done.root, PrefabInstance::of(&done.record));
        Ok(done.count)
    }
}

/// What applying comes to, worked out before anything changes.
struct Done {
    library: PrefabLibrary,
    record: Record,
    root: Entity,
    tree: Tree,
    /// Live entities that become members.
    joined: Vec<usize>,
    count: usize,
}

impl PrefabLibrary {
    /// `self` is a copy to change. `None` if there is nothing to write.
    fn written(
        mut self,
        p: Prepared,
        types: Types<'_>,
        to: &ApplyTo,
    ) -> Result<Option<Done>, PrefabError> {
        let Prepared {
            root,
            mut record,
            mut tree,
            mut chosen,
            taken,
        } = p;
        if chosen.items.is_empty() && chosen.added.is_empty() {
            return Ok(None);
        }
        let target = target(&record, to)?;
        check_fits(&record, &tree, &chosen, to)?;

        let joined: Vec<usize> = (0..tree.address.len())
            .filter(|&i| !tree.in_top(i))
            .filter(|&i| chosen.added.contains(&tree.topmost_added(i)))
            .collect();

        let link = reference(&self, &target.source)?;
        let mut prefab = self
            .lookup(&link)
            .cloned()
            .ok_or_else(|| PrefabError::NoSuchPrefab(link.name.clone()))?;

        // Added nodes take ids the target does not use.
        let mut used = taken_ids(&prefab, &self, types)?;
        used.extend(taken.iter().cloned());
        let added_ids = rename_added(&mut tree, &joined, &mut used);
        let mut reach = Reach::new(&record, to);
        let local = |address: &str| -> Option<String> {
            if added_ids.contains(first(address)) {
                Some(address.to_string())
            } else if reach.nodes.contains(address) {
                target.local(address)
            } else {
                None
            }
        };

        let writes = writes(&record, &tree, types, std::mem::take(&mut chosen.items))?;
        let writes: Vec<Write> = writes
            .into_iter()
            .map(|write| retarget(write, types, &local))
            .collect::<Result<_, _>>()?;
        let (mut nodes, mut overrides) = added_nodes(&tree, types, &self, &joined)?;
        for node in &mut nodes {
            if let Some(parent) = &mut node.parent {
                *parent = local(parent).ok_or_else(|| {
                    PrefabError::Invalid(format!("`{parent}` is not in that prefab"))
                })?;
            }
            for (name, value) in &mut node.components {
                if let Some(value) = value {
                    translate(types, &node.id, name, value, &local)?;
                }
            }
        }
        for change in &mut overrides {
            if let Change::Set {
                component,
                value: Some(value),
            } = &mut change.change
            {
                translate(types, &change.node, component, value, &local)?;
            }
        }
        let count = writes.len() + nodes.len();

        let level = resolve(&prefab, Some(&self), types)?;
        let before: Vec<String> = level.nodes.into_iter().map(|n| n.address).collect();
        let live: Vec<String> = tree
            .address
            .iter()
            .map(|a| local(a).unwrap_or_default())
            .collect();
        for write in &writes {
            put(&mut prefab, write);
        }
        prefab.nodes.extend(nodes);
        prefab.overrides.extend(overrides);
        // With the last nested prefab removed there is nothing to override.
        if !prefab.is_linked() {
            prefab.overrides.clear();
        }
        renumber(&mut prefab, &before, &live, &self, types)?;

        // Outer overrides that would hide what was just written.
        match to {
            ApplyTo::Own => {}
            ApplyTo::Nested(at) => {
                let from = reference(&self, &record.source)?;
                let root = target.at.as_ref().map_or("", |(_, root)| root.as_str());
                self.unmask(&from, at, root, &target.source.name, &writes)?;
            }
            ApplyTo::Base => {
                let link = reference(&self, &record.source)?;
                if let Some(mut own) = self.lookup(&link).cloned() {
                    for write in &writes {
                        clear(&mut own, &write.change.node, &write.change.change);
                    }
                    self.insert(own)?;
                }
            }
        }
        self.insert(prefab)?;

        // The instance now holds this much of its prefab.
        for &i in &joined {
            tree.address[i] = target.global(&tree.address[i]);
            reach.nodes.insert(tree.address[i].clone());
        }
        let now = snapshot(&tree, types)?;
        let mut updates = Vec::new();
        for write in &writes {
            updates.push(Update {
                address: target.global(&write.change.node),
                component: write.change.change.component().map(str::to_string),
                switch: matches!(write.change.change, Change::Switch { .. }),
            });
        }
        let appended: Vec<Node> = joined.iter().map(|&i| now[i].clone()).collect();
        let patch = Patch {
            types,
            now: &now,
            live: &tree.address,
            reach: &reach,
            updates: &updates,
            appended: &appended,
        };
        patch.apply(&mut record, &Ok)?;
        match to {
            ApplyTo::Own => {}
            ApplyTo::Nested(at) => patch.chain(&mut record, at)?,
            ApplyTo::Base => {
                if let Some(base) = record.base.as_mut() {
                    patch.apply(base, &Ok)?;
                }
            }
        }
        if *to == ApplyTo::Own {
            for slot in &tree.slots {
                if slot.id.is_some() && joined.contains(&slot.root) {
                    let at = tree.address[slot.root].clone();
                    record.links.push((at, slot.record.clone()));
                }
            }
        }
        Ok(Some(Done {
            library: self,
            record,
            root,
            tree,
            joined,
            count,
        }))
    }

    /// Takes away, in `from` and the prefabs between it and the one at `at`,
    /// what would override `writes`.
    fn unmask(
        &mut self,
        from: &PrefabRef,
        at: &str,
        root: &str,
        target: &str,
        writes: &[Write],
    ) -> Result<(), PrefabError> {
        let Some(mut prefab) = self.lookup(from).cloned() else {
            return Ok(());
        };
        if prefab.name == target {
            return Ok(());
        }
        for write in writes {
            let address = outside(at, root, &write.change.node);
            clear(&mut prefab, &address, &write.change.change);
        }
        let (head, rest) = match at.split_once('/') {
            Some((head, rest)) => (head, Some(rest)),
            None => (at, None),
        };
        let nested = prefab
            .nodes
            .iter()
            .find(|n| n.id == head)
            .map(|n| n.prefab.clone());
        match (nested, &prefab.base) {
            (Some(Some(next)), _) => {
                if let Some(rest) = rest {
                    self.unmask(&next, rest, root, target, writes)?;
                }
            }
            (_, Some(base)) => self.unmask(&base.clone(), at, root, target, writes)?,
            _ => {}
        }
        self.insert(prefab)?;
        Ok(())
    }
}

fn target(record: &Record, to: &ApplyTo) -> Result<Target, PrefabError> {
    Ok(match to {
        ApplyTo::Own => Target {
            source: record.source.clone(),
            at: None,
        },
        ApplyTo::Base => Target {
            source: record
                .base
                .as_ref()
                .ok_or_else(|| PrefabError::Invalid("the prefab is not a variant".into()))?
                .source
                .clone(),
            at: None,
        },
        ApplyTo::Nested(at) => {
            let link = record.link(at).ok_or_else(|| {
                PrefabError::Invalid(format!("there is no nested prefab at `{at}`"))
            })?;
            Target {
                source: link.source.clone(),
                at: Some((at.clone(), link.root().to_string())),
            }
        }
    })
}

fn check_fits(
    record: &Record,
    tree: &Tree,
    chosen: &Chosen,
    to: &ApplyTo,
) -> Result<(), PrefabError> {
    let parents = || {
        chosen
            .added
            .iter()
            .filter_map(|&i| tree.live.described[i].parent)
            .map(|p| tree.address[p].as_str())
    };
    let fits = match to {
        ApplyTo::Own => true,
        ApplyTo::Nested(at) => {
            chosen.items.iter().all(|item| fits_nested(at, item))
                && parents().all(|a| a == at || under(a, at))
        }
        ApplyTo::Base => record.base.as_ref().is_some_and(|base| {
            let has = |a: &str| base.position(a).is_some();
            chosen.items.iter().all(|item| has(&item.change.node)) && parents().all(has)
        }),
    };
    if fits {
        Ok(())
    } else {
        Err(PrefabError::Invalid(
            "not every chosen change belongs to that prefab".into(),
        ))
    }
}

/// Gives the added entities ids that are not in `used`, and returns the ids
/// they now have.
fn rename_added(tree: &mut Tree, joined: &[usize], used: &mut HashSet<String>) -> HashSet<String> {
    let mut ids = HashSet::new();
    let mut renames = Vec::new();
    let mut next = HashMap::new();
    for &i in joined {
        let address = &tree.address[i];
        if address.contains('/') {
            continue;
        }
        let new = unused(used, &mut next, address.clone());
        ids.insert(new.clone());
        if new != *address {
            renames.push((address.clone(), new));
        }
    }
    for &i in joined {
        let address = &mut tree.address[i];
        let head = first(address).to_string();
        if let Some((_, new)) = renames.iter().find(|(old, _)| *old == head) {
            address.replace_range(..head.len(), new);
        }
    }
    ids
}

/// The chosen items with what writing them may need.
fn writes(
    record: &Record,
    tree: &Tree,
    types: Types<'_>,
    items: Vec<Item>,
) -> Result<Vec<Write>, PrefabError> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let mut write = Write {
            change: item.change,
            whole: None,
            required: false,
            below: Vec::new(),
        };
        match (item.entity, write.change.change.component()) {
            (Some(i), Some(component)) => {
                write.required = tree.live.described[i]
                    .without
                    .iter()
                    .any(|n| n == component);
                write.whole = tree.written(|terms| {
                    tree.live
                        .value(types.plan, i, &write.change.node, component, terms)
                })?;
            }
            _ => {
                let mut gone: HashSet<&str> = HashSet::new();
                if let Some(node) = record.nodes.get(item.node) {
                    gone.insert(&node.id);
                }
                for node in &record.nodes {
                    if node.parent.as_deref().is_some_and(|p| gone.contains(p)) {
                        gone.insert(&node.id);
                        write.below.push(node.id.clone());
                    }
                }
            }
        }
        out.push(write);
    }
    Ok(out)
}

/// Puts the handles of a value into the target's terms.
fn translate(
    types: Types<'_>,
    node: &str,
    component: &str,
    value: &mut Value,
    local: &dyn Fn(&str) -> Option<String>,
) -> Result<(), PrefabError> {
    let at = addresses(|a| {
        Some(match local(a) {
            Some(new) => Value::Str(new),
            None => Entity::dead().to_value(),
        })
    });
    types.rewrite(node, component, value, at, |e| e)
}

/// A write in the target's terms.
fn retarget(
    mut write: Write,
    types: Types<'_>,
    local: &dyn Fn(&str) -> Option<String>,
) -> Result<Write, PrefabError> {
    let outside = |a: &str| PrefabError::Invalid(format!("`{a}` is not in that prefab"));
    let component = write.change.change.component().map(str::to_string);
    let node = local(&write.change.node).ok_or_else(|| outside(&write.change.node))?;
    if let Some(component) = &component {
        if let Some(whole) = &mut write.whole {
            translate(types, &node, component, whole, local)?;
        }
        if let Change::Set {
            value: Some(value), ..
        } = &mut write.change.change
        {
            translate(types, &node, component, value, local)?;
        }
    }
    write.change.node = node;
    write.below = write.below.iter().filter_map(|a| local(a)).collect();
    Ok(write)
}

/// Writes one change into a prefab: into its own node where it has one, else
/// as an override.
fn put(prefab: &mut Prefab, write: &Write) {
    let change = &write.change;
    prefab.overrides.retain(|o| !o.superseded_by(change));
    let own = prefab.nodes.iter().position(|n| n.id == change.node);
    if change.change == Change::RemoveNode {
        let mut gone: HashSet<String> = write.below.iter().cloned().collect();
        gone.insert(change.node.clone());
        let lost = |gone: &HashSet<String>, at: &str| gone.iter().any(|g| at == g || under(at, g));
        // Parents are listed first, so one pass finds every own node below.
        for node in &prefab.nodes {
            if node.parent.as_ref().is_some_and(|p| lost(&gone, p)) {
                gone.insert(node.id.clone());
            }
        }
        prefab.nodes.retain(|n| !gone.contains(&n.id));
        prefab.overrides.retain(|o| !lost(&gone, &o.node));
        if own.is_none() {
            prefab.overrides.push(change.clone());
        }
        return;
    }
    match own {
        Some(at) if takes(&prefab.nodes[at], &change.change) => edit(&mut prefab.nodes[at], write),
        _ => prefab.overrides.push(change.clone()),
    }
}

/// Whether a node can say a change itself. A nested prefab's node can only
/// say what it already does, since the rest is the nested prefab's.
fn takes(node: &Node, change: &Change) -> bool {
    if node.prefab.is_none() {
        return true;
    }
    let listed = |name: &str| node.components.iter().any(|(n, _)| n == name);
    match change {
        Change::Switch {
            component,
            on: true,
        } => node.off.contains(component),
        other => other.component().is_some_and(listed),
    }
}

/// Sets `name` on a node to `value`, in place if it is there.
fn set_component(node: &mut Node, name: &str, value: Option<Value>) {
    match node.components.iter_mut().find(|(n, _)| n == name) {
        Some((_, held)) => *held = value,
        None => node.components.push((name.to_string(), value)),
    }
    node.removed.retain(|n| n != name);
}

fn edit(node: &mut Node, write: &Write) {
    match &write.change.change {
        Change::Field {
            component,
            path,
            value,
        } => {
            let held = node.components.iter_mut().find(|(n, _)| n == component);
            let done = held
                .and_then(|(_, v)| v.as_mut())
                .is_some_and(|v| v.set_path(path, value.clone()).is_ok());
            if !done {
                set_component(node, component, write.whole.clone());
            }
        }
        Change::Set { component, value } => set_component(node, component, value.clone()),
        Change::Remove { component } => {
            node.components.retain(|(n, _)| n != component);
            node.off.retain(|n| n != component);
            if write.required && !node.removed.contains(component) {
                node.removed.push(component.clone());
            }
        }
        Change::Switch { component, on } => {
            node.off.retain(|n| n != component);
            if !on {
                let listed = node.components.iter().any(|(n, _)| n == component);
                if !listed && node.prefab.is_none() {
                    set_component(node, component, write.whole.clone());
                }
                node.off.push(component.clone());
            }
        }
        Change::RemoveNode => {}
    }
}

/// Takes away what `prefab` says about `address` that would hide `change`
/// made further in.
fn clear(prefab: &mut Prefab, address: &str, change: &Change) {
    let component = change.component();
    prefab.overrides.retain_mut(|o| {
        if *change == Change::RemoveNode {
            return o.node != address && !under(&o.node, address);
        }
        if o.node != address || o.change.component() != component {
            return true;
        }
        match (&mut o.change, change) {
            (Change::Field { path, .. }, Change::Field { path: new, .. }) => {
                path != new && !path.starts_with(&format!("{new}."))
            }
            // The rest of the override's value still counts.
            (
                Change::Set {
                    value: Some(held), ..
                },
                Change::Field { path, value, .. },
            ) => held.set_path(path, value.clone()).is_ok(),
            (Change::Switch { .. }, Change::Switch { .. }) => false,
            (Change::Switch { .. }, Change::Remove { .. }) => false,
            (Change::Switch { .. }, _) => true,
            (_, Change::Switch { .. }) => true,
            _ => false,
        }
    });
    let Some(node) = prefab
        .nodes
        .iter_mut()
        .find(|n| n.id == address && n.prefab.is_some())
    else {
        return;
    };
    let Some(component) = component else {
        return;
    };
    match change {
        Change::Field { path, value, .. } => {
            let held = node.components.iter_mut().find(|(n, _)| n == component);
            if let Some((_, Some(held))) = held {
                if held.set_path(path, value.clone()).is_err() {
                    node.components.retain(|(n, _)| n != component);
                }
            }
        }
        Change::Set { .. } => {
            node.components.retain(|(n, _)| n != component);
            node.removed.retain(|n| n != component);
        }
        Change::Remove { .. } => node.components.retain(|(n, _)| n != component),
        Change::Switch { .. } => node.off.retain(|n| n != component),
        Change::RemoveNode => {}
    }
}

/// A component of a node, or a whole node, that has been written.
struct Update {
    address: String,
    /// `None` for a removed node.
    component: Option<String>,
    /// Only the component's on or off state was written.
    switch: bool,
}

/// Brings records up to what was written.
struct Patch<'a> {
    types: Types<'a>,
    /// Every live node as it is now, in the instance's terms.
    now: &'a [Node],
    /// The address of each, which its numbered handles count through.
    live: &'a [String],
    /// What a handle written now may point at.
    reach: &'a Reach,
    updates: &'a [Update],
    /// Nodes that joined the instance.
    appended: &'a [Node],
}

/// Turns an address of the instance into one of a record's.
type Local<'a> = dyn Fn(String) -> Result<String, ()> + 'a;

impl Patch<'_> {
    fn apply(&self, record: &mut Record, local: &Local<'_>) -> Result<(), PrefabError> {
        let before: Vec<String> = record.nodes.iter().map(|n| n.id.clone()).collect();
        for update in self.updates {
            let Ok(address) = local(update.address.clone()) else {
                continue;
            };
            let Some(at) = record.position(&address) else {
                continue;
            };
            let Some(component) = &update.component else {
                let mut gone = HashSet::from([address]);
                for node in &record.nodes {
                    if node.parent.as_ref().is_some_and(|p| gone.contains(p)) {
                        gone.insert(node.id.clone());
                    }
                }
                record.nodes.retain(|n| !gone.contains(&n.id));
                record.links.retain(|(link, _)| !gone.contains(link));
                continue;
            };
            let Some(now) = self.now.iter().find(|n| n.id == update.address) else {
                continue;
            };
            let mut value = now.components.iter().find(|(n, _)| n == component).cloned();
            if let Some((name, Some(value))) = &mut value {
                self.relocate(&address, name, value, local)?;
            }
            let node = &mut record.nodes[at];
            // A switch leaves the value the prefabs hold as it was.
            let held = update.switch && node.components.iter().any(|(n, _)| n == component);
            match value {
                Some((name, value)) if !held => set_component(node, &name, value),
                Some(_) => {}
                None => node.components.retain(|(n, _)| n != component),
            }
            for (list, fresh) in [(&mut node.off, &now.off), (&mut node.removed, &now.removed)] {
                list.retain(|n| n != component);
                if fresh.contains(component) {
                    list.push(component.clone());
                }
            }
        }
        for node in self.appended {
            let (Ok(id), Some(Ok(parent))) =
                (local(node.id.clone()), node.parent.clone().map(local))
            else {
                continue;
            };
            if record.position(&id).is_some() || record.position(&parent).is_none() {
                continue;
            }
            let mut node = node.clone();
            node.id = id;
            node.parent = Some(parent);
            for (name, value) in &mut node.components {
                if let Some(value) = value {
                    self.relocate(&node.id, name, value, local)?;
                }
            }
            record.nodes.push(node);
        }
        self.renumber(record, &before, local)
    }

    fn relocate(
        &self,
        node: &str,
        component: &str,
        value: &mut Value,
        local: &Local<'_>,
    ) -> Result<(), PrefabError> {
        let at = addresses(|a| {
            let there = self.reach.nodes.contains(a);
            Some(match there.then(|| local(a.to_string()).ok()).flatten() {
                Some(new) => Value::Str(new),
                None => Entity::dead().to_value(),
            })
        });
        // A numbered handle is told apart from the record's own until the
        // record has all its nodes.
        let number = |e: Entity| match described_index(e) {
            Some(j) => described_handle(FRESH + j),
            None => e,
        };
        self.types.rewrite(node, component, value, at, number)
    }

    /// Numbered handles count the nodes of the record they are in, which may
    /// just have gained or lost some. `before` is what it held.
    fn renumber(
        &self,
        record: &mut Record,
        before: &[String],
        local: &Local<'_>,
    ) -> Result<(), PrefabError> {
        let new: HashMap<String, usize> = record
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id.clone(), i))
            .collect();
        let number = |e: Entity| {
            let Some(n) = described_index(e) else {
                return e;
            };
            let address = match n.checked_sub(FRESH) {
                None => before.get(n).cloned(),
                Some(j) => self
                    .live
                    .get(j)
                    .filter(|a| self.reach.nodes.contains(*a))
                    .and_then(|a| local(a.clone()).ok()),
            };
            address
                .and_then(|a| new.get(&a))
                .map_or_else(Entity::dead, |&i| described_handle(i))
        };
        for node in &mut record.nodes {
            for (name, value) in &mut node.components {
                if let Some(value) = value {
                    if self.types.maps_itself(name) {
                        self.types.rewrite(&node.id, name, value, |_| {}, number)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Patches the records of the prefabs on the way to the one at `at`.
    fn chain(&self, record: &mut Record, at: &str) -> Result<(), PrefabError> {
        self.chain_from(record, at, &Ok)
    }

    fn chain_from(
        &self,
        record: &mut Record,
        at: &str,
        local: &Local<'_>,
    ) -> Result<(), PrefabError> {
        for (link, sub) in &mut record.links {
            let root = sub.root().to_string();
            let Some(rest) = inside(link, &root, at) else {
                continue;
            };
            let link = link.clone();
            let here = |a: String| {
                let a = local(a)?;
                inside(&link, &root, &a).ok_or(())
            };
            self.apply(sub, &here)?;
            if at != link {
                self.chain_from(sub, &rest, &here)?;
            }
        }
        if let Some(base) = record.base.as_mut() {
            self.chain_from(base, at, local)?;
        }
        Ok(())
    }
}
