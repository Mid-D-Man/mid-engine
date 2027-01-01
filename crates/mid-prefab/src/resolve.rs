// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "resolve.rs"
// ============================================================================
//! A variant or a prefab with nested ones worked out into one flat list of
//! nodes, each known by its address.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::rc::Rc;

use mid_ecs::{
    described_handle, ClonePlan, Entity, EntityMapper, HandleVisitor, ReflectMapEntities,
};
use mid_reflect::{Reflect, ReflectError, TypeRegistry, Value};
use mid_storage::AssetId;

use crate::capture::unused;
use crate::library::PrefabLibrary;
use crate::prefab::{invalid, Node, Prefab, PrefabError};
use crate::reference::{Change, PrefabRef};

/// How many prefabs may sit inside one another.
pub(crate) const MAX_DEPTH: usize = 16;
/// How many nodes a prefab may come to.
pub(crate) const MAX_NODES: usize = 65_536;

/// Something a prefab says that no longer has anything to apply to, because
/// the prefab it takes from has changed. It is skipped, and the prefab goes on
/// saying it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stale {
    /// The address of the node it is about.
    pub node: String,
    /// What could not be done.
    pub what: StaleKind,
}

/// What a [`Stale`] entry could not do.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StaleKind {
    /// An override of a node that is not there.
    NoNode,
    /// A node left out because its parent is not there.
    NoParent(String),
    /// An override of a component the node does not have.
    NoComponent(String),
    /// An override of a field the component does not have.
    NoField {
        /// The component.
        component: String,
        /// The field.
        path: String,
    },
    /// A node of this prefab whose id the base now uses; it was given this one.
    Renamed(String),
    /// A handle that names a node that is not there, left dead.
    NoTarget {
        /// The component holding it.
        component: String,
        /// The address it names.
        target: String,
    },
}

impl Stale {
    /// `{node, message}`.
    #[must_use]
    pub fn to_value(&self) -> Value {
        Value::map([
            ("node", Value::Str(self.node.clone())),
            ("message", Value::Str(self.to_string())),
        ])
    }
}

impl fmt::Display for Stale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let node = &self.node;
        match &self.what {
            StaleKind::NoNode => write!(f, "there is no node `{node}` to change"),
            StaleKind::NoParent(parent) => {
                write!(f, "node `{node}` left out: there is no node `{parent}`")
            }
            StaleKind::NoComponent(component) => {
                write!(f, "node `{node}` has no `{component}` to change")
            }
            StaleKind::NoField { component, path } => {
                write!(f, "node `{node}`: `{component}` has no field `{path}`")
            }
            StaleKind::Renamed(to) => {
                write!(f, "node `{node}` is now `{to}`: the base has a `{node}`")
            }
            StaleKind::NoTarget { component, target } => write!(
                f,
                "node `{node}`: `{component}` names `{target}`, which is not there"
            ),
        }
    }
}

/// One component of a resolved node.
#[derive(Debug, Clone)]
pub(crate) struct Part {
    pub name: String,
    pub value: Option<Value>,
    /// For a value taken from another prefab: the addresses its numbered
    /// handles count through. A type that maps its own handles has numbers
    /// where the others have addresses.
    space: Option<Rc<[String]>>,
}

/// One resolved node.
#[derive(Debug, Clone)]
pub(crate) struct Flat {
    pub address: String,
    pub parent: Option<String>,
    pub components: Vec<Part>,
    pub off: Vec<String>,
    pub removed: Vec<String>,
}

impl Flat {
    pub(crate) fn to_node(&self) -> Node {
        Node {
            id: self.address.clone(),
            parent: self.parent.clone(),
            components: self
                .components
                .iter()
                .map(|p| (p.name.clone(), p.value.clone()))
                .collect(),
            off: self.off.clone(),
            removed: self.removed.clone(),
            prefab: None,
        }
    }

    pub(crate) fn has(&self, component: &str) -> bool {
        self.components.iter().any(|p| p.name == component)
    }
}

/// A prefab taken from the library.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Source {
    pub name: String,
    pub id: Option<AssetId>,
}

impl Source {
    fn of(prefab: &Prefab) -> Self {
        Source {
            name: prefab.name.clone(),
            id: prefab.id,
        }
    }
}

/// A prefab worked out, with what it took from where.
#[derive(Debug, Clone)]
pub(crate) struct Level {
    /// Parents before children; the root first.
    pub nodes: Vec<Flat>,
    pub stale: Vec<Stale>,
    /// The prefabs nested directly here or in the base, by the address of the
    /// node each stands at, with each worked out on its own.
    pub links: Vec<(String, Source, Rc<Level>)>,
    pub base: Option<(Source, Rc<Level>)>,
}

/// What resolving needs to know about component types.
#[derive(Clone, Copy)]
pub(crate) struct Types<'a> {
    pub plan: &'a ClonePlan,
    pub registry: &'a TypeRegistry,
}

/// Works `prefab` out. `library` is where the prefabs it names are.
pub(crate) fn resolve(
    prefab: &Prefab,
    library: Option<&PrefabLibrary>,
    types: Types<'_>,
) -> Result<Level, PrefabError> {
    Resolver {
        library,
        types,
        stack: Vec::new(),
    }
    .level(prefab)
}

/// Rewrites the handle positions of one value.
struct Rewrite<F: FnMut(&mut Value), M: Fn(Entity) -> Entity> {
    /// What to do with the value where a handle sits.
    at: F,
    /// What a numbered handle becomes.
    number: M,
}

impl<F: FnMut(&mut Value), M: Fn(Entity) -> Entity> EntityMapper for Rewrite<F, M> {
    fn map_entity(&mut self, entity: Entity) -> Entity {
        (self.number)(entity)
    }
}

impl<F: FnMut(&mut Value), M: Fn(Entity) -> Entity> HandleVisitor for Rewrite<F, M> {
    fn visit(&mut self, value: &mut Value) -> Result<(), ReflectError> {
        (self.at)(value);
        Ok(())
    }

    fn mapper(&mut self) -> &mut dyn EntityMapper {
        self
    }
}

/// A rewrite of the places where an address is written. `new` gives what
/// belongs there, or `None` to leave it.
pub(crate) fn addresses(mut new: impl FnMut(&str) -> Option<Value>) -> impl FnMut(&mut Value) {
    move |value| {
        if let Value::Str(address) = value {
            if let Some(other) = new(address) {
                *value = other;
            }
        }
    }
}

/// The index a [`described_handle`] stands for.
pub(crate) fn described_index(entity: Entity) -> Option<usize> {
    let index = (entity.as_ffi() & u64::from(u32::MAX)) as usize;
    (described_handle(index) == entity).then_some(index)
}

impl Types<'_> {
    /// Passes the handle positions of `value` through `at` and `number`.
    pub(crate) fn rewrite(
        &self,
        node: &str,
        component: &str,
        value: &mut Value,
        at: impl FnMut(&mut Value),
        number: impl Fn(Entity) -> Entity,
    ) -> Result<(), PrefabError> {
        let mut visitor = Rewrite { at, number };
        self.plan
            .schema()
            .visit_named(component, value, &mut visitor)
            .map_err(|e| PrefabError::BadValue {
                node: node.to_string(),
                component: component.to_string(),
                message: e.to_string(),
            })
    }

    /// `value`, a value of `component`, as the type itself would give it back:
    /// defaults filled, numbers in their own kind. A value the type refuses
    /// comes back as it is.
    pub(crate) fn canonical(&self, component: &str, value: &Value) -> Value {
        // Addresses stand in as numbered handles while the value is built.
        let mut named: Vec<String> = Vec::new();
        let mut plain = value.clone();
        let stand_in = addresses(|a| {
            named.push(a.to_string());
            Some(described_handle(named.len() - 1).to_value())
        });
        if self
            .rewrite("", component, &mut plain, stand_in, |e| e)
            .is_err()
        {
            return value.clone();
        }
        let built = self.registry.construct(component, &plain);
        let Ok(mut out) = built.and_then(|b| self.registry.to_value(component, b.as_ref())) else {
            return value.clone();
        };
        let back = |v: &mut Value| {
            let address = Entity::from_value(v)
                .ok()
                .and_then(described_index)
                .and_then(|i| named.get(i));
            if let Some(address) = address {
                *v = Value::Str(address.clone());
            }
        };
        match self.rewrite("", component, &mut out, back, |e| e) {
            Ok(()) => out,
            Err(_) => value.clone(),
        }
    }

    /// Whether the type holds its handles as numbers it maps itself.
    pub(crate) fn maps_itself(&self, component: &str) -> bool {
        self.registry
            .get(component)
            .is_some_and(|r| r.data::<ReflectMapEntities>().is_some())
    }
}

/// Removes the node at `target` and everything below it, and says which went.
/// `None` if it is not there.
fn remove_subtree(nodes: &mut Vec<Flat>, target: &str) -> Option<HashSet<String>> {
    if !nodes.iter().any(|n| n.address == target) {
        return None;
    }
    let mut gone = HashSet::from([target.to_string()]);
    // Parents come first, so one pass finds every descendant.
    for node in nodes.iter() {
        if node.parent.as_deref().is_some_and(|p| gone.contains(p)) {
            gone.insert(node.address.clone());
        }
    }
    nodes.retain(|n| !gone.contains(&n.address));
    Some(gone)
}

/// Applies one change to the node it names.
pub(crate) fn apply_change(node: &mut Flat, change: &Change) -> Result<(), StaleKind> {
    match change {
        Change::Field {
            component,
            path,
            value,
        } => {
            let part = node
                .components
                .iter_mut()
                .find(|p| p.name == *component)
                .ok_or_else(|| StaleKind::NoComponent(component.clone()))?;
            let missing = || StaleKind::NoField {
                component: component.clone(),
                path: path.clone(),
            };
            let held = part.value.as_mut().ok_or_else(missing)?;
            held.set_path(path, value.clone()).map_err(|_| missing())?;
        }
        Change::Set { component, value } => {
            let part = Part {
                name: component.clone(),
                value: value.clone(),
                space: None,
            };
            match node.components.iter_mut().find(|p| p.name == *component) {
                Some(held) => *held = part,
                None => node.components.push(part),
            }
            node.removed.retain(|n| n != component);
        }
        Change::Remove { component } => {
            node.components.retain(|p| p.name != *component);
            node.off.retain(|n| n != component);
            if !node.removed.contains(component) {
                node.removed.push(component.clone());
            }
        }
        Change::Switch { component, on } => {
            if !node.has(component) {
                return Err(StaleKind::NoComponent(component.clone()));
            }
            node.off.retain(|n| n != component);
            if !on {
                node.off.push(component.clone());
            }
        }
        // Handled over the whole list, not one node.
        Change::RemoveNode => {}
    }
    Ok(())
}

struct Resolver<'a> {
    library: Option<&'a PrefabLibrary>,
    types: Types<'a>,
    /// The prefabs being worked out, outermost first.
    stack: Vec<Source>,
}

/// `address`, with its first part changed if that node was given a new id.
fn renamed(renames: &HashMap<&str, (String, bool)>, address: &str) -> String {
    match address.split_once('/') {
        None => renames
            .get(address)
            .map_or_else(|| address.to_string(), |(new, _)| new.clone()),
        // Only a nested prefab has an inside of its own.
        Some((first, rest)) => match renames.get(first) {
            Some((new, true)) => format!("{new}/{rest}"),
            _ => address.to_string(),
        },
    }
}

impl<'a> Resolver<'a> {
    fn find(&self, wanted: &PrefabRef) -> Result<&'a Prefab, PrefabError> {
        let name = &wanted.name;
        if let Some(found) = self.library.and_then(|library| library.lookup(wanted)) {
            return Ok(found);
        }
        // The name is there but the ID is not: saying "no such prefab" would
        // read as wrong.
        Err(match self.library.and_then(|library| library.get(name)) {
            Some(_) => PrefabError::Invalid(format!(
                "it was built from another `{name}`, which is gone; the `{name}` here now is a different prefab"
            )),
            None => PrefabError::NoSuchPrefab(name.clone()),
        })
    }

    fn level(&mut self, prefab: &Prefab) -> Result<Level, PrefabError> {
        let this = Source::of(prefab);
        let again =
            |other: &Source| other.name == this.name || (this.id.is_some() && other.id == this.id);
        if self.stack.iter().any(again) {
            let path: Vec<&str> = self.stack.iter().map(|s| s.name.as_str()).collect();
            return Err(invalid(format!(
                "`{}` refers to itself, through {}",
                this.name,
                path.join(", ")
            )));
        }
        if self.stack.len() >= MAX_DEPTH {
            return Err(invalid(format!(
                "more than {MAX_DEPTH} prefabs inside one another"
            )));
        }
        self.stack.push(this);
        let out = self.compose(prefab);
        self.stack.pop();
        out
    }

    fn compose(&mut self, prefab: &Prefab) -> Result<Level, PrefabError> {
        let mut out = Level {
            nodes: Vec::new(),
            stale: Vec::new(),
            links: Vec::new(),
            base: None,
        };
        if let Some(wanted) = &prefab.base {
            let target = self.find(wanted)?;
            let level = Rc::new(self.level(target)?);
            let space: Rc<[String]> = level.nodes.iter().map(|n| n.address.clone()).collect();
            out.nodes = level.nodes.clone();
            for part in out.nodes.iter_mut().flat_map(|n| &mut n.components) {
                part.space = Some(Rc::clone(&space));
            }
            out.stale = level.stale.clone();
            out.links = level.links.clone();
            out.base = Some((Source::of(target), level));
        }

        // Removals first, so that a node may take the place of one removed.
        let mut removals: Vec<&str> = prefab
            .overrides
            .iter()
            .filter(|o| o.change == Change::RemoveNode)
            .map(|o| o.node.as_str())
            .collect();
        if let Some(root) = out.nodes.first() {
            if removals.contains(&root.address.as_str()) {
                return Err(invalid("the root cannot be removed"));
            }
        }
        removals.retain(|target| remove_subtree(&mut out.nodes, target).is_none());

        self.add_own(prefab, &mut out)?;

        // Again, for nodes that are inside this prefab's own nested ones.
        let root = out.nodes.first().map(|n| n.address.clone());
        let mut own: HashSet<String> = HashSet::new();
        for node in &prefab.nodes {
            own.insert(node.id.clone());
        }
        for target in removals {
            if root.as_deref() == Some(target) {
                return Err(invalid("the root cannot be removed"));
            }
            match remove_subtree(&mut out.nodes, target) {
                Some(gone) => {
                    for node in &prefab.nodes {
                        if node.id != target && gone.contains(&node.id) {
                            out.stale.push(Stale {
                                node: node.id.clone(),
                                what: StaleKind::NoParent(target.to_string()),
                            });
                        }
                    }
                }
                None => out.stale.push(Stale {
                    node: target.to_string(),
                    what: StaleKind::NoNode,
                }),
            }
        }

        for change in &prefab.overrides {
            if change.change == Change::RemoveNode {
                continue;
            }
            let done = match out.nodes.iter_mut().find(|n| n.address == change.node) {
                Some(node) => apply_change(node, &change.change),
                None => Err(StaleKind::NoNode),
            };
            if let Err(what) = done {
                out.stale.push(Stale {
                    node: change.node.clone(),
                    what,
                });
            }
        }

        if prefab.is_linked() {
            self.settle(&mut out)?;
            let present: HashSet<&str> = out.nodes.iter().map(|n| n.address.as_str()).collect();
            out.links.retain(|(at, ..)| present.contains(at.as_str()));
        }
        Ok(out)
    }

    /// The prefab's own nodes, nested prefabs opened out.
    fn add_own(&mut self, prefab: &Prefab, out: &mut Level) -> Result<(), PrefabError> {
        let mut present: HashSet<String> = out.nodes.iter().map(|n| n.address.clone()).collect();

        // A node added by a variant may find its id taken by the base.
        let mut renames: HashMap<&str, (String, bool)> = HashMap::new();
        let mut reserved = present.clone();
        let mut next = HashMap::new();
        reserved.extend(prefab.nodes.iter().map(|n| n.id.clone()));
        for node in &prefab.nodes {
            if present.contains(&node.id) {
                let new = unused(&mut reserved, &mut next, node.id.clone());
                out.stale.push(Stale {
                    node: node.id.clone(),
                    what: StaleKind::Renamed(new.clone()),
                });
                renames.insert(node.id.as_str(), (new, node.prefab.is_some()));
            }
        }

        for node in &prefab.nodes {
            let address = renamed(&renames, &node.id);
            let parent = node.parent.as_deref().map(|p| renamed(&renames, p));
            if let Some(missing) = parent.as_ref().filter(|p| !present.contains(*p)) {
                out.stale.push(Stale {
                    node: address,
                    what: StaleKind::NoParent(missing.clone()),
                });
                continue;
            }
            // What the node itself says, in this prefab's addresses.
            let mut said = node.clone();
            if !renames.is_empty() {
                for (name, value) in &mut said.components {
                    if let Some(value) = value {
                        let text = addresses(|a| Some(Value::Str(renamed(&renames, a))));
                        self.types.rewrite(&address, name, value, text, |e| e)?;
                    }
                }
            }

            match &node.prefab {
                None => {
                    present.insert(address.clone());
                    out.nodes.push(Flat {
                        address,
                        parent,
                        components: said
                            .components
                            .into_iter()
                            .map(|(name, value)| Part {
                                name,
                                value,
                                space: None,
                            })
                            .collect(),
                        off: said.off,
                        removed: said.removed,
                    });
                }
                Some(wanted) => {
                    let target = self.find(wanted)?;
                    let level = Rc::new(self.level(target)?);
                    self.nest(&address, parent, &said, &level, out)?;
                    let inside = out.nodes.len() - level.nodes.len();
                    present.extend(out.nodes[inside..].iter().map(|n| n.address.clone()));
                    out.links.push((address, Source::of(target), level));
                }
            }
            if out.nodes.len() > MAX_NODES {
                return Err(invalid(format!("more than {MAX_NODES} nodes")));
            }
        }
        Ok(())
    }

    /// Adds the nodes of a nested prefab standing at `address`, with what
    /// `said` lists laid over its root.
    fn nest(
        &self,
        address: &str,
        parent: Option<String>,
        said: &Node,
        level: &Level,
        out: &mut Level,
    ) -> Result<(), PrefabError> {
        let outer = |i: usize, inner: &str| {
            if i == 0 {
                address.to_string()
            } else {
                format!("{address}/{inner}")
            }
        };
        let map: HashMap<&str, String> = level
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.address.as_str(), outer(i, &n.address)))
            .collect();
        let space: Rc<[String]> = level
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| outer(i, &n.address))
            .collect();

        for (i, inner) in level.nodes.iter().enumerate() {
            let mut flat = inner.clone();
            flat.address = map[inner.address.as_str()].clone();
            flat.parent = match i {
                0 => parent.clone(),
                _ => inner.parent.as_deref().and_then(|p| map.get(p)).cloned(),
            };
            for part in &mut flat.components {
                if let Some(value) = &mut part.value {
                    let text = addresses(|a| map.get(a).map(|new| Value::Str(new.clone())));
                    self.types
                        .rewrite(&flat.address, &part.name, value, text, |e| e)?;
                }
                part.space = Some(Rc::clone(&space));
            }
            if i == 0 {
                lay_over(&mut flat, said, &mut out.stale);
            }
            out.nodes.push(flat);
        }
        out.stale.extend(level.stale.iter().map(|s| Stale {
            node: match level.nodes.first() {
                Some(root) if root.address == s.node => address.to_string(),
                _ => format!("{address}/{}", s.node),
            },
            what: s.what.clone(),
        }));
        Ok(())
    }

    /// Puts every handle into this level's terms: an address that names
    /// nothing becomes a dead handle, and a numbered one is renumbered.
    fn settle(&self, out: &mut Level) -> Result<(), PrefabError> {
        let index: HashMap<String, usize> = out
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.address.clone(), i))
            .collect();
        let mut lost = Vec::new();
        for node in &mut out.nodes {
            for part in &mut node.components {
                let space = part.space.take();
                let Some(value) = &mut part.value else {
                    continue;
                };
                let inherited = space.is_some();
                let text = addresses(|a| {
                    if index.contains_key(a) {
                        return None;
                    }
                    // A target this prefab removed is not worth a report.
                    if !inherited {
                        lost.push(Stale {
                            node: node.address.clone(),
                            what: StaleKind::NoTarget {
                                component: part.name.clone(),
                                target: a.to_string(),
                            },
                        });
                    }
                    Some(Entity::dead().to_value())
                });
                let number = |e: Entity| match (&space, described_index(e)) {
                    (Some(space), Some(i)) => space
                        .get(i)
                        .and_then(|a| index.get(a))
                        .map_or_else(Entity::dead, |&i| described_handle(i)),
                    _ => e,
                };
                if inherited || !self.types.maps_itself(&part.name) {
                    self.types
                        .rewrite(&node.address, &part.name, value, text, number)?;
                }
            }
        }
        out.stale.extend(lost);
        Ok(())
    }
}

/// What a node with a nested prefab says, laid over that prefab's root.
fn lay_over(root: &mut Flat, said: &Node, stale: &mut Vec<Stale>) {
    for (name, value) in &said.components {
        let set = Change::Set {
            component: name.clone(),
            value: value.clone(),
        };
        // Setting a whole component cannot miss.
        let _ = apply_change(root, &set);
    }
    for name in &said.removed {
        let remove = Change::Remove {
            component: name.clone(),
        };
        let _ = apply_change(root, &remove);
    }
    for name in &said.off {
        if !root.has(name) {
            stale.push(Stale {
                node: root.address.clone(),
                what: StaleKind::NoComponent(name.clone()),
            });
        } else if !root.off.contains(name) {
            root.off.push(name.clone());
        }
    }
}
