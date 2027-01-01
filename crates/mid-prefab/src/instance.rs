// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "instance.rs"
// ============================================================================
//! A live instance matched against what was spawned, and the changes that
//! come out of it.

use std::collections::{HashMap, HashSet};

use mid_ecs::{described_handle, ClonePlan, Entity, World};
use mid_name::WorldNames;
use mid_reflect::{Reflect, TypeRegistry, Value};

use crate::capture::{id_from, member_id, unused, DERIVED};
use crate::live::{Live, Terms};
use crate::member::{PrefabInstance, PrefabMember};
use crate::prefab::{Node, PrefabError};
use crate::record::{outside, Record};
use crate::reference::{Change, Override};
use crate::resolve::Types;

/// What belongs to where an instance was put, and not to the prefab: these on
/// the root are never applied or reverted.
pub(crate) const PLACEMENT: [&str; 2] = ["mid_ecs::LocalTransform", "mid_name::Name"];

/// Numbered handles written into a prefab from a live tree count from here, so
/// that they can be told from those the prefab already holds.
pub(crate) const FRESH: usize = 1 << 31;

/// Which of an instance's changes an operation is about.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Scope {
    /// All of them, with the entities added and removed.
    Instance,
    /// One entity's components, and the children removed from it. For an
    /// entity that was added, that entity and what is below it.
    Entity(Entity),
    /// One component of one entity.
    Component(Entity, String),
}

/// What an instance holds that what was spawned did not.
#[derive(Debug, Clone, PartialEq)]
pub struct Changes {
    /// The root of the instance.
    pub root: Entity,
    /// The prefab's name when it was spawned.
    pub prefab: String,
    /// The changes to its nodes, by address, removed nodes included.
    pub overrides: Vec<Override>,
    /// The entities that were not spawned with it, topmost only.
    pub added: Vec<Entity>,
    /// The address of each entity that was spawned with it.
    pub nodes: Vec<(String, Entity)>,
}

impl Changes {
    /// Whether the instance is as it was spawned.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.overrides.is_empty() && self.added.is_empty()
    }

    /// `{root, prefab, overrides, added, nodes: [{node, entity}]}`, entities
    /// as numbers and each override in the form a file gives it.
    #[must_use]
    pub fn to_value(&self) -> Value {
        let entity = |e: Entity| Value::from_u64(e.as_ffi());
        let overrides = self.overrides.iter().map(Override::to_value).collect();
        let added = self.added.iter().copied().map(entity).collect();
        let nodes = self.nodes.iter().map(|(node, e)| {
            Value::map([("node", Value::Str(node.clone())), ("entity", entity(*e))])
        });
        Value::map([
            ("root", entity(self.root)),
            ("prefab", Value::Str(self.prefab.clone())),
            ("overrides", Value::List(overrides)),
            ("added", Value::List(added)),
            ("nodes", Value::List(nodes.collect())),
        ])
    }
}

/// The root of the instance `entity` is part of, or is.
#[must_use]
pub fn instance_root(world: &World, entity: Entity) -> Option<Entity> {
    let mut at = entity;
    loop {
        if !world.is_alive(at) {
            return None;
        }
        if world.get::<PrefabInstance>(at).is_some() {
            return Some(at);
        }
        at = world.parent(at)?;
    }
}

/// What the instance `entity` is part of holds that was not spawned with it,
/// and what of that is gone.
///
/// # Errors
/// [`PrefabError::NotAnInstance`]; [`PrefabError::NoRegistry`].
pub fn changes(world: &World, entity: Entity) -> Result<Changes, PrefabError> {
    let root = instance_root(world, entity).ok_or(PrefabError::NotAnInstance(entity))?;
    let registry = world.type_registry().ok_or(PrefabError::NoRegistry)?;
    let plan = ClonePlan::new(registry);
    let types = Types {
        plan: &plan,
        registry,
    };
    let tree = Tree::read(world, &plan, registry, root, true, HashSet::new())?;
    if !tree.has_top {
        return Err(PrefabError::NotAnInstance(entity));
    }
    tree.changes(types)
}

/// An instance in the tree: the top one, or one placed somewhere below.
pub(crate) struct Slot {
    /// Its root, as an index into the live entities.
    pub root: usize,
    pub record: Record,
    /// The id a placed one has in the top's terms; `None` for the top.
    pub id: Option<String>,
}

/// What a live entity is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Role {
    /// The node `node` of the record of slot `slot`.
    Part { slot: usize, node: usize },
    /// Not spawned with any instance.
    Added,
}

/// A live subtree with every entity matched and addressed.
pub(crate) struct Tree {
    pub live: Live,
    /// The top instance first, if the root is one and was read as one.
    pub slots: Vec<Slot>,
    pub has_top: bool,
    pub roles: Vec<Role>,
    /// Each entity's address in the top's terms.
    pub address: Vec<String>,
}

/// One change of an instance.
pub(crate) struct Item {
    /// The record node it is about.
    pub node: usize,
    /// The live entity; `None` for a node that was removed.
    pub entity: Option<usize>,
    /// In the top's terms.
    pub change: Override,
}

/// The changes chosen by a [`Scope`].
pub(crate) struct Chosen {
    pub items: Vec<Item>,
    /// Topmost added entities, as live indices.
    pub added: Vec<usize>,
}

fn record_of(world: &World, entity: Entity) -> Option<Record> {
    let instance = world.get::<PrefabInstance>(entity)?;
    Record::from_json(&instance.record).ok()
}

impl Tree {
    /// Reads `root` and everything below it. With `top`, `root` itself counts
    /// as an instance if it is one. `reserved` are ids that added entities
    /// must not take.
    pub(crate) fn read(
        world: &World,
        plan: &ClonePlan,
        registry: &TypeRegistry,
        root: Entity,
        top: bool,
        reserved: HashSet<String>,
    ) -> Result<Self, PrefabError> {
        let live = Live::read(world, plan, registry, &[root], false)?;
        let mut used = reserved;
        let mut next = HashMap::new();
        let mut slots: Vec<Slot> = Vec::new();
        let mut roles = Vec::with_capacity(live.entities.len());
        let mut address = Vec::with_capacity(live.entities.len());
        let mut taken: HashSet<(usize, usize)> = HashSet::new();
        let has_top = top && record_of(world, root).is_some();

        for (i, &entity) in live.entities.iter().enumerate() {
            let record = (i > 0 || top).then(|| record_of(world, entity)).flatten();
            if let Some(record) = record {
                if i == 0 {
                    used.extend(record.nodes.iter().map(|n| n.id.clone()));
                }
                let slot = slots.len();
                let id = (i > 0).then(|| {
                    let want = member_id(world, entity)
                        .or_else(|| world.name_of(entity).map(id_from))
                        .unwrap_or_else(|| id_from(&record.source.name));
                    unused(&mut used, &mut next, want)
                });
                address.push(id.clone().unwrap_or_else(|| record.root().to_string()));
                taken.insert((slot, 0));
                roles.push(Role::Part { slot, node: 0 });
                slots.push(Slot {
                    root: i,
                    record,
                    id,
                });
                continue;
            }
            let part = live.described[i]
                .parent
                .and_then(|p| match roles[p] {
                    Role::Part { slot, node } => Some((slot, node)),
                    Role::Added => None,
                })
                .and_then(|(slot, parent)| {
                    let member = world.get::<PrefabMember>(entity)?;
                    let record = &slots[slot].record;
                    if member.prefab != record.source.name {
                        return None;
                    }
                    let node = record.position(&member.node)?;
                    let under = record.nodes[node].parent.as_deref()
                        == Some(record.nodes[parent].id.as_str());
                    (under && !taken.contains(&(slot, node))).then_some((slot, node))
                });
            match part {
                Some((slot, node)) => {
                    taken.insert((slot, node));
                    roles.push(Role::Part { slot, node });
                    let record = &slots[slot].record;
                    let own = &record.nodes[node].id;
                    address.push(match &slots[slot].id {
                        None => own.clone(),
                        Some(id) => outside(id, record.root(), own),
                    });
                }
                None => {
                    roles.push(Role::Added);
                    let want = member_id(world, entity)
                        .unwrap_or_else(|| id_from(world.name_of(entity).unwrap_or("")));
                    address.push(unused(&mut used, &mut next, want));
                }
            }
        }
        Ok(Tree {
            live,
            slots,
            has_top,
            roles,
            address,
        })
    }

    /// Whether entity `i` is a node of the top instance.
    pub(crate) fn in_top(&self, i: usize) -> bool {
        self.has_top && matches!(self.roles[i], Role::Part { slot: 0, .. })
    }

    /// The topmost entity at or above `i` that is not part of the top instance.
    pub(crate) fn topmost_added(&self, mut i: usize) -> usize {
        while let Some(parent) = self.live.described[i].parent {
            if self.in_top(parent) {
                break;
            }
            i = parent;
        }
        i
    }

    /// The entities that are not part of the top instance but hang on it.
    pub(crate) fn added(&self) -> Vec<usize> {
        (0..self.roles.len())
            .filter(|&i| !self.in_top(i))
            .filter(|&i| {
                self.live.described[i]
                    .parent
                    .is_some_and(|p| self.in_top(p))
            })
            .collect()
    }

    /// Terms for writing into a prefab: every handle inside the tree as its
    /// address. Numbered ones count from [`FRESH`] by live position.
    pub(crate) fn written<T>(&self, run: impl FnOnce(&Terms<'_>) -> T) -> T {
        let handle = |e: Entity| match self.live.index.get(&e) {
            Some(&j) => Value::Str(self.address[j].clone()),
            None => Entity::dead().to_value(),
        };
        let number = |e: Entity| match self.live.index.get(&e) {
            Some(&j) => described_handle(FRESH + j),
            None => Entity::dead(),
        };
        run(&Terms {
            handle: &handle,
            number: &number,
        })
    }

    /// Terms for comparing with the record of `slot`: its own nodes by the
    /// record's addresses, anything else so that it matches nothing there.
    fn compared<T>(&self, slot: usize, run: impl FnOnce(&Terms<'_>) -> T) -> T {
        let record = &self.slots[slot].record;
        let handle = |e: Entity| match self.live.index.get(&e) {
            Some(&j) => match self.roles[j] {
                Role::Part { slot: s, node } if s == slot => {
                    Value::Str(record.nodes[node].id.clone())
                }
                // An added entity is a change in any case.
                Role::Added if self.has_top && slot == 0 => Value::Str(self.address[j].clone()),
                _ => Value::Str(format!("\u{1}{}", self.address[j])),
            },
            None => Entity::dead().to_value(),
        };
        let number = |e: Entity| match self.live.index.get(&e) {
            Some(&j) => match self.roles[j] {
                Role::Part { slot: s, node } if s == slot => described_handle(node),
                _ => described_handle(record.nodes.len() + j),
            },
            None => Entity::dead(),
        };
        run(&Terms {
            handle: &handle,
            number: &number,
        })
    }

    /// What differs between the instance in `slot` and its record.
    pub(crate) fn diff(&self, types: Types<'_>, slot: usize) -> Result<Vec<Item>, PrefabError> {
        let record = &self.slots[slot].record;
        let global = |own: &str| match &self.slots[slot].id {
            None => own.to_string(),
            Some(id) => outside(id, record.root(), own),
        };
        let parts: HashMap<usize, usize> = self
            .roles
            .iter()
            .enumerate()
            .filter_map(|(i, &role)| match role {
                Role::Part { slot: s, node } if s == slot => Some((node, i)),
                _ => None,
            })
            .collect();

        let mut items = Vec::new();
        for (k, base) in record.nodes.iter().enumerate() {
            let Some(&i) = parts.get(&k) else {
                let parent_here = base
                    .parent
                    .as_deref()
                    .and_then(|p| record.position(p))
                    .is_some_and(|p| parts.contains_key(&p));
                if parent_here {
                    items.push(Item {
                        node: k,
                        entity: None,
                        change: Override::new(global(&base.id), Change::RemoveNode),
                    });
                }
                continue;
            };
            let address = global(&base.id);
            for change in self.node_changes(types, slot, k, i, base)? {
                items.push(Item {
                    node: k,
                    entity: Some(i),
                    change: Override::new(address.clone(), change),
                });
            }
        }
        Ok(items)
    }

    /// The changes of entity `i` against `base`, node `k` of `slot`.
    fn node_changes(
        &self,
        types: Types<'_>,
        slot: usize,
        k: usize,
        i: usize,
        base: &Node,
    ) -> Result<Vec<Change>, PrefabError> {
        let now = &self.live.described[i];
        let mut names: Vec<&str> = base.components.iter().map(|(n, _)| n.as_str()).collect();
        for (name, _) in &now.components {
            if !names.contains(&name.as_str()) {
                names.push(name);
            }
        }
        let skipped = |name: &str| DERIVED.contains(&name) || (k == 0 && PLACEMENT.contains(&name));

        let mut changes = Vec::new();
        for name in names {
            if skipped(name) {
                continue;
            }
            let before = base.components.iter().find(|(n, _)| n == name);
            let after = self.compared(slot, |terms| {
                self.live.value(types.plan, i, &base.id, name, terms)
            })?;
            let component = || name.to_string();
            let off = now.off.iter().any(|n| n == name);
            let written =
                || self.written(|terms| self.live.value(types.plan, i, &base.id, name, terms));
            match (before, after) {
                (Some(_), None) => changes.push(Change::Remove {
                    component: component(),
                }),
                (None, Some(_)) => {
                    changes.push(Change::Set {
                        component: component(),
                        value: written()?,
                    });
                    if off {
                        changes.push(Change::Switch {
                            component: component(),
                            on: false,
                        });
                    }
                }
                (Some((_, before)), Some(after)) => {
                    let before = before
                        .clone()
                        .unwrap_or_else(|| types.canonical(name, &Value::Map(Vec::new())));
                    if !same(&before, &after) {
                        let fields = if types.plan.schema().holds_entities(name) {
                            None
                        } else {
                            fields(&before, &after)
                        };
                        match fields {
                            Some(fields) => {
                                changes.extend(fields.into_iter().map(|(path, value)| {
                                    Change::Field {
                                        component: component(),
                                        path,
                                        value,
                                    }
                                }));
                            }
                            None => changes.push(Change::Set {
                                component: component(),
                                value: written()?,
                            }),
                        }
                    }
                    if off != base.off.iter().any(|n| n == name) {
                        changes.push(Change::Switch {
                            component: component(),
                            on: !off,
                        });
                    }
                }
                (None, None) => {}
            }
        }
        // A required component taken away that was not there to begin with,
        // because what requires it was added since.
        for name in &now.without {
            let known = base.removed.contains(name)
                || base.components.iter().any(|(n, _)| n == name)
                || skipped(name);
            if !known {
                changes.push(Change::Remove {
                    component: name.clone(),
                });
            }
        }
        Ok(changes)
    }

    /// The changes `scope` chooses among those of the top instance.
    pub(crate) fn chosen(&self, types: Types<'_>, scope: &Scope) -> Result<Chosen, PrefabError> {
        let mut items = self.diff(types, 0)?;
        let mut added = self.added();
        let index = |entity: Entity| {
            self.live
                .index
                .get(&entity)
                .copied()
                .ok_or(PrefabError::NotAlive(entity))
        };
        match scope {
            Scope::Instance => {}
            Scope::Entity(entity) => {
                let i = index(*entity)?;
                match self.roles[i] {
                    Role::Part { slot: 0, node } => {
                        let record = &self.slots[0].record;
                        let id = record.nodes[node].id.as_str();
                        items.retain(|item| match item.entity {
                            Some(at) => at == i,
                            None => record.nodes[item.node].parent.as_deref() == Some(id),
                        });
                        added.clear();
                    }
                    _ => {
                        items.clear();
                        added = vec![self.topmost_added(i)];
                    }
                }
            }
            Scope::Component(entity, component) => {
                let i = index(*entity)?;
                if !self.in_top(i) {
                    return Err(PrefabError::Invalid(
                        "the entity was added since spawning: take it as a whole".into(),
                    ));
                }
                items.retain(|item| {
                    item.entity == Some(i) && item.change.change.component() == Some(component)
                });
                added.clear();
            }
        }
        Ok(Chosen { items, added })
    }

    /// The public face of the top instance's changes.
    pub(crate) fn changes(&self, types: Types<'_>) -> Result<Changes, PrefabError> {
        let record = &self.slots[0].record;
        Ok(Changes {
            root: self.live.entities[0],
            prefab: record.source.name.clone(),
            overrides: self
                .diff(types, 0)?
                .into_iter()
                .map(|item| item.change)
                .collect(),
            added: self
                .added()
                .iter()
                .map(|&i| self.live.entities[i])
                .collect(),
            nodes: (0..self.roles.len())
                .filter(|&i| self.in_top(i))
                .map(|i| (self.address[i].clone(), self.live.entities[i]))
                .collect(),
        })
    }
}

/// Equal, except that the order of map entries does not count, a float is
/// compared by its bits, and one that is not finite equals its name (which is
/// how JSON keeps it).
pub(crate) fn same(a: &Value, b: &Value) -> bool {
    let named = |f: f64, s: &str| {
        (f.is_nan() && s == "NaN")
            || (f == f64::INFINITY && s == "Infinity")
            || (f == f64::NEG_INFINITY && s == "-Infinity")
    };
    match (a, b) {
        (Value::List(a), Value::List(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        (Value::Map(a), Value::Map(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.iter().any(|(j, w)| j == k && same(v, w)))
        }
        (Value::Float(a), Value::Float(b)) => a.to_bits() == b.to_bits(),
        (Value::Float(f), Value::Str(s)) | (Value::Str(s), Value::Float(f)) => named(*f, s),
        (Value::Int(i), Value::UInt(u)) | (Value::UInt(u), Value::Int(i)) => {
            u64::try_from(*i).is_ok_and(|i| i == *u)
        }
        (a, b) => a == b,
    }
}

/// The fields that turn `before` into `after`, as dot paths; `None` if their
/// shapes differ, so that only the whole value says it.
fn fields(before: &Value, after: &Value) -> Option<Vec<(String, Value)>> {
    let (Value::Map(before), Value::Map(after)) = (before, after) else {
        return None;
    };
    // A key with path punctuation in it cannot be named by a path.
    let plain =
        |key: &str| !key.is_empty() && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if before.len() != after.len() || !after.iter().all(|(k, _)| plain(k)) {
        return None;
    }
    let mut out = Vec::new();
    for (key, new) in after {
        let (_, old) = before.iter().find(|(k, _)| k == key)?;
        if same(old, new) {
            continue;
        }
        match fields(old, new) {
            Some(inner) => out.extend(
                inner
                    .into_iter()
                    .map(|(path, value)| (format!("{key}.{path}"), value)),
            ),
            None => out.push((key.clone(), new.clone())),
        }
    }
    Some(out)
}
