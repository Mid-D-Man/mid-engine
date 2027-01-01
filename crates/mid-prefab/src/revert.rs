// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "revert.rs"
// ============================================================================
//! [`revert`]: an instance put back the way it was spawned.

use std::any::TypeId;
use std::collections::{HashMap, HashSet};

use mid_ecs::{ClonePlan, Entity, GlobalTransform, GlobalTransformLWC, ReflectComponent, World};
use mid_name::Name;
use mid_reflect::{Reflect, Value};

use crate::capture::DERIVED;
use crate::instance::{instance_root, Chosen, Role, Scope, Tree};
use crate::member::{PrefabInstance, PrefabMember};
use crate::prefab::{Node, PrefabError};
use crate::record::Record;
use crate::resolve::{addresses, described_index, Types};

/// How many times what is left over is put back. A requirement pulled in by
/// one restored component is taken out on the next.
const PASSES: usize = 4;

/// One thing to do to an entity.
enum Step {
    Remove(Entity, ReflectComponent),
    Insert(Entity, ReflectComponent, Value),
    Switch(Entity, TypeId, bool),
}

impl Step {
    fn run(&self, world: &mut World) -> Result<(), PrefabError> {
        match self {
            Step::Remove(entity, component) => {
                component
                    .remove(world, *entity)
                    .map_err(|e| PrefabError::Invalid(e.to_string()))?;
            }
            Step::Insert(entity, component, value) => {
                component
                    .insert(world, *entity, value)
                    .map_err(|e| PrefabError::Invalid(e.to_string()))?;
            }
            Step::Switch(entity, type_id, on) => {
                if world.is_component_enabled_by_type(*entity, *type_id) == Some(!on) {
                    // Refused only for a type that cannot be switched, and
                    // then it was never off.
                    let _ = world.set_component_enabled_by_type(*entity, *type_id, *on);
                }
            }
        }
        Ok(())
    }
}

/// What a component of a node is to be, on a live entity.
struct Restore<'a> {
    types: Types<'a>,
    record: &'a Record,
    /// The live entity of each record address.
    entities: &'a HashMap<String, Entity>,
}

impl Restore<'_> {
    /// Removals go in `first`, everything else in `then`.
    fn component(
        &self,
        entity: Entity,
        node: &Node,
        name: &str,
        first: &mut Vec<Step>,
        then: &mut Vec<Step>,
    ) -> Result<(), PrefabError> {
        let Some(registration) = self.types.registry.get(name) else {
            return Ok(());
        };
        let Some(component) = registration.data::<ReflectComponent>() else {
            return Ok(());
        };
        let Some((_, value)) = node.components.iter().find(|(n, _)| n == name) else {
            first.push(Step::Remove(entity, component.clone()));
            return Ok(());
        };
        let value = self.live_value(node, name, value.as_ref())?;
        then.push(Step::Insert(entity, component.clone(), value));
        let on = !node.off.iter().any(|n| n == name);
        then.push(Step::Switch(entity, registration.type_id(), on));
        Ok(())
    }

    /// A record value with its addresses turned back into handles.
    fn live_value(
        &self,
        node: &Node,
        name: &str,
        value: Option<&Value>,
    ) -> Result<Value, PrefabError> {
        if name == DERIVED[0] {
            return Ok(GlobalTransform::default().to_value());
        }
        if name == DERIVED[1] {
            return Ok(GlobalTransformLWC::default().to_value());
        }
        let Some(value) = value else {
            return Ok(Value::Map(Vec::new()));
        };
        let mut value = value.clone();
        let find = |a: &str| self.entities.get(a).copied().unwrap_or_else(Entity::dead);
        let at = addresses(|a| Some(find(a).to_value()));
        let number = |e: Entity| match described_index(e) {
            Some(i) => self
                .record
                .nodes
                .get(i)
                .map_or_else(Entity::dead, |n| find(&n.id)),
            None => e,
        };
        self.types.rewrite(&node.id, name, &mut value, at, number)?;
        Ok(value)
    }
}

/// The record nodes a scope is about, and the one component if it names one.
struct Wanted {
    nodes: HashSet<usize>,
    component: Option<String>,
}

/// The node at `k` and everything below it in the record.
fn subtree(record: &Record, k: usize) -> Vec<usize> {
    let mut ids: HashSet<&str> = HashSet::from([record.nodes[k].id.as_str()]);
    let mut out = vec![k];
    for (i, node) in record.nodes.iter().enumerate().skip(k + 1) {
        if node.parent.as_deref().is_some_and(|p| ids.contains(p)) {
            ids.insert(&node.id);
            out.push(i);
        }
    }
    out
}

fn wanted(tree: &Tree, chosen: &Chosen, scope: &Scope) -> Wanted {
    let record = &tree.slots[0].record;
    let node_of = |entity: &Entity| match tree.live.index.get(entity).map(|&i| tree.roles[i]) {
        Some(Role::Part { slot: 0, node }) => Some(node),
        _ => None,
    };
    let mut nodes: HashSet<usize> = HashSet::new();
    let mut component = None;
    match scope {
        Scope::Instance => nodes.extend(0..record.nodes.len()),
        Scope::Entity(entity) => nodes.extend(node_of(entity)),
        Scope::Component(entity, name) => {
            nodes.extend(node_of(entity));
            component = Some(name.clone());
        }
    }
    for item in chosen.items.iter().filter(|item| item.entity.is_none()) {
        nodes.extend(subtree(record, item.node));
    }
    Wanted { nodes, component }
}

/// What the first read of the instance found to do.
struct Found {
    root: Entity,
    record: Record,
    wanted: Wanted,
    /// Added entities to despawn.
    added: Vec<Entity>,
    /// Record nodes to make again, parents first.
    missing: Vec<usize>,
    /// The entity of each record address that has one.
    entities: HashMap<String, Entity>,
    count: usize,
}

fn read(world: &World, entity: Entity, scope: &Scope) -> Result<Found, PrefabError> {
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
    let chosen = tree.chosen(types, scope)?;
    let wanted = wanted(&tree, &chosen, scope);
    let record = &tree.slots[0].record;
    let missing = chosen
        .items
        .iter()
        .filter(|item| item.entity.is_none())
        .flat_map(|item| subtree(record, item.node))
        .collect();
    let entities = (0..tree.roles.len())
        .filter(|&i| tree.in_top(i))
        .map(|i| (tree.address[i].clone(), tree.live.entities[i]))
        .collect();
    Ok(Found {
        root,
        record: record.clone(),
        wanted,
        added: chosen
            .added
            .iter()
            .map(|&i| tree.live.entities[i])
            .collect(),
        missing,
        entities,
        count: chosen.items.len() + chosen.added.len(),
    })
}

/// Makes the missing nodes again, with everything the record says they hold.
fn respawn(world: &mut World, found: &mut Found) -> Result<(), PrefabError> {
    let record = &found.record;
    let mut made = Vec::new();
    for &k in &found.missing {
        let node = &record.nodes[k];
        let parent = node
            .parent
            .as_ref()
            .and_then(|p| found.entities.get(p))
            .copied();
        let Some(parent) = parent else {
            continue;
        };
        let entity = world.spawn();
        if world.set_parent(entity, parent).is_err() {
            world.despawn(entity);
            continue;
        }
        world.insert(
            entity,
            PrefabMember {
                prefab: record.source.name.clone(),
                node: node.id.clone(),
            },
        );
        found.entities.insert(node.id.clone(), entity);
        made.push((k, entity));
    }

    let steps = {
        let registry = world.type_registry().ok_or(PrefabError::NoRegistry)?;
        let plan = ClonePlan::new(registry);
        let restore = Restore {
            types: Types {
                plan: &plan,
                registry,
            },
            record,
            entities: &found.entities,
        };
        let (mut first, mut then) = (Vec::new(), Vec::new());
        for &(k, entity) in &made {
            let node = &record.nodes[k];
            for (name, _) in &node.components {
                restore.component(entity, node, name, &mut first, &mut then)?;
            }
        }
        then
    };
    for step in &steps {
        step.run(world)?;
    }
    Ok(())
}

/// What still differs, as steps.
fn remaining(world: &World, found: &Found) -> Result<Vec<Step>, PrefabError> {
    let registry = world.type_registry().ok_or(PrefabError::NoRegistry)?;
    let plan = ClonePlan::new(registry);
    let types = Types {
        plan: &plan,
        registry,
    };
    let tree = Tree::read(world, &plan, registry, found.root, true, HashSet::new())?;
    let restore = Restore {
        types,
        record: &found.record,
        entities: &found.entities,
    };
    let (mut first, mut then) = (Vec::new(), Vec::new());
    let mut seen: HashSet<(usize, String)> = HashSet::new();
    for item in tree.diff(types, 0)? {
        let Some(i) = item.entity else {
            continue;
        };
        let Some(name) = item.change.change.component() else {
            continue;
        };
        let other = found.wanted.component.as_deref().is_some_and(|c| c != name);
        if other || !found.wanted.nodes.contains(&item.node) {
            continue;
        }
        if seen.insert((item.node, name.to_string())) {
            let node = &found.record.nodes[item.node];
            restore.component(tree.live.entities[i], node, name, &mut first, &mut then)?;
        }
    }
    first.extend(then);
    Ok(first)
}

/// Puts back what `scope` chooses of the instance `entity` is part of, the way
/// it was spawned: added entities are despawned, removed nodes made again and
/// changed components restored. The root's transform and name are left alone.
/// Returns how many changes and added entities there were.
///
/// A node made again is a new entity: handles kept outside the instance to the
/// one that was removed stay dead. It goes last among its parent's children.
///
/// # Errors
/// [`PrefabError::NotAnInstance`], or [`PrefabError`] if a value cannot be
/// written back.
pub fn revert(world: &mut World, entity: Entity, scope: &Scope) -> Result<usize, PrefabError> {
    let mut found = read(world, entity, scope)?;
    for &added in &found.added {
        world.despawn(added);
    }
    // A name added by reflection does not mark itself (`mid-name`).
    world.mark_structural::<Name>();
    respawn(world, &mut found)?;
    for _ in 0..PASSES {
        let steps = remaining(world, &found)?;
        if steps.is_empty() {
            break;
        }
        for step in &steps {
            step.run(world)?;
        }
    }
    // The record did not change; the component is written so that whatever
    // watches it sees the instance was touched.
    if found.count > 0 {
        if let Some(instance) = world.get::<PrefabInstance>(found.root).cloned() {
            world.insert(found.root, instance);
        }
    }
    Ok(found.count)
}
