// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "capture.rs"
// ============================================================================
//! [`Prefab::capture`]: a live subtree read into data.

use std::collections::{HashMap, HashSet};

use mid_ecs::{described_handle, ClonePlan, Entity, World};
use mid_name::WorldNames;
use mid_reflect::{Reflect, Value};

use crate::live::{Live, Terms};
use crate::member::PrefabMember;
use crate::prefab::{Node, Prefab, PrefabError};

/// The transforms the engine computes from the local ones. A file lists them
/// without a value, so that moving a thing changes one line and not two.
pub(crate) const DERIVED: [&str; 2] = ["mid_ecs::GlobalTransform", "mid_ecs::GlobalTransformLWC"];

/// What [`Prefab::capture`] made.
#[derive(Debug, Clone, PartialEq)]
pub struct Captured {
    /// The prefab.
    pub prefab: Prefab,
    /// Per node id, how many components were left out because the registry
    /// does not know them. Empty when the prefab is complete.
    pub unregistered: Vec<(String, usize)>,
}

/// An id is not empty and has no `/`.
pub(crate) fn id_from(text: &str) -> String {
    let id = text.replace('/', "_");
    if id.is_empty() {
        "Node".to_string()
    } else {
        id
    }
}

/// `want`, or if that is taken `want.001`, `want.002` and so on. A number
/// `want` already ends in is replaced rather than added to. `next` keeps the
/// number to try for each name, so that a level of same-named things is not
/// counted from the start every time.
pub(crate) fn unused(
    used: &mut HashSet<String>,
    next: &mut HashMap<String, u32>,
    want: String,
) -> String {
    if used.insert(want.clone()) {
        return want;
    }
    let base = match want.rsplit_once('.') {
        Some((base, number))
            if !base.is_empty()
                && !number.is_empty()
                && number.bytes().all(|b| b.is_ascii_digit()) =>
        {
            base
        }
        _ => want.as_str(),
    };
    // Every number below the one kept here is already in `used`.
    let n = next.entry(base.to_string()).or_insert(1);
    loop {
        let id = format!("{base}.{n:03}");
        *n += 1;
        if used.insert(id.clone()) {
            return id;
        }
    }
}

/// The id an entity spawned from a prefab was given: the last part of its
/// node's address.
pub(crate) fn member_id(world: &World, entity: Entity) -> Option<String> {
    let member = world.get::<PrefabMember>(entity)?;
    let id = member.node.rsplit('/').next().unwrap_or_default();
    Some(id_from(id))
}

/// An entity spawned from a prefab keeps its node id; the others take their
/// name, or `Node`.
fn node_ids(world: &World, entities: &[Entity]) -> Vec<String> {
    let mut used = HashSet::new();
    let mut ids: Vec<Option<String>> = entities
        .iter()
        .map(|&entity| {
            let id = member_id(world, entity)?;
            used.insert(id.clone()).then_some(id)
        })
        .collect();
    let mut next = HashMap::new();
    for (id, &entity) in ids.iter_mut().zip(entities) {
        if id.is_none() {
            let want = id_from(world.name_of(entity).unwrap_or(""));
            *id = Some(unused(&mut used, &mut next, want));
        }
    }
    ids.into_iter().flatten().collect()
}

/// Per node id, how many components the registry does not know.
pub(crate) type LeftOut = Vec<(String, usize)>;

/// The nodes of `roots` and everything below them, root after root, and what was left out. One id
/// index spans them all, so a handle from under one root to under another is kept. `keep_mark`
/// writes [`PrefabMember`] and [`PrefabInstance`](crate::PrefabInstance) as any other component.
pub(crate) fn read_nodes(
    world: &World,
    roots: &[Entity],
    keep_mark: bool,
) -> Result<(Vec<Node>, LeftOut), PrefabError> {
    let registry = world.type_registry().ok_or(PrefabError::NoRegistry)?;
    let plan = ClonePlan::new(registry);
    let live = Live::read(world, &plan, registry, roots, keep_mark)?;
    let ids = node_ids(world, &live.entities);

    let handle = |e: Entity| match live.index.get(&e) {
        Some(&i) => Value::Str(ids[i].clone()),
        None => Entity::dead().to_value(),
    };
    // A type with its own mapping has nowhere to write an id: the number is
    // kept as the handle of the node.
    let number = |e: Entity| match live.index.get(&e) {
        Some(&i) => described_handle(i),
        None => Entity::dead(),
    };
    let terms = Terms {
        handle: &handle,
        number: &number,
    };

    let mut nodes = Vec::with_capacity(ids.len());
    let mut unregistered = Vec::new();
    for (i, described) in live.described.iter().enumerate() {
        if described.unregistered > 0 {
            unregistered.push((ids[i].clone(), described.unregistered));
        }
        let parent = described.parent.map(|p| ids[p].clone());
        nodes.push(live.node(&plan, i, ids[i].clone(), parent, &terms)?);
    }
    Ok((nodes, unregistered))
}

impl Prefab {
    /// Reads `root` and everything below it into a prefab called `name`. The
    /// world is not changed.
    ///
    /// Every registered component is kept, with its switched-off state. A
    /// handle to another entity of the subtree is written as that node's id,
    /// and one that points outside it as a dead handle. A component that
    /// something requires and the entity no longer has is listed as removed.
    ///
    /// The result is a plain prefab: prefabs placed in the subtree are copied
    /// in. [`Prefab::capture_linked`] keeps them as links.
    ///
    /// # Errors
    /// [`PrefabError::NoRegistry`], [`PrefabError::NotAlive`], or
    /// [`PrefabError::Invalid`] for an empty `name`.
    pub fn capture(world: &World, root: Entity, name: &str) -> Result<Captured, PrefabError> {
        let (nodes, unregistered) = read_nodes(world, &[root], false)?;
        let prefab = Prefab::new(name, nodes);
        prefab.validate()?;
        Ok(Captured {
            prefab,
            unregistered,
        })
    }
}

#[cfg(test)]
mod tests {
    use mid_ecs::{GlobalTransform, LocalTransform};

    use super::*;
    use crate::member::MEMBER_TYPE;
    use crate::testing::{world, Follow, Health, RawLink, Tag, Target, Unregistered};

    fn named(world: &mut World, name: &str, parent: Option<Entity>) -> Entity {
        let entity = world.spawn_named(name).unwrap();
        if let Some(parent) = parent {
            world.set_parent(entity, parent).unwrap();
        }
        entity
    }

    fn ids(prefab: &Prefab) -> Vec<&str> {
        prefab.nodes.iter().map(|n| n.id.as_str()).collect()
    }

    fn value<'p>(prefab: &'p Prefab, node: &str, component: &str) -> Option<&'p Value> {
        prefab
            .node(node)
            .unwrap()
            .components
            .iter()
            .find(|(name, _)| name == component)
            .unwrap_or_else(|| panic!("{node} has no {component}"))
            .1
            .as_ref()
    }

    fn has(prefab: &Prefab, node: &str, component: &str) -> bool {
        let node = prefab.node(node).unwrap();
        node.components.iter().any(|(name, _)| name == component)
    }

    #[test]
    fn a_tree_is_read_with_ids_and_parents() {
        let mut world = world();
        let tank = named(&mut world, "Tank", None);
        let gun = named(&mut world, "Gun", Some(tank));
        let _twin = named(&mut world, "Gun", Some(tank));
        let bare = world.spawn();
        world.set_parent(bare, gun).unwrap();

        let got = Prefab::capture(&world, tank, "Tank").unwrap();
        assert!(got.unregistered.is_empty());
        let prefab = got.prefab;
        assert_eq!(prefab.name, "Tank");
        // Parents first, siblings in child order.
        assert_eq!(prefab.nodes[0].id, "Tank");
        assert_eq!(prefab.nodes[0].parent, None);
        assert_eq!(prefab.nodes.len(), 4);
        assert_eq!(prefab.node("Gun").unwrap().parent.as_deref(), Some("Tank"));
        assert_eq!(
            prefab.node("Gun.001").unwrap().parent.as_deref(),
            Some("Tank")
        );
        assert_eq!(prefab.node("Node").unwrap().parent.as_deref(), Some("Gun"));
        for node in &prefab.nodes {
            assert!(!node.components.iter().any(|(n, _)| n.ends_with("ChildOf")));
            assert!(!node.components.iter().any(|(n, _)| n.ends_with("Children")));
        }
    }

    #[test]
    fn ids_are_unique_and_have_no_slash() {
        let mut world = world();
        let root = named(&mut world, "a/b", None);
        for name in ["Gun.001", "Gun.001", "Gun", "Gun", "x.y", "x.y", ".5", ".5"] {
            named(&mut world, name, Some(root));
        }
        world.spawn_child(root).unwrap();
        world.spawn_child(root).unwrap();
        let prefab = Prefab::capture(&world, root, "p").unwrap().prefab;
        assert_eq!(
            ids(&prefab),
            [
                "a_b", "Gun.001", "Gun.002", "Gun", "Gun.003", "x.y", "x.y.001", ".5", ".5.001",
                "Node", "Node.001"
            ]
        );
    }

    #[test]
    fn handles_become_ids_and_outside_ones_die() {
        let mut world = world();
        let outside = world.spawn();
        let root = named(&mut world, "Root", None);
        let gun = named(&mut world, "Gun", Some(root));
        let eye = named(&mut world, "Eye", Some(root));
        world.insert_static(eye, Target(gun));
        world.insert_static(gun, Target(outside));
        world.insert(
            root,
            Follow {
                leader: Some(eye),
                buddies: vec![root, outside, gun],
                speed: 2.0,
            },
        );
        world.insert_static(root, RawLink(gun.as_ffi()));

        let prefab = Prefab::capture(&world, root, "p").unwrap().prefab;
        let dead = Entity::dead().to_value();
        assert_eq!(
            value(&prefab, "Eye", "test::Target"),
            Some(&Value::Str("Gun".into()))
        );
        assert_eq!(value(&prefab, "Gun", "test::Target"), Some(&dead));
        let follow = value(&prefab, "Root", "test::Follow").unwrap();
        assert_eq!(follow.get("leader"), Some(&Value::Str("Eye".into())));
        assert_eq!(
            follow.get("buddies"),
            Some(&Value::List(vec![
                Value::Str("Root".into()),
                dead,
                Value::Str("Gun".into())
            ]))
        );
        // A type with its own mapping has nowhere to put text.
        assert_eq!(
            value(&prefab, "Root", "test::RawLink"),
            Some(&described_handle(1).to_value())
        );
    }

    #[test]
    fn switched_off_removed_and_unknown_are_noted() {
        let mut world = world();
        world.register_toggleable::<Health>().unwrap();
        world.require_static::<Tag, Health>().unwrap();
        let root = named(&mut world, "Root", None);
        world.insert(root, Tag {});
        world.set_component_enabled::<Health>(root, false).unwrap();
        let child = named(&mut world, "Child", Some(root));
        world.insert(child, Tag {});
        world.remove_static::<Health>(child);
        world.insert(child, Unregistered(1));

        let got = Prefab::capture(&world, root, "p").unwrap();
        assert_eq!(got.unregistered, [("Child".to_string(), 1)]);
        let root_node = got.prefab.node("Root").unwrap();
        assert_eq!(root_node.off, ["test::Health"]);
        assert!(root_node.removed.is_empty());
        let child_node = got.prefab.node("Child").unwrap();
        assert_eq!(child_node.removed, ["test::Health"]);
        assert!(child_node.off.is_empty());
    }

    #[test]
    fn computed_transforms_are_listed_without_a_value() {
        let mut world = world();
        let root = world.spawn();
        world.insert_static(root, LocalTransform::IDENTITY);
        world.insert_static(root, GlobalTransform::default());
        let prefab = Prefab::capture(&world, root, "p").unwrap().prefab;
        assert_eq!(value(&prefab, "Node", DERIVED[0]), None);
        assert!(value(&prefab, "Node", "mid_ecs::LocalTransform").is_some());
    }

    #[test]
    fn the_member_mark_keeps_the_id_and_is_not_written() {
        let mut world = world();
        let root = named(&mut world, "Root", None);
        let gun = named(&mut world, "Gun", Some(root));
        world.insert(
            gun,
            PrefabMember {
                prefab: "old".into(),
                node: "Cannon".into(),
            },
        );
        // A second entity claiming the same id gets one of its own.
        let copy = named(&mut world, "Cannon", Some(root));
        world.insert(
            copy,
            PrefabMember {
                prefab: "old".into(),
                node: "Cannon".into(),
            },
        );
        let got = Prefab::capture(&world, root, "p").unwrap();
        assert_eq!(ids(&got.prefab), ["Root", "Cannon", "Cannon.001"]);
        assert!(got.unregistered.is_empty());
        for node in &got.prefab.nodes {
            assert!(!has(&got.prefab, &node.id, MEMBER_TYPE));
        }
    }

    #[test]
    fn a_registry_without_the_member_mark_does_not_count_it() {
        let mut registry = mid_reflect::TypeRegistry::new();
        mid_ecs::reflect::register_core_components(&mut registry).unwrap();
        let mut world = World::new();
        world.set_type_registry(registry);
        let root = world.spawn();
        world.insert(root, PrefabMember::default());
        let got = Prefab::capture(&world, root, "p").unwrap();
        assert!(got.unregistered.is_empty(), "{:?}", got.unregistered);
    }

    #[test]
    fn what_cannot_be_captured_is_an_error() {
        let empty = World::new();
        assert_eq!(
            Prefab::capture(&empty, Entity::dead(), "p"),
            Err(PrefabError::NoRegistry)
        );
        let mut world = world();
        let gone = world.spawn();
        world.despawn(gone);
        assert_eq!(
            Prefab::capture(&world, gone, "p"),
            Err(PrefabError::NotAlive(gone))
        );
        let root = world.spawn();
        assert!(matches!(
            Prefab::capture(&world, root, ""),
            Err(PrefabError::Invalid(_))
        ));
    }
}
