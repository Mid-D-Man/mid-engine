// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "unpack.rs"
// ============================================================================
//! [`unpack`]: an instance turned back into ordinary entities.

use std::collections::HashSet;

use mid_ecs::{ClonePlan, Entity, World};

use crate::instance::{instance_root, Role, Tree};
use crate::member::{PrefabInstance, PrefabMember};
use crate::prefab::PrefabError;
use crate::record::{inside, Record};

/// How far [`unpack`] goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unpack {
    /// The prefab's own nodes become ordinary entities; prefabs nested in it
    /// become instances of their own, and a variant becomes an instance of
    /// its base.
    OneLevel,
    /// Everything below becomes ordinary entities.
    Completely,
}

/// The record each entity of the instance now belongs to.
struct Plan {
    /// Instances to make, on these entities.
    instances: Vec<(Entity, Record)>,
    /// Members to write; entities not listed lose their mark.
    members: Vec<(Entity, PrefabMember)>,
}

fn one_level(world: &World, root: Entity) -> Result<Plan, PrefabError> {
    let registry = world.type_registry().ok_or(PrefabError::NoRegistry)?;
    let plan = ClonePlan::new(registry);
    let tree = Tree::read(world, &plan, registry, root, true, HashSet::new())?;
    if !tree.has_top {
        return Err(PrefabError::NotAnInstance(root));
    }
    let record = &tree.slots[0].record;
    let parts: Vec<(Entity, &str)> = (0..tree.roles.len())
        .filter(|&i| matches!(tree.roles[i], Role::Part { slot: 0, .. }))
        .map(|i| (tree.live.entities[i], tree.address[i].as_str()))
        .collect();

    let mut out = Plan {
        instances: Vec::new(),
        members: Vec::new(),
    };
    let member = |prefab: &str, node: &str| PrefabMember {
        prefab: prefab.to_string(),
        node: node.to_string(),
    };
    // Nested prefabs that become instances of their own.
    let base_links: HashSet<&str> = record
        .base
        .iter()
        .flat_map(|b| b.links.iter().map(|(at, _)| at.as_str()))
        .collect();
    let loose: Vec<&(String, Record)> = record
        .links
        .iter()
        .filter(|(at, _)| !base_links.contains(at.as_str()))
        .collect();

    for &(entity, address) in &parts {
        let nested = loose
            .iter()
            .find_map(|(at, sub)| Some((at, sub, inside(at, sub.root(), address)?)));
        if let Some((at, sub, inner)) = nested {
            if sub.position(&inner).is_some() {
                out.members.push((entity, member(&sub.source.name, &inner)));
                if address == at {
                    out.instances.push((entity, sub.clone()));
                }
                continue;
            }
        }
        if let Some(base) = &record.base {
            if base.position(address).is_some() {
                out.members
                    .push((entity, member(&base.source.name, address)));
            }
        }
    }
    if let Some(base) = &record.base {
        out.instances.push((root, base.as_ref().clone()));
    }
    Ok(out)
}

/// Turns the instance `entity` is part of into ordinary entities. Nothing
/// about them but their marks changes, and prefabs placed below it stay as
/// they are unless everything is unpacked.
///
/// # Errors
/// [`PrefabError::NotAnInstance`]; [`PrefabError::NoRegistry`].
pub fn unpack(world: &mut World, entity: Entity, how: Unpack) -> Result<(), PrefabError> {
    let root = instance_root(world, entity).ok_or(PrefabError::NotAnInstance(entity))?;
    let everything: Vec<Entity> = std::iter::once(root)
        .chain(world.descendants(root))
        .collect();
    match how {
        Unpack::Completely => {
            for e in everything {
                world.remove::<PrefabMember>(e);
                world.remove::<PrefabInstance>(e);
            }
        }
        Unpack::OneLevel => {
            let plan = one_level(world, root)?;
            // Placed instances below keep their marks, and so do their nodes.
            let kept: HashSet<Entity> = everything
                .iter()
                .copied()
                .filter(|&e| e != root && world.get::<PrefabInstance>(e).is_some())
                .flat_map(|e| std::iter::once(e).chain(world.descendants(e)))
                .collect();
            for e in everything {
                if !kept.contains(&e) {
                    world.remove::<PrefabMember>(e);
                }
            }
            world.remove::<PrefabInstance>(root);
            for (e, member) in plan.members {
                world.insert(e, member);
            }
            for (e, record) in plan.instances {
                world.insert(e, PrefabInstance::of(&record));
            }
        }
    }
    Ok(())
}
