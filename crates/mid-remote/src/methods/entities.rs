// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "methods/"
// ============================================================================
//! Whole entities: spawn, despawn and reparent.

use mid_reflect::Value;

use crate::bridge;
use crate::jsonrpc::RpcError;
use crate::params::{optional, required, Context, Method, Params};

pub(super) const METHODS: &[Method] = &[
    Method {
        name: "world.spawn_entity",
        summary: "Spawns an entity with the given components.",
        params: &[optional("components")],
        run: spawn,
    },
    Method {
        name: "world.despawn_entity",
        summary: "Despawns an entity (and its children, when the hierarchy is on).",
        params: &[required("entity")],
        run: despawn,
    },
    Method {
        name: "world.reparent_entities",
        summary: "Gives entities a parent, or detaches them when there is none.",
        params: &[required("entities"), optional("parent")],
        run: reparent,
    },
];

fn spawn(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entries = match params.optional("components") {
        Some(value) => Params::object("components", value)?,
        None => &[],
    };
    // Everything checkable is checked before the entity exists.
    let plan = bridge::prepare_insert(context.world, entries)?;
    let entity = context.world.spawn();
    for (component, value) in plan {
        if let Err(e) = component.data.insert(context.world, entity, &value) {
            context.world.despawn(entity);
            return Err(bridge::in_type(&component.name, bridge::component_error(e)));
        }
    }
    Ok(Value::map([("entity", Value::from_u64(entity.as_ffi()))]))
}

fn despawn(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = params.entity(context.world, "entity")?;
    if context.world.despawn(entity) {
        Ok(Value::Null)
    } else {
        Err(bridge::not_alive(entity))
    }
}

fn reparent(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entities = params.entity_list(context.world, "entities")?;
    let parent = match params.optional("parent") {
        Some(_) => Some(params.entity(context.world, "parent")?),
        None => None,
    };
    for &entity in &entities {
        bridge::alive(context.world, entity)?;
    }
    match parent {
        Some(parent) => {
            bridge::alive(context.world, parent)?;
            // Checks every child before it moves any.
            context
                .world
                .add_children(parent, &entities)
                .map_err(bridge::hierarchy_error)?;
        }
        None => {
            for entity in entities {
                context.world.remove_parent(entity);
            }
        }
    }
    Ok(Value::Null)
}
