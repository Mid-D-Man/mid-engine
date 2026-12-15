// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "methods/"
// ============================================================================
//! Whole entities: spawn, despawn, reparent, clone, and disable.

use mid_ecs::{CloneOptions, CloneReport, Entity, SkipReason};
use mid_reflect::Value;

use crate::bridge;
use crate::jsonrpc::RpcError;
use crate::params::{optional, required, wrong_kind, Context, Method, Params};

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
    Method {
        name: "world.clone_entity",
        summary: "Copies an entity, and with `subtree` everything below it, pointing handles between the copies at the copies.",
        params: &[required("entity"), optional("subtree"), optional("parent")],
        run: clone_entity,
    },
    Method {
        name: "world.set_disabled",
        summary: "Disables or enables an entity; queries skip a disabled entity, and the entities below it, unless asked not to.",
        params: &[required("entity"), required("disabled")],
        run: set_disabled,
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

fn set_disabled(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = params.entity(context.world, "entity")?;
    let value = params.value("disabled")?;
    let disabled = value
        .as_bool()
        .ok_or_else(|| wrong_kind("disabled", "a boolean", value))?;
    if context.world.set_disabled(entity, disabled) {
        Ok(Value::Null)
    } else {
        Err(bridge::not_alive(entity))
    }
}

fn clone_entity(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let source = params.entity(context.world, "entity")?;
    let subtree = params.bool_or("subtree", false)?;
    let parent = match params.optional("parent") {
        Some(_) => Some(params.entity(context.world, "parent")?),
        None => None,
    };
    let options = CloneOptions { subtree, parent };
    let report = context
        .world
        .clone_entity(source, &options)
        .map_err(bridge::clone_error)?;
    Ok(clone_report(source, &report))
}

/// `entity` is the copy of the entity asked for, `copies` is every `from` and
/// `to` in the order they were copied, and `skipped` is what was left out.
fn clone_report(source: Entity, report: &CloneReport) -> Value {
    let copy = report.copy_of(source).unwrap_or_else(Entity::dead);
    let copies = report.map.iter().map(|(from, to)| {
        Value::map([
            ("from", Value::from_u64(from.as_ffi())),
            ("to", Value::from_u64(to.as_ffi())),
        ])
    });
    let skipped = report.skipped.iter().map(|s| {
        let mut entries = vec![
            ("entity", Value::from_u64(s.source.as_ffi())),
            (
                "kind",
                Value::from(match s.reason {
                    SkipReason::Unregistered { .. } => "unregistered",
                    SkipReason::NotInDestination { .. } => "not_in_destination",
                    SkipReason::NotToggleableInDestination { .. } => {
                        "not_toggleable_in_destination"
                    }
                    SkipReason::Failed { .. } => "failed",
                }),
            ),
        ];
        match &s.reason {
            SkipReason::Unregistered { count } => {
                entries.push(("count", Value::from_u64(*count as u64)));
            }
            SkipReason::NotInDestination { component }
            | SkipReason::NotToggleableInDestination { component }
            | SkipReason::Failed { component, .. } => {
                entries.push(("component", Value::from(component.as_str())));
            }
        }
        entries.push(("message", Value::from(s.reason.to_string())));
        Value::map(entries)
    });
    Value::map([
        ("entity", Value::from_u64(copy.as_ffi())),
        ("copies", Value::List(copies.collect())),
        ("skipped", Value::List(skipped.collect())),
    ])
}
