// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "methods/"
// ============================================================================
//! One entity's components: read, list, insert, remove and edit by name.

use std::any::TypeId;

use mid_ecs::{Children, Entity, ReflectComponent, World};
use mid_reflect::Value;

use crate::bridge;
use crate::jsonrpc::{code, RpcError};
use crate::params::{optional, required, Context, Method, Params};

pub(super) const METHODS: &[Method] = &[
    Method {
        name: "world.get_components",
        summary: "An entity's component values, all or the named ones.",
        params: &[
            required("entity"),
            optional("components"),
            optional("strict"),
        ],
        run: get,
    },
    Method {
        name: "world.list_components",
        summary: "The component names an entity holds, or every registered one.",
        params: &[optional("entity")],
        run: list,
    },
    Method {
        name: "world.insert_components",
        summary: "Adds or replaces components on an entity.",
        params: &[required("entity"), required("components")],
        run: insert,
    },
    Method {
        name: "world.remove_components",
        summary: "Removes components from an entity.",
        params: &[required("entity"), required("components")],
        run: remove,
    },
    Method {
        name: "world.mutate_components",
        summary: "Sets one field of one component, by path.",
        params: &[
            required("entity"),
            required("component"),
            required("path"),
            required("value"),
        ],
        run: mutate,
    },
];

/// What [`snapshot`] read.
pub(crate) struct Snapshot {
    /// `(name, value)` for each component read.
    pub components: Vec<(String, Value)>,
    /// Named components the entity does not hold.
    pub missing: Vec<String>,
    /// Held components with no registration, when all were asked for.
    pub unreflected: Option<usize>,
}

/// Reads `names`, or every reflected component when `None`.
pub(crate) fn snapshot(
    world: &World,
    entity: Entity,
    names: Option<&[String]>,
) -> Result<Snapshot, RpcError> {
    let Some(names) = names else {
        let registry = bridge::registry(world)?;
        let reflection = world
            .reflect_entity(registry, entity)
            .ok_or_else(|| bridge::not_alive(entity))?;
        return Ok(Snapshot {
            components: reflection.components,
            missing: Vec::new(),
            unreflected: Some(reflection.unreflected),
        });
    };
    let wanted = bridge::components(world, names)?;
    bridge::alive(world, entity)?;
    let mut components = Vec::new();
    let mut missing = Vec::new();
    for component in wanted {
        match component.data.get(world, entity) {
            Some(value) => components.push((component.name, value)),
            None => missing.push(component.name),
        }
    }
    Ok(Snapshot {
        components,
        missing,
        unreflected: None,
    })
}

pub(crate) fn name_list(names: Vec<String>) -> Value {
    Value::List(names.into_iter().map(Value::Str).collect())
}

fn get(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = params.entity(context.world, "entity")?;
    let names = params.optional_names("components")?;
    let strict = params.bool_or("strict", false)?;
    let read = snapshot(context.world, entity, names.as_deref())?;
    if strict && !read.missing.is_empty() {
        return Err(RpcError::new(
            code::NOT_PRESENT,
            format!("{entity} lacks {}", read.missing.join(", ")),
        )
        .with_data(Value::map([("missing", name_list(read.missing))])));
    }
    let mut result = vec![
        ("components".to_string(), Value::Map(read.components)),
        ("missing".to_string(), name_list(read.missing)),
    ];
    if let Some(unreflected) = read.unreflected {
        result.push((
            "unreflected".to_string(),
            Value::from_u64(unreflected as u64),
        ));
    }
    Ok(Value::Map(result))
}

fn list(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = match params.optional("entity") {
        Some(_) => Some(params.entity(context.world, "entity")?),
        None => None,
    };
    let world = &*context.world;
    let registry = bridge::registry(world)?;
    if let Some(entity) = entity {
        bridge::alive(world, entity)?;
    }
    let names = registry
        .iter()
        .filter(|registration| {
            registration
                .data::<ReflectComponent>()
                .is_some_and(|data| match entity {
                    Some(entity) => data.contains(world, entity),
                    None => true,
                })
        })
        .map(|registration| registration.name().to_string())
        .collect();
    Ok(name_list(names))
}

fn insert(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = params.entity(context.world, "entity")?;
    let entries = Params::object("components", params.value("components")?)?;
    bridge::alive(context.world, entity)?;
    for (component, value) in bridge::prepare_insert(context.world, entries)? {
        component
            .data
            .insert(context.world, entity, &value)
            .map_err(|e| bridge::in_type(&component.name, bridge::component_error(e)))?;
    }
    Ok(Value::Null)
}

fn remove(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = params.entity(context.world, "entity")?;
    let names = params.names("components")?;
    let components = bridge::components(context.world, &names)?;
    bridge::alive(context.world, entity)?;
    // Before the first removal, so that a refusal removes nothing.
    if let Some(children) = components
        .iter()
        .find(|c| c.type_id == TypeId::of::<Children>())
    {
        return Err(RpcError::new(
            code::REFUSED,
            format!("`{}` is maintained by ChildOf", children.name),
        ));
    }
    let mut removed = Vec::new();
    for component in components {
        match component.data.remove(context.world, entity) {
            Ok(true) => removed.push(component.name),
            Ok(false) => {}
            // A hand-written registration may refuse; say what was already
            // removed.
            Err(e) => {
                return Err(bridge::in_type(&component.name, bridge::component_error(e))
                    .with_data(Value::map([("removed", name_list(removed))])))
            }
        }
    }
    Ok(Value::map([("removed", name_list(removed))]))
}

fn mutate(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = params.entity(context.world, "entity")?;
    let component = bridge::component(context.world, params.string("component")?)?;
    let path = params.string("path")?;
    let value = params.value("value")?.clone();
    component
        .data
        .set_path(context.world, entity, path, value)
        .map_err(bridge::component_error)?;
    Ok(Value::Null)
}
