// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "methods/"
// ============================================================================
//! Prefabs: capture a subtree, hand one over, spawn and remove. A prefab
//! crosses the wire in its JSON form; `.mdix` text is only ever written here,
//! never read.

use mid_ecs::Entity;
use mid_prefab::{Prefab, PrefabError, WorldPrefabs};
use mid_reflect::Value;

use crate::bridge;
use crate::jsonrpc::{code, RpcError};
use crate::params::{optional, required, Context, Method, Params};

pub(super) const METHODS: &[Method] = &[
    Method {
        name: "world.capture_prefab",
        summary: "Keeps an entity and everything below it as a prefab, and returns it.",
        params: &[required("entity"), required("name")],
        run: capture,
    },
    Method {
        name: "world.add_prefab",
        summary: "Keeps a prefab given as JSON, replacing one of the same name.",
        params: &[required("prefab")],
        run: add,
    },
    Method {
        name: "world.spawn_prefab",
        summary: "Spawns a kept prefab by `name`, or one given as `prefab` without keeping it.",
        params: &[optional("name"), optional("prefab"), optional("parent")],
        run: spawn,
    },
    Method {
        name: "world.list_prefabs",
        summary: "The names of the prefabs kept, sorted.",
        params: &[],
        run: list,
    },
    Method {
        name: "world.get_prefab",
        summary: "A kept prefab, as JSON and as `.mdix` text.",
        params: &[required("name")],
        run: get,
    },
    Method {
        name: "world.remove_prefab",
        summary: "Forgets a prefab. Entities spawned from it stay.",
        params: &[required("name")],
        run: remove,
    },
];

fn prefab_error(error: PrefabError) -> RpcError {
    let message = error.to_string();
    match error {
        PrefabError::NoRegistry => RpcError::new(code::NO_REGISTRY, message),
        PrefabError::NotAlive(entity) => bridge::not_alive(entity),
        PrefabError::NoSuchPrefab(_) => RpcError::new(code::NOT_PRESENT, message),
        PrefabError::UnknownComponent { .. } => RpcError::new(code::UNKNOWN_TYPE, message),
        PrefabError::NotSupported(_) => RpcError::new(code::REFUSED, message),
        // `Invalid`, `BadValue`, `Source` and whatever is added later.
        _ => RpcError::new(code::BAD_VALUE, message),
    }
}

/// `{prefab, mdix}`.
fn both_forms(prefab: &Prefab) -> Vec<(&'static str, Value)> {
    vec![
        ("prefab", prefab.to_value()),
        ("mdix", Value::from(prefab.to_mdix())),
    ]
}

fn kept<'a>(context: &'a Context<'_>, name: &str) -> Result<&'a Prefab, RpcError> {
    context
        .world
        .prefabs()
        .and_then(|library| library.get(name))
        .ok_or_else(|| prefab_error(PrefabError::NoSuchPrefab(name.to_string())))
}

/// Refuses what would make spawning panic: a registration that names the other
/// storage from the one this world keeps the type in.
fn storable(context: &Context<'_>, prefab: &Prefab) -> Result<(), RpcError> {
    for node in &prefab.nodes {
        for (name, _) in &node.components {
            // A name the registry does not know is spawning's to report.
            if let Ok(component) = bridge::component(context.world, name) {
                bridge::storage_matches(context.world, &component)?;
            }
        }
    }
    Ok(())
}

fn capture(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = params.entity(context.world, "entity")?;
    let name = params.string("name")?;
    let captured = Prefab::capture(context.world, entity, name).map_err(prefab_error)?;
    let left_out = captured.unregistered.iter().map(|(node, count)| {
        Value::map([
            ("node", Value::from(node.as_str())),
            ("count", Value::from_u64(*count as u64)),
        ])
    });
    let mut result = both_forms(&captured.prefab);
    result.push(("left_out", Value::List(left_out.collect())));
    context
        .world
        .add_prefab(captured.prefab)
        .map_err(prefab_error)?;
    Ok(Value::map(result))
}

fn add(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let prefab = Prefab::from_value(params.value("prefab")?).map_err(prefab_error)?;
    let name = prefab.name.clone();
    let replaced = context
        .world
        .prefabs()
        .is_some_and(|library| library.get(&name).is_some());
    context.world.add_prefab(prefab).map_err(prefab_error)?;
    Ok(Value::map([
        ("name", Value::from(name)),
        ("replaced", Value::Bool(replaced)),
    ]))
}

fn spawn(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let parent = match params.optional("parent") {
        Some(_) => Some(params.entity(context.world, "parent")?),
        None => None,
    };
    let prefab = match (params.optional("name"), params.optional("prefab")) {
        (Some(_), None) => kept(context, params.string("name")?)?.clone(),
        (None, Some(value)) => Prefab::from_value(value).map_err(prefab_error)?,
        _ => return Err(RpcError::invalid_params("give one of `name` and `prefab`")),
    };
    storable(context, &prefab)?;
    let spawned = prefab.spawn(context.world, parent).map_err(prefab_error)?;
    let entity = |e: Entity| Value::from_u64(e.as_ffi());
    let nodes = spawned
        .nodes
        .iter()
        .map(|(id, e)| Value::map([("id", Value::from(id.as_str())), ("entity", entity(*e))]));
    let skipped = spawned.skipped.iter().map(|(id, reason)| {
        Value::map([
            ("node", Value::from(id.as_str())),
            ("message", Value::from(reason.to_string())),
        ])
    });
    Ok(Value::map([
        ("entity", entity(spawned.root)),
        ("nodes", Value::List(nodes.collect())),
        ("skipped", Value::List(skipped.collect())),
    ]))
}

fn list(context: &mut Context<'_>, _: &Params) -> Result<Value, RpcError> {
    let names = context
        .world
        .prefabs()
        .into_iter()
        .flat_map(|library| library.names())
        .map(Value::from)
        .collect();
    Ok(Value::map([("prefabs", Value::List(names))]))
}

fn get(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let prefab = kept(context, params.string("name")?)?;
    Ok(Value::map(both_forms(prefab)))
}

fn remove(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let name = params.string("name")?;
    if context.world.remove_prefab(name) {
        Ok(Value::Null)
    } else {
        Err(prefab_error(PrefabError::NoSuchPrefab(name.to_string())))
    }
}
