// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "methods/"
// ============================================================================
//! Prefabs: capture a subtree, hand one over, spawn and remove, and work on
//! what was spawned. A prefab crosses the wire in its JSON form; `.mdix` text
//! is only ever written here, never read.

use mid_ecs::Entity;
use mid_prefab::{ApplyTo, Prefab, PrefabError, PrefabLibrary, Scope, Unpack, WorldPrefabs};
use mid_reflect::Value;

use crate::bridge;
use crate::jsonrpc::{code, RpcError};
use crate::params::{optional, required, Context, Method, Params};

pub(super) const METHODS: &[Method] = &[
    Method {
        name: "world.capture_prefab",
        summary: "Keeps an entity and everything below it as a prefab, and returns it.",
        params: &[required("entity"), required("name"), optional("keep_links")],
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
        name: "world.set_prefab_recording",
        summary:
            "Keeps what is spawned on each instance, which revert and apply need. Off at first.",
        params: &[required("on")],
        run: set_recording,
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
    Method {
        name: "world.prefab_changes",
        summary: "What the instance an entity is part of holds that was not spawned.",
        params: &[required("entity")],
        run: changes,
    },
    Method {
        name: "world.revert_prefab",
        summary: "Puts an instance, one entity of it or one component back as spawned.",
        params: &[required("entity"), optional("scope"), optional("component")],
        run: revert,
    },
    Method {
        name: "world.prefab_apply_targets",
        summary: "The prefabs an instance's changes can be written into.",
        params: &[required("entity"), optional("scope"), optional("component")],
        run: apply_targets,
    },
    Method {
        name: "world.apply_prefab",
        summary: "Writes an instance's changes into a prefab: `own`, `base` or `nested` `at`.",
        params: &[
            required("entity"),
            optional("scope"),
            optional("component"),
            optional("into"),
            optional("at"),
        ],
        run: apply,
    },
    Method {
        name: "world.unpack_prefab",
        summary: "Turns an instance into ordinary entities, one level or `completely`.",
        params: &[required("entity"), optional("completely")],
        run: unpack,
    },
    Method {
        name: "world.save_prefab_variant",
        summary: "Keeps an instance as a variant of its prefab, and returns it.",
        params: &[required("entity"), required("name")],
        run: save_variant,
    },
];

fn prefab_error(error: PrefabError) -> RpcError {
    let message = error.to_string();
    match error {
        PrefabError::NoRegistry => RpcError::new(code::NO_REGISTRY, message),
        PrefabError::NotAlive(entity) => bridge::not_alive(entity),
        PrefabError::NoSuchPrefab(_) | PrefabError::NotAnInstance(_) => {
            RpcError::new(code::NOT_PRESENT, message)
        }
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
    let made = prefab
        .flatten(context.world, context.world.prefabs())
        .map_err(prefab_error)?;
    for node in &made.nodes {
        for (name, _) in &node.components {
            // A name the registry does not know is spawning's to report.
            if let Ok(component) = bridge::component(context.world, name) {
                bridge::storage_matches(context.world, &component)?;
            }
        }
    }
    Ok(())
}

/// The `entity` parameter, which must be alive.
fn live_entity(context: &Context<'_>, params: &Params) -> Result<Entity, RpcError> {
    let entity = params.entity(context.world, "entity")?;
    if context.world.is_alive(entity) {
        Ok(entity)
    } else {
        Err(bridge::not_alive(entity))
    }
}

/// An optional string parameter.
fn text<'a>(params: &'a Params, name: &str) -> Result<Option<&'a str>, RpcError> {
    match params.optional(name) {
        None => Ok(None),
        Some(_) => params.string(name).map(Some),
    }
}

/// `scope` and `component`: all of an instance unless said otherwise.
fn scope(params: &Params, entity: Entity) -> Result<Scope, RpcError> {
    let component = text(params, "component")?;
    let scope = match (text(params, "scope")?.unwrap_or("instance"), component) {
        ("instance", None) => Scope::Instance,
        ("entity", None) => Scope::Entity(entity),
        ("component", Some(name)) => Scope::Component(entity, name.to_string()),
        ("component", None) => {
            return Err(RpcError::invalid_params(
                "missing parameter `component` for the scope `component`",
            ))
        }
        ("instance" | "entity", Some(_)) => {
            return Err(RpcError::invalid_params(
                "`component` goes only with the scope `component`",
            ))
        }
        (other, _) => {
            return Err(RpcError::invalid_params(format!(
                "`scope` is `instance`, `entity` or `component`, not `{other}`"
            )))
        }
    };
    Ok(scope)
}

/// `into` and `at`: the instance's own prefab unless said otherwise.
fn target(params: &Params) -> Result<ApplyTo, RpcError> {
    let at = text(params, "at")?;
    match (text(params, "into")?.unwrap_or("own"), at) {
        ("own", None) => Ok(ApplyTo::Own),
        ("base", None) => Ok(ApplyTo::Base),
        ("nested", Some(at)) => Ok(ApplyTo::Nested(at.to_string())),
        ("nested", None) => Err(RpcError::invalid_params(
            "missing parameter `at` for `nested`",
        )),
        ("own" | "base", Some(_)) => Err(RpcError::invalid_params("`at` goes only with `nested`")),
        (other, _) => Err(RpcError::invalid_params(format!(
            "`into` is `own`, `base` or `nested`, not `{other}`"
        ))),
    }
}

fn capture(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = live_entity(context, params)?;
    let name = params.string("name")?;
    let captured = if params.bool_or("keep_links", false)? {
        let empty = PrefabLibrary::default();
        let library = context.world.prefabs().unwrap_or(&empty);
        library.capture_linked(context.world, entity, name)
    } else {
        Prefab::capture(context.world, entity, name)
    }
    .map_err(prefab_error)?;
    let left_out = captured.unregistered.iter().map(|(node, count)| {
        Value::map([
            ("node", Value::from(node.as_str())),
            ("count", Value::from_u64(*count as u64)),
        ])
    });
    let left_out = Value::List(left_out.collect());
    context
        .world
        .add_prefab(captured.prefab)
        .map_err(prefab_error)?;
    // The one kept, which has its asset ID.
    let mut result = both_forms(kept(context, name)?);
    result.push(("left_out", left_out));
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
    let stale = spawned.stale.iter().map(mid_prefab::Stale::to_value);
    Ok(Value::map([
        ("entity", entity(spawned.root)),
        ("nodes", Value::List(nodes.collect())),
        ("skipped", Value::List(skipped.collect())),
        ("stale", Value::List(stale.collect())),
    ]))
}

fn set_recording(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let on = params.bool_or("on", false)?;
    context.world.set_prefab_recording(on);
    Ok(Value::map([("recording", Value::Bool(on))]))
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

fn changes(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = live_entity(context, params)?;
    let changes = context.world.prefab_changes(entity).map_err(prefab_error)?;
    Ok(changes.to_value())
}

fn count(key: &'static str, count: usize) -> Value {
    Value::map([(key, Value::from_u64(count as u64))])
}

fn revert(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = live_entity(context, params)?;
    let scope = scope(params, entity)?;
    let reverted = context
        .world
        .revert_prefab(entity, &scope)
        .map_err(prefab_error)?;
    Ok(count("reverted", reverted))
}

fn apply_targets(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = live_entity(context, params)?;
    let scope = scope(params, entity)?;
    let targets = context
        .world
        .prefab_apply_targets(entity, &scope)
        .map_err(prefab_error)?;
    let targets = targets.iter().map(ApplyTo::to_value).collect();
    Ok(Value::map([("targets", Value::List(targets))]))
}

fn apply(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = live_entity(context, params)?;
    let scope = scope(params, entity)?;
    let into = target(params)?;
    let applied = context
        .world
        .apply_prefab(entity, &scope, &into)
        .map_err(prefab_error)?;
    Ok(count("applied", applied))
}

fn unpack(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = live_entity(context, params)?;
    let how = if params.bool_or("completely", false)? {
        Unpack::Completely
    } else {
        Unpack::OneLevel
    };
    context
        .world
        .unpack_prefab(entity, how)
        .map_err(prefab_error)?;
    Ok(Value::Null)
}

fn save_variant(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = live_entity(context, params)?;
    let name = params.string("name")?;
    context
        .world
        .save_prefab_variant(entity, name)
        .map_err(prefab_error)?;
    Ok(Value::map(both_forms(kept(context, name)?)))
}
