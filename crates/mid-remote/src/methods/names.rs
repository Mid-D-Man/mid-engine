// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "methods/"
// ============================================================================
//! Names and paths: `world.resolve_path` and `world.entity_path`. Naming an
//! entity is not a method of its own: `mid_name::Name` is a registered
//! component, so the component methods set, read and remove it.

use mid_name::{EntityPath, WorldNames};
use mid_reflect::Value;

use crate::bridge;
use crate::jsonrpc::RpcError;
use crate::params::{required, Context, Method, Params};

pub(super) const METHODS: &[Method] = &[
    Method {
        name: "world.resolve_path",
        summary: "The entity at a path of names: a string like \"Player/Arm\", or a list of names.",
        params: &[required("path")],
        run: resolve_path,
    },
    Method {
        name: "world.entity_path",
        summary:
            "The names from the root down to an entity, or null when it or an ancestor has no name.",
        params: &[required("entity")],
        run: entity_path,
    },
];

/// A path as a list of names, or `null` for none. A list is exact even for a
/// name that contains a `/`, which a string would not be.
pub(crate) fn path_value(path: Option<EntityPath>) -> Value {
    match path {
        Some(path) => Value::List(path.segments().iter().cloned().map(Value::Str).collect()),
        None => Value::Null,
    }
}

fn resolve_path(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let path = params.path("path")?;
    let entity = context
        .world
        .find_by_path(&path)
        .ok_or_else(|| bridge::path_not_found(&path))?;
    Ok(Value::map([("entity", Value::from_u64(entity.as_ffi()))]))
}

fn entity_path(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = params.entity(context.world, "entity")?;
    bridge::alive(context.world, entity)?;
    Ok(path_value(context.world.path_of(entity)))
}
