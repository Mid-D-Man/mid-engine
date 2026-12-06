// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "methods/"
// ============================================================================
//! Resources by name.

use mid_ecs::ReflectResource;
use mid_reflect::Value;

use crate::bridge;
use crate::jsonrpc::RpcError;
use crate::params::{required, Context, Method, Params};

pub(super) const METHODS: &[Method] = &[
    Method {
        name: "world.list_resources",
        summary: "The registered resource names.",
        params: &[],
        run: list,
    },
    Method {
        name: "world.get_resources",
        summary: "A resource's value.",
        params: &[required("resource")],
        run: get,
    },
    Method {
        name: "world.insert_resources",
        summary: "Adds or replaces a resource.",
        params: &[required("resource"), required("value")],
        run: insert,
    },
    Method {
        name: "world.remove_resources",
        summary: "Removes a resource.",
        params: &[required("resource")],
        run: remove,
    },
    Method {
        name: "world.mutate_resources",
        summary: "Sets one field of a resource, by path.",
        params: &[required("resource"), required("path"), required("value")],
        run: mutate,
    },
];

fn named(context: &Context<'_>, params: &Params) -> Result<ReflectResource, RpcError> {
    bridge::resource(context.world, params.string("resource")?)
}

fn list(context: &mut Context<'_>, _: &Params) -> Result<Value, RpcError> {
    let names = bridge::registry(context.world)?
        .iter()
        .filter(|registration| registration.data::<ReflectResource>().is_some())
        .map(|registration| Value::from(registration.name()))
        .collect();
    Ok(Value::List(names))
}

fn get(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let name = params.string("resource")?;
    let resource = bridge::resource(context.world, name)?;
    let value = resource.get(context.world).ok_or_else(|| {
        bridge::resource_error(mid_ecs::ResourceReflectError::Missing(name.to_string()))
    })?;
    Ok(Value::map([("value", value)]))
}

fn insert(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let resource = named(context, params)?;
    resource
        .insert(context.world, params.value("value")?)
        .map_err(bridge::resource_error)?;
    Ok(Value::Null)
}

fn remove(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let resource = named(context, params)?;
    let removed = resource
        .remove(context.world)
        .map_err(bridge::resource_error)?;
    Ok(Value::map([("removed", Value::Bool(removed))]))
}

fn mutate(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let resource = named(context, params)?;
    let path = params.string("path")?;
    let value = params.value("value")?.clone();
    resource
        .set_path(context.world, path, value)
        .map_err(bridge::resource_error)?;
    Ok(Value::Null)
}
