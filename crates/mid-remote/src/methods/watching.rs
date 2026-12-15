// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "methods/"
// ============================================================================
//! Starting and stopping watches. What a watch does afterwards is in
//! [`crate::watch`].

use mid_reflect::Value;

use crate::jsonrpc::RpcError;
use crate::params::{optional, required, Context, Method, Params};

use super::{components, query};

pub(super) const METHODS: &[Method] = &[
    Method {
        name: "world.get_components+watch",
        summary: "Reads an entity's components and notifies when they change.",
        params: &[required("entity"), optional("components")],
        run: watch_entity,
    },
    Method {
        name: "world.query+watch",
        summary: "Runs a query and notifies when its rows change.",
        // No `added`/`changed`/`since` and no `offset`/`limit`: a watch
        // reports changes itself, over every match. `include_disabled` is
        // kept: it decides which entities are matches at all, and a watch
        // reports an entity that is disabled as one that left. So is
        // `include_toggled`, for the same reason: a component switched off
        // makes an entity leave a query that needs it.
        params: &[
            optional("with"),
            optional("without"),
            optional("any_of"),
            optional("select"),
            optional("has"),
            optional("include_disabled"),
            optional("include_toggled"),
        ],
        run: watch_query,
    },
    Method {
        name: "world.unwatch",
        summary: "Stops a watch.",
        params: &[required("watch")],
        run: unwatch,
    },
];

fn watch_entity(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let entity = params.entity(context.world, "entity")?;
    let names = params.optional_names("components")?;
    let read = components::snapshot(context.world, entity, names.as_deref())?;
    let id = context
        .state
        .watches
        .watch_entity(entity, names, read.components.clone())?;
    Ok(Value::map([
        ("watch", Value::from_u64(id)),
        ("components", Value::Map(read.components)),
        ("missing", components::name_list(read.missing)),
    ]))
}

fn watch_query(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let parsed = query::parse(params)?;
    let response = query::run(context.world, &parsed)?;
    let mut result = match response.to_value() {
        Value::Map(entries) => entries,
        other => vec![("rows".to_string(), other)],
    };
    let id = context.state.watches.watch_query(parsed, response.rows)?;
    result.insert(0, ("watch".to_string(), Value::from_u64(id)));
    Ok(Value::Map(result))
}

fn unwatch(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let id = params.u64_value("watch")?;
    Ok(Value::map([(
        "removed",
        Value::Bool(context.state.watches.remove(id)),
    )]))
}
