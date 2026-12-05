// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "methods/"
// ============================================================================
//! `world.query`: the parameters are a
//! [`ReflectQuery`](mid_ecs::ReflectQuery) and the result its response.

use mid_ecs::{QueryResponse, ReflectQuery, World};
use mid_reflect::Value;

use crate::bridge;
use crate::jsonrpc::RpcError;
use crate::params::{optional, Context, Method, Params};

pub(super) const METHODS: &[Method] = &[Method {
    name: "world.query",
    summary: "Entities matching a query by component name, with the selected values.",
    params: &[
        optional("with"),
        optional("without"),
        optional("any_of"),
        optional("added"),
        optional("changed"),
        optional("since"),
        optional("select"),
        optional("has"),
        optional("offset"),
        optional("limit"),
    ],
    run: query,
}];

/// Reads `params` as a query and runs it.
pub(crate) fn parse(params: &Params) -> Result<ReflectQuery, RpcError> {
    ReflectQuery::from_value(&params.to_value()).map_err(bridge::query_error)
}

pub(crate) fn run(world: &World, query: &ReflectQuery) -> Result<QueryResponse, RpcError> {
    world
        .reflect_query(bridge::registry(world)?, query)
        .map_err(bridge::query_error)
}

fn query(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    Ok(run(context.world, &parse(params)?)?.to_value())
}
