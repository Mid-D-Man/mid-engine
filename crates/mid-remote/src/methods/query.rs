// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "methods/"
// ============================================================================
//! `world.query`: the parameters are a
//! [`ReflectQuery`](mid_ecs::ReflectQuery) and two more, `name` and
//! `with_path`, which belong to this method and not to the query type; the
//! result is its response.

use std::any::TypeId;

use mid_ecs::{Entity, QueryError, QueryResponse, QueryRow, ReflectComponent, ReflectQuery, World};
use mid_name::WorldNames;
use mid_reflect::{TypeRegistry, Value};

use crate::bridge;
use crate::jsonrpc::RpcError;
use crate::methods::names::path_value;
use crate::params::{optional, wrong_kind, Context, Method, Params};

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
        optional("include_disabled"),
        optional("include_toggled"),
        optional("name"),
        optional("with_path"),
    ],
    run: query,
}];

/// The two parameters `world.query` reads itself.
const OWN: [&str; 2] = ["name", "with_path"];

/// Reads `params` as a query. `name` and `with_path` are not part of it, and
/// are left out; `world.query+watch` has neither, so for it nothing is.
pub(crate) fn parse(params: &Params) -> Result<ReflectQuery, RpcError> {
    ReflectQuery::from_value(&params.to_value_without(&OWN)).map_err(bridge::query_error)
}

pub(crate) fn run(world: &World, query: &ReflectQuery) -> Result<QueryResponse, RpcError> {
    world
        .reflect_query(bridge::registry(world)?, query)
        .map_err(bridge::query_error)
}

/// What `world.query` adds to a [`ReflectQuery`].
struct Extras {
    /// Keep only entities whose `mid_name::Name` is exactly this.
    name: Option<String>,
    /// Put each row's path in the row.
    with_path: bool,
}

fn extras(params: &Params) -> Result<Extras, RpcError> {
    let name = match params.optional("name") {
        None => None,
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| wrong_kind("name", "a string", value))?;
            if text.is_empty() {
                return Err(RpcError::invalid_params(
                    "`name` cannot be empty: no entity has an empty name",
                ));
            }
            Some(text.to_owned())
        }
    };
    Ok(Extras {
        name,
        with_path: params.bool_or("with_path", false)?,
    })
}

fn query(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let extras = extras(params)?;
    let parsed = parse(params)?;
    let world: &World = context.world;
    let response = match &extras.name {
        None => run(world, &parsed)?,
        Some(name) => run_named(world, &parsed, name)?,
    };
    Ok(response_value(world, &response, extras.with_path))
}

/// The response as a value, with each row's `path` after its `entity` when
/// asked for.
fn response_value(world: &World, response: &QueryResponse, with_path: bool) -> Value {
    let mut value = response.to_value();
    if !with_path {
        return value;
    }
    if let Value::Map(entries) = &mut value {
        if let Some((_, Value::List(rows))) = entries.iter_mut().find(|(key, _)| key == "rows") {
            for (row, source) in rows.iter_mut().zip(&response.rows) {
                if let Value::Map(fields) = row {
                    let path = path_value(world.path_of(source.entity));
                    fields.insert(1, ("path".to_string(), path));
                }
            }
        }
    }
    value
}

/// A component column of a query: its registered name and how to read it.
struct Column<'r> {
    name: &'r str,
    type_id: TypeId,
    data: &'r ReflectComponent,
}

/// `names` resolved in the registry, a name once however often it is written
/// (the first occurrence, as `reflect_query` keeps them).
fn columns<'r>(registry: &'r TypeRegistry, names: &[String]) -> Result<Vec<Column<'r>>, RpcError> {
    let mut kept: Vec<Column<'r>> = Vec::with_capacity(names.len());
    for name in names {
        let registration = registry
            .get(name)
            .ok_or_else(|| bridge::query_error(QueryError::UnknownComponent(name.clone())))?;
        let data = registration
            .data::<ReflectComponent>()
            .ok_or_else(|| bridge::query_error(QueryError::NotAComponent(name.clone())))?;
        if !kept.iter().any(|c| c.name == registration.name()) {
            kept.push(Column {
                name: registration.name(),
                type_id: registration.type_id(),
                data,
            });
        }
    }
    Ok(kept)
}

/// `query` narrowed to the entities named exactly `name`.
///
/// `reflect_query` cannot filter by name (`Name` is a Sparse Shell component
/// of another crate), so this runs in three steps and reads values only for
/// the rows that are returned:
///
/// 1. the whole query with no rows, which refuses a bad request in
///    `reflect_query`'s own order and reads nothing;
/// 2. the same match with no `select` and no `has`, unpaged, whose entities
///    are filtered by name (`total` is how many pass);
/// 3. offset and limit on what passed, and the values of those rows only.
fn run_named(world: &World, query: &ReflectQuery, name: &str) -> Result<QueryResponse, RpcError> {
    run(
        world,
        &ReflectQuery {
            offset: 0,
            limit: Some(0),
            ..query.clone()
        },
    )?;
    let all = run(
        world,
        &ReflectQuery {
            select: Vec::new(),
            has: Vec::new(),
            offset: 0,
            limit: None,
            ..query.clone()
        },
    )?;
    let matched: Vec<Entity> = all
        .rows
        .iter()
        .map(|row| row.entity)
        .filter(|&entity| world.name_of(entity) == Some(name))
        .collect();

    let registry = bridge::registry(world)?;
    let select = columns(registry, &query.select)?;
    let has = columns(registry, &query.has)?;
    // A component that is off is absent here as it is in `reflect_query`,
    // unless the request named its type in `include_toggled`.
    let lifted = columns(registry, &query.include_toggled)?;
    let visible = |column: &Column<'_>, entity: Entity| {
        lifted.iter().any(|l| l.name == column.name)
            || world.is_component_enabled_by_type(entity, column.type_id) != Some(false)
    };
    let rows = matched
        .iter()
        .skip(query.offset)
        .take(query.limit.unwrap_or(usize::MAX))
        .map(|&entity| QueryRow {
            entity,
            components: select
                .iter()
                .filter(|column| visible(column, entity))
                .filter_map(|column| {
                    column
                        .data
                        .get(world, entity)
                        .map(|value| (column.name.to_string(), value))
                })
                .collect(),
            has: has
                .iter()
                .map(|column| {
                    (
                        column.name.to_string(),
                        visible(column, entity) && column.data.contains(world, entity),
                    )
                })
                .collect(),
        })
        .collect();
    Ok(QueryResponse {
        total: matched.len(),
        rows,
    })
}
