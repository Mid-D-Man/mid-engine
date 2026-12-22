// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "methods/"
// ============================================================================
//! `world.stats`: [`World::stats`](mid_ecs::World::stats) with registered
//! names where a type has one, and `world.changed_tables`: which tables the
//! change stamps (gap 13, docs/mid-ecs-table-changes.md) say were touched
//! after a tick.

use std::collections::HashMap;

use mid_ecs::{DynTerm, ReflectResource, Storage, Tick, World};
use mid_reflect::{TypeRegistry, Value};

use crate::jsonrpc::RpcError;
use crate::params::{optional, wrong_kind, Context, Method, Params};

pub(super) const METHODS: &[Method] = &[
    Method {
        name: "world.stats",
        summary: "Entity, archetype and component counts, the change tick, each table's change stamps and the present resources.",
        params: &[],
        run: stats,
    },
    Method {
        name: "world.changed_tables",
        summary: "The tables (archetypes) where a row entered, left or was toggled, or a column was added to or changed, after `since` (default 0).",
        params: &[optional("since")],
        run: changed_tables,
    },
];

/// Registered names by component id. The two storages number their
/// components separately, so each has its own map.
struct Names<'r> {
    core: HashMap<u32, &'r str>,
    shell: HashMap<u32, &'r str>,
}

fn names<'r>(world: &World, registry: Option<&'r TypeRegistry>) -> Names<'r> {
    let mut names = Names {
        core: HashMap::new(),
        shell: HashMap::new(),
    };
    for registration in registry.into_iter().flat_map(TypeRegistry::iter) {
        if let DynTerm::Core(id) = world.dyn_term(registration.type_id(), Storage::Core) {
            names.core.insert(id.as_u32(), registration.name());
        }
        if let DynTerm::Shell(id) = world.dyn_term(registration.type_id(), Storage::Shell) {
            names.shell.insert(id.as_u32(), registration.name());
        }
    }
    names
}

fn count(n: usize) -> Value {
    Value::from_u64(n as u64)
}

fn tick_value(tick: Tick) -> Value {
    Value::from_u64(u64::from(tick.get()))
}

/// The registered name of one of `archetype`'s components, else the
/// compiler's name for the type (what `world.stats` lists in `components`).
fn display_name<'a>(
    names: &Names<'a>,
    archetype: &mid_ecs::ArchetypeStats,
    component: mid_ecs::ComponentId,
) -> &'a str {
    names
        .core
        .get(&component.as_u32())
        .copied()
        .or_else(|| {
            archetype
                .components()
                .find(|(id, _)| *id == component)
                .map(|(_, rust_name)| rust_name)
        })
        .unwrap_or("<unregistered>")
}

/// `since`, a tick, as `world.query` reads it: a non-negative integer that
/// fits a `u32`; missing or `null` is 0.
fn since(params: &Params) -> Result<Tick, RpcError> {
    let Some(value) = params.optional("since") else {
        return Ok(Tick::new(0));
    };
    let count = value
        .as_u64()
        .ok_or_else(|| wrong_kind("since", "a non-negative integer", value))?;
    let tick = u32::try_from(count)
        .map_err(|_| RpcError::invalid_params(format!("`since` must be at most {}", u32::MAX)))?;
    Ok(Tick::new(tick))
}

/// `world.changed_tables`: one entry per table with something to report,
/// in archetype id order.
///
/// - `structure`: a row entered or left, or a toggleable component of one of
///   its rows was switched, after `since`. Exact.
/// - `added`: the components of a column that may hold a value inserted after
///   `since`. A hint, not a list of rows: the stamp is conservative.
/// - `changed`: the same for inserted *or* changed (so it lists every
///   `added` component too). A mutable query that wrote nothing still marks
///   its columns; `world.query` with `changed` names the rows.
///
/// A table that is not listed provably has nothing to report. `since` is read
/// as `world.query` reads it, against `tick` in the result, so a client keeps
/// the `tick` it was told and passes it next time.
fn changed_tables(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let since = since(params)?;
    let world = &*context.world;
    let names = names(world, world.type_registry());
    let stats = world.stats();

    let tables = stats
        .archetypes
        .iter()
        .filter_map(|archetype| {
            let id = archetype.id;
            let structure = world.archetype_structure_changed(id, since) == Some(true);
            let listed = |added_only: bool| -> Vec<Value> {
                archetype
                    .stamps
                    .columns
                    .iter()
                    .filter(|column| {
                        let dirty = if added_only {
                            world.static_component_table_added(id, column.component, since)
                        } else {
                            world.static_component_table_changed(id, column.component, since)
                        };
                        dirty == Some(true)
                    })
                    .map(|column| Value::from(display_name(&names, archetype, column.component)))
                    .collect()
            };
            let (added, changed) = (listed(true), listed(false));
            if !structure && added.is_empty() && changed.is_empty() {
                return None;
            }
            Some(Value::map([
                ("id", Value::from_u64(u64::from(id.as_u32()))),
                ("structure", Value::Bool(structure)),
                ("added", Value::List(added)),
                ("changed", Value::List(changed)),
            ]))
        })
        .collect();

    Ok(Value::map([
        ("tick", tick_value(world.change_tick())),
        ("since", tick_value(since)),
        ("tables", Value::List(tables)),
    ]))
}

fn stats(context: &mut Context<'_>, _: &Params) -> Result<Value, RpcError> {
    let world = &*context.world;
    let registry = world.type_registry();
    let names = names(world, registry);
    let stats = world.stats();

    let archetypes = stats
        .archetypes
        .iter()
        .map(|archetype| {
            let components = archetype
                .components()
                .map(|(id, rust_name)| {
                    Value::from(names.core.get(&id.as_u32()).copied().unwrap_or(rust_name))
                })
                .collect();
            let columns = archetype
                .stamps
                .columns
                .iter()
                .map(|column| {
                    Value::map([
                        (
                            "component",
                            Value::from(display_name(&names, archetype, column.component)),
                        ),
                        ("added", tick_value(column.added)),
                        ("changed", tick_value(column.changed)),
                    ])
                })
                .collect();
            Value::map([
                ("id", Value::from_u64(u64::from(archetype.id.as_u32()))),
                ("rows", count(archetype.rows)),
                ("components", Value::List(components)),
                ("structure", tick_value(archetype.stamps.structure)),
                ("columns", Value::List(columns)),
            ])
        })
        .collect();
    let shell = stats
        .shell
        .iter()
        .map(|component| {
            let name = names
                .shell
                .get(&component.id.as_u32())
                .copied()
                .unwrap_or(component.name);
            Value::map([
                ("name", Value::from(name)),
                ("entities", count(component.entities)),
            ])
        })
        .collect();
    let resources = registry
        .into_iter()
        .flat_map(TypeRegistry::iter)
        .filter(|registration| {
            registration
                .data::<ReflectResource>()
                .is_some_and(|data| data.contains(world))
        })
        .map(|registration| Value::from(registration.name()))
        .collect();

    #[cfg_attr(not(feature = "app"), allow(unused_mut))]
    let mut result = vec![
        (
            "tick".to_string(),
            Value::from_u64(u64::from(world.change_tick().get())),
        ),
        ("entities".to_string(), count(stats.entities)),
        ("archetypes".to_string(), Value::List(archetypes)),
        ("shell".to_string(), Value::List(shell)),
        ("observers".to_string(), count(stats.observers)),
        ("resources".to_string(), Value::List(resources)),
    ];
    #[cfg(feature = "app")]
    if let Some(control) = world.get_resource::<mid_app::PauseControl>() {
        result.push(("pause".to_string(), super::control::state(control)));
    }
    Ok(Value::Map(result))
}
