// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "methods/"
// ============================================================================
//! `world.stats`: [`World::stats`](mid_ecs::World::stats) with registered
//! names where a type has one.

use std::collections::HashMap;

use mid_ecs::{DynTerm, ReflectResource, Storage, World};
use mid_reflect::{TypeRegistry, Value};

use crate::jsonrpc::RpcError;
use crate::params::{Context, Method, Params};

pub(super) const METHODS: &[Method] = &[Method {
    name: "world.stats",
    summary: "Entity, archetype and component counts, the change tick and the present resources.",
    params: &[],
    run: stats,
}];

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
            Value::map([
                ("id", Value::from_u64(u64::from(archetype.id.as_u32()))),
                ("rows", count(archetype.rows)),
                ("components", Value::List(components)),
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
        ("resources".to_string(), Value::List(resources)),
    ];
    #[cfg(feature = "app")]
    if let Some(control) = world.get_resource::<mid_app::PauseControl>() {
        result.push(("pause".to_string(), super::control::state(control)));
    }
    Ok(Value::Map(result))
}
