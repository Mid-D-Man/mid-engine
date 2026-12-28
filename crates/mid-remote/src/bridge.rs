// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "bridge.rs"
// ============================================================================
//! What the methods share: finding types by name in the world's registry,
//! refusing what would panic or half-apply, and turning the reflection
//! layer's errors into error objects.

use std::any::TypeId;

use mid_ecs::{
    ChildOf, CloneError, ComponentReflectError, DynTerm, Entity, HierarchyError, QueryError,
    ReflectComponent, ReflectResource, ResourceReflectError, Storage, ToggleError, World,
};
use mid_name::EntityPath;
use mid_reflect::{ErrorKind, ReflectError, Registration, TypeRegistry, Value};

use crate::jsonrpc::{code, RpcError};

/// A registered component, copied out of the registry so the world can be
/// changed while it is held.
pub(crate) struct Component {
    pub name: String,
    pub type_id: TypeId,
    pub data: ReflectComponent,
}

pub(crate) fn registry(world: &World) -> Result<&TypeRegistry, RpcError> {
    world
        .type_registry()
        .ok_or_else(|| RpcError::new(code::NO_REGISTRY, "the world holds no type registry"))
}

fn registration<'a>(registry: &'a TypeRegistry, name: &str) -> Result<&'a Registration, RpcError> {
    registry.get(name).ok_or_else(|| {
        RpcError::new(
            code::UNKNOWN_TYPE,
            format!("no type registered as `{name}`"),
        )
    })
}

pub(crate) fn component(world: &World, name: &str) -> Result<Component, RpcError> {
    let registration = registration(registry(world)?, name)?;
    let data = registration.data::<ReflectComponent>().ok_or_else(|| {
        RpcError::new(
            code::WRONG_KIND,
            format!("`{name}` is registered, but not as a component"),
        )
    })?;
    Ok(Component {
        name: registration.name().to_string(),
        type_id: registration.type_id(),
        data: data.clone(),
    })
}

pub(crate) fn components(world: &World, names: &[String]) -> Result<Vec<Component>, RpcError> {
    names.iter().map(|name| component(world, name)).collect()
}

pub(crate) fn resource(world: &World, name: &str) -> Result<ReflectResource, RpcError> {
    let registration = registration(registry(world)?, name)?;
    registration
        .data::<ReflectResource>()
        .cloned()
        .ok_or_else(|| {
            RpcError::new(
                code::WRONG_KIND,
                format!("`{name}` is registered, but not as a resource"),
            )
        })
}

pub(crate) fn alive(world: &World, entity: Entity) -> Result<(), RpcError> {
    if world.is_alive(entity) {
        Ok(())
    } else {
        Err(not_alive(entity))
    }
}

pub(crate) fn not_alive(entity: Entity) -> RpcError {
    RpcError::new(code::ENTITY_NOT_ALIVE, format!("{entity} is not alive"))
        .with_data(Value::map([("entity", Value::from_u64(entity.as_ffi()))]))
}

/// A path that leads to no entity. `data.path` is the path as a list of names,
/// which is exact even when a name contains a `/`.
pub(crate) fn path_not_found(path: &EntityPath) -> RpcError {
    RpcError::new(code::PATH_NOT_FOUND, format!("no entity at path `{path}`")).with_data(
        Value::map([(
            "path",
            crate::methods::names::path_value(Some(path.clone())),
        )]),
    )
}

/// Refuses a write that the world would answer with a panic: a world keeps a
/// component type in one storage for life, and this registration may name the
/// other one.
pub(crate) fn storage_matches(world: &World, component: &Component) -> Result<(), RpcError> {
    let (other, held) = match component.data.storage() {
        Storage::Core => (Storage::Shell, "Sparse Shell"),
        Storage::Shell => (Storage::Core, "Archetype Core"),
    };
    if world.dyn_term(component.type_id, other) == DynTerm::Unseen {
        return Ok(());
    }
    Err(RpcError::new(
        code::REFUSED,
        format!(
            "`{}` is held in the {held} by this world, and its registration says otherwise",
            component.name
        ),
    ))
}

/// Resolves and checks every `{name: value}` before anything is changed:
/// each name is a component, no storage conflict, each value builds its type.
/// `ChildOf` comes first, because it is the one insert the world itself can
/// still refuse (a cycle, a dead parent). Then what is required comes before
/// what requires it, so a given value is there before the requirement would
/// fill in a default.
pub(crate) fn prepare_insert(
    world: &World,
    entries: &[(String, Value)],
) -> Result<Vec<(Component, Value)>, RpcError> {
    let mut plan = Vec::with_capacity(entries.len());
    for (name, value) in entries {
        let component = component(world, name)?;
        storage_matches(world, &component)?;
        registry(world)?
            .construct(name, value)
            .map_err(|e| in_type(name, value_error(e)))?;
        plan.push((component, value.clone()));
    }
    // Stable: among equals the order given is kept. A type that requires
    // another requires everything it does and itself, so it has the higher
    // count.
    plan.sort_by_cached_key(|(component, _)| {
        (
            component.type_id != TypeId::of::<ChildOf>(),
            world.required_type_ids(component.type_id).count(),
        )
    });
    Ok(plan)
}

/// Says which type an error is about, when a request named several.
pub(crate) fn in_type(name: &str, mut error: RpcError) -> RpcError {
    error.message = format!("`{name}`: {}", error.message);
    error
}

pub(crate) fn value_error(error: ReflectError) -> RpcError {
    // `Unsupported` is a type that cannot be built from a value at all
    // (`Children`), which no other value would fix.
    let code = match error.kind {
        ErrorKind::Unsupported(_) => code::REFUSED,
        _ => code::BAD_VALUE,
    };
    RpcError::new(code, error.to_string())
}

pub(crate) fn hierarchy_error(error: HierarchyError) -> RpcError {
    match error {
        HierarchyError::NotAlive(entity) => not_alive(entity),
        other => RpcError::new(code::REFUSED, other.to_string()),
    }
}

pub(crate) fn component_error(error: ComponentReflectError) -> RpcError {
    let message = error.to_string();
    match error {
        ComponentReflectError::NotAlive(entity) => not_alive(entity),
        ComponentReflectError::UnknownComponent(_) => RpcError::new(code::UNKNOWN_TYPE, message),
        ComponentReflectError::NotAComponent(_) => RpcError::new(code::WRONG_KIND, message),
        ComponentReflectError::Missing { .. } => RpcError::new(code::NOT_PRESENT, message),
        ComponentReflectError::Refused { .. } => RpcError::new(code::REFUSED, message),
        ComponentReflectError::Value(e) => value_error(e),
        ComponentReflectError::Hierarchy(e) => hierarchy_error(e),
    }
}

/// A refused `set_component_enabled`: `component` is the name the request used.
pub(crate) fn toggle_error(entity: Entity, component: &str, error: ToggleError) -> RpcError {
    match error {
        ToggleError::NotAlive => not_alive(entity),
        ToggleError::NotPresent => {
            RpcError::new(code::NOT_PRESENT, format!("{entity} lacks `{component}`"))
        }
        ToggleError::NotToggleable | ToggleError::StructuralType => {
            RpcError::new(code::REFUSED, format!("`{component}`: {error}"))
        }
    }
}

pub(crate) fn clone_error(error: CloneError) -> RpcError {
    match error {
        CloneError::NoRegistry => RpcError::new(code::NO_REGISTRY, error.to_string()),
        CloneError::SourceNotAlive(entity) | CloneError::ParentNotAlive(entity) => {
            not_alive(entity)
        }
    }
}

pub(crate) fn resource_error(error: ResourceReflectError) -> RpcError {
    let message = error.to_string();
    match error {
        ResourceReflectError::UnknownType(_) => RpcError::new(code::UNKNOWN_TYPE, message),
        ResourceReflectError::NotAResource(_) => RpcError::new(code::WRONG_KIND, message),
        ResourceReflectError::Missing(_) => RpcError::new(code::NOT_PRESENT, message),
        ResourceReflectError::Refused { .. } => RpcError::new(code::REFUSED, message),
        ResourceReflectError::Value(e) => value_error(e),
    }
}

pub(crate) fn query_error(error: QueryError) -> RpcError {
    let message = error.to_string();
    match error {
        QueryError::UnknownComponent(_) => RpcError::new(code::UNKNOWN_TYPE, message),
        QueryError::NotAComponent(_) => RpcError::new(code::WRONG_KIND, message),
        QueryError::NoRegistry => RpcError::new(code::NO_REGISTRY, message),
        QueryError::ShellHasNoTicks(_) | QueryError::Spec(_) => RpcError::invalid_params(message),
    }
}
