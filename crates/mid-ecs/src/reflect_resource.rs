// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-reflect.md, section "reflect_resource.rs"
// ============================================================================
//! Resources by name (feature `reflect`).
//!
//! The component bridge in [`crate::reflect`] reads and writes components
//! through a [`TypeRegistry`]; this is the same thing for resources. A type
//! registered with [`register_resource`] can then be read, written, inserted
//! and removed by its registered name with [`Value`]s.
//!
//! One type may be registered as a component and as a resource: the two are
//! separate in a `World`, and so are their registrations.
//!
//! ```
//! use mid_ecs::reflect_resource::register_resource;
//! use mid_ecs::World;
//! use mid_reflect::{impl_reflect_struct, TypeRegistry, Value};
//!
//! struct Score {
//!     points: u32,
//! }
//! impl_reflect_struct!("game::Score" => Score { points: u32 });
//!
//! let mut registry = TypeRegistry::new();
//! register_resource::<Score>(&mut registry).unwrap();
//!
//! let mut world = World::new();
//! world.insert_resource(Score { points: 1 });
//! world
//!     .set_reflected_resource_path(&registry, "game::Score", "points", Value::from(7u64))
//!     .unwrap();
//! assert_eq!(world.get_resource::<Score>().unwrap().points, 7);
//! ```

use std::fmt;

use mid_reflect::{Reflect, ReflectError, RegistryError, TypeRegistry, Value};

use crate::world::World;

/// Why a resource operation by name did not happen. Nothing was changed.
#[derive(Debug, Clone, PartialEq)]
pub enum ResourceReflectError {
    /// No type is registered under this name.
    UnknownType(String),
    /// The type is registered, but not as a resource.
    NotAResource(String),
    /// The world holds no resource of this type.
    Missing(String),
    /// The registration does not allow this operation.
    Refused {
        /// The resource's registered name.
        resource: String,
        /// Why.
        reason: &'static str,
    },
    /// The value does not fit the type, or the field path does not exist.
    Value(ReflectError),
}

impl fmt::Display for ResourceReflectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ResourceReflectError::UnknownType(name) => write!(f, "no type registered as `{name}`"),
            ResourceReflectError::NotAResource(name) => {
                write!(f, "`{name}` is registered, but not as a resource")
            }
            ResourceReflectError::Missing(name) => {
                write!(f, "the world holds no `{name}` resource")
            }
            ResourceReflectError::Refused { resource, reason } => {
                write!(f, "`{resource}` cannot be changed this way: {reason}")
            }
            ResourceReflectError::Value(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ResourceReflectError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ResourceReflectError::Value(e) => Some(e),
            _ => None,
        }
    }
}

impl From<ReflectError> for ResourceReflectError {
    fn from(e: ReflectError) -> Self {
        ResourceReflectError::Value(e)
    }
}

/// Whether the world holds the resource.
pub type ResourceContainsFn = fn(&World) -> bool;
/// The resource's current value, if the world holds it.
pub type ResourceGetFn = fn(&World) -> Option<Value>;
/// Replaces the value of a resource the world already holds.
pub type ResourceApplyFn = fn(&mut World, &Value) -> Result<(), ResourceReflectError>;
/// Stores the resource, replacing any the world holds.
pub type ResourceInsertFn = fn(&mut World, &Value) -> Result<(), ResourceReflectError>;
/// Removes the resource; `true` if there was one.
pub type ResourceRemoveFn = fn(&mut World) -> Result<bool, ResourceReflectError>;

/// How one resource type is reached by name. Stored in a [`TypeRegistry`]
/// next to the type's description; [`register_resource`] puts it there.
#[derive(Clone)]
pub struct ReflectResource {
    name: String,
    contains: ResourceContainsFn,
    get: ResourceGetFn,
    apply: ResourceApplyFn,
    insert: ResourceInsertFn,
    remove: ResourceRemoveFn,
}

impl fmt::Debug for ReflectResource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReflectResource")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

fn resource_name<T: Reflect>() -> String {
    T::info()
        .map(|info| info.name)
        .unwrap_or_else(|| std::any::type_name::<T>().to_string())
}

fn apply_typed<T: Reflect>(world: &mut World, value: &Value) -> Result<(), ResourceReflectError> {
    if !world.contains_resource::<T>() {
        return Err(ResourceReflectError::Missing(resource_name::<T>()));
    }
    // Built first: `get_resource_mut` stamps the resource changed, which a
    // refused value must not do.
    let new = T::from_value(value)?;
    if let Some(slot) = world.get_resource_mut::<T>() {
        *slot = new;
    }
    Ok(())
}

fn insert_typed<T: Reflect>(world: &mut World, value: &Value) -> Result<(), ResourceReflectError> {
    let new = T::from_value(value)?;
    world.insert_resource(new);
    Ok(())
}

impl ReflectResource {
    /// The ordinary bridge for `T`: every operation goes to the world's
    /// typed resource calls.
    pub fn of<T: Reflect>() -> Self {
        Self {
            name: resource_name::<T>(),
            contains: |world| world.contains_resource::<T>(),
            get: |world| world.get_resource::<T>().map(T::to_value),
            apply: apply_typed::<T>,
            insert: insert_typed::<T>,
            remove: |world| Ok(world.remove_resource::<T>().is_some()),
        }
    }

    /// A bridge with its own functions, for a resource that needs more than
    /// a plain read and write (one that must not be removed, say). `insert`
    /// and `apply` must leave the world unchanged when they return an error.
    pub fn new(
        name: impl Into<String>,
        contains: ResourceContainsFn,
        get: ResourceGetFn,
        apply: ResourceApplyFn,
        insert: ResourceInsertFn,
        remove: ResourceRemoveFn,
    ) -> Self {
        Self {
            name: name.into(),
            contains,
            get,
            apply,
            insert,
            remove,
        }
    }

    /// The registered name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether the world holds this resource.
    pub fn contains(&self, world: &World) -> bool {
        (self.contains)(world)
    }

    /// The current value, if the world holds the resource.
    pub fn get(&self, world: &World) -> Option<Value> {
        (self.get)(world)
    }

    /// Replaces the value of a resource the world holds.
    ///
    /// # Errors
    /// [`ResourceReflectError::Missing`], or the value does not fit.
    pub fn apply(&self, world: &mut World, value: &Value) -> Result<(), ResourceReflectError> {
        (self.apply)(world, value)
    }

    /// Stores the resource, replacing any the world holds.
    ///
    /// # Errors
    /// The value does not fit, or the registration refuses.
    pub fn insert(&self, world: &mut World, value: &Value) -> Result<(), ResourceReflectError> {
        (self.insert)(world, value)
    }

    /// Removes the resource; `true` if there was one.
    ///
    /// # Errors
    /// The registration refuses.
    pub fn remove(&self, world: &mut World) -> Result<bool, ResourceReflectError> {
        (self.remove)(world)
    }

    /// Replaces one field, named by a [`Value::set_path`] path such as
    /// `volume.music`.
    ///
    /// # Errors
    /// [`ResourceReflectError::Missing`], a path that does not exist, or a
    /// value that does not fit. Nothing is changed then.
    pub fn set_path(
        &self,
        world: &mut World,
        path: &str,
        new: Value,
    ) -> Result<(), ResourceReflectError> {
        let mut current = self
            .get(world)
            .ok_or_else(|| ResourceReflectError::Missing(self.name.clone()))?;
        current.set_path(path, new)?;
        self.apply(world, &current)
    }
}

/// Registers `T`'s description and makes it reachable as a resource.
///
/// # Errors
/// [`RegistryError::NameConflict`] if another type already has `T`'s name.
pub fn register_resource<T: Reflect>(registry: &mut TypeRegistry) -> Result<(), RegistryError> {
    register_resource_with::<T>(registry, ReflectResource::of::<T>())
}

/// [`register_resource`] with a bridge of the caller's own
/// ([`ReflectResource::new`]).
///
/// # Errors
/// [`RegistryError::NameConflict`] if another type already has `T`'s name.
pub fn register_resource_with<T: Reflect>(
    registry: &mut TypeRegistry,
    data: ReflectResource,
) -> Result<(), RegistryError> {
    registry.register::<T>()?;
    registry.insert_data::<T, _>(data);
    Ok(())
}

fn lookup<'r>(
    registry: &'r TypeRegistry,
    name: &str,
) -> Result<&'r ReflectResource, ResourceReflectError> {
    let registration = registry
        .get(name)
        .ok_or_else(|| ResourceReflectError::UnknownType(name.to_string()))?;
    registration
        .data::<ReflectResource>()
        .ok_or_else(|| ResourceReflectError::NotAResource(name.to_string()))
}

impl World {
    /// The value of the resource registered as `name`.
    ///
    /// # Errors
    /// [`ResourceReflectError::UnknownType`], [`ResourceReflectError::NotAResource`]
    /// or [`ResourceReflectError::Missing`].
    pub fn reflect_resource(
        &self,
        registry: &TypeRegistry,
        name: &str,
    ) -> Result<Value, ResourceReflectError> {
        lookup(registry, name)?
            .get(self)
            .ok_or_else(|| ResourceReflectError::Missing(name.to_string()))
    }

    /// Stores the resource registered as `name`, built from `value`.
    ///
    /// # Errors
    /// An unknown or non-resource name, or a value that does not fit.
    pub fn insert_reflected_resource(
        &mut self,
        registry: &TypeRegistry,
        name: &str,
        value: &Value,
    ) -> Result<(), ResourceReflectError> {
        lookup(registry, name)?.insert(self, value)
    }

    /// Replaces the value of a resource the world already holds.
    ///
    /// # Errors
    /// As [`Self::insert_reflected_resource`], or
    /// [`ResourceReflectError::Missing`].
    pub fn apply_reflected_resource(
        &mut self,
        registry: &TypeRegistry,
        name: &str,
        value: &Value,
    ) -> Result<(), ResourceReflectError> {
        lookup(registry, name)?.apply(self, value)
    }

    /// Removes the resource registered as `name`; `true` if there was one.
    ///
    /// # Errors
    /// An unknown or non-resource name, or the registration refuses.
    pub fn remove_reflected_resource(
        &mut self,
        registry: &TypeRegistry,
        name: &str,
    ) -> Result<bool, ResourceReflectError> {
        lookup(registry, name)?.remove(self)
    }

    /// Replaces one field of a resource ([`ReflectResource::set_path`]).
    ///
    /// # Errors
    /// As [`Self::apply_reflected_resource`], or a path that does not exist.
    pub fn set_reflected_resource_path(
        &mut self,
        registry: &TypeRegistry,
        name: &str,
        path: &str,
        new: Value,
    ) -> Result<(), ResourceReflectError> {
        lookup(registry, name)?.set_path(self, path, new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reflect::{register_component, ReflectComponent};
    use crate::tick::ChangeTracker;

    #[derive(Debug, Clone, PartialEq)]
    struct Score {
        points: u32,
        label: String,
    }
    mid_reflect::impl_reflect_struct!("test::Score" => Score { points: u32, label: String });

    #[derive(Debug, Clone, PartialEq)]
    struct Unregistered(u32);
    mid_reflect::impl_reflect_newtype!("test::Unregistered" => Unregistered(u32));

    fn registry() -> TypeRegistry {
        let mut registry = TypeRegistry::new();
        register_resource::<Score>(&mut registry).unwrap();
        registry
    }

    fn score(points: u32) -> Score {
        Score {
            points,
            label: "a".to_string(),
        }
    }

    fn value(points: u64) -> Value {
        Value::map([("points", Value::from(points)), ("label", Value::from("a"))])
    }

    #[test]
    fn insert_get_and_remove_by_name() {
        let registry = registry();
        let mut world = World::new();
        assert_eq!(
            world.reflect_resource(&registry, "test::Score"),
            Err(ResourceReflectError::Missing("test::Score".to_string()))
        );

        world
            .insert_reflected_resource(&registry, "test::Score", &value(3))
            .unwrap();
        assert_eq!(world.get_resource::<Score>(), Some(&score(3)));
        assert_eq!(
            world.reflect_resource(&registry, "test::Score"),
            Ok(value(3))
        );

        assert_eq!(
            world.remove_reflected_resource(&registry, "test::Score"),
            Ok(true)
        );
        assert_eq!(
            world.remove_reflected_resource(&registry, "test::Score"),
            Ok(false)
        );
        assert!(!world.contains_resource::<Score>());
    }

    #[test]
    fn insert_replaces_what_is_there() {
        let registry = registry();
        let mut world = World::new();
        world.insert_resource(score(1));
        world
            .insert_reflected_resource(&registry, "test::Score", &value(2))
            .unwrap();
        assert_eq!(world.get_resource::<Score>(), Some(&score(2)));
    }

    #[test]
    fn apply_needs_the_resource_to_be_there() {
        let registry = registry();
        let mut world = World::new();
        assert_eq!(
            world.apply_reflected_resource(&registry, "test::Score", &value(2)),
            Err(ResourceReflectError::Missing("test::Score".to_string()))
        );
        assert!(!world.contains_resource::<Score>());

        world.insert_resource(score(1));
        world
            .apply_reflected_resource(&registry, "test::Score", &value(2))
            .unwrap();
        assert_eq!(world.get_resource::<Score>(), Some(&score(2)));
    }

    #[test]
    fn set_path_changes_one_field() {
        let registry = registry();
        let mut world = World::new();
        world.insert_resource(score(1));
        world
            .set_reflected_resource_path(&registry, "test::Score", "points", Value::from(9u64))
            .unwrap();
        assert_eq!(world.get_resource::<Score>(), Some(&score(9)));
    }

    #[test]
    fn a_refused_value_changes_and_stamps_nothing() {
        let registry = registry();
        let mut world = World::new();
        world.insert_resource(score(1));
        world.increment_change_tick();
        let mut tracker = ChangeTracker::new();
        tracker.update(&world);
        world.increment_change_tick();

        let bad = Value::map([("points", Value::from("no"))]);
        assert!(matches!(
            world.apply_reflected_resource(&registry, "test::Score", &bad),
            Err(ResourceReflectError::Value(_))
        ));
        assert!(matches!(
            world.insert_reflected_resource(&registry, "test::Score", &bad),
            Err(ResourceReflectError::Value(_))
        ));
        assert!(matches!(
            world.set_reflected_resource_path(
                &registry,
                "test::Score",
                "nothing",
                Value::from(1u64)
            ),
            Err(ResourceReflectError::Value(_))
        ));
        assert_eq!(world.get_resource::<Score>(), Some(&score(1)));
        assert!(!world.resource_changed::<Score>(&tracker));
    }

    #[test]
    fn names_are_checked() {
        let mut registry = registry();
        register_component::<Unregistered>(&mut registry).unwrap();
        let world = World::new();
        assert_eq!(
            world.reflect_resource(&registry, "test::Nothing"),
            Err(ResourceReflectError::UnknownType(
                "test::Nothing".to_string()
            ))
        );
        assert_eq!(
            world.reflect_resource(&registry, "test::Unregistered"),
            Err(ResourceReflectError::NotAResource(
                "test::Unregistered".to_string()
            ))
        );
    }

    #[test]
    fn one_type_can_be_a_component_and_a_resource() {
        let mut registry = registry();
        register_component::<Score>(&mut registry).unwrap();
        let data = registry.get("test::Score").unwrap();
        assert!(data.data::<ReflectComponent>().is_some());
        assert!(data.data::<ReflectResource>().is_some());

        let mut world = World::new();
        let e = world.spawn();
        world.insert_static(e, score(1));
        world.insert_resource(score(2));
        assert_eq!(
            world.reflect_component(&registry, e, "test::Score"),
            Ok(value(1))
        );
        assert_eq!(
            world.reflect_resource(&registry, "test::Score"),
            Ok(value(2))
        );
    }

    #[test]
    fn a_custom_bridge_can_refuse() {
        let mut registry = TypeRegistry::new();
        let data = ReflectResource::new(
            "test::Score",
            |world| world.contains_resource::<Score>(),
            |world| world.get_resource::<Score>().map(Score::to_value),
            apply_typed::<Score>,
            insert_typed::<Score>,
            |_| {
                Err(ResourceReflectError::Refused {
                    resource: "test::Score".to_string(),
                    reason: "it is always there",
                })
            },
        );
        register_resource_with::<Score>(&mut registry, data).unwrap();
        let mut world = World::new();
        world.insert_resource(score(1));
        let error = world
            .remove_reflected_resource(&registry, "test::Score")
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "`test::Score` cannot be changed this way: it is always there"
        );
        assert!(world.contains_resource::<Score>());
    }
}
