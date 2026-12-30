// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "lib.rs"
// ============================================================================
//! Prefabs: a subtree of entities kept as data.
//!
//! [`Prefab::capture`] reads an entity and everything below it,
//! [`Prefab::spawn`] makes it again, [`Prefab::to_mdix`] writes the file and
//! [`Prefab::from_mdix`] (feature `dixscript`) reads it. A [`PrefabLibrary`]
//! held by the world names them, which is what the C API and the remote
//! protocol use.
//!
//! ```
//! use mid_ecs::reflect::register_core_components;
//! use mid_ecs::World;
//! use mid_prefab::Prefab;
//! use mid_reflect::TypeRegistry;
//!
//! let mut registry = TypeRegistry::new();
//! register_core_components(&mut registry).unwrap();
//! mid_prefab::register(&mut registry).unwrap();
//! let mut world = World::new();
//! world.set_type_registry(registry);
//!
//! let parent = world.spawn();
//! let child = world.spawn();
//! world.set_parent(child, parent).unwrap();
//!
//! let prefab = Prefab::capture(&world, parent, "Pair").unwrap().prefab;
//! let spawned = prefab.spawn(&mut world, None).unwrap();
//! assert_eq!(world.children(spawned.root).len(), 1);
//! ```

mod capture;
pub mod ffi;
mod library;
#[cfg(feature = "dixscript")]
mod load;
mod member;
mod prefab;
mod scene;
mod spawn;
mod write;

#[cfg(test)]
mod testing;

pub use capture::Captured;
pub use library::{PrefabLibrary, WorldPrefabs};
pub use member::{register, PrefabMember, MEMBER_TYPE};
pub use prefab::{Node, Prefab, PrefabError, FORMAT_VERSION};
pub use scene::{CapturedScene, Scene, SpawnedScene};
pub use spawn::Spawned;
