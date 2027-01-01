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
//! A prefab may be a variant of another, or have others nested in it, and
//! holds only what it changes: [`Override`]s. A spawned instance can be
//! compared with what was spawned ([`changes`]), put back ([`revert()`]),
//! written into a prefab ([`PrefabLibrary::apply`]), saved as a variant or
//! turned into ordinary entities ([`unpack()`]).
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

mod apply;
mod capture;
mod compose;
pub mod ffi;
mod instance;
mod library;
#[cfg(test)]
mod linked_tests;
mod live;
#[cfg(feature = "dixscript")]
mod load;
mod member;
mod prefab;
mod record;
mod reference;
mod resolve;
mod revert;
mod scene;
mod spawn;
mod unpack;
mod write;

#[cfg(test)]
mod testing;

pub use apply::ApplyTo;
pub use capture::Captured;
pub use instance::{changes, instance_root, Changes, Scope};
pub use library::{PrefabLibrary, WorldPrefabs};
pub use member::{register, PrefabInstance, PrefabMember, INSTANCE_TYPE, MEMBER_TYPE};
pub use mid_storage::AssetId;
pub use prefab::{Node, Prefab, PrefabError, FORMAT_VERSION};
pub use reference::{Change, Override, PrefabRef};
pub use resolve::{Stale, StaleKind};
pub use revert::revert;
pub use scene::{CapturedScene, Scene, SpawnedScene};
pub use spawn::{Flattened, Spawned};
pub use unpack::{unpack, Unpack};
