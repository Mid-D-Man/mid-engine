// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-name.md, section "lib.rs"
// ============================================================================
//! Names for entities, and lookup by path.
//!
//! - [`Name`] is a Sparse Shell component holding a non-empty string and its
//!   hash. Naming or renaming an entity never changes its archetype.
//! - [`EntityPath`] is a list of names, written `Player/Arm` as text or as a
//!   list of strings.
//! - [`WorldNames`] adds `spawn_named`, `set_name`, `name_of`, `remove_name`,
//!   `find_by_path`, `find_child_by_path` and `path_of` to [`World`].
//! - [`register_name`] makes `Name` readable and writable through the
//!   reflection layer, which is how the remote protocol reaches it.
//! - The C API (`mid_name_*`) works on a `mid_ecs` world handle.
//!
//! ```
//! use mid_ecs::World;
//! use mid_name::{EntityPath, WorldNames};
//!
//! let mut world = World::new();
//! let player = world.spawn_named("Player").unwrap();
//! let arm = world.spawn_named("Arm").unwrap();
//! world.set_parent(arm, player).unwrap();
//!
//! assert_eq!(world.name_of(arm), Some("Arm"));
//! let path = EntityPath::parse("Player/Arm").unwrap();
//! assert_eq!(world.find_by_path(&path), Some(arm));
//! ```
//!
//! [`World`]: mid_ecs::World

pub mod ffi;
mod name;
mod path;
mod reflect;
mod world;

pub use name::{Name, NameError};
pub use path::{EntityPath, PathError};
pub use reflect::{register_name, NAME_TYPE};
pub use world::WorldNames;
