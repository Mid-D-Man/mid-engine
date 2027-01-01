// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-storage.md, section "lib.rs"
// ============================================================================
//! What a Mid Engine project keeps on disk.
//!
//! A folder with a [`PROJECT_FILE`] is a project ([`ProjectRoot`]). Files inside it are named by
//! [`ProjectPath`], written with [`write_atomic`] and, for `.mdix`, read through `mdix::read`
//! (feature `dixscript`), which refuses a file that reaches outside its own text.
//!
//! [`AssetId`] is the name a file is known by when it is renamed or moved.
//!
//! Using the engine as a library needs none of this.
//!
//! ```
//! use mid_storage::{Project, ProjectPath};
//!
//! let mut project = Project::new("my game")?;
//! project.start_scene = Some(ProjectPath::new("scenes/main.scene.mdix")?);
//! assert!(project.to_mdix()?.contains("start_scene = \"scenes/main.scene.mdix\""));
//! # Ok::<(), mid_storage::StorageError>(())
//! ```

mod atomic;
mod error;
mod id;
pub mod mdix;
mod path;
mod project;
mod root;

#[cfg(test)]
mod testing;

pub use atomic::write_atomic;
pub use error::StorageError;
pub use id::{AssetId, ParseAssetIdError};
pub use path::ProjectPath;
pub use project::{Project, FORMAT_VERSION, SCENE_SUFFIX};
pub use root::{ProjectRoot, CACHE_DIR, PROJECT_FILE};
