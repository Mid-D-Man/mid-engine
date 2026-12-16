// crates/mid-geom/src/d3/mesh/mod.rs
// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "d3/mesh/mod.rs"
// ============================================================================
//! Polygon meshes: storage, attributes, normals, triangulation, primitives, ray casts,
//! instances and GPU-ready streams.
//!
//! CPU data only. Nothing here touches a GPU or a window; the draw calls that consume the
//! streams and instance lists belong to a render crate (`docs/mid-geom.md`, "Where drawing
//! and instancing belong").

pub mod attribute;
pub mod bounds;
pub mod gpu;
pub mod instances;
// `mesh::mesh` mirrors the crate's one-type-per-file layout (`d3/shapes/aabb.rs`, ...).
#[allow(clippy::module_inception)]
pub mod mesh;
pub mod normals;
pub mod primitives;
pub mod raycast;
pub mod shared;
pub mod triangulate;

#[cfg(test)]
pub(crate) mod test_util;

pub use attribute::{
    AttrData, AttrType, Attribute, Domain, COLOR, MATERIAL_INDEX, SHARP_FACE, UV_MAP,
};
pub use gpu::{GpuIndices, GpuMeshStreams};
pub use instances::{Instances, InstancesError};
pub use mesh::{GeomId, Mesh, MeshError};
pub use raycast::{ray_triangle, MeshHit, RayCastOptions};
pub use shared::Shared;
pub use triangulate::{triangulate_polygon, Triangulation};
