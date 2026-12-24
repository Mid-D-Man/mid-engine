// crates/mid-geom/src/lib.rs
// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "Modules"
// ============================================================================
//! Geometry primitives for Mid Engine.
//!
//! Organised by dimension (d2 / d3) and domain (shapes, bvh, raycast, planes, transform).
//! All types are re-exported flat from this root.

pub mod d2;
pub mod d3;
pub mod ffi;
pub mod ffi_mesh;

// ── 2D flat re-exports ────────────────────────────────────────────────────────
pub use d2::shapes::{Circle, Rect};
pub use d2::raycast::Ray2;
pub use d2::transform::Transform2D;

// ── 3D flat re-exports ────────────────────────────────────────────────────────
pub use d3::bvh::{BvhNode, DynamicBvh, NULL_NODE};
pub use d3::shapes::{capsule_intersects_aabb, AABB, Capsule, OBB, Sphere};
pub use d3::planes::{Frustum, Plane};
pub use d3::raycast::Ray3;
pub use d3::transform::Transform;

// ── 3D mesh re-exports ────────────────────────────────────────────────────────
pub use d3::mesh::{
    AttrData, AttrType, Attribute, Domain, GeomId, GpuIndices, GpuMeshStreams, Instances,
    InstancesError, Mesh, MeshError, MeshHit, RayCastOptions, Shared, Triangulation,
};
