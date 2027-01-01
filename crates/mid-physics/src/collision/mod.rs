// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "collision/"
// ============================================================================
//! Collider shape descriptors and deterministic narrowphase contact manifolds.

pub mod ccd;
pub mod collider;
pub mod narrowphase;
pub mod parry_adapter;

pub use ccd::{ccd_min_extent, swept_aabb, CcdHit, CCD_SKIN_FRACTION};
pub use collider::{Collider, ColliderShape, WorldObb};
pub use narrowphase::{generate_manifold, ContactManifold, ContactPoint, MAX_MANIFOLD_POINTS};
pub use parry_adapter::{
    aabb_from_parry, aabb_to_parry, capsule_to_parry, collider_to_parry, obb_to_parry,
    parry_cast_shapes, parry_contact, parry_distance, parry_intersects, parry_project_point,
    parry_ray_cast, parry_world_aabb, sphere_to_parry, ParryColliderShape,
};
