// crates/mid-physics/src/collision/ccd.rs
// Added by Mid Engine (Apache-2.0): opt-in swept-shape CCD helpers (Step 4).
//! Continuous Collision Detection (CCD) helpers built on `mid-parry` shape casts.
//!
//! Used by [`crate::PhysicsWorld`] only when at least one awake dynamic body has
//! [`crate::RigidBody::ccd_enabled`] set to `true` — zero overhead for scenes that
//! do not opt in.

use mid_geom::AABB;
use mid_math::{Quat, Vec3};

use crate::collision::collider::{Collider, ColliderShape};

/// Slight back-off applied to the computed time of impact so the clamped body
/// stops just outside the entry face rather than touching with zero margin.
pub const CCD_SKIN_FRACTION: f32 = 0.999;

/// Result of a single swept-shape continuous collision hit resolved by the world.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CcdHit {
    /// Body index of the swept dynamic body.
    pub body_a: u32,
    /// Body index of the impacted body.
    pub body_b: u32,
    /// Normalized time of impact within the tick (`[0.0, 1.0)`).
    pub time_of_impact: f32,
    /// World-space contact normal pointing outward from `body_a` toward `body_b`.
    pub normal: Vec3,
}

/// Returns the smallest half-extent / radius of `collider` used to skip CCD sweeps
/// for bodies that moved less than half their thickness in a tick.
#[inline]
pub fn ccd_min_extent(collider: &Collider) -> f32 {
    match collider.shape {
        ColliderShape::Sphere { radius } => radius,
        ColliderShape::Capsule {
            radius,
            half_height,
        } => radius.min(half_height + radius),
        ColliderShape::Box { half_extents } => {
            half_extents.x.min(half_extents.y).min(half_extents.z)
        }
    }
}

/// Computes a conservative world-space [`AABB`] enclosing `collider` at both
/// `(start_pos, start_rot)` and `(end_pos, end_rot)`.
#[inline]
pub fn swept_aabb(
    collider: &Collider,
    start_pos: Vec3,
    start_rot: Quat,
    end_pos: Vec3,
    end_rot: Quat,
) -> AABB {
    let a = collider.world_aabb(start_pos, start_rot);
    let b = collider.world_aabb(end_pos, end_rot);
    AABB::new(
        Vec3::new(
            a.min.x.min(b.min.x),
            a.min.y.min(b.min.y),
            a.min.z.min(b.min.z),
        ),
        Vec3::new(
            a.max.x.max(b.max.x),
            a.max.y.max(b.max.y),
            a.max.z.max(b.max.z),
        ),
    )
}
