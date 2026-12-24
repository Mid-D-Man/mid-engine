// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "OBB and capsule_intersects_aabb (obb.rs)"
// ============================================================================
// crates/mid-geom/src/d3/shapes/obb.rs
//! Oriented bounding box (OBB) for rotated rigid-body collision checks.
//!
//! Zero external dependencies; uses `mid_math::{Vec3, Quat}` directly.

use mid_math::{Quat, Vec3};

use super::aabb::AABB;

/// 3D oriented bounding box defined by center, half-extents, and orientation.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct OBB {
    pub center: Vec3,
    pub half_extents: Vec3,
    pub rotation: Quat,
}

impl OBB {
    #[inline]
    pub fn new(center: Vec3, half_extents: Vec3, rotation: Quat) -> Self {
        Self {
            center,
            half_extents,
            rotation,
        }
    }

    /// Creates an axis-aligned OBB from an [`AABB`].
    #[inline]
    pub fn from_aabb(aabb: AABB) -> Self {
        Self::new(aabb.center(), aabb.extents(), Quat::IDENTITY)
    }

    /// Returns the three orthonormal world-space local axes `(X, Y, Z)`.
    #[inline]
    pub fn axes(self) -> [Vec3; 3] {
        [
            self.rotation.rotate(Vec3::X),
            self.rotation.rotate(Vec3::Y),
            self.rotation.rotate(Vec3::Z),
        ]
    }

    /// Closest point on or inside this OBB to world-space point `p`.
    #[inline]
    pub fn closest_point(self, p: Vec3) -> Vec3 {
        let local = self.rotation.conjugate().rotate(p - self.center);
        let clamped = Vec3::new(
            local.x.clamp(-self.half_extents.x, self.half_extents.x),
            local.y.clamp(-self.half_extents.y, self.half_extents.y),
            local.z.clamp(-self.half_extents.z, self.half_extents.z),
        );
        self.center + self.rotation.rotate(clamped)
    }

    /// Conservative world-space [`AABB`] enclosing this rotated box.
    #[inline]
    pub fn bounding_aabb(self) -> AABB {
        let axes = self.axes();
        let ex = axes[0].abs() * self.half_extents.x
            + axes[1].abs() * self.half_extents.y
            + axes[2].abs() * self.half_extents.z;
        AABB::from_center_half_extents(self.center, ex)
    }

    /// Returns the 8 world-space corner points of this OBB.
    pub fn corners(self) -> [Vec3; 8] {
        let axes = self.axes();
        let ux = axes[0] * self.half_extents.x;
        let uy = axes[1] * self.half_extents.y;
        let uz = axes[2] * self.half_extents.z;
        [
            self.center - ux - uy - uz,
            self.center + ux - uy - uz,
            self.center - ux + uy - uz,
            self.center + ux + uy - uz,
            self.center - ux - uy + uz,
            self.center + ux - uy + uz,
            self.center - ux + uy + uz,
            self.center + ux + uy + uz,
        ]
    }
}

/// Tests whether a [`Capsule`](super::Capsule) intersects an [`AABB`].
///
/// Samples closest points between the capsule segment and the clamped box
/// region using three fast refinement iterations — exact enough for gameplay
/// and branch-lean on 32-bit ARM.
pub fn capsule_intersects_aabb(capsule: &super::Capsule, aabb: &AABB) -> bool {
    let mid = (capsule.base + capsule.tip) * 0.5;
    let mut on_box = aabb.closest_point(mid);
    let mut on_seg = capsule.closest_point_on_axis(on_box);

    for _ in 0..3 {
        on_box = aabb.closest_point(on_seg);
        on_seg = capsule.closest_point_on_axis(on_box);
    }

    (on_seg - on_box).length_sq() <= capsule.radius * capsule.radius
}
