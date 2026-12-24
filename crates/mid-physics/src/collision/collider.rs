// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "collision/collider.rs"
// ============================================================================
// crates/mid-physics/src/collision/collider.rs
//! Collision shape variants attached to a [`RigidBody`](crate::body::RigidBody).
//!
//! Built directly on `mid-geom` (`AABB`, `Sphere`, `Capsule`, `OBB`).

use mid_geom::{Capsule, Sphere, AABB};
use mid_math::{Quat, Vec3};

/// Oriented bounding box shape representation compatible with `mid-geom::d3::shapes::obb::OBB`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct WorldObb {
    pub center: Vec3,
    pub half_extents: Vec3,
    pub rotation: Quat,
}

impl WorldObb {
    #[inline]
    pub fn axes(self) -> [Vec3; 3] {
        [
            self.rotation.rotate(Vec3::X),
            self.rotation.rotate(Vec3::Y),
            self.rotation.rotate(Vec3::Z),
        ]
    }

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

    #[inline]
    pub fn bounding_aabb(self) -> AABB {
        let axes = self.axes();
        let ex = axes[0].abs() * self.half_extents.x
            + axes[1].abs() * self.half_extents.y
            + axes[2].abs() * self.half_extents.z;
        AABB::from_center_half_extents(self.center, ex)
    }
}

/// Supported M1 primitive collision shapes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ColliderShape {
    Sphere { radius: f32 },
    /// Capsule aligned along local Y axis (`half_height` = half length of cylindrical spine).
    Capsule { radius: f32, half_height: f32 },
    Box { half_extents: Vec3 },
}

/// Collider component pairing a local-space shape with an optional offset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Collider {
    pub shape: ColliderShape,
    pub offset: Vec3,
    pub is_sensor: bool,
}

impl Collider {
    #[inline]
    pub fn sphere(radius: f32) -> Self {
        Self {
            shape: ColliderShape::Sphere { radius },
            offset: Vec3::ZERO,
            is_sensor: false,
        }
    }

    #[inline]
    pub fn capsule(radius: f32, half_height: f32) -> Self {
        Self {
            shape: ColliderShape::Capsule {
                radius,
                half_height,
            },
            offset: Vec3::ZERO,
            is_sensor: false,
        }
    }

    #[inline]
    pub fn box_half(half_extents: Vec3) -> Self {
        Self {
            shape: ColliderShape::Box { half_extents },
            offset: Vec3::ZERO,
            is_sensor: false,
        }
    }

    /// World-space center of this collider given parent body transform.
    #[inline]
    pub fn world_center(&self, body_pos: Vec3, body_rot: Quat) -> Vec3 {
        body_pos + body_rot.rotate(self.offset)
    }

    /// Tight world-space [`AABB`] used to update `mid-geom`'s `DynamicBvh`.
    #[inline]
    pub fn world_aabb(&self, body_pos: Vec3, body_rot: Quat) -> AABB {
        let center = self.world_center(body_pos, body_rot);
        match self.shape {
            ColliderShape::Sphere { radius } => Sphere::new(center, radius).bounding_aabb(),
            ColliderShape::Capsule {
                radius,
                half_height,
            } => {
                let axis = body_rot.rotate(Vec3::Y) * half_height;
                Capsule::new(center - axis, center + axis, radius).bounding_aabb()
            }
            ColliderShape::Box { half_extents } => WorldObb {
                center,
                half_extents,
                rotation: body_rot,
            }
            .bounding_aabb(),
        }
    }
}
