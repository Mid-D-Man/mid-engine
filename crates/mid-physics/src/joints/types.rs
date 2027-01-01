// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "joints/types.rs"
// ============================================================================
// crates/mid-physics/src/joints/types.rs
//! Generational [`JointHandle`] and constraint descriptors for rigid-body joints.

use mid_math::{Quat, Vec3};

use crate::world::BodyHandle;

/// Generational handle identifying a joint slot in [`crate::PhysicsWorld`].
///
/// Survives removal of other joints because removed slots become tombstones
/// reused via a free-list. Stale handles are rejected by matching `generation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JointHandle {
    pub index: u32,
    pub generation: u32,
}

/// Specific constraint family enforced between two bodies by a [`Joint`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JointKind {
    /// Locks both anchor positions (3 linear DOFs) and relative orientation (3 angular DOFs).
    Fixed {
        local_frame_a: Quat,
        local_frame_b: Quat,
    },
    /// Locks the two world anchor points together while allowing free relative rotation.
    BallSocket,
    /// Enforces a scalar distance (or `[min_length, max_length]` slack range) between anchors.
    ///
    /// `compliance == 0.0` produces a rigid rod/cable; positive values (m/N) soften the constraint.
    Distance {
        rest_length: f32,
        min_length: Option<f32>,
        max_length: Option<f32>,
        compliance: f32,
    },
    /// Revolute hinge: pins anchor positions and keeps `local_axis_a` aligned with `local_axis_b`.
    ///
    /// Optional `[lower_limit, upper_limit]` clamp the signed angle (radians) from
    /// `local_ref_a` to `local_ref_b` about `local_axis_a`.
    Hinge {
        local_axis_a: Vec3,
        local_axis_b: Vec3,
        local_ref_a: Vec3,
        local_ref_b: Vec3,
        lower_limit: Option<f32>,
        upper_limit: Option<f32>,
    },
    /// Slider joint: permits translation only along `local_axis_a` (with optional linear limits)
    /// while locking the 2 perpendicular axes and all 3 relative rotational DOFs.
    Prismatic {
        local_axis_a: Vec3,
        local_frame_a: Quat,
        local_frame_b: Quat,
        lower_limit: Option<f32>,
        upper_limit: Option<f32>,
    },
}

/// Joint connecting two rigid bodies via local-space anchor points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Joint {
    pub body_a: BodyHandle,
    pub body_b: BodyHandle,
    pub local_anchor_a: Vec3,
    pub local_anchor_b: Vec3,
    pub kind: JointKind,
    /// When `false` (default), broadphase contacts between `body_a` and `body_b` are skipped.
    pub collide_connected: bool,
    pub enabled: bool,
}

impl Joint {
    /// Creates a ball-socket (spherical) joint pinning the two local anchors together.
    pub fn ball_socket(
        body_a: BodyHandle,
        body_b: BodyHandle,
        local_anchor_a: Vec3,
        local_anchor_b: Vec3,
    ) -> Self {
        Self {
            body_a,
            body_b,
            local_anchor_a,
            local_anchor_b,
            kind: JointKind::BallSocket,
            collide_connected: false,
            enabled: true,
        }
    }

    /// Creates a fixed (weld) joint locking position and orientation relative to identity frames.
    pub fn fixed(
        body_a: BodyHandle,
        body_b: BodyHandle,
        local_anchor_a: Vec3,
        local_anchor_b: Vec3,
        local_frame_a: Quat,
        local_frame_b: Quat,
    ) -> Self {
        Self {
            body_a,
            body_b,
            local_anchor_a,
            local_anchor_b,
            kind: JointKind::Fixed {
                local_frame_a: local_frame_a.normalize(),
                local_frame_b: local_frame_b.normalize(),
            },
            collide_connected: false,
            enabled: true,
        }
    }

    /// Creates a rigid distance rod maintaining `rest_length` between anchors.
    pub fn distance(
        body_a: BodyHandle,
        body_b: BodyHandle,
        local_anchor_a: Vec3,
        local_anchor_b: Vec3,
        rest_length: f32,
    ) -> Self {
        Self {
            body_a,
            body_b,
            local_anchor_a,
            local_anchor_b,
            kind: JointKind::Distance {
                rest_length: rest_length.max(0.0),
                min_length: None,
                max_length: None,
                compliance: 0.0,
            },
            collide_connected: false,
            enabled: true,
        }
    }

    /// Creates a hinge (revolute) joint rotating freely around `local_axis_a` / `local_axis_b`.
    pub fn hinge(
        body_a: BodyHandle,
        body_b: BodyHandle,
        local_anchor_a: Vec3,
        local_anchor_b: Vec3,
        local_axis_a: Vec3,
        local_axis_b: Vec3,
    ) -> Self {
        let axis_a = local_axis_a.normalize_or(Vec3::Z);
        let axis_b = local_axis_b.normalize_or(Vec3::Z);
        let (ref_a, _) = orthonormal_basis(axis_a);
        let (ref_b, _) = orthonormal_basis(axis_b);
        Self {
            body_a,
            body_b,
            local_anchor_a,
            local_anchor_b,
            kind: JointKind::Hinge {
                local_axis_a: axis_a,
                local_axis_b: axis_b,
                local_ref_a: ref_a,
                local_ref_b: ref_b,
                lower_limit: None,
                upper_limit: None,
            },
            collide_connected: false,
            enabled: true,
        }
    }

    /// Creates a prismatic (slider) joint allowing motion along `local_axis_a`.
    pub fn prismatic(
        body_a: BodyHandle,
        body_b: BodyHandle,
        local_anchor_a: Vec3,
        local_anchor_b: Vec3,
        local_axis_a: Vec3,
    ) -> Self {
        Self {
            body_a,
            body_b,
            local_anchor_a,
            local_anchor_b,
            kind: JointKind::Prismatic {
                local_axis_a: local_axis_a.normalize_or(Vec3::X),
                local_frame_a: Quat::IDENTITY,
                local_frame_b: Quat::IDENTITY,
                lower_limit: None,
                upper_limit: None,
            },
            collide_connected: false,
            enabled: true,
        }
    }
}

/// Returns two unit vectors orthogonal to unit vector `axis` (deterministic branch).
#[inline]
pub fn orthonormal_basis(axis: Vec3) -> (Vec3, Vec3) {
    let ref_vec = if axis.x.abs() < 0.9 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let t1 = axis.cross(ref_vec).normalize_or(Vec3::Z);
    let t2 = axis.cross(t1);
    (t1, t2)
}
