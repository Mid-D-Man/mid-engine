// Added by Mid Engine (Apache-2.0): modular 3D f32 C-ABI boundary layer (FFI Step 2).
//! Modular C-ABI boundary layer for `mid-parry` (3D `f32`).
//!
//! All exported functions follow the workspace FFI status convention:
//! `0` (`MID_PARRY_OK`) on success, negative values on error (`-1` null pointer,
//! `-2` invalid argument, `-3` internal panic, `-4` unsupported query).

#![allow(unsafe_code)]

use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::bounding_volume::Aabb;
use crate::math::{Pose, Vector};
use mid_math::ffi::{CQuat, CVec3};
use mid_math::Quat;

pub mod point;
pub mod queries;
pub mod ray;
pub mod shapes;
pub mod sweep;

pub use point::CPointProjection;
pub use queries::CContact;
pub use ray::{CRay3, CRayHit};
pub use shapes::{CBall, CCapsule, CCone, CCuboid, CCylinder};
pub use sweep::{CShapeCastHit, MidParryCastStatus};

/// Status codes returned by `mid_parry_*` C-ABI functions.
///
/// `-1` and `-3` intentionally match `mid_ecs.h`, `mid_net.h`, and `mid_geom.h`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MidParryStatus {
    /// Call succeeded.
    Ok = 0,
    /// A required pointer argument was null.
    NullPointer = -1,
    /// A numeric argument was non-finite, negative where disallowed, or zero-length.
    InvalidArgument = -2,
    /// An unexpected panic was caught before unwinding across the C ABI boundary.
    InternalPanic = -3,
    /// The requested shape pair query is not supported.
    Unsupported = -4,
}

/// C-ABI 3D rigid pose (`translation` + unit `rotation` quaternion).
///
/// Matches `mid_math::ffi::{CVec3, CQuat}` (32 bytes, 4-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CPose3 {
    /// World-space translation.
    pub translation: CVec3,
    /// Orientation quaternion `(x, y, z, w)`.
    pub rotation: CQuat,
}

impl CPose3 {
    /// Returns the identity pose.
    #[inline]
    pub const fn identity() -> Self {
        Self {
            translation: CVec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                _pad: 0.0,
            },
            rotation: CQuat {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                w: 1.0,
            },
        }
    }
}

/// C-ABI 3D axis-aligned bounding box (`mins` <= `maxs`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CAabb3 {
    /// Minimum corner `(x, y, z, _pad)`.
    pub mins: CVec3,
    /// Maximum corner `(x, y, z, _pad)`.
    pub maxs: CVec3,
}

impl From<Aabb> for CAabb3 {
    #[inline]
    fn from(aabb: Aabb) -> Self {
        Self {
            mins: CVec3::from(aabb.mins),
            maxs: CVec3::from(aabb.maxs),
        }
    }
}

/// Reads a shared reference from a raw pointer, returning `NullPointer` if null.
///
/// # Safety
/// If `ptr` is non-null, it must be properly aligned and point to an initialized `T`
/// valid for reads for the duration of `'a`.
#[inline]
pub(crate) unsafe fn read_ref<'a, T>(ptr: *const T) -> Result<&'a T, i32> {
    if ptr.is_null() {
        return Err(MidParryStatus::NullPointer as i32);
    }
    // SAFETY: Caller guarantees non-null `ptr` is aligned and initialized for reads.
    Ok(unsafe { &*ptr })
}

/// Checks that an output pointer is non-null.
#[inline]
pub(crate) fn check_out<T>(ptr: *mut T) -> Result<*mut T, i32> {
    if ptr.is_null() {
        Err(MidParryStatus::NullPointer as i32)
    } else {
        Ok(ptr)
    }
}

/// Writes `value` to a validated non-null output pointer.
///
/// # Safety
/// `ptr` must be non-null, properly aligned, and valid for writes of `T`.
#[inline]
pub(crate) unsafe fn write_out<T>(ptr: *mut T, value: T) {
    // SAFETY: Caller validated `ptr` is non-null and writable for `T`.
    unsafe {
        ptr.write(value);
    }
}

/// Validates a `CVec3` and converts it to `Vector`, rejecting NaN/infinity.
#[inline]
pub(crate) fn validate_vec3(v: CVec3) -> Result<Vector, i32> {
    let out = Vector::from(v);
    if out.is_finite() {
        Ok(out)
    } else {
        Err(MidParryStatus::InvalidArgument as i32)
    }
}

/// Validates a `CAabb3`, rejecting non-finite bounds or inverted corners (`mins > maxs`).
#[inline]
pub(crate) fn validate_aabb(a: &CAabb3) -> Result<Aabb, i32> {
    let mins = validate_vec3(a.mins)?;
    let maxs = validate_vec3(a.maxs)?;
    if mins.x > maxs.x || mins.y > maxs.y || mins.z > maxs.z {
        return Err(MidParryStatus::InvalidArgument as i32);
    }
    Ok(Aabb::new(mins, maxs))
}

/// Validates a `CPose3` and converts it to `Pose`, normalizing the quaternion.
#[inline]
pub(crate) fn validate_pose(p: &CPose3) -> Result<Pose, i32> {
    let translation = validate_vec3(p.translation)?;
    let q = Quat::from(p.rotation);
    if !q.is_finite() || q.length_sq() <= 1e-12 {
        return Err(MidParryStatus::InvalidArgument as i32);
    }
    Ok(Pose::from_parts(translation, q.normalize()))
}

/// Validates that a scalar dimension (radius or half-extent) is finite and non-negative.
#[inline]
pub(crate) fn validate_non_negative(value: f32) -> Result<f32, i32> {
    if value.is_finite() && value >= 0.0 {
        Ok(if value == 0.0 { 0.0 } else { value })
    } else {
        Err(MidParryStatus::InvalidArgument as i32)
    }
}

/// Runs an FFI body inside `catch_unwind`, mapping panics to `InternalPanic`.
#[inline]
pub(crate) fn catch_ffi<F>(f: F) -> i32
where
    F: FnOnce() -> Result<(), i32>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => MidParryStatus::Ok as i32,
        Ok(Err(code)) => code,
        Err(_) => MidParryStatus::InternalPanic as i32,
    }
}
