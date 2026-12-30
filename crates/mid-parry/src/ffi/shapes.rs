// Added by Mid Engine (Apache-2.0): C-ABI shape structs and AABB exports (FFI Step 1).
//! C-ABI primitive 3D shape descriptors and AABB queries.

#![allow(unsafe_code)]

use crate::bounding_volume::BoundingVolume;
use crate::shape::{Ball, Capsule, Cone, Cuboid, Cylinder, Shape};
use mid_math::ffi::CVec3;

use super::{
    catch_ffi, check_out, read_ref, validate_aabb, validate_non_negative, validate_pose,
    validate_vec3, write_out, CAabb3, CPose3, MidParryStatus,
};

/// C-ABI 3D sphere shape descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CBall {
    /// Sphere radius (`>= 0`).
    pub radius: f32,
}

/// C-ABI Y-aligned 3D capsule shape descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CCapsule {
    /// Half the length of the central cylindrical spine along local Y (`>= 0`).
    pub half_height: f32,
    /// Radius of the cylinder and hemispherical end caps (`>= 0`).
    pub radius: f32,
}

/// C-ABI 3D cuboid (box) shape descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CCuboid {
    /// Half-extents along local X, Y, Z (`>= 0` each).
    pub half_extents: CVec3,
}

/// C-ABI Y-aligned 3D cylinder shape descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CCylinder {
    /// Half the cylinder height along local Y (`>= 0`).
    pub half_height: f32,
    /// Radius of the cylinder (`>= 0`).
    pub radius: f32,
}

/// C-ABI Y-aligned 3D cone shape descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CCone {
    /// Half the cone height along local Y (`>= 0`).
    pub half_height: f32,
    /// Base radius of the cone (`>= 0`).
    pub radius: f32,
}

#[inline]
pub(crate) fn validate_ball(b: &CBall) -> Result<Ball, i32> {
    Ok(Ball::new(validate_non_negative(b.radius)?))
}

#[inline]
pub(crate) fn validate_capsule(c: &CCapsule) -> Result<Capsule, i32> {
    let half_height = validate_non_negative(c.half_height)?;
    let radius = validate_non_negative(c.radius)?;
    Ok(Capsule::new_y(half_height, radius))
}

#[inline]
pub(crate) fn validate_cuboid(c: &CCuboid) -> Result<Cuboid, i32> {
    let h = validate_vec3(c.half_extents)?;
    if h.x < 0.0 || h.y < 0.0 || h.z < 0.0 {
        return Err(MidParryStatus::InvalidArgument as i32);
    }
    Ok(Cuboid::new(h))
}

#[inline]
pub(crate) fn validate_cylinder(c: &CCylinder) -> Result<Cylinder, i32> {
    let half_height = validate_non_negative(c.half_height)?;
    let radius = validate_non_negative(c.radius)?;
    Ok(Cylinder::new(half_height, radius))
}

#[inline]
pub(crate) fn validate_cone(c: &CCone) -> Result<Cone, i32> {
    let half_height = validate_non_negative(c.half_height)?;
    let radius = validate_non_negative(c.radius)?;
    Ok(Cone::new(half_height, radius))
}

/// Tests whether two 3D AABBs overlap (`*out_intersects` is set to `1` or `0`).
///
/// # Safety
/// Non-null pointers `a`, `b`, and `out_intersects` must be properly aligned and valid
/// for reads/writes of their respective types.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_aabb_intersects(
    a: *const CAabb3,
    b: *const CAabb3,
    out_intersects: *mut i32,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let a = validate_aabb(unsafe { read_ref(a)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let b = validate_aabb(unsafe { read_ref(b)? })?;
        let out = check_out(out_intersects)?;
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, i32::from(a.intersects(&b))) };
        Ok(())
    })
}

/// Computes the world-space AABB of a posed `CBall`.
///
/// # Safety
/// Non-null pointers `pose`, `ball`, and `out_aabb` must be properly aligned and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_ball_aabb(
    pose: *const CPose3,
    ball: *const CBall,
    out_aabb: *mut CAabb3,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pose = validate_pose(unsafe { read_ref(pose)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let ball = validate_ball(unsafe { read_ref(ball)? })?;
        let out = check_out(out_aabb)?;
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, CAabb3::from(ball.compute_aabb(&pose))) };
        Ok(())
    })
}

/// Computes the world-space AABB of a posed `CCuboid`.
///
/// # Safety
/// Non-null pointers `pose`, `cuboid`, and `out_aabb` must be properly aligned and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_cuboid_aabb(
    pose: *const CPose3,
    cuboid: *const CCuboid,
    out_aabb: *mut CAabb3,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pose = validate_pose(unsafe { read_ref(pose)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let cuboid = validate_cuboid(unsafe { read_ref(cuboid)? })?;
        let out = check_out(out_aabb)?;
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, CAabb3::from(cuboid.compute_aabb(&pose))) };
        Ok(())
    })
}

/// Computes the world-space AABB of a posed `CCapsule`.
///
/// # Safety
/// Non-null pointers `pose`, `capsule`, and `out_aabb` must be properly aligned and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_capsule_aabb(
    pose: *const CPose3,
    capsule: *const CCapsule,
    out_aabb: *mut CAabb3,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pose = validate_pose(unsafe { read_ref(pose)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let capsule = validate_capsule(unsafe { read_ref(capsule)? })?;
        let out = check_out(out_aabb)?;
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, CAabb3::from(capsule.compute_aabb(&pose))) };
        Ok(())
    })
}

/// Computes the world-space AABB of a posed `CCylinder`.
///
/// # Safety
/// Non-null pointers `pose`, `cylinder`, and `out_aabb` must be properly aligned and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_cylinder_aabb(
    pose: *const CPose3,
    cylinder: *const CCylinder,
    out_aabb: *mut CAabb3,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pose = validate_pose(unsafe { read_ref(pose)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let cylinder = validate_cylinder(unsafe { read_ref(cylinder)? })?;
        let out = check_out(out_aabb)?;
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, CAabb3::from(cylinder.compute_aabb(&pose))) };
        Ok(())
    })
}

/// Computes the world-space AABB of a posed `CCone`.
///
/// # Safety
/// Non-null pointers `pose`, `cone`, and `out_aabb` must be properly aligned and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_cone_aabb(
    pose: *const CPose3,
    cone: *const CCone,
    out_aabb: *mut CAabb3,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pose = validate_pose(unsafe { read_ref(pose)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let cone = validate_cone(unsafe { read_ref(cone)? })?;
        let out = check_out(out_aabb)?;
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, CAabb3::from(cone.compute_aabb(&pose))) };
        Ok(())
    })
}
