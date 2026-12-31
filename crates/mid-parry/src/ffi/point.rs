// Added by Mid Engine (Apache-2.0): C-ABI point projection exports (FFI Step 2).
//! C-ABI 3D point projection queries against primitive shapes.

#![allow(unsafe_code)]

use crate::query::{PointProjection, PointQuery};
use mid_math::ffi::CVec3;

use super::shapes::{
    validate_ball, validate_capsule, validate_cone, validate_cuboid, validate_cylinder, CBall,
    CCapsule, CCone, CCuboid, CCylinder,
};
use super::{catch_ffi, check_out, read_ref, validate_pose, validate_vec3, write_out, CPose3};

/// C-ABI result of projecting a 3D point onto a shape's surface.
///
/// Size: 20 bytes, alignment: 4 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CPointProjection {
    /// Closest point on the shape's surface in world space.
    pub point: CVec3,
    /// `1` if the query point lay inside the shape, `0` otherwise.
    pub is_inside: i32,
}

impl From<PointProjection> for CPointProjection {
    #[inline]
    fn from(proj: PointProjection) -> Self {
        Self {
            point: CVec3::from(proj.point),
            is_inside: i32::from(proj.is_inside),
        }
    }
}

/// Projects a world-space point onto a posed ball.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_project_point_ball(
    pose: *const CPose3,
    ball: *const CBall,
    point: *const CVec3,
    solid: i32,
    out_projection: *mut CPointProjection,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pose = validate_pose(unsafe { read_ref(pose)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let ball = validate_ball(unsafe { read_ref(ball)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let point = validate_vec3(*unsafe { read_ref(point)? })?;
        let out = check_out(out_projection)?;
        let proj = ball.project_point(&pose, point, solid != 0);
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, CPointProjection::from(proj)) };
        Ok(())
    })
}

/// Projects a world-space point onto a posed cuboid.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_project_point_cuboid(
    pose: *const CPose3,
    cuboid: *const CCuboid,
    point: *const CVec3,
    solid: i32,
    out_projection: *mut CPointProjection,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pose = validate_pose(unsafe { read_ref(pose)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let cuboid = validate_cuboid(unsafe { read_ref(cuboid)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let point = validate_vec3(*unsafe { read_ref(point)? })?;
        let out = check_out(out_projection)?;
        let proj = cuboid.project_point(&pose, point, solid != 0);
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, CPointProjection::from(proj)) };
        Ok(())
    })
}

/// Projects a world-space point onto a posed Y-aligned capsule.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_project_point_capsule(
    pose: *const CPose3,
    capsule: *const CCapsule,
    point: *const CVec3,
    solid: i32,
    out_projection: *mut CPointProjection,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pose = validate_pose(unsafe { read_ref(pose)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let capsule = validate_capsule(unsafe { read_ref(capsule)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let point = validate_vec3(*unsafe { read_ref(point)? })?;
        let out = check_out(out_projection)?;
        let proj = capsule.project_point(&pose, point, solid != 0);
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, CPointProjection::from(proj)) };
        Ok(())
    })
}

/// Projects a world-space point onto a posed Y-aligned cylinder.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_project_point_cylinder(
    pose: *const CPose3,
    cylinder: *const CCylinder,
    point: *const CVec3,
    solid: i32,
    out_projection: *mut CPointProjection,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pose = validate_pose(unsafe { read_ref(pose)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let cylinder = validate_cylinder(unsafe { read_ref(cylinder)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let point = validate_vec3(*unsafe { read_ref(point)? })?;
        let out = check_out(out_projection)?;
        let proj = cylinder.project_point(&pose, point, solid != 0);
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, CPointProjection::from(proj)) };
        Ok(())
    })
}

/// Projects a world-space point onto a posed Y-aligned cone.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_project_point_cone(
    pose: *const CPose3,
    cone: *const CCone,
    point: *const CVec3,
    solid: i32,
    out_projection: *mut CPointProjection,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pose = validate_pose(unsafe { read_ref(pose)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let cone = validate_cone(unsafe { read_ref(cone)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let point = validate_vec3(*unsafe { read_ref(point)? })?;
        let out = check_out(out_projection)?;
        let proj = cone.project_point(&pose, point, solid != 0);
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, CPointProjection::from(proj)) };
        Ok(())
    })
}
