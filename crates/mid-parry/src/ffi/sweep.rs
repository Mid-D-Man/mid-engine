// Added by Mid Engine (Apache-2.0): C-ABI linear shape-cast / TOI exports (FFI Step 2).
//! C-ABI linear shape-casting (time-of-impact) queries for primitive 3D shape pairs.

#![allow(unsafe_code)]

use crate::query::{cast_shapes, ShapeCastHit, ShapeCastOptions, ShapeCastStatus};
use mid_math::ffi::CVec3;

use super::shapes::{validate_ball, validate_capsule, validate_cuboid, CBall, CCapsule, CCuboid};
use super::{
    catch_ffi, check_out, read_ref, validate_non_negative, validate_pose, validate_vec3,
    write_out, CPose3, MidParryStatus,
};

/// C-ABI termination status of a linear shape-cast query.
///
/// Mirrors `mid_parry::query::ShapeCastStatus`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MidParryCastStatus {
    /// Solver reached its iteration cap; result is a conservative approximation.
    OutOfIterations = 0,
    /// Solver converged cleanly to the impact time.
    Converged = 1,
    /// Numerical failure; result is a conservative approximation.
    Failed = 2,
    /// Shapes already overlap or lie within `target_distance` at `t = 0`.
    PenetratingOrWithinTargetDist = 3,
}

impl From<ShapeCastStatus> for MidParryCastStatus {
    #[inline]
    fn from(status: ShapeCastStatus) -> Self {
        match status {
            ShapeCastStatus::OutOfIterations => Self::OutOfIterations,
            ShapeCastStatus::Converged => Self::Converged,
            ShapeCastStatus::Failed => Self::Failed,
            ShapeCastStatus::PenetratingOrWithinTargetDist => Self::PenetratingOrWithinTargetDist,
        }
    }
}

/// C-ABI linear shape-cast (time-of-impact) hit record.
///
/// Witness points and normals follow `cast_shapes` frame conventions:
/// `witness1`/`normal1` are in shape 1's local frame, and `witness2`/`normal2`
/// are in shape 2's local frame.
///
/// Size: 72 bytes, alignment: 4 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CShapeCastHit {
    /// Time at which the two shapes first touch (`0 <= t <= max_toi`).
    pub time_of_impact: f32,
    /// Impact point on shape 1 in shape 1's local frame.
    pub witness1: CVec3,
    /// Impact point on shape 2 in shape 2's local frame.
    pub witness2: CVec3,
    /// Outward surface normal on shape 1 in shape 1's local frame.
    pub normal1: CVec3,
    /// Outward surface normal on shape 2 in shape 2's local frame.
    pub normal2: CVec3,
    /// Termination status (`MID_PARRY_CAST_*`).
    pub status: i32,
}

impl From<ShapeCastHit> for CShapeCastHit {
    #[inline]
    fn from(hit: ShapeCastHit) -> Self {
        Self {
            time_of_impact: hit.time_of_impact,
            witness1: CVec3::from(hit.witness1),
            witness2: CVec3::from(hit.witness2),
            normal1: CVec3::from(hit.normal1),
            normal2: CVec3::from(hit.normal2),
            status: MidParryCastStatus::from(hit.status) as i32,
        }
    }
}

#[inline]
unsafe fn write_cast_result(
    res: Option<ShapeCastHit>,
    out_hit: *mut i32,
    out_result: *mut CShapeCastHit,
) {
    match res {
        Some(hit) => {
            // SAFETY: Caller validated `out_hit` and `out_result` are non-null and writable.
            unsafe {
                write_out(out_hit, 1);
                write_out(out_result, CShapeCastHit::from(hit));
            }
        }
        None => {
            // SAFETY: Caller validated `out_hit` is non-null and writable.
            unsafe { write_out(out_hit, 0) };
        }
    }
}

#[inline]
fn cast_options(max_toi: f32, stop_at_penetration: i32) -> Result<ShapeCastOptions, i32> {
    let max_toi = validate_non_negative(max_toi)?;
    Ok(ShapeCastOptions {
        max_time_of_impact: max_toi,
        target_distance: 0.0,
        stop_at_penetration: stop_at_penetration != 0,
        compute_impact_geometry_on_penetration: true,
    })
}

/// Linearly casts a posed ball moving at `vel1` against a posed ball moving at `vel2`.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_cast_ball_ball(
    pos1: *const CPose3,
    vel1: *const CVec3,
    b1: *const CBall,
    pos2: *const CPose3,
    vel2: *const CVec3,
    b2: *const CBall,
    max_toi: f32,
    stop_at_penetration: i32,
    out_hit: *mut i32,
    out_result: *mut CShapeCastHit,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos1 = validate_pose(unsafe { read_ref(pos1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let vel1 = validate_vec3(*unsafe { read_ref(vel1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let b1 = validate_ball(unsafe { read_ref(b1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos2 = validate_pose(unsafe { read_ref(pos2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let vel2 = validate_vec3(*unsafe { read_ref(vel2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let b2 = validate_ball(unsafe { read_ref(b2)? })?;
        let options = cast_options(max_toi, stop_at_penetration)?;
        let out_hit = check_out(out_hit)?;
        let out_result = check_out(out_result)?;
        let res = cast_shapes(&pos1, vel1, &b1, &pos2, vel2, &b2, options)
            .map_err(|_| MidParryStatus::Unsupported as i32)?;
        // SAFETY: Output pointers verified non-null above.
        unsafe { write_cast_result(res, out_hit, out_result) };
        Ok(())
    })
}

/// Linearly casts a posed ball moving at `vel1` against a posed cuboid moving at `vel2`.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_cast_ball_cuboid(
    pos1: *const CPose3,
    vel1: *const CVec3,
    b1: *const CBall,
    pos2: *const CPose3,
    vel2: *const CVec3,
    c2: *const CCuboid,
    max_toi: f32,
    stop_at_penetration: i32,
    out_hit: *mut i32,
    out_result: *mut CShapeCastHit,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos1 = validate_pose(unsafe { read_ref(pos1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let vel1 = validate_vec3(*unsafe { read_ref(vel1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let b1 = validate_ball(unsafe { read_ref(b1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos2 = validate_pose(unsafe { read_ref(pos2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let vel2 = validate_vec3(*unsafe { read_ref(vel2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let c2 = validate_cuboid(unsafe { read_ref(c2)? })?;
        let options = cast_options(max_toi, stop_at_penetration)?;
        let out_hit = check_out(out_hit)?;
        let out_result = check_out(out_result)?;
        let res = cast_shapes(&pos1, vel1, &b1, &pos2, vel2, &c2, options)
            .map_err(|_| MidParryStatus::Unsupported as i32)?;
        // SAFETY: Output pointers verified non-null above.
        unsafe { write_cast_result(res, out_hit, out_result) };
        Ok(())
    })
}

/// Linearly casts a posed cuboid moving at `vel1` against a posed cuboid moving at `vel2`.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_cast_cuboid_cuboid(
    pos1: *const CPose3,
    vel1: *const CVec3,
    c1: *const CCuboid,
    pos2: *const CPose3,
    vel2: *const CVec3,
    c2: *const CCuboid,
    max_toi: f32,
    stop_at_penetration: i32,
    out_hit: *mut i32,
    out_result: *mut CShapeCastHit,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos1 = validate_pose(unsafe { read_ref(pos1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let vel1 = validate_vec3(*unsafe { read_ref(vel1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let c1 = validate_cuboid(unsafe { read_ref(c1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos2 = validate_pose(unsafe { read_ref(pos2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let vel2 = validate_vec3(*unsafe { read_ref(vel2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let c2 = validate_cuboid(unsafe { read_ref(c2)? })?;
        let options = cast_options(max_toi, stop_at_penetration)?;
        let out_hit = check_out(out_hit)?;
        let out_result = check_out(out_result)?;
        let res = cast_shapes(&pos1, vel1, &c1, &pos2, vel2, &c2, options)
            .map_err(|_| MidParryStatus::Unsupported as i32)?;
        // SAFETY: Output pointers verified non-null above.
        unsafe { write_cast_result(res, out_hit, out_result) };
        Ok(())
    })
}

/// Linearly casts a posed capsule moving at `vel1` against a posed cuboid moving at `vel2`.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_cast_capsule_cuboid(
    pos1: *const CPose3,
    vel1: *const CVec3,
    cap1: *const CCapsule,
    pos2: *const CPose3,
    vel2: *const CVec3,
    c2: *const CCuboid,
    max_toi: f32,
    stop_at_penetration: i32,
    out_hit: *mut i32,
    out_result: *mut CShapeCastHit,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos1 = validate_pose(unsafe { read_ref(pos1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let vel1 = validate_vec3(*unsafe { read_ref(vel1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let cap1 = validate_capsule(unsafe { read_ref(cap1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos2 = validate_pose(unsafe { read_ref(pos2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let vel2 = validate_vec3(*unsafe { read_ref(vel2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let c2 = validate_cuboid(unsafe { read_ref(c2)? })?;
        let options = cast_options(max_toi, stop_at_penetration)?;
        let out_hit = check_out(out_hit)?;
        let out_result = check_out(out_result)?;
        let res = cast_shapes(&pos1, vel1, &cap1, &pos2, vel2, &c2, options)
            .map_err(|_| MidParryStatus::Unsupported as i32)?;
        // SAFETY: Output pointers verified non-null above.
        unsafe { write_cast_result(res, out_hit, out_result) };
        Ok(())
    })
}
