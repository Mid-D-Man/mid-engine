// Added by Mid Engine (Apache-2.0): C-ABI ray-cast exports (FFI Step 1).
//! C-ABI 3D ray casting against AABBs and primitive shapes.

#![allow(unsafe_code)]

use crate::query::{Ray, RayCast, RayIntersection};
use mid_math::ffi::CVec3;

use super::shapes::{validate_ball, validate_capsule, validate_cuboid, CBall, CCapsule, CCuboid};
use super::{
    catch_ffi, check_out, read_ref, validate_aabb, validate_non_negative, validate_pose,
    validate_vec3, write_out, CAabb3, CPose3, MidParryStatus,
};

/// C-ABI 3D ray (`origin` + non-zero `dir`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CRay3 {
    /// Ray origin in world space.
    pub origin: CVec3,
    /// Ray direction (does not need to be unit length; zero vector is rejected).
    pub dir: CVec3,
}

/// C-ABI ray-cast hit record.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CRayHit {
    /// Parameter `t` along `ray.origin + ray.dir * t`.
    pub time_of_impact: f32,
    /// Outward surface normal at the impact point.
    pub normal: CVec3,
}

impl From<RayIntersection> for CRayHit {
    #[inline]
    fn from(hit: RayIntersection) -> Self {
        Self {
            time_of_impact: hit.time_of_impact,
            normal: CVec3::from(hit.normal),
        }
    }
}

#[inline]
fn validate_ray(r: &CRay3) -> Result<Ray, i32> {
    let origin = validate_vec3(r.origin)?;
    let dir = validate_vec3(r.dir)?;
    if dir.length_sq() <= 1e-12 {
        return Err(MidParryStatus::InvalidArgument as i32);
    }
    Ok(Ray::new(origin, dir))
}

#[inline]
unsafe fn write_ray_result(
    hit: Option<RayIntersection>,
    out_hit: *mut i32,
    out_result: *mut CRayHit,
) {
    match hit {
        Some(inter) => {
            // SAFETY: Caller validated `out_hit` and `out_result` are non-null and writable.
            unsafe {
                write_out(out_hit, 1);
                write_out(out_result, CRayHit::from(inter));
            }
        }
        None => {
            // SAFETY: Caller validated `out_hit` is non-null and writable.
            unsafe { write_out(out_hit, 0) };
        }
    }
}

/// Casts a ray against a 3D AABB.
///
/// Sets `*out_hit = 1` and populates `*out_result` on hit, or sets `*out_hit = 0` on miss.
///
/// # Safety
/// Non-null pointers `aabb`, `ray`, `out_hit`, and `out_result` must be aligned and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_ray_cast_aabb(
    aabb: *const CAabb3,
    ray: *const CRay3,
    max_toi: f32,
    solid: i32,
    out_hit: *mut i32,
    out_result: *mut CRayHit,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let aabb = validate_aabb(unsafe { read_ref(aabb)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let ray = validate_ray(unsafe { read_ref(ray)? })?;
        let max_toi = validate_non_negative(max_toi)?;
        let out_hit = check_out(out_hit)?;
        let out_result = check_out(out_result)?;
        let hit = aabb.cast_local_ray_and_get_normal(&ray, max_toi, solid != 0);
        // SAFETY: Output pointers verified non-null above.
        unsafe { write_ray_result(hit, out_hit, out_result) };
        Ok(())
    })
}

/// Casts a ray against a posed `CBall`.
///
/// # Safety
/// Non-null pointers `pose`, `ball`, `ray`, `out_hit`, and `out_result` must be aligned and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_ray_cast_ball(
    pose: *const CPose3,
    ball: *const CBall,
    ray: *const CRay3,
    max_toi: f32,
    solid: i32,
    out_hit: *mut i32,
    out_result: *mut CRayHit,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pose = validate_pose(unsafe { read_ref(pose)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let ball = validate_ball(unsafe { read_ref(ball)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let ray = validate_ray(unsafe { read_ref(ray)? })?;
        let max_toi = validate_non_negative(max_toi)?;
        let out_hit = check_out(out_hit)?;
        let out_result = check_out(out_result)?;
        let hit = ball.cast_ray_and_get_normal(&pose, &ray, max_toi, solid != 0);
        // SAFETY: Output pointers verified non-null above.
        unsafe { write_ray_result(hit, out_hit, out_result) };
        Ok(())
    })
}

/// Casts a ray against a posed `CCuboid`.
///
/// # Safety
/// Non-null pointers `pose`, `cuboid`, `ray`, `out_hit`, and `out_result` must be aligned and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_ray_cast_cuboid(
    pose: *const CPose3,
    cuboid: *const CCuboid,
    ray: *const CRay3,
    max_toi: f32,
    solid: i32,
    out_hit: *mut i32,
    out_result: *mut CRayHit,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pose = validate_pose(unsafe { read_ref(pose)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let cuboid = validate_cuboid(unsafe { read_ref(cuboid)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let ray = validate_ray(unsafe { read_ref(ray)? })?;
        let max_toi = validate_non_negative(max_toi)?;
        let out_hit = check_out(out_hit)?;
        let out_result = check_out(out_result)?;
        let hit = cuboid.cast_ray_and_get_normal(&pose, &ray, max_toi, solid != 0);
        // SAFETY: Output pointers verified non-null above.
        unsafe { write_ray_result(hit, out_hit, out_result) };
        Ok(())
    })
}

/// Casts a ray against a posed `CCapsule`.
///
/// # Safety
/// Non-null pointers `pose`, `capsule`, `ray`, `out_hit`, and `out_result` must be aligned and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_ray_cast_capsule(
    pose: *const CPose3,
    capsule: *const CCapsule,
    ray: *const CRay3,
    max_toi: f32,
    solid: i32,
    out_hit: *mut i32,
    out_result: *mut CRayHit,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pose = validate_pose(unsafe { read_ref(pose)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let capsule = validate_capsule(unsafe { read_ref(capsule)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let ray = validate_ray(unsafe { read_ref(ray)? })?;
        let max_toi = validate_non_negative(max_toi)?;
        let out_hit = check_out(out_hit)?;
        let out_result = check_out(out_result)?;
        let hit = capsule.cast_ray_and_get_normal(&pose, &ray, max_toi, solid != 0);
        // SAFETY: Output pointers verified non-null above.
        unsafe { write_ray_result(hit, out_hit, out_result) };
        Ok(())
    })
}
