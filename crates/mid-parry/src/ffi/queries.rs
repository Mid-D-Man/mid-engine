// Added by Mid Engine (Apache-2.0): C-ABI intersection, distance, and contact exports (FFI Step 2).
//! C-ABI shape-pair intersection, distance, and single-contact queries.

#![allow(unsafe_code)]

use crate::query::{contact, distance, intersection_test, Contact};
use mid_math::ffi::CVec3;

use super::shapes::{validate_ball, validate_capsule, validate_cuboid, CBall, CCapsule, CCuboid};
use super::{
    catch_ffi, check_out, read_ref, validate_non_negative, validate_pose, write_out, CPose3,
    MidParryStatus,
};

/// C-ABI world-space contact description between two shapes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CContact {
    /// Contact point on shape 1's surface in world space.
    pub point1: CVec3,
    /// Contact point on shape 2's surface in world space.
    pub point2: CVec3,
    /// Unit outward normal from shape 1 toward shape 2.
    pub normal1: CVec3,
    /// Unit outward normal from shape 2 toward shape 1.
    pub normal2: CVec3,
    /// Signed distance (`< 0` when penetrating, `> 0` within prediction margin).
    pub dist: f32,
}

impl From<Contact> for CContact {
    #[inline]
    fn from(c: Contact) -> Self {
        Self {
            point1: CVec3::from(c.point1),
            point2: CVec3::from(c.point2),
            normal1: CVec3::from(c.normal1),
            normal2: CVec3::from(c.normal2),
            dist: c.dist,
        }
    }
}

#[inline]
unsafe fn write_contact_result(
    res: Option<Contact>,
    out_hit: *mut i32,
    out_contact: *mut CContact,
) {
    match res {
        Some(c) => {
            // SAFETY: Caller validated `out_hit` and `out_contact` are non-null and writable.
            unsafe {
                write_out(out_hit, 1);
                write_out(out_contact, CContact::from(c));
            }
        }
        None => {
            // SAFETY: Caller validated `out_hit` is non-null and writable.
            unsafe { write_out(out_hit, 0) };
        }
    }
}

/// Computes the minimum separation distance between two posed balls.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_distance_ball_ball(
    pos1: *const CPose3,
    b1: *const CBall,
    pos2: *const CPose3,
    b2: *const CBall,
    out_distance: *mut f32,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos1 = validate_pose(unsafe { read_ref(pos1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let b1 = validate_ball(unsafe { read_ref(b1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos2 = validate_pose(unsafe { read_ref(pos2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let b2 = validate_ball(unsafe { read_ref(b2)? })?;
        let out = check_out(out_distance)?;
        let d = distance(&pos1, &b1, &pos2, &b2)
            .map_err(|_| MidParryStatus::Unsupported as i32)?;
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, d.distance) };
        Ok(())
    })
}

/// Computes the minimum separation distance between a posed ball and a posed cuboid.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_distance_ball_cuboid(
    pos1: *const CPose3,
    b1: *const CBall,
    pos2: *const CPose3,
    c2: *const CCuboid,
    out_distance: *mut f32,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos1 = validate_pose(unsafe { read_ref(pos1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let b1 = validate_ball(unsafe { read_ref(b1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos2 = validate_pose(unsafe { read_ref(pos2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let c2 = validate_cuboid(unsafe { read_ref(c2)? })?;
        let out = check_out(out_distance)?;
        let d = distance(&pos1, &b1, &pos2, &c2)
            .map_err(|_| MidParryStatus::Unsupported as i32)?;
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, d.distance) };
        Ok(())
    })
}

/// Computes contact data between two posed balls within `prediction`.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_contact_ball_ball(
    pos1: *const CPose3,
    b1: *const CBall,
    pos2: *const CPose3,
    b2: *const CBall,
    prediction: f32,
    out_hit: *mut i32,
    out_contact: *mut CContact,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos1 = validate_pose(unsafe { read_ref(pos1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let b1 = validate_ball(unsafe { read_ref(b1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos2 = validate_pose(unsafe { read_ref(pos2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let b2 = validate_ball(unsafe { read_ref(b2)? })?;
        let prediction = validate_non_negative(prediction)?;
        let out_hit = check_out(out_hit)?;
        let out_contact = check_out(out_contact)?;
        let c = contact(&pos1, &b1, &pos2, &b2, prediction)
            .map_err(|_| MidParryStatus::Unsupported as i32)?;
        // SAFETY: Output pointers verified non-null above.
        unsafe { write_contact_result(c, out_hit, out_contact) };
        Ok(())
    })
}

/// Computes contact data between a posed ball and a posed cuboid within `prediction`.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_contact_ball_cuboid(
    pos1: *const CPose3,
    b1: *const CBall,
    pos2: *const CPose3,
    c2: *const CCuboid,
    prediction: f32,
    out_hit: *mut i32,
    out_contact: *mut CContact,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos1 = validate_pose(unsafe { read_ref(pos1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let b1 = validate_ball(unsafe { read_ref(b1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos2 = validate_pose(unsafe { read_ref(pos2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let c2 = validate_cuboid(unsafe { read_ref(c2)? })?;
        let prediction = validate_non_negative(prediction)?;
        let out_hit = check_out(out_hit)?;
        let out_contact = check_out(out_contact)?;
        let c = contact(&pos1, &b1, &pos2, &c2, prediction)
            .map_err(|_| MidParryStatus::Unsupported as i32)?;
        // SAFETY: Output pointers verified non-null above.
        unsafe { write_contact_result(c, out_hit, out_contact) };
        Ok(())
    })
}

/// Computes contact data between two posed cuboids within `prediction`.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_contact_cuboid_cuboid(
    pos1: *const CPose3,
    c1: *const CCuboid,
    pos2: *const CPose3,
    c2: *const CCuboid,
    prediction: f32,
    out_hit: *mut i32,
    out_contact: *mut CContact,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos1 = validate_pose(unsafe { read_ref(pos1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let c1 = validate_cuboid(unsafe { read_ref(c1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos2 = validate_pose(unsafe { read_ref(pos2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let c2 = validate_cuboid(unsafe { read_ref(c2)? })?;
        let prediction = validate_non_negative(prediction)?;
        let out_hit = check_out(out_hit)?;
        let out_contact = check_out(out_contact)?;
        let c = contact(&pos1, &c1, &pos2, &c2, prediction)
            .map_err(|_| MidParryStatus::Unsupported as i32)?;
        // SAFETY: Output pointers verified non-null above.
        unsafe { write_contact_result(c, out_hit, out_contact) };
        Ok(())
    })
}

/// Computes contact data between a posed capsule and a posed cuboid within `prediction`.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_contact_capsule_cuboid(
    pos1: *const CPose3,
    cap1: *const CCapsule,
    pos2: *const CPose3,
    c2: *const CCuboid,
    prediction: f32,
    out_hit: *mut i32,
    out_contact: *mut CContact,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos1 = validate_pose(unsafe { read_ref(pos1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let cap1 = validate_capsule(unsafe { read_ref(cap1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos2 = validate_pose(unsafe { read_ref(pos2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let c2 = validate_cuboid(unsafe { read_ref(c2)? })?;
        let prediction = validate_non_negative(prediction)?;
        let out_hit = check_out(out_hit)?;
        let out_contact = check_out(out_contact)?;
        let c = contact(&pos1, &cap1, &pos2, &c2, prediction)
            .map_err(|_| MidParryStatus::Unsupported as i32)?;
        // SAFETY: Output pointers verified non-null above.
        unsafe { write_contact_result(c, out_hit, out_contact) };
        Ok(())
    })
}

/// Tests whether two posed balls intersect (`*out_intersects` set to `1` or `0`).
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_intersects_ball_ball(
    pos1: *const CPose3,
    b1: *const CBall,
    pos2: *const CPose3,
    b2: *const CBall,
    out_intersects: *mut i32,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos1 = validate_pose(unsafe { read_ref(pos1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let b1 = validate_ball(unsafe { read_ref(b1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos2 = validate_pose(unsafe { read_ref(pos2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let b2 = validate_ball(unsafe { read_ref(b2)? })?;
        let out = check_out(out_intersects)?;
        let res = intersection_test(&pos1, &b1, &pos2, &b2)
            .map_err(|_| MidParryStatus::Unsupported as i32)?;
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, i32::from(res.intersecting)) };
        Ok(())
    })
}

/// Tests whether a posed ball and a posed cuboid intersect.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_intersects_ball_cuboid(
    pos1: *const CPose3,
    b1: *const CBall,
    pos2: *const CPose3,
    c2: *const CCuboid,
    out_intersects: *mut i32,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos1 = validate_pose(unsafe { read_ref(pos1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let b1 = validate_ball(unsafe { read_ref(b1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos2 = validate_pose(unsafe { read_ref(pos2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let c2 = validate_cuboid(unsafe { read_ref(c2)? })?;
        let out = check_out(out_intersects)?;
        let res = intersection_test(&pos1, &b1, &pos2, &c2)
            .map_err(|_| MidParryStatus::Unsupported as i32)?;
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, i32::from(res.intersecting)) };
        Ok(())
    })
}

/// Tests whether two posed cuboids intersect.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_intersects_cuboid_cuboid(
    pos1: *const CPose3,
    c1: *const CCuboid,
    pos2: *const CPose3,
    c2: *const CCuboid,
    out_intersects: *mut i32,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos1 = validate_pose(unsafe { read_ref(pos1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let c1 = validate_cuboid(unsafe { read_ref(c1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos2 = validate_pose(unsafe { read_ref(pos2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let c2 = validate_cuboid(unsafe { read_ref(c2)? })?;
        let out = check_out(out_intersects)?;
        let res = intersection_test(&pos1, &c1, &pos2, &c2)
            .map_err(|_| MidParryStatus::Unsupported as i32)?;
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, i32::from(res.intersecting)) };
        Ok(())
    })
}

/// Tests whether a posed capsule and a posed cuboid intersect.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_intersects_capsule_cuboid(
    pos1: *const CPose3,
    cap1: *const CCapsule,
    pos2: *const CPose3,
    c2: *const CCuboid,
    out_intersects: *mut i32,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos1 = validate_pose(unsafe { read_ref(pos1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let cap1 = validate_capsule(unsafe { read_ref(cap1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos2 = validate_pose(unsafe { read_ref(pos2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let c2 = validate_cuboid(unsafe { read_ref(c2)? })?;
        let out = check_out(out_intersects)?;
        let res = intersection_test(&pos1, &cap1, &pos2, &c2)
            .map_err(|_| MidParryStatus::Unsupported as i32)?;
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, i32::from(res.intersecting)) };
        Ok(())
    })
}

/// Computes the minimum separation distance between a posed capsule and a posed cuboid.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_distance_capsule_cuboid(
    pos1: *const CPose3,
    cap1: *const CCapsule,
    pos2: *const CPose3,
    c2: *const CCuboid,
    out_distance: *mut f32,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos1 = validate_pose(unsafe { read_ref(pos1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let cap1 = validate_capsule(unsafe { read_ref(cap1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos2 = validate_pose(unsafe { read_ref(pos2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let c2 = validate_cuboid(unsafe { read_ref(c2)? })?;
        let out = check_out(out_distance)?;
        let d = distance(&pos1, &cap1, &pos2, &c2)
            .map_err(|_| MidParryStatus::Unsupported as i32)?;
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, d.distance) };
        Ok(())
    })
}

/// Computes the minimum separation distance between two posed cuboids.
///
/// # Safety
/// All pointer arguments must be non-null, properly aligned, and valid.
#[no_mangle]
pub unsafe extern "C" fn mid_parry_distance_cuboid_cuboid(
    pos1: *const CPose3,
    c1: *const CCuboid,
    pos2: *const CPose3,
    c2: *const CCuboid,
    out_distance: *mut f32,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos1 = validate_pose(unsafe { read_ref(pos1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let c1 = validate_cuboid(unsafe { read_ref(c1)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let pos2 = validate_pose(unsafe { read_ref(pos2)? })?;
        // SAFETY: Pointer validity guaranteed by caller contract when non-null.
        let c2 = validate_cuboid(unsafe { read_ref(c2)? })?;
        let out = check_out(out_distance)?;
        let d = distance(&pos1, &c1, &pos2, &c2)
            .map_err(|_| MidParryStatus::Unsupported as i32)?;
        // SAFETY: `out` checked non-null; caller guarantees alignment and writability.
        unsafe { write_out(out, d.distance) };
        Ok(())
    })
}
