// crates/mid-parry/tests/ffi.rs
// Added by Mid Engine (Apache-2.0): Rust-side integration tests for mid-parry FFI Step 2.
//! Exercises every `mid_parry_*` C-ABI function, struct layout, and error path.

#![allow(unsafe_code)]

use core::mem::size_of;
use core::ptr;

use mid_math::ffi::{CQuat, CVec3};
use mid_parry::ffi::point::{
    mid_parry_project_point_ball, mid_parry_project_point_capsule, mid_parry_project_point_cone,
    mid_parry_project_point_cuboid, mid_parry_project_point_cylinder, CPointProjection,
};
use mid_parry::ffi::queries::{
    mid_parry_contact_ball_ball, mid_parry_contact_ball_cuboid, mid_parry_contact_capsule_cuboid,
    mid_parry_contact_cuboid_cuboid, mid_parry_distance_ball_ball, mid_parry_distance_ball_cuboid,
    mid_parry_distance_capsule_cuboid, mid_parry_distance_cuboid_cuboid,
    mid_parry_intersects_ball_ball, mid_parry_intersects_ball_cuboid,
    mid_parry_intersects_capsule_cuboid, mid_parry_intersects_cuboid_cuboid, CContact,
};
use mid_parry::ffi::ray::{
    mid_parry_ray_cast_aabb, mid_parry_ray_cast_ball, mid_parry_ray_cast_capsule,
    mid_parry_ray_cast_cuboid, CRay3, CRayHit,
};
use mid_parry::ffi::shapes::{
    mid_parry_aabb_intersects, mid_parry_ball_aabb, mid_parry_capsule_aabb, mid_parry_cone_aabb,
    mid_parry_cuboid_aabb, mid_parry_cylinder_aabb, CBall, CCapsule, CCone, CCuboid, CCylinder,
};
use mid_parry::ffi::sweep::{
    mid_parry_cast_ball_ball, mid_parry_cast_ball_cuboid, mid_parry_cast_capsule_cuboid,
    mid_parry_cast_cuboid_cuboid, CShapeCastHit, MidParryCastStatus,
};
use mid_parry::ffi::{CAabb3, CPose3, MidParryStatus};

fn pose_at(x: f32, y: f32, z: f32) -> CPose3 {
    CPose3 {
        translation: CVec3::new(x, y, z),
        rotation: CQuat {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 1.0,
        },
    }
}

#[test]
fn struct_sizes_match_c_header() {
    assert_eq!(size_of::<CVec3>(), 16);
    assert_eq!(size_of::<CQuat>(), 16);
    assert_eq!(size_of::<CPose3>(), 32);
    assert_eq!(size_of::<CAabb3>(), 32);
    assert_eq!(size_of::<CRayHit>(), 20);
    assert_eq!(size_of::<CContact>(), 68);
    assert_eq!(size_of::<CPointProjection>(), 20);
    assert_eq!(size_of::<CShapeCastHit>(), 72);
}

#[test]
fn shape_aabbs_and_overlap() {
    let origin = pose_at(0.0, 0.0, 0.0);
    let ball = CBall { radius: 1.0 };
    let cuboid = CCuboid {
        half_extents: CVec3::new(1.0, 2.0, 3.0),
    };
    let capsule = CCapsule {
        half_height: 1.5,
        radius: 0.5,
    };
    let cylinder = CCylinder {
        half_height: 2.0,
        radius: 0.5,
    };
    let cone = CCone {
        half_height: 1.0,
        radius: 0.75,
    };

    let mut a_ball = CAabb3 {
        mins: CVec3::new(0.0, 0.0, 0.0),
        maxs: CVec3::new(0.0, 0.0, 0.0),
    };
    let mut a_box = a_ball;
    let mut a_cap = a_ball;
    let mut a_cyl = a_ball;
    let mut a_cone = a_ball;

    // SAFETY: All pointers point to live, properly aligned stack variables.
    unsafe {
        assert_eq!(mid_parry_ball_aabb(&origin, &ball, &mut a_ball), MidParryStatus::Ok as i32);
        assert_eq!(mid_parry_cuboid_aabb(&origin, &cuboid, &mut a_box), MidParryStatus::Ok as i32);
        assert_eq!(mid_parry_capsule_aabb(&origin, &capsule, &mut a_cap), MidParryStatus::Ok as i32);
        assert_eq!(mid_parry_cylinder_aabb(&origin, &cylinder, &mut a_cyl), MidParryStatus::Ok as i32);
        assert_eq!(mid_parry_cone_aabb(&origin, &cone, &mut a_cone), MidParryStatus::Ok as i32);

        let mut hit = -1;
        assert_eq!(mid_parry_aabb_intersects(&a_ball, &a_box, &mut hit), MidParryStatus::Ok as i32);
        assert_eq!(hit, 1);

        let far = CAabb3 {
            mins: CVec3::new(10.0, 10.0, 10.0),
            maxs: CVec3::new(11.0, 11.0, 11.0),
        };
        assert_eq!(mid_parry_aabb_intersects(&a_ball, &far, &mut hit), MidParryStatus::Ok as i32);
        assert_eq!(hit, 0);
    }

    assert!((a_ball.mins.x - (-1.0)).abs() < 1e-5);
    assert!((a_box.maxs.z - 3.0).abs() < 1e-5);
    assert!((a_cap.maxs.y - 2.0).abs() < 1e-5);
    assert!((a_cyl.maxs.y - 2.0).abs() < 1e-5);
    assert!((a_cone.maxs.x - 0.75).abs() < 1e-5);
}

#[test]
fn ray_casts_hit_and_miss() {
    let origin = pose_at(0.0, 0.0, 0.0);
    let ball = CBall { radius: 1.0 };
    let cuboid = CCuboid {
        half_extents: CVec3::new(1.0, 2.0, 3.0),
    };
    let capsule = CCapsule {
        half_height: 1.5,
        radius: 0.5,
    };
    let aabb = CAabb3 {
        mins: CVec3::new(-1.0, -1.0, -1.0),
        maxs: CVec3::new(1.0, 1.0, 1.0),
    };
    let ray = CRay3 {
        origin: CVec3::new(-5.0, 0.0, 0.0),
        dir: CVec3::new(1.0, 0.0, 0.0),
    };
    let miss = CRay3 {
        origin: CVec3::new(-5.0, 20.0, 0.0),
        dir: CVec3::new(1.0, 0.0, 0.0),
    };
    let mut hit = -1;
    let mut res = CRayHit {
        time_of_impact: 0.0,
        normal: CVec3::new(0.0, 0.0, 0.0),
    };

    // SAFETY: All pointers point to live, properly aligned stack variables.
    unsafe {
        assert_eq!(mid_parry_ray_cast_aabb(&aabb, &ray, 100.0, 1, &mut hit, &mut res), 0);
        assert_eq!(hit, 1);
        assert!((res.time_of_impact - 4.0).abs() < 1e-4);

        assert_eq!(mid_parry_ray_cast_ball(&origin, &ball, &ray, 100.0, 1, &mut hit, &mut res), 0);
        assert_eq!(hit, 1);
        assert!((res.time_of_impact - 4.0).abs() < 1e-4);

        assert_eq!(mid_parry_ray_cast_cuboid(&origin, &cuboid, &ray, 100.0, 1, &mut hit, &mut res), 0);
        assert_eq!(hit, 1);
        assert!((res.time_of_impact - 4.0).abs() < 1e-4);

        assert_eq!(mid_parry_ray_cast_capsule(&origin, &capsule, &ray, 100.0, 1, &mut hit, &mut res), 0);
        assert_eq!(hit, 1);
        assert!((res.time_of_impact - 4.5).abs() < 1e-4);

        assert_eq!(mid_parry_ray_cast_ball(&origin, &ball, &miss, 100.0, 1, &mut hit, &mut res), 0);
        assert_eq!(hit, 0);
    }
}

#[test]
fn intersections_distances_and_contacts() {
    let origin = pose_at(0.0, 0.0, 0.0);
    let right = pose_at(5.0, 0.0, 0.0);
    let overlap = pose_at(1.5, 0.0, 0.0);
    let cap_overlap = pose_at(1.25, 0.0, 0.0);
    let ball = CBall { radius: 1.0 };
    let cuboid = CCuboid {
        half_extents: CVec3::new(1.0, 2.0, 3.0),
    };
    let capsule = CCapsule {
        half_height: 1.5,
        radius: 0.5,
    };
    let mut d = -1.0;
    let mut hit = -1;
    let mut ct = CContact {
        point1: CVec3::new(0.0, 0.0, 0.0),
        point2: CVec3::new(0.0, 0.0, 0.0),
        normal1: CVec3::new(0.0, 0.0, 0.0),
        normal2: CVec3::new(0.0, 0.0, 0.0),
        dist: 0.0,
    };

    // SAFETY: All pointers point to live, properly aligned stack variables.
    unsafe {
        assert_eq!(mid_parry_intersects_ball_ball(&origin, &ball, &overlap, &ball, &mut hit), 0);
        assert_eq!(hit, 1);
        assert_eq!(mid_parry_intersects_ball_ball(&origin, &ball, &right, &ball, &mut hit), 0);
        assert_eq!(hit, 0);
        assert_eq!(mid_parry_intersects_ball_cuboid(&overlap, &ball, &origin, &cuboid, &mut hit), 0);
        assert_eq!(hit, 1);
        assert_eq!(mid_parry_intersects_ball_cuboid(&right, &ball, &origin, &cuboid, &mut hit), 0);
        assert_eq!(hit, 0);
        assert_eq!(mid_parry_intersects_cuboid_cuboid(&origin, &cuboid, &overlap, &cuboid, &mut hit), 0);
        assert_eq!(hit, 1);
        assert_eq!(mid_parry_intersects_cuboid_cuboid(&origin, &cuboid, &right, &cuboid, &mut hit), 0);
        assert_eq!(hit, 0);
        assert_eq!(mid_parry_intersects_capsule_cuboid(&cap_overlap, &capsule, &origin, &cuboid, &mut hit), 0);
        assert_eq!(hit, 1);
        assert_eq!(mid_parry_intersects_capsule_cuboid(&right, &capsule, &origin, &cuboid, &mut hit), 0);
        assert_eq!(hit, 0);

        assert_eq!(mid_parry_distance_ball_ball(&origin, &ball, &right, &ball, &mut d), 0);
        assert!((d - 3.0).abs() < 1e-4);
        assert_eq!(mid_parry_distance_ball_cuboid(&right, &ball, &origin, &cuboid, &mut d), 0);
        assert!((d - 3.0).abs() < 1e-4);
        assert_eq!(mid_parry_distance_capsule_cuboid(&right, &capsule, &origin, &cuboid, &mut d), 0);
        // GJK terminates when gap <= sqrt(10 * f32::EPSILON) * dist (~3.8e-3 at dist = 3.5).
        assert!((d - 3.5).abs() < 5e-3, "got d = {d}");
        assert_eq!(mid_parry_distance_cuboid_cuboid(&origin, &cuboid, &right, &cuboid, &mut d), 0);
        assert!((d - 3.0).abs() < 1e-4);

        assert_eq!(mid_parry_contact_ball_ball(&origin, &ball, &overlap, &ball, 0.0, &mut hit, &mut ct), 0);
        assert_eq!(hit, 1);
        assert!((ct.dist - (-0.5)).abs() < 1e-4);
        assert_eq!(mid_parry_contact_ball_cuboid(&overlap, &ball, &origin, &cuboid, 0.0, &mut hit, &mut ct), 0);
        assert_eq!(hit, 1);
        assert!(ct.dist < 0.0);
        assert_eq!(mid_parry_contact_cuboid_cuboid(&origin, &cuboid, &overlap, &cuboid, 0.0, &mut hit, &mut ct), 0);
        assert_eq!(hit, 1);
        assert!(ct.dist < 0.0);
        assert_eq!(mid_parry_contact_capsule_cuboid(&cap_overlap, &capsule, &origin, &cuboid, 0.0, &mut hit, &mut ct), 0);
        assert_eq!(hit, 1);
        assert!((ct.dist - (-0.25)).abs() < 1e-4);
    }
}

#[test]
fn point_projections_match_expected_surfaces() {
    let origin = pose_at(0.0, 0.0, 0.0);
    let ball = CBall { radius: 1.0 };
    let cuboid = CCuboid {
        half_extents: CVec3::new(1.0, 2.0, 3.0),
    };
    let capsule = CCapsule {
        half_height: 1.5,
        radius: 0.5,
    };
    let cylinder = CCylinder {
        half_height: 2.0,
        radius: 0.5,
    };
    let cone = CCone {
        half_height: 1.0,
        radius: 0.75,
    };
    let pt_out = CVec3::new(3.0, 0.0, 0.0);
    let pt_in = CVec3::new(0.2, 0.0, 0.0);
    let pt_below = CVec3::new(0.0, -3.0, 0.0);
    let mut proj = CPointProjection {
        point: CVec3::new(0.0, 0.0, 0.0),
        is_inside: -1,
    };

    // SAFETY: All pointers point to live, properly aligned stack variables.
    unsafe {
        assert_eq!(mid_parry_project_point_ball(&origin, &ball, &pt_out, 1, &mut proj), 0);
        assert_eq!(proj.is_inside, 0);
        assert!((proj.point.x - 1.0).abs() < 1e-4);

        assert_eq!(mid_parry_project_point_ball(&origin, &ball, &pt_in, 1, &mut proj), 0);
        assert_eq!(proj.is_inside, 1);

        assert_eq!(mid_parry_project_point_cuboid(&origin, &cuboid, &pt_out, 1, &mut proj), 0);
        assert_eq!(proj.is_inside, 0);
        assert!((proj.point.x - 1.0).abs() < 1e-4);

        assert_eq!(mid_parry_project_point_capsule(&origin, &capsule, &pt_out, 1, &mut proj), 0);
        assert_eq!(proj.is_inside, 0);
        assert!((proj.point.x - 0.5).abs() < 1e-4);

        assert_eq!(mid_parry_project_point_cylinder(&origin, &cylinder, &pt_out, 1, &mut proj), 0);
        assert_eq!(proj.is_inside, 0);
        assert!((proj.point.x - 0.5).abs() < 1e-4);

        assert_eq!(mid_parry_project_point_cone(&origin, &cone, &pt_below, 1, &mut proj), 0);
        assert_eq!(proj.is_inside, 0);
        assert!((proj.point.y - (-1.0)).abs() < 1e-4);
    }
}

#[test]
fn shape_casts_report_toi_and_miss() {
    let origin = pose_at(0.0, 0.0, 0.0);
    let right = pose_at(5.0, 0.0, 0.0);
    let ten = pose_at(10.0, 0.0, 0.0);
    let ball = CBall { radius: 1.0 };
    let cuboid = CCuboid {
        half_extents: CVec3::new(1.0, 2.0, 3.0),
    };
    let capsule = CCapsule {
        half_height: 1.5,
        radius: 0.5,
    };
    let vel_zero = CVec3::new(0.0, 0.0, 0.0);
    let vel_x1 = CVec3::new(1.0, 0.0, 0.0);
    let vel_x2 = CVec3::new(2.0, 0.0, 0.0);
    let vel_y1 = CVec3::new(0.0, 1.0, 0.0);
    let mut hit = -1;
    let mut res = CShapeCastHit {
        time_of_impact: -1.0,
        witness1: CVec3::new(0.0, 0.0, 0.0),
        witness2: CVec3::new(0.0, 0.0, 0.0),
        normal1: CVec3::new(0.0, 0.0, 0.0),
        normal2: CVec3::new(0.0, 0.0, 0.0),
        status: -1,
    };

    // SAFETY: All pointers point to live, properly aligned stack variables.
    unsafe {
        assert_eq!(
            mid_parry_cast_ball_ball(&origin, &vel_x2, &ball, &ten, &vel_zero, &ball, 10.0, 1, &mut hit, &mut res),
            0
        );
        assert_eq!(hit, 1);
        assert!((res.time_of_impact - 4.0).abs() < 1e-4);
        assert_eq!(res.status, MidParryCastStatus::Converged as i32);

        assert_eq!(
            mid_parry_cast_ball_ball(&origin, &vel_y1, &ball, &ten, &vel_zero, &ball, 10.0, 1, &mut hit, &mut res),
            0
        );
        assert_eq!(hit, 0);

        assert_eq!(
            mid_parry_cast_ball_cuboid(&origin, &vel_x1, &ball, &right, &vel_zero, &cuboid, 10.0, 1, &mut hit, &mut res),
            0
        );
        assert_eq!(hit, 1);
        assert!((res.time_of_impact - 3.0).abs() < 1e-3);

        assert_eq!(
            mid_parry_cast_cuboid_cuboid(&origin, &vel_x1, &cuboid, &right, &vel_zero, &cuboid, 10.0, 1, &mut hit, &mut res),
            0
        );
        assert_eq!(hit, 1);
        assert!((res.time_of_impact - 3.0).abs() < 1e-3);

        assert_eq!(
            mid_parry_cast_capsule_cuboid(&origin, &vel_x1, &capsule, &right, &vel_zero, &cuboid, 10.0, 1, &mut hit, &mut res),
            0
        );
        assert_eq!(hit, 1);
        assert!((res.time_of_impact - 3.5).abs() < 1e-3);
    }
}

#[test]
fn rejects_null_and_invalid_inputs() {
    let origin = pose_at(0.0, 0.0, 0.0);
    let ten = pose_at(10.0, 0.0, 0.0);
    let ball = CBall { radius: 1.0 };
    let bad_ball = CBall { radius: -0.5 };
    let bad_pose = CPose3 {
        translation: CVec3::new(0.0, 0.0, 0.0),
        rotation: CQuat {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 0.0,
        },
    };
    let mut aabb = CAabb3 {
        mins: CVec3::new(0.0, 0.0, 0.0),
        maxs: CVec3::new(0.0, 0.0, 0.0),
    };
    let zero_ray = CRay3 {
        origin: CVec3::new(0.0, 0.0, 0.0),
        dir: CVec3::new(0.0, 0.0, 0.0),
    };
    let vel_zero = CVec3::new(0.0, 0.0, 0.0);
    let vel_x1 = CVec3::new(1.0, 0.0, 0.0);
    let mut hit = -1;
    let mut rh = CRayHit {
        time_of_impact: 0.0,
        normal: CVec3::new(0.0, 0.0, 0.0),
    };
    let mut proj = CPointProjection {
        point: CVec3::new(0.0, 0.0, 0.0),
        is_inside: -1,
    };
    let mut sh = CShapeCastHit {
        time_of_impact: 0.0,
        witness1: CVec3::new(0.0, 0.0, 0.0),
        witness2: CVec3::new(0.0, 0.0, 0.0),
        normal1: CVec3::new(0.0, 0.0, 0.0),
        normal2: CVec3::new(0.0, 0.0, 0.0),
        status: -1,
    };

    // SAFETY: Non-null pointers reference live stack values; null pointer tests explicit error path.
    unsafe {
        assert_eq!(
            mid_parry_ball_aabb(ptr::null(), &ball, &mut aabb),
            MidParryStatus::NullPointer as i32
        );
        assert_eq!(
            mid_parry_ball_aabb(&origin, &bad_ball, &mut aabb),
            MidParryStatus::InvalidArgument as i32
        );
        assert_eq!(
            mid_parry_ball_aabb(&bad_pose, &ball, &mut aabb),
            MidParryStatus::InvalidArgument as i32
        );
        assert_eq!(
            mid_parry_ray_cast_ball(&origin, &ball, &zero_ray, 10.0, 1, &mut hit, &mut rh),
            MidParryStatus::InvalidArgument as i32
        );
        assert_eq!(
            mid_parry_project_point_ball(&origin, &ball, ptr::null(), 1, &mut proj),
            MidParryStatus::NullPointer as i32
        );
        assert_eq!(
            mid_parry_cast_ball_ball(&origin, &vel_x1, &ball, &ten, &vel_zero, &ball, -1.0, 1, &mut hit, &mut sh),
            MidParryStatus::InvalidArgument as i32
        );
    }
}
