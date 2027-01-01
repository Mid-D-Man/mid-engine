// crates/mid-physics/tests/joints.rs
// Added by Mid Engine (Apache-2.0): integration tests for Step 3 joints.

use mid_math::{Quat, Vec3};
use mid_physics::*;

fn make_box_body(pos: Vec3, mass: f32) -> (RigidBody, Collider) {
    let mut b = RigidBody::new_dynamic(pos, mass);
    b.set_box_inertia(Vec3::splat(0.5));
    (b, Collider::box_half(Vec3::splat(0.5)))
}

#[test]
fn ball_socket_pendulum_keeps_anchor_pinned() {
    let mut world = PhysicsWorld::default();
    let pivot = world.add_body_handle(
        RigidBody::new_static(Vec3::new(0.0, 5.0, 0.0)),
        Collider::sphere(0.25),
    );
    let (bob_b, bob_c) = make_box_body(Vec3::new(2.0, 5.0, 0.0), 1.0);
    let bob = world.add_body_handle(bob_b, bob_c);

    let j = world
        .add_joint(Joint::ball_socket(
            pivot,
            bob,
            Vec3::ZERO,
            Vec3::new(-2.0, 0.0, 0.0),
        ))
        .expect("joint should be added");
    assert!(world.is_joint_alive(j));
    assert_eq!(world.alive_joint_count(), 1);

    let mut solver = TgsSoftSolver::new();
    let mut max_drift = 0.0_f32;
    for _ in 0..300 {
        world.step(1.0 / 60.0, &mut solver);
        let b = world.get_body(bob).unwrap();
        let anchor_b = b.position + b.rotation.rotate(Vec3::new(-2.0, 0.0, 0.0));
        let drift = (anchor_b - Vec3::new(0.0, 5.0, 0.0)).length_sq().sqrt();
        max_drift = max_drift.max(drift);
    }
    assert!(max_drift < 0.01, "pendulum anchor drifted {max_drift} m");
    assert!(
        world.get_body(bob).unwrap().position.y < 5.0,
        "pendulum should have swung below pivot"
    );
}

#[test]
fn fixed_joint_holds_cantilevered_beam() {
    let mut world = PhysicsWorld::default();
    let wall = world.add_body_handle(
        RigidBody::new_static(Vec3::new(0.0, 5.0, 0.0)),
        Collider::box_half(Vec3::splat(0.5)),
    );
    let (beam_b, beam_c) = make_box_body(Vec3::new(2.0, 5.0, 0.0), 1.0);
    let beam = world.add_body_handle(beam_b, beam_c);

    world
        .add_joint(Joint::fixed(
            wall,
            beam,
            Vec3::ZERO,
            Vec3::new(-2.0, 0.0, 0.0),
            Quat::IDENTITY,
            Quat::IDENTITY,
        ))
        .unwrap();

    let mut solver = TgsSoftSolver::new();
    for _ in 0..180 {
        world.step(1.0 / 60.0, &mut solver);
    }
    let b = world.get_body(beam).unwrap();
    let anchor_b = b.position + b.rotation.rotate(Vec3::new(-2.0, 0.0, 0.0));
    let drift = (anchor_b - Vec3::new(0.0, 5.0, 0.0)).length_sq().sqrt();
    assert!(drift < 0.01, "fixed joint anchor drifted {drift} m");
    assert!((b.position.y - 5.0).abs() < 0.02, "beam sagged to y={}", b.position.y);
}

#[test]
fn distance_rod_maintains_length() {
    let mut world = PhysicsWorld::default();
    let anchor = world.add_body_handle(
        RigidBody::new_static(Vec3::new(0.0, 5.0, 0.0)),
        Collider::sphere(0.25),
    );
    let (bob_b, bob_c) = make_box_body(Vec3::new(2.0, 5.0, 0.0), 1.0);
    let bob = world.add_body_handle(bob_b, bob_c);

    world
        .add_joint(Joint::distance(anchor, bob, Vec3::ZERO, Vec3::ZERO, 2.0))
        .unwrap();

    let mut solver = TgsSoftSolver::new();
    let mut max_err = 0.0_f32;
    for _ in 0..240 {
        world.step(1.0 / 60.0, &mut solver);
        let d = (world.get_body(bob).unwrap().position - Vec3::new(0.0, 5.0, 0.0))
            .length_sq()
            .sqrt();
        max_err = max_err.max((d - 2.0).abs());
    }
    assert!(max_err < 0.01, "distance rod error {max_err} m");
}

#[test]
fn hinge_with_limits_aligns_axis_and_clamps_angle() {
    let mut world = PhysicsWorld::default();
    let pivot = world.add_body_handle(
        RigidBody::new_static(Vec3::new(0.0, 5.0, 0.0)),
        Collider::sphere(0.25),
    );
    let (arm_b, arm_c) = make_box_body(Vec3::new(2.0, 5.0, 0.0), 1.0);
    let arm = world.add_body_handle(arm_b, arm_c);

    let mut j = Joint::hinge(
        pivot,
        arm,
        Vec3::ZERO,
        Vec3::new(-2.0, 0.0, 0.0),
        Vec3::Z,
        Vec3::Z,
    );
    if let JointKind::Hinge {
        ref mut lower_limit,
        ref mut upper_limit,
        ..
    } = j.kind
    {
        *lower_limit = Some(-0.5);
        *upper_limit = Some(0.2);
    }
    world.add_joint(j).unwrap();

    let mut solver = TgsSoftSolver::new();
    let mut max_axis_err = 0.0_f32;
    let mut min_angle = f32::INFINITY;
    for _ in 0..240 {
        world.step(1.0 / 60.0, &mut solver);
        let b = world.get_body(arm).unwrap();
        let axis_b = b.rotation.rotate(Vec3::Z);
        let axis_err = Vec3::Z.cross(axis_b).length_sq().sqrt();
        max_axis_err = max_axis_err.max(axis_err);

        let ref_b = b.rotation.rotate(Vec3::X);
        let angle = Vec3::X.cross(ref_b).dot(Vec3::Z).atan2(Vec3::X.dot(ref_b));
        min_angle = min_angle.min(angle);
    }
    assert!(max_axis_err < 0.01, "hinge axis drifted {max_axis_err}");
    assert!(min_angle > -0.55, "hinge violated lower limit: min_angle={min_angle}");
}

#[test]
fn prismatic_slider_constrains_lateral_motion_and_limits() {
    let mut world = PhysicsWorld::new(Vec3::new(6.0, -9.81, 3.0));
    let rail = world.add_body_handle(
        RigidBody::new_static(Vec3::ZERO),
        Collider::box_half(Vec3::splat(0.5)),
    );
    let (car_b, car_c) = make_box_body(Vec3::ZERO, 1.0);
    let car = world.add_body_handle(car_b, car_c);

    let mut j = Joint::prismatic(rail, car, Vec3::ZERO, Vec3::ZERO, Vec3::X);
    if let JointKind::Prismatic {
        ref mut lower_limit,
        ref mut upper_limit,
        ..
    } = j.kind
    {
        *lower_limit = Some(-1.0);
        *upper_limit = Some(1.0);
    }
    world.add_joint(j).unwrap();

    let mut solver = TgsSoftSolver::new();
    for _ in 0..240 {
        world.step(1.0 / 60.0, &mut solver);
    }
    let p = world.get_body(car).unwrap().position;
    let off_axis = (p.y * p.y + p.z * p.z).sqrt();
    assert!(off_axis < 0.01, "slider left axis: off_axis={off_axis}");
    assert!(p.x >= -1.02 && p.x <= 1.02, "slider violated limits: x={}", p.x);
    assert!(p.x > 0.5, "slider should have moved toward +X under diagonal gravity");
}

#[test]
fn removing_body_cleans_up_joint_and_suppresses_connected_contacts() {
    let mut world = PhysicsWorld::default();
    let (b1, c1) = make_box_body(Vec3::ZERO, 1.0);
    let (b2, c2) = make_box_body(Vec3::new(0.2, 0.0, 0.0), 1.0);
    let a = world.add_body_handle(b1, c1);
    let b = world.add_body_handle(b2, c2);

    // Same-body joint is rejected.
    assert!(world
        .add_joint(Joint::ball_socket(a, a, Vec3::ZERO, Vec3::ZERO))
        .is_none());

    let j = world
        .add_joint(Joint::fixed(
            a,
            b,
            Vec3::ZERO,
            Vec3::new(-0.2, 0.0, 0.0),
            Quat::IDENTITY,
            Quat::IDENTITY,
        ))
        .expect("joint should succeed");
    assert_eq!(world.alive_joint_count(), 1);

    // Overlapping connected bodies generate zero manifolds when collide_connected == false.
    let mut solver = TgsSoftSolver::new();
    world.step(1.0 / 60.0, &mut solver);
    assert_eq!(world.stats().manifold_count, 0);

    // Removing body `a` automatically tombstones joint `j`.
    assert!(world.remove_body(a));
    assert!(!world.is_joint_alive(j));
    assert!(!world.remove_joint(j));
    assert_eq!(world.alive_joint_count(), 0);
}
