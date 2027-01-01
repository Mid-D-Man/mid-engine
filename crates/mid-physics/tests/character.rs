// crates/mid-physics/tests/character.rs
// Added by Mid Engine (Apache-2.0): integration tests for Step 5 character controller.

use mid_math::{Quat, Vec3};
use mid_physics::*;

fn make_floor_world() -> PhysicsWorld {
    let mut world = PhysicsWorld::new(Vec3::new(0.0, -9.81, 0.0));
    world.add_body(
        RigidBody::new_static(Vec3::new(0.0, -0.5, 0.0)),
        Collider::box_half(Vec3::new(20.0, 0.5, 20.0)),
    );
    world
}

#[test]
fn walks_flat_floor_and_reports_grounded() {
    let world = make_floor_world();
    let cc = KinematicCharacterController::default();
    let mut pos = Vec3::new(0.0, 0.92, 0.0);
    let mut res = cc.move_character(&world, pos, Vec3::ZERO, None);
    for _ in 0..30 {
        res = cc.move_character(&world, pos, Vec3::new(0.08, -0.04, 0.0), None);
        pos = res.position;
    }
    assert!(res.grounded, "character should remain grounded on flat floor");
    assert!(res.ground_normal.y > 0.99);
    assert!(pos.x > 2.2, "expected forward travel, got x={}", pos.x);
    assert!(pos.y > 0.89 && pos.y < 0.96, "expected resting height ~0.92, got y={}", pos.y);
}

#[test]
fn slides_along_wall_without_tunneling() {
    let mut world = make_floor_world();
    // Vertical wall with front face at x = 1.0.
    world.add_body(
        RigidBody::new_static(Vec3::new(1.5, 1.5, 0.0)),
        Collider::box_half(Vec3::new(0.5, 1.5, 10.0)),
    );
    let cc = KinematicCharacterController::default();
    let mut pos = Vec3::new(0.0, 0.92, 0.0);
    let mut total_hits = 0u32;
    for _ in 0..40 {
        let res = cc.move_character(&world, pos, Vec3::new(0.06, -0.02, 0.06), None);
        pos = res.position;
        total_hits += res.hit_count;
    }
    assert!(total_hits >= 1, "expected wall contact");
    assert!(
        pos.x < 1.0 - cc.config.radius + 1.0e-3,
        "character penetrated wall: x={}",
        pos.x
    );
    assert!(pos.z > 1.8, "character should slide smoothly along Z, got z={}", pos.z);
}

#[test]
fn walks_up_walkable_ramp_and_stops_on_steep_slope() {
    let cc = KinematicCharacterController::default();

    // 25° ramp (walkable, < 45°).
    {
        let mut world = make_floor_world();
        let angle = 25.0_f32.to_radians();
        let mut ramp = RigidBody::new_static(Vec3::new(0.2 * angle.sin(), -0.2 * angle.cos(), 0.0));
        ramp.rotation = Quat::from_axis_angle(Vec3::Z, angle);
        world.add_body(ramp, Collider::box_half(Vec3::new(4.0, 0.2, 3.0)));

        let mut pos = Vec3::new(-0.8, 0.92, 0.0);
        let mut res = cc.move_character(&world, pos, Vec3::ZERO, None);
        for _ in 0..60 {
            res = cc.move_character(&world, pos, Vec3::new(0.04, -0.02, 0.0), None);
            pos = res.position;
        }
        assert!(res.grounded, "character should stay grounded on 25° ramp");
        assert!(pos.y > 1.25, "expected climb up 25° ramp, got y={}", pos.y);
    }

    // 65° ramp (too steep, > 45°).
    {
        let mut world = make_floor_world();
        let angle = 65.0_f32.to_radians();
        let mut ramp = RigidBody::new_static(Vec3::new(0.2 * angle.sin(), -0.2 * angle.cos(), 0.0));
        ramp.rotation = Quat::from_axis_angle(Vec3::Z, angle);
        world.add_body(ramp, Collider::box_half(Vec3::new(4.0, 0.2, 3.0)));

        let mut pos = Vec3::new(-1.0, 0.92, 0.0);
        let mut saw_steep = false;
        for _ in 0..60 {
            let res = cc.move_character(&world, pos, Vec3::new(0.04, -0.02, 0.0), None);
            pos = res.position;
            if res.sliding_down_slope {
                saw_steep = true;
            }
        }
        assert!(saw_steep, "expected sliding_down_slope flag on 65° slope");
        assert!(pos.y < 1.0, "character should not climb 65° slope, got y={}", pos.y);
    }
}

#[test]
fn autosteps_low_stair_but_blocks_tall_wall() {
    let cc = KinematicCharacterController::default();

    // 0.25 m step (< default step_height 0.35 m).
    {
        let mut world = make_floor_world();
        world.add_body(
            RigidBody::new_static(Vec3::new(3.0, 0.125, 0.0)),
            Collider::box_half(Vec3::new(2.0, 0.125, 3.0)),
        );
        let mut pos = Vec3::new(0.0, 0.92, 0.0);
        let mut res = cc.move_character(&world, pos, Vec3::ZERO, None);
        for _ in 0..45 {
            res = cc.move_character(&world, pos, Vec3::new(0.05, -0.02, 0.0), None);
            pos = res.position;
        }
        assert!(res.grounded, "character should land grounded on step");
        assert!(pos.x > 1.2, "expected character on top of step, got x={}", pos.x);
        assert!(pos.y > 1.12, "expected stepped height ~1.17, got y={}", pos.y);
    }

    // 1.2 m wall (> default step_height 0.35 m).
    {
        let mut world = make_floor_world();
        world.add_body(
            RigidBody::new_static(Vec3::new(3.0, 0.6, 0.0)),
            Collider::box_half(Vec3::new(2.0, 0.6, 3.0)),
        );
        let mut pos = Vec3::new(0.0, 0.92, 0.0);
        for _ in 0..45 {
            let res = cc.move_character(&world, pos, Vec3::new(0.05, -0.02, 0.0), None);
            pos = res.position;
        }
        assert!(pos.x < 0.65, "tall wall must block autostep, got x={}", pos.x);
        assert!(pos.y < 1.0, "tall wall must not elevate character, got y={}", pos.y);
    }
}

#[test]
fn excludes_own_body_handle_and_skips_sensors() {
    let mut world = make_floor_world();
    let self_body = world.add_body_handle(
        RigidBody::new_static(Vec3::new(0.0, 0.92, 0.0)),
        Collider::capsule(0.4, 0.5),
    );
    let mut sensor_col = Collider::box_half(Vec3::new(0.2, 2.0, 2.0));
    sensor_col.is_sensor = true;
    world.add_body(RigidBody::new_static(Vec3::new(1.5, 1.0, 0.0)), sensor_col);

    let cc = KinematicCharacterController::default();
    let mut pos = Vec3::new(0.0, 0.92, 0.0);
    for _ in 0..40 {
        let res = cc.move_character(&world, pos, Vec3::new(0.08, -0.02, 0.0), Some(self_body));
        pos = res.position;
    }
    assert!(
        pos.x > 2.8,
        "character should pass through its excluded handle and sensor, got x={}",
        pos.x
    );
}
