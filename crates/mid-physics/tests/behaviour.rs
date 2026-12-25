// ============================================================================
// NOTICE: These tests reproduce defects written up in docs/research-physics.md.
// They are ignored so CI stays green. Run them with:
//   cargo test -p mid-physics --test behaviour -- --ignored
// Remove each `#[ignore]` as its defect is fixed.
// ============================================================================
// crates/mid-physics/tests/behaviour.rs

use mid_math::Vec3;
use mid_physics::*;

fn world_with_floor(half_width: f32) -> PhysicsWorld {
    let mut w = PhysicsWorld::default();
    let floor = RigidBody::new_static(Vec3::new(0.0, -0.5, 0.0));
    w.add_body(floor, Collider::box_half(Vec3::new(half_width, 0.5, half_width)));
    w
}

fn add_box(w: &mut PhysicsWorld, y: f32) {
    let mut b = RigidBody::new_dynamic(Vec3::new(0.0, y, 0.0), 1.0);
    b.set_box_inertia(Vec3::splat(0.5));
    w.add_body(b, Collider::box_half(Vec3::splat(0.5)));
}

fn run(w: &mut PhysicsWorld, ticks: u32) {
    let mut solver = TgsSoftSolver::new();
    for _ in 0..ticks {
        w.step(1.0 / 60.0, &mut solver);
    }
}

#[test]
#[ignore = "known defect, see docs/research-physics.md"]
fn a_box_rests_on_a_larger_floor() {
    let mut w = world_with_floor(20.0);
    add_box(&mut w, 0.5);
    run(&mut w, 300);
    let y = w.bodies()[1].position.y;
    assert!((y - 0.5).abs() < 0.05, "box ended at y = {y}");
}

#[test]
#[ignore = "known defect, see docs/research-physics.md"]
fn a_ball_bounces() {
    let mut w = world_with_floor(5.0);
    let mut ball = RigidBody::new_dynamic(Vec3::new(0.0, 3.0, 0.0), 1.0);
    ball.set_sphere_inertia(0.5);
    ball.material.restitution = 0.8;
    w.add_body(ball, Collider::sphere(0.5));
    let mut solver = TgsSoftSolver::new();
    let (mut hit, mut peak) = (false, 0.0_f32);
    for _ in 0..180 {
        w.step(1.0 / 60.0, &mut solver);
        hit |= w.stats().manifold_count > 0;
        if hit {
            peak = peak.max(w.bodies()[1].position.y);
        }
    }
    assert!(peak > 1.5, "highest point after the hit was y = {peak}");
}

#[test]
#[ignore = "known defect, see docs/research-physics.md"]
fn a_stack_of_three_falls_asleep() {
    // The base matches the boxes, so this test does not depend on the floor bug.
    let mut w = world_with_floor(0.5);
    for i in 0..3 {
        add_box(&mut w, 0.5 + i as f32);
    }
    run(&mut w, 1200);
    assert_eq!(w.stats().sleeping_bodies, 3);
}
