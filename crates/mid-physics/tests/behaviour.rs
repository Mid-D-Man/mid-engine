// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "tests/behaviour.rs"
// ============================================================================
// crates/mid-physics/tests/behaviour.rs

use mid_math::Vec3;
use mid_physics::*;

fn world_with_floor(half_width: f32) -> PhysicsWorld {
    let mut w = PhysicsWorld::default();
    let floor = RigidBody::new_static(Vec3::new(0.0, -0.5, 0.0));
    w.add_body(
        floor,
        Collider::box_half(Vec3::new(half_width, 0.5, half_width)),
    );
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
fn a_box_rests_on_a_larger_floor() {
    let mut w = world_with_floor(20.0);
    add_box(&mut w, 0.5);
    run(&mut w, 300);
    let y = w.bodies()[1].position.y;
    assert!((y - 0.5).abs() < 0.05, "box ended at y = {y}");
}

#[test]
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
fn a_stack_of_three_falls_asleep() {
    let mut w = world_with_floor(0.5);
    for i in 0..3 {
        add_box(&mut w, 0.5 + i as f32);
    }
    run(&mut w, 1200);
    assert_eq!(w.stats().sleeping_bodies, 3);
}

#[test]
fn a_ball_bounces_with_pgs() {
    let mut w = world_with_floor(5.0);
    let mut ball = RigidBody::new_dynamic(Vec3::new(0.0, 3.0, 0.0), 1.0);
    ball.set_sphere_inertia(0.5);
    ball.material.restitution = 0.8;
    w.add_body(ball, Collider::sphere(0.5));
    let mut solver = PgsSolver::new();
    let (mut hit, mut peak) = (false, 0.0_f32);
    for _ in 0..180 {
        w.step(1.0 / 60.0, &mut solver);
        hit |= w.stats().manifold_count > 0;
        if hit {
            peak = peak.max(w.bodies()[1].position.y);
        }
    }
    assert!(peak > 1.5, "PGS highest point after the hit was y = {peak}");
}

#[test]
fn obb_large_floor_produces_four_clipped_contacts() {
    let floor = Collider::box_half(Vec3::new(20.0, 0.5, 20.0));
    let box_col = Collider::box_half(Vec3::splat(0.5));
    let mf = generate_manifold(
        0,
        Vec3::new(0.0, -0.5, 0.0),
        mid_math::Quat::IDENTITY,
        &floor,
        1,
        Vec3::new(0.0, 0.49, 0.0),
        mid_math::Quat::IDENTITY,
        &box_col,
    )
    .expect("box resting on floor should generate a manifold");
    assert_eq!(mf.point_count, 4);
    for cp in mf.active_points() {
        assert!(cp.point_a.x.abs() <= 0.55 && cp.point_a.z.abs() <= 0.55);
    }
}

#[test]
fn a_tower_of_ten_stays_standing() {
    let mut w = world_with_floor(20.0);
    for i in 0..10 {
        add_box(&mut w, 0.5 + i as f32);
    }
    run(&mut w, 600);
    let top = w.bodies()[10].position;
    let drift = (top.x * top.x + top.z * top.z).sqrt();
    assert!(
        top.y > 9.2 && drift < 0.25,
        "top box at y = {}, drift {drift}",
        top.y
    );
}
