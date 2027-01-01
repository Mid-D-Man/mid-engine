// crates/mid-physics/tests/ccd.rs
// Added by Mid Engine (Apache-2.0): integration tests for Step 4 opt-in CCD.

use mid_math::Vec3;
use mid_physics::*;

fn make_thin_wall_world() -> (PhysicsWorld, BodyHandle) {
    let mut world = PhysicsWorld::new(Vec3::ZERO);
    let mut wall = RigidBody::new_static(Vec3::ZERO);
    wall.material.restitution = 0.0;
    let wall_h = world.add_body_handle(wall, Collider::box_half(Vec3::new(0.05, 5.0, 5.0)));
    (world, wall_h)
}

fn spawn_bullet(world: &mut PhysicsWorld, pos: Vec3, vx: f32, ccd: bool, restitution: f32) -> BodyHandle {
    let mut b = RigidBody::new_dynamic(pos, 1.0);
    b.set_sphere_inertia(0.1);
    b.linear_velocity = Vec3::new(vx, 0.0, 0.0);
    b.linear_damping = 0.0;
    b.angular_damping = 0.0;
    b.material.restitution = restitution;
    b.ccd_enabled = ccd;
    world.add_body_handle(b, Collider::sphere(0.1))
}

#[test]
fn fast_sphere_with_ccd_stops_at_thin_wall() {
    let (mut world, _wall) = make_thin_wall_world();
    let bullet = spawn_bullet(&mut world, Vec3::new(-2.0, 0.0, 0.0), 200.0, true, 0.0);
    let mut solver = TgsSoftSolver::new();

    let mut total_hits = 0u32;
    for _ in 0..5 {
        world.step(1.0 / 60.0, &mut solver);
        total_hits += world.last_ccd_hits();
    }

    let b = world.get_body(bullet).unwrap();
    assert!(total_hits >= 1, "expected at least one CCD hit, got {total_hits}");
    assert!(
        b.position.x < -0.05,
        "CCD bullet tunneled into or past wall: x={}",
        b.position.x
    );
    assert!(
        b.linear_velocity.x.abs() < 1e-2,
        "inelastic CCD bullet should stop, got vx={}",
        b.linear_velocity.x
    );
}

#[test]
fn fast_sphere_without_ccd_tunnels_through_thin_wall() {
    let (mut world, _wall) = make_thin_wall_world();
    let bullet = spawn_bullet(&mut world, Vec3::new(-2.0, 0.0, 0.0), 200.0, false, 0.0);
    let mut solver = TgsSoftSolver::new();

    world.step(1.0 / 60.0, &mut solver);

    let b = world.get_body(bullet).unwrap();
    assert_eq!(world.last_ccd_hits(), 0);
    assert!(
        b.position.x > 0.05,
        "expected non-CCD bullet to tunnel past thin wall, got x={}",
        b.position.x
    );
}

#[test]
fn fast_ccd_sphere_bounces_off_elastic_thin_wall() {
    let (mut world, wall_h) = make_thin_wall_world();
    world.get_body_mut(wall_h).unwrap().material.restitution = 0.8;
    let bullet = spawn_bullet(&mut world, Vec3::new(-2.0, 0.0, 0.0), 200.0, true, 0.8);
    let mut solver = TgsSoftSolver::new();

    world.step(1.0 / 60.0, &mut solver);

    let b = world.get_body(bullet).unwrap();
    assert_eq!(world.last_ccd_hits(), 1);
    assert!(b.position.x < -0.05, "bullet should bounce before wall: x={}", b.position.x);
    assert!(
        b.linear_velocity.x < -100.0,
        "elastic CCD bullet should reflect backward, got vx={}",
        b.linear_velocity.x
    );
}

#[test]
fn head_on_ccd_spheres_do_not_pass_through() {
    let mut world = PhysicsWorld::new(Vec3::ZERO);
    let mut a = RigidBody::new_dynamic(Vec3::new(-2.0, 0.0, 0.0), 1.0);
    a.set_sphere_inertia(0.2);
    a.linear_velocity = Vec3::new(150.0, 0.0, 0.0);
    a.linear_damping = 0.0;
    a.material.restitution = 0.5;
    a.ccd_enabled = true;
    let ha = world.add_body_handle(a, Collider::sphere(0.2));

    let mut b = RigidBody::new_dynamic(Vec3::new(2.0, 0.0, 0.0), 1.0);
    b.set_sphere_inertia(0.2);
    b.linear_velocity = Vec3::new(-150.0, 0.0, 0.0);
    b.linear_damping = 0.0;
    b.material.restitution = 0.5;
    b.ccd_enabled = true;
    let hb = world.add_body_handle(b, Collider::sphere(0.2));

    let mut solver = TgsSoftSolver::new();
    world.step(1.0 / 60.0, &mut solver);

    let ba = world.get_body(ha).unwrap();
    let bb = world.get_body(hb).unwrap();
    assert_eq!(world.last_ccd_hits(), 1, "head-on CCD pair should resolve once");
    assert!(
        ba.position.x < bb.position.x && ba.position.x < 0.0 && bb.position.x > 0.0,
        "spheres passed through: a.x={}, b.x={}",
        ba.position.x,
        bb.position.x
    );
    assert!(ba.linear_velocity.x < 0.0, "sphere A should rebound left");
    assert!(bb.linear_velocity.x > 0.0, "sphere B should rebound right");
}

#[test]
fn ccd_respects_joint_no_collide_and_removed_bodies() {
    let (mut world, wall) = make_thin_wall_world();
    let bullet = spawn_bullet(&mut world, Vec3::new(-2.0, 0.0, 0.0), 200.0, true, 0.0);
    let mut joint = Joint::distance(wall, bullet, Vec3::ZERO, Vec3::ZERO, 2.0);
    joint.kind = JointKind::Distance {
        rest_length: 2.0,
        min_length: Some(0.0),
        max_length: Some(100.0),
        compliance: 0.0,
    };
    joint.collide_connected = false;
    world.add_joint(joint).expect("joint should attach");

    let mut solver = TgsSoftSolver::new();
    world.step(1.0 / 60.0, &mut solver);

    assert_eq!(world.last_ccd_hits(), 0, "no_collide joint pair must skip CCD");
    assert!(
        world.get_body(bullet).unwrap().position.x > 0.05,
        "suppressed bullet should pass through linked wall"
    );

    // Removed static wall must also be ignored by CCD.
    let mut world2 = PhysicsWorld::new(Vec3::ZERO);
    let ghost_wall = world2.add_body_handle(
        RigidBody::new_static(Vec3::ZERO),
        Collider::box_half(Vec3::new(0.05, 5.0, 5.0)),
    );
    assert!(world2.remove_body(ghost_wall));
    let b2 = spawn_bullet(&mut world2, Vec3::new(-2.0, 0.0, 0.0), 200.0, true, 0.0);
    world2.step(1.0 / 60.0, &mut solver);
    assert_eq!(world2.last_ccd_hits(), 0);
    assert!(world2.get_body(b2).unwrap().position.x > 0.05);
}
