// crates/mid-physics/tests/world_handles.rs
// Added by Mid Engine (Apache-2.0): tests for generational BodyHandle, removal, and world queries (Step 2).

use mid_math::{Quat, Vec3};
use mid_parry::query::ShapeCastOptions;
use mid_physics::*;

#[test]
fn remove_body_invalidates_handle_and_reuses_slot_without_shifting_others() {
    let mut world = PhysicsWorld::default();
    let floor = world.add_body_handle(
        RigidBody::new_static(Vec3::new(0.0, -0.5, 0.0)),
        Collider::box_half(Vec3::new(10.0, 0.5, 10.0)),
    );
    let a = world.add_body_handle(
        RigidBody::new_dynamic(Vec3::new(-2.0, 1.0, 0.0), 1.0),
        Collider::sphere(0.5),
    );
    let b = world.add_body_handle(
        RigidBody::new_dynamic(Vec3::new(2.0, 1.0, 0.0), 1.0),
        Collider::sphere(0.5),
    );

    assert_eq!(world.alive_body_count(), 3);
    assert!(world.remove_body(a));
    // Double-remove returns false.
    assert!(!world.remove_body(a));
    assert!(!world.is_alive(a));
    assert!(world.get_body(a).is_none());
    assert_eq!(world.alive_body_count(), 2);

    // Surviving handles and raw indices remain intact.
    assert!(world.is_alive(floor));
    assert!(world.is_alive(b));
    assert!((world.bodies()[b.index as usize].position.x - 2.0).abs() < 1e-5);

    // Reusing the slot increments its generation so old handle `a` stays invalid.
    let c = world.add_body_handle(
        RigidBody::new_dynamic(Vec3::new(0.0, 2.0, 0.0), 1.0),
        Collider::sphere(0.5),
    );
    assert_eq!(c.index, a.index);
    assert_ne!(c.generation, a.generation);
    assert!(!world.is_alive(a));
    assert!(world.is_alive(c));
    assert_eq!(world.alive_body_count(), 3);

    // Stepping with a removed slot stays safe and reports live body_count.
    assert!(world.remove_body(c));
    let mut solver = TgsSoftSolver::new();
    for _ in 0..30 {
        world.step(1.0 / 60.0, &mut solver);
    }
    assert_eq!(world.stats().body_count, 2);
}

#[test]
fn world_spatial_queries_skip_removed_bodies() {
    let mut world = PhysicsWorld::default();
    let near = world.add_body_handle(
        RigidBody::new_static(Vec3::new(0.0, 0.0, 0.0)),
        Collider::sphere(1.0),
    );
    let far = world.add_body_handle(
        RigidBody::new_static(Vec3::new(5.0, 0.0, 0.0)),
        Collider::box_half(Vec3::new(1.0, 2.0, 1.0)),
    );

    let (hit_handle, ray_hit) = world
        .ray_cast(Vec3::new(-5.0, 0.0, 0.0), Vec3::X, 50.0, true)
        .expect("ray should hit near sphere");
    assert_eq!(hit_handle, near);
    assert!((ray_hit.time_of_impact - 4.0).abs() < 1e-4);

    let (proj_handle, proj) = world
        .project_point(Vec3::new(0.0, 2.0, 0.0), true)
        .expect("point projection should find near sphere");
    assert_eq!(proj_handle, near);
    assert!((proj.point.y - 1.0).abs() < 1e-4);

    // Removing `near` causes queries to hit `far`.
    assert!(world.remove_body(near));
    let (hit_after, ray_after) = world
        .ray_cast(Vec3::new(-5.0, 0.0, 0.0), Vec3::X, 50.0, true)
        .expect("ray should now hit far box");
    assert_eq!(hit_after, far);
    assert!((ray_after.time_of_impact - 9.0).abs() < 1e-4);

    let probe = Collider::sphere(0.5);
    let (cast_handle, cast_hit) = world
        .shape_cast(
            &probe,
            Vec3::new(-5.0, 0.0, 0.0),
            Quat::IDENTITY,
            Vec3::new(2.0, 0.0, 0.0),
            ShapeCastOptions::with_max_time_of_impact(10.0),
        )
        .expect("shape cast should hit far box");
    assert_eq!(cast_handle, far);
    assert!((cast_hit.time_of_impact - 4.25).abs() < 1e-3);
}
