// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "lib.rs"
// ============================================================================
//! `mid-physics` — Deterministic M1 rigid-body physics core for Mid Engine.
//!
//! Organized into domain subfolders:
//! - [`math`] — `Real` scalar seam, `SimScalar`, and LWC origin shift (`DVec3::to_view_relative`).
//! - [`body`] — `RigidBody`, `PhysicsMaterial`, inertia helpers, sleep state, and integration.
//! - [`collision`] — `Collider`, `ColliderShape`, `WorldObb`, and narrowphase manifolds.
//! - [`solver`] — `ContactSolver` Decision Gate trait, `PgsSolver`, `TgsSoftSolver`, and relaxation.
//! - [`world`] — Zero-alloc fixed-timestep `PhysicsWorld` and `PhysicsStats`.
//!
//! Cosmetic jiggle and 3D muscle bulge remain isolated in a separate
//! client-side `jiggle_core` crate and never enter deterministic gameplay ticks.

#![forbid(unsafe_code)]

pub mod body;
pub mod character;
pub mod collision;
pub mod joints;
pub mod math;
pub mod solver;
pub mod world;

pub use body::{integrate, PhysicsMaterial, RigidBody};
pub use character::{CharacterConfig, CharacterMoveResult, KinematicCharacterController};
pub use collision::{
    aabb_from_parry, aabb_to_parry, capsule_to_parry, ccd_min_extent, collider_to_parry,
    generate_manifold, swept_aabb, CcdHit, CCD_SKIN_FRACTION,
    obb_to_parry, parry_cast_shapes, parry_contact, parry_distance, parry_intersects,
    parry_project_point, parry_ray_cast, parry_world_aabb,
    sphere_to_parry, Collider, ColliderShape, ContactManifold, ContactPoint, ParryColliderShape,
    WorldObb, MAX_MANIFOLD_POINTS,
};
pub use joints::{Joint, JointHandle, JointKind};
pub use math::{world_to_sim_origin, Real, SimScalar};
pub use solver::{ContactSolver, PgsSolver, SolverConfig, TgsSoftSolver};
pub use world::{BodyHandle, PhysicsStats, PhysicsWorld};

#[cfg(test)]
mod tests {
    use mid_math::{Quat, Vec3};

    use super::*;

    fn make_floor_and_sphere(restitution: f32) -> PhysicsWorld {
        let mut world = PhysicsWorld::new(Vec3::new(0.0, -9.81, 0.0));
        let mut floor = RigidBody::new_static(Vec3::new(0.0, -0.5, 0.0));
        floor.material.restitution = restitution;
        world.add_body(floor, Collider::box_half(Vec3::new(10.0, 0.5, 10.0)));

        let mut ball = RigidBody::new_dynamic(Vec3::new(0.0, 3.0, 0.0), 1.0);
        ball.set_sphere_inertia(0.5);
        ball.material.restitution = restitution;
        world.add_body(ball, Collider::sphere(0.5));
        world
    }

    #[test]
    fn static_body_never_moves() {
        let mut world = make_floor_and_sphere(0.3);
        let mut solver = TgsSoftSolver::new();
        for _ in 0..120 {
            world.step(1.0 / 60.0, &mut solver);
        }
        assert_eq!(world.bodies()[0].position, Vec3::new(0.0, -0.5, 0.0));
        assert_eq!(world.bodies()[0].linear_velocity, Vec3::ZERO);
    }

    #[test]
    fn sphere_rests_above_floor_for_both_solvers() {
        for use_tgs in [true, false] {
            let mut world = make_floor_and_sphere(0.1);
            let mut tgs = TgsSoftSolver::new();
            let mut pgs = PgsSolver::new();
            for _ in 0..240 {
                if use_tgs {
                    world.step(1.0 / 60.0, &mut tgs);
                } else {
                    world.step(1.0 / 60.0, &mut pgs);
                }
            }
            let ball = &world.bodies()[1];
            assert!(
                ball.position.y > 0.45 && ball.position.y < 0.58,
                "solver {} left ball at y={}",
                if use_tgs { "TGS Soft" } else { "PGS" },
                ball.position.y
            );
        }
    }

    #[test]
    fn identical_runs_are_bit_deterministic() {
        let run = || {
            let mut world = PhysicsWorld::new(Vec3::new(0.0, -9.81, 0.0));
            world.add_body(
                RigidBody::new_static(Vec3::new(0.0, -0.5, 0.0)),
                Collider::box_half(Vec3::new(12.0, 0.5, 12.0)),
            );
            for i in 0..4 {
                let mut box_body =
                    RigidBody::new_dynamic(Vec3::new(0.0, 0.5 + i as f32 * 1.05, 0.0), 1.0);
                box_body.set_box_inertia(Vec3::splat(0.5));
                world.add_body(box_body, Collider::box_half(Vec3::splat(0.5)));
            }
            let mut solver = TgsSoftSolver::new();
            for _ in 0..180 {
                world.step(1.0 / 60.0, &mut solver);
            }
            world.bodies().to_vec()
        };

        let a = run();
        let b = run();
        assert_eq!(a.len(), b.len());
        for (ba, bb) in a.iter().zip(b.iter()) {
            assert_eq!(ba.position.x.to_bits(), bb.position.x.to_bits());
            assert_eq!(ba.position.y.to_bits(), bb.position.y.to_bits());
            assert_eq!(ba.position.z.to_bits(), bb.position.z.to_bits());
            assert_eq!(ba.rotation.w.to_bits(), bb.rotation.w.to_bits());
        }
    }

    #[test]
    fn off_center_impulse_produces_angular_velocity() {
        let mut body = RigidBody::new_dynamic(Vec3::ZERO, 2.0);
        body.set_box_inertia(Vec3::splat(0.5));
        body.apply_impulse(Vec3::new(4.0, 0.0, 0.0), Vec3::new(0.0, 0.5, 0.0));
        assert!(body.linear_velocity.x > 0.0);
        assert!(body.angular_velocity.z.abs() > 0.0);
        body.integrate_position(1.0 / 60.0);
        assert_ne!(body.rotation, Quat::IDENTITY);
    }

    #[test]
    fn calm_body_eventually_sleeps() {
        let mut world = make_floor_and_sphere(0.0);
        let mut solver = PgsSolver::new();
        for _ in 0..300 {
            world.step(1.0 / 60.0, &mut solver);
        }
        assert!(world.bodies()[1].sleeping, "resting ball should enter sleep");
        assert_eq!(world.stats().sleeping_bodies, 1);
    }

    #[test]
    fn sim_scalar_and_lwc_shift_work() {
        let s: SimScalar = 1.0;
        let p = mid_math::DVec3::new(100_000.5, 2.0, -50.25);
        let origin = mid_math::DVec3::new(100_000.0, 0.0, -50.0);
        let rel = world_to_sim_origin(p, origin);
        assert!((rel.x - 0.5 * s).abs() < 1e-4);
    }

    #[test]
    #[should_panic]
    fn dynamic_body_rejects_zero_mass() {
        let _ = RigidBody::new_dynamic(Vec3::ZERO, 0.0);
    }
}
