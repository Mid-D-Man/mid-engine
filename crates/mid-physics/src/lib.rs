// crates/mid-physics/src/lib.rs
//! `mid-physics` — Deterministic M1 rigid-body physics core for Mid Engine.
//!
//! # Architecture
//! - Zero external dependencies beyond `mid-math` and `mid-geom`.
//! - `#![forbid(unsafe_code)]` across the pure Rust simulation core.
//! - Pluggable [`ContactSolver`] seam keeping the **TGS Soft vs PGS** Decision
//!   Gate open for real benchmark data on target Android hardware (Exynos 850).
//! - Scalar [`Real`] trait seam reserving a future fixed-point rollback backend
//!   built on `mid-math::fixed` (`Fixed12` / `Fixed16`).
//! - Cosmetic jiggle / 3D muscle bulge remains isolated in a separate
//!   client-side `jiggle_core` crate and never enters deterministic gameplay ticks.
//!
//! # Wiring into `crates/mid-geom` before compiling
//! 1. Copy `drafts/mid-geom/bvh.rs` -> `crates/mid-geom/src/d3/bvh.rs`.
//! 2. Copy `drafts/mid-geom/obb.rs` -> `crates/mid-geom/src/d3/shapes/obb.rs`.
//! 3. In `crates/mid-geom/src/d3/shapes/mod.rs`, add `pub mod obb; pub use obb::{OBB, capsule_intersects_aabb};`.
//! 4. In `crates/mid-geom/src/d3/mod.rs`, add `pub mod bvh; pub use bvh::{BvhNode, DynamicBvh, NULL_NODE};`.
//! 5. Re-export `DynamicBvh` and `OBB` from `crates/mid-geom/src/lib.rs`.
//! 6. Run `cargo test -p mid-geom -p mid-physics`.

#![forbid(unsafe_code)]

pub mod body;
pub mod collider;
pub mod narrowphase;
pub mod real;
pub mod solver;
pub mod world;

pub use body::{integrate, PhysicsMaterial, RigidBody};
pub use collider::{Collider, ColliderShape, WorldObb};
pub use narrowphase::{generate_manifold, ContactManifold, ContactPoint, MAX_MANIFOLD_POINTS};
pub use real::{world_to_sim_origin, Real, SimScalar};
pub use solver::{ContactSolver, PgsSolver, SolverConfig, TgsSoftSolver};
pub use world::{PhysicsStats, PhysicsWorld};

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
                let mut box_body = RigidBody::new_dynamic(Vec3::new(0.0, 0.5 + i as f32 * 1.05, 0.0), 1.0);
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
    #[should_panic]
    fn dynamic_body_rejects_zero_mass() {
        let _ = RigidBody::new_dynamic(Vec3::ZERO, 0.0);
    }
}
