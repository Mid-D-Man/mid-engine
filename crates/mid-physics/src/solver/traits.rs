// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "solver/traits.rs"
// ============================================================================
//! Shared configuration and trait interface for deterministic contact solvers.

use mid_math::Vec3;

use crate::body::RigidBody;
use crate::collision::ContactManifold;

/// Cached impulse entry keyed deterministically by `(body_a, body_b, feature_id)`
/// with last world-space `point_a` for spatial warm-start fallback across face/edge flips.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CachedImpulse {
    pub key: (u32, u32, u32),
    pub point_a: Vec3,
    pub jn: f32,
    pub jt1: f32,
    pub jt2: f32,
}

/// Shared solver tuning knobs across PGS and TGS Soft backends.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolverConfig {
    /// Constraint iterations per step (PGS) or total iteration budget (TGS Soft).
    pub velocity_iterations: u32,
    /// Number of TGS substeps per fixed physics tick (ignored by PGS).
    pub substeps: u32,
    /// Allowed penetration depth before positional correction activates (meters).
    pub slop: f32,
    /// Fraction of overlap resolved per step in PGS Baumgarte bias.
    pub baumgarte: f32,
    /// Maximum linear position push per step to prevent depenetration explosions.
    pub max_correction_per_step: f32,
    /// Minimum normal closing speed (m/s) required to trigger bounce restitution.
    pub restitution_threshold: f32,
    /// Soft contact natural frequency in Hz (TGS Soft).
    pub soft_hz: f32,
    /// Soft contact damping ratio (1.0 = critically damped, TGS Soft).
    pub soft_damping_ratio: f32,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            velocity_iterations: 16,
            substeps: 8,
            slop: 0.005,
            baumgarte: 0.25,
            max_correction_per_step: 0.15,
            restitution_threshold: 0.8,
            soft_hz: 30.0,
            // Box2D 3 uses 10. At 1, a ten-box tower drifts apart within seconds.
            soft_damping_ratio: 10.0,
        }
    }
}

/// Deterministic contact solver interface evaluated by the M1 Decision Gate.
pub trait ContactSolver {
    /// Short identifier displayed in editor/CI benchmarks.
    fn name(&self) -> &'static str;

    /// Number of world-driven substeps requested per fixed tick.
    /// `PgsSolver` returns `1`; `TgsSoftSolver` returns `config.substeps.max(1)`.
    fn requested_substeps(&self, _config: &SolverConfig) -> u32 {
        1
    }

    /// Clears warm-starting impulse history (useful on teleports/scene resets).
    fn reset_cache(&mut self) {}

    /// Solves velocity constraints (normal impulse + Coulomb tangent friction)
    /// for all canonically ordered manifolds.
    fn solve_velocities(
        &mut self,
        bodies: &mut [RigidBody],
        manifolds: &[ContactManifold],
        dt: f32,
        config: &SolverConfig,
    );

    /// Substep-aware velocity solve used by [`crate::PhysicsWorld`].
    /// `capture_restitution` should be `true` only on the first substep of a tick
    /// (or when solving a single-step tick). `apply_bias` is `false` for the
    /// final relaxation pass.
    fn solve_velocities_step(
        &mut self,
        bodies: &mut [RigidBody],
        manifolds: &[ContactManifold],
        dt: f32,
        config: &SolverConfig,
        _capture_restitution: bool,
        _apply_bias: bool,
    ) {
        self.solve_velocities(bodies, manifolds, dt, config);
    }

    /// Resolves residual overlap so stacked shapes do not sink over time.
    fn solve_positions(
        &mut self,
        bodies: &mut [RigidBody],
        manifolds: &[ContactManifold],
        config: &SolverConfig,
    );
}
