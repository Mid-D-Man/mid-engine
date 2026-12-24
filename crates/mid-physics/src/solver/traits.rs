// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "solver/traits.rs"
// ============================================================================
//! Shared configuration and trait interface for deterministic contact solvers.

use crate::body::RigidBody;
use crate::collision::ContactManifold;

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
            velocity_iterations: 8,
            substeps: 4,
            slop: 0.005,
            baumgarte: 0.25,
            max_correction_per_step: 0.15,
            restitution_threshold: 0.8,
            soft_hz: 30.0,
            soft_damping_ratio: 1.0,
        }
    }
}

/// Deterministic contact solver interface evaluated by the M1 Decision Gate.
pub trait ContactSolver {
    /// Short identifier displayed in editor/CI benchmarks.
    fn name(&self) -> &'static str;

    /// Solves velocity constraints (normal impulse + Coulomb tangent friction)
    /// for all canonically ordered manifolds.
    fn solve_velocities(
        &mut self,
        bodies: &mut [RigidBody],
        manifolds: &[ContactManifold],
        dt: f32,
        config: &SolverConfig,
    );

    /// Resolves residual overlap so stacked shapes do not sink over time.
    fn solve_positions(
        &mut self,
        bodies: &mut [RigidBody],
        manifolds: &[ContactManifold],
        config: &SolverConfig,
    );
}
