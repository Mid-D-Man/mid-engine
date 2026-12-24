// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "solver/tgs_soft.rs"
// ============================================================================
//! Soft-constraint Temporal Gauss-Seidel (TGS Soft) contact solver.

use crate::body::RigidBody;
use crate::collision::ContactManifold;
use crate::solver::position::{
    apply_pair_impulse, apply_positional_correction, effective_mass, tangent_basis,
};
use crate::solver::{ContactSolver, SolverConfig};

/// Box2D v3 / Avian inspired substepped soft-constraint contact solver.
#[derive(Debug, Default, Clone)]
pub struct TgsSoftSolver {
    normal_impulses: Vec<f32>,
    tangent1_impulses: Vec<f32>,
    tangent2_impulses: Vec<f32>,
}

impl TgsSoftSolver {
    pub fn new() -> Self {
        Self::default()
    }
}

impl ContactSolver for TgsSoftSolver {
    fn name(&self) -> &'static str {
        "TGS Soft"
    }

    fn solve_velocities(
        &mut self,
        bodies: &mut [RigidBody],
        manifolds: &[ContactManifold],
        dt: f32,
        config: &SolverConfig,
    ) {
        let total_pts: usize = manifolds.iter().map(|m| m.point_count as usize).sum();
        self.normal_impulses.clear();
        self.normal_impulses.resize(total_pts, 0.0);
        self.tangent1_impulses.clear();
        self.tangent1_impulses.resize(total_pts, 0.0);
        self.tangent2_impulses.clear();
        self.tangent2_impulses.resize(total_pts, 0.0);

        let substeps = config.substeps.max(1);
        let h = dt / (substeps as f32);
        if h <= 1e-6 {
            return;
        }

        let omega = 2.0 * core::f32::consts::PI * config.soft_hz.max(1.0);
        let zeta = config.soft_damping_ratio.max(0.0);
        let a1 = 2.0 * zeta + h * omega;
        let a2 = h * omega * a1;
        let a3 = 1.0 / (1.0 + a2);
        let bias_rate = omega / a1;
        let mass_scale = a2 * a3;
        let impulse_scale = a3;

        let inner_iters = (config.velocity_iterations / substeps).max(1);

        for sub in 0..substeps {
            let allow_restitution = sub == 0;
            for _ in 0..inner_iters {
                let mut slot = 0usize;
                for mf in manifolds {
                    let ia = mf.body_a as usize;
                    let ib = mf.body_b as usize;
                    if bodies[ia].is_static() && bodies[ib].is_static() {
                        slot += mf.point_count as usize;
                        continue;
                    }
                    let n = mf.normal;
                    let (t1, t2) = tangent_basis(n);

                    for cp in mf.active_points() {
                        let r_a = cp.point_a - bodies[ia].position;
                        let r_b = cp.point_b - bodies[ib].position;

                        let rel_v = bodies[ib].velocity_at_offset(r_b)
                            - bodies[ia].velocity_at_offset(r_a);
                        let vn = rel_v.dot(n);

                        let pen = (cp.penetration - config.slop).max(0.0);
                        let bias = if allow_restitution && vn < -config.restitution_threshold {
                            mf.restitution * vn
                        } else {
                            -bias_rate * pen
                        };

                        let eff_n = effective_mass(&bodies[ia], &bodies[ib], r_a, r_b, n);
                        let old_jn = self.normal_impulses[slot];
                        let raw_jn = -eff_n * mass_scale * (vn + bias) - impulse_scale * old_jn;
                        let new_jn = (old_jn + raw_jn).max(0.0);
                        let delta_jn = new_jn - old_jn;
                        self.normal_impulses[slot] = new_jn;
                        apply_pair_impulse(bodies, ia, ib, n * delta_jn, r_a, r_b);

                        let max_jt = mf.friction * new_jn;
                        let rel_v_after = bodies[ib].velocity_at_offset(r_b)
                            - bodies[ia].velocity_at_offset(r_a);

                        let eff_t1 = effective_mass(&bodies[ia], &bodies[ib], r_a, r_b, t1);
                        let old_t1 = self.tangent1_impulses[slot];
                        let new_t1 = (old_t1 - rel_v_after.dot(t1) * eff_t1).clamp(-max_jt, max_jt);
                        self.tangent1_impulses[slot] = new_t1;
                        apply_pair_impulse(bodies, ia, ib, t1 * (new_t1 - old_t1), r_a, r_b);

                        let eff_t2 = effective_mass(&bodies[ia], &bodies[ib], r_a, r_b, t2);
                        let old_t2 = self.tangent2_impulses[slot];
                        let new_t2 = (old_t2 - rel_v_after.dot(t2) * eff_t2).clamp(-max_jt, max_jt);
                        self.tangent2_impulses[slot] = new_t2;
                        apply_pair_impulse(bodies, ia, ib, t2 * (new_t2 - old_t2), r_a, r_b);

                        slot += 1;
                    }
                }
            }
        }
    }

    fn solve_positions(
        &mut self,
        bodies: &mut [RigidBody],
        manifolds: &[ContactManifold],
        config: &SolverConfig,
    ) {
        apply_positional_correction(bodies, manifolds, config, 0.35);
    }
}
