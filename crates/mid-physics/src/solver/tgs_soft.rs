// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "solver/tgs_soft.rs"
// ============================================================================
//! Substepped soft-constraint (TGS Soft / Box2D v3 style) contact solver
//! with pre-solve restitution capture, deterministic feature-ID + spatial
//! warm starting, and separated normal/friction symmetric Gauss-Seidel sweeps.
//!
//! `PhysicsWorld::step` queries [`ContactSolver::requested_substeps`] and calls
//! [`ContactSolver::solve_velocities_step`] once per real substep `h = dt / N`,
//! integrating positions and refreshing contact penetrations between substeps,
//! followed by a zero-bias relaxation pass.

use crate::body::RigidBody;
use crate::collision::ContactManifold;
use crate::solver::position::{
    apply_pair_impulse, apply_positional_correction, effective_mass, lookup_cached_impulse,
    tangent_basis,
};
use crate::solver::traits::CachedImpulse;
use crate::solver::{ContactSolver, SolverConfig};

/// Box2D v3 / Avian inspired substepped soft-constraint contact solver.
#[derive(Debug, Default, Clone)]
pub struct TgsSoftSolver {
    normal_impulses: Vec<f32>,
    tangent1_impulses: Vec<f32>,
    tangent2_impulses: Vec<f32>,
    restitution_bias: Vec<f32>,
    prev_cache: Vec<CachedImpulse>,
    curr_cache: Vec<CachedImpulse>,
    manifold_offsets: Vec<usize>,
    sweep_parity: u32,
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

    fn requested_substeps(&self, config: &SolverConfig) -> u32 {
        config.substeps.max(1)
    }

    fn reset_cache(&mut self) {
        self.prev_cache.clear();
        self.curr_cache.clear();
        self.sweep_parity = 0;
    }

    fn solve_velocities(
        &mut self,
        bodies: &mut [RigidBody],
        manifolds: &[ContactManifold],
        dt: f32,
        config: &SolverConfig,
    ) {
        // Standalone fallback (outside PhysicsWorld::step): run soft solve over full `dt`.
        self.solve_velocities_step(bodies, manifolds, dt, config, true, true);
    }

    fn solve_velocities_step(
        &mut self,
        bodies: &mut [RigidBody],
        manifolds: &[ContactManifold],
        h: f32,
        config: &SolverConfig,
        capture_restitution: bool,
        apply_bias: bool,
    ) {
        if h <= 1e-6 {
            return;
        }
        let total_pts: usize = manifolds.iter().map(|m| m.point_count as usize).sum();
        self.normal_impulses.clear();
        self.normal_impulses.resize(total_pts, 0.0);
        self.tangent1_impulses.clear();
        self.tangent1_impulses.resize(total_pts, 0.0);
        self.tangent2_impulses.clear();
        self.tangent2_impulses.resize(total_pts, 0.0);
        if capture_restitution || self.restitution_bias.len() != total_pts {
            self.restitution_bias.clear();
            self.restitution_bias.resize(total_pts, 0.0);
        }

        // Pre-pass: record manifold slot offsets, capture restitution ONCE per tick,
        // and warm-start resting contacts via exact feature-ID + spatial fallback.
        self.manifold_offsets.clear();
        self.manifold_offsets.reserve(manifolds.len());
        let mut slot = 0usize;
        for mf in manifolds {
            self.manifold_offsets.push(slot);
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
                let rel_v =
                    bodies[ib].velocity_at_offset(r_b) - bodies[ia].velocity_at_offset(r_a);
                let vn_pre = rel_v.dot(n);
                if capture_restitution {
                    self.restitution_bias[slot] = if vn_pre < -config.restitution_threshold {
                        mf.restitution * vn_pre
                    } else {
                        0.0
                    };
                }
                let key = (mf.body_a, mf.body_b, cp.feature_id);
                let (wj_n, wj_t1, wj_t2) =
                    lookup_cached_impulse(&self.prev_cache, key, cp.point_a);
                if apply_bias && wj_n > 0.0 && self.restitution_bias[slot] == 0.0 {
                    self.normal_impulses[slot] = wj_n;
                    self.tangent1_impulses[slot] = wj_t1;
                    self.tangent2_impulses[slot] = wj_t2;
                    let warm = n * wj_n + t1 * wj_t1 + t2 * wj_t2;
                    apply_pair_impulse(bodies, ia, ib, warm, r_a, r_b);
                }
                slot += 1;
            }
        }

        // Soft-constraint coefficients computed strictly for the actual substep `h`.
        let omega = 2.0 * core::f32::consts::PI * config.soft_hz.max(1.0);
        let zeta = config.soft_damping_ratio.max(0.0);
        let a1 = 2.0 * zeta + h * omega;
        let a2 = h * omega * a1;
        let a3 = 1.0 / (1.0 + a2);
        let bias_rate = omega / a1;
        let mass_scale = a2 * a3;
        let impulse_scale = a3;

        let substeps = config.substeps.max(1);
        let inner_iters = if apply_bias {
            (config.velocity_iterations / substeps).max(2)
        } else {
            // Relaxation pass: remove excess energy cleanly.
            1
        };

        let mf_len = manifolds.len();
        let parity = self.sweep_parity as usize;
        for iter in 0..inner_iters {
            let iter_u = iter as usize;
            let rev_m = (iter_u & 1) == 1;
            let rev_c = ((iter_u + parity) & 1) == 1;

            // Pass A: solve ALL normal constraints first so corner 0 never induces
            // an unbalanced intermediate tilt that triggers fake tangential friction.
            for step in 0..mf_len {
                let mi = if rev_m { mf_len - 1 - step } else { step };
                let mf = &manifolds[mi];
                let ia = mf.body_a as usize;
                let ib = mf.body_b as usize;
                if bodies[ia].is_static() && bodies[ib].is_static() {
                    continue;
                }
                let base_slot = self.manifold_offsets[mi];
                let n = mf.normal;
                let cnt = mf.point_count as usize;
                for ci in 0..cnt {
                    let k = if rev_c { cnt - 1 - ci } else { ci };
                    let cp = &mf.points[k];
                    let slot = base_slot + k;
                    let rest_b = self.restitution_bias[slot];
                    // Never let the zero-bias relaxation pass damp an active bounce.
                    if !apply_bias && rest_b < 0.0 {
                        continue;
                    }
                    let r_a = cp.point_a - bodies[ia].position;
                    let r_b = cp.point_b - bodies[ib].position;
                    let rel_v =
                        bodies[ib].velocity_at_offset(r_b) - bodies[ia].velocity_at_offset(r_a);
                    let vn = rel_v.dot(n);
                    let eff_n = effective_mass(&bodies[ia], &bodies[ib], r_a, r_b, n);
                    let old_jn = self.normal_impulses[slot];

                    // Bouncing contacts use rigid restitution so soft-constraint damping
                    // (`-impulse_scale * old_jn`) never erases the rebound impulse.
                    let raw_jn = if rest_b < 0.0 && apply_bias {
                        -eff_n * (vn + rest_b)
                    } else if apply_bias {
                        let pen = (cp.penetration - config.slop).max(0.0);
                        let bias = -bias_rate * pen;
                        -eff_n * mass_scale * (vn + bias) - impulse_scale * old_jn
                    } else {
                        -eff_n * vn
                    };

                    let new_jn = (old_jn + raw_jn).max(0.0);
                    let delta_jn = new_jn - old_jn;
                    self.normal_impulses[slot] = new_jn;
                    apply_pair_impulse(bodies, ia, ib, n * delta_jn, r_a, r_b);
                }
            }

            // Pass B: solve Coulomb tangent friction against the balanced normal impulses.
            for step in 0..mf_len {
                let mi = if rev_m { mf_len - 1 - step } else { step };
                let mf = &manifolds[mi];
                let ia = mf.body_a as usize;
                let ib = mf.body_b as usize;
                if bodies[ia].is_static() && bodies[ib].is_static() {
                    continue;
                }
                let base_slot = self.manifold_offsets[mi];
                let n = mf.normal;
                let (t1, t2) = tangent_basis(n);
                let cnt = mf.point_count as usize;
                for ci in 0..cnt {
                    let k = if rev_c { cnt - 1 - ci } else { ci };
                    let cp = &mf.points[k];
                    let slot = base_slot + k;
                    if !apply_bias && self.restitution_bias[slot] < 0.0 {
                        continue;
                    }
                    let r_a = cp.point_a - bodies[ia].position;
                    let r_b = cp.point_b - bodies[ib].position;
                    let max_jt = mf.friction * self.normal_impulses[slot];
                    let rel_v_after =
                        bodies[ib].velocity_at_offset(r_b) - bodies[ia].velocity_at_offset(r_a);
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
                }
            }
        }

        // Persist sorted impulse cache for warm starting next substep/frame.
        if apply_bias {
            self.sweep_parity = self.sweep_parity.wrapping_add(1);
            self.curr_cache.clear();
            let mut slot = 0usize;
            for mf in manifolds {
                for cp in mf.active_points() {
                    let jn = self.normal_impulses[slot];
                    if jn > 0.0 && self.restitution_bias[slot] == 0.0 {
                        self.curr_cache.push(CachedImpulse {
                            key: (mf.body_a, mf.body_b, cp.feature_id),
                            point_a: cp.point_a,
                            jn,
                            jt1: self.tangent1_impulses[slot],
                            jt2: self.tangent2_impulses[slot],
                        });
                    }
                    slot += 1;
                }
            }
            self.curr_cache.sort_unstable_by_key(|e| e.key);
            core::mem::swap(&mut self.prev_cache, &mut self.curr_cache);
        }
    }

    fn solve_positions(
        &mut self,
        bodies: &mut [RigidBody],
        manifolds: &[ContactManifold],
        config: &SolverConfig,
    ) {
        apply_positional_correction(bodies, manifolds, config, 0.25);
    }
}
