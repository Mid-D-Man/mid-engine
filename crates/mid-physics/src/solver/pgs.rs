// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "solver/pgs.rs"
// ============================================================================
//! Projected Gauss-Seidel (PGS) sequential impulse contact solver with
//! pre-solve restitution capture and deterministic feature-ID warm starting.

use crate::body::RigidBody;
use crate::collision::ContactManifold;
use crate::solver::position::{
    apply_pair_impulse, apply_positional_correction, effective_mass, lookup_cached_impulse,
    tangent_basis,
};
use crate::solver::traits::CachedImpulse;
use crate::solver::{ContactSolver, SolverConfig};

/// Classic PGS sequential impulse solver with warm starting and Baumgarte stabilization.
#[derive(Debug, Default, Clone)]
pub struct PgsSolver {
    normal_impulses: Vec<f32>,
    tangent1_impulses: Vec<f32>,
    tangent2_impulses: Vec<f32>,
    restitution_bias: Vec<f32>,
    prev_cache: Vec<CachedImpulse>,
    curr_cache: Vec<CachedImpulse>,
}

impl PgsSolver {
    pub fn new() -> Self {
        Self::default()
    }
}

impl ContactSolver for PgsSolver {
    fn name(&self) -> &'static str {
        "PGS"
    }

    fn reset_cache(&mut self) {
        self.prev_cache.clear();
        self.curr_cache.clear();
    }

    fn solve_velocities(
        &mut self,
        bodies: &mut [RigidBody],
        manifolds: &[ContactManifold],
        dt: f32,
        config: &SolverConfig,
    ) {
        self.solve_velocities_step(bodies, manifolds, dt, config, true, true);
    }

    fn solve_velocities_step(
        &mut self,
        bodies: &mut [RigidBody],
        manifolds: &[ContactManifold],
        dt: f32,
        config: &SolverConfig,
        capture_restitution: bool,
        apply_bias: bool,
    ) {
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

        // Pre-pass: capture pre-solve restitution target ONCE and apply warm-start impulses.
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
                let (wj_n, wj_t1, wj_t2) = lookup_cached_impulse(&self.prev_cache, key, cp.point_a);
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

        let inv_dt = if dt > 1e-6 { 1.0 / dt } else { 0.0 };
        let iters = config.velocity_iterations.max(1);
        for _ in 0..iters {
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
                    let rel_v =
                        bodies[ib].velocity_at_offset(r_b) - bodies[ia].velocity_at_offset(r_a);
                    let vn = rel_v.dot(n);
                    let rest_b = self.restitution_bias[slot];
                    let bias = if rest_b < 0.0 {
                        rest_b
                    } else if apply_bias {
                        -config.baumgarte * inv_dt * (cp.penetration - config.slop).max(0.0)
                    } else {
                        0.0
                    };
                    let eff_n = effective_mass(&bodies[ia], &bodies[ib], r_a, r_b, n);
                    let raw_jn = -(vn + bias) * eff_n;
                    let old_jn = self.normal_impulses[slot];
                    let new_jn = (old_jn + raw_jn).max(0.0);
                    let delta_jn = new_jn - old_jn;
                    self.normal_impulses[slot] = new_jn;
                    apply_pair_impulse(bodies, ia, ib, n * delta_jn, r_a, r_b);

                    let max_jt = mf.friction * new_jn;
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

                    slot += 1;
                }
            }
        }

        // Save sorted warm-start cache for next frame (skip caching on pure relaxation).
        if apply_bias {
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
        apply_positional_correction(bodies, manifolds, config, 0.45);
    }
}
