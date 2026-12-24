// crates/mid-physics/src/solver.rs
//! Pluggable contact solver seam for the `mid-physics` Decision Gate.
//!
//! Both [`TgsSoftSolver`] (Avian / Box2D v3 style soft-constraint TGS) and
//! [`PgsSolver`] (classic velocity-level Projected Gauss-Seidel) implement
//! [`ContactSolver`] so the team can benchmark stacking stability, bounce
//! fidelity, CPU cost on Cortex-A55, and determinism without rewriting
//! `PhysicsWorld` or `narrowphase`.

use mid_math::Vec3;

use crate::body::RigidBody;
use crate::narrowphase::ContactManifold;

/// Shared solver tuning knobs across PGS and TGS Soft backends.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolverConfig {
    /// Constraint iterations per step (PGS) or per substep (TGS Soft).
    pub velocity_iterations: u32,
    /// Number of TGS substeps per fixed physics tick (ignored by PGS).
    pub substeps: u32,
    /// Allowed penetration depth before positional correction activates (meters).
    pub slop: f32,
    /// Fraction of overlap resolved per step in PGS Baumgarte/split-position mode.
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

/// Builds a deterministic orthonormal tangent basis `(t1, t2)` for unit normal `n`.
#[inline]
fn tangent_basis(n: Vec3) -> (Vec3, Vec3) {
    let ref_axis = if n.x.abs() < 0.57735 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let t1 = normalize_or_zero(n.cross(ref_axis));
    let t2 = normalize_or_zero(n.cross(t1));
    (t1, t2)
}

#[inline]
fn normalize_or_zero(v: Vec3) -> Vec3 {
    let len_sq = v.length_sq();
    if len_sq > 1e-12 {
        v / len_sq.sqrt()
    } else {
        Vec3::ZERO
    }
}

#[inline]
fn effective_mass(a: &RigidBody, b: &RigidBody, r_a: Vec3, r_b: Vec3, axis: Vec3) -> f32 {
    let rn_a = r_a.cross(axis);
    let rn_b = r_b.cross(axis);
    let ang_a = a.mul_inv_inertia_world(rn_a).cross(r_a).dot(axis);
    let ang_b = b.mul_inv_inertia_world(rn_b).cross(r_b).dot(axis);
    let denom = a.inv_mass + b.inv_mass + ang_a + ang_b;
    if denom > 1e-8 {
        1.0 / denom
    } else {
        0.0
    }
}

#[inline]
fn apply_pair_impulse(
    bodies: &mut [RigidBody],
    idx_a: usize,
    idx_b: usize,
    impulse: Vec3,
    r_a: Vec3,
    r_b: Vec3,
) {
    // `idx_a != idx_b` guaranteed by canonical `body_a < body_b` ordering.
    let (a_lin, a_ang) = {
        let a = &bodies[idx_a];
        if a.is_static() {
            (Vec3::ZERO, Vec3::ZERO)
        } else {
            (-impulse * a.inv_mass, a.mul_inv_inertia_world(r_a.cross(-impulse)))
        }
    };
    let (b_lin, b_ang) = {
        let b = &bodies[idx_b];
        if b.is_static() {
            (Vec3::ZERO, Vec3::ZERO)
        } else {
            (impulse * b.inv_mass, b.mul_inv_inertia_world(r_b.cross(impulse)))
        }
    };

    if !bodies[idx_a].is_static() {
        bodies[idx_a].linear_velocity += a_lin;
        bodies[idx_a].angular_velocity += a_ang;
    }
    if !bodies[idx_b].is_static() {
        bodies[idx_b].linear_velocity += b_lin;
        bodies[idx_b].angular_velocity += b_ang;
    }
}

/// Classic velocity-level Projected Gauss-Seidel (PGS) solver with sequential
/// impulse clamping, two-axis Coulomb friction, and slop-based positional push.
#[derive(Debug, Default, Clone)]
pub struct PgsSolver {
    /// Reusable accumulated normal impulse cache aligned with current manifolds.
    normal_impulses: Vec<f32>,
    tangent1_impulses: Vec<f32>,
    tangent2_impulses: Vec<f32>,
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

                    // Normal constraint (normal points A -> B).
                    let rel_v =
                        bodies[ib].velocity_at_offset(r_b) - bodies[ia].velocity_at_offset(r_a);
                    let vn = rel_v.dot(n);

                    let restitution = if vn < -config.restitution_threshold {
                        mf.restitution
                    } else {
                        0.0
                    };
                    let bias = -config.baumgarte * inv_dt * (cp.penetration - config.slop).max(0.0);
                    let eff_n = effective_mass(&bodies[ia], &bodies[ib], r_a, r_b, n);
                    let raw_jn = (-(1.0 + restitution) * vn - bias) * eff_n;

                    let old_jn = self.normal_impulses[slot];
                    let new_jn = (old_jn + raw_jn).max(0.0);
                    let delta_jn = new_jn - old_jn;
                    self.normal_impulses[slot] = new_jn;
                    apply_pair_impulse(bodies, ia, ib, n * delta_jn, r_a, r_b);

                    // Coulomb friction along t1 and t2 clamped by mu * jn.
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

/// Soft-constraint Temporal Gauss-Seidel (TGS Soft) solver inspired by
/// Box2D v3 / Avian (`mass_scale`, `impulse_scale`, and frequency-tuned bias).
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

        // Box2D v3 / Avian soft constraint coefficients for substep `h`.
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

                        // Coupled Coulomb friction.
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

fn apply_positional_correction(
    bodies: &mut [RigidBody],
    manifolds: &[ContactManifold],
    config: &SolverConfig,
    percent: f32,
) {
    for mf in manifolds {
        let ia = mf.body_a as usize;
        let ib = mf.body_b as usize;
        let inv_a = bodies[ia].inv_mass;
        let inv_b = bodies[ib].inv_mass;
        let inv_sum = inv_a + inv_b;
        if inv_sum <= 1e-8 {
            continue;
        }

        let mut max_pen = 0.0f32;
        for cp in mf.active_points() {
            if cp.penetration > max_pen {
                max_pen = cp.penetration;
            }
        }
        let excess = (max_pen - config.slop).max(0.0);
        if excess <= 0.0 {
            continue;
        }

        let mag = (excess * percent).min(config.max_correction_per_step) / inv_sum;
        let correction = mf.normal * mag;
        if inv_a > 0.0 {
            bodies[ia].position -= correction * inv_a;
        }
        if inv_b > 0.0 {
            bodies[ib].position += correction * inv_b;
        }
    }
}
