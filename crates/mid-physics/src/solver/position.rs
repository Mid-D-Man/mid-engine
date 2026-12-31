// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "solver/position.rs"
// ============================================================================
//! Shared impulse math and slop-based positional relaxation helpers.

use mid_math::Vec3;

use crate::body::RigidBody;
use crate::collision::ContactManifold;
use crate::solver::SolverConfig;

/// Builds a deterministic orthonormal tangent basis `(t1, t2)` for unit normal `n`.
#[inline]
pub(crate) fn tangent_basis(n: Vec3) -> (Vec3, Vec3) {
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
pub(crate) fn effective_mass(a: &RigidBody, b: &RigidBody, r_a: Vec3, r_b: Vec3, axis: Vec3) -> f32 {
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
pub(crate) fn apply_pair_impulse(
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

/// Pushes overlapping body pairs apart proportionally to inverse mass.
pub(crate) fn apply_positional_correction(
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

/// Deterministic lookup in a sorted `CachedImpulse` slice (no `HashMap`).
/// Matches exact `(body_a, body_b, feature_id)` first; on a miss (e.g. a SAT
/// reference-face flip `A <-> B` or edge clip on a resting contact), falls back
/// to the closest cached contact for the same `(body_a, body_b)` within 4 cm.
#[inline]
pub(crate) fn lookup_cached_impulse(
    cache: &[crate::solver::traits::CachedImpulse],
    key: (u32, u32, u32),
    point_a: Vec3,
) -> (f32, f32, f32) {
    if let Ok(idx) = cache.binary_search_by_key(&key, |entry| entry.key) {
        let e = cache[idx];
        return (e.jn, e.jt1, e.jt2);
    }
    const SPATIAL_MATCH_SQ: f32 = 0.04 * 0.04;
    let start = cache.partition_point(|e| (e.key.0, e.key.1) < (key.0, key.1));
    let mut best_d2 = SPATIAL_MATCH_SQ;
    let mut best: Option<(f32, f32, f32)> = None;
    for e in &cache[start..] {
        if e.key.0 != key.0 || e.key.1 != key.1 {
            break;
        }
        let d2 = (e.point_a - point_a).length_sq();
        if d2 < best_d2 {
            best_d2 = d2;
            best = Some((e.jn, e.jt1, e.jt2));
        }
    }
    best.unwrap_or((0.0, 0.0, 0.0))
}
