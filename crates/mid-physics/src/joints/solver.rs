// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "joints/solver.rs"
// ============================================================================
// crates/mid-physics/src/joints/solver.rs
//! Zero-allocation deterministic sequential-impulse joint solver.

use core::f32::consts::PI;

use mid_math::{Quat, Vec3};

use crate::body::RigidBody;
use crate::joints::types::{orthonormal_basis, Joint, JointKind};

const MAX_BIAS_LINEAR: f32 = 10.0;
const MAX_BIAS_ANGULAR: f32 = 10.0;
const MIN_EFFECTIVE_MASS: f32 = 1e-8;

/// Solves a single 1D linear constraint along unit normal `n`.
///
/// `limit_mode`:
/// - `0.0`: bilateral (equality constraint)
/// - `> 0.0`: unilateral lower bound (`impulse >= 0.0`)
/// - `< 0.0`: unilateral upper bound (`impulse <= 0.0`)
#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_linear_1d(
    bodies: &mut [RigidBody],
    ia: usize,
    ib: usize,
    ra: Vec3,
    rb: Vec3,
    n: Vec3,
    err: f32,
    h: f32,
    beta: f32,
    limit_mode: f32,
    compliance: f32,
    accum: Option<&mut f32>,
) {
    let (inv_ma, inv_ia, va, wa, static_a) = {
        let ba = &bodies[ia];
        (
            ba.inv_mass,
            ba.mul_inv_inertia_world(ra.cross(n)),
            ba.linear_velocity,
            ba.angular_velocity,
            ba.is_static(),
        )
    };
    let (inv_mb, inv_ib, vb, wb, static_b) = {
        let bb = &bodies[ib];
        (
            bb.inv_mass,
            bb.mul_inv_inertia_world(rb.cross(n)),
            bb.linear_velocity,
            bb.angular_velocity,
            bb.is_static(),
        )
    };

    let rna = ra.cross(n);
    let rnb = rb.cross(n);
    let cfm = if compliance > 0.0 {
        compliance / (h * h)
    } else {
        0.0
    };
    let k = inv_ma + inv_mb + rna.dot(inv_ia) + rnb.dot(inv_ib) + cfm;
    if k <= MIN_EFFECTIVE_MASS {
        return;
    }

    let vel_a = va + wa.cross(ra);
    let vel_b = vb + wb.cross(rb);
    let v_rel = (vel_b - vel_a).dot(n);
    let raw_bias = if compliance > 0.0 {
        err / h
    } else {
        (beta / h) * err
    };
    let bias = raw_bias.clamp(-MAX_BIAS_LINEAR, MAX_BIAS_LINEAR);
    let prev = accum.as_deref().copied().unwrap_or(0.0);
    let mut j = -(v_rel + bias + cfm * prev) / k;

    if let Some(acc) = accum {
        let mut next = prev + j;
        if limit_mode > 0.0 && next < 0.0 {
            next = 0.0;
        } else if limit_mode < 0.0 && next > 0.0 {
            next = 0.0;
        }
        j = next - prev;
        *acc = next;
    } else if limit_mode > 0.0 && j < 0.0 {
        j = 0.0;
    } else if limit_mode < 0.0 && j > 0.0 {
        j = 0.0;
    }

    let impulse = n * j;
    if !static_a {
        bodies[ia].linear_velocity -= impulse * inv_ma;
        bodies[ia].angular_velocity -= inv_ia * j;
    }
    if !static_b {
        bodies[ib].linear_velocity += impulse * inv_mb;
        bodies[ib].angular_velocity += inv_ib * j;
    }
}

/// Solves a single 1D angular constraint along unit axis `u`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_angular_1d(
    bodies: &mut [RigidBody],
    ia: usize,
    ib: usize,
    u: Vec3,
    err: f32,
    h: f32,
    beta: f32,
    limit_mode: f32,
) {
    let (inv_ia, wa, static_a) = {
        let ba = &bodies[ia];
        (ba.mul_inv_inertia_world(u), ba.angular_velocity, ba.is_static())
    };
    let (inv_ib, wb, static_b) = {
        let bb = &bodies[ib];
        (bb.mul_inv_inertia_world(u), bb.angular_velocity, bb.is_static())
    };

    let k = u.dot(inv_ia) + u.dot(inv_ib);
    if k <= MIN_EFFECTIVE_MASS {
        return;
    }

    let w_rel = (wb - wa).dot(u);
    let bias = ((beta / h) * err).clamp(-MAX_BIAS_ANGULAR, MAX_BIAS_ANGULAR);
    let mut j = -(w_rel + bias) / k;
    if limit_mode > 0.0 && j < 0.0 {
        j = 0.0;
    } else if limit_mode < 0.0 && j > 0.0 {
        j = 0.0;
    }

    if !static_a {
        bodies[ia].angular_velocity -= inv_ia * j;
    }
    if !static_b {
        bodies[ib].angular_velocity += inv_ib * j;
    }
}

/// Shortest-arc world-space rotation vector carrying `qa` onto `qb`.
#[inline]
fn rotation_error_vector(qa: Quat, qb: Quat) -> Vec3 {
    let mut qe = qb.mul_quat(qa.conjugate());
    if qe.w < 0.0 {
        qe = Quat::new(-qe.x, -qe.y, -qe.z, -qe.w);
    }
    let v = Vec3::new(qe.x, qe.y, qe.z);
    let v_len = v.length_sq().sqrt();
    if v_len < 1e-7 {
        v * 2.0
    } else {
        let angle = 2.0 * v_len.atan2(qe.w);
        v * (angle / v_len)
    }
}

/// Projects `v` perpendicular to unit vector `axis`, falling back cleanly if degenerate.
#[inline]
fn project_perp(v: Vec3, axis: Vec3) -> Vec3 {
    let p = v - axis * v.dot(axis);
    p.normalize_or(Vec3::ZERO)
}

/// Runs `iterations` sequential-impulse passes over all alive, enabled joints.
///
/// Zero heap allocations: reuses caller-provided `lambda_buf` (parallel to `joints`).
pub fn solve_joints(
    bodies: &mut [RigidBody],
    joints: &[Joint],
    joint_alive: &[bool],
    lambda_buf: &mut [f32],
    h: f32,
    iterations: u32,
    beta: f32,
) {
    if h <= 0.0 || iterations == 0 {
        return;
    }
    let n = joints.len();
    for val in lambda_buf.iter_mut().take(n) {
        *val = 0.0;
    }

    for _ in 0..iterations {
        for idx in 0..n {
            if !joint_alive[idx] {
                continue;
            }
            let joint = &joints[idx];
            if !joint.enabled {
                continue;
            }
            let ia = joint.body_a.index as usize;
            let ib = joint.body_b.index as usize;
            if ia == ib || ia >= bodies.len() || ib >= bodies.len() {
                continue;
            }
            if bodies[ia].is_static() && bodies[ib].is_static() {
                continue;
            }

            let (pos_a, rot_a) = (bodies[ia].position, bodies[ia].rotation);
            let (pos_b, rot_b) = (bodies[ib].position, bodies[ib].rotation);
            let ra = rot_a.rotate(joint.local_anchor_a);
            let rb = rot_b.rotate(joint.local_anchor_b);
            let anchor_err = (pos_b + rb) - (pos_a + ra);

            match joint.kind {
                JointKind::BallSocket => {
                    solve_linear_1d(bodies, ia, ib, ra, rb, Vec3::X, anchor_err.x, h, beta, 0.0, 0.0, None);
                    solve_linear_1d(bodies, ia, ib, ra, rb, Vec3::Y, anchor_err.y, h, beta, 0.0, 0.0, None);
                    solve_linear_1d(bodies, ia, ib, ra, rb, Vec3::Z, anchor_err.z, h, beta, 0.0, 0.0, None);
                }
                JointKind::Fixed {
                    local_frame_a,
                    local_frame_b,
                } => {
                    solve_linear_1d(bodies, ia, ib, ra, rb, Vec3::X, anchor_err.x, h, beta, 0.0, 0.0, None);
                    solve_linear_1d(bodies, ia, ib, ra, rb, Vec3::Y, anchor_err.y, h, beta, 0.0, 0.0, None);
                    solve_linear_1d(bodies, ia, ib, ra, rb, Vec3::Z, anchor_err.z, h, beta, 0.0, 0.0, None);
                    let qa = rot_a.mul_quat(local_frame_a);
                    let qb = rot_b.mul_quat(local_frame_b);
                    let re = rotation_error_vector(qa, qb);
                    solve_angular_1d(bodies, ia, ib, Vec3::X, re.x, h, beta, 0.0);
                    solve_angular_1d(bodies, ia, ib, Vec3::Y, re.y, h, beta, 0.0);
                    solve_angular_1d(bodies, ia, ib, Vec3::Z, re.z, h, beta, 0.0);
                }
                JointKind::Distance {
                    rest_length,
                    min_length,
                    max_length,
                    compliance,
                } => {
                    let dist = anchor_err.length_sq().sqrt();
                    let dir = if dist > 1e-6 {
                        anchor_err * (1.0 / dist)
                    } else {
                        Vec3::X
                    };
                    let comp = compliance.max(0.0);
                    if min_length.is_none() && max_length.is_none() {
                        solve_linear_1d(
                            bodies,
                            ia,
                            ib,
                            ra,
                            rb,
                            dir,
                            dist - rest_length,
                            h,
                            beta,
                            0.0,
                            comp,
                            Some(&mut lambda_buf[idx]),
                        );
                    } else {
                        if let Some(lo) = min_length {
                            if dist < lo {
                                solve_linear_1d(
                                    bodies,
                                    ia,
                                    ib,
                                    ra,
                                    rb,
                                    dir,
                                    dist - lo,
                                    h,
                                    beta,
                                    1.0,
                                    comp,
                                    Some(&mut lambda_buf[idx]),
                                );
                            }
                        }
                        if let Some(hi) = max_length {
                            if dist > hi {
                                solve_linear_1d(
                                    bodies,
                                    ia,
                                    ib,
                                    ra,
                                    rb,
                                    dir,
                                    dist - hi,
                                    h,
                                    beta,
                                    -1.0,
                                    comp,
                                    Some(&mut lambda_buf[idx]),
                                );
                            }
                        }
                    }
                }
                JointKind::Hinge {
                    local_axis_a,
                    local_axis_b,
                    local_ref_a,
                    local_ref_b,
                    lower_limit,
                    upper_limit,
                } => {
                    let axis_a = rot_a.rotate(local_axis_a).normalize_or(Vec3::Z);
                    let axis_b = rot_b.rotate(local_axis_b).normalize_or(Vec3::Z);
                    let (t1, t2) = orthonormal_basis(axis_a);
                    let align_err = if axis_a.dot(axis_b) < -0.999 {
                        t1 * PI
                    } else {
                        axis_a.cross(axis_b)
                    };
                    solve_angular_1d(bodies, ia, ib, t1, align_err.dot(t1), h, beta, 0.0);
                    solve_angular_1d(bodies, ia, ib, t2, align_err.dot(t2), h, beta, 0.0);

                    if lower_limit.is_some() || upper_limit.is_some() {
                        let ref_a = project_perp(rot_a.rotate(local_ref_a), axis_a);
                        let ref_b = project_perp(rot_b.rotate(local_ref_b), axis_a);
                        if ref_a.length_sq() > 0.25 && ref_b.length_sq() > 0.25 {
                            let angle = ref_a.cross(ref_b).dot(axis_a).atan2(ref_a.dot(ref_b));
                            if let Some(lo) = lower_limit {
                                if angle < lo {
                                    solve_angular_1d(bodies, ia, ib, axis_a, angle - lo, h, beta, 1.0);
                                }
                            }
                            if let Some(hi) = upper_limit {
                                if angle > hi {
                                    solve_angular_1d(bodies, ia, ib, axis_a, angle - hi, h, beta, -1.0);
                                }
                            }
                        }
                    }

                    // Solve anchor pin last so linear drift stays minimal on hard limit hits.
                    let (pos_a2, rot_a2) = (bodies[ia].position, bodies[ia].rotation);
                    let (pos_b2, rot_b2) = (bodies[ib].position, bodies[ib].rotation);
                    let ra2 = rot_a2.rotate(joint.local_anchor_a);
                    let rb2 = rot_b2.rotate(joint.local_anchor_b);
                    let err2 = (pos_b2 + rb2) - (pos_a2 + ra2);
                    solve_linear_1d(bodies, ia, ib, ra2, rb2, Vec3::X, err2.x, h, beta, 0.0, 0.0, None);
                    solve_linear_1d(bodies, ia, ib, ra2, rb2, Vec3::Y, err2.y, h, beta, 0.0, 0.0, None);
                    solve_linear_1d(bodies, ia, ib, ra2, rb2, Vec3::Z, err2.z, h, beta, 0.0, 0.0, None);
                }
                JointKind::Prismatic {
                    local_axis_a,
                    local_frame_a,
                    local_frame_b,
                    lower_limit,
                    upper_limit,
                } => {
                    let axis_a = rot_a.rotate(local_axis_a).normalize_or(Vec3::X);
                    let (t1, t2) = orthonormal_basis(axis_a);
                    solve_linear_1d(bodies, ia, ib, ra, rb, t1, anchor_err.dot(t1), h, beta, 0.0, 0.0, None);
                    solve_linear_1d(bodies, ia, ib, ra, rb, t2, anchor_err.dot(t2), h, beta, 0.0, 0.0, None);

                    if lower_limit.is_some() || upper_limit.is_some() {
                        let s = anchor_err.dot(axis_a);
                        if let Some(lo) = lower_limit {
                            if s < lo {
                                solve_linear_1d(bodies, ia, ib, ra, rb, axis_a, s - lo, h, beta, 1.0, 0.0, None);
                            }
                        }
                        if let Some(hi) = upper_limit {
                            if s > hi {
                                solve_linear_1d(bodies, ia, ib, ra, rb, axis_a, s - hi, h, beta, -1.0, 0.0, None);
                            }
                        }
                    }

                    let qa = rot_a.mul_quat(local_frame_a);
                    let qb = rot_b.mul_quat(local_frame_b);
                    let re = rotation_error_vector(qa, qb);
                    solve_angular_1d(bodies, ia, ib, Vec3::X, re.x, h, beta, 0.0);
                    solve_angular_1d(bodies, ia, ib, Vec3::Y, re.y, h, beta, 0.0);
                    solve_angular_1d(bodies, ia, ib, Vec3::Z, re.z, h, beta, 0.0);
                }
            }
        }
    }
}
