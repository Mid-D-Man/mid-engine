// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "collision/narrowphase.rs"
// ============================================================================
// crates/mid-physics/src/collision/narrowphase.rs
//! Deterministic narrowphase collision detection producing persistent
//! [`ContactManifold`]s (up to 4 contact points per pair).
//!
//! Convention: `normal` always points **from body A toward body B**, and
//! `penetration > 0.0` indicates overlap depth along `normal`.

use mid_geom::Capsule;
use mid_math::{Quat, Vec3};

use crate::collision::collider::{Collider, ColliderShape, WorldObb};

/// Maximum contact points retained per manifold (matching Box2D / Bullet / Jolt).
pub const MAX_MANIFOLD_POINTS: usize = 4;

/// A single contact point between body A and body B.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactPoint {
    /// World-space contact point on body A's surface.
    pub point_a: Vec3,
    /// World-space contact point on body B's surface.
    pub point_b: Vec3,
    /// Overlap depth (`> 0` when penetrating).
    pub penetration: f32,
    /// Stable feature identifier for future warm-starting (PGS/TGS).
    pub feature_id: u32,
}

/// Solver-agnostic contact manifold for canonically ordered pair `(body_a < body_b)`.
#[derive(Debug, Clone, Copy)]
pub struct ContactManifold {
    pub body_a: u32,
    pub body_b: u32,
    /// Unit normal pointing from A toward B.
    pub normal: Vec3,
    pub points: [ContactPoint; MAX_MANIFOLD_POINTS],
    pub point_count: u8,
    pub friction: f32,
    pub restitution: f32,
}

impl ContactManifold {
    fn single(
        body_a: u32,
        body_b: u32,
        normal: Vec3,
        point_a: Vec3,
        point_b: Vec3,
        penetration: f32,
        feature_id: u32,
    ) -> Self {
        let zero = ContactPoint {
            point_a: Vec3::ZERO,
            point_b: Vec3::ZERO,
            penetration: 0.0,
            feature_id: 0,
        };
        let mut points = [zero; MAX_MANIFOLD_POINTS];
        points[0] = ContactPoint {
            point_a,
            point_b,
            penetration,
            feature_id,
        };
        Self {
            body_a,
            body_b,
            normal,
            points,
            point_count: 1,
            friction: 0.45,
            restitution: 0.15,
        }
    }

    #[inline]
    pub fn active_points(&self) -> &[ContactPoint] {
        &self.points[..self.point_count as usize]
    }
}

/// Computes a deterministic [`ContactManifold`] between `(body_a, col_a)` and
/// `(body_b, col_b)`. Caller must ensure `body_a < body_b`.
pub fn generate_manifold(
    body_a: u32,
    pos_a: Vec3,
    rot_a: Quat,
    col_a: &Collider,
    body_b: u32,
    pos_b: Vec3,
    rot_b: Quat,
    col_b: &Collider,
) -> Option<ContactManifold> {
    let ca = col_a.world_center(pos_a, rot_a);
    let cb = col_b.world_center(pos_b, rot_b);

    match (col_a.shape, col_b.shape) {
        (ColliderShape::Sphere { radius: ra }, ColliderShape::Sphere { radius: rb }) => {
            sphere_sphere(body_a, ca, ra, body_b, cb, rb)
        }
        (ColliderShape::Sphere { radius: ra }, ColliderShape::Box { half_extents: hb }) => {
            let obb_b = WorldObb {
                center: cb,
                half_extents: hb,
                rotation: rot_b,
            };
            sphere_obb(body_a, ca, ra, body_b, obb_b)
        }
        (ColliderShape::Box { half_extents: ha }, ColliderShape::Sphere { radius: rb }) => {
            let obb_a = WorldObb {
                center: ca,
                half_extents: ha,
                rotation: rot_a,
            };
            flip(sphere_obb(body_b, cb, rb, body_a, obb_a))
        }
        (
            ColliderShape::Sphere { radius: ra },
            ColliderShape::Capsule {
                radius: rb,
                half_height: hb,
            },
        ) => {
            let axis = rot_b.rotate(Vec3::Y) * hb;
            let cap_b = Capsule::new(cb - axis, cb + axis, rb);
            sphere_capsule(body_a, ca, ra, body_b, cap_b)
        }
        (
            ColliderShape::Capsule {
                radius: ra,
                half_height: ha,
            },
            ColliderShape::Sphere { radius: rb },
        ) => {
            let axis = rot_a.rotate(Vec3::Y) * ha;
            let cap_a = Capsule::new(ca - axis, ca + axis, ra);
            flip(sphere_capsule(body_b, cb, rb, body_a, cap_a))
        }
        (
            ColliderShape::Capsule {
                radius: ra,
                half_height: ha,
            },
            ColliderShape::Capsule {
                radius: rb,
                half_height: hb,
            },
        ) => {
            let ax_a = rot_a.rotate(Vec3::Y) * ha;
            let ax_b = rot_b.rotate(Vec3::Y) * hb;
            let cap_a = Capsule::new(ca - ax_a, ca + ax_a, ra);
            let cap_b = Capsule::new(cb - ax_b, cb + ax_b, rb);
            capsule_capsule(body_a, cap_a, body_b, cap_b)
        }
        (
            ColliderShape::Capsule {
                radius: ra,
                half_height: ha,
            },
            ColliderShape::Box { half_extents: hb },
        ) => {
            let ax_a = rot_a.rotate(Vec3::Y) * ha;
            let cap_a = Capsule::new(ca - ax_a, ca + ax_a, ra);
            let obb_b = WorldObb {
                center: cb,
                half_extents: hb,
                rotation: rot_b,
            };
            capsule_obb(body_a, cap_a, body_b, obb_b)
        }
        (
            ColliderShape::Box { half_extents: ha },
            ColliderShape::Capsule {
                radius: rb,
                half_height: hb,
            },
        ) => {
            let ax_b = rot_b.rotate(Vec3::Y) * hb;
            let cap_b = Capsule::new(cb - ax_b, cb + ax_b, rb);
            let obb_a = WorldObb {
                center: ca,
                half_extents: ha,
                rotation: rot_a,
            };
            flip(capsule_obb(body_b, cap_b, body_a, obb_a))
        }
        (ColliderShape::Box { half_extents: ha }, ColliderShape::Box { half_extents: hb }) => {
            let obb_a = WorldObb {
                center: ca,
                half_extents: ha,
                rotation: rot_a,
            };
            let obb_b = WorldObb {
                center: cb,
                half_extents: hb,
                rotation: rot_b,
            };
            obb_obb_sat(body_a, obb_a, body_b, obb_b)
        }
    }
}

fn flip(m: Option<ContactManifold>) -> Option<ContactManifold> {
    m.map(|mut mf| {
        core::mem::swap(&mut mf.body_a, &mut mf.body_b);
        mf.normal = -mf.normal;
        for pt in &mut mf.points[..mf.point_count as usize] {
            core::mem::swap(&mut pt.point_a, &mut pt.point_b);
        }
        mf
    })
}

fn sphere_sphere(
    body_a: u32,
    ca: Vec3,
    ra: f32,
    body_b: u32,
    cb: Vec3,
    rb: f32,
) -> Option<ContactManifold> {
    let delta = cb - ca;
    let dist_sq = delta.length_sq();
    let sum = ra + rb;
    if dist_sq > sum * sum {
        return None;
    }
    let dist = dist_sq.sqrt();
    let normal = if dist > 1e-6 { delta / dist } else { Vec3::Y };
    let pen = sum - dist;
    let pa = ca + normal * ra;
    let pb = cb - normal * rb;
    Some(ContactManifold::single(body_a, body_b, normal, pa, pb, pen, 1))
}

fn sphere_obb(body_a: u32, ca: Vec3, ra: f32, body_b: u32, obb_b: WorldObb) -> Option<ContactManifold> {
    let closest = obb_b.closest_point(ca);
    let delta = closest - ca;
    let dist_sq = delta.length_sq();

    if dist_sq > ra * ra {
        return None;
    }

    if dist_sq > 1e-8 {
        let dist = dist_sq.sqrt();
        let normal = delta / dist; // from sphere A toward box B
        let pen = ra - dist;
        let pa = ca + normal * ra;
        return Some(ContactManifold::single(body_a, body_b, normal, pa, closest, pen, 2));
    }

    // Sphere center is inside box B: push out along shallowest local axis.
    let local = obb_b.rotation.conjugate().rotate(ca - obb_b.center);
    let dx = obb_b.half_extents.x - local.x.abs();
    let dy = obb_b.half_extents.y - local.y.abs();
    let dz = obb_b.half_extents.z - local.z.abs();

    let (local_n, pen) = if dx <= dy && dx <= dz {
        let s = if local.x >= 0.0 { -1.0 } else { 1.0 };
        (Vec3::new(s, 0.0, 0.0), dx + ra)
    } else if dy <= dz {
        let s = if local.y >= 0.0 { -1.0 } else { 1.0 };
        (Vec3::new(0.0, s, 0.0), dy + ra)
    } else {
        let s = if local.z >= 0.0 { -1.0 } else { 1.0 };
        (Vec3::new(0.0, 0.0, s), dz + ra)
    };

    let normal = obb_b.rotation.rotate(local_n);
    let pb = ca - normal * (pen - ra);
    let pa = ca + normal * ra;
    Some(ContactManifold::single(body_a, body_b, normal, pa, pb, pen, 3))
}

fn sphere_capsule(
    body_a: u32,
    ca: Vec3,
    ra: f32,
    body_b: u32,
    cap_b: Capsule,
) -> Option<ContactManifold> {
    let closest = cap_b.closest_point_on_axis(ca);
    sphere_sphere(body_a, ca, ra, body_b, closest, cap_b.radius)
}

fn capsule_capsule(
    body_a: u32,
    cap_a: Capsule,
    body_b: u32,
    cap_b: Capsule,
) -> Option<ContactManifold> {
    // Ericson RTCD §5.1.9 closest segment pair (deterministic clamp order).
    let d1 = cap_a.tip - cap_a.base;
    let d2 = cap_b.tip - cap_b.base;
    let r = cap_a.base - cap_b.base;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);

    let (s, t) = if a <= 1e-6 && e <= 1e-6 {
        (0.0, 0.0)
    } else if a <= 1e-6 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-6 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-6 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };

    let p1 = cap_a.base + d1 * s;
    let p2 = cap_b.base + d2 * t;
    sphere_sphere(body_a, p1, cap_a.radius, body_b, p2, cap_b.radius)
}

fn capsule_obb(
    body_a: u32,
    cap_a: Capsule,
    body_b: u32,
    obb_b: WorldObb,
) -> Option<ContactManifold> {
    let mid = (cap_a.base + cap_a.tip) * 0.5;
    let mut on_box = obb_b.closest_point(mid);
    let mut on_seg = cap_a.closest_point_on_axis(on_box);
    for _ in 0..3 {
        on_box = obb_b.closest_point(on_seg);
        on_seg = cap_a.closest_point_on_axis(on_box);
    }
    sphere_obb(body_a, on_seg, cap_a.radius, body_b, obb_b)
}

/// Internal vertex used during zero-allocation Sutherland-Hodgman face clipping.
#[derive(Clone, Copy)]
struct ClipVertex {
    point: Vec3,
    tag: u32,
}

/// Closest points between two 3D line segments `(p1, q1)` and `(p2, q2)`.
/// Ericson RTCD §5.1.9, deterministic clamping order.
fn closest_points_segments(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);
    let (s, t) = if a <= 1e-6 && e <= 1e-6 {
        (0.0, 0.0)
    } else if a <= 1e-6 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-6 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-6 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (p1 + d1 * s, p2 + d2 * t)
}

/// Returns the 4 world-space vertices of the face on `obb` whose outward normal
/// best aligns with `dir`, along with deterministic vertex tags.
fn support_face(obb: &WorldObb, axes: &[Vec3; 3], dir: Vec3) -> ([ClipVertex; 4], u32) {
    let ext = [obb.half_extents.x, obb.half_extents.y, obb.half_extents.z];
    let mut best_axis = 0usize;
    let mut best_dot = -1.0f32;
    let mut sign = 1.0f32;
    for i in 0..3 {
        let d = axes[i].dot(dir);
        let ad = d.abs();
        if ad > best_dot {
            best_dot = ad;
            best_axis = i;
            sign = if d >= 0.0 { 1.0 } else { -1.0 };
        }
    }
    let u_idx = (best_axis + 1) % 3;
    let v_idx = (best_axis + 2) % 3;
    let center = obb.center + axes[best_axis] * (ext[best_axis] * sign);
    let u = axes[u_idx] * ext[u_idx];
    let v = axes[v_idx] * ext[v_idx];
    let face_tag = (best_axis as u32) * 2 + if sign > 0.0 { 0 } else { 1 };
    let verts = [
        ClipVertex { point: center - u - v, tag: (face_tag << 2) | 0 },
        ClipVertex { point: center + u - v, tag: (face_tag << 2) | 1 },
        ClipVertex { point: center + u + v, tag: (face_tag << 2) | 2 },
        ClipVertex { point: center - u + v, tag: (face_tag << 2) | 3 },
    ];
    (verts, face_tag)
}

/// Returns the supporting edge endpoints `(p0, p1)` of `obb` along `dir`.
fn support_edge(obb: &WorldObb, axes: &[Vec3; 3], dir: Vec3, edge_axis: usize) -> (Vec3, Vec3) {
    let ext = [obb.half_extents.x, obb.half_extents.y, obb.half_extents.z];
    let mut center = obb.center;
    for i in 0..3 {
        if i == edge_axis {
            continue;
        }
        let s = if axes[i].dot(dir) >= 0.0 { 1.0 } else { -1.0 };
        center += axes[i] * (ext[i] * s);
    }
    let half = axes[edge_axis] * ext[edge_axis];
    (center - half, center + half)
}

/// Clips a convex polygon against the half-space `(p - plane_point).dot(inward_normal) >= 0`.
/// Stack-only buffer of 8 vertices (zero allocations).
fn clip_polygon_against_plane(
    input: &[ClipVertex],
    plane_point: Vec3,
    inward_normal: Vec3,
    plane_tag: u32,
    output: &mut [ClipVertex; 8],
) -> usize {
    if input.is_empty() {
        return 0;
    }
    let mut out_len = 0usize;
    let mut prev = input[input.len() - 1];
    let mut prev_dist = (prev.point - plane_point).dot(inward_normal);
    // Small outward tolerance prevents floating-point jitter on flush coplanar
    // edges (e.g. aligned stacked boxes) from clipping corners and mutating
    // their feature IDs, which would otherwise miss the warm-start cache.
    const CLIP_EPS: f32 = 1e-4;
    for &curr in input {
        let curr_dist = (curr.point - plane_point).dot(inward_normal);
        let prev_in = prev_dist >= -CLIP_EPS;
        let curr_in = curr_dist >= -CLIP_EPS;
        if prev_in && curr_in {
            if out_len < 8 {
                output[out_len] = curr;
                out_len += 1;
            }
        } else if prev_in && !curr_in {
            let denom = prev_dist - curr_dist;
            let t = if denom.abs() > 1e-8 { (prev_dist / denom).clamp(0.0, 1.0) } else { 0.0 };
            if out_len < 8 {
                output[out_len] = ClipVertex {
                    point: prev.point + (curr.point - prev.point) * t,
                    tag: (prev.tag ^ (plane_tag << 4)) & 0xFF,
                };
                out_len += 1;
            }
        } else if !prev_in && curr_in {
            let denom = curr_dist - prev_dist;
            let t = if denom.abs() > 1e-8 { (-prev_dist / denom).clamp(0.0, 1.0) } else { 0.0 };
            if out_len < 8 {
                output[out_len] = ClipVertex {
                    point: prev.point + (curr.point - prev.point) * t,
                    tag: (curr.tag ^ (plane_tag << 4)) & 0xFF,
                };
                out_len += 1;
            }
            if out_len < 8 {
                output[out_len] = curr;
                out_len += 1;
            }
        }
        prev = curr;
        prev_dist = curr_dist;
    }
    out_len
}

/// Deterministically reduces `count` candidate contact points down to at most 4,
/// keeping the deepest point and maximizing support area.
fn reduce_to_four(candidates: &[(ContactPoint, f32)], out: &mut [ContactPoint; MAX_MANIFOLD_POINTS]) -> u8 {
    let n = candidates.len();
    if n <= MAX_MANIFOLD_POINTS {
        for (i, (cp, _)) in candidates.iter().enumerate() {
            out[i] = *cp;
        }
        return n as u8;
    }
    // 1. Deepest penetration point.
    let mut i0 = 0usize;
    let mut best_pen = candidates[0].1;
    for (i, &(_, pen)) in candidates.iter().enumerate().skip(1) {
        if pen > best_pen {
            best_pen = pen;
            i0 = i;
        }
    }
    let p0 = candidates[i0].0.point_a;
    // 2. Point farthest from p0.
    let mut i1 = i0;
    let mut max_d2 = -1.0f32;
    for (i, (cp, _)) in candidates.iter().enumerate() {
        let d2 = (cp.point_a - p0).length_sq();
        if d2 > max_d2 {
            max_d2 = d2;
            i1 = i;
        }
    }
    let p1 = candidates[i1].0.point_a;
    // 3. Point maximizing triangle area with (p0, p1).
    let mut i2 = i0;
    let mut max_area2 = -1.0f32;
    let e01 = p1 - p0;
    for (i, (cp, _)) in candidates.iter().enumerate() {
        if i == i0 || i == i1 {
            continue;
        }
        let area2 = e01.cross(cp.point_a - p0).length_sq();
        if area2 > max_area2 {
            max_area2 = area2;
            i2 = i;
        }
    }
    let p2 = candidates[i2].0.point_a;
    // 4. Point farthest from the triangle plane / centroid.
    let mut i3 = i0;
    let mut max_score = -1.0f32;
    let tri_n = e01.cross(p2 - p0);
    let tri_c = (p0 + p1 + p2) * (1.0 / 3.0);
    for (i, (cp, _)) in candidates.iter().enumerate() {
        if i == i0 || i == i1 || i == i2 {
            continue;
        }
        let d_plane = if tri_n.length_sq() > 1e-12 {
            (cp.point_a - p0).dot(tri_n).abs()
        } else {
            0.0
        };
        let d_cent = (cp.point_a - tri_c).length_sq();
        let score = d_cent + d_plane;
        if score > max_score {
            max_score = score;
            i3 = i;
        }
    }
    out[0] = candidates[i0].0;
    out[1] = candidates[i1].0;
    out[2] = candidates[i2].0;
    out[3] = candidates[i3].0;
    4
}

/// Full 15-axis Separating Axis Theorem (SAT) OBB-vs-OBB contact manifold generator
/// with stack-allocated Sutherland-Hodgman face clipping (up to 4 contact points)
/// and stable feature IDs for warm starting.
fn obb_obb_sat(body_a: u32, a: WorldObb, body_b: u32, b: WorldObb) -> Option<ContactManifold> {
    let aa = a.axes();
    let bb = b.axes();
    let t = b.center - a.center;

    let radius_on = |axes: &[Vec3; 3], ext: Vec3, axis: Vec3| -> f32 {
        ext.x * axes[0].dot(axis).abs()
            + ext.y * axes[1].dot(axis).abs()
            + ext.z * axes[2].dot(axis).abs()
    };

    // Axis kinds: 0 = face A, 1 = face B, 2 = edge-edge.
    let mut min_overlap = f32::INFINITY;
    let mut best_axis = Vec3::Y;
    let mut best_kind: u8 = 0;
    let mut best_i: usize = 0;
    let mut best_j: usize = 0;

    for i in 0..3 {
        let axis = aa[i];
        let ra = radius_on(&aa, a.half_extents, axis);
        let rb = radius_on(&bb, b.half_extents, axis);
        let dist = t.dot(axis).abs();
        let overlap = ra + rb - dist;
        if overlap < 0.0 {
            return None;
        }
        if overlap < min_overlap {
            min_overlap = overlap;
            best_axis = if t.dot(axis) >= 0.0 { axis } else { -axis };
            best_kind = 0;
            best_i = i;
        }
    }

    let face_min = min_overlap;
    for i in 0..3 {
        let axis = bb[i];
        let ra = radius_on(&aa, a.half_extents, axis);
        let rb = radius_on(&bb, b.half_extents, axis);
        let dist = t.dot(axis).abs();
        let overlap = ra + rb - dist;
        if overlap < 0.0 {
            return None;
        }
        // Slight hysteresis favors A on near-exact ties for determinism.
        if overlap < min_overlap - 1e-4 {
            min_overlap = overlap;
            best_axis = if t.dot(axis) >= 0.0 { axis } else { -axis };
            best_kind = 1;
            best_i = i;
        }
    }

    // 9 edge x edge cross axes. Favor face contacts when overlap is nearly equal
    // so flat resting boxes never flicker onto a grazing edge contact.
    let edge_threshold = min_overlap.min(face_min) * 0.95 - 0.002;
    for i in 0..3 {
        for j in 0..3 {
            let cross = aa[i].cross(bb[j]);
            let len_sq = cross.length_sq();
            if len_sq < 1e-6 {
                continue;
            }
            let axis = cross / len_sq.sqrt();
            let ra = radius_on(&aa, a.half_extents, axis);
            let rb = radius_on(&bb, b.half_extents, axis);
            let dist = t.dot(axis).abs();
            let overlap = ra + rb - dist;
            if overlap < 0.0 {
                return None;
            }
            if overlap < edge_threshold && overlap < min_overlap {
                min_overlap = overlap;
                best_axis = if t.dot(axis) >= 0.0 { axis } else { -axis };
                best_kind = 2;
                best_i = i;
                best_j = j;
            }
        }
    }

    // Edge-edge contact: closest points between the two supporting edges.
    if best_kind == 2 {
        let (a0, a1) = support_edge(&a, &aa, best_axis, best_i);
        let (b0, b1) = support_edge(&b, &bb, -best_axis, best_j);
        let (pa, pb) = closest_points_segments(a0, a1, b0, b1);
        let feature_id = 0x3000 | ((best_i as u32) << 4) | (best_j as u32);
        return Some(ContactManifold::single(
            body_a,
            body_b,
            best_axis,
            pa,
            pb,
            min_overlap,
            feature_id,
        ));
    }

    // Face-face contact: clip incident face against reference face's 4 side planes.
    let flip = best_kind == 1;
    let (ref_obb, ref_axes, inc_obb, inc_axes, ref_normal_out) = if !flip {
        (&a, &aa, &b, &bb, best_axis)
    } else {
        (&b, &bb, &a, &aa, -best_axis)
    };
    let ref_ext = [
        ref_obb.half_extents.x,
        ref_obb.half_extents.y,
        ref_obb.half_extents.z,
    ];
    let ref_sign = if ref_axes[best_i].dot(ref_normal_out) >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let ref_center = ref_obb.center + ref_axes[best_i] * (ref_ext[best_i] * ref_sign);
    let u_idx = (best_i + 1) % 3;
    let v_idx = (best_i + 2) % 3;
    let u_axis = ref_axes[u_idx];
    let v_axis = ref_axes[v_idx];
    let hu = ref_ext[u_idx];
    let hv = ref_ext[v_idx];

    let (inc_verts, inc_face_tag) = support_face(inc_obb, inc_axes, -ref_normal_out);
    let mut buf_a = [ClipVertex { point: Vec3::ZERO, tag: 0 }; 8];
    let mut buf_b = [ClipVertex { point: Vec3::ZERO, tag: 0 }; 8];
    for i in 0..4 {
        buf_a[i] = inc_verts[i];
    }
    let mut len = 4usize;
    len = clip_polygon_against_plane(&buf_a[..len], ref_center - u_axis * hu, u_axis, 1, &mut buf_b);
    len = clip_polygon_against_plane(&buf_b[..len], ref_center + u_axis * hu, -u_axis, 2, &mut buf_a);
    len = clip_polygon_against_plane(&buf_a[..len], ref_center - v_axis * hv, v_axis, 3, &mut buf_b);
    len = clip_polygon_against_plane(&buf_b[..len], ref_center + v_axis * hv, -v_axis, 4, &mut buf_a);

    let axis_tag = ((best_kind as u32) << 4) | (best_i as u32);
    let mut candidates = [(
        ContactPoint {
            point_a: Vec3::ZERO,
            point_b: Vec3::ZERO,
            penetration: 0.0,
            feature_id: 0,
        },
        0.0f32,
    ); 8];
    let mut cand_count = 0usize;
    for cv in &buf_a[..len] {
        let sep = (cv.point - ref_center).dot(ref_normal_out);
        let pen = -sep;
        if pen >= -0.01 {
            let clamped_pen = pen.max(0.0);
            let on_ref = cv.point + ref_normal_out * pen;
            let (pa, pb) = if !flip {
                (on_ref, cv.point)
            } else {
                (cv.point, on_ref)
            };
            let feature_id = (axis_tag << 16) | (inc_face_tag << 8) | cv.tag;
            candidates[cand_count] = (
                ContactPoint {
                    point_a: pa,
                    point_b: pb,
                    penetration: clamped_pen,
                    feature_id,
                },
                clamped_pen,
            );
            cand_count += 1;
        }
    }

    if cand_count == 0 {
        return None;
    }

    let zero = ContactPoint {
        point_a: Vec3::ZERO,
        point_b: Vec3::ZERO,
        penetration: 0.0,
        feature_id: 0,
    };
    let mut points = [zero; MAX_MANIFOLD_POINTS];
    let point_count = reduce_to_four(&candidates[..cand_count], &mut points);

    Some(ContactManifold {
        body_a,
        body_b,
        normal: best_axis,
        points,
        point_count,
        friction: 0.45,
        restitution: 0.15,
    })
}
