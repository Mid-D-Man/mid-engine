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

/// Separating Axis Theorem (SAT) OBB-vs-OBB contact manifold generator.
/// Tests the 6 face normals (sufficient for clean face contacts in M1;
/// edge-edge cross axes should be added before M2 tall stacked crate tests).
fn obb_obb_sat(body_a: u32, a: WorldObb, body_b: u32, b: WorldObb) -> Option<ContactManifold> {
    let aa = a.axes();
    let bb = b.axes();
    let t = b.center - a.center;

    let mut min_overlap = f32::INFINITY;
    let mut best_axis = Vec3::Y;
    let mut best_feature: u32 = 0;

    // Helper: project half-extents of `obb` onto unit `axis`.
    let radius_on = |axes: &[Vec3; 3], ext: Vec3, axis: Vec3| -> f32 {
        ext.x * axes[0].dot(axis).abs()
            + ext.y * axes[1].dot(axis).abs()
            + ext.z * axes[2].dot(axis).abs()
    };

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
            best_feature = 10 + i as u32;
        }
    }

    for i in 0..3 {
        let axis = bb[i];
        let ra = radius_on(&aa, a.half_extents, axis);
        let rb = radius_on(&bb, b.half_extents, axis);
        let dist = t.dot(axis).abs();
        let overlap = ra + rb - dist;
        if overlap < 0.0 {
            return None;
        }
        // Deterministic strict `<` favors A's face axes on ties.
        if overlap < min_overlap {
            min_overlap = overlap;
            best_axis = if t.dot(axis) >= 0.0 { axis } else { -axis };
            best_feature = 20 + i as u32;
        }
    }

    let support_a = a.center
        + aa[0] * (a.half_extents.x * best_axis.dot(aa[0]).signum())
        + aa[1] * (a.half_extents.y * best_axis.dot(aa[1]).signum())
        + aa[2] * (a.half_extents.z * best_axis.dot(aa[2]).signum());
    let support_b = b.center
        - bb[0] * (b.half_extents.x * best_axis.dot(bb[0]).signum())
        - bb[1] * (b.half_extents.y * best_axis.dot(bb[1]).signum())
        - bb[2] * (b.half_extents.z * best_axis.dot(bb[2]).signum());

    let mid = (support_a + support_b) * 0.5;
    let pa = mid + best_axis * (min_overlap * 0.5);
    let pb = mid - best_axis * (min_overlap * 0.5);

    Some(ContactManifold::single(
        body_a,
        body_b,
        best_axis,
        pa,
        pb,
        min_overlap,
        best_feature,
    ))
}
