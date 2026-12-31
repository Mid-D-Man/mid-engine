// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "collision/parry_adapter.rs"
// ============================================================================
// crates/mid-physics/src/collision/parry_adapter.rs
//! Thin conversion and query bridge between `mid-geom` / `mid-physics` shapes
//! and `mid-parry` (the single source of truth for collision detection & queries).
//!
//! Boundary convention:
//! - `mid-geom` remains the authoring, rendering, editor, and broadphase `AABB` crate.
//! - `mid-parry` owns narrowphase contacts, distances, intersections, point projection,
//!   ray casts, and linear shape casts (TOI).
//! - `mid-physics` converts between them here without duplicating narrowphase geometry math.

use mid_geom::{Capsule as GeomCapsule, Sphere as GeomSphere, AABB};
use mid_math::{Pose3, Quat, Vec3};
use mid_parry::bounding_volume::Aabb as ParryAabb;
use mid_parry::query::{
    cast_shapes, contact, distance, intersection_test, Contact, PointProjection, Ray,
    RayIntersection, ShapeCastHit, ShapeCastOptions,
};
use mid_parry::shape::{Ball, Capsule as ParryCapsule, Cuboid, Shape};

use crate::collision::collider::{Collider, ColliderShape, WorldObb};

/// Stack-allocated `mid-parry` primitive corresponding to [`ColliderShape`].
///
/// Avoids heap allocation (`Box<dyn Shape>`) on per-pair queries.
#[derive(Debug, Clone, Copy)]
pub enum ParryColliderShape {
    Ball(Ball),
    Capsule(ParryCapsule),
    Cuboid(Cuboid),
}

impl ParryColliderShape {
    /// Borrows this primitive as a `mid-parry` [`Shape`] trait object.
    #[inline]
    pub fn as_shape(&self) -> &dyn Shape {
        match self {
            Self::Ball(b) => b,
            Self::Capsule(c) => c,
            Self::Cuboid(b) => b,
        }
    }
}

/// Converts a `mid-geom` [`AABB`] into a `mid-parry` [`ParryAabb`].
#[inline]
pub fn aabb_to_parry(aabb: AABB) -> ParryAabb {
    ParryAabb::new(aabb.min, aabb.max)
}

/// Converts a `mid-parry` [`ParryAabb`] into a `mid-geom` [`AABB`].
#[inline]
pub fn aabb_from_parry(aabb: ParryAabb) -> AABB {
    AABB::new(aabb.mins, aabb.maxs)
}

/// Converts a `mid-geom` [`GeomSphere`] into a `(Pose3, Ball)` pair.
#[inline]
pub fn sphere_to_parry(sphere: GeomSphere) -> (Pose3, Ball) {
    (
        Pose3::from_translation(sphere.center),
        Ball::new(sphere.radius),
    )
}

/// Converts a `mid-geom` [`GeomCapsule`] into a `(Pose3, ParryCapsule)` pair
/// preserving the exact world-space segment endpoints.
#[inline]
pub fn capsule_to_parry(capsule: GeomCapsule) -> (Pose3, ParryCapsule) {
    (
        Pose3::IDENTITY,
        ParryCapsule::new(capsule.base, capsule.tip, capsule.radius),
    )
}

/// Converts a [`WorldObb`] into a `(Pose3, Cuboid)` pair.
#[inline]
pub fn obb_to_parry(obb: WorldObb) -> (Pose3, Cuboid) {
    (
        Pose3::from_parts(obb.center, obb.rotation),
        Cuboid::new(obb.half_extents),
    )
}

/// Converts a [`Collider`] and its parent body transform into a `mid-parry`
/// world pose and stack-allocated [`ParryColliderShape`].
#[inline]
pub fn collider_to_parry(collider: &Collider, body_pos: Vec3, body_rot: Quat) -> (Pose3, ParryColliderShape) {
    let center = collider.world_center(body_pos, body_rot);
    let pose = Pose3::from_parts(center, body_rot);
    let shape = match collider.shape {
        ColliderShape::Sphere { radius } => ParryColliderShape::Ball(Ball::new(radius)),
        ColliderShape::Capsule {
            radius,
            half_height,
        } => ParryColliderShape::Capsule(ParryCapsule::new_y(half_height, radius)),
        ColliderShape::Box { half_extents } => ParryColliderShape::Cuboid(Cuboid::new(half_extents)),
    };
    (pose, shape)
}

/// Computes a collider's world-space [`AABB`] via `mid-parry`.
#[inline]
pub fn parry_world_aabb(collider: &Collider, body_pos: Vec3, body_rot: Quat) -> AABB {
    let (pose, shape) = collider_to_parry(collider, body_pos, body_rot);
    aabb_from_parry(shape.as_shape().compute_aabb(&pose))
}

/// Tests whether two posed colliders intersect via `mid-parry`.
#[inline]
pub fn parry_intersects(
    a: &Collider,
    pos_a: Vec3,
    rot_a: Quat,
    b: &Collider,
    pos_b: Vec3,
    rot_b: Quat,
) -> Option<bool> {
    let (pose_a, shape_a) = collider_to_parry(a, pos_a, rot_a);
    let (pose_b, shape_b) = collider_to_parry(b, pos_b, rot_b);
    intersection_test(&pose_a, shape_a.as_shape(), &pose_b, shape_b.as_shape())
        .ok()
        .map(|r| r.intersecting)
}

/// Computes the minimum separating distance between two posed colliders via `mid-parry`.
#[inline]
pub fn parry_distance(
    a: &Collider,
    pos_a: Vec3,
    rot_a: Quat,
    b: &Collider,
    pos_b: Vec3,
    rot_b: Quat,
) -> Option<f32> {
    let (pose_a, shape_a) = collider_to_parry(a, pos_a, rot_a);
    let (pose_b, shape_b) = collider_to_parry(b, pos_b, rot_b);
    distance(&pose_a, shape_a.as_shape(), &pose_b, shape_b.as_shape())
        .ok()
        .map(|d| d.distance)
}

/// Computes a single world-space [`Contact`] between two posed colliders via `mid-parry`.
///
/// Note: `mid-parry` uses negative `dist` for penetration depth (`-contact.dist == penetration`)
/// and `normal1` pointing outward from shape `a` toward shape `b`.
#[inline]
pub fn parry_contact(
    a: &Collider,
    pos_a: Vec3,
    rot_a: Quat,
    b: &Collider,
    pos_b: Vec3,
    rot_b: Quat,
    prediction: f32,
) -> Option<Contact> {
    let (pose_a, shape_a) = collider_to_parry(a, pos_a, rot_a);
    let (pose_b, shape_b) = collider_to_parry(b, pos_b, rot_b);
    contact(
        &pose_a,
        shape_a.as_shape(),
        &pose_b,
        shape_b.as_shape(),
        prediction,
    )
    .ok()
    .flatten()
}

/// Projects a world-space point onto a posed collider via `mid-parry`.
#[inline]
pub fn parry_project_point(
    collider: &Collider,
    body_pos: Vec3,
    body_rot: Quat,
    point: Vec3,
    solid: bool,
) -> PointProjection {
    let (pose, shape) = collider_to_parry(collider, body_pos, body_rot);
    shape.as_shape().project_point(&pose, point, solid)
}

/// Casts a world-space ray against a posed collider via `mid-parry`.
#[inline]
pub fn parry_ray_cast(
    collider: &Collider,
    body_pos: Vec3,
    body_rot: Quat,
    origin: Vec3,
    dir: Vec3,
    max_toi: f32,
    solid: bool,
) -> Option<RayIntersection> {
    let (pose, shape) = collider_to_parry(collider, body_pos, body_rot);
    let ray = Ray::new(origin, dir);
    shape
        .as_shape()
        .cast_ray_and_get_normal(&pose, &ray, max_toi, solid)
}

/// Linearly sweeps two posed colliders via `mid-parry` to find time of impact.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn parry_cast_shapes(
    a: &Collider,
    pos_a: Vec3,
    rot_a: Quat,
    vel_a: Vec3,
    b: &Collider,
    pos_b: Vec3,
    rot_b: Quat,
    vel_b: Vec3,
    options: ShapeCastOptions,
) -> Option<ShapeCastHit> {
    let (pose_a, shape_a) = collider_to_parry(a, pos_a, rot_a);
    let (pose_b, shape_b) = collider_to_parry(b, pos_b, rot_b);
    cast_shapes(
        &pose_a,
        vel_a,
        shape_a.as_shape(),
        &pose_b,
        vel_b,
        shape_b.as_shape(),
        options,
    )
    .ok()
    .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn aabb_round_trips_between_geom_and_parry() {
        let g = AABB::new(Vec3::new(-1.5, 2.0, -3.25), Vec3::new(4.0, 5.5, 1.0));
        let back = aabb_from_parry(aabb_to_parry(g));
        assert_eq!(back, g);
    }

    #[test]
    fn parry_world_aabb_matches_collider_aabb() {
        let rot = Quat::from_axis_angle(Vec3::Y, 0.75) * Quat::from_axis_angle(Vec3::X, 0.35);
        let pos = Vec3::new(2.0, -1.5, 4.0);
        let cases = [
            Collider::sphere(0.8),
            Collider::capsule(0.4, 1.1),
            Collider::box_half(Vec3::new(0.5, 1.2, 0.9)),
        ];
        for col in cases {
            let geom_box = col.world_aabb(pos, rot);
            let parry_box = parry_world_aabb(&col, pos, rot);
            assert!(approx_eq(geom_box.min.x, parry_box.min.x, 1e-4));
            assert!(approx_eq(geom_box.min.y, parry_box.min.y, 1e-4));
            assert!(approx_eq(geom_box.min.z, parry_box.min.z, 1e-4));
            assert!(approx_eq(geom_box.max.x, parry_box.max.x, 1e-4));
            assert!(approx_eq(geom_box.max.y, parry_box.max.y, 1e-4));
            assert!(approx_eq(geom_box.max.z, parry_box.max.z, 1e-4));
        }
    }

    #[test]
    fn parry_distance_and_contact_match_analytical_values() {
        let s1 = Collider::sphere(1.0);
        let s2 = Collider::sphere(0.5);

        let d = parry_distance(
            &s1,
            Vec3::ZERO,
            Quat::IDENTITY,
            &s2,
            Vec3::new(4.0, 0.0, 0.0),
            Quat::IDENTITY,
        )
        .expect("sphere-sphere distance supported");
        assert!(approx_eq(d, 2.5, 1e-4));

        let c = parry_contact(
            &s1,
            Vec3::ZERO,
            Quat::IDENTITY,
            &s2,
            Vec3::new(1.2, 0.0, 0.0),
            Quat::IDENTITY,
            0.0,
        )
        .expect("overlapping spheres should produce contact");
        assert!(approx_eq(c.dist, -0.3, 1e-4));
        assert!(c.normal1.x > 0.99);
    }

    #[test]
    fn parry_intersects_matches_overlap_and_separation() {
        let b = Collider::box_half(Vec3::new(1.0, 1.0, 1.0));
        let s = Collider::sphere(0.5);
        assert_eq!(
            parry_intersects(&b, Vec3::ZERO, Quat::IDENTITY, &s, Vec3::new(1.2, 0.0, 0.0), Quat::IDENTITY),
            Some(true)
        );
        assert_eq!(
            parry_intersects(&b, Vec3::ZERO, Quat::IDENTITY, &s, Vec3::new(3.0, 0.0, 0.0), Quat::IDENTITY),
            Some(false)
        );
    }

    #[test]
    fn parry_project_point_finds_surface_and_interior() {
        let b = Collider::box_half(Vec3::new(1.0, 2.0, 3.0));
        let out = parry_project_point(&b, Vec3::ZERO, Quat::IDENTITY, Vec3::new(5.0, 0.0, 0.0), true);
        assert!(!out.is_inside);
        assert!(approx_eq(out.point.x, 1.0, 1e-4));

        let inside = parry_project_point(&b, Vec3::ZERO, Quat::IDENTITY, Vec3::ZERO, true);
        assert!(inside.is_inside);
    }

    #[test]
    fn parry_cast_shapes_reports_time_of_impact() {
        let s = Collider::sphere(1.0);
        let b = Collider::box_half(Vec3::new(1.0, 2.0, 1.0));
        let hit = parry_cast_shapes(
            &s,
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::new(2.0, 0.0, 0.0),
            &b,
            Vec3::new(6.0, 0.0, 0.0),
            Quat::IDENTITY,
            Vec3::ZERO,
            ShapeCastOptions::with_max_time_of_impact(10.0),
        )
        .expect("ball should hit box");
        assert!(approx_eq(hit.time_of_impact, 2.0, 1e-3));
    }

    #[test]
    fn parry_ray_cast_hits_primitives() {
        let origin = Vec3::new(-5.0, 0.0, 0.0);
        let dir = Vec3::X;

        let sphere_hit = parry_ray_cast(&Collider::sphere(1.0), Vec3::ZERO, Quat::IDENTITY, origin, dir, 50.0, true)
            .expect("ray should hit sphere");
        assert!(approx_eq(sphere_hit.time_of_impact, 4.0, 1e-4));
        assert!(sphere_hit.normal.x < -0.99);

        let box_hit = parry_ray_cast(
            &Collider::box_half(Vec3::new(1.5, 1.0, 1.0)),
            Vec3::ZERO,
            Quat::IDENTITY,
            origin,
            dir,
            50.0,
            true,
        )
        .expect("ray should hit box");
        assert!(approx_eq(box_hit.time_of_impact, 3.5, 1e-4));

        let cap_hit = parry_ray_cast(
            &Collider::capsule(0.5, 1.0),
            Vec3::ZERO,
            Quat::IDENTITY,
            origin,
            dir,
            50.0,
            true,
        )
        .expect("ray should hit capsule");
        assert!(approx_eq(cap_hit.time_of_impact, 4.5, 1e-4));
    }

    #[test]
    fn obb_and_geom_shape_conversions_preserve_geometry() {
        let obb = WorldObb {
            center: Vec3::new(1.0, 2.0, 3.0),
            half_extents: Vec3::new(0.5, 1.0, 1.5),
            rotation: Quat::from_axis_angle(Vec3::Z, 0.5),
        };
        let (pose, cuboid) = obb_to_parry(obb);
        assert_eq!(pose.translation, obb.center);
        assert_eq!(cuboid.half_extents, obb.half_extents);

        let (sp_pose, ball) = sphere_to_parry(GeomSphere::new(Vec3::new(0.0, 3.0, 0.0), 1.25));
        assert_eq!(sp_pose.translation, Vec3::new(0.0, 3.0, 0.0));
        assert_eq!(ball.radius, 1.25);

        let (cap_pose, cap) = capsule_to_parry(GeomCapsule::new(
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            0.5,
        ));
        assert_eq!(cap_pose, Pose3::IDENTITY);
        assert_eq!(cap.radius, 0.5);
    }
}
