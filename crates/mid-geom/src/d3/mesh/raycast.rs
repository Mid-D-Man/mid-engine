// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "d3/mesh/raycast.rs"
// ============================================================================
//! Ray against triangle and ray against mesh.
//!
//! The mesh test is brute force: every triangle, with a quick reject against the mesh's box.
//! That is right for picking and small meshes; a BVH for many rays or large meshes comes with
//! the physics broadphase (`docs/mid-geom.md`, "Not built yet").

use mid_math::Vec3;

use super::mesh::Mesh;
use super::triangulate::Triangulation;
use crate::d3::raycast::Ray3;

/// What a ray hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshHit {
    /// Distance along the ray (the ray's direction is unit length, so this is a distance).
    pub t: f32,
    /// The hit point, `origin + direction * t`.
    pub point: [f32; 3],
    /// The unit geometric normal of the triangle hit, following its winding (not flipped
    /// toward the ray). Zero for a triangle with no area, which cannot be hit.
    pub normal: [f32; 3],
    /// The face that was hit.
    pub face: u32,
    /// The triangle that was hit: an index into the [`Triangulation`].
    pub triangle: u32,
    /// Barycentric weights of the hit for the triangle's three corners, in the order of
    /// `Triangulation::corners[triangle]`. They sum to 1; use them to interpolate attributes.
    pub barycentric: [f32; 3],
}

/// Options for [`Mesh::raycast`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayCastOptions {
    /// Hits farther than this are ignored.
    pub max_t: f32,
    /// Ignore triangles the ray meets from behind (back faces).
    pub cull_backfaces: bool,
}

impl Default for RayCastOptions {
    fn default() -> Self {
        RayCastOptions {
            max_t: f32::INFINITY,
            cull_backfaces: false,
        }
    }
}

/// Moller-Trumbore ray / triangle test.
///
/// Returns `(t, u, v)` with the hit at `a + u * (b - a) + v * (c - a)` and `t` along the ray
/// (`t >= 0`). A triangle wound counter-clockwise is a front face when the ray meets it from the
/// side its normal points to. Not watertight: a ray through an edge shared by two triangles
/// hits one or both.
pub fn ray_triangle(
    origin: Vec3,
    dir: Vec3,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    cull_backfaces: bool,
) -> Option<(f32, f32, f32)> {
    let e1 = b - a;
    let e2 = c - a;
    let p = dir.cross(e2);
    let det = e1.dot(p);
    // Parallel to the triangle, grazing it, or a triangle with no area.
    let tiny = f32::EPSILON * e1.length() * e2.length();
    if cull_backfaces {
        if det <= tiny {
            return None;
        }
    } else if det.abs() <= tiny {
        return None;
    }
    let inv = 1.0 / det;
    let tv = origin - a;
    let u = tv.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = tv.cross(e1);
    let v = dir.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    if t < 0.0 {
        return None;
    }
    Some((t, u, v))
}

impl Mesh {
    /// Nearest hit of `ray` on the mesh, triangulating it first.
    ///
    /// For many rays against one mesh, call [`Mesh::triangulate`] once and use
    /// [`Mesh::raycast_with`].
    pub fn raycast(&self, ray: Ray3, options: RayCastOptions) -> Option<MeshHit> {
        if self.face_count() == 0 {
            return None;
        }
        self.raycast_with(&self.triangulate(), ray, options)
    }

    /// Nearest hit of `ray` using a triangulation of this mesh made earlier.
    ///
    /// The triangulation must come from this mesh as it is now; after topology changes (which
    /// build a new mesh) make a new one.
    pub fn raycast_with(
        &self,
        tris: &Triangulation,
        ray: Ray3,
        options: RayCastOptions,
    ) -> Option<MeshHit> {
        if tris.is_empty() || !self.ray_may_touch_bounds(&ray, options.max_t) {
            return None;
        }
        let p = self.positions();
        let cv = self.corner_verts();
        let vert = |corner: u32| Vec3::from_array(p[cv[corner as usize] as usize]);
        let mut best: Option<(f32, f32, f32, usize)> = None;
        for (i, t) in tris.corners.iter().enumerate() {
            let (a, b, c) = (vert(t[0]), vert(t[1]), vert(t[2]));
            if let Some((dist, u, v)) =
                ray_triangle(ray.origin, ray.direction, a, b, c, options.cull_backfaces)
            {
                let closer = match best {
                    Some((bt, ..)) => dist < bt,
                    None => true,
                };
                if dist <= options.max_t && closer {
                    best = Some((dist, u, v, i));
                }
            }
        }
        let (t, u, v, i) = best?;
        let corners = tris.corners[i];
        let (a, b, c) = (vert(corners[0]), vert(corners[1]), vert(corners[2]));
        Some(MeshHit {
            t,
            point: ray.at(t).to_array(),
            normal: (b - a).cross(c - a).normalize_or_zero().to_array(),
            face: tris.faces[i],
            triangle: i as u32,
            barycentric: [1.0 - u - v, u, v],
        })
    }

    /// Quick reject: can the ray enter the mesh's box within `max_t`? Never rejects a ray that
    /// could hit (the box is padded a little so flat meshes and grazing rays survive).
    fn ray_may_touch_bounds(&self, ray: &Ray3, max_t: f32) -> bool {
        let Some(b) = self.bounds() else { return false };
        let (lo, hi) = (b.min.to_array(), b.max.to_array());
        let (o, d) = (ray.origin.to_array(), ray.direction.to_array());
        let extent = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]);
        let pad = 1e-4 * (1.0 + extent);
        let (mut t0, mut t1) = (0.0f32, max_t);
        for k in 0..3 {
            let (l, h) = (lo[k] - pad, hi[k] + pad);
            if d[k].abs() < 1e-30 {
                if o[k] < l || o[k] > h {
                    return false;
                }
            } else {
                let (a, b) = ((l - o[k]) / d[k], (h - o[k]) / d[k]);
                t0 = t0.max(a.min(b));
                t1 = t1.min(a.max(b));
                if t0 > t1 {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::primitives::{cuboid, grid, uv_sphere};
    use super::super::test_util::*;
    use super::*;

    fn v(x: f32, y: f32, z: f32) -> Vec3 {
        Vec3::new(x, y, z)
    }

    fn ray(o: [f32; 3], d: [f32; 3]) -> Ray3 {
        Ray3::new(v(o[0], o[1], o[2]), v(d[0], d[1], d[2])).unwrap()
    }

    // ── ray_triangle ────────────────────────────────────────────────────────

    #[test]
    fn hits_the_middle_of_a_triangle_with_the_right_t_and_uv() {
        let (a, b, c) = (v(0.0, 0.0, 0.0), v(4.0, 0.0, 0.0), v(0.0, 4.0, 0.0));
        let (t, u, w) = ray_triangle(v(1.0, 1.0, 5.0), v(0.0, 0.0, -1.0), a, b, c, false).unwrap();
        assert!((t - 5.0).abs() < 1e-5);
        assert!((u - 0.25).abs() < 1e-5 && (w - 0.25).abs() < 1e-5);
    }

    #[test]
    fn misses_outside_behind_and_parallel() {
        let (a, b, c) = (v(0.0, 0.0, 0.0), v(4.0, 0.0, 0.0), v(0.0, 4.0, 0.0));
        let down = v(0.0, 0.0, -1.0);
        assert!(ray_triangle(v(3.0, 3.0, 5.0), down, a, b, c, false).is_none()); // past the hypotenuse
        assert!(ray_triangle(v(-0.1, 1.0, 5.0), down, a, b, c, false).is_none()); // u < 0
        assert!(ray_triangle(v(1.0, -0.1, 5.0), down, a, b, c, false).is_none()); // v < 0
        assert!(ray_triangle(v(1.0, 1.0, -5.0), down, a, b, c, false).is_none()); // behind the origin
        assert!(ray_triangle(v(1.0, 1.0, -0.5), down, a, b, c, false).is_none()); // just behind it
        assert!(ray_triangle(v(1.0, 1.0, 5.0), v(1.0, 0.0, 0.0), a, b, c, false).is_none()); // parallel
                                                                                             // A triangle with no area is never hit.
        assert!(ray_triangle(v(1.0, 0.0, 5.0), down, a, b, v(2.0, 0.0, 0.0), false).is_none());
    }

    #[test]
    fn backface_culling_depends_on_the_side_the_ray_comes_from() {
        // Counter-clockwise seen from +Z: normal +Z.
        let (a, b, c) = (v(0.0, 0.0, 0.0), v(4.0, 0.0, 0.0), v(0.0, 4.0, 0.0));
        let from_front = (v(1.0, 1.0, 5.0), v(0.0, 0.0, -1.0));
        let from_back = (v(1.0, 1.0, -5.0), v(0.0, 0.0, 1.0));
        assert!(ray_triangle(from_front.0, from_front.1, a, b, c, true).is_some());
        assert!(ray_triangle(from_back.0, from_back.1, a, b, c, true).is_none());
        assert!(ray_triangle(from_back.0, from_back.1, a, b, c, false).is_some());
    }

    #[test]
    fn parallel_rays_and_empty_triangles_miss_even_with_culling() {
        let (a, b, c) = (v(0.0, 0.0, 0.0), v(4.0, 0.0, 0.0), v(0.0, 4.0, 0.0));
        for cull in [false, true] {
            // In the triangle's plane and above it, both parallel.
            assert!(ray_triangle(v(-1.0, 1.0, 0.0), v(1.0, 0.0, 0.0), a, b, c, cull).is_none());
            assert!(ray_triangle(v(-1.0, 1.0, 1.0), v(1.0, 0.0, 0.0), a, b, c, cull).is_none());
            // Three points on a line.
            let down = v(0.0, 0.0, -1.0);
            assert!(ray_triangle(v(1.0, 0.0, 5.0), down, a, b, v(2.0, 0.0, 0.0), cull).is_none());
        }
    }

    #[test]
    fn rays_grazing_a_triangle_count_as_parallel() {
        let (a, b, c) = (v(0.0, 0.0, 0.0), v(4.0, 0.0, 0.0), v(0.0, 4.0, 0.0));
        // Slope 1e-8: the determinant is far below the threshold (f32::EPSILON * |e1| * |e2|), so
        // the ray is treated as parallel even though it crosses the plane inside the triangle.
        let shallow = v(1.0, 0.0, -1e-8);
        for cull in [false, true] {
            assert!(ray_triangle(v(-1.0, 1.0, 3e-8), shallow, a, b, c, cull).is_none());
        }
        // A steeper ray through the same spot hits.
        assert!(ray_triangle(v(-1.0, 1.0, 3.0), v(1.0, 0.0, -1.0), a, b, c, false).is_some());
    }

    #[test]
    fn rays_with_nan_never_hit() {
        let (a, b, c) = (v(0.0, 0.0, 0.0), v(4.0, 0.0, 0.0), v(0.0, 4.0, 0.0));
        let nan = f32::NAN;
        assert!(ray_triangle(v(nan, 1.0, 5.0), v(0.0, 0.0, -1.0), a, b, c, false).is_none());
        assert!(ray_triangle(v(1.0, 1.0, 5.0), v(0.0, nan, -1.0), a, b, c, false).is_none());
        let m = cuboid(Vec3::new(2.0, 2.0, 2.0));
        let bad = Ray3 {
            origin: v(nan, 0.0, 5.0),
            direction: v(0.0, 0.0, -1.0),
        };
        assert!(m.raycast(bad, RayCastOptions::default()).is_none());
        let bad = Ray3 {
            origin: v(0.3, 0.2, 5.0),
            direction: v(0.0, nan, -1.0),
        };
        assert!(m.raycast(bad, RayCastOptions::default()).is_none());
    }

    #[test]
    fn a_ray_starting_on_the_surface_hits_at_zero() {
        let (a, b, c) = (v(0.0, 0.0, 0.0), v(4.0, 0.0, 0.0), v(0.0, 4.0, 0.0));
        let (t, ..) = ray_triangle(v(1.0, 1.0, 0.0), v(0.0, 0.0, -1.0), a, b, c, false).unwrap();
        assert_eq!(t, 0.0);
    }

    #[test]
    fn edges_and_corners_count_as_hits() {
        let (a, b, c) = (v(0.0, 0.0, 0.0), v(4.0, 0.0, 0.0), v(0.0, 4.0, 0.0));
        let down = v(0.0, 0.0, -1.0);
        assert!(ray_triangle(v(2.0, 0.0, 1.0), down, a, b, c, false).is_some()); // on edge ab
        assert!(ray_triangle(v(0.0, 0.0, 1.0), down, a, b, c, false).is_some()); // on corner a
        assert!(ray_triangle(v(2.0, 2.0, 1.0), down, a, b, c, false).is_some());
        // on edge bc
    }

    // ── Mesh::raycast ───────────────────────────────────────────────────────

    #[test]
    fn ray_at_a_cuboid_hits_the_facing_side() {
        let m = cuboid(Vec3::new(2.0, 4.0, 6.0));
        // Face order is +X, -X, +Y, -Y, +Z, -Z.
        let cases = [
            // Origins are off every face's centre line so no hit lands on a triangulation
            // diagonal, where the (not watertight) test may fall either way.
            (
                [5.0, 0.3, 0.2],
                [-1.0, 0.0, 0.0],
                4.0,
                0u32,
                [1.0, 0.0, 0.0],
            ),
            ([-5.0, 0.5, 0.7], [1.0, 0.0, 0.0], 4.0, 1, [-1.0, 0.0, 0.0]),
            ([0.3, 7.0, 0.2], [0.0, -1.0, 0.0], 5.0, 2, [0.0, 1.0, 0.0]),
            ([0.4, -7.0, -0.7], [0.0, 1.0, 0.0], 5.0, 3, [0.0, -1.0, 0.0]),
            ([0.3, 0.2, 9.0], [0.0, 0.0, -1.0], 6.0, 4, [0.0, 0.0, 1.0]),
            ([-0.4, 0.9, -9.0], [0.0, 0.0, 1.0], 6.0, 5, [0.0, 0.0, -1.0]),
        ];
        for (o, d, t, face, n) in cases {
            let hit = m.raycast(ray(o, d), RayCastOptions::default()).unwrap();
            assert!((hit.t - t).abs() < 1e-4, "{o:?}: t {}", hit.t);
            assert_eq!(hit.face, face, "{o:?}");
            assert!(len3(sub3(hit.normal, n)) < 1e-5);
            let w = hit.barycentric;
            assert!((w[0] + w[1] + w[2] - 1.0).abs() < 1e-5);
            assert!(w.iter().all(|x| *x >= -1e-5));
        }
    }

    #[test]
    fn point_and_barycentrics_agree() {
        let m = cuboid(Vec3::new(2.0, 2.0, 2.0));
        let tris = m.triangulate();
        let hit = m
            .raycast_with(
                &tris,
                ray([0.3, 0.2, 5.0], [0.0, 0.0, -1.0]),
                RayCastOptions::default(),
            )
            .unwrap();
        let c = tris.corners[hit.triangle as usize];
        let cv = m.corner_verts();
        let p = |k: usize| m.positions()[cv[c[k] as usize] as usize];
        let mut rebuilt = [0.0f32; 3];
        for k in 0..3 {
            for (sum, x) in rebuilt.iter_mut().zip(p(k)) {
                *sum += hit.barycentric[k] * x;
            }
        }
        assert!(
            len3(sub3(rebuilt, hit.point)) < 1e-5,
            "{rebuilt:?} vs {:?}",
            hit.point
        );
        assert!((hit.point[2] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn culling_from_inside_finds_nothing_and_not_culling_finds_the_wall() {
        let m = cuboid(Vec3::new(2.0, 2.0, 2.0));
        let inside = ray([0.0, 0.3, 0.2], [1.0, 0.0, 0.0]);
        assert!(m
            .raycast(
                inside,
                RayCastOptions {
                    cull_backfaces: true,
                    ..Default::default()
                }
            )
            .is_none());
        let hit = m.raycast(inside, RayCastOptions::default()).unwrap();
        assert!((hit.t - 1.0).abs() < 1e-5);
        // The geometric normal is not flipped toward the ray.
        assert!(len3(sub3(hit.normal, [1.0, 0.0, 0.0])) < 1e-5);
    }

    #[test]
    fn max_t_limits_the_search() {
        let m = cuboid(Vec3::new(2.0, 2.0, 2.0));
        let r = ray([5.0, 0.3, 0.2], [-1.0, 0.0, 0.0]);
        assert!(m
            .raycast(
                r,
                RayCastOptions {
                    max_t: 3.9,
                    ..Default::default()
                }
            )
            .is_none());
        assert!(m
            .raycast(
                r,
                RayCastOptions {
                    max_t: 4.1,
                    ..Default::default()
                }
            )
            .is_some());
        // A max_t of 0 finds nothing from outside.
        assert!(m
            .raycast(
                r,
                RayCastOptions {
                    max_t: 0.0,
                    ..Default::default()
                }
            )
            .is_none());
    }

    #[test]
    fn max_t_applies_to_the_triangle_hit_not_just_the_bounding_box() {
        // The ray enters the sphere's bounding box at t = 8 but only meets the surface later,
        // at z = sqrt(4 - 1.5^2 - 0.2^2), about t = 8.7.
        let m = uv_sphere(2.0, 48, 24);
        let r = ray([1.5, 0.2, 10.0], [0.0, 0.0, -1.0]);
        assert!(m
            .raycast(
                r,
                RayCastOptions {
                    max_t: 8.3,
                    ..Default::default()
                }
            )
            .is_none());
        let hit = m
            .raycast(
                r,
                RayCastOptions {
                    max_t: 9.5,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(hit.t > 8.3 && hit.t < 9.0, "t {}", hit.t);
    }

    #[test]
    fn rays_pointing_away_or_missing_give_none() {
        let m = cuboid(Vec3::new(2.0, 2.0, 2.0));
        assert!(m
            .raycast(
                ray([5.0, 0.3, 0.2], [1.0, 0.0, 0.0]),
                RayCastOptions::default()
            )
            .is_none());
        assert!(m
            .raycast(
                ray([5.0, 3.0, 0.2], [-1.0, 0.0, 0.0]),
                RayCastOptions::default()
            )
            .is_none());
        assert!(Mesh::new()
            .raycast(ray([0.0; 3], [1.0, 0.0, 0.0]), RayCastOptions::default())
            .is_none());
    }

    #[test]
    fn flat_meshes_and_axis_parallel_rays_survive_the_box_reject() {
        let g = grid(2.0, 2.0, 2, 2);
        // The box has zero height; a ray straight down must still hit.
        let hit = g
            .raycast(
                ray([0.2, 3.0, -0.4], [0.0, -1.0, 0.0]),
                RayCastOptions::default(),
            )
            .unwrap();
        assert!((hit.t - 3.0).abs() < 1e-5);
        assert!(len3(sub3(hit.normal, [0.0, 1.0, 0.0])) < 1e-5);
        // A ray running exactly in the plane just above the grid misses; inside the plane it
        // skims the surface and finds nothing either (it is parallel to every triangle).
        assert!(g
            .raycast(
                ray([-5.0, 0.5, 0.0], [1.0, 0.0, 0.0]),
                RayCastOptions::default()
            )
            .is_none());
        assert!(g
            .raycast(
                ray([-5.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                RayCastOptions::default()
            )
            .is_none());
    }

    #[test]
    fn concave_face_is_hit_inside_and_missed_in_the_notch() {
        let l = Mesh::from_faces(
            vec![
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [1.0, 2.0, 0.0],
                [0.0, 2.0, 0.0],
            ],
            vec![0, 6],
            vec![0, 1, 2, 3, 4, 5],
        )
        .unwrap();
        let down = [0.0, 0.0, -1.0];
        // Points are off the lines x + y = 2 and x = y, where a diagonal could run.
        assert!(l
            .raycast(ray([0.3, 1.6, 3.0], down), RayCastOptions::default())
            .is_some());
        assert!(l
            .raycast(ray([1.6, 0.3, 3.0], down), RayCastOptions::default())
            .is_some());
        assert!(l
            .raycast(ray([1.4, 1.6, 3.0], down), RayCastOptions::default())
            .is_none());
    }

    #[test]
    fn raycast_with_matches_raycast() {
        let m = uv_sphere(1.0, 12, 6);
        let tris = m.triangulate();
        let r = ray([0.1, 0.2, 5.0], [0.0, 0.0, -1.0]);
        assert_eq!(
            m.raycast(r, RayCastOptions::default()),
            m.raycast_with(&tris, r, RayCastOptions::default())
        );
    }

    /// Entry distance of a ray into the box `[-h, h]` from outside, by slabs; `None` if it misses.
    fn slab_entry(o: [f32; 3], d: [f32; 3], h: [f32; 3]) -> Option<f32> {
        let (mut t0, mut t1) = (0.0f32, f32::INFINITY);
        for k in 0..3 {
            if d[k].abs() < 1e-12 {
                if o[k].abs() > h[k] {
                    return None;
                }
            } else {
                let (a, b) = ((-h[k] - o[k]) / d[k], (h[k] - o[k]) / d[k]);
                t0 = t0.max(a.min(b));
                t1 = t1.min(a.max(b));
            }
        }
        if t0 <= t1 {
            Some(t0)
        } else {
            None
        }
    }

    #[test]
    fn random_rays_at_a_cuboid_agree_with_the_slab_method() {
        let mut rng = Lcg(0x5EED);
        let half = [1.0f32, 2.0, 3.0];
        let m = cuboid(Vec3::new(2.0, 4.0, 6.0));
        let tris = m.triangulate();
        let (mut hits, mut misses) = (0, 0);
        for _ in 0..2000 {
            let o = [
                rng.range(-8.0, 8.0),
                rng.range(-8.0, 8.0),
                rng.range(-8.0, 8.0),
            ];
            // Skip origins inside or too close to the box: the slab entry would be 0 or ambiguous.
            if (0..3).all(|k| o[k].abs() < half[k] + 0.05) {
                continue;
            }
            let target = [
                rng.range(-3.0, 3.0),
                rng.range(-4.0, 4.0),
                rng.range(-5.0, 5.0),
            ];
            let d = sub3(target, o);
            if len3(d) < 0.1 {
                continue;
            }
            let d = unit3(d);
            let want = slab_entry(o, d, half);
            let got = m.raycast_with(&tris, ray(o, d), RayCastOptions::default());
            match (want, got) {
                (Some(w), Some(g)) => {
                    assert!(
                        (w - g.t).abs() < 2e-3 * (1.0 + w),
                        "o {o:?} d {d:?}: slab {w}, mesh {}",
                        g.t
                    );
                    hits += 1;
                }
                (None, None) => misses += 1,
                // Rays that graze an edge or corner may fall either way within rounding.
                (Some(w), None) | (None, Some(MeshHit { t: w, .. })) => {
                    let p = [o[0] + d[0] * w, o[1] + d[1] * w, o[2] + d[2] * w];
                    let near_edge = (0..3)
                        .filter(|&k| (p[k].abs() - half[k]).abs() < 1e-2)
                        .count()
                        >= 2;
                    assert!(
                        near_edge,
                        "disagreement away from an edge: o {o:?} d {d:?} t {w}"
                    );
                }
            }
        }
        assert!(
            hits > 200 && misses > 200,
            "weak coverage: {hits} hits, {misses} misses"
        );
    }

    #[test]
    fn rays_at_a_sphere_mesh_land_between_inscribed_and_true_radius() {
        let r = 2.0f32;
        let m = uv_sphere(r, 48, 24);
        let tris = m.triangulate();
        let mut rng = Lcg(77);
        for _ in 0..500 {
            // From far away toward a random point well inside the sphere.
            let raw = [
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
            ];
            if len3(raw) < 0.1 {
                continue;
            }
            let dir = unit3(raw);
            let o = [dir[0] * 10.0, dir[1] * 10.0, dir[2] * 10.0];
            let aim = [
                rng.range(-0.5, 0.5),
                rng.range(-0.5, 0.5),
                rng.range(-0.5, 0.5),
            ];
            let d = unit3(sub3(aim, o));
            let hit = m
                .raycast_with(&tris, ray(o, d), RayCastOptions::default())
                .expect("aimed inside");
            let p = hit.point;
            // The hit lies on the faceted surface: within the sphere and not far inside it.
            assert!(
                len3(p) <= r + 1e-3 && len3(p) >= r * 0.99,
                "radius {}",
                len3(p)
            );
        }
    }
}
