// benches/mesh-vs-crates/src/lib.rs
// ============================================================================
// NOTICE: Full documentation, design decisions, and results for this file
// live in docs/mid-geom.md, section "benches/mesh-vs-crates/src/lib.rs"
// ============================================================================
//! Shared inputs and runners for the `vs_crates` bench, which times mid-geom's mesh code against
//! other Rust crates that do the same job.
//!
//! The bench and the tests in this file call the SAME runner functions, so the code that is timed
//! is the code that is checked: a runner that returns a wrong answer fails a test here, and the
//! bench re-checks the answers once at setup before it times anything.
//!
//! What is compared, and with what:
//!
//! | Job | mid-geom | Reference crates |
//! |---|---|---|
//! | Polygon triangulation (ear clipping) | [`mid_geom::d3::mesh::triangulate_polygon`] | `earcutr` 0.5, `earcut` 0.4 |
//! | Ray against a triangle mesh | [`mid_geom::Mesh::raycast_with`] (brute force) | `parry3d` 0.31 `TriMesh` (BVH) |
//! | Ray against one triangle | [`mid_geom::d3::mesh::ray_triangle`] | `parry3d` `Triangle` |
//!
//! The ray-vs-mesh pair is not a like-for-like algorithm: mid-geom tests every triangle, `parry3d`
//! walks a bounding-volume hierarchy it builds up front. That is the point of the comparison; the
//! build cost is timed too, so the break-even is visible.

use mid_geom::d3::mesh::{primitives, ray_triangle};
use mid_geom::{Mesh, Ray3, RayCastOptions, Triangulation};
use mid_math::Vec3;

use parry3d::math::Vector;
use parry3d::query::{Ray as ParryRay, RayCast};
use parry3d::shape::{TriMesh, Triangle as ParryTriangle};

// ── Deterministic pseudo-random numbers (xorshift64, same as benches/geometry.rs) ──────────

/// A seeded xorshift64 generator: the same sequence every run, so a bench is repeatable and the
/// optimizer cannot fold the inputs away.
pub struct Xorshift(u64);

impl Xorshift {
    /// The generator every bench in the crate starts from.
    pub const fn new() -> Self {
        Self(0x517c_c1b7_2722_0a95)
    }

    /// The next 64 random bits.
    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// A float in `[lo, hi)`.
    #[inline(always)]
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        lo + unit * (hi - lo)
    }

    /// A unit vector, uniform enough for scattering rays (rejection sampling in a cube).
    pub fn unit_vec(&mut self) -> Vec3 {
        loop {
            let v = Vec3::new(
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
            );
            let l = v.length();
            if l > 0.1 && l <= 1.0 {
                return v / l;
            }
        }
    }
}

impl Default for Xorshift {
    fn default() -> Self {
        Self::new()
    }
}

// ── Polygons ─────────────────────────────────────────────────────────────────────────────────

/// A regular `n`-gon of radius 1 in the XY plane, counter-clockwise, `z = 0`. Convex.
pub fn convex_polygon(n: usize) -> Vec<[f32; 3]> {
    assert!(n >= 3, "a polygon needs three corners");
    (0..n)
        .map(|i| {
            let a = std::f32::consts::TAU * i as f32 / n as f32;
            [a.cos(), a.sin(), 0.0]
        })
        .collect()
}

/// A star-shaped (concave) `n`-gon in the XY plane, counter-clockwise, `z = 0`: the corners go
/// round the origin in angle order with radii that alternate between an outer band
/// (0.85 to 1.0) and an inner band (0.3 to 0.5), so it is always a simple polygon and about half
/// its corners are reflex.
pub fn star_polygon(n: usize) -> Vec<[f32; 3]> {
    assert!(n >= 4, "a star needs four corners");
    let mut rng = Xorshift::new();
    (0..n)
        .map(|i| {
            let a = std::f32::consts::TAU * i as f32 / n as f32;
            let r = if i % 2 == 0 {
                rng.range(0.85, 1.0)
            } else {
                rng.range(0.3, 0.5)
            };
            [r * a.cos(), r * a.sin(), 0.0]
        })
        .collect()
}

/// The polygon's corners as flat `x y` pairs, the layout `earcutr` takes.
pub fn flat_xy(poly: &[[f32; 3]]) -> Vec<f32> {
    poly.iter().flat_map(|p| [p[0], p[1]]).collect()
}

/// The polygon's corners as `[x, y]` pairs, the layout `earcut` takes.
pub fn pairs_xy(poly: &[[f32; 3]]) -> Vec<[f32; 2]> {
    poly.iter().map(|p| [p[0], p[1]]).collect()
}

/// The polygon's signed area (shoelace formula, in `f64`): positive when counter-clockwise.
pub fn polygon_area(poly: &[[f32; 3]]) -> f64 {
    let n = poly.len();
    let mut sum = 0.0f64;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        sum += a[0] as f64 * b[1] as f64 - b[0] as f64 * a[1] as f64;
    }
    sum * 0.5
}

/// What a triangulation of a polygon is checked on: how many triangles, the sum of their signed
/// areas, and whether every triangle has the same winding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriangulationCheck {
    /// Number of triangles.
    pub triangles: usize,
    /// Sum of the triangles' signed areas.
    pub area: f64,
    /// Every triangle wound the same way.
    pub same_winding: bool,
    /// Every index points at a corner of the polygon.
    pub indices_valid: bool,
}

/// Measures a triangulation given as `[a, b, c]` corner indices into `poly`.
pub fn check_triangulation(
    poly: &[[f32; 3]],
    tris: impl Iterator<Item = [usize; 3]>,
) -> TriangulationCheck {
    let mut check = TriangulationCheck {
        triangles: 0,
        area: 0.0,
        same_winding: true,
        indices_valid: true,
    };
    let mut sign = 0.0f64;
    for t in tris {
        check.triangles += 1;
        if t.iter().any(|&i| i >= poly.len()) {
            check.indices_valid = false;
            continue;
        }
        let tri = [poly[t[0]], poly[t[1]], poly[t[2]]];
        let a = polygon_area(&tri);
        check.area += a;
        if a != 0.0 {
            if sign == 0.0 {
                sign = a.signum();
            } else if a.signum() != sign {
                check.same_winding = false;
            }
        }
    }
    check
}

/// mid-geom: ear clipping in `f64` over a polygon in 3D; returns triangles of corner indices.
pub fn tri_mid_geom(poly: &[[f32; 3]]) -> Vec<[u32; 3]> {
    mid_geom::d3::mesh::triangulate_polygon(poly)
}

/// `earcutr`: takes flat `x y` pairs and hole offsets; returns a flat index list.
pub fn tri_earcutr(flat_xy: &[f32]) -> Vec<usize> {
    earcutr::earcut(flat_xy, &[], 2).expect("earcutr accepts a simple polygon")
}

/// `earcut`: the triangulator keeps its working memory between calls, as the crate intends, so
/// the runner owns the [`earcut::Earcut`] and the output list and reuses both.
pub struct EarcutReuse {
    earcut: earcut::Earcut<f32>,
    out: Vec<u32>,
}

impl EarcutReuse {
    /// A runner with empty buffers; they grow on first use and are kept.
    pub fn new() -> Self {
        Self {
            earcut: earcut::Earcut::new(),
            out: Vec::new(),
        }
    }

    /// Triangulates `xy` (no holes) and returns the flat index list, valid until the next call.
    pub fn run(&mut self, xy: &[[f32; 2]]) -> &[u32] {
        self.earcut.earcut_slice(xy, &[] as &[u32], &mut self.out);
        &self.out
    }
}

impl Default for EarcutReuse {
    fn default() -> Self {
        Self::new()
    }
}

/// An index type the triangulators return: `u32` (mid-geom, `earcut`) or `usize` (`earcutr`).
pub trait AsIndex: Copy {
    /// The index as a `usize`.
    fn idx(self) -> usize;
}

impl AsIndex for u32 {
    fn idx(self) -> usize {
        self as usize
    }
}

impl AsIndex for usize {
    fn idx(self) -> usize {
        self
    }
}

/// Splits a flat index list into triangles.
pub fn chunk3<T: AsIndex>(flat: &[T]) -> impl Iterator<Item = [usize; 3]> + '_ {
    flat.chunks_exact(3)
        .map(|c| [c[0].idx(), c[1].idx(), c[2].idx()])
}

/// `count` small convex polygons (hexagons) with slightly different sizes, for the "many small
/// polygons" case where per-call cost matters more than the algorithm.
pub fn hexagons(count: usize) -> Vec<Vec<[f32; 3]>> {
    let mut rng = Xorshift::new();
    (0..count)
        .map(|_| {
            let r = rng.range(0.5, 2.0);
            convex_polygon(6)
                .into_iter()
                .map(|p| [p[0] * r, p[1] * r, 0.0])
                .collect()
        })
        .collect()
}

// ── Triangle meshes ──────────────────────────────────────────────────────────────────────────

/// One mesh in both libraries' forms, built from the same vertices and the same triangles.
pub struct MeshPair {
    /// Triangles in the mesh (for naming bench cases).
    pub tris: usize,
    /// mid-geom's mesh.
    pub mesh: Mesh,
    /// mid-geom's triangulation of it, made once, as a ray caster reuses it.
    pub triangulation: Triangulation,
    /// `parry3d`'s triangle mesh, with its BVH built.
    pub parry: TriMesh,
}

/// The corners of mid-geom's triangulation as `[a, b, c]` vertex indices.
pub fn mesh_triangles(mesh: &Mesh, tris: &Triangulation) -> Vec<[u32; 3]> {
    tris.vert_indices(mesh)
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect()
}

/// The mesh's vertices as `parry3d` vectors.
pub fn mesh_vertices(mesh: &Mesh) -> Vec<Vector> {
    mesh.positions()
        .iter()
        .map(|p| Vector::new(p[0], p[1], p[2]))
        .collect()
}

/// A unit UV sphere in both forms.
pub fn sphere_pair(segments: u32, rings: u32) -> MeshPair {
    let mesh = primitives::uv_sphere(1.0, segments, rings);
    let triangulation = mesh.triangulate();
    let parry = TriMesh::new(mesh_vertices(&mesh), mesh_triangles(&mesh, &triangulation))
        .expect("a UV sphere is a valid triangle mesh");
    MeshPair {
        tris: triangulation.len(),
        mesh,
        triangulation,
        parry,
    }
}

/// A ray in both libraries' types.
#[derive(Clone, Copy)]
pub struct RayPair {
    /// For mid-geom.
    pub mid: Ray3,
    /// For `parry3d`.
    pub parry: ParryRay,
}

impl RayPair {
    /// A ray from `origin` toward `target` (the direction is normalised once, here, so both
    /// libraries get the very same unit vector).
    pub fn new(origin: Vec3, target: Vec3) -> Self {
        let mid = Ray3::new(origin, target - origin).expect("origin and target differ");
        let d = mid.direction;
        Self {
            mid,
            parry: ParryRay::new(
                Vector::new(origin.x, origin.y, origin.z),
                Vector::new(d.x, d.y, d.z),
            ),
        }
    }
}

/// How many rays a ray set holds.
pub const RAYS: usize = 256;

/// Rays from a distance of 6 that all hit a unit sphere at the origin: each is aimed at a random
/// point inside 0.6 of the centre.
pub fn hit_rays() -> Vec<RayPair> {
    let mut rng = Xorshift::new();
    (0..RAYS)
        .map(|_| {
            let origin = rng.unit_vec() * 6.0;
            let target = rng.unit_vec() * rng.range(0.0, 0.6);
            RayPair::new(origin, target)
        })
        .collect()
}

/// Rays from a distance of 6 that all point away from a unit sphere at the origin, so they miss
/// it, and miss its bounding box too.
pub fn miss_rays() -> Vec<RayPair> {
    let mut rng = Xorshift::new();
    // A different stream from `hit_rays`, so the two sets are not mirror images.
    rng.next_u64();
    (0..RAYS)
        .map(|_| {
            let origin = rng.unit_vec() * 6.0;
            let target = origin + origin.normalize() * rng.range(1.0, 4.0);
            RayPair::new(origin, target)
        })
        .collect()
}

/// mid-geom's answer for one ray: the distance of the nearest hit.
#[inline]
pub fn cast_mid(pair: &MeshPair, ray: &RayPair) -> Option<f32> {
    pair.mesh
        .raycast_with(&pair.triangulation, ray.mid, RayCastOptions::default())
        .map(|h| h.t)
}

/// `parry3d`'s answer for one ray: the distance of the nearest hit.
#[inline]
pub fn cast_parry(pair: &MeshPair, ray: &RayPair) -> Option<f32> {
    pair.parry.cast_local_ray(&ray.parry, f32::MAX, true)
}

/// A random triangle with a ray aimed at its interior or just beside it.
#[derive(Clone, Copy)]
pub struct TriRay {
    /// Corners for mid-geom.
    pub abc: [Vec3; 3],
    /// The same triangle for `parry3d`.
    pub parry_tri: ParryTriangle,
    /// The ray, in both forms.
    pub ray: RayPair,
}

/// `RAYS` random triangles, each with a ray from 3 units away aimed at a random point of the
/// triangle, moved sideways by up to 0.5, so some rays hit and some pass beside it (the test
/// below pins how many).
pub fn tri_rays() -> Vec<TriRay> {
    let mut rng = Xorshift::new();
    (0..RAYS)
        .map(|_| {
            let c = Vec3::new(
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
            );
            let corner = |rng: &mut Xorshift| {
                c + Vec3::new(
                    rng.range(-1.0, 1.0),
                    rng.range(-1.0, 1.0),
                    rng.range(-1.0, 1.0),
                )
            };
            let (a, b, cc) = (corner(&mut rng), corner(&mut rng), corner(&mut rng));
            // A random point of the triangle (folded barycentric coordinates).
            let (mut u, mut v) = (rng.range(0.0, 1.0), rng.range(0.0, 1.0));
            if u + v > 1.0 {
                u = 1.0 - u;
                v = 1.0 - v;
            }
            let p = a + (b - a) * u + (cc - a) * v;
            let origin = p + rng.unit_vec() * 3.0;
            let target = p + rng.unit_vec() * rng.range(0.0, 0.5);
            let vec = |p: Vec3| Vector::new(p.x, p.y, p.z);
            TriRay {
                abc: [a, b, cc],
                parry_tri: ParryTriangle::new(vec(a), vec(b), vec(cc)),
                ray: RayPair::new(origin, target),
            }
        })
        .collect()
}

/// mid-geom's answer for one triangle: the hit distance.
#[inline]
pub fn tri_mid(t: &TriRay) -> Option<f32> {
    ray_triangle(
        t.ray.mid.origin,
        t.ray.mid.direction,
        t.abc[0],
        t.abc[1],
        t.abc[2],
        false,
    )
    .map(|h| h.0)
}

/// `parry3d`'s answer for one triangle: the hit distance.
#[inline]
pub fn tri_parry(t: &TriRay) -> Option<f32> {
    t.parry_tri.cast_local_ray(&t.ray.parry, f32::MAX, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n/2 * sin(2π/n)`: the area of a regular `n`-gon of radius 1.
    fn regular_area(n: usize) -> f64 {
        0.5 * n as f64 * (std::f64::consts::TAU / n as f64).sin()
    }

    #[test]
    fn the_generators_are_deterministic_and_the_right_shape() {
        assert_eq!(convex_polygon(16), convex_polygon(16));
        assert_eq!(star_polygon(64), star_polygon(64));
        assert_eq!(hit_rays().len(), RAYS);
        for n in [3usize, 6, 16, 64, 1024] {
            let p = convex_polygon(n);
            assert_eq!(p.len(), n);
            assert!((polygon_area(&p) - regular_area(n)).abs() < 1e-3, "n = {n}");
        }
        // A star is counter-clockwise and smaller than the circle that holds it.
        for n in [4usize, 16, 64, 1024] {
            let a = polygon_area(&star_polygon(n));
            assert!(a > 0.0 && a < std::f64::consts::PI, "n = {n}, area {a}");
        }
        // The points really alternate: half are inside radius 0.5.
        let inner = star_polygon(64)
            .iter()
            .filter(|p| (p[0] * p[0] + p[1] * p[1]).sqrt() < 0.5)
            .count();
        assert_eq!(inner, 32);
    }

    #[test]
    fn chunk3_keeps_the_order_and_drops_a_partial_tail() {
        let got: Vec<[usize; 3]> = chunk3(&[1u32, 2, 3, 4, 5, 6, 7]).collect();
        assert_eq!(got, vec![[1, 2, 3], [4, 5, 6]]);
        let got: Vec<[usize; 3]> = chunk3(&[9usize, 8, 7]).collect();
        assert_eq!(got, vec![[9, 8, 7]]);
    }

    #[test]
    fn check_triangulation_catches_the_mistakes_it_is_for() {
        let square = convex_polygon(4);
        let good = [[0usize, 1, 2], [0, 2, 3]];
        let c = check_triangulation(&square, good.iter().copied());
        assert_eq!(c.triangles, 2);
        assert!((c.area - polygon_area(&square)).abs() < 1e-6);
        assert!(c.same_winding && c.indices_valid);
        // One triangle flipped.
        let flipped = [[0usize, 1, 2], [0, 3, 2]];
        assert!(!check_triangulation(&square, flipped.iter().copied()).same_winding);
        // An index off the end, by a lot and by one.
        let bad = [[0usize, 1, 9]];
        assert!(!check_triangulation(&square, bad.iter().copied()).indices_valid);
        let one_past = [[0usize, 1, 4]];
        assert!(!check_triangulation(&square, one_past.iter().copied()).indices_valid);
        let last = [[0usize, 1, 3]];
        assert!(check_triangulation(&square, last.iter().copied()).indices_valid);
        // A missing triangle shows in the area.
        let short = check_triangulation(&square, [[0usize, 1, 2]].iter().copied());
        assert!((short.area - polygon_area(&square)).abs() > 0.1);
    }

    /// Runs one polygon through all three triangulators and checks each result on its own terms.
    fn assert_all_triangulate(poly: &[[f32; 3]]) {
        let n = poly.len();
        let want = polygon_area(poly);
        let tol = 1e-3 * want.abs().max(1.0);
        // The winding all three must produce is the polygon's own.
        let mut reuse = EarcutReuse::new();
        let xy = pairs_xy(poly);

        let mid = tri_mid_geom(poly);
        let c = check_triangulation(
            poly,
            mid.iter()
                .map(|t| [t[0] as usize, t[1] as usize, t[2] as usize]),
        );
        assert_eq!(c.triangles, n - 2, "mid-geom triangle count, n = {n}");
        assert!(c.indices_valid, "mid-geom indices, n = {n}");
        assert!(
            (c.area - want).abs() < tol,
            "mid-geom area {} vs {want}, n = {n}",
            c.area
        );
        assert!(c.same_winding, "mid-geom winding, n = {n}");

        let r = tri_earcutr(&flat_xy(poly));
        let c = check_triangulation(poly, chunk3(&r));
        assert_eq!(c.triangles, n - 2, "earcutr triangle count, n = {n}");
        assert!(c.indices_valid, "earcutr indices, n = {n}");
        assert!(
            (c.area.abs() - want.abs()).abs() < tol,
            "earcutr area {} vs {want}, n = {n}",
            c.area
        );
        assert!(c.same_winding, "earcutr winding, n = {n}");

        let e = reuse.run(&xy).to_vec();
        let c = check_triangulation(poly, chunk3(&e));
        assert_eq!(c.triangles, n - 2, "earcut triangle count, n = {n}");
        assert!(c.indices_valid, "earcut indices, n = {n}");
        assert!(
            (c.area.abs() - want.abs()).abs() < tol,
            "earcut area {} vs {want}, n = {n}",
            c.area
        );
        assert!(c.same_winding, "earcut winding, n = {n}");

        // The reused runner gives the same answer the second time.
        assert_eq!(
            reuse.run(&xy),
            &e[..],
            "earcut must not depend on what it ran before"
        );
    }

    #[test]
    fn all_three_triangulate_convex_polygons_correctly() {
        for n in [3usize, 4, 16, 64, 256, 1024] {
            assert_all_triangulate(&convex_polygon(n));
        }
    }

    #[test]
    fn all_three_triangulate_stars_correctly() {
        for n in [4usize, 16, 64, 256, 1024] {
            assert_all_triangulate(&star_polygon(n));
        }
    }

    #[test]
    fn all_three_triangulate_the_hexagons() {
        let hexes = hexagons(50);
        assert_eq!(hexes.len(), 50);
        for h in &hexes {
            assert_all_triangulate(h);
        }
    }

    #[test]
    fn the_two_ray_casters_agree_on_a_sphere() {
        for (segments, rings) in [(16u32, 8u32), (64, 32)] {
            let pair = sphere_pair(segments, rings);
            assert!(pair.tris > 100);
            for (name, set) in [("hit", hit_rays()), ("miss", miss_rays())] {
                let mut hits = 0;
                for (k, ray) in set.iter().enumerate() {
                    let m = cast_mid(&pair, ray);
                    let p = cast_parry(&pair, ray);
                    assert_eq!(
                        m.is_some(),
                        p.is_some(),
                        "{name} ray {k}: hit/miss differs ({m:?} vs {p:?})"
                    );
                    if let (Some(a), Some(b)) = (m, p) {
                        hits += 1;
                        assert!((a - b).abs() < 1e-3, "{name} ray {k}: t {a} vs {b}");
                    }
                }
                match name {
                    "hit" => assert_eq!(hits, RAYS, "every `hit` ray hits"),
                    _ => assert_eq!(hits, 0, "every `miss` ray misses"),
                }
            }
        }
    }

    #[test]
    fn the_two_triangle_casters_agree() {
        let set = tri_rays();
        let mut hits = 0;
        for (k, t) in set.iter().enumerate() {
            let m = tri_mid(t);
            let p = tri_parry(t);
            assert_eq!(
                m.is_some(),
                p.is_some(),
                "triangle {k}: hit/miss differs ({m:?} vs {p:?})"
            );
            if let (Some(a), Some(b)) = (m, p) {
                hits += 1;
                assert!((a - b).abs() < 1e-3, "triangle {k}: t {a} vs {b}");
            }
        }
        // A set where nothing or everything hits would make the micro-bench meaningless: both
        // outcomes need to be common.
        assert!(
            hits > RAYS / 4 && hits < RAYS - RAYS / 4,
            "a real mix of hits and misses, got {hits}"
        );
    }

    #[test]
    fn mesh_pair_holds_the_same_triangles_in_both_forms() {
        let pair = sphere_pair(16, 8);
        assert_eq!(pair.parry.indices().len(), pair.tris);
        assert_eq!(pair.parry.vertices().len(), pair.mesh.vert_count());
    }
}
