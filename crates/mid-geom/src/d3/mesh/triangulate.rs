// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "d3/mesh/triangulate.rs"
// ============================================================================
//! Splitting polygon faces into triangles (ear clipping).
//!
//! Written from the idea of ear clipping: find a convex corner whose triangle contains no
//! other vertex, cut it off, repeat. The polygon is flattened onto the plane it lies in by
//! dropping the axis its Newell normal points along most.

use super::mesh::Mesh;

/// The triangles of a mesh, as corner indices.
///
/// Triangle `t` has corners `corners[t]` (indices into `corner_verts`, `corner_edges` and any
/// corner-domain attribute) and came from face `faces[t]`. Winding follows the face.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Triangulation {
    /// Per triangle, its three corner indices.
    pub corners: Vec<[u32; 3]>,
    /// Per triangle, the face it came from.
    pub faces: Vec<u32>,
}

impl Triangulation {
    /// Number of triangles.
    pub fn len(&self) -> usize {
        self.corners.len()
    }

    /// True when there are no triangles.
    pub fn is_empty(&self) -> bool {
        self.corners.is_empty()
    }

    /// The triangle's three vertex indices.
    pub fn tri_verts(&self, mesh: &Mesh, tri: usize) -> [u32; 3] {
        let c = self.corners[tri];
        let cv = mesh.corner_verts();
        [cv[c[0] as usize], cv[c[1] as usize], cv[c[2] as usize]]
    }

    /// All triangles as a flat vertex index list (three per triangle).
    pub fn vert_indices(&self, mesh: &Mesh) -> Vec<u32> {
        let cv = mesh.corner_verts();
        let mut out = Vec::with_capacity(self.corners.len() * 3);
        for c in &self.corners {
            out.push(cv[c[0] as usize]);
            out.push(cv[c[1] as usize]);
            out.push(cv[c[2] as usize]);
        }
        out
    }
}

impl Mesh {
    /// Splits every face into triangles. Triangle faces pass through unchanged.
    ///
    /// Concave faces are handled; faces that overlap themselves get a best-effort result
    /// (the loop always ends and every corner is used at most once per triangle, but the
    /// triangles may overlap).
    pub fn triangulate(&self) -> Triangulation {
        let mut out = Triangulation::default();
        let positions = self.positions();
        let mut scratch: Vec<[f32; 3]> = Vec::new();
        for f in 0..self.face_count() {
            let r = self.face_corners(f);
            let base = r.start as u32;
            let n = r.len();
            if n == 3 {
                out.corners.push([base, base + 1, base + 2]);
                out.faces.push(f as u32);
                continue;
            }
            scratch.clear();
            scratch.extend(self.face_verts(f).iter().map(|&v| positions[v as usize]));
            for t in triangulate_polygon(&scratch) {
                out.corners.push([base + t[0], base + t[1], base + t[2]]);
                out.faces.push(f as u32);
            }
        }
        out
    }
}

/// Newell's normal of a polygon (not normalised; its length is twice the area).
pub(crate) fn newell(n: usize, get: impl Fn(usize) -> [f32; 3]) -> [f64; 3] {
    let mut s = [0.0f64; 3];
    for i in 0..n {
        let a = get(i);
        let b = get((i + 1) % n);
        let (ax, ay, az) = (a[0] as f64, a[1] as f64, a[2] as f64);
        let (bx, by, bz) = (b[0] as f64, b[1] as f64, b[2] as f64);
        s[0] += (ay - by) * (az + bz);
        s[1] += (az - bz) * (ax + bx);
        s[2] += (ax - bx) * (ay + by);
    }
    s
}

/// Triangulates one planar polygon given by its points in order.
///
/// Returns triangles as indices into `points`, wound the same way as the polygon. A polygon
/// with fewer than 3 points gives nothing; a triangle gives itself. Vertices that sit exactly
/// on a straight run may be dropped, so a polygon with collinear points can give fewer than
/// `n - 2` triangles. If the polygon has no area at all it is cut as a fan.
pub fn triangulate_polygon(points: &[[f32; 3]]) -> Vec<[u32; 3]> {
    let n = points.len();
    let mut out = Vec::with_capacity(n.saturating_sub(2));
    if n < 3 {
        return out;
    }
    if n == 3 {
        out.push([0, 1, 2]);
        return out;
    }

    // Flatten onto the plane by dropping the axis the normal points along most. The cyclic
    // axis order keeps the winding.
    let normal = newell(n, |i| points[i]);
    let mag2 = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
    if !mag2.is_finite() || mag2 <= 0.0 {
        fan(n, &mut out);
        return out;
    }
    let (ax, ay, az) = (normal[0].abs(), normal[1].abs(), normal[2].abs());
    let dom = if ax >= ay && ax >= az {
        0
    } else if ay >= az {
        1
    } else {
        2
    };
    let p2: Vec<[f64; 2]> = points
        .iter()
        .map(|p| {
            let (x, y, z) = (p[0] as f64, p[1] as f64, p[2] as f64);
            match dom {
                0 => [y, z],
                1 => [z, x],
                _ => [x, y],
            }
        })
        .collect();

    let mut area2 = 0.0f64;
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for i in 0..n {
        let (a, b) = (p2[i], p2[(i + 1) % n]);
        area2 += a[0] * b[1] - b[0] * a[1];
        for k in 0..2 {
            lo[k] = lo[k].min(a[k]);
            hi[k] = hi[k].max(a[k]);
        }
    }
    if !area2.is_finite() || area2 == 0.0 {
        fan(n, &mut out);
        return out;
    }
    let orient = if area2 > 0.0 { 1.0 } else { -1.0 };
    let extent = (hi[0] - lo[0]).max(hi[1] - lo[1]);
    // Cross products closer to zero than this count as a straight run.
    let eps = 1e-10 * extent * extent;

    let turn = |a: usize, b: usize, c: usize| -> f64 {
        let (pa, pb, pc) = (p2[a], p2[b], p2[c]);
        orient * ((pb[0] - pa[0]) * (pc[1] - pb[1]) - (pb[1] - pa[1]) * (pc[0] - pb[0]))
    };
    let inside = |a: usize, b: usize, c: usize, q: usize| -> bool {
        let (pa, pb, pc, pq) = (p2[a], p2[b], p2[c], p2[q]);
        if pq == pa || pq == pb || pq == pc {
            return false; // a duplicate of a corner is not "inside"
        }
        let side = |s: [f64; 2], e: [f64; 2]| {
            orient * ((e[0] - s[0]) * (pq[1] - s[1]) - (e[1] - s[1]) * (pq[0] - s[0]))
        };
        side(pa, pb) >= 0.0 && side(pb, pc) >= 0.0 && side(pc, pa) >= 0.0
    };

    let mut prev: Vec<usize> = (0..n).map(|i| (i + n - 1) % n).collect();
    let mut next: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();
    let mut alive = vec![true; n];
    // Not strictly convex (reflex or straight): these are the only vertices that can sit
    // inside an ear.
    let mut reflex: Vec<bool> = (0..n).map(|i| turn(prev[i], i, next[i]) <= eps).collect();

    let mut remaining = n;
    let mut cur = 0usize;
    let mut since_clip = 0usize;
    while remaining > 3 {
        let (p, nx) = (prev[cur], next[cur]);
        let convex = turn(p, cur, nx) > eps;
        let ear = convex
            && !(0..n).any(|q| {
                alive[q] && reflex[q] && q != p && q != cur && q != nx && inside(p, cur, nx, q)
            });
        if ear {
            out.push([p as u32, cur as u32, nx as u32]);
            remove(cur, &mut prev, &mut next, &mut alive);
            reflex[p] = turn(prev[p], p, next[p]) <= eps;
            reflex[nx] = turn(prev[nx], nx, next[nx]) <= eps;
            remaining -= 1;
            since_clip = 0;
            cur = nx;
            continue;
        }
        since_clip += 1;
        cur = nx;
        if since_clip < remaining {
            continue;
        }
        // A whole lap found no ear. First drop a straight-run vertex (no triangle: it would
        // have no area); failing that the polygon overlaps itself, so cut an ear anyway.
        let mut v = cur;
        let mut straight = None;
        for _ in 0..remaining {
            if turn(prev[v], v, next[v]).abs() <= eps {
                straight = Some(v);
                break;
            }
            v = next[v];
        }
        let target = straight.unwrap_or(cur);
        let (p, nx) = (prev[target], next[target]);
        if straight.is_none() {
            out.push([p as u32, target as u32, nx as u32]);
        }
        remove(target, &mut prev, &mut next, &mut alive);
        reflex[p] = turn(prev[p], p, next[p]) <= eps;
        reflex[nx] = turn(prev[nx], nx, next[nx]) <= eps;
        remaining -= 1;
        since_clip = 0;
        cur = nx;
    }
    // The last triangle, unless it has no area.
    if turn(prev[cur], cur, next[cur]).abs() > eps {
        out.push([prev[cur] as u32, cur as u32, next[cur] as u32]);
    }
    out
}

fn remove(v: usize, prev: &mut [usize], next: &mut [usize], alive: &mut [bool]) {
    let (p, n) = (prev[v], next[v]);
    next[p] = n;
    prev[n] = p;
    alive[v] = false;
}

fn fan(n: usize, out: &mut Vec<[u32; 3]>) {
    for i in 1..n as u32 - 1 {
        out.push([0, i, i + 1]);
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use super::*;

    /// Sum of the 3D areas of the triangles of a polygon.
    fn area_of(points: &[[f32; 3]], tris: &[[u32; 3]]) -> f32 {
        tris.iter()
            .map(|t| {
                tri_area(
                    points[t[0] as usize],
                    points[t[1] as usize],
                    points[t[2] as usize],
                )
            })
            .sum()
    }

    /// The polygon's own area from Newell's normal.
    fn polygon_area(points: &[[f32; 3]]) -> f32 {
        let n = newell(points.len(), |i| points[i]);
        0.5 * ((n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt() as f32)
    }

    fn unit_normal(points: &[[f32; 3]]) -> [f32; 3] {
        let n = newell(points.len(), |i| points[i]);
        unit3([n[0] as f32, n[1] as f32, n[2] as f32])
    }

    /// Every triangle must face the way the polygon does.
    fn all_aligned(points: &[[f32; 3]], tris: &[[u32; 3]]) -> bool {
        let pn = unit_normal(points);
        tris.iter().all(|t| {
            let (a, b, c) = (
                points[t[0] as usize],
                points[t[1] as usize],
                points[t[2] as usize],
            );
            dot3(cross3(sub3(b, a), sub3(c, a)), pn) > 0.0
        })
    }

    #[test]
    fn fewer_than_three_points_give_nothing_and_a_triangle_gives_itself() {
        assert!(triangulate_polygon(&[]).is_empty());
        assert!(triangulate_polygon(&[[0.0; 3], [1.0, 0.0, 0.0]]).is_empty());
        assert_eq!(
            triangulate_polygon(&[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            vec![[0, 1, 2]]
        );
    }

    #[test]
    fn convex_quad_is_two_triangles_covering_its_area() {
        let q = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let t = triangulate_polygon(&q);
        assert_eq!(t.len(), 2);
        assert!((area_of(&q, &t) - 2.0).abs() < 1e-6);
        assert!(all_aligned(&q, &t));
    }

    #[test]
    fn l_shape_is_four_triangles_and_none_cross_the_notch() {
        // An L with its notch at the top right.
        let l = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
        ];
        let t = triangulate_polygon(&l);
        assert_eq!(t.len(), 4);
        assert!((area_of(&l, &t) - 3.0).abs() < 1e-6);
        assert!(all_aligned(&l, &t));
        // No triangle may contain the notch's far corner region (1.5, 1.5).
        for tri in &t {
            let (a, b, c) = (l[tri[0] as usize], l[tri[1] as usize], l[tri[2] as usize]);
            let q = [1.5, 1.5, 0.0];
            let s = |p: [f32; 3], r: [f32; 3]| {
                (r[0] - p[0]) * (q[1] - p[1]) - (r[1] - p[1]) * (q[0] - p[0])
            };
            let inside = s(a, b) >= 0.0 && s(b, c) >= 0.0 && s(c, a) >= 0.0;
            assert!(!inside, "triangle {tri:?} covers the notch");
        }
    }

    #[test]
    fn arrowhead_with_a_reflex_vertex_is_cut_correctly() {
        // A dart: (0,0) (3,0) (1,1) (0,3), reflex at (1, 1).
        let d = [
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 3.0, 0.0],
        ];
        let t = triangulate_polygon(&d);
        assert_eq!(t.len(), 2);
        assert!((area_of(&d, &t) - polygon_area(&d)).abs() < 1e-5);
        assert!(all_aligned(&d, &t));
    }

    #[test]
    fn clockwise_polygons_keep_their_winding() {
        let ccw = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
        ];
        let cw: Vec<[f32; 3]> = ccw.iter().rev().copied().collect();
        let t = triangulate_polygon(&cw);
        assert_eq!(t.len(), 4);
        assert!((area_of(&cw, &t) - 3.0).abs() < 1e-6);
        // Aligned with the clockwise polygon's own (downward) normal.
        assert!(all_aligned(&cw, &t));
        assert!(unit_normal(&cw)[2] < 0.0);
    }

    #[test]
    fn polygons_in_every_dominant_plane_work() {
        let base = [
            [0.0f32, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            [0.0, 2.0],
        ];
        for dom in 0..3 {
            for flip in [1.0f32, -1.0] {
                let pts: Vec<[f32; 3]> = base
                    .iter()
                    .map(|p| {
                        let (u, v) = (p[0], p[1] * flip);
                        match dom {
                            0 => [5.0, u, v],
                            1 => [v, 5.0, u],
                            _ => [u, v, 5.0],
                        }
                    })
                    .collect();
                let t = triangulate_polygon(&pts);
                assert_eq!(t.len(), 4, "dom {dom} flip {flip}");
                assert!((area_of(&pts, &t) - 3.0).abs() < 1e-5);
                assert!(all_aligned(&pts, &t), "dom {dom} flip {flip}");
            }
        }
    }

    #[test]
    fn a_vertex_on_a_straight_run_still_covers_the_area() {
        // Square with a midpoint on the bottom edge.
        let s = [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let t = triangulate_polygon(&s);
        assert!((area_of(&s, &t) - 1.0).abs() < 1e-6);
        assert!(all_aligned(&s, &t));
        assert!(t.len() >= 2 && t.len() <= 3);
    }

    #[test]
    fn degenerate_polygons_terminate() {
        // All on one line: no area, so a fan.
        let line = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ];
        assert_eq!(triangulate_polygon(&line), vec![[0, 1, 2], [0, 2, 3]]);
        // All the same point.
        let same = [[1.0, 1.0, 1.0]; 5];
        assert_eq!(triangulate_polygon(&same).len(), 3);
        // A bow-tie (self-crossing): ends, uses valid indices, at most n - 2 triangles.
        let bow = [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let t = triangulate_polygon(&bow);
        assert!(t.len() <= 2);
        assert!(t.iter().flatten().all(|&i| (i as usize) < bow.len()));
        // Non-finite input does not hang.
        let bad = [
            [f32::NAN, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let t = triangulate_polygon(&bad);
        assert_eq!(t.len(), 2);
    }

    #[test]
    fn duplicate_positions_on_different_vertices_terminate() {
        // A square pinched so two vertices coincide (as when a hole is joined to its outer ring).
        let p = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.5, 0.0],
            [1.0, 1.5, 0.0],
            [0.0, 0.0, 0.0],
        ];
        let t = triangulate_polygon(&p);
        assert!(t.len() <= 6);
        assert!(t.iter().flatten().all(|&i| (i as usize) < p.len()));
    }

    #[test]
    fn random_convex_polygons_in_random_planes() {
        let mut rng = Lcg(0xC0FFEE);
        for _ in 0..300 {
            let n = rng.int(4, 24) as usize;
            let (u, v, _) = random_frame(&mut rng);
            let origin = [
                rng.range(-5.0, 5.0),
                rng.range(-5.0, 5.0),
                rng.range(-5.0, 5.0),
            ];
            // Sorted angles on an ellipse: convex.
            let mut angles: Vec<f32> = (0..n)
                .map(|_| rng.range(0.0, std::f32::consts::TAU))
                .collect();
            angles.sort_by(|a, b| a.partial_cmp(b).unwrap());
            angles.dedup_by(|a, b| (*a - *b).abs() < 0.05);
            if angles.len() < 4 {
                continue;
            }
            let (rx, ry) = (rng.range(0.5, 3.0), rng.range(0.5, 3.0));
            let pts: Vec<[f32; 3]> = angles
                .iter()
                .map(|&a| {
                    let (x, y) = (rx * a.cos(), ry * a.sin());
                    [
                        origin[0] + u[0] * x + v[0] * y,
                        origin[1] + u[1] * x + v[1] * y,
                        origin[2] + u[2] * x + v[2] * y,
                    ]
                })
                .collect();
            let t = triangulate_polygon(&pts);
            assert_eq!(t.len(), pts.len() - 2);
            let (a, b) = (area_of(&pts, &t), polygon_area(&pts));
            assert!((a - b).abs() <= 1e-3 * b.max(1.0), "area {a} vs {b}");
            assert!(all_aligned(&pts, &t));
        }
    }

    /// True when no two non-adjacent edges of the closed 2D polygon cross.
    fn is_simple(p: &[(f32, f32)]) -> bool {
        let n = p.len();
        let orient = |a: (f32, f32), b: (f32, f32), c: (f32, f32)| {
            (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
        };
        for i in 0..n {
            let (a, b) = (p[i], p[(i + 1) % n]);
            for j in i + 1..n {
                if j == i + 1 || (i == 0 && j == n - 1) {
                    continue; // neighbours share an endpoint
                }
                let (c, d) = (p[j], p[(j + 1) % n]);
                let (o1, o2, o3, o4) = (
                    orient(a, b, c),
                    orient(a, b, d),
                    orient(c, d, a),
                    orient(c, d, b),
                );
                if o1 * o2 < 0.0 && o3 * o4 < 0.0 {
                    return false;
                }
            }
        }
        true
    }

    #[test]
    fn random_star_polygons_cover_exactly_their_area() {
        let mut rng = Lcg(0xBADC0DE);
        let mut checked = 0;
        for _ in 0..600 {
            let n = rng.int(5, 40) as usize;
            let (u, v, _) = random_frame(&mut rng);
            let mut angles: Vec<f32> = (0..n)
                .map(|_| rng.range(0.0, std::f32::consts::TAU))
                .collect();
            angles.sort_by(|a, b| a.partial_cmp(b).unwrap());
            angles.dedup_by(|a, b| (*a - *b).abs() < 0.05);
            if angles.len() < 5 {
                continue;
            }
            // Radii vary a lot: strongly non-convex. Star-shaped about the origin (so simple)
            // only while no two neighbouring angles are a half turn or more apart.
            let mut max_gap = angles[0] + std::f32::consts::TAU - angles[angles.len() - 1];
            for w in angles.windows(2) {
                max_gap = max_gap.max(w[1] - w[0]);
            }
            if max_gap >= 2.8 {
                continue;
            }
            let xy: Vec<(f32, f32)> = angles
                .iter()
                .map(|&a| {
                    let r = rng.range(0.3, 2.0);
                    (r * a.cos(), r * a.sin())
                })
                .collect();
            assert!(is_simple(&xy), "generator produced a self-crossing polygon");
            checked += 1;
            let pts: Vec<[f32; 3]> = xy
                .iter()
                .map(|&(x, y)| {
                    [
                        u[0] * x + v[0] * y,
                        u[1] * x + v[1] * y,
                        u[2] * x + v[2] * y,
                    ]
                })
                .collect();
            let t = triangulate_polygon(&pts);
            let (a, b) = (area_of(&pts, &t), polygon_area(&pts));
            assert!(
                (a - b).abs() <= 2e-3 * b.max(1.0),
                "area {a} vs {b}, n={}",
                pts.len()
            );
            assert!(all_aligned(&pts, &t), "a triangle faces the wrong way");
            assert!(t.len() >= pts.len() - 3 && t.len() <= pts.len() - 2);
            // Every polygon vertex is used by some triangle.
            for i in 0..pts.len() as u32 {
                assert!(t.iter().any(|tri| tri.contains(&i)), "vertex {i} unused");
            }
        }
        // The generator must not have rejected nearly everything.
        assert!(checked > 150, "only {checked} polygons checked");
    }

    #[test]
    fn mesh_triangulate_maps_triangles_back_to_faces_and_corners() {
        // A triangle, a concave hexagon (L), and a quad sharing vertices 0..3 style indices.
        let positions = vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 1.0, 0.0],
            [3.0, 1.0, 0.0],
        ];
        let m = Mesh::from_faces(
            positions,
            vec![0, 3, 9, 13],
            vec![1, 6, 2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        )
        .unwrap();
        let t = m.triangulate();
        // 1 + 4 + 2 triangles.
        assert_eq!(t.len(), 7);
        assert_eq!(t.faces, vec![0, 1, 1, 1, 1, 2, 2]);
        for (tri, &face) in t.corners.iter().zip(&t.faces) {
            let r = m.face_corners(face as usize);
            for &c in tri {
                assert!(r.contains(&(c as usize)), "corner {c} outside face {face}");
            }
        }
        // The triangle face passes through unchanged.
        assert_eq!(t.corners[0], [0, 1, 2]);
        assert_eq!(t.tri_verts(&m, 0), [1, 6, 2]);
        let flat = t.vert_indices(&m);
        assert_eq!(flat.len(), 21);
        assert_eq!(&flat[0..3], &[1, 6, 2]);
        // Total area is the sum of the faces' areas: 0.5 triangle + 3 L + 1 quad.
        let area: f32 = (0..t.len())
            .map(|i| {
                let v = t.tri_verts(&m, i);
                tri_area(
                    m.positions()[v[0] as usize],
                    m.positions()[v[1] as usize],
                    m.positions()[v[2] as usize],
                )
            })
            .sum();
        assert!((area - 4.5).abs() < 1e-5, "area {area}");
    }

    #[test]
    fn empty_mesh_has_no_triangles() {
        assert!(Mesh::new().triangulate().is_empty());
    }
}
