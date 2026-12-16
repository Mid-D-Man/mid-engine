// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "d3/mesh/primitives.rs"
// ============================================================================
//! Ready-made meshes: grid, cuboid, UV sphere, cylinder and capsule.
//!
//! All are centred on the origin, Y up, faces wound counter-clockwise seen from outside, and
//! carry a corner-domain [`UV_MAP`]. Flat-shaded parts are flagged with [`SHARP_FACE`].
//! Parameters are made safe instead of rejected: sizes use their absolute value, a non-finite
//! size becomes 0, counts are raised to the smallest that makes a closed shape and capped at
//! [`MAX_COUNT`]. A zero size gives a valid mesh whose faces have no area.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use mid_math::Vec3;

use super::attribute::{AttrData, Domain, SHARP_FACE, UV_MAP};
use super::mesh::Mesh;

/// Upper limit for any segment, ring or cell count a generator accepts.
pub const MAX_COUNT: u32 = 1 << 14;

fn finite_abs(v: f32) -> f32 {
    if v.is_finite() {
        v.abs()
    } else {
        0.0
    }
}

fn count(v: u32, min: u32) -> u32 {
    v.clamp(min, MAX_COUNT)
}

/// Mesh arrays under construction.
#[derive(Default)]
struct Parts {
    positions: Vec<[f32; 3]>,
    face_offsets: Vec<u32>,
    corner_verts: Vec<u32>,
    uvs: Vec<[f32; 2]>,
    sharp: Vec<bool>,
}

impl Parts {
    fn new() -> Self {
        Parts {
            face_offsets: vec![0],
            ..Parts::default()
        }
    }

    fn vert(&mut self, p: [f32; 3]) -> u32 {
        self.positions.push(p);
        (self.positions.len() - 1) as u32
    }

    /// One face: `(vertex, uv)` per corner in winding order.
    fn face(&mut self, corners: &[(u32, [f32; 2])], sharp: bool) {
        for &(v, uv) in corners {
            self.corner_verts.push(v);
            self.uvs.push(uv);
        }
        self.face_offsets.push(self.corner_verts.len() as u32);
        self.sharp.push(sharp);
    }

    fn finish(self, with_sharp: bool) -> Mesh {
        let mut m = Mesh::from_faces(self.positions, self.face_offsets, self.corner_verts)
            .expect("primitive generators emit valid topology and finite positions");
        m.add_attribute(UV_MAP, Domain::Corner, AttrData::from_f32x2(self.uvs))
            .expect("one UV per corner");
        if with_sharp {
            m.add_attribute(SHARP_FACE, Domain::Face, AttrData::from_bool(self.sharp))
                .expect("one flag per face");
        }
        m
    }
}

/// A flat grid in the XZ plane at y = 0, facing +Y, `cells_x` by `cells_z` quads.
pub fn grid(size_x: f32, size_z: f32, cells_x: u32, cells_z: u32) -> Mesh {
    let (sx, sz) = (finite_abs(size_x), finite_abs(size_z));
    let (cx, cz) = (count(cells_x, 1), count(cells_z, 1));
    let mut p = Parts::new();
    for j in 0..=cz {
        for i in 0..=cx {
            p.vert([
                -sx * 0.5 + sx * i as f32 / cx as f32,
                0.0,
                -sz * 0.5 + sz * j as f32 / cz as f32,
            ]);
        }
    }
    let at = |i: u32, j: u32| j * (cx + 1) + i;
    let uv = |i: u32, j: u32| [i as f32 / cx as f32, j as f32 / cz as f32];
    for j in 0..cz {
        for i in 0..cx {
            p.face(
                &[
                    (at(i, j), uv(i, j)),
                    (at(i, j + 1), uv(i, j + 1)),
                    (at(i + 1, j + 1), uv(i + 1, j + 1)),
                    (at(i + 1, j), uv(i + 1, j)),
                ],
                false,
            );
        }
    }
    p.finish(false)
}

/// A single quad in the XZ plane facing +Y.
pub fn plane(size_x: f32, size_z: f32) -> Mesh {
    grid(size_x, size_z, 1, 1)
}

/// A box with 8 shared vertices and 6 flat-shaded quads; every face has the full 0..1 UV square.
pub fn cuboid(size: Vec3) -> Mesh {
    let (hx, hy, hz) = (
        finite_abs(size.x) * 0.5,
        finite_abs(size.y) * 0.5,
        finite_abs(size.z) * 0.5,
    );
    let mut p = Parts::new();
    // Vertex i: bit 0 picks +x, bit 1 +y, bit 2 +z.
    for i in 0..8u32 {
        p.vert([
            if i & 1 != 0 { hx } else { -hx },
            if i & 2 != 0 { hy } else { -hy },
            if i & 4 != 0 { hz } else { -hz },
        ]);
    }
    const FACES: [[u32; 4]; 6] = [
        [1, 3, 7, 5], // +X
        [0, 4, 6, 2], // -X
        [2, 6, 7, 3], // +Y
        [0, 1, 5, 4], // -Y
        [4, 5, 7, 6], // +Z
        [0, 2, 3, 1], // -Z
    ];
    const UVS: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    for f in FACES {
        p.face(
            &[
                (f[0], UVS[0]),
                (f[1], UVS[1]),
                (f[2], UVS[2]),
                (f[3], UVS[3]),
            ],
            true,
        );
    }
    p.finish(true)
}

/// A surface of revolution about the Y axis from a profile of `(y, radius)` points, top to bottom.
///
/// With `poles`, the first and last profile points are poles (one vertex each, a triangle fan,
/// their radius is ignored) and every other point is a ring of `segments` vertices. Without,
/// every point is a ring. A ring of radius 0 stays a ring of coincident vertices, so a zero
/// size gives a valid mesh without area. Smooth-shaded; `v` runs from 1 at the first profile
/// point to 0 at the last, `u` from 0 to 1 around the axis.
fn revolve(profile: &[(f32, f32)], segments: u32, poles: bool) -> Parts {
    let seg = segments;
    let last = profile.len() - 1;
    let is_pole = |k: usize| poles && (k == 0 || k == last);
    let mut p = Parts::new();
    // First vertex of each profile point (a pole has just one).
    let mut first = Vec::with_capacity(profile.len());
    for (k, &(y, r)) in profile.iter().enumerate() {
        first.push(p.positions.len() as u32);
        if is_pole(k) {
            p.vert([0.0, y, 0.0]);
        } else {
            for s in 0..seg {
                let a = TAU * s as f32 / seg as f32;
                p.vert([r * a.cos(), y, r * a.sin()]);
            }
        }
    }
    let v_of = |k: usize| 1.0 - k as f32 / last as f32;
    let u_of = |s: u32| s as f32 / seg as f32;
    for k in 0..last {
        let (up_pole, low_pole) = (is_pole(k), is_pole(k + 1));
        for s in 0..seg {
            let s1 = (s + 1) % seg;
            let (vu, vl) = (v_of(k), v_of(k + 1));
            let mid = (s as f32 + 0.5) / seg as f32;
            if up_pole {
                let pole = first[k];
                p.face(
                    &[
                        (pole, [mid, vu]),
                        (first[k + 1] + s1, [u_of(s + 1), vl]),
                        (first[k + 1] + s, [u_of(s), vl]),
                    ],
                    false,
                );
            } else if low_pole {
                let pole = first[k + 1];
                p.face(
                    &[
                        (first[k] + s, [u_of(s), vu]),
                        (first[k] + s1, [u_of(s + 1), vu]),
                        (pole, [mid, vl]),
                    ],
                    false,
                );
            } else {
                p.face(
                    &[
                        (first[k] + s, [u_of(s), vu]),
                        (first[k] + s1, [u_of(s + 1), vu]),
                        (first[k + 1] + s1, [u_of(s + 1), vl]),
                        (first[k + 1] + s, [u_of(s), vl]),
                    ],
                    false,
                );
            }
        }
    }
    p
}

/// A sphere of latitude rings and longitude segments (`segments` >= 3, `rings` >= 2), poles on the Y axis.
pub fn uv_sphere(radius: f32, segments: u32, rings: u32) -> Mesh {
    let r = finite_abs(radius);
    let (seg, rings) = (count(segments, 3), count(rings, 2));
    let mut profile = Vec::with_capacity(rings as usize + 1);
    profile.push((r, 0.0));
    for k in 1..rings {
        let theta = PI * k as f32 / rings as f32;
        profile.push((r * theta.cos(), r * theta.sin()));
    }
    profile.push((-r, 0.0));
    revolve(&profile, seg, true).finish(false)
}

/// A capsule: a cylinder of length `height` between two hemispheres of `radius`, with `rings`
/// latitude rings per hemisphere (>= 1). The total height is `height + 2 * radius`.
pub fn capsule(radius: f32, height: f32, segments: u32, rings: u32) -> Mesh {
    let (r, h) = (finite_abs(radius), finite_abs(height));
    let (seg, rings) = (count(segments, 3), count(rings, 1));
    let half = h * 0.5;
    let mut profile = Vec::with_capacity(2 * rings as usize + 2);
    profile.push((half + r, 0.0));
    for k in 1..=rings {
        let theta = FRAC_PI_2 * k as f32 / rings as f32;
        profile.push((half + r * theta.cos(), r * theta.sin()));
    }
    for k in 0..rings {
        let theta = FRAC_PI_2 + FRAC_PI_2 * k as f32 / rings as f32;
        profile.push((-half + r * theta.cos(), r * theta.sin()));
    }
    profile.push((-half - r, 0.0));
    revolve(&profile, seg, true).finish(false)
}

/// A cylinder along Y with smooth sides. With `caps`, each end gets its own ring of vertices and
/// one flat `segments`-gon, so the side normals do not bend toward the caps.
pub fn cylinder(radius: f32, height: f32, segments: u32, caps: bool) -> Mesh {
    let (r, h) = (finite_abs(radius), finite_abs(height));
    let seg = count(segments, 3);
    let half = h * 0.5;
    let mut p = revolve(&[(half, r), (-half, r)], seg, false);
    if caps {
        let cap_uv = |s: u32| {
            let a = TAU * s as f32 / seg as f32;
            [0.5 + 0.5 * a.cos(), 0.5 + 0.5 * a.sin()]
        };
        for (y, up) in [(half, true), (-half, false)] {
            let ring: Vec<u32> = (0..seg)
                .map(|s| {
                    let a = TAU * s as f32 / seg as f32;
                    p.vert([r * a.cos(), y, r * a.sin()])
                })
                .collect();
            // Angles grow clockwise seen from +Y, so the top reads backwards to face up.
            let order: Vec<u32> = if up {
                (0..seg).rev().collect()
            } else {
                (0..seg).collect()
            };
            let corners: Vec<(u32, [f32; 2])> = order
                .iter()
                .map(|&s| (ring[s as usize], cap_uv(s)))
                .collect();
            p.face(&corners, true);
        }
    }
    p.finish(true)
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use super::*;

    fn centroid(m: &Mesh, f: usize) -> [f32; 3] {
        let vs = m.face_verts(f);
        let mut c = [0.0f32; 3];
        for &v in vs {
            for (sum, x) in c.iter_mut().zip(m.positions()[v as usize]) {
                *sum += x;
            }
        }
        [
            c[0] / vs.len() as f32,
            c[1] / vs.len() as f32,
            c[2] / vs.len() as f32,
        ]
    }

    /// Every face normal points away from the origin (valid for shapes centred on it).
    fn faces_point_outward(m: &Mesh) -> bool {
        let n = m.face_normals();
        (0..m.face_count()).all(|f| dot3(centroid(m, f), n[f]) > 0.0)
    }

    fn euler(m: &Mesh) -> i64 {
        m.vert_count() as i64 - m.edge_count() as i64 + m.face_count() as i64
    }

    fn uvs_in_unit_square(m: &Mesh) -> bool {
        m.attribute(UV_MAP)
            .unwrap()
            .data
            .as_f32x2()
            .unwrap()
            .iter()
            .all(|uv| (0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]))
    }

    // ── grid / plane ────────────────────────────────────────────────────────

    #[test]
    fn grid_counts_normals_area_and_bounds() {
        let m = grid(4.0, 2.0, 4, 2);
        m.validate().unwrap();
        assert_eq!(
            (m.vert_count(), m.face_count(), m.corner_count()),
            (15, 8, 32)
        );
        for n in m.face_normals() {
            assert!(len3(sub3(n, [0.0, 1.0, 0.0])) < 1e-5);
        }
        assert!((m.surface_area() - 8.0).abs() < 1e-4);
        let b = m.bounds().unwrap();
        assert_eq!(b.min.to_array(), [-2.0, 0.0, -1.0]);
        assert_eq!(b.max.to_array(), [2.0, 0.0, 1.0]);
        assert!(uvs_in_unit_square(&m));
        // Open mesh: 15 verts, edges (4*3 + 5*2) + ... = Euler 1 for a disc.
        assert_eq!(euler(&m), 1);
    }

    #[test]
    fn plane_is_one_quad() {
        let m = plane(1.0, 1.0);
        assert_eq!((m.vert_count(), m.face_count()), (4, 1));
        assert_eq!(m.face_verts(0).len(), 4);
        m.validate().unwrap();
    }

    #[test]
    fn grid_uv_corners_match_vertex_positions() {
        let m = grid(2.0, 6.0, 2, 3);
        let uv = m.attribute(UV_MAP).unwrap().data.as_f32x2().unwrap();
        for (c, &v) in m.corner_verts().iter().enumerate() {
            let p = m.positions()[v as usize];
            assert!((uv[c][0] - (p[0] + 1.0) / 2.0).abs() < 1e-5);
            assert!((uv[c][1] - (p[2] + 3.0) / 6.0).abs() < 1e-5);
        }
    }

    // ── cuboid ──────────────────────────────────────────────────────────────

    #[test]
    fn cuboid_is_a_closed_flat_shaded_box() {
        let m = cuboid(Vec3::new(2.0, 4.0, 6.0));
        m.validate().unwrap();
        assert_eq!(
            (
                m.vert_count(),
                m.edge_count(),
                m.face_count(),
                m.corner_count()
            ),
            (8, 12, 6, 24)
        );
        assert_eq!(euler(&m), 2);
        let expect = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        for (n, e) in m.face_normals().iter().zip(expect) {
            assert!(len3(sub3(*n, e)) < 1e-5, "{n:?} vs {e:?}");
        }
        assert!(faces_point_outward(&m));
        assert!((m.surface_area() - 2.0 * (8.0 + 24.0 + 12.0)).abs() < 1e-3);
        assert!((m.signed_volume() - 48.0).abs() < 1e-3);
        let b = m.bounds().unwrap();
        assert_eq!(b.min.to_array(), [-1.0, -2.0, -3.0]);
        assert_eq!(b.max.to_array(), [1.0, 2.0, 3.0]);
        // All faces flat: corner normals equal face normals.
        let cn = m.corner_normals();
        let fnrm = m.face_normals();
        for (f, flat) in fnrm.iter().enumerate() {
            for c in m.face_corners(f) {
                assert_eq!(cn[c], *flat);
            }
        }
        assert!(uvs_in_unit_square(&m));
    }

    #[test]
    fn cuboid_negative_and_non_finite_sizes_stay_valid() {
        let m = cuboid(Vec3::new(-2.0, f32::NAN, f32::INFINITY));
        m.validate().unwrap();
        let b = m.bounds().unwrap();
        assert_eq!(b.min.to_array(), [-1.0, 0.0, 0.0]);
        assert_eq!(b.max.to_array(), [1.0, 0.0, 0.0]);
    }

    // ── uv sphere ───────────────────────────────────────────────────────────

    #[test]
    fn uv_sphere_counts_euler_and_orientation() {
        for (seg, rings) in [(3u32, 2u32), (8, 4), (32, 16), (7, 5)] {
            let m = uv_sphere(2.0, seg, rings);
            m.validate().unwrap();
            assert_eq!(
                m.vert_count() as u32,
                seg * (rings - 1) + 2,
                "{seg}x{rings}"
            );
            assert_eq!(m.face_count() as u32, seg * rings);
            assert_eq!(euler(&m), 2, "{seg}x{rings}");
            assert!(faces_point_outward(&m), "{seg}x{rings}");
            assert!(m.signed_volume() > 0.0);
            assert!(uvs_in_unit_square(&m));
            for p in m.positions() {
                assert!((len3(*p) - 2.0).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn uv_sphere_area_volume_and_normals_approach_the_real_sphere() {
        let r = 1.5f32;
        let m = uv_sphere(r, 64, 32);
        let vol = 4.0 / 3.0 * PI * r * r * r;
        let area = 4.0 * PI * r * r;
        assert!(
            (m.signed_volume() - vol).abs() / vol < 0.01,
            "{} vs {vol}",
            m.signed_volume()
        );
        assert!((m.surface_area() - area).abs() / area < 0.01);
        // Smooth vertex normals point away from the centre.
        let vn = m.vertex_normals();
        for (p, n) in m.positions().iter().zip(vn) {
            assert!(dot3(unit3(*p), n) > 0.99, "{p:?} {n:?}");
        }
        // Poles: first and last vertex.
        assert_eq!(m.positions()[0], [0.0, r, 0.0]);
        assert_eq!(*m.positions().last().unwrap(), [0.0, -r, 0.0]);
    }

    #[test]
    fn uv_sphere_seam_corners_reach_u_one_on_the_last_segment() {
        let m = uv_sphere(1.0, 4, 3);
        let uv = m.attribute(UV_MAP).unwrap().data.as_f32x2().unwrap();
        let max_u = uv.iter().map(|u| u[0]).fold(0.0f32, f32::max);
        assert_eq!(max_u, 1.0);
        // Poles carry v = 1 (top) and v = 0 (bottom).
        let max_v = uv.iter().map(|u| u[1]).fold(0.0f32, f32::max);
        let min_v = uv.iter().map(|u| u[1]).fold(1.0f32, f32::min);
        assert_eq!((max_v, min_v), (1.0, 0.0));
    }

    // ── cylinder ────────────────────────────────────────────────────────────

    #[test]
    fn cylinder_with_caps_has_ngon_caps_and_smooth_sides() {
        let (r, h, n) = (1.0f32, 3.0f32, 16u32);
        let m = cylinder(r, h, n, true);
        m.validate().unwrap();
        assert_eq!(m.vert_count() as u32, 4 * n);
        assert_eq!(m.face_count() as u32, n + 2);
        // The two caps are n-gons.
        assert_eq!(m.face_verts(n as usize).len() as u32, n);
        assert_eq!(m.face_verts(n as usize + 1).len() as u32, n);
        assert!(faces_point_outward(&m));
        let poly = 0.5 * n as f32 * r * r * (TAU / n as f32).sin();
        assert!(
            (m.signed_volume() - poly * h).abs() < 1e-3,
            "{} vs {}",
            m.signed_volume(),
            poly * h
        );
        let fnrm = m.face_normals();
        assert!(len3(sub3(fnrm[n as usize], [0.0, 1.0, 0.0])) < 1e-5);
        assert!(len3(sub3(fnrm[n as usize + 1], [0.0, -1.0, 0.0])) < 1e-5);
        // Side corners are horizontal (no bend toward the caps); cap corners are flat.
        let cn = m.corner_normals();
        for f in 0..n as usize {
            for c in m.face_corners(f) {
                assert!(cn[c][1].abs() < 1e-5, "side normal tilts: {:?}", cn[c]);
                assert!((len3(cn[c]) - 1.0).abs() < 1e-5);
            }
        }
        for c in m.face_corners(n as usize) {
            assert!(len3(sub3(cn[c], [0.0, 1.0, 0.0])) < 1e-5);
        }
        // Triangulating the caps gives n - 2 triangles each.
        let t = m.triangulate();
        assert_eq!(t.len() as u32, 2 * n + 2 * (n - 2));
        assert!(uvs_in_unit_square(&m));
    }

    #[test]
    fn cylinder_without_caps_is_an_open_tube() {
        let m = cylinder(1.0, 2.0, 8, false);
        m.validate().unwrap();
        assert_eq!((m.vert_count(), m.face_count()), (16, 8));
        // Open tube: Euler 0.
        assert_eq!(euler(&m), 0);
        assert!(faces_point_outward(&m));
        assert!(m.attribute(SHARP_FACE).is_some());
    }

    // ── capsule ─────────────────────────────────────────────────────────────

    #[test]
    fn capsule_is_closed_outward_and_has_the_right_extent() {
        let (r, h) = (0.5f32, 2.0f32);
        let m = capsule(r, h, 32, 8);
        m.validate().unwrap();
        assert_eq!(euler(&m), 2);
        assert!(m.signed_volume() > 0.0);
        let b = m.bounds().unwrap();
        assert!((b.max.y - (h * 0.5 + r)).abs() < 1e-5);
        assert!((b.min.y + (h * 0.5 + r)).abs() < 1e-5);
        assert!((b.max.x - r).abs() < 1e-3);
        let vol = PI * r * r * h + 4.0 / 3.0 * PI * r * r * r;
        assert!(
            (m.signed_volume() - vol).abs() / vol < 0.02,
            "{} vs {vol}",
            m.signed_volume()
        );
        // Outward: every face normal agrees with the direction from the nearest axis point.
        let n = m.face_normals();
        for (f, normal) in n.iter().enumerate() {
            let c = centroid(&m, f);
            let axis = [0.0, c[1].clamp(-h * 0.5, h * 0.5), 0.0];
            assert!(dot3(sub3(c, axis), *normal) > 0.0, "face {f}");
        }
    }

    #[test]
    fn capsule_with_zero_height_is_valid() {
        let m = capsule(1.0, 0.0, 8, 2);
        m.validate().unwrap();
    }

    // ── parameter handling ──────────────────────────────────────────────────

    #[test]
    fn counts_are_raised_to_the_smallest_closed_shape_and_capped() {
        let s = uv_sphere(1.0, 0, 0);
        s.validate().unwrap();
        // 3 segments, 2 rings: two poles plus one ring of 3.
        assert_eq!(s.vert_count(), 3 + 2);
        assert_eq!(cylinder(1.0, 1.0, 0, true).face_count(), 3 + 2);
        assert_eq!(grid(1.0, 1.0, 0, 0).face_count(), 1);
        assert_eq!(capsule(1.0, 1.0, 1, 0).validate(), Ok(()));
        // The cap keeps a silly request from allocating gigabytes.
        let g = grid(1.0, 1.0, u32::MAX, 1);
        assert_eq!(g.face_count() as u32, MAX_COUNT);
    }

    #[test]
    fn non_finite_and_negative_sizes_do_not_poison_the_mesh() {
        for m in [
            uv_sphere(f32::NAN, 8, 4),
            uv_sphere(-3.0, 8, 4),
            cylinder(f32::INFINITY, -2.0, 8, true),
            capsule(f32::NEG_INFINITY, f32::NAN, 8, 2),
            grid(f32::NAN, -1.0, 2, 2),
        ] {
            m.validate().unwrap();
        }
        // A negative radius is its absolute value, not an inside-out sphere.
        let m = uv_sphere(-3.0, 16, 8);
        assert!(m.signed_volume() > 0.0);
        assert!(faces_point_outward(&m));
    }

    #[test]
    fn generated_meshes_are_independent_objects() {
        let a = cuboid(Vec3::new(1.0, 1.0, 1.0));
        let b = cuboid(Vec3::new(1.0, 1.0, 1.0));
        assert_ne!(a.id(), b.id());
        assert!(!a.shares_positions_with(&b));
        assert_eq!(a.positions(), b.positions());
    }
}
