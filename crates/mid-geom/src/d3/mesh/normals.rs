// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "d3/mesh/normals.rs"
// ============================================================================
//! Face, vertex and corner normals.
//!
//! * Face normal: Newell's method, so it is right for concave and slightly non-planar faces.
//! * Vertex normal: the sum of the normals of the faces around the vertex, each weighted by the
//!   angle the face makes at that vertex. Unlike area weighting this does not change when a
//!   face is cut into more triangles.
//! * Corner normal: the face normal on a face flagged [`SHARP_FACE`], otherwise the vertex
//!   normal. Splitting by edge sharpness or by an angle limit is not built yet.
//!
//! A degenerate face, or a vertex no face reaches, gets the zero vector.

use mid_math::Vec3;

use super::attribute::SHARP_FACE;
use super::mesh::Mesh;
use super::triangulate::newell;

impl Mesh {
    /// One unit normal per face; zero for a face with no area.
    pub fn face_normals(&self) -> Vec<[f32; 3]> {
        let positions = self.positions();
        (0..self.face_count())
            .map(|f| {
                let verts = self.face_verts(f);
                let n = newell(verts.len(), |i| positions[verts[i] as usize]);
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                if len > 0.0 && len.is_finite() {
                    [
                        (n[0] / len) as f32,
                        (n[1] / len) as f32,
                        (n[2] / len) as f32,
                    ]
                } else {
                    [0.0; 3]
                }
            })
            .collect()
    }

    /// One unit normal per vertex, weighting each face by its angle at the vertex.
    pub fn vertex_normals(&self) -> Vec<[f32; 3]> {
        self.vertex_normals_from(&self.face_normals())
    }

    fn vertex_normals_from(&self, face_normals: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let mut acc = vec![Vec3::ZERO; self.vert_count()];
        for (f, face_normal) in face_normals.iter().enumerate() {
            let n = Vec3::from_array(*face_normal);
            if n.length_sq() == 0.0 {
                continue;
            }
            let verts = self.face_verts(f);
            let len = verts.len();
            for i in 0..len {
                let cur = verts[i] as usize;
                let prev = verts[(i + len - 1) % len] as usize;
                let next = verts[(i + 1) % len] as usize;
                let c = self.position(cur);
                let e1 = (self.position(prev) - c).normalize_or_zero();
                let e2 = (self.position(next) - c).normalize_or_zero();
                if e1.length_sq() == 0.0 || e2.length_sq() == 0.0 {
                    continue;
                }
                let angle = e1.dot(e2).clamp(-1.0, 1.0).acos();
                acc[cur] += n * angle;
            }
        }
        acc.into_iter()
            .map(|v| v.normalize_or_zero().to_array())
            .collect()
    }

    /// One unit normal per face corner: flat on [`SHARP_FACE`] faces, smooth elsewhere.
    ///
    /// A smooth corner whose vertex normal came out zero falls back to its face normal.
    pub fn corner_normals(&self) -> Vec<[f32; 3]> {
        let face_normals = self.face_normals();
        let vertex_normals = self.vertex_normals_from(&face_normals);
        let sharp = self.attribute(SHARP_FACE).and_then(|a| a.data.as_bool());
        let mut out = vec![[0.0f32; 3]; self.corner_count()];
        for f in 0..self.face_count() {
            let flat = sharp.is_some_and(|s| s[f]);
            for c in self.face_corners(f) {
                let vn = vertex_normals[self.corner_verts()[c] as usize];
                out[c] = if flat || vn == [0.0; 3] {
                    face_normals[f]
                } else {
                    vn
                };
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::super::attribute::{AttrData, Domain};
    use super::super::test_util::*;
    use super::*;

    fn approx(a: [f32; 3], b: [f32; 3]) -> bool {
        len3(sub3(a, b)) < 1e-5
    }

    #[test]
    fn vertex_normals_weight_each_face_by_its_angle_at_the_vertex() {
        // Vertex 0 is shared by a face in the XY plane (normal +Z, 90 degrees at the vertex)
        // and a face with normal +Y and a 30 degree corner. Weights pi/2 and pi/6, so the
        // result points along (0, 1, 3) / sqrt(10); an unweighted sum would give (0, 1, 1).
        let (s, c) = (0.5f32, 3.0f32.sqrt() / 2.0);
        let m = Mesh::from_faces(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [s, 0.0, c],
            ],
            vec![0, 3, 6],
            vec![0, 1, 2, 0, 3, 4],
        )
        .unwrap();
        let fnrm = m.face_normals();
        assert!(approx(fnrm[0], [0.0, 0.0, 1.0]) && approx(fnrm[1], [0.0, 1.0, 0.0]));
        let want = [0.0, 1.0 / 10.0f32.sqrt(), 3.0 / 10.0f32.sqrt()];
        assert!(
            approx(m.vertex_normals()[0], want),
            "{:?}",
            m.vertex_normals()[0]
        );
    }

    /// A 2 x 1 strip of two quads folded along their shared edge into a roof:
    /// left slope rises toward the ridge at x = 0, right slope falls away.
    fn roof() -> Mesh {
        Mesh::from_faces(
            vec![
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
                [1.0, 0.0, 1.0],
            ],
            vec![0, 4, 8],
            // Left: (-1,0,0) (-1,0,1) (0,1,1) (0,1,0). Right: (0,1,0) (0,1,1) (1,0,1) (1,0,0).
            vec![0, 3, 4, 1, 1, 4, 5, 2],
        )
        .unwrap()
    }

    #[test]
    fn flat_triangle_normal_follows_the_winding() {
        let m = Mesh::from_triangles(vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &[0, 1, 2])
            .unwrap();
        assert!(approx(m.face_normals()[0], [0.0, 0.0, 1.0]));
        let r = Mesh::from_triangles(vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &[0, 2, 1])
            .unwrap();
        assert!(approx(r.face_normals()[0], [0.0, 0.0, -1.0]));
    }

    #[test]
    fn concave_face_normal_is_right() {
        // The L shape: a triangle-based normal at the reflex corner would point the wrong way.
        let m = Mesh::from_faces(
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
        assert!(approx(m.face_normals()[0], [0.0, 0.0, 1.0]));
    }

    #[test]
    fn degenerate_face_and_isolated_vertex_get_zero() {
        // Three collinear points, plus a vertex no face uses.
        let m = Mesh::from_faces(
            vec![[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [9.0, 9.0, 9.0]],
            vec![0, 3],
            vec![0, 1, 2],
        )
        .unwrap();
        assert_eq!(m.face_normals()[0], [0.0; 3]);
        let vn = m.vertex_normals();
        assert_eq!(vn[0], [0.0; 3]);
        assert_eq!(vn[3], [0.0; 3]);
        assert_eq!(m.corner_normals(), vec![[0.0; 3]; 3]);
    }

    #[test]
    fn uneven_tessellation_does_not_tilt_a_flat_vertex_normal() {
        // A flat fan around the centre vertex with wildly different triangle sizes.
        let mut pos = vec![[0.0f32, 0.0, 0.0]];
        let radii = [0.1f32, 5.0, 0.2, 3.0, 0.1, 4.0];
        for (i, r) in radii.iter().enumerate() {
            let a = i as f32 * std::f32::consts::TAU / 6.0;
            pos.push([r * a.cos(), 0.0, r * a.sin()]);
        }
        let mut idx = Vec::new();
        for i in 0..6u32 {
            // Wound so the normal is +Y.
            idx.extend_from_slice(&[0, 1 + (i + 1) % 6, 1 + i]);
        }
        let m = Mesh::from_triangles(pos, &idx).unwrap();
        assert!(approx(m.vertex_normals()[0], [0.0, 1.0, 0.0]));
        assert!(m.face_normals().iter().all(|n| approx(*n, [0.0, 1.0, 0.0])));
    }

    #[test]
    fn vertex_normal_on_a_ridge_is_the_bisector() {
        let m = roof();
        let fn_ = m.face_normals();
        let s = 0.5f32.sqrt();
        // Left slope normal points up and to the left, right slope up and to the right.
        assert!(approx(fn_[0], [-s, s, 0.0]), "{:?}", fn_[0]);
        assert!(approx(fn_[1], [s, s, 0.0]), "{:?}", fn_[1]);
        let vn = m.vertex_normals();
        // The ridge vertices see both faces at equal angles: straight up.
        assert!(approx(vn[1], [0.0, 1.0, 0.0]), "{:?}", vn[1]);
        assert!(approx(vn[4], [0.0, 1.0, 0.0]), "{:?}", vn[4]);
        // The eave vertices see one face only.
        assert!(approx(vn[0], fn_[0]));
        assert!(approx(vn[2], fn_[1]));
    }

    #[test]
    fn vertex_normals_are_unit_length_or_zero() {
        let m = roof();
        for n in m.vertex_normals() {
            let l = len3(n);
            assert!(l == 0.0 || (l - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn corner_normals_are_smooth_by_default_and_flat_on_sharp_faces() {
        let mut m = roof();
        let cn = m.corner_normals();
        // Smooth: ridge corners (verts 1 and 4) of both faces get the bisector.
        for (c, &v) in m.corner_verts().iter().enumerate() {
            if v == 1 || v == 4 {
                assert!(approx(cn[c], [0.0, 1.0, 0.0]), "corner {c}: {:?}", cn[c]);
            }
        }
        // Make the left face flat-shaded.
        m.add_attribute(
            SHARP_FACE,
            Domain::Face,
            AttrData::from_bool(vec![true, false]),
        )
        .unwrap();
        let cn = m.corner_normals();
        let s = 0.5f32.sqrt();
        for c in m.face_corners(0) {
            assert!(approx(cn[c], [-s, s, 0.0]), "flat corner {c}: {:?}", cn[c]);
        }
        // The right face stays smooth: its ridge corners still use the vertex normal.
        for c in m.face_corners(1) {
            if m.corner_verts()[c] == 1 || m.corner_verts()[c] == 4 {
                assert!(approx(cn[c], [0.0, 1.0, 0.0]));
            }
        }
    }

    #[test]
    fn corner_normal_falls_back_to_the_face_normal_when_the_vertex_normal_is_zero() {
        // Two faces whose normals cancel at the shared vertex (a folded-flat sliver), so the
        // vertex normal is zero; the corner must still get a usable direction.
        let m = Mesh::from_faces(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            vec![0, 3, 6],
            vec![0, 1, 2, 0, 4, 3],
        )
        .unwrap();
        let vn = m.vertex_normals();
        assert_eq!(vn[0], [0.0; 3]);
        let cn = m.corner_normals();
        assert!(approx(cn[0], [0.0, 0.0, 1.0]));
        assert!(approx(cn[3], [0.0, 0.0, -1.0]));
    }
}
