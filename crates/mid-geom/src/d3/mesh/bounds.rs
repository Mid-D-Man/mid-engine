// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "d3/mesh/bounds.rs"
// ============================================================================
//! Bounds and simple measures of a mesh.

use mid_math::{Mat4, Vec3};

use super::mesh::Mesh;
use crate::d3::shapes::AABB;

impl Mesh {
    /// The axis-aligned box around every vertex, or `None` for a mesh with no vertices.
    ///
    /// Counts every vertex, including ones no face uses.
    pub fn bounds(&self) -> Option<AABB> {
        let first = *self.positions().first()?;
        let (mut lo, mut hi) = (first, first);
        for p in &self.positions()[1..] {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        Some(AABB::new(Vec3::from_array(lo), Vec3::from_array(hi)))
    }

    /// The box around the mesh after `m` is applied: the transformed corners' box, so it can be
    /// larger than the tight box of the transformed vertices when `m` rotates.
    pub fn bounds_transformed(&self, m: &Mat4) -> Option<AABB> {
        self.bounds().map(|b| b.transform(m))
    }

    /// Total area of all faces.
    pub fn surface_area(&self) -> f32 {
        let tris = self.triangulate();
        let p = self.positions();
        let cv = self.corner_verts();
        let mut sum = 0.0f64;
        for t in &tris.corners {
            let a = Vec3::from_array(p[cv[t[0] as usize] as usize]);
            let b = Vec3::from_array(p[cv[t[1] as usize] as usize]);
            let c = Vec3::from_array(p[cv[t[2] as usize] as usize]);
            sum += 0.5 * (b - a).cross(c - a).length() as f64;
        }
        sum as f32
    }

    /// Signed volume enclosed by the faces, from the divergence theorem. Positive for a closed
    /// mesh whose faces wind counter-clockwise seen from outside; meaningless for an open mesh.
    pub fn signed_volume(&self) -> f32 {
        let tris = self.triangulate();
        let p = self.positions();
        let cv = self.corner_verts();
        let mut sum = 0.0f64;
        for t in &tris.corners {
            let a = p[cv[t[0] as usize] as usize];
            let b = p[cv[t[1] as usize] as usize];
            let c = p[cv[t[2] as usize] as usize];
            // a . (b x c) / 6, in f64.
            let (ax, ay, az) = (a[0] as f64, a[1] as f64, a[2] as f64);
            let (bx, by, bz) = (b[0] as f64, b[1] as f64, b[2] as f64);
            let (cx, cy, cz) = (c[0] as f64, c[1] as f64, c[2] as f64);
            sum += (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx))
                / 6.0;
        }
        sum as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_cube() -> Mesh {
        // Same vertex numbering as the cuboid primitive: bit 0 = x, bit 1 = y, bit 2 = z.
        let pos: Vec<[f32; 3]> = (0..8u32)
            .map(|i| {
                [
                    if i & 1 != 0 { 1.0 } else { 0.0 },
                    if i & 2 != 0 { 1.0 } else { 0.0 },
                    if i & 4 != 0 { 1.0 } else { 0.0 },
                ]
            })
            .collect();
        Mesh::from_faces(
            pos,
            vec![0, 4, 8, 12, 16, 20, 24],
            vec![
                1, 3, 7, 5, // +X
                0, 4, 6, 2, // -X
                2, 6, 7, 3, // +Y
                0, 1, 5, 4, // -Y
                4, 5, 7, 6, // +Z
                0, 2, 3, 1, // -Z
            ],
        )
        .unwrap()
    }

    #[test]
    fn empty_mesh_has_no_bounds() {
        assert!(Mesh::new().bounds().is_none());
        assert!(Mesh::new().bounds_transformed(&Mat4::IDENTITY).is_none());
        assert_eq!(Mesh::new().surface_area(), 0.0);
        assert_eq!(Mesh::new().signed_volume(), 0.0);
    }

    #[test]
    fn bounds_cover_every_vertex_including_unused_ones() {
        let m = Mesh::from_faces(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [-4.0, 7.0, 2.0],
            ],
            vec![0, 3],
            vec![0, 1, 2],
        )
        .unwrap();
        let b = m.bounds().unwrap();
        assert_eq!(b.min.to_array(), [-4.0, 0.0, 0.0]);
        assert_eq!(b.max.to_array(), [1.0, 7.0, 2.0]);
    }

    #[test]
    fn a_single_vertex_gives_a_zero_size_box() {
        let m = Mesh::from_faces(vec![[1.0, 2.0, 3.0]], vec![0], vec![]).unwrap();
        let b = m.bounds().unwrap();
        assert_eq!(b.min.to_array(), [1.0, 2.0, 3.0]);
        assert_eq!(b.max.to_array(), [1.0, 2.0, 3.0]);
    }

    #[test]
    fn transformed_bounds_follow_a_translation_and_a_scale() {
        let m = unit_cube();
        let t = Mat4::from_cols(
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0],
            [10.0, 0.0, -1.0, 1.0],
        );
        let b = m.bounds_transformed(&t).unwrap();
        assert_eq!(b.min.to_array(), [10.0, 0.0, -1.0]);
        assert_eq!(b.max.to_array(), [12.0, 3.0, 3.0]);
    }

    #[test]
    fn cube_area_and_volume() {
        let m = unit_cube();
        assert!((m.surface_area() - 6.0).abs() < 1e-5);
        assert!((m.signed_volume() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn inside_out_cube_has_negative_volume() {
        let m = unit_cube();
        // Reverse every face's winding.
        let mut cv = m.corner_verts().to_vec();
        for f in 0..m.face_count() {
            let r = m.face_corners(f);
            cv[r].reverse();
        }
        let flipped =
            Mesh::from_faces(m.positions().to_vec(), m.face_offsets().to_vec(), cv).unwrap();
        assert!((flipped.signed_volume() + 1.0).abs() < 1e-5);
        assert!((flipped.surface_area() - 6.0).abs() < 1e-5);
    }

    #[test]
    fn volume_does_not_depend_on_where_the_cube_sits() {
        let mut m = unit_cube();
        m.transform(&Mat4::from_cols(
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [100.0, -50.0, 25.0, 1.0],
        ));
        assert!((m.signed_volume() - 1.0).abs() < 1e-3);
    }
}
