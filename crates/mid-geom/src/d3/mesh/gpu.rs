// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "d3/mesh/gpu.rs"
// ============================================================================
//! A mesh flattened into the shape a GPU vertex buffer wants.
//!
//! A polygon mesh keeps one position per vertex and one normal and uv per *corner*. A GPU
//! vertex is a position, a normal and a uv together, so two corners can share a GPU vertex only
//! when all three agree. [`Mesh::gpu_streams`] triangulates the mesh, merges equal corners, and
//! returns flat `f32` streams plus an index list. It is plain `Vec`s: no GPU handle, no
//! graphics library.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use super::attribute::UV_MAP;
use super::mesh::{GeomId, Mesh};

/// Triangle indices, as narrow as the vertex count allows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuIndices {
    /// 16-bit indices, used when the mesh has at most 65536 GPU vertices.
    U16(Vec<u16>),
    /// 32-bit indices.
    U32(Vec<u32>),
}

impl GpuIndices {
    /// Number of indices (three per triangle).
    pub fn len(&self) -> usize {
        match self {
            GpuIndices::U16(v) => v.len(),
            GpuIndices::U32(v) => v.len(),
        }
    }

    /// True when there are no indices.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The index at `i`, widened to `u32`.
    pub fn get(&self, i: usize) -> u32 {
        match self {
            GpuIndices::U16(v) => v[i] as u32,
            GpuIndices::U32(v) => v[i],
        }
    }

    /// Bytes per index: 2 or 4.
    pub fn index_size(&self) -> usize {
        match self {
            GpuIndices::U16(_) => 2,
            GpuIndices::U32(_) => 4,
        }
    }
}

/// A mesh as vertex streams and an index list, ready to copy into GPU buffers.
///
/// `positions` and `normals` hold 3 floats per vertex; `uvs` holds 2, or is empty when the mesh
/// has no `uv_map`. Triangles keep the mesh's counter-clockwise winding.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuMeshStreams {
    /// The id of the mesh these streams came from.
    pub id: GeomId,
    /// The mesh's version when the streams were made; if it differs now, build them again.
    pub version: u64,
    /// Number of GPU vertices.
    pub vertex_count: usize,
    /// Per vertex, `x y z`.
    pub positions: Vec<f32>,
    /// Per vertex, a unit normal `x y z`.
    pub normals: Vec<f32>,
    /// Per vertex, `u v`; empty when the mesh has no uv map.
    pub uvs: Vec<f32>,
    /// Three indices per triangle.
    pub indices: GpuIndices,
}

impl GpuMeshStreams {
    /// Number of triangles.
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// A small, fast hasher for the merge table's keys (six `u32`s of mesh data).
///
/// The standard hasher is built to resist crafted keys and costs about four times as much here;
/// the table is local to one call and its result does not depend on the hash (vertices are
/// numbered by first appearance), so speed is all that matters. The finishing step spreads the
/// high bits down, because float bit patterns often differ only there.
#[derive(Default)]
struct KeyHasher(u64);

impl KeyHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for KeyHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_le_bytes([
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
            ]));
        }
        for &b in chunks.remainder() {
            self.add(u64::from(b));
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        let h = self.0;
        let h = (h ^ (h >> 32)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^ (h >> 29)
    }
}

/// `x` with the sign of zero dropped, so `-0.0` and `0.0` merge.
fn bits(x: f32) -> u32 {
    if x == 0.0 {
        0
    } else {
        x.to_bits()
    }
}

impl Mesh {
    /// Triangulates the mesh and flattens it into GPU streams.
    ///
    /// Normals are the mesh's corner normals ([`Mesh::corner_normals`]): flat on `sharp_face`
    /// faces, smooth elsewhere. UVs come from the `uv_map` corner attribute when there is one.
    /// Corners that agree on vertex, normal and uv become one GPU vertex; vertices are numbered
    /// in order of first appearance, so the result is the same every time for the same mesh.
    pub fn gpu_streams(&self) -> GpuMeshStreams {
        let tris = self.triangulate();
        let normals = self.corner_normals();
        let uv = self.attribute(UV_MAP).and_then(|a| a.data.as_f32x2());
        let cv = self.corner_verts();
        let pos = self.positions();

        // Most meshes have about one GPU vertex per mesh vertex; the table grows if it needs more.
        let mut lookup: HashMap<[u32; 6], u32, BuildHasherDefault<KeyHasher>> =
            HashMap::with_capacity_and_hasher(self.vert_count(), BuildHasherDefault::default());
        let guess = self.vert_count();
        let mut positions = Vec::with_capacity(guess * 3);
        let mut out_normals = Vec::with_capacity(guess * 3);
        let mut uvs = Vec::with_capacity(if uv.is_some() { guess * 2 } else { 0 });
        let mut indices: Vec<u32> = Vec::with_capacity(tris.len() * 3);

        for tri in &tris.corners {
            for &corner in tri {
                let c = corner as usize;
                let vert = cv[c];
                let n = normals[c];
                let t = uv.map_or([0.0, 0.0], |u| u[c]);
                let key = [
                    vert,
                    bits(n[0]),
                    bits(n[1]),
                    bits(n[2]),
                    bits(t[0]),
                    bits(t[1]),
                ];
                let next = lookup.len() as u32;
                let index = *lookup.entry(key).or_insert_with(|| {
                    positions.extend_from_slice(&pos[vert as usize]);
                    out_normals.extend_from_slice(&n);
                    if uv.is_some() {
                        uvs.extend_from_slice(&t);
                    }
                    next
                });
                indices.push(index);
            }
        }

        let vertex_count = lookup.len();
        let indices = if vertex_count <= 1 << 16 {
            GpuIndices::U16(indices.into_iter().map(|i| i as u16).collect())
        } else {
            GpuIndices::U32(indices)
        };
        GpuMeshStreams {
            id: self.id(),
            version: self.version(),
            vertex_count,
            positions,
            normals: out_normals,
            uvs,
            indices,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::attribute::{AttrData, Domain};
    use super::super::primitives::{cuboid, cylinder, grid, uv_sphere};
    use super::super::test_util::*;
    use super::*;
    use mid_math::Vec3;

    /// The triangle `t` of the streams as three corner positions.
    fn tri_positions(s: &GpuMeshStreams, t: usize) -> [[f32; 3]; 3] {
        let mut out = [[0.0; 3]; 3];
        for (k, corner) in out.iter_mut().enumerate() {
            let v = s.indices.get(t * 3 + k) as usize;
            *corner = [
                s.positions[v * 3],
                s.positions[v * 3 + 1],
                s.positions[v * 3 + 2],
            ];
        }
        out
    }

    fn check_shape(s: &GpuMeshStreams) {
        assert_eq!(s.positions.len(), s.vertex_count * 3);
        assert_eq!(s.normals.len(), s.vertex_count * 3);
        assert!(s.uvs.is_empty() || s.uvs.len() == s.vertex_count * 2);
        assert_eq!(s.indices.len() % 3, 0);
        for i in 0..s.indices.len() {
            assert!((s.indices.get(i) as usize) < s.vertex_count);
        }
        // Every vertex is used.
        let mut used = vec![false; s.vertex_count];
        for i in 0..s.indices.len() {
            used[s.indices.get(i) as usize] = true;
        }
        assert!(used.iter().all(|u| *u));
    }

    #[test]
    fn cuboid_splits_into_24_vertices_and_12_triangles() {
        let m = cuboid(Vec3::new(1.0, 2.0, 3.0));
        let s = m.gpu_streams();
        check_shape(&s);
        // 8 corners of the box, each with 3 different face normals.
        assert_eq!(s.vertex_count, 24);
        assert_eq!(s.indices.len(), 36);
        assert_eq!(s.triangle_count(), 12);
        assert_eq!(s.uvs.len(), 48);
        assert!(matches!(s.indices, GpuIndices::U16(_)));
        assert_eq!((s.id, s.version), (m.id(), m.version()));
    }

    #[test]
    fn smooth_meshes_share_vertices_across_faces() {
        // Without the uv map or sharp faces every vertex is one GPU vertex.
        let mut m = uv_sphere(1.0, 8, 4);
        m.remove_attribute(UV_MAP);
        let s = m.gpu_streams();
        check_shape(&s);
        assert!(s.uvs.is_empty());
        assert_eq!(s.vertex_count, m.vert_count());
    }

    #[test]
    fn uv_seams_split_vertices() {
        // 8 segments, 4 rings: 3 inner rings of 8 vertices each get a second copy at the seam
        // (u = 0 and u = 1), and each pole is split once per fan triangle (every triangle has its
        // own u there): 3 * 9 + 2 * 8 = 43.
        let m = uv_sphere(1.0, 8, 4);
        assert_eq!(m.vert_count(), 26);
        let s = m.gpu_streams();
        check_shape(&s);
        assert_eq!(s.vertex_count, 43);
    }

    #[test]
    fn index_width_switches_at_65536_vertices() {
        // 255 x 255 cells: 256 * 256 = 65536 vertices, the last index is 65535: still 16 bit.
        let s = grid(1.0, 1.0, 255, 255).gpu_streams();
        assert_eq!(s.vertex_count, 65536);
        assert!(matches!(s.indices, GpuIndices::U16(_)));
        assert_eq!(s.indices.index_size(), 2);
        assert!(s.indices.get(s.indices.len() - 1) < 65536);
        // One more row and column no longer fits.
        let s = grid(1.0, 1.0, 256, 256).gpu_streams();
        assert_eq!(s.vertex_count, 257 * 257);
        assert!(matches!(s.indices, GpuIndices::U32(_)));
        assert_eq!(s.indices.index_size(), 4);
        // The highest index is really above the 16-bit range.
        let max = (0..s.indices.len())
            .map(|i| s.indices.get(i))
            .max()
            .unwrap();
        assert!(max >= 65536);
    }

    #[test]
    fn triangles_match_the_triangulation_in_order_winding_and_position() {
        // Side quads plus two flat 7-gon caps: the caps need real triangulation.
        let m = cylinder(1.0, 2.0, 7, true);
        m.validate().unwrap();
        let tris = m.triangulate();
        let s = m.gpu_streams();
        check_shape(&s);
        assert_eq!(s.triangle_count(), tris.len());
        for t in 0..tris.len() {
            let want =
                tris.corners[t].map(|c| m.positions()[m.corner_verts()[c as usize] as usize]);
            assert_eq!(tri_positions(&s, t), want, "triangle {t}");
        }
    }

    #[test]
    fn normals_and_uvs_follow_the_corners() {
        let m = cuboid(Vec3::new(2.0, 2.0, 2.0));
        let tris = m.triangulate();
        let cn = m.corner_normals();
        let uv = m
            .attribute(UV_MAP)
            .unwrap()
            .data
            .as_f32x2()
            .unwrap()
            .to_vec();
        let s = m.gpu_streams();
        for t in 0..tris.len() {
            for k in 0..3 {
                let corner = tris.corners[t][k] as usize;
                let v = s.indices.get(t * 3 + k) as usize;
                assert_eq!(&s.normals[v * 3..v * 3 + 3], &cn[corner]);
                assert_eq!(&s.uvs[v * 2..v * 2 + 2], &uv[corner]);
            }
        }
        // Normals are unit length.
        for n in s.normals.chunks(3) {
            assert!((len3([n[0], n[1], n[2]]) - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn corners_that_differ_only_in_uv_stay_apart_and_equal_ones_merge() {
        // Two triangles sharing an edge, one uv per corner. Corners on the shared edge get the
        // same uv in the first mesh (merge) and different uvs in the second (split).
        let pos = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ];
        let make = |uvs: Vec<[f32; 2]>| {
            let mut m = Mesh::from_triangles(pos.clone(), &[0, 1, 2, 1, 3, 2]).unwrap();
            m.add_attribute(UV_MAP, Domain::Corner, AttrData::from_f32x2(uvs))
                .unwrap();
            m
        };
        let same = make(vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ]);
        assert_eq!(same.gpu_streams().vertex_count, 4);
        let split = make(vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.5, 0.0],
            [1.0, 1.0],
            [0.0, 0.5],
        ]);
        assert_eq!(split.gpu_streams().vertex_count, 6);
    }

    #[test]
    fn negative_zero_merges_with_zero() {
        let mut m = Mesh::from_triangles(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            &[0, 1, 2, 1, 3, 2],
        )
        .unwrap();
        // Corners: tri 0 = 0,1,2; tri 1 = 1,3,2. Vertex 1 is corner 1 and corner 3.
        let uvs = vec![
            [0.0, 0.0],
            [-0.0, 0.0],
            [0.0, 1.0],
            [0.0, -0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ];
        m.add_attribute(UV_MAP, Domain::Corner, AttrData::from_f32x2(uvs))
            .unwrap();
        assert_eq!(m.gpu_streams().vertex_count, 4);
    }

    #[test]
    fn meshes_without_uvs_give_empty_uvs() {
        let m = Mesh::from_triangles(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            &[0, 1, 2],
        )
        .unwrap();
        let s = m.gpu_streams();
        check_shape(&s);
        assert!(s.uvs.is_empty());
        assert_eq!(s.vertex_count, 3);
        assert_eq!(s.normals[..3], [0.0, 0.0, 1.0]);
    }

    #[test]
    fn empty_and_faceless_meshes_give_empty_streams() {
        for m in [
            Mesh::new(),
            Mesh::from_faces(vec![[0.0; 3]; 3], vec![0], vec![]).unwrap(),
        ] {
            let s = m.gpu_streams();
            assert_eq!(s.vertex_count, 0);
            assert!(s.positions.is_empty() && s.normals.is_empty() && s.uvs.is_empty());
            assert!(s.indices.is_empty());
            assert_eq!(s.triangle_count(), 0);
        }
    }

    #[test]
    fn streams_are_deterministic_and_track_the_version() {
        let mut m = uv_sphere(1.0, 12, 6);
        let a = m.gpu_streams();
        assert_eq!(a, m.gpu_streams());
        m.set_position(0, Vec3::new(0.0, 5.0, 0.0));
        let b = m.gpu_streams();
        assert_eq!(a.id, b.id);
        assert!(b.version > a.version);
        assert_ne!(a.positions, b.positions);
        assert_eq!(a.indices, b.indices);
    }
}
