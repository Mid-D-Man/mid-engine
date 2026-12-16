// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "d3/mesh/mesh.rs"
// ============================================================================
//! The [`Mesh`] type: topology as flat index arrays, everything else as attribute columns.
//!
//! Layout (the same idea as Blender's `Mesh`, written from the idea):
//!
//! * `positions`: one `[f32; 3]` per vertex.
//! * `edges`: one `[u32; 2]` of vertex indices per edge.
//! * `face_offsets`: `faces + 1` values; face `f` owns corners
//!   `face_offsets[f]..face_offsets[f + 1]`. The last value is the corner count.
//! * `corner_verts`: per corner, the vertex it sits on.
//! * `corner_edges`: per corner, the edge from this corner to the next corner of its face.
//!
//! Faces may have any number of corners from 3 up. Front faces wind counter-clockwise.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use mid_math::{Mat4, Vec3};

use super::attribute::{
    AttrData, AttrType, Attribute, Domain, COLOR, MATERIAL_INDEX, SHARP_FACE, UV_MAP,
};
use super::shared::Shared;

/// Identity of a mesh or an instance list, unique within the process.
///
/// A renderer keys its GPU buffers by it. Cloning a [`Mesh`] gives the clone a new id,
/// because the two can diverge from then on while still sharing their columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GeomId(pub u64);

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

impl GeomId {
    /// Hands out a fresh id.
    pub fn next() -> Self {
        GeomId(NEXT_ID.fetch_add(1, Ordering::Relaxed))
    }
}

/// Why a mesh (or an attribute added to one) was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MeshError {
    /// `face_offsets` is empty; it needs at least the leading zero.
    EmptyOffsets,
    /// `face_offsets` does not start at zero.
    OffsetsDoNotStartAtZero,
    /// `face_offsets[face + 1] < face_offsets[face]`.
    OffsetsNotMonotonic {
        /// The face whose range runs backwards.
        face: usize,
    },
    /// The last offset is not the corner count.
    OffsetsEndMismatch {
        /// The last offset.
        last: u32,
        /// The number of corners.
        corners: usize,
    },
    /// A face has fewer than three corners.
    FaceTooSmall {
        /// The face.
        face: usize,
        /// Its corner count.
        corners: usize,
    },
    /// A corner names a vertex that does not exist.
    VertexIndexOutOfRange {
        /// The corner.
        corner: usize,
        /// The vertex index it holds.
        index: u32,
        /// The vertex count.
        verts: usize,
    },
    /// A corner names an edge that does not exist.
    EdgeIndexOutOfRange {
        /// The corner.
        corner: usize,
        /// The edge index it holds.
        index: u32,
        /// The edge count.
        edges: usize,
    },
    /// An edge names a vertex that does not exist.
    EdgeVertexOutOfRange {
        /// The edge.
        edge: usize,
        /// The vertex index it holds.
        index: u32,
        /// The vertex count.
        verts: usize,
    },
    /// An edge joins a vertex to itself.
    DegenerateEdge {
        /// The edge.
        edge: usize,
    },
    /// Two consecutive corners of one face sit on the same vertex.
    RepeatedCornerVertex {
        /// The corner.
        corner: usize,
    },
    /// A corner's edge does not join its vertex to the next corner's vertex.
    CornerEdgeMismatch {
        /// The corner.
        corner: usize,
    },
    /// A column has the wrong number of elements.
    LengthMismatch {
        /// Which column.
        what: &'static str,
        /// The length it needed.
        expected: usize,
        /// The length it had.
        got: usize,
    },
    /// A position holds NaN or infinity.
    NonFinitePosition {
        /// The vertex.
        vertex: usize,
    },
    /// More elements than a `u32` index can address.
    IndexOverflow,
    /// An attribute with this name already exists.
    AttributeExists(String),
    /// A reserved attribute name was used with the wrong domain or type.
    BadBuiltinAttribute {
        /// The reserved name.
        name: &'static str,
    },
}

impl fmt::Display for MeshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use MeshError::*;
        match self {
            EmptyOffsets => write!(f, "face_offsets is empty"),
            OffsetsDoNotStartAtZero => write!(f, "face_offsets does not start at 0"),
            OffsetsNotMonotonic { face } => write!(f, "face {face}: offsets run backwards"),
            OffsetsEndMismatch { last, corners } => {
                write!(
                    f,
                    "last face offset {last} is not the corner count {corners}"
                )
            }
            FaceTooSmall { face, corners } => {
                write!(f, "face {face} has {corners} corners, needs at least 3")
            }
            VertexIndexOutOfRange {
                corner,
                index,
                verts,
            } => {
                write!(
                    f,
                    "corner {corner}: vertex {index} out of range ({verts} vertices)"
                )
            }
            EdgeIndexOutOfRange {
                corner,
                index,
                edges,
            } => {
                write!(
                    f,
                    "corner {corner}: edge {index} out of range ({edges} edges)"
                )
            }
            EdgeVertexOutOfRange { edge, index, verts } => {
                write!(
                    f,
                    "edge {edge}: vertex {index} out of range ({verts} vertices)"
                )
            }
            DegenerateEdge { edge } => write!(f, "edge {edge} joins a vertex to itself"),
            RepeatedCornerVertex { corner } => {
                write!(f, "corner {corner} repeats the vertex of the next corner")
            }
            CornerEdgeMismatch { corner } => {
                write!(
                    f,
                    "corner {corner}: its edge does not join its vertex to the next corner's"
                )
            }
            LengthMismatch {
                what,
                expected,
                got,
            } => {
                write!(f, "{what}: expected {expected} elements, got {got}")
            }
            NonFinitePosition { vertex } => write!(f, "vertex {vertex} has a non-finite position"),
            IndexOverflow => write!(f, "more elements than a u32 index can address"),
            AttributeExists(n) => write!(f, "attribute \"{n}\" already exists"),
            BadBuiltinAttribute { name } => {
                write!(
                    f,
                    "reserved attribute \"{name}\" has the wrong domain or type"
                )
            }
        }
    }
}

impl std::error::Error for MeshError {}

/// A polygon mesh with copy-on-write columns.
///
/// Topology is fixed once built: to change it, build a new mesh (the editing
/// structure for topology edits is a later package, see `docs/mid-geom.md`).
/// Positions and attribute values can be edited in place through the `*_mut`
/// accessors, which unshare only the column touched and bump [`Mesh::version`].
#[derive(Debug)]
pub struct Mesh {
    id: GeomId,
    version: u64,
    positions: Shared<[f32; 3]>,
    edges: Shared<[u32; 2]>,
    face_offsets: Shared<u32>,
    corner_verts: Shared<u32>,
    corner_edges: Shared<u32>,
    attributes: BTreeMap<String, Attribute>,
}

impl Clone for Mesh {
    /// Cheap: every column is shared until one side edits it. The clone gets a new [`GeomId`].
    fn clone(&self) -> Self {
        Mesh {
            id: GeomId::next(),
            version: self.version,
            positions: self.positions.clone(),
            edges: self.edges.clone(),
            face_offsets: self.face_offsets.clone(),
            corner_verts: self.corner_verts.clone(),
            corner_edges: self.corner_edges.clone(),
            attributes: self.attributes.clone(),
        }
    }
}

impl Default for Mesh {
    fn default() -> Self {
        Mesh::new()
    }
}

impl Mesh {
    /// A mesh with no vertices, edges or faces.
    pub fn new() -> Self {
        Mesh {
            id: GeomId::next(),
            version: 1,
            positions: Shared::default(),
            edges: Shared::default(),
            face_offsets: Shared::new(vec![0]),
            corner_verts: Shared::default(),
            corner_edges: Shared::default(),
            attributes: BTreeMap::new(),
        }
    }

    /// Builds a mesh from vertex positions and faces; edges are derived.
    ///
    /// `face_offsets` has `faces + 1` entries starting at 0; `corner_verts` lists the
    /// vertices of each face in order. Edge order is first appearance while walking the
    /// corners, and an edge keeps the vertex order it was first seen in.
    pub fn from_faces(
        positions: Vec<[f32; 3]>,
        face_offsets: Vec<u32>,
        corner_verts: Vec<u32>,
    ) -> Result<Mesh, MeshError> {
        check_faces(positions.len(), &face_offsets, &corner_verts)?;
        check_finite(&positions)?;
        let (edges, corner_edges) = derive_edges(&face_offsets, &corner_verts)?;
        Ok(Mesh {
            id: GeomId::next(),
            version: 1,
            positions: Shared::new(positions),
            edges: Shared::new(edges),
            face_offsets: Shared::new(face_offsets),
            corner_verts: Shared::new(corner_verts),
            corner_edges: Shared::new(corner_edges),
            attributes: BTreeMap::new(),
        })
    }

    /// Builds a triangle mesh from positions and a flat index list (three per triangle).
    pub fn from_triangles(positions: Vec<[f32; 3]>, indices: &[u32]) -> Result<Mesh, MeshError> {
        // (`len % 3` would do, but `is_multiple_of` is too new for Rust 1.75 and clippy asks for it.)
        let whole = indices.len() / 3 * 3;
        if whole != indices.len() {
            return Err(MeshError::LengthMismatch {
                what: "indices (multiple of 3)",
                expected: whole,
                got: indices.len(),
            });
        }
        if indices.len() / 3 > u32::MAX as usize / 3 {
            return Err(MeshError::IndexOverflow);
        }
        let face_offsets: Vec<u32> = (0..=indices.len() / 3).map(|f| (f * 3) as u32).collect();
        Mesh::from_faces(positions, face_offsets, indices.to_vec())
    }

    /// Builds a mesh from all five topology arrays and validates them.
    pub fn from_raw_parts(
        positions: Vec<[f32; 3]>,
        edges: Vec<[u32; 2]>,
        face_offsets: Vec<u32>,
        corner_verts: Vec<u32>,
        corner_edges: Vec<u32>,
    ) -> Result<Mesh, MeshError> {
        let mesh = Mesh {
            id: GeomId::next(),
            version: 1,
            positions: Shared::new(positions),
            edges: Shared::new(edges),
            face_offsets: Shared::new(face_offsets),
            corner_verts: Shared::new(corner_verts),
            corner_edges: Shared::new(corner_edges),
            attributes: BTreeMap::new(),
        };
        mesh.validate()?;
        Ok(mesh)
    }

    // ── identity ────────────────────────────────────────────────────────────

    /// This mesh's id. A renderer keys its GPU buffers by it.
    #[inline]
    pub fn id(&self) -> GeomId {
        self.id
    }

    /// Bumped by every edit made through a `*_mut`, `set_*`, `add_attribute`,
    /// `remove_attribute` or `transform` call. A renderer re-uploads when it changes.
    #[inline]
    pub fn version(&self) -> u64 {
        self.version
    }

    #[inline]
    fn touch(&mut self) {
        self.version += 1;
    }

    // ── counts ──────────────────────────────────────────────────────────────

    /// Number of vertices.
    #[inline]
    pub fn vert_count(&self) -> usize {
        self.positions.len()
    }

    /// Number of edges.
    #[inline]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Number of faces.
    #[inline]
    pub fn face_count(&self) -> usize {
        self.face_offsets.len() - 1
    }

    /// Number of face corners.
    #[inline]
    pub fn corner_count(&self) -> usize {
        self.corner_verts.len()
    }

    /// How many elements a column on `domain` has.
    #[inline]
    pub fn domain_size(&self, domain: Domain) -> usize {
        match domain {
            Domain::Vertex => self.vert_count(),
            Domain::Edge => self.edge_count(),
            Domain::Face => self.face_count(),
            Domain::Corner => self.corner_count(),
        }
    }

    // ── topology and positions (read) ───────────────────────────────────────

    /// All vertex positions.
    #[inline]
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// One vertex position as a [`Vec3`].
    #[inline]
    pub fn position(&self, vertex: usize) -> Vec3 {
        Vec3::from_array(self.positions[vertex])
    }

    /// All edges as vertex index pairs.
    #[inline]
    pub fn edges(&self) -> &[[u32; 2]] {
        &self.edges
    }

    /// The `faces + 1` face offsets.
    #[inline]
    pub fn face_offsets(&self) -> &[u32] {
        &self.face_offsets
    }

    /// Per corner, the vertex it sits on.
    #[inline]
    pub fn corner_verts(&self) -> &[u32] {
        &self.corner_verts
    }

    /// Per corner, the edge from it to the next corner of its face.
    #[inline]
    pub fn corner_edges(&self) -> &[u32] {
        &self.corner_edges
    }

    /// The corner index range of a face.
    #[inline]
    pub fn face_corners(&self, face: usize) -> std::ops::Range<usize> {
        self.face_offsets[face] as usize..self.face_offsets[face + 1] as usize
    }

    /// The vertices of a face, in winding order.
    #[inline]
    pub fn face_verts(&self, face: usize) -> &[u32] {
        &self.corner_verts[self.face_corners(face)]
    }

    // ── positions (write) ───────────────────────────────────────────────────

    /// Unique access to the positions (copied first if shared). The length cannot change.
    pub fn positions_mut(&mut self) -> &mut [[f32; 3]] {
        self.touch();
        self.positions.make_mut_slice()
    }

    /// Sets one vertex position.
    pub fn set_position(&mut self, vertex: usize, p: Vec3) {
        self.positions_mut()[vertex] = p.to_array();
    }

    /// Moves every vertex by `m` (as a point transform).
    pub fn transform(&mut self, m: &Mat4) {
        for p in self.positions_mut() {
            *p = m.transform_point(Vec3::from_array(*p)).to_array();
        }
    }

    // ── attributes ──────────────────────────────────────────────────────────

    /// Looks an attribute up by name.
    pub fn attribute(&self, name: &str) -> Option<&Attribute> {
        self.attributes.get(name)
    }

    /// All attributes in name order.
    pub fn attributes(&self) -> impl Iterator<Item = (&str, &Attribute)> {
        self.attributes.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Unique access to an attribute's data (copied first if shared); `None` if there is no
    /// such attribute. The length cannot change.
    pub fn attribute_data_mut(&mut self, name: &str) -> Option<&mut AttrData> {
        if self.attributes.contains_key(name) {
            self.touch();
        }
        self.attributes.get_mut(name).map(|a| &mut a.data)
    }

    /// Adds an attribute. Names are unique across all domains. The column must have exactly
    /// [`Mesh::domain_size`] elements, and the reserved names ([`UV_MAP`], [`COLOR`],
    /// [`SHARP_FACE`], [`MATERIAL_INDEX`]) must have their documented domain and type.
    pub fn add_attribute(
        &mut self,
        name: &str,
        domain: Domain,
        data: AttrData,
    ) -> Result<(), MeshError> {
        if self.attributes.contains_key(name) {
            return Err(MeshError::AttributeExists(name.to_string()));
        }
        check_builtin(name, domain, data.ty())?;
        let expected = self.domain_size(domain);
        if data.len() != expected {
            return Err(MeshError::LengthMismatch {
                what: "attribute",
                expected,
                got: data.len(),
            });
        }
        self.attributes
            .insert(name.to_string(), Attribute { domain, data });
        self.touch();
        Ok(())
    }

    /// Removes and returns an attribute.
    pub fn remove_attribute(&mut self, name: &str) -> Option<Attribute> {
        let removed = self.attributes.remove(name);
        if removed.is_some() {
            self.touch();
        }
        removed
    }

    // ── sharing (observable, for tools and tests) ───────────────────────────

    /// True when both meshes still share their position column.
    pub fn shares_positions_with(&self, other: &Mesh) -> bool {
        Shared::ptr_eq(&self.positions, &other.positions)
    }

    /// True when both meshes still share their topology columns (edges, face offsets,
    /// corner vertices and corner edges).
    pub fn shares_topology_with(&self, other: &Mesh) -> bool {
        Shared::ptr_eq(&self.edges, &other.edges)
            && Shared::ptr_eq(&self.face_offsets, &other.face_offsets)
            && Shared::ptr_eq(&self.corner_verts, &other.corner_verts)
            && Shared::ptr_eq(&self.corner_edges, &other.corner_edges)
    }

    // ── validation ──────────────────────────────────────────────────────────

    /// Checks every invariant and returns the first violation found.
    ///
    /// Checks, in order: face offsets, corner vertex range, edge vertex range and
    /// non-degeneracy, corner edge range, that each corner's edge joins its vertex to the
    /// next corner's, positions finite, and that every attribute has the length of its
    /// domain with reserved names on their documented domain and type.
    pub fn validate(&self) -> Result<(), MeshError> {
        check_faces(self.positions.len(), &self.face_offsets, &self.corner_verts)?;
        for (e, ends) in self.edges.iter().enumerate() {
            for &v in ends {
                if v as usize >= self.positions.len() {
                    return Err(MeshError::EdgeVertexOutOfRange {
                        edge: e,
                        index: v,
                        verts: self.positions.len(),
                    });
                }
            }
            if ends[0] == ends[1] {
                return Err(MeshError::DegenerateEdge { edge: e });
            }
        }
        if self.corner_edges.len() != self.corner_verts.len() {
            return Err(MeshError::LengthMismatch {
                what: "corner_edges",
                expected: self.corner_verts.len(),
                got: self.corner_edges.len(),
            });
        }
        for f in 0..self.face_count() {
            let r = self.face_corners(f);
            for c in r.clone() {
                let e = self.corner_edges[c];
                if e as usize >= self.edges.len() {
                    return Err(MeshError::EdgeIndexOutOfRange {
                        corner: c,
                        index: e,
                        edges: self.edges.len(),
                    });
                }
                let next = if c + 1 == r.end { r.start } else { c + 1 };
                let (a, b) = (self.corner_verts[c], self.corner_verts[next]);
                let [x, y] = self.edges[e as usize];
                if !((x == a && y == b) || (x == b && y == a)) {
                    return Err(MeshError::CornerEdgeMismatch { corner: c });
                }
            }
        }
        check_finite(&self.positions)?;
        for (name, attr) in &self.attributes {
            let expected = self.domain_size(attr.domain);
            if attr.data.len() != expected {
                return Err(MeshError::LengthMismatch {
                    what: "attribute",
                    expected,
                    got: attr.data.len(),
                });
            }
            check_builtin(name, attr.domain, attr.data.ty())?;
        }
        Ok(())
    }
}

/// Reserved names must keep their documented domain and type.
fn check_builtin(name: &str, domain: Domain, ty: AttrType) -> Result<(), MeshError> {
    let (reserved, ok): (&'static str, bool) = match name {
        UV_MAP => (UV_MAP, domain == Domain::Corner && ty == AttrType::F32x2),
        COLOR => (
            COLOR,
            (domain == Domain::Vertex || domain == Domain::Corner) && ty == AttrType::F32x4,
        ),
        SHARP_FACE => (SHARP_FACE, domain == Domain::Face && ty == AttrType::Bool),
        MATERIAL_INDEX => (
            MATERIAL_INDEX,
            domain == Domain::Face && ty == AttrType::I32,
        ),
        _ => return Ok(()),
    };
    if ok {
        Ok(())
    } else {
        Err(MeshError::BadBuiltinAttribute { name: reserved })
    }
}

fn check_finite(positions: &[[f32; 3]]) -> Result<(), MeshError> {
    for (i, p) in positions.iter().enumerate() {
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            return Err(MeshError::NonFinitePosition { vertex: i });
        }
    }
    Ok(())
}

/// Face offsets and corner vertices: shape and index range.
fn check_faces(verts: usize, face_offsets: &[u32], corner_verts: &[u32]) -> Result<(), MeshError> {
    if verts > u32::MAX as usize || corner_verts.len() > u32::MAX as usize {
        return Err(MeshError::IndexOverflow);
    }
    let first = *face_offsets.first().ok_or(MeshError::EmptyOffsets)?;
    if first != 0 {
        return Err(MeshError::OffsetsDoNotStartAtZero);
    }
    for f in 0..face_offsets.len() - 1 {
        let (a, b) = (face_offsets[f], face_offsets[f + 1]);
        if b < a {
            return Err(MeshError::OffsetsNotMonotonic { face: f });
        }
        if ((b - a) as usize) < 3 {
            return Err(MeshError::FaceTooSmall {
                face: f,
                corners: (b - a) as usize,
            });
        }
    }
    let last = *face_offsets.last().unwrap_or(&0);
    if last as usize != corner_verts.len() {
        return Err(MeshError::OffsetsEndMismatch {
            last,
            corners: corner_verts.len(),
        });
    }
    for (c, &v) in corner_verts.iter().enumerate() {
        if v as usize >= verts {
            return Err(MeshError::VertexIndexOutOfRange {
                corner: c,
                index: v,
                verts,
            });
        }
    }
    Ok(())
}

/// Builds the unique edge list and the per-corner edge index from the faces.
fn derive_edges(
    face_offsets: &[u32],
    corner_verts: &[u32],
) -> Result<(Vec<[u32; 2]>, Vec<u32>), MeshError> {
    let mut edges: Vec<[u32; 2]> = Vec::new();
    let mut corner_edges = vec![0u32; corner_verts.len()];
    let mut seen: HashMap<(u32, u32), u32> = HashMap::with_capacity(corner_verts.len());
    for f in 0..face_offsets.len() - 1 {
        let (start, end) = (face_offsets[f] as usize, face_offsets[f + 1] as usize);
        for c in start..end {
            let next = if c + 1 == end { start } else { c + 1 };
            let (a, b) = (corner_verts[c], corner_verts[next]);
            if a == b {
                return Err(MeshError::RepeatedCornerVertex { corner: c });
            }
            let key = if a < b { (a, b) } else { (b, a) };
            let id = match seen.get(&key) {
                Some(&id) => id,
                None => {
                    let id = edges.len() as u32;
                    edges.push([a, b]);
                    seen.insert(key, id);
                    id
                }
            };
            corner_edges[c] = id;
        }
    }
    Ok((edges, corner_edges))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad() -> Mesh {
        Mesh::from_faces(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            vec![0, 4],
            vec![0, 1, 2, 3],
        )
        .unwrap()
    }

    fn two_triangles() -> Mesh {
        Mesh::from_triangles(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            &[0, 1, 2, 0, 2, 3],
        )
        .unwrap()
    }

    #[test]
    fn empty_mesh_is_valid_and_counts_are_zero() {
        let m = Mesh::new();
        assert_eq!(
            (
                m.vert_count(),
                m.edge_count(),
                m.face_count(),
                m.corner_count()
            ),
            (0, 0, 0, 0)
        );
        assert_eq!(m.face_offsets(), &[0]);
        m.validate().unwrap();
    }

    #[test]
    fn quad_derives_four_edges_and_matching_corner_edges() {
        let m = quad();
        assert_eq!(
            (
                m.vert_count(),
                m.edge_count(),
                m.face_count(),
                m.corner_count()
            ),
            (4, 4, 1, 4)
        );
        assert_eq!(m.edges(), &[[0, 1], [1, 2], [2, 3], [3, 0]]);
        assert_eq!(m.corner_edges(), &[0, 1, 2, 3]);
        assert_eq!(m.face_corners(0), 0..4);
        assert_eq!(m.face_verts(0), &[0, 1, 2, 3]);
        m.validate().unwrap();
    }

    #[test]
    fn shared_diagonal_is_one_edge() {
        let m = two_triangles();
        // 4 outer edges + 1 diagonal.
        assert_eq!(m.edge_count(), 5);
        // The diagonal 0-2 is walked first by face 0 (as 2->0) and again by face 1 (as 0->2).
        let d0 = m.corner_edges()[2];
        let d1 = m.corner_edges()[3];
        assert_eq!(d0, d1);
        assert_eq!(m.edges()[d0 as usize], [2, 0]);
        m.validate().unwrap();
    }

    #[test]
    fn ngon_faces_have_per_face_corner_ranges() {
        let m = Mesh::from_faces(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.5, 1.5, 0.0],
                [0.0, 1.0, 0.0],
                [2.0, 0.0, 0.0],
            ],
            vec![0, 5, 8],
            vec![0, 1, 2, 3, 4, 1, 5, 2],
        )
        .unwrap();
        assert_eq!(m.face_count(), 2);
        assert_eq!(m.face_corners(0), 0..5);
        assert_eq!(m.face_corners(1), 5..8);
        assert_eq!(m.face_verts(1), &[1, 5, 2]);
        m.validate().unwrap();
    }

    #[test]
    fn from_faces_rejects_bad_input() {
        let p = || vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert_eq!(
            Mesh::from_faces(p(), vec![], vec![]).unwrap_err(),
            MeshError::EmptyOffsets
        );
        assert_eq!(
            Mesh::from_faces(p(), vec![1, 4], vec![0, 1, 2]).unwrap_err(),
            MeshError::OffsetsDoNotStartAtZero
        );
        assert_eq!(
            Mesh::from_faces(p(), vec![0, 3, 2], vec![0, 1, 2]).unwrap_err(),
            MeshError::OffsetsNotMonotonic { face: 1 }
        );
        assert_eq!(
            Mesh::from_faces(p(), vec![0, 2], vec![0, 1]).unwrap_err(),
            MeshError::FaceTooSmall {
                face: 0,
                corners: 2
            }
        );
        assert_eq!(
            Mesh::from_faces(p(), vec![0, 3], vec![0, 1, 2, 0]).unwrap_err(),
            MeshError::OffsetsEndMismatch {
                last: 3,
                corners: 4
            }
        );
        assert_eq!(
            Mesh::from_faces(p(), vec![0, 3], vec![0, 1, 3]).unwrap_err(),
            MeshError::VertexIndexOutOfRange {
                corner: 2,
                index: 3,
                verts: 3
            }
        );
        assert_eq!(
            Mesh::from_faces(p(), vec![0, 3], vec![0, 0, 1]).unwrap_err(),
            MeshError::RepeatedCornerVertex { corner: 0 }
        );
        // A face that closes on itself: last corner equals the first.
        assert_eq!(
            Mesh::from_faces(p(), vec![0, 3], vec![0, 1, 0]).unwrap_err(),
            MeshError::RepeatedCornerVertex { corner: 2 }
        );
        assert_eq!(
            Mesh::from_faces(
                vec![[f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                vec![0, 3],
                vec![0, 1, 2]
            )
            .unwrap_err(),
            MeshError::NonFinitePosition { vertex: 0 }
        );
        assert_eq!(
            Mesh::from_faces(
                vec![[0.0, f32::INFINITY, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                vec![0, 3],
                vec![0, 1, 2]
            )
            .unwrap_err(),
            MeshError::NonFinitePosition { vertex: 0 }
        );
    }

    #[test]
    fn from_triangles_rejects_a_ragged_index_list() {
        let p = vec![[0.0; 3]; 3];
        assert!(matches!(
            Mesh::from_triangles(p, &[0, 1, 2, 0]),
            Err(MeshError::LengthMismatch { .. })
        ));
    }

    #[test]
    fn from_raw_parts_validates_every_array() {
        let pos = || vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let ok = Mesh::from_raw_parts(
            pos(),
            vec![[0, 1], [1, 2], [2, 0]],
            vec![0, 3],
            vec![0, 1, 2],
            vec![0, 1, 2],
        );
        assert!(ok.is_ok());
        // Edge vertex out of range.
        assert_eq!(
            Mesh::from_raw_parts(
                pos(),
                vec![[0, 9], [1, 2], [2, 0]],
                vec![0, 3],
                vec![0, 1, 2],
                vec![0, 1, 2]
            )
            .unwrap_err(),
            MeshError::EdgeVertexOutOfRange {
                edge: 0,
                index: 9,
                verts: 3
            }
        );
        // Degenerate edge.
        assert_eq!(
            Mesh::from_raw_parts(
                pos(),
                vec![[1, 1], [1, 2], [2, 0]],
                vec![0, 3],
                vec![0, 1, 2],
                vec![0, 1, 2]
            )
            .unwrap_err(),
            MeshError::DegenerateEdge { edge: 0 }
        );
        // corner_edges too short.
        assert_eq!(
            Mesh::from_raw_parts(
                pos(),
                vec![[0, 1], [1, 2], [2, 0]],
                vec![0, 3],
                vec![0, 1, 2],
                vec![0, 1]
            )
            .unwrap_err(),
            MeshError::LengthMismatch {
                what: "corner_edges",
                expected: 3,
                got: 2
            }
        );
        // Corner edge index out of range.
        assert_eq!(
            Mesh::from_raw_parts(
                pos(),
                vec![[0, 1], [1, 2], [2, 0]],
                vec![0, 3],
                vec![0, 1, 2],
                vec![0, 1, 7]
            )
            .unwrap_err(),
            MeshError::EdgeIndexOutOfRange {
                corner: 2,
                index: 7,
                edges: 3
            }
        );
        // Corner edge joins the wrong vertices.
        assert_eq!(
            Mesh::from_raw_parts(
                pos(),
                vec![[0, 1], [1, 2], [2, 0]],
                vec![0, 3],
                vec![0, 1, 2],
                vec![1, 0, 2]
            )
            .unwrap_err(),
            MeshError::CornerEdgeMismatch { corner: 0 }
        );
        // An edge may be stored in either vertex order.
        assert!(Mesh::from_raw_parts(
            pos(),
            vec![[1, 0], [2, 1], [0, 2]],
            vec![0, 3],
            vec![0, 1, 2],
            vec![0, 1, 2]
        )
        .is_ok());
    }

    #[test]
    fn validate_catches_attribute_length_after_the_fact() {
        let mut m = quad();
        m.add_attribute("w", Domain::Vertex, AttrData::from_f32(vec![0.0; 4]))
            .unwrap();
        m.validate().unwrap();
        // Break it behind the API's back.
        m.attributes.get_mut("w").unwrap().data = AttrData::from_f32(vec![0.0; 3]);
        assert_eq!(
            m.validate().unwrap_err(),
            MeshError::LengthMismatch {
                what: "attribute",
                expected: 4,
                got: 3
            }
        );
    }

    #[test]
    fn add_attribute_checks_length_name_and_reserved_types() {
        let mut m = quad();
        // Wrong length.
        assert_eq!(
            m.add_attribute("w", Domain::Vertex, AttrData::from_f32(vec![0.0; 3]))
                .unwrap_err(),
            MeshError::LengthMismatch {
                what: "attribute",
                expected: 4,
                got: 3
            }
        );
        m.add_attribute("w", Domain::Vertex, AttrData::from_f32(vec![0.0; 4]))
            .unwrap();
        // Names are unique across domains.
        assert_eq!(
            m.add_attribute("w", Domain::Face, AttrData::from_f32(vec![0.0; 1]))
                .unwrap_err(),
            MeshError::AttributeExists("w".into())
        );
        // Reserved names: wrong domain, wrong type, right.
        assert_eq!(
            m.add_attribute(
                UV_MAP,
                Domain::Vertex,
                AttrData::from_f32x2(vec![[0.0; 2]; 4])
            )
            .unwrap_err(),
            MeshError::BadBuiltinAttribute { name: UV_MAP }
        );
        assert_eq!(
            m.add_attribute(
                UV_MAP,
                Domain::Corner,
                AttrData::from_f32x3(vec![[0.0; 3]; 4])
            )
            .unwrap_err(),
            MeshError::BadBuiltinAttribute { name: UV_MAP }
        );
        m.add_attribute(
            UV_MAP,
            Domain::Corner,
            AttrData::from_f32x2(vec![[0.0; 2]; 4]),
        )
        .unwrap();
        assert_eq!(
            m.add_attribute(
                SHARP_FACE,
                Domain::Vertex,
                AttrData::from_bool(vec![false; 4])
            )
            .unwrap_err(),
            MeshError::BadBuiltinAttribute { name: SHARP_FACE }
        );
        m.add_attribute(SHARP_FACE, Domain::Face, AttrData::from_bool(vec![true]))
            .unwrap();
        assert_eq!(
            m.add_attribute(MATERIAL_INDEX, Domain::Face, AttrData::from_u32(vec![0]))
                .unwrap_err(),
            MeshError::BadBuiltinAttribute {
                name: MATERIAL_INDEX
            }
        );
        m.add_attribute(MATERIAL_INDEX, Domain::Face, AttrData::from_i32(vec![0]))
            .unwrap();
        // Colour is allowed on vertex or corner, not on face.
        assert_eq!(
            m.add_attribute(COLOR, Domain::Face, AttrData::from_f32x4(vec![[0.0; 4]; 1]))
                .unwrap_err(),
            MeshError::BadBuiltinAttribute { name: COLOR }
        );
        m.add_attribute(
            COLOR,
            Domain::Vertex,
            AttrData::from_f32x4(vec![[0.0; 4]; 4]),
        )
        .unwrap();
        m.validate().unwrap();
        // The attribute list is in name order.
        let names: Vec<&str> = m.attributes().map(|(n, _)| n).collect();
        assert_eq!(
            names,
            vec!["color", "material_index", "sharp_face", "uv_map", "w"]
        );
    }

    #[test]
    fn validate_checks_reserved_names_too() {
        let mut m = quad();
        m.attributes.insert(
            UV_MAP.to_string(),
            Attribute {
                domain: Domain::Vertex,
                data: AttrData::from_f32x2(vec![[0.0; 2]; 4]),
            },
        );
        assert_eq!(
            m.validate().unwrap_err(),
            MeshError::BadBuiltinAttribute { name: UV_MAP }
        );
    }

    #[test]
    fn domain_sizes() {
        let m = two_triangles();
        assert_eq!(m.domain_size(Domain::Vertex), 4);
        assert_eq!(m.domain_size(Domain::Edge), 5);
        assert_eq!(m.domain_size(Domain::Face), 2);
        assert_eq!(m.domain_size(Domain::Corner), 6);
    }

    #[test]
    fn remove_attribute_returns_it_and_bumps_the_version_only_when_it_existed() {
        let mut m = quad();
        m.add_attribute("w", Domain::Vertex, AttrData::from_f32(vec![1.0; 4]))
            .unwrap();
        let v = m.version();
        assert!(m.remove_attribute("nope").is_none());
        assert_eq!(m.version(), v);
        let a = m.remove_attribute("w").unwrap();
        assert_eq!(a.domain, Domain::Vertex);
        assert!(m.version() > v);
        assert!(m.attribute("w").is_none());
    }

    #[test]
    fn clone_shares_everything_and_gets_a_new_id() {
        let mut a = quad();
        a.add_attribute("w", Domain::Vertex, AttrData::from_f32(vec![1.0; 4]))
            .unwrap();
        let b = a.clone();
        assert_ne!(a.id(), b.id());
        assert_eq!(a.version(), b.version());
        assert!(a.shares_positions_with(&b));
        assert!(a.shares_topology_with(&b));
        assert!(a
            .attribute("w")
            .unwrap()
            .data
            .shares_storage_with(&b.attribute("w").unwrap().data));
    }

    #[test]
    fn editing_positions_unshares_only_positions() {
        let a = quad();
        let mut b = a.clone();
        b.set_position(2, Vec3::new(5.0, 5.0, 5.0));
        assert!(!a.shares_positions_with(&b));
        assert!(a.shares_topology_with(&b));
        assert_eq!(a.positions()[2], [1.0, 1.0, 0.0]);
        assert_eq!(b.positions()[2], [5.0, 5.0, 5.0]);
        assert_eq!(a.version() + 1, b.version());
    }

    #[test]
    fn editing_an_attribute_unshares_only_that_attribute() {
        let mut a = quad();
        a.add_attribute("w", Domain::Vertex, AttrData::from_f32(vec![0.0; 4]))
            .unwrap();
        a.add_attribute("z", Domain::Vertex, AttrData::from_f32(vec![0.0; 4]))
            .unwrap();
        let mut b = a.clone();
        b.attribute_data_mut("w").unwrap().as_f32_mut().unwrap()[1] = 3.0;
        assert!(!a
            .attribute("w")
            .unwrap()
            .data
            .shares_storage_with(&b.attribute("w").unwrap().data));
        assert!(a
            .attribute("z")
            .unwrap()
            .data
            .shares_storage_with(&b.attribute("z").unwrap().data));
        assert!(a.shares_positions_with(&b));
        assert_eq!(a.attribute("w").unwrap().data.as_f32().unwrap()[1], 0.0);
        assert_eq!(b.attribute("w").unwrap().data.as_f32().unwrap()[1], 3.0);
        // Asking for a missing attribute does not bump the version.
        let v = b.version();
        assert!(b.attribute_data_mut("missing").is_none());
        assert_eq!(b.version(), v);
    }

    #[test]
    fn every_write_bumps_the_version() {
        let mut m = quad();
        let v0 = m.version();
        m.positions_mut();
        let v1 = m.version();
        assert!(v1 > v0);
        m.set_position(0, Vec3::new(0.0, 0.0, 1.0));
        let v2 = m.version();
        assert!(v2 > v1);
        m.transform(&Mat4::IDENTITY);
        assert!(m.version() > v2);
        // Reads do not.
        let v3 = m.version();
        let _ = m.positions();
        let _ = m.position(0);
        let _ = m.validate();
        assert_eq!(m.version(), v3);
    }

    #[test]
    fn transform_moves_every_vertex() {
        let mut m = quad();
        m.transform(&Mat4::from_cols(
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [10.0, 20.0, 30.0, 1.0],
        ));
        assert_eq!(m.positions()[0], [10.0, 20.0, 30.0]);
        assert_eq!(m.positions()[2], [11.0, 21.0, 30.0]);
    }

    #[test]
    fn ids_are_unique() {
        let a = Mesh::new();
        let b = Mesh::new();
        assert_ne!(a.id(), b.id());
        assert!(GeomId::next() > b.id());
    }

    #[test]
    fn error_messages_name_the_problem() {
        let s = MeshError::FaceTooSmall {
            face: 4,
            corners: 2,
        }
        .to_string();
        assert!(s.contains("face 4") && s.contains('2'));
        let s = MeshError::AttributeExists("x".into()).to_string();
        assert!(s.contains("\"x\""));
    }
}
