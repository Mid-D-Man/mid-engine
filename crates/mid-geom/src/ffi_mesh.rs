// crates/mid-geom/src/ffi_mesh.rs
// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "ffi_mesh.rs"
// ============================================================================
//! C API for the mesh module: `Mesh`, `Instances` and a GPU-streams snapshot as opaque handles.
//!
//! The by-value shape exports (`mid_aabb_*`, `mid_ray3_*`, ...) stay in [`crate::ffi`]. This file
//! is the part that needs heap objects.
//!
//! # Conventions (the same as `mid-ecs` and `mid-net`)
//!
//! * Names are `mid_<type>_<op>`. The handle types are [`MidMesh`], [`MidInstances`] and
//!   [`MidGpuStreams`]; each is made by this library and freed by its own `*_free` exactly once.
//!   `*_free(NULL)` is a no-op.
//! * A function that can fail returns an `i32`: [`MidGeomStatus::Ok`] (`0`) or a negative error.
//!   A yes/no query that is not an error (`bounds`, `raycast`, `instances_bounds`) returns `1`
//!   for yes and `0` for no.
//! * Every pointer argument is null-checked and every body runs inside `catch_unwind`, so a
//!   panic becomes [`MidGeomStatus::InternalPanic`] (or NULL / `0` for a function that returns a
//!   pointer or a number) and never unwinds into C.
//! * Matrices are 16 `f32`, column-major (x axis first), the layout of
//!   [`Instances::matrices_flat`]. Boxes and rays use the `CAABB` / `CRay3` types of
//!   [`crate::ffi`], passed by pointer. A matrix, box or ray with a NaN or infinity in it is
//!   refused with [`MidGeomStatus::InvalidArgument`].
//! * Reading data out of a mesh copies it into a buffer the caller owns ("copy-out"): pass a NULL
//!   buffer to learn the element count (written to `*count`), then call again with a buffer that
//!   holds at least that many elements. No function hands out a pointer into a live mesh.
//!   The one exception is [`MidGpuStreams`], a snapshot that owns its buffers: the pointers in
//!   its [`MidGpuStreamsView`] stay valid until `mid_gpu_streams_free`.
//! * Threads: a call that takes a `const` handle only reads it, so any number of them can run at
//!   once on one handle. A call that takes a non-const handle needs the handle to itself.
//!
//! # Safety contract (every `unsafe fn` here)
//!
//! A pointer argument is either NULL (where the function says NULL is allowed, or it returns
//! `NullPointer`) or valid and aligned for the type it points to, and for as many elements as the
//! matching count argument says. A handle pointer is NULL or a live handle from this library that
//! was not freed. Each function's own `# Safety` note names only what is specific to it.

use std::os::raw::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;
use std::sync::OnceLock;

use mid_math::{Mat4, Vec3};

use crate::d3::mesh::primitives;
use crate::ffi::{CRay3, CAABB};
use crate::{
    Frustum, GpuIndices, GpuMeshStreams, Instances, Mesh, MeshError, MeshHit, Ray3, RayCastOptions,
    Triangulation, AABB,
};

// ═══════════════════════════════════════════════════════════════════════════
//  Status codes and the panic guard
// ═══════════════════════════════════════════════════════════════════════════

/// Status codes. `Ok` is always `0`; every error is negative. The numbers `-1`, `-3` and `-5`
/// mean the same as in `MidEcsStatus` and `MidNetStatus`; the others are this library's own.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MidGeomStatus {
    Ok = 0,
    /// A required pointer was NULL (a handle, a buffer that must exist, an out parameter).
    NullPointer = -1,
    /// A value that cannot mean anything: a NaN or infinity in a matrix, box or ray, a zero
    /// ray direction, a count whose byte size overflows.
    InvalidArgument = -2,
    /// Something inside this crate panicked. Should never happen for input that follows each
    /// function's contract; it exists so C gets a defined code instead of an unwind.
    InternalPanic = -3,
    /// The arrays given to a mesh constructor do not describe a valid mesh. The reason is in
    /// the constructor's `err` buffer when one was passed.
    InvalidMesh = -4,
    /// A non-NULL output buffer is smaller than the element count. Nothing was written; the real
    /// count is in `*count` when `count` was passed.
    BufferTooSmall = -5,
    /// An index past the end (an instance index).
    OutOfRange = -6,
}

const OK: i32 = MidGeomStatus::Ok as i32;
const NULL_POINTER: i32 = MidGeomStatus::NullPointer as i32;
const INVALID_ARGUMENT: i32 = MidGeomStatus::InvalidArgument as i32;
const INTERNAL_PANIC: i32 = MidGeomStatus::InternalPanic as i32;
const INVALID_MESH: i32 = MidGeomStatus::InvalidMesh as i32;
const BUFFER_TOO_SMALL: i32 = MidGeomStatus::BufferTooSmall as i32;
const OUT_OF_RANGE: i32 = MidGeomStatus::OutOfRange as i32;

/// Runs `f`, returning `on_panic` if it panics.
fn guarded<T>(on_panic: T, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(on_panic)
}

/// [`guarded`] for a function that returns a status.
fn ffi_guard(f: impl FnOnce() -> i32) -> i32 {
    guarded(INTERNAL_PANIC, f)
}

// ═══════════════════════════════════════════════════════════════════════════
//  Handles
// ═══════════════════════════════════════════════════════════════════════════

/// Opaque handle to a [`Mesh`].
///
/// Besides the mesh it keeps the mesh's triangulation, made the first time something needs it
/// (`mid_mesh_triangulate`, `mid_mesh_raycast`) and thrown away by the one call that edits the
/// mesh (`mid_mesh_transform`). That makes the second ray cast against a mesh cost the cast, not
/// the cast plus a triangulation.
pub struct MidMesh {
    mesh: Mesh,
    tris: OnceLock<Triangulation>,
}

impl MidMesh {
    fn new(mesh: Mesh) -> Self {
        MidMesh {
            mesh,
            tris: OnceLock::new(),
        }
    }

    fn triangulation(&self) -> &Triangulation {
        self.tris.get_or_init(|| self.mesh.triangulate())
    }

    /// Wraps a Rust `Mesh` in a heap handle, the same allocation the `mid_mesh_new_*` functions
    /// make. `#[doc(hidden)]` and `pub` so `benches/ffi_mesh_overhead.rs`, an external crate, can
    /// build a mesh with the typed API and then drive the very same mesh through the `extern "C"`
    /// functions. Free the result with `mid_mesh_free`.
    #[doc(hidden)]
    pub fn from_mesh(mesh: Mesh) -> *mut MidMesh {
        Box::into_raw(Box::new(MidMesh::new(mesh)))
    }

    /// The wrapped mesh, for the Rust-side half of an FFI-vs-Rust comparison.
    #[doc(hidden)]
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }
}

/// Opaque handle to an [`Instances`] list.
pub struct MidInstances(Instances);

impl MidInstances {
    /// See [`MidMesh::from_mesh`]. Free the result with `mid_instances_free`.
    #[doc(hidden)]
    pub fn from_instances(instances: Instances) -> *mut MidInstances {
        Box::into_raw(Box::new(MidInstances(instances)))
    }

    /// The wrapped list, for the Rust-side half of an FFI-vs-Rust comparison.
    #[doc(hidden)]
    pub fn instances(&self) -> &Instances {
        &self.0
    }
}

/// Opaque handle to a snapshot of a mesh's GPU streams. It owns its buffers; read them through
/// [`mid_gpu_streams_view`]. It does not follow later edits to the mesh it came from.
pub struct MidGpuStreams(GpuMeshStreams);

/// The result of one ray cast. 48 bytes, all 4-byte fields, so no padding on any target.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MidMeshHit {
    /// Distance along the ray (the ray's direction is normalised, so this is a distance).
    pub t: f32,
    /// The hit point.
    pub point: [f32; 3],
    /// The unit geometric normal of the triangle hit, following its winding.
    pub normal: [f32; 3],
    /// The face that was hit.
    pub face: u32,
    /// The triangle that was hit: an index into `mid_mesh_triangulate`'s output.
    pub triangle: u32,
    /// Barycentric weights of the hit for the triangle's three corners.
    pub barycentric: [f32; 3],
}

impl From<MeshHit> for MidMeshHit {
    fn from(h: MeshHit) -> Self {
        MidMeshHit {
            t: h.t,
            point: h.point,
            normal: h.normal,
            face: h.face,
            triangle: h.triangle,
            barycentric: h.barycentric,
        }
    }
}

/// What a [`MidGpuStreams`] holds. The pointers point into the snapshot and stay valid until
/// `mid_gpu_streams_free`. An empty stream has a NULL pointer; `uvs` is NULL when the mesh has no
/// `uv_map`. `positions` and `normals` hold `vertex_count * 3` floats, `uvs` holds
/// `vertex_count * 2`, and `indices` holds `index_count` indices of `index_size` bytes (2 or 4).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MidGpuStreamsView {
    /// The id of the mesh the streams came from (`mid_mesh_id` at that time).
    pub id: u64,
    /// The mesh's version when the streams were made; if `mid_mesh_version` differs now, take a
    /// new snapshot.
    pub version: u64,
    /// Number of GPU vertices.
    pub vertex_count: usize,
    /// Number of indices (three per triangle).
    pub index_count: usize,
    /// Bytes per index: 2 or 4.
    pub index_size: u32,
    /// Always 0; keeps the struct free of hidden padding.
    pub _reserved: u32,
    /// Per vertex, `x y z`.
    pub positions: *const f32,
    /// Per vertex, a unit normal `x y z`.
    pub normals: *const f32,
    /// Per vertex, `u v`, or NULL.
    pub uvs: *const f32,
    /// The index list, `uint16_t` or `uint32_t` according to `index_size`.
    pub indices: *const c_void,
}

// ═══════════════════════════════════════════════════════════════════════════
//  Argument helpers
// ═══════════════════════════════════════════════════════════════════════════

/// `n` elements at `p` as a slice. An empty slice needs no pointer.
///
/// # Safety
/// `p` must be valid and aligned for `n` reads when `n > 0`.
unsafe fn slice_of<'a, T>(p: *const T, n: usize) -> Result<&'a [T], i32> {
    if n == 0 {
        return Ok(&[]);
    }
    if p.is_null() {
        return Err(NULL_POINTER);
    }
    match n.checked_mul(std::mem::size_of::<T>()) {
        Some(bytes) if bytes <= isize::MAX as usize => Ok(slice::from_raw_parts(p, n)),
        _ => Err(INVALID_ARGUMENT),
    }
}

/// `n` vertex positions from `3 * n` floats.
unsafe fn read_positions(p: *const f32, n: usize) -> Result<Vec<[f32; 3]>, i32> {
    let floats = n.checked_mul(3).ok_or(INVALID_ARGUMENT)?;
    let s = slice_of(p, floats)?;
    Ok(s.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
}

/// Sixteen floats, column-major, as a matrix.
fn mat_from_slice(a: &[f32]) -> Mat4 {
    Mat4::from_cols(
        [a[0], a[1], a[2], a[3]],
        [a[4], a[5], a[6], a[7]],
        [a[8], a[9], a[10], a[11]],
        [a[12], a[13], a[14], a[15]],
    )
}

/// One matrix from 16 floats; refuses NULL and non-finite values.
unsafe fn read_mat4(m: *const f32) -> Result<Mat4, i32> {
    if m.is_null() {
        return Err(NULL_POINTER);
    }
    let a = slice::from_raw_parts(m, 16);
    if a.iter().any(|v| !v.is_finite()) {
        return Err(INVALID_ARGUMENT);
    }
    Ok(mat_from_slice(a))
}

/// One box; refuses NULL and non-finite values.
unsafe fn read_aabb(p: *const CAABB) -> Result<AABB, i32> {
    let c = p.as_ref().ok_or(NULL_POINTER)?;
    let v = [c.min.x, c.min.y, c.min.z, c.max.x, c.max.y, c.max.z];
    if v.iter().any(|x| !x.is_finite()) {
        return Err(INVALID_ARGUMENT);
    }
    Ok(AABB::from(*c))
}

/// Writes `msg` into `err` as a NUL-terminated string, cut to fit (on a character boundary).
/// Does nothing when `err` is NULL or `err_len` is 0.
unsafe fn write_err(err: *mut c_char, err_len: usize, msg: &str) {
    if err.is_null() || err_len == 0 {
        return;
    }
    let mut n = msg.len().min(err_len - 1);
    while !msg.is_char_boundary(n) {
        n -= 1;
    }
    ptr::copy_nonoverlapping(msg.as_ptr(), err as *mut u8, n);
    *err.add(n) = 0;
}

/// `[[T; N]]` as `[T]`: the two have the same layout.
fn flatten<T, const N: usize>(v: &[[T; N]]) -> &[T] {
    // SAFETY: an array of arrays is `v.len() * N` consecutive `T`s with no padding between.
    unsafe { slice::from_raw_parts(v.as_ptr() as *const T, v.len() * N) }
}

/// `src` has `per` scalars per element. Sets `*count` (when given) to the element count; with a
/// NULL `out` that is all it does; otherwise copies everything or, when `cap` elements is too
/// few, nothing.
unsafe fn copy_out<T: Copy>(
    src: &[T],
    per: usize,
    out: *mut T,
    cap: usize,
    count: *mut usize,
) -> i32 {
    let n = src.len() / per;
    if !count.is_null() {
        *count = n;
    }
    if out.is_null() {
        return OK;
    }
    if cap < n {
        return BUFFER_TOO_SMALL;
    }
    ptr::copy_nonoverlapping(src.as_ptr(), out, src.len());
    OK
}

/// [`copy_out`] for three-float elements that have to be computed first: the count is known
/// without the work, so a size query or a too-small buffer never pays for it.
unsafe fn copy_computed(
    n: usize,
    out: *mut f32,
    cap: usize,
    count: *mut usize,
    compute: impl FnOnce() -> Vec<[f32; 3]>,
) -> i32 {
    if out.is_null() || cap < n {
        if !count.is_null() {
            *count = n;
        }
        return if out.is_null() { OK } else { BUFFER_TOO_SMALL };
    }
    let v = compute();
    copy_out(flatten(&v), 3, out, cap, count)
}

/// A getter: `default` for a NULL handle or a panic.
unsafe fn getter<T: Copy>(mesh: *const MidMesh, default: T, f: impl FnOnce(&MidMesh) -> T) -> T {
    guarded(default, || match mesh.as_ref() {
        Some(m) => f(m),
        None => default,
    })
}

fn ptr_or_null<T>(v: &[T]) -> *const T {
    if v.is_empty() {
        ptr::null()
    } else {
        v.as_ptr()
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  Mesh: making and freeing
// ═══════════════════════════════════════════════════════════════════════════

fn new_handle(f: impl FnOnce() -> Mesh) -> *mut MidMesh {
    guarded(ptr::null_mut(), || MidMesh::from_mesh(f()))
}

/// A mesh with no vertices, edges or faces. NULL only if something panicked.
#[no_mangle]
pub extern "C" fn mid_mesh_new_empty() -> *mut MidMesh {
    new_handle(Mesh::new)
}

/// A flat grid in the XZ plane facing +Y; see [`primitives::grid`]. Sizes are taken as absolute
/// values (a NaN or infinity counts as 0); cell counts are clamped to `1..=16384`.
#[no_mangle]
pub extern "C" fn mid_mesh_new_grid(
    size_x: f32,
    size_z: f32,
    cells_x: u32,
    cells_z: u32,
) -> *mut MidMesh {
    new_handle(|| primitives::grid(size_x, size_z, cells_x, cells_z))
}

/// A single quad in the XZ plane facing +Y; see [`primitives::plane`].
#[no_mangle]
pub extern "C" fn mid_mesh_new_plane(size_x: f32, size_z: f32) -> *mut MidMesh {
    new_handle(|| primitives::plane(size_x, size_z))
}

/// A box of 8 vertices and 6 quads; see [`primitives::cuboid`].
#[no_mangle]
pub extern "C" fn mid_mesh_new_cuboid(size_x: f32, size_y: f32, size_z: f32) -> *mut MidMesh {
    new_handle(|| primitives::cuboid(Vec3::new(size_x, size_y, size_z)))
}

/// A UV sphere; see [`primitives::uv_sphere`]. `segments` is clamped to `3..=16384`, `rings` to
/// `2..=16384`.
#[no_mangle]
pub extern "C" fn mid_mesh_new_uv_sphere(radius: f32, segments: u32, rings: u32) -> *mut MidMesh {
    new_handle(|| primitives::uv_sphere(radius, segments, rings))
}

/// A capsule along Y; see [`primitives::capsule`]. `rings` is clamped to `1..=16384`.
#[no_mangle]
pub extern "C" fn mid_mesh_new_capsule(
    radius: f32,
    height: f32,
    segments: u32,
    rings: u32,
) -> *mut MidMesh {
    new_handle(|| primitives::capsule(radius, height, segments, rings))
}

/// A cylinder along Y, with flat end caps when `caps` is true; see [`primitives::cylinder`].
#[no_mangle]
pub extern "C" fn mid_mesh_new_cylinder(
    radius: f32,
    height: f32,
    segments: u32,
    caps: bool,
) -> *mut MidMesh {
    new_handle(|| primitives::cylinder(radius, height, segments, caps))
}

/// Writes the outcome of a constructor into `*out` / `err`.
unsafe fn finish_build(
    built: Result<Mesh, MeshError>,
    out: *mut *mut MidMesh,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    match built {
        Ok(mesh) => {
            *out = MidMesh::from_mesh(mesh);
            OK
        }
        Err(e) => {
            write_err(err, err_len, &e.to_string());
            INVALID_MESH
        }
    }
}

/// Builds a triangle mesh from `vert_count * 3` position floats and `index_count` vertex indices
/// (three per triangle). Edges are derived. On success `*out` is a new handle; on any error it is
/// NULL.
///
/// `err` (may be NULL) receives a NUL-terminated message of at most `err_len` bytes: empty on
/// success, the reason on [`MidGeomStatus::InvalidMesh`].
///
/// # Safety
/// `positions` holds `vert_count * 3` floats and `indices` holds `index_count` values (either
/// may be NULL when its count is 0); `out` is a valid pointer; `err` is NULL or has room for
/// `err_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_from_triangles(
    positions: *const f32,
    vert_count: usize,
    indices: *const u32,
    index_count: usize,
    out: *mut *mut MidMesh,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    ffi_guard(|| {
        if out.is_null() {
            return NULL_POINTER;
        }
        *out = ptr::null_mut();
        write_err(err, err_len, "");
        let pos = match read_positions(positions, vert_count) {
            Ok(v) => v,
            Err(s) => return s,
        };
        let idx = match slice_of(indices, index_count) {
            Ok(s) => s,
            Err(s) => return s,
        };
        finish_build(Mesh::from_triangles(pos, idx), out, err, err_len)
    })
}

/// Builds a mesh of any faces (n-gons included) from `vert_count * 3` position floats,
/// `offsets_len` face offsets (`face_count + 1` values starting at 0, the last one equal to
/// `corner_count`) and `corner_count` vertex indices. Edges are derived. Result and `err` as in
/// [`mid_mesh_from_triangles`].
///
/// # Safety
/// As [`mid_mesh_from_triangles`], with `face_offsets` holding `offsets_len` values and
/// `corner_verts` holding `corner_count` values.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_from_faces(
    positions: *const f32,
    vert_count: usize,
    face_offsets: *const u32,
    offsets_len: usize,
    corner_verts: *const u32,
    corner_count: usize,
    out: *mut *mut MidMesh,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    ffi_guard(|| {
        if out.is_null() {
            return NULL_POINTER;
        }
        *out = ptr::null_mut();
        write_err(err, err_len, "");
        let pos = match read_positions(positions, vert_count) {
            Ok(v) => v,
            Err(s) => return s,
        };
        let offsets = match slice_of(face_offsets, offsets_len) {
            Ok(s) => s.to_vec(),
            Err(s) => return s,
        };
        let corners = match slice_of(corner_verts, corner_count) {
            Ok(s) => s.to_vec(),
            Err(s) => return s,
        };
        finish_build(Mesh::from_faces(pos, offsets, corners), out, err, err_len)
    })
}

/// Frees a mesh handle. NULL is a safe no-op.
///
/// # Safety
/// `mesh` is NULL or a live handle; it is not used again.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_free(mesh: *mut MidMesh) {
    if !mesh.is_null() {
        guarded((), || drop(Box::from_raw(mesh)));
    }
}

/// A copy of the mesh that shares every column with it until one side is edited, with a new id.
/// NULL for a NULL mesh.
///
/// # Safety
/// `mesh` is NULL or a live handle.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_clone(mesh: *const MidMesh) -> *mut MidMesh {
    guarded(ptr::null_mut(), || match mesh.as_ref() {
        Some(m) => MidMesh::from_mesh(m.mesh.clone()),
        None => ptr::null_mut(),
    })
}

// ═══════════════════════════════════════════════════════════════════════════
//  Mesh: identity and counts
// ═══════════════════════════════════════════════════════════════════════════

/// The mesh's id (0 for NULL; real ids start at 1). A renderer keys its GPU buffers by it.
///
/// # Safety
/// `mesh` is NULL or a live handle.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_id(mesh: *const MidMesh) -> u64 {
    getter(mesh, 0, |m| m.mesh.id().0)
}

/// The mesh's version (0 for NULL; real versions start at 1). It goes up with every edit.
///
/// # Safety
/// `mesh` is NULL or a live handle.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_version(mesh: *const MidMesh) -> u64 {
    getter(mesh, 0, |m| m.mesh.version())
}

/// Number of vertices (0 for NULL).
///
/// # Safety
/// `mesh` is NULL or a live handle.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_vert_count(mesh: *const MidMesh) -> usize {
    getter(mesh, 0, |m| m.mesh.vert_count())
}

/// Number of edges (0 for NULL).
///
/// # Safety
/// `mesh` is NULL or a live handle.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_edge_count(mesh: *const MidMesh) -> usize {
    getter(mesh, 0, |m| m.mesh.edge_count())
}

/// Number of faces (0 for NULL).
///
/// # Safety
/// `mesh` is NULL or a live handle.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_face_count(mesh: *const MidMesh) -> usize {
    getter(mesh, 0, |m| m.mesh.face_count())
}

/// Number of face corners (0 for NULL).
///
/// # Safety
/// `mesh` is NULL or a live handle.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_corner_count(mesh: *const MidMesh) -> usize {
    getter(mesh, 0, |m| m.mesh.corner_count())
}

// ═══════════════════════════════════════════════════════════════════════════
//  Mesh: copy-out
// ═══════════════════════════════════════════════════════════════════════════

/// Copies the vertex positions: 3 floats per vertex, so `out` needs `3 * cap_verts` floats.
/// `*count` receives the vertex count. See the module docs for the NULL-buffer query.
///
/// # Safety
/// `out` is NULL or has room for `3 * cap_verts` floats; `count` is NULL or valid.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_copy_positions(
    mesh: *const MidMesh,
    out: *mut f32,
    cap_verts: usize,
    count: *mut usize,
) -> i32 {
    ffi_guard(|| match mesh.as_ref() {
        Some(m) => copy_out(flatten(m.mesh.positions()), 3, out, cap_verts, count),
        None => NULL_POINTER,
    })
}

/// Copies the edges: 2 vertex indices per edge, so `out` needs `2 * cap_edges` values.
///
/// # Safety
/// `out` is NULL or has room for `2 * cap_edges` values; `count` is NULL or valid.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_copy_edges(
    mesh: *const MidMesh,
    out: *mut u32,
    cap_edges: usize,
    count: *mut usize,
) -> i32 {
    ffi_guard(|| match mesh.as_ref() {
        Some(m) => copy_out(flatten(m.mesh.edges()), 2, out, cap_edges, count),
        None => NULL_POINTER,
    })
}

/// Copies the face offsets: `face_count + 1` values. Face `f` owns corners
/// `offsets[f]..offsets[f + 1]`. `*count` receives `face_count + 1`.
///
/// # Safety
/// `out` is NULL or has room for `cap` values; `count` is NULL or valid.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_copy_face_offsets(
    mesh: *const MidMesh,
    out: *mut u32,
    cap: usize,
    count: *mut usize,
) -> i32 {
    ffi_guard(|| match mesh.as_ref() {
        Some(m) => copy_out(m.mesh.face_offsets(), 1, out, cap, count),
        None => NULL_POINTER,
    })
}

/// Copies, per corner, the vertex it sits on.
///
/// # Safety
/// `out` is NULL or has room for `cap_corners` values; `count` is NULL or valid.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_copy_corner_verts(
    mesh: *const MidMesh,
    out: *mut u32,
    cap_corners: usize,
    count: *mut usize,
) -> i32 {
    ffi_guard(|| match mesh.as_ref() {
        Some(m) => copy_out(m.mesh.corner_verts(), 1, out, cap_corners, count),
        None => NULL_POINTER,
    })
}

/// Copies, per corner, the edge from this corner to the next corner of its face.
///
/// # Safety
/// `out` is NULL or has room for `cap_corners` values; `count` is NULL or valid.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_copy_corner_edges(
    mesh: *const MidMesh,
    out: *mut u32,
    cap_corners: usize,
    count: *mut usize,
) -> i32 {
    ffi_guard(|| match mesh.as_ref() {
        Some(m) => copy_out(m.mesh.corner_edges(), 1, out, cap_corners, count),
        None => NULL_POINTER,
    })
}

// ═══════════════════════════════════════════════════════════════════════════
//  Mesh: normals, triangulation, measures
// ═══════════════════════════════════════════════════════════════════════════

/// Computes and copies one unit normal per face: 3 floats per face.
///
/// # Safety
/// `out` is NULL or has room for `3 * cap_faces` floats; `count` is NULL or valid.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_copy_face_normals(
    mesh: *const MidMesh,
    out: *mut f32,
    cap_faces: usize,
    count: *mut usize,
) -> i32 {
    ffi_guard(|| match mesh.as_ref() {
        Some(m) => copy_computed(m.mesh.face_count(), out, cap_faces, count, || {
            m.mesh.face_normals()
        }),
        None => NULL_POINTER,
    })
}

/// Computes and copies one smooth (angle-weighted) normal per vertex: 3 floats per vertex.
///
/// # Safety
/// `out` is NULL or has room for `3 * cap_verts` floats; `count` is NULL or valid.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_copy_vertex_normals(
    mesh: *const MidMesh,
    out: *mut f32,
    cap_verts: usize,
    count: *mut usize,
) -> i32 {
    ffi_guard(|| match mesh.as_ref() {
        Some(m) => copy_computed(m.mesh.vert_count(), out, cap_verts, count, || {
            m.mesh.vertex_normals()
        }),
        None => NULL_POINTER,
    })
}

/// Computes and copies one normal per corner (flat on `sharp_face` faces, smooth elsewhere):
/// 3 floats per corner.
///
/// # Safety
/// `out` is NULL or has room for `3 * cap_corners` floats; `count` is NULL or valid.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_copy_corner_normals(
    mesh: *const MidMesh,
    out: *mut f32,
    cap_corners: usize,
    count: *mut usize,
) -> i32 {
    ffi_guard(|| match mesh.as_ref() {
        Some(m) => copy_computed(m.mesh.corner_count(), out, cap_corners, count, || {
            m.mesh.corner_normals()
        }),
        None => NULL_POINTER,
    })
}

/// Triangulates the mesh (ear clipping) and copies the result. `out_verts` receives 3 vertex
/// indices per triangle, `out_faces` the face each triangle came from; either may be NULL. With
/// both NULL it only reports the triangle count in `*count`. `cap_tris` is a count of triangles
/// for both buffers.
///
/// The triangulation is kept in the handle, so a later `mid_mesh_raycast` reuses it.
///
/// # Safety
/// `out_verts` is NULL or has room for `3 * cap_tris` values; `out_faces` is NULL or has room for
/// `cap_tris` values; `count` is NULL or valid.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_triangulate(
    mesh: *const MidMesh,
    out_verts: *mut u32,
    out_faces: *mut u32,
    cap_tris: usize,
    count: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let Some(m) = mesh.as_ref() else {
            return NULL_POINTER;
        };
        let tris = m.triangulation();
        let n = tris.len();
        if !count.is_null() {
            *count = n;
        }
        if out_verts.is_null() && out_faces.is_null() {
            return OK;
        }
        if cap_tris < n {
            return BUFFER_TOO_SMALL;
        }
        if !out_verts.is_null() {
            for i in 0..n {
                let v = tris.tri_verts(&m.mesh, i);
                ptr::copy_nonoverlapping(v.as_ptr(), out_verts.add(i * 3), 3);
            }
        }
        if !out_faces.is_null() {
            ptr::copy_nonoverlapping(tris.faces.as_ptr(), out_faces, n);
        }
        OK
    })
}

/// The mesh's bounding box: returns `1` and fills `*out` when the mesh has vertices, `0` (and
/// leaves `*out` alone) when it has none.
///
/// # Safety
/// `out` is a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_bounds(mesh: *const MidMesh, out: *mut CAABB) -> i32 {
    ffi_guard(|| {
        let Some(m) = mesh.as_ref() else {
            return NULL_POINTER;
        };
        if out.is_null() {
            return NULL_POINTER;
        }
        match m.mesh.bounds() {
            Some(b) => {
                *out = CAABB::from(b);
                1
            }
            None => 0,
        }
    })
}

/// Total area of all faces (0 for NULL).
///
/// # Safety
/// `mesh` is NULL or a live handle.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_surface_area(mesh: *const MidMesh) -> f32 {
    getter(mesh, 0.0, |m| m.mesh.surface_area())
}

/// Signed volume of the mesh (positive for a closed mesh wound counter-clockwise outward; 0 for
/// NULL).
///
/// # Safety
/// `mesh` is NULL or a live handle.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_signed_volume(mesh: *const MidMesh) -> f32 {
    getter(mesh, 0.0, |m| m.mesh.signed_volume())
}

/// Moves every vertex by the matrix (a point transform). The mesh's version goes up, its columns
/// are unshared from any clone, and its kept triangulation is thrown away. A non-finite matrix is
/// refused and nothing changes.
///
/// # Safety
/// `mesh` is NULL or a live handle that no other call is using; `m` points to 16 floats.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_transform(mesh: *mut MidMesh, m: *const f32) -> i32 {
    ffi_guard(|| {
        let Some(h) = mesh.as_mut() else {
            return NULL_POINTER;
        };
        let mat = match read_mat4(m) {
            Ok(mat) => mat,
            Err(s) => return s,
        };
        h.mesh.transform(&mat);
        // A triangulation of concave faces depends on the positions, so it cannot be kept.
        h.tris = OnceLock::new();
        OK
    })
}

// ═══════════════════════════════════════════════════════════════════════════
//  Mesh: ray cast
// ═══════════════════════════════════════════════════════════════════════════

/// Nearest hit of a ray on the mesh. Returns `1` and fills `*out` (when given) on a hit, `0` on a
/// miss.
///
/// The ray's direction is normalised here (it need not be a unit vector), so `t` is a distance;
/// a zero direction is refused. Hits farther than `max_t` are ignored (pass `INFINITY` for no
/// limit; NaN is refused). With `cull_backfaces`, triangles the ray meets from behind are
/// ignored. The first call on a mesh triangulates it, and the handle keeps the result.
///
/// # Safety
/// `ray` is a valid pointer; `out` is NULL or valid.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_raycast(
    mesh: *const MidMesh,
    ray: *const CRay3,
    max_t: f32,
    cull_backfaces: bool,
    out: *mut MidMeshHit,
) -> i32 {
    ffi_guard(|| {
        let Some(m) = mesh.as_ref() else {
            return NULL_POINTER;
        };
        let Some(r) = ray.as_ref() else {
            return NULL_POINTER;
        };
        let parts = [
            r.origin.x,
            r.origin.y,
            r.origin.z,
            r.direction.x,
            r.direction.y,
            r.direction.z,
        ];
        if max_t.is_nan() || parts.iter().any(|v| !v.is_finite()) {
            return INVALID_ARGUMENT;
        }
        let Some(ray3) = Ray3::new(
            Vec3::new(parts[0], parts[1], parts[2]),
            Vec3::new(parts[3], parts[4], parts[5]),
        ) else {
            return INVALID_ARGUMENT;
        };
        // A direction that is zero, too small or too large to normalise comes back as NaN, zero
        // or infinite (`Ray3::new` lets a NaN through), so the length must be finite and near 1;
        // a bare `(len - 1).abs() > eps` test would let a NaN length pass.
        let len_sq = ray3.direction.length_sq();
        if !len_sq.is_finite() || (len_sq - 1.0).abs() > 1e-3 {
            return INVALID_ARGUMENT;
        }
        let options = RayCastOptions {
            max_t,
            cull_backfaces,
        };
        match m.mesh.raycast_with(m.triangulation(), ray3, options) {
            Some(hit) => {
                if !out.is_null() {
                    *out = MidMeshHit::from(hit);
                }
                1
            }
            None => 0,
        }
    })
}

// ═══════════════════════════════════════════════════════════════════════════
//  GPU streams snapshot
// ═══════════════════════════════════════════════════════════════════════════

/// Triangulates the mesh and flattens it into GPU streams; `*out` receives a snapshot handle that
/// owns the streams (NULL on error). Read it with [`mid_gpu_streams_view`], free it with
/// [`mid_gpu_streams_free`]. Later edits to the mesh do not change the snapshot.
///
/// # Safety
/// `out` is a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn mid_mesh_gpu_streams(
    mesh: *const MidMesh,
    out: *mut *mut MidGpuStreams,
) -> i32 {
    ffi_guard(|| {
        if out.is_null() {
            return NULL_POINTER;
        }
        *out = ptr::null_mut();
        let Some(m) = mesh.as_ref() else {
            return NULL_POINTER;
        };
        *out = Box::into_raw(Box::new(MidGpuStreams(m.mesh.gpu_streams())));
        OK
    })
}

/// Fills `*out` with pointers into the snapshot. They stay valid until `mid_gpu_streams_free`.
///
/// # Safety
/// `out` is a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn mid_gpu_streams_view(
    streams: *const MidGpuStreams,
    out: *mut MidGpuStreamsView,
) -> i32 {
    ffi_guard(|| {
        let Some(s) = streams.as_ref() else {
            return NULL_POINTER;
        };
        if out.is_null() {
            return NULL_POINTER;
        }
        let g = &s.0;
        let (indices, index_size) = match &g.indices {
            GpuIndices::U16(v) => (ptr_or_null(v) as *const c_void, 2),
            GpuIndices::U32(v) => (ptr_or_null(v) as *const c_void, 4),
        };
        *out = MidGpuStreamsView {
            id: g.id.0,
            version: g.version,
            vertex_count: g.vertex_count,
            index_count: g.indices.len(),
            index_size,
            _reserved: 0,
            positions: ptr_or_null(&g.positions),
            normals: ptr_or_null(&g.normals),
            uvs: ptr_or_null(&g.uvs),
            indices,
        };
        OK
    })
}

/// Frees a snapshot. NULL is a safe no-op. Every pointer from its view is dead afterwards.
///
/// # Safety
/// `streams` is NULL or a live handle; it is not used again.
#[no_mangle]
pub unsafe extern "C" fn mid_gpu_streams_free(streams: *mut MidGpuStreams) {
    if !streams.is_null() {
        guarded((), || drop(Box::from_raw(streams)));
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  Instances
// ═══════════════════════════════════════════════════════════════════════════

fn new_instances(f: impl FnOnce() -> Instances) -> *mut MidInstances {
    guarded(ptr::null_mut(), || MidInstances::from_instances(f()))
}

/// An empty instance list. NULL only if something panicked.
#[no_mangle]
pub extern "C" fn mid_instances_new() -> *mut MidInstances {
    new_instances(Instances::new)
}

/// A list of `count` instances from `16 * count` floats (each a column-major matrix). On success
/// `*out` is a new handle; on error it is NULL. A non-finite matrix refuses the whole list.
///
/// # Safety
/// `matrices` holds `16 * count` floats (NULL when `count` is 0); `out` is a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn mid_instances_from_matrices(
    matrices: *const f32,
    count: usize,
    out: *mut *mut MidInstances,
) -> i32 {
    ffi_guard(|| {
        if out.is_null() {
            return NULL_POINTER;
        }
        *out = ptr::null_mut();
        let Some(floats) = count.checked_mul(16) else {
            return INVALID_ARGUMENT;
        };
        let s = match slice_of(matrices, floats) {
            Ok(s) => s,
            Err(e) => return e,
        };
        if s.iter().any(|v| !v.is_finite()) {
            return INVALID_ARGUMENT;
        }
        let mats: Vec<Mat4> = s.chunks_exact(16).map(mat_from_slice).collect();
        *out = MidInstances::from_instances(Instances::from_transforms(mats));
        OK
    })
}

/// A copy of the list that shares its columns until one side is edited, with a new id. NULL for a
/// NULL list.
///
/// # Safety
/// `inst` is NULL or a live handle.
#[no_mangle]
pub unsafe extern "C" fn mid_instances_clone(inst: *const MidInstances) -> *mut MidInstances {
    guarded(ptr::null_mut(), || match inst.as_ref() {
        Some(i) => MidInstances::from_instances(i.0.clone()),
        None => ptr::null_mut(),
    })
}

/// Frees an instance list. NULL is a safe no-op.
///
/// # Safety
/// `inst` is NULL or a live handle; it is not used again.
#[no_mangle]
pub unsafe extern "C" fn mid_instances_free(inst: *mut MidInstances) {
    if !inst.is_null() {
        guarded((), || drop(Box::from_raw(inst)));
    }
}

unsafe fn inst_getter<T: Copy>(
    inst: *const MidInstances,
    default: T,
    f: impl FnOnce(&Instances) -> T,
) -> T {
    guarded(default, || match inst.as_ref() {
        Some(i) => f(&i.0),
        None => default,
    })
}

/// The list's id (0 for NULL).
///
/// # Safety
/// `inst` is NULL or a live handle.
#[no_mangle]
pub unsafe extern "C" fn mid_instances_id(inst: *const MidInstances) -> u64 {
    inst_getter(inst, 0, |i| i.id().0)
}

/// The list's version (0 for NULL). It goes up with every edit.
///
/// # Safety
/// `inst` is NULL or a live handle.
#[no_mangle]
pub unsafe extern "C" fn mid_instances_version(inst: *const MidInstances) -> u64 {
    inst_getter(inst, 0, |i| i.version())
}

/// Number of instances (0 for NULL).
///
/// # Safety
/// `inst` is NULL or a live handle.
#[no_mangle]
pub unsafe extern "C" fn mid_instances_len(inst: *const MidInstances) -> usize {
    inst_getter(inst, 0, |i| i.len())
}

/// Appends an instance; `*index_out` (when given) receives its index.
///
/// # Safety
/// `inst` is a live handle that no other call is using; `m` points to 16 floats; `index_out` is
/// NULL or valid.
#[no_mangle]
pub unsafe extern "C" fn mid_instances_push(
    inst: *mut MidInstances,
    m: *const f32,
    index_out: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let Some(h) = inst.as_mut() else {
            return NULL_POINTER;
        };
        let mat = match read_mat4(m) {
            Ok(mat) => mat,
            Err(s) => return s,
        };
        let index = h.0.push(mat);
        if !index_out.is_null() {
            *index_out = index;
        }
        OK
    })
}

/// Sets one instance's transform. [`MidGeomStatus::OutOfRange`] when `index` is past the end.
///
/// # Safety
/// `inst` is a live handle that no other call is using; `m` points to 16 floats.
#[no_mangle]
pub unsafe extern "C" fn mid_instances_set_transform(
    inst: *mut MidInstances,
    index: usize,
    m: *const f32,
) -> i32 {
    ffi_guard(|| {
        let Some(h) = inst.as_mut() else {
            return NULL_POINTER;
        };
        let mat = match read_mat4(m) {
            Ok(mat) => mat,
            Err(s) => return s,
        };
        if index >= h.0.len() {
            return OUT_OF_RANGE;
        }
        h.0.set_transform(index, mat);
        OK
    })
}

/// Removes every instance.
///
/// # Safety
/// `inst` is a live handle that no other call is using.
#[no_mangle]
pub unsafe extern "C" fn mid_instances_clear(inst: *mut MidInstances) -> i32 {
    ffi_guard(|| match inst.as_mut() {
        Some(h) => {
            h.0.clear();
            OK
        }
        None => NULL_POINTER,
    })
}

/// Copies the transforms as 16 floats each, column-major: `out` needs `16 * cap` floats. The
/// layout of an instance buffer. `*count` receives the instance count.
///
/// # Safety
/// `out` is NULL or has room for `16 * cap` floats; `count` is NULL or valid.
#[no_mangle]
pub unsafe extern "C" fn mid_instances_copy_matrices(
    inst: *const MidInstances,
    out: *mut f32,
    cap: usize,
    count: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let Some(i) = inst.as_ref() else {
            return NULL_POINTER;
        };
        // The count is known without any work, so a size query or a too-small buffer costs
        // nothing; and the matrices are written straight into the caller's buffer, with no
        // temporary list in between (`Instances::matrices_flat` has the same layout).
        let n = i.0.len();
        if !count.is_null() {
            *count = n;
        }
        if out.is_null() {
            return OK;
        }
        if cap < n {
            return BUFFER_TOO_SMALL;
        }
        let dst = slice::from_raw_parts_mut(out, n * 16);
        for (m, d) in i.0.transforms().iter().zip(dst.chunks_exact_mut(16)) {
            for (c, col) in [m.x_axis, m.y_axis, m.z_axis, m.w_axis]
                .iter()
                .zip(d.chunks_exact_mut(4))
            {
                col.copy_from_slice(&[c.x, c.y, c.z, c.w]);
            }
        }
        OK
    })
}

/// Which instances may be inside a view frustum. `local` is the box of the mesh being drawn
/// (before any instance transform); `view_proj` is 16 floats, `projection * view`, column-major.
/// The indices of the visible instances (in order) are copied into `out`; `*count` receives how
/// many. The test is conservative: it may keep an instance just outside a corner, never drops a
/// visible one.
///
/// The frustum's near plane is the OpenGL one (`z >= -w`). For a Direct3D or Vulkan projection
/// (`0 <= z <= w`) that plane is a little farther out, so the result is still conservative.
///
/// **Cost:** unlike the other copy-out calls, a size query (NULL `out`) here does the whole cull,
/// because the count is the answer. So size the buffer from [`mid_instances_len`], which is
/// always enough, and fill it in one call; the count-then-fill two-call idiom runs the cull twice
/// (`benches/ffi_mesh_overhead.rs`, group `ffi_instances_visible`, measures both).
///
/// # Safety
/// `local` is a valid pointer; `view_proj` points to 16 floats; `out` is NULL or has room for
/// `cap` values; `count` is NULL or valid.
#[no_mangle]
pub unsafe extern "C" fn mid_instances_visible(
    inst: *const MidInstances,
    local: *const CAABB,
    view_proj: *const f32,
    out: *mut u32,
    cap: usize,
    count: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let Some(i) = inst.as_ref() else {
            return NULL_POINTER;
        };
        let local = match read_aabb(local) {
            Ok(b) => b,
            Err(s) => return s,
        };
        let vp = match read_mat4(view_proj) {
            Ok(m) => m,
            Err(s) => return s,
        };
        let frustum = Frustum::from_mat4(&vp);
        let visible = i.0.visible(&local, &frustum);
        copy_out(&visible, 1, out, cap, count)
    })
}

/// The box around every instance of a mesh whose own box is `local`: returns `1` and fills
/// `*out`, or `0` (leaving `*out` alone) for an empty list.
///
/// # Safety
/// `local` and `out` are valid pointers.
#[no_mangle]
pub unsafe extern "C" fn mid_instances_bounds(
    inst: *const MidInstances,
    local: *const CAABB,
    out: *mut CAABB,
) -> i32 {
    ffi_guard(|| {
        let Some(i) = inst.as_ref() else {
            return NULL_POINTER;
        };
        let local = match read_aabb(local) {
            Ok(b) => b,
            Err(s) => return s,
        };
        if out.is_null() {
            return NULL_POINTER;
        }
        match i.0.bounds(&local) {
            Some(b) => {
                *out = CAABB::from(b);
                1
            }
            None => 0,
        }
    })
}

// ═══════════════════════════════════════════════════════════════════════════
//  Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3::mesh::test_util::Lcg;
    use mid_math::ffi::CVec3;

    // ── helpers ─────────────────────────────────────────────────────────────

    /// Frees a mesh handle when it goes out of scope, so a failed assert does not leak it.
    struct M(*mut MidMesh);
    impl Drop for M {
        fn drop(&mut self) {
            unsafe { mid_mesh_free(self.0) }
        }
    }
    struct I(*mut MidInstances);
    impl Drop for I {
        fn drop(&mut self) {
            unsafe { mid_instances_free(self.0) }
        }
    }
    struct G(*mut MidGpuStreams);
    impl Drop for G {
        fn drop(&mut self) {
            unsafe { mid_gpu_streams_free(self.0) }
        }
    }

    /// A non-NULL pointer that points at nothing: an "out" value a call has to overwrite.
    fn junk<T>() -> *mut T {
        ptr::NonNull::<T>::dangling().as_ptr()
    }

    const IDENTITY: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];

    fn translation(x: f32, y: f32, z: f32) -> [f32; 16] {
        let mut m = IDENTITY;
        m[12] = x;
        m[13] = y;
        m[14] = z;
        m
    }

    fn scale(s: f32) -> [f32; 16] {
        let mut m = IDENTITY;
        m[0] = s;
        m[5] = s;
        m[10] = s;
        m
    }

    fn cube() -> M {
        let h = mid_mesh_new_cuboid(2.0, 2.0, 2.0);
        assert!(!h.is_null());
        M(h)
    }

    fn ray(o: [f32; 3], d: [f32; 3]) -> CRay3 {
        CRay3 {
            origin: CVec3::new(o[0], o[1], o[2]),
            direction: CVec3::new(d[0], d[1], d[2]),
        }
    }

    fn aabb(lo: [f32; 3], hi: [f32; 3]) -> CAABB {
        CAABB {
            min: CVec3::new(lo[0], lo[1], lo[2]),
            max: CVec3::new(hi[0], hi[1], hi[2]),
        }
    }

    fn cast(m: &M, r: &CRay3, max_t: f32, cull: bool) -> (i32, MidMeshHit) {
        let mut hit = MidMeshHit::default();
        let s = unsafe { mid_mesh_raycast(m.0, r, max_t, cull, &mut hit) };
        (s, hit)
    }

    fn counts(m: &M) -> (usize, usize, usize, usize) {
        unsafe {
            (
                mid_mesh_vert_count(m.0),
                mid_mesh_edge_count(m.0),
                mid_mesh_face_count(m.0),
                mid_mesh_corner_count(m.0),
            )
        }
    }

    /// Reads a whole copy-out column the way a C caller does: size query, then a buffer.
    fn read_u32(
        m: &M,
        f: unsafe extern "C" fn(*const MidMesh, *mut u32, usize, *mut usize) -> i32,
        per: usize,
    ) -> Vec<u32> {
        let mut n = usize::MAX;
        assert_eq!(unsafe { f(m.0, ptr::null_mut(), 0, &mut n) }, OK);
        let mut buf = vec![0u32; n * per];
        assert_eq!(unsafe { f(m.0, buf.as_mut_ptr(), n, ptr::null_mut()) }, OK);
        buf
    }

    fn read_f32(
        m: &M,
        f: unsafe extern "C" fn(*const MidMesh, *mut f32, usize, *mut usize) -> i32,
    ) -> Vec<f32> {
        let mut n = usize::MAX;
        assert_eq!(unsafe { f(m.0, ptr::null_mut(), 0, &mut n) }, OK);
        let mut buf = vec![0f32; n * 3];
        assert_eq!(unsafe { f(m.0, buf.as_mut_ptr(), n, ptr::null_mut()) }, OK);
        buf
    }

    // ── layout and codes ────────────────────────────────────────────────────

    #[test]
    fn status_codes_are_fixed() {
        // mid_geom.h repeats these numbers; changing one means changing the header.
        assert_eq!(MidGeomStatus::Ok as i32, 0);
        assert_eq!(MidGeomStatus::NullPointer as i32, -1);
        assert_eq!(MidGeomStatus::InvalidArgument as i32, -2);
        assert_eq!(MidGeomStatus::InternalPanic as i32, -3);
        assert_eq!(MidGeomStatus::InvalidMesh as i32, -4);
        assert_eq!(MidGeomStatus::BufferTooSmall as i32, -5);
        assert_eq!(MidGeomStatus::OutOfRange as i32, -6);
    }

    #[test]
    fn struct_layouts_match_the_header() {
        assert_eq!(std::mem::size_of::<MidMeshHit>(), 48);
        assert_eq!(std::mem::align_of::<MidMeshHit>(), 4);
        let word = std::mem::size_of::<usize>();
        // u64, u64, usize, usize, u32, u32, four pointers.
        assert_eq!(
            std::mem::size_of::<MidGpuStreamsView>(),
            16 + 2 * word + 8 + 4 * word
        );
    }

    #[test]
    fn handles_can_cross_threads() {
        fn both<T: Send + Sync>() {}
        both::<MidMesh>();
        both::<MidInstances>();
        both::<MidGpuStreams>();
    }

    #[test]
    fn a_panic_becomes_a_status_or_a_default() {
        assert_eq!(ffi_guard(|| panic!("boom")), INTERNAL_PANIC);
        assert_eq!(ffi_guard(|| 7), 7);
        assert_eq!(guarded(5usize, || panic!("boom")), 5);
        assert!(guarded(ptr::null_mut::<u8>(), || panic!("boom")).is_null());
    }

    // ── making meshes ───────────────────────────────────────────────────────

    #[test]
    fn primitives_match_the_rust_generators() {
        let cases: Vec<(M, Mesh)> = vec![
            (M(mid_mesh_new_empty()), Mesh::new()),
            (
                M(mid_mesh_new_grid(4.0, 2.0, 3, 2)),
                primitives::grid(4.0, 2.0, 3, 2),
            ),
            (M(mid_mesh_new_plane(1.0, 3.0)), primitives::plane(1.0, 3.0)),
            (
                M(mid_mesh_new_cuboid(1.0, 2.0, 3.0)),
                primitives::cuboid(Vec3::new(1.0, 2.0, 3.0)),
            ),
            (
                M(mid_mesh_new_uv_sphere(1.5, 12, 6)),
                primitives::uv_sphere(1.5, 12, 6),
            ),
            (
                M(mid_mesh_new_capsule(0.5, 2.0, 10, 3)),
                primitives::capsule(0.5, 2.0, 10, 3),
            ),
            (
                M(mid_mesh_new_cylinder(1.0, 2.0, 9, true)),
                primitives::cylinder(1.0, 2.0, 9, true),
            ),
            (
                M(mid_mesh_new_cylinder(1.0, 2.0, 9, false)),
                primitives::cylinder(1.0, 2.0, 9, false),
            ),
        ];
        for (h, rust) in &cases {
            assert!(!h.0.is_null());
            assert_eq!(
                counts(h),
                (
                    rust.vert_count(),
                    rust.edge_count(),
                    rust.face_count(),
                    rust.corner_count()
                )
            );
            assert_eq!(
                read_f32(h, mid_mesh_copy_positions),
                flatten(rust.positions())
            );
            assert_eq!(
                read_u32(h, mid_mesh_copy_corner_verts, 1),
                rust.corner_verts()
            );
        }
    }

    #[test]
    fn a_cube_has_the_expected_counts() {
        let c = cube();
        assert_eq!(counts(&c), (8, 12, 6, 24));
    }

    #[test]
    fn from_triangles_builds_a_quad() {
        let pos = [
            0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        ];
        let idx = [0u32, 1, 2, 0, 2, 3];
        let mut out = ptr::null_mut();
        let s = unsafe {
            mid_mesh_from_triangles(
                pos.as_ptr(),
                4,
                idx.as_ptr(),
                6,
                &mut out,
                ptr::null_mut(),
                0,
            )
        };
        assert_eq!(s, OK);
        let m = M(out);
        assert_eq!(counts(&m), (4, 5, 2, 6));
        assert_eq!(read_f32(&m, mid_mesh_copy_positions), pos);
        assert_eq!(read_u32(&m, mid_mesh_copy_corner_verts, 1), idx);
    }

    #[test]
    fn from_triangles_takes_an_empty_mesh_without_pointers() {
        let mut out = ptr::null_mut();
        let s = unsafe {
            mid_mesh_from_triangles(ptr::null(), 0, ptr::null(), 0, &mut out, ptr::null_mut(), 0)
        };
        assert_eq!(s, OK);
        assert_eq!(counts(&M(out)), (0, 0, 0, 0));
    }

    #[test]
    fn from_faces_takes_an_ngon() {
        let mut pos = Vec::new();
        for k in 0..6 {
            let a = k as f32 * std::f32::consts::TAU / 6.0;
            pos.extend_from_slice(&[a.cos(), 0.0, a.sin()]);
        }
        let offsets = [0u32, 6];
        let corners = [0u32, 1, 2, 3, 4, 5];
        let mut out = ptr::null_mut();
        let s = unsafe {
            mid_mesh_from_faces(
                pos.as_ptr(),
                6,
                offsets.as_ptr(),
                2,
                corners.as_ptr(),
                6,
                &mut out,
                ptr::null_mut(),
                0,
            )
        };
        assert_eq!(s, OK);
        let m = M(out);
        assert_eq!(counts(&m), (6, 6, 1, 6));
        assert_eq!(read_u32(&m, mid_mesh_copy_face_offsets, 1), offsets);
        let mut n = 0usize;
        assert_eq!(
            unsafe { mid_mesh_triangulate(m.0, ptr::null_mut(), ptr::null_mut(), 0, &mut n) },
            OK
        );
        assert_eq!(n, 4);
    }

    #[test]
    fn a_bad_mesh_is_refused_with_a_reason_and_no_handle() {
        let pos = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut err = [1 as c_char; 128];
        let mut out = junk::<MidMesh>();

        // Not a multiple of three.
        let idx = [0u32, 1];
        let s = unsafe {
            mid_mesh_from_triangles(
                pos.as_ptr(),
                3,
                idx.as_ptr(),
                2,
                &mut out,
                err.as_mut_ptr(),
                128,
            )
        };
        assert_eq!(s, INVALID_MESH);
        assert!(out.is_null());
        assert_ne!(err[0], 0);

        // An index past the last vertex.
        let idx = [0u32, 1, 9];
        out = junk::<MidMesh>();
        let s = unsafe {
            mid_mesh_from_triangles(
                pos.as_ptr(),
                3,
                idx.as_ptr(),
                3,
                &mut out,
                err.as_mut_ptr(),
                128,
            )
        };
        assert_eq!(s, INVALID_MESH);
        assert!(out.is_null());

        // A NaN position.
        let bad = [f32::NAN, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let idx = [0u32, 1, 2];
        out = junk::<MidMesh>();
        let s = unsafe {
            mid_mesh_from_triangles(
                bad.as_ptr(),
                3,
                idx.as_ptr(),
                3,
                &mut out,
                err.as_mut_ptr(),
                128,
            )
        };
        assert_eq!(s, INVALID_MESH);
        assert!(out.is_null());

        // A face of two corners; offsets that do not end at the corner count; no offsets at all.
        for (offsets, corners) in [
            (vec![0u32, 2], vec![0u32, 1]),
            (vec![0u32, 4], vec![0u32, 1, 2]),
            (vec![], vec![0u32, 1, 2]),
        ] {
            out = junk::<MidMesh>();
            let s = unsafe {
                mid_mesh_from_faces(
                    pos.as_ptr(),
                    3,
                    offsets.as_ptr(),
                    offsets.len(),
                    corners.as_ptr(),
                    corners.len(),
                    &mut out,
                    ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(s, INVALID_MESH);
            assert!(out.is_null());
        }
    }

    #[test]
    fn the_error_message_is_what_rust_says_and_is_always_terminated() {
        let pos = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let idx = [0u32, 1];
        let want = Mesh::from_triangles(vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &idx)
            .unwrap_err()
            .to_string();
        let call = |err: *mut c_char, len: usize| {
            let mut out = ptr::null_mut();
            unsafe { mid_mesh_from_triangles(pos.as_ptr(), 3, idx.as_ptr(), 2, &mut out, err, len) }
        };

        let mut big = [0x7f as c_char; 256];
        assert_eq!(call(big.as_mut_ptr(), 256), INVALID_MESH);
        let text = unsafe { std::ffi::CStr::from_ptr(big.as_ptr()) }
            .to_str()
            .unwrap();
        assert_eq!(text, want);

        // A short buffer cuts the text and still ends in NUL, never writing past `len`.
        let mut small = [0x7f as c_char; 16];
        assert_eq!(call(small.as_mut_ptr(), 8), INVALID_MESH);
        assert_eq!(&small[8..], &[0x7f as c_char; 8]);
        let cut = unsafe { std::ffi::CStr::from_ptr(small.as_ptr()) }
            .to_str()
            .unwrap();
        assert_eq!(cut, &want[..7]);

        // Length 1 leaves only the terminator; length 0 and NULL write nothing.
        let mut one = [0x7f as c_char; 4];
        assert_eq!(call(one.as_mut_ptr(), 1), INVALID_MESH);
        assert_eq!(one, [0, 0x7f, 0x7f, 0x7f]);
        let mut none = [0x7f as c_char; 4];
        assert_eq!(call(none.as_mut_ptr(), 0), INVALID_MESH);
        assert_eq!(none, [0x7f; 4]);
        assert_eq!(call(ptr::null_mut(), 64), INVALID_MESH);

        // A success clears whatever was in the buffer.
        let ok_idx = [0u32, 1, 2];
        let mut out = ptr::null_mut();
        let mut buf = [0x7f as c_char; 8];
        let s = unsafe {
            mid_mesh_from_triangles(
                pos.as_ptr(),
                3,
                ok_idx.as_ptr(),
                3,
                &mut out,
                buf.as_mut_ptr(),
                8,
            )
        };
        assert_eq!(s, OK);
        assert_eq!(buf[0], 0);
        drop(M(out));
    }

    #[test]
    fn the_message_is_cut_on_a_character_boundary() {
        let mut buf = [0x7f as c_char; 16];
        // "é" is two bytes; room for 2 bytes plus NUL must not split it.
        unsafe { write_err(buf.as_mut_ptr(), 3, "ééé") };
        assert_eq!(buf[0] as u8, 0xc3);
        assert_eq!(buf[1] as u8, 0xa9);
        assert_eq!(buf[2], 0);
        let mut buf = [0x7f as c_char; 16];
        unsafe { write_err(buf.as_mut_ptr(), 2, "ééé") };
        assert_eq!(
            buf[0], 0,
            "one byte of room cannot hold half of a character"
        );
    }

    #[test]
    fn null_and_oversized_arguments_are_refused() {
        let pos = [0.0f32; 9];
        let idx = [0u32, 1, 2];
        let mut out = ptr::null_mut();
        unsafe {
            // NULL out.
            assert_eq!(
                mid_mesh_from_triangles(
                    pos.as_ptr(),
                    3,
                    idx.as_ptr(),
                    3,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0
                ),
                NULL_POINTER
            );
            // NULL positions with a count.
            assert_eq!(
                mid_mesh_from_triangles(
                    ptr::null(),
                    3,
                    idx.as_ptr(),
                    3,
                    &mut out,
                    ptr::null_mut(),
                    0
                ),
                NULL_POINTER
            );
            assert!(out.is_null());
            // NULL indices with a count.
            assert_eq!(
                mid_mesh_from_triangles(
                    pos.as_ptr(),
                    3,
                    ptr::null(),
                    3,
                    &mut out,
                    ptr::null_mut(),
                    0
                ),
                NULL_POINTER
            );
            // A count whose byte size overflows.
            assert_eq!(
                mid_mesh_from_triangles(
                    pos.as_ptr(),
                    usize::MAX / 2,
                    idx.as_ptr(),
                    3,
                    &mut out,
                    ptr::null_mut(),
                    0
                ),
                INVALID_ARGUMENT
            );
            assert_eq!(
                mid_mesh_from_triangles(
                    pos.as_ptr(),
                    3,
                    idx.as_ptr(),
                    usize::MAX / 2,
                    &mut out,
                    ptr::null_mut(),
                    0
                ),
                INVALID_ARGUMENT
            );
            assert_eq!(
                mid_mesh_from_faces(
                    pos.as_ptr(),
                    3,
                    ptr::null(),
                    2,
                    idx.as_ptr(),
                    3,
                    &mut out,
                    ptr::null_mut(),
                    0
                ),
                NULL_POINTER
            );
            assert_eq!(
                mid_mesh_from_faces(
                    pos.as_ptr(),
                    3,
                    idx.as_ptr(),
                    2,
                    ptr::null(),
                    3,
                    &mut out,
                    ptr::null_mut(),
                    0
                ),
                NULL_POINTER
            );
            assert_eq!(
                mid_mesh_from_faces(
                    pos.as_ptr(),
                    3,
                    idx.as_ptr(),
                    2,
                    idx.as_ptr(),
                    3,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0
                ),
                NULL_POINTER
            );
        }
    }

    // ── lifetime, identity, clone ───────────────────────────────────────────

    #[test]
    fn null_handles_are_harmless() {
        unsafe {
            mid_mesh_free(ptr::null_mut());
            mid_instances_free(ptr::null_mut());
            mid_gpu_streams_free(ptr::null_mut());
            assert!(mid_mesh_clone(ptr::null()).is_null());
            assert!(mid_instances_clone(ptr::null()).is_null());
            assert_eq!(mid_mesh_id(ptr::null()), 0);
            assert_eq!(mid_mesh_version(ptr::null()), 0);
            assert_eq!(mid_mesh_vert_count(ptr::null()), 0);
            assert_eq!(mid_mesh_edge_count(ptr::null()), 0);
            assert_eq!(mid_mesh_face_count(ptr::null()), 0);
            assert_eq!(mid_mesh_corner_count(ptr::null()), 0);
            assert_eq!(mid_mesh_surface_area(ptr::null()), 0.0);
            assert_eq!(mid_mesh_signed_volume(ptr::null()), 0.0);
            assert_eq!(mid_instances_id(ptr::null()), 0);
            assert_eq!(mid_instances_version(ptr::null()), 0);
            assert_eq!(mid_instances_len(ptr::null()), 0);

            let mut n = 0usize;
            let mut b = aabb([0.0; 3], [1.0; 3]);
            let mut hit = MidMeshHit::default();
            let r = ray([0.0; 3], [0.0, 0.0, 1.0]);
            assert_eq!(
                mid_mesh_copy_positions(ptr::null(), ptr::null_mut(), 0, &mut n),
                NULL_POINTER
            );
            assert_eq!(
                mid_mesh_copy_edges(ptr::null(), ptr::null_mut(), 0, &mut n),
                NULL_POINTER
            );
            assert_eq!(
                mid_mesh_copy_face_offsets(ptr::null(), ptr::null_mut(), 0, &mut n),
                NULL_POINTER
            );
            assert_eq!(
                mid_mesh_copy_corner_verts(ptr::null(), ptr::null_mut(), 0, &mut n),
                NULL_POINTER
            );
            assert_eq!(
                mid_mesh_copy_corner_edges(ptr::null(), ptr::null_mut(), 0, &mut n),
                NULL_POINTER
            );
            assert_eq!(
                mid_mesh_copy_face_normals(ptr::null(), ptr::null_mut(), 0, &mut n),
                NULL_POINTER
            );
            assert_eq!(
                mid_mesh_copy_vertex_normals(ptr::null(), ptr::null_mut(), 0, &mut n),
                NULL_POINTER
            );
            assert_eq!(
                mid_mesh_copy_corner_normals(ptr::null(), ptr::null_mut(), 0, &mut n),
                NULL_POINTER
            );
            assert_eq!(
                mid_mesh_triangulate(ptr::null(), ptr::null_mut(), ptr::null_mut(), 0, &mut n),
                NULL_POINTER
            );
            assert_eq!(mid_mesh_bounds(ptr::null(), &mut b), NULL_POINTER);
            assert_eq!(
                mid_mesh_raycast(ptr::null(), &r, f32::INFINITY, false, &mut hit),
                NULL_POINTER
            );
            assert_eq!(
                mid_mesh_transform(ptr::null_mut(), IDENTITY.as_ptr()),
                NULL_POINTER
            );
            let mut g = ptr::null_mut();
            assert_eq!(mid_mesh_gpu_streams(ptr::null(), &mut g), NULL_POINTER);
            assert!(g.is_null());
            let mut v = std::mem::zeroed::<MidGpuStreamsView>();
            assert_eq!(mid_gpu_streams_view(ptr::null(), &mut v), NULL_POINTER);
            assert_eq!(
                mid_instances_push(ptr::null_mut(), IDENTITY.as_ptr(), ptr::null_mut()),
                NULL_POINTER
            );
            assert_eq!(
                mid_instances_set_transform(ptr::null_mut(), 0, IDENTITY.as_ptr()),
                NULL_POINTER
            );
            assert_eq!(mid_instances_clear(ptr::null_mut()), NULL_POINTER);
            assert_eq!(
                mid_instances_copy_matrices(ptr::null(), ptr::null_mut(), 0, &mut n),
                NULL_POINTER
            );
            assert_eq!(
                mid_instances_visible(
                    ptr::null(),
                    &b,
                    IDENTITY.as_ptr(),
                    ptr::null_mut(),
                    0,
                    &mut n
                ),
                NULL_POINTER
            );
            assert_eq!(
                mid_instances_bounds(ptr::null(), &b, &mut b.clone()),
                NULL_POINTER
            );
        }
    }

    #[test]
    fn required_pointers_are_checked() {
        let c = cube();
        unsafe {
            let mut b = aabb([0.0; 3], [1.0; 3]);
            let r = ray([0.0, 0.0, 5.0], [0.0, 0.0, -1.0]);
            assert_eq!(mid_mesh_bounds(c.0, ptr::null_mut()), NULL_POINTER);
            assert_eq!(
                mid_mesh_raycast(c.0, ptr::null(), 1.0, false, ptr::null_mut()),
                NULL_POINTER
            );
            assert_eq!(mid_mesh_transform(c.0, ptr::null()), NULL_POINTER);
            assert_eq!(mid_mesh_gpu_streams(c.0, ptr::null_mut()), NULL_POINTER);
            let mut g = ptr::null_mut();
            assert_eq!(mid_mesh_gpu_streams(c.0, &mut g), OK);
            let g = G(g);
            assert_eq!(mid_gpu_streams_view(g.0, ptr::null_mut()), NULL_POINTER);

            let inst = I(mid_instances_new());
            assert_eq!(
                mid_instances_push(inst.0, ptr::null(), ptr::null_mut()),
                NULL_POINTER
            );
            assert_eq!(
                mid_instances_set_transform(inst.0, 0, ptr::null()),
                NULL_POINTER
            );
            assert_eq!(
                mid_instances_visible(
                    inst.0,
                    ptr::null(),
                    IDENTITY.as_ptr(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut()
                ),
                NULL_POINTER
            );
            assert_eq!(
                mid_instances_visible(inst.0, &b, ptr::null(), ptr::null_mut(), 0, ptr::null_mut()),
                NULL_POINTER
            );
            assert_eq!(
                mid_instances_bounds(inst.0, ptr::null(), &mut b),
                NULL_POINTER
            );
            assert_eq!(
                mid_instances_bounds(inst.0, &b, ptr::null_mut()),
                NULL_POINTER
            );
            assert_eq!(
                mid_instances_from_matrices(IDENTITY.as_ptr(), 1, ptr::null_mut()),
                NULL_POINTER
            );
            let mut out = ptr::null_mut();
            assert_eq!(
                mid_instances_from_matrices(ptr::null(), 1, &mut out),
                NULL_POINTER
            );
            assert!(out.is_null());
            let _ = r;
        }
    }

    #[test]
    fn clone_shares_until_edited_and_gets_its_own_id() {
        let a = cube();
        let b = M(unsafe { mid_mesh_clone(a.0) });
        unsafe {
            assert_ne!(mid_mesh_id(a.0), mid_mesh_id(b.0));
            assert_eq!(mid_mesh_version(a.0), mid_mesh_version(b.0));
            assert!(mid_mesh_id(a.0) >= 1 && mid_mesh_version(a.0) >= 1);
            let before = read_f32(&b, mid_mesh_copy_positions);
            let v0 = mid_mesh_version(a.0);
            assert_eq!(mid_mesh_transform(a.0, scale(3.0).as_ptr()), OK);
            // The edit bumped one side only, and the clone's data did not move.
            assert_eq!(mid_mesh_version(a.0), v0 + 1);
            assert_eq!(mid_mesh_version(b.0), v0);
            assert_eq!(read_f32(&b, mid_mesh_copy_positions), before);
            let after = read_f32(&a, mid_mesh_copy_positions);
            for (x, y) in after.iter().zip(&before) {
                assert_eq!(*x, *y * 3.0);
            }
        }
    }

    // ── copy-out ────────────────────────────────────────────────────────────

    #[test]
    fn copy_out_matches_the_rust_columns() {
        let m = M(mid_mesh_new_uv_sphere(1.0, 9, 5));
        let rust = primitives::uv_sphere(1.0, 9, 5);
        assert_eq!(
            read_f32(&m, mid_mesh_copy_positions),
            flatten(rust.positions())
        );
        assert_eq!(read_u32(&m, mid_mesh_copy_edges, 2), flatten(rust.edges()));
        assert_eq!(
            read_u32(&m, mid_mesh_copy_face_offsets, 1),
            rust.face_offsets()
        );
        assert_eq!(
            read_u32(&m, mid_mesh_copy_corner_verts, 1),
            rust.corner_verts()
        );
        assert_eq!(
            read_u32(&m, mid_mesh_copy_corner_edges, 1),
            rust.corner_edges()
        );
        assert_eq!(
            read_f32(&m, mid_mesh_copy_face_normals),
            flatten(&rust.face_normals())
        );
        assert_eq!(
            read_f32(&m, mid_mesh_copy_vertex_normals),
            flatten(&rust.vertex_normals())
        );
        assert_eq!(
            read_f32(&m, mid_mesh_copy_corner_normals),
            flatten(&rust.corner_normals())
        );
    }

    #[test]
    fn face_offsets_count_is_faces_plus_one() {
        let c = cube();
        let mut n = 0usize;
        assert_eq!(
            unsafe { mid_mesh_copy_face_offsets(c.0, ptr::null_mut(), 0, &mut n) },
            OK
        );
        assert_eq!(n, 7);
    }

    #[test]
    fn a_small_buffer_is_refused_whole_and_reports_the_count() {
        let c = cube();
        let mut n = 0usize;
        // Positions: 8 vertices; room for 7 is not enough.
        let mut buf = [-1.0f32; 3 * 8 + 4];
        assert_eq!(
            unsafe { mid_mesh_copy_positions(c.0, buf.as_mut_ptr(), 7, &mut n) },
            BUFFER_TOO_SMALL
        );
        assert_eq!(n, 8);
        assert!(
            buf.iter().all(|v| *v == -1.0),
            "a refused call writes nothing"
        );
        // Exactly enough works, and writes nothing past the end.
        assert_eq!(
            unsafe { mid_mesh_copy_positions(c.0, buf.as_mut_ptr(), 8, &mut n) },
            OK
        );
        assert_eq!(n, 8);
        assert!(buf[..24].iter().any(|v| *v != -1.0));
        assert!(
            buf[24..].iter().all(|v| *v == -1.0),
            "no write past the stated capacity"
        );
        // A NULL count is fine in both cases.
        assert_eq!(
            unsafe { mid_mesh_copy_positions(c.0, buf.as_mut_ptr(), 7, ptr::null_mut()) },
            BUFFER_TOO_SMALL
        );
        assert_eq!(
            unsafe { mid_mesh_copy_positions(c.0, ptr::null_mut(), 0, ptr::null_mut()) },
            OK
        );
        // Every other column has the same rule.
        let mut u = [9u32; 64];
        assert_eq!(
            unsafe { mid_mesh_copy_edges(c.0, u.as_mut_ptr(), 11, &mut n) },
            BUFFER_TOO_SMALL
        );
        assert_eq!(n, 12);
        assert_eq!(
            unsafe { mid_mesh_copy_face_offsets(c.0, u.as_mut_ptr(), 6, &mut n) },
            BUFFER_TOO_SMALL
        );
        assert_eq!(n, 7);
        assert_eq!(
            unsafe { mid_mesh_copy_corner_verts(c.0, u.as_mut_ptr(), 23, &mut n) },
            BUFFER_TOO_SMALL
        );
        assert_eq!(n, 24);
        assert_eq!(
            unsafe { mid_mesh_copy_corner_edges(c.0, u.as_mut_ptr(), 23, &mut n) },
            BUFFER_TOO_SMALL
        );
        assert_eq!(n, 24);
        assert!(u.iter().all(|v| *v == 9));
    }

    #[test]
    fn normals_report_their_count_without_computing_and_refuse_small_buffers() {
        let c = cube();
        let mut n = 0usize;
        let mut buf = [5.0f32; 3 * 24];
        assert_eq!(
            unsafe { mid_mesh_copy_face_normals(c.0, ptr::null_mut(), 0, &mut n) },
            OK
        );
        assert_eq!(n, 6);
        assert_eq!(
            unsafe { mid_mesh_copy_vertex_normals(c.0, ptr::null_mut(), 0, &mut n) },
            OK
        );
        assert_eq!(n, 8);
        assert_eq!(
            unsafe { mid_mesh_copy_corner_normals(c.0, ptr::null_mut(), 0, &mut n) },
            OK
        );
        assert_eq!(n, 24);
        assert_eq!(
            unsafe { mid_mesh_copy_face_normals(c.0, buf.as_mut_ptr(), 5, &mut n) },
            BUFFER_TOO_SMALL
        );
        assert_eq!(n, 6);
        assert_eq!(
            unsafe { mid_mesh_copy_vertex_normals(c.0, buf.as_mut_ptr(), 7, &mut n) },
            BUFFER_TOO_SMALL
        );
        assert_eq!(n, 8);
        assert_eq!(
            unsafe { mid_mesh_copy_corner_normals(c.0, buf.as_mut_ptr(), 23, &mut n) },
            BUFFER_TOO_SMALL
        );
        assert_eq!(n, 24);
        assert!(buf.iter().all(|v| *v == 5.0));
        // And with room they are the Rust normals: unit length, the +X face first points +X.
        let face = read_f32(&c, mid_mesh_copy_face_normals);
        for k in 0..6 {
            let l =
                (face[3 * k].powi(2) + face[3 * k + 1].powi(2) + face[3 * k + 2].powi(2)).sqrt();
            assert!((l - 1.0).abs() < 1e-5);
        }
        assert_eq!(&face[0..3], &[1.0, 0.0, 0.0]);
    }

    // ── triangulate, bounds, measures ───────────────────────────────────────

    #[test]
    fn triangulate_matches_rust_and_either_output_may_be_left_out() {
        let c = cube();
        let rust = primitives::cuboid(Vec3::new(2.0, 2.0, 2.0));
        let tris = rust.triangulate();
        let mut n = 0usize;
        let (mut verts, mut faces) = ([0u32; 36 + 3], [0u32; 12 + 1]);
        verts.fill(77);
        faces.fill(77);
        unsafe {
            assert_eq!(
                mid_mesh_triangulate(c.0, ptr::null_mut(), ptr::null_mut(), 0, &mut n),
                OK
            );
            assert_eq!(n, 12);
            assert_eq!(
                mid_mesh_triangulate(c.0, verts.as_mut_ptr(), faces.as_mut_ptr(), 12, &mut n),
                OK
            );
        }
        assert_eq!(&verts[..36], tris.vert_indices(&rust).as_slice());
        assert_eq!(&faces[..12], tris.faces.as_slice());
        assert_eq!(verts[36..], [77; 3], "no write past 3 * cap");
        assert_eq!(faces[12], 77, "no write past cap");

        let mut only_faces = [77u32; 12];
        let mut only_verts = [77u32; 36];
        unsafe {
            assert_eq!(
                mid_mesh_triangulate(c.0, ptr::null_mut(), only_faces.as_mut_ptr(), 12, &mut n),
                OK
            );
            assert_eq!(
                mid_mesh_triangulate(c.0, only_verts.as_mut_ptr(), ptr::null_mut(), 12, &mut n),
                OK
            );
        }
        assert_eq!(&only_faces[..], tris.faces.as_slice());
        assert_eq!(&only_verts[..], tris.vert_indices(&rust).as_slice());

        // Too few triangles of room: refused, count reported, nothing written.
        let mut small = [77u32; 36];
        unsafe {
            assert_eq!(
                mid_mesh_triangulate(c.0, small.as_mut_ptr(), ptr::null_mut(), 11, &mut n),
                BUFFER_TOO_SMALL
            );
        }
        assert_eq!(n, 12);
        assert!(small.iter().all(|v| *v == 77));
    }

    #[test]
    fn bounds_of_a_cube_and_of_nothing() {
        let c = cube();
        let mut b = aabb([9.0; 3], [9.0; 3]);
        assert_eq!(unsafe { mid_mesh_bounds(c.0, &mut b) }, 1);
        assert_eq!([b.min.x, b.min.y, b.min.z], [-1.0; 3]);
        assert_eq!([b.max.x, b.max.y, b.max.z], [1.0; 3]);

        let e = M(mid_mesh_new_empty());
        let mut b = aabb([9.0; 3], [9.0; 3]);
        assert_eq!(unsafe { mid_mesh_bounds(e.0, &mut b) }, 0);
        assert_eq!(
            [b.min.x, b.max.z],
            [9.0, 9.0],
            "an empty mesh leaves *out alone"
        );
    }

    #[test]
    fn area_and_volume() {
        let c = cube();
        unsafe {
            assert!((mid_mesh_surface_area(c.0) - 24.0).abs() < 1e-4);
            assert!((mid_mesh_signed_volume(c.0) - 8.0).abs() < 1e-4);
        }
    }

    #[test]
    fn transform_scales_the_mesh_and_refuses_a_non_finite_matrix() {
        let c = cube();
        let mut b = aabb([0.0; 3], [0.0; 3]);
        unsafe {
            let v = mid_mesh_version(c.0);
            assert_eq!(
                mid_mesh_transform(c.0, translation(10.0, 0.0, 0.0).as_ptr()),
                OK
            );
            assert_eq!(mid_mesh_bounds(c.0, &mut b), 1);
            assert_eq!([b.min.x, b.max.x], [9.0, 11.0]);
            assert_eq!(mid_mesh_version(c.0), v + 1);

            let mut bad = IDENTITY;
            bad[5] = f32::NAN;
            assert_eq!(mid_mesh_transform(c.0, bad.as_ptr()), INVALID_ARGUMENT);
            bad[5] = f32::INFINITY;
            assert_eq!(mid_mesh_transform(c.0, bad.as_ptr()), INVALID_ARGUMENT);
            assert_eq!(
                mid_mesh_version(c.0),
                v + 1,
                "a refused transform changes nothing"
            );
            assert_eq!(mid_mesh_bounds(c.0, &mut b), 1);
            assert_eq!([b.min.x, b.max.x], [9.0, 11.0]);
        }
    }

    // ── ray cast ────────────────────────────────────────────────────────────

    #[test]
    fn a_ray_hits_the_cube_front_face() {
        let c = cube();
        let r = ray([0.25, 0.25, 5.0], [0.0, 0.0, -1.0]);
        let (s, hit) = cast(&c, &r, f32::INFINITY, false);
        assert_eq!(s, 1);
        assert!((hit.t - 4.0).abs() < 1e-5, "t = {}", hit.t);
        for (got, want) in hit.point.iter().zip([0.25, 0.25, 1.0]) {
            assert!((got - want).abs() < 1e-5, "point = {:?}", hit.point);
        }
        assert_eq!(hit.normal, [0.0, 0.0, 1.0]);
        assert!((hit.barycentric.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(hit.face < 6 && hit.triangle < 12);
    }

    #[test]
    fn a_ray_that_misses_returns_zero_and_leaves_out_alone() {
        let c = cube();
        let r = ray([5.0, 5.0, 5.0], [0.0, 0.0, -1.0]);
        let mut hit = MidMeshHit {
            t: -7.0,
            ..MidMeshHit::default()
        };
        assert_eq!(
            unsafe { mid_mesh_raycast(c.0, &r, f32::INFINITY, false, &mut hit) },
            0
        );
        assert_eq!(hit.t, -7.0);
        // The ray points away from the cube.
        let away = ray([0.25, 0.25, 5.0], [0.0, 0.0, 1.0]);
        assert_eq!(cast(&c, &away, f32::INFINITY, false).0, 0);
    }

    #[test]
    fn out_may_be_null_and_an_empty_mesh_is_a_miss() {
        let c = cube();
        let r = ray([0.25, 0.25, 5.0], [0.0, 0.0, -1.0]);
        assert_eq!(
            unsafe { mid_mesh_raycast(c.0, &r, f32::INFINITY, false, ptr::null_mut()) },
            1
        );
        let e = M(mid_mesh_new_empty());
        assert_eq!(cast(&e, &r, f32::INFINITY, false).0, 0);
    }

    #[test]
    fn max_t_limits_the_cast() {
        let c = cube();
        let r = ray([0.25, 0.25, 5.0], [0.0, 0.0, -1.0]);
        assert_eq!(cast(&c, &r, 4.001, false).0, 1);
        assert_eq!(cast(&c, &r, 3.99, false).0, 0);
        assert_eq!(cast(&c, &r, 0.0, false).0, 0);
        assert_eq!(cast(&c, &r, -1.0, false).0, 0);
    }

    #[test]
    fn the_direction_is_normalised_so_t_is_a_distance() {
        let c = cube();
        let (_, unit) = cast(
            &c,
            &ray([0.25, 0.25, 5.0], [0.0, 0.0, -1.0]),
            f32::INFINITY,
            false,
        );
        for scale in [0.001f32, 3.0, 250.0] {
            let (s, hit) = cast(
                &c,
                &ray([0.25, 0.25, 5.0], [0.0, 0.0, -scale]),
                f32::INFINITY,
                false,
            );
            assert_eq!(s, 1);
            assert!(
                (hit.t - unit.t).abs() < 1e-4,
                "t is a distance whatever the direction's length"
            );
            assert_eq!(hit.point, unit.point);
        }
    }

    #[test]
    fn backface_culling_applies() {
        let c = cube();
        // From inside, every face is a back face.
        let inside = ray([0.25, 0.25, 0.0], [0.0, 0.0, 1.0]);
        assert_eq!(cast(&c, &inside, f32::INFINITY, false).0, 1);
        assert_eq!(cast(&c, &inside, f32::INFINITY, true).0, 0);
        // From outside the front face is still hit with culling on.
        let outside = ray([0.25, 0.25, 5.0], [0.0, 0.0, -1.0]);
        assert_eq!(cast(&c, &outside, f32::INFINITY, true).0, 1);
    }

    #[test]
    fn bad_rays_are_refused() {
        let c = cube();
        let good = ray([0.0, 0.0, 5.0], [0.0, 0.0, -1.0]);
        assert_eq!(cast(&c, &good, f32::NAN, false).0, INVALID_ARGUMENT);
        for bad in [
            ray([0.0, 0.0, 5.0], [0.0, 0.0, 0.0]),
            ray([f32::NAN, 0.0, 5.0], [0.0, 0.0, -1.0]),
            ray([0.0, f32::INFINITY, 5.0], [0.0, 0.0, -1.0]),
            ray([0.0, 0.0, 5.0], [0.0, f32::NAN, -1.0]),
            ray([0.0, 0.0, 5.0], [0.0, 0.0, f32::NEG_INFINITY]),
            // Too small to normalise.
            ray([0.0, 0.0, 5.0], [0.0, 0.0, -1e-30]),
            // Too large: its square overflows.
            ray([0.0, 0.0, 5.0], [0.0, 0.0, -3e38]),
        ] {
            assert_eq!(
                cast(&c, &bad, f32::INFINITY, false).0,
                INVALID_ARGUMENT,
                "{bad:?}"
            );
        }
    }

    #[test]
    fn the_triangulation_is_kept_until_the_mesh_is_edited() {
        let c = M(mid_mesh_new_uv_sphere(1.0, 8, 4));
        let h = unsafe { &*c.0 };
        assert!(h.tris.get().is_none());
        let r = ray([0.1, 0.2, 5.0], [0.0, 0.0, -1.0]);
        let first = cast(&c, &r, f32::INFINITY, false);
        assert_eq!(first.0, 1);
        assert!(
            h.tris.get().is_some(),
            "the first cast leaves the triangulation behind"
        );
        assert_eq!(
            cast(&c, &r, f32::INFINITY, false),
            first,
            "and the second cast agrees with it"
        );
        unsafe {
            assert_eq!(
                mid_mesh_transform(c.0, translation(0.0, 0.0, -3.0).as_ptr()),
                OK
            )
        };
        let h = unsafe { &*c.0 };
        assert!(h.tris.get().is_none(), "an edit drops it");
        let (s, hit) = cast(&c, &r, f32::INFINITY, false);
        assert_eq!(s, 1);
        assert!(
            hit.t > first.1.t + 2.9,
            "the moved sphere is farther away: {} vs {}",
            hit.t,
            first.1.t
        );
        // Asking for the triangle count builds it too.
        let d = M(mid_mesh_new_cuboid(1.0, 1.0, 1.0));
        let h = unsafe { &*d.0 };
        let mut n = 0usize;
        unsafe {
            assert_eq!(
                mid_mesh_triangulate(d.0, ptr::null_mut(), ptr::null_mut(), 0, &mut n),
                OK
            )
        };
        assert!(h.tris.get().is_some());
    }

    #[test]
    fn rays_from_several_threads_agree() {
        struct Shared(*const MidMesh);
        unsafe impl Send for Shared {}
        unsafe impl Sync for Shared {}
        let c = M(mid_mesh_new_uv_sphere(1.0, 32, 16));
        let shared = Shared(c.0);
        let r = ray([0.1, 0.2, 5.0], [0.0, 0.0, -1.0]);
        let want = {
            // The reference is made on a clone, so the shared handle's cache is still empty.
            let copy = M(unsafe { mid_mesh_clone(c.0) });
            cast(&copy, &r, f32::INFINITY, false)
        };
        std::thread::scope(|s| {
            for _ in 0..6 {
                s.spawn(|| {
                    let h = &shared;
                    for _ in 0..50 {
                        let mut hit = MidMeshHit::default();
                        let st =
                            unsafe { mid_mesh_raycast(h.0, &r, f32::INFINITY, false, &mut hit) };
                        assert_eq!((st, hit), want);
                    }
                });
            }
        });
    }

    // ── GPU streams ─────────────────────────────────────────────────────────

    fn streams(m: &M) -> (G, MidGpuStreamsView) {
        let mut g = ptr::null_mut();
        assert_eq!(unsafe { mid_mesh_gpu_streams(m.0, &mut g) }, OK);
        assert!(!g.is_null());
        let g = G(g);
        let mut v = unsafe { std::mem::zeroed::<MidGpuStreamsView>() };
        assert_eq!(unsafe { mid_gpu_streams_view(g.0, &mut v) }, OK);
        (g, v)
    }

    unsafe fn floats<'a>(p: *const f32, n: usize) -> &'a [f32] {
        slice::from_raw_parts(p, n)
    }

    #[test]
    fn streams_match_the_rust_streams() {
        let m = M(mid_mesh_new_uv_sphere(1.0, 12, 6));
        let rust = primitives::uv_sphere(1.0, 12, 6).gpu_streams();
        let (_g, v) = streams(&m);
        assert_eq!(v.vertex_count, rust.vertex_count);
        assert_eq!(v.index_count, rust.indices.len());
        assert_eq!(v.index_size, 2);
        assert_eq!(v._reserved, 0);
        assert_eq!(v.version, unsafe { mid_mesh_version(m.0) });
        assert_eq!(v.id, unsafe { mid_mesh_id(m.0) });
        unsafe {
            assert_eq!(
                floats(v.positions, v.vertex_count * 3),
                rust.positions.as_slice()
            );
            assert_eq!(
                floats(v.normals, v.vertex_count * 3),
                rust.normals.as_slice()
            );
            assert_eq!(floats(v.uvs, v.vertex_count * 2), rust.uvs.as_slice());
            let idx = slice::from_raw_parts(v.indices as *const u16, v.index_count);
            match &rust.indices {
                GpuIndices::U16(want) => assert_eq!(idx, want.as_slice()),
                GpuIndices::U32(_) => panic!("a small mesh should use 16-bit indices"),
            }
        }
    }

    #[test]
    fn a_mesh_with_no_uvs_has_a_null_uv_stream() {
        let pos = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let idx = [0u32, 1, 2];
        let mut out = ptr::null_mut();
        assert_eq!(
            unsafe {
                mid_mesh_from_triangles(
                    pos.as_ptr(),
                    3,
                    idx.as_ptr(),
                    3,
                    &mut out,
                    ptr::null_mut(),
                    0,
                )
            },
            OK
        );
        let m = M(out);
        let (_g, v) = streams(&m);
        assert!(v.uvs.is_null());
        assert_eq!((v.vertex_count, v.index_count), (3, 3));
        assert!(!v.positions.is_null() && !v.normals.is_null() && !v.indices.is_null());
    }

    #[test]
    fn an_empty_mesh_has_all_null_streams() {
        let m = M(mid_mesh_new_empty());
        let (_g, v) = streams(&m);
        assert_eq!((v.vertex_count, v.index_count), (0, 0));
        assert!(
            v.positions.is_null() && v.normals.is_null() && v.uvs.is_null() && v.indices.is_null()
        );
        assert_eq!(v.index_size, 2);
    }

    #[test]
    fn a_big_mesh_gets_32_bit_indices() {
        // 257 x 257 = 66049 vertices, more than 16-bit indices reach.
        let m = M(mid_mesh_new_grid(1.0, 1.0, 256, 256));
        let (_g, v) = streams(&m);
        assert!(v.vertex_count > 65536);
        assert_eq!(v.index_size, 4);
        let last = unsafe { *(v.indices as *const u32).add(v.index_count - 1) };
        assert!((last as usize) < v.vertex_count);
        assert_eq!(v.index_count, 256 * 256 * 6);
    }

    #[test]
    fn a_snapshot_outlives_and_ignores_the_mesh() {
        let m = M(mid_mesh_new_cuboid(2.0, 2.0, 2.0));
        let (g, v) = streams(&m);
        let before: Vec<f32> = unsafe { floats(v.positions, v.vertex_count * 3) }.to_vec();
        unsafe {
            assert_eq!(mid_mesh_transform(m.0, scale(5.0).as_ptr()), OK);
            assert!(mid_mesh_version(m.0) > v.version, "the mesh moved on");
        }
        drop(m);
        assert_eq!(
            unsafe { floats(v.positions, v.vertex_count * 3) },
            before.as_slice()
        );
        // A second view of the same snapshot gives the same pointers.
        let mut again = unsafe { std::mem::zeroed::<MidGpuStreamsView>() };
        assert_eq!(unsafe { mid_gpu_streams_view(g.0, &mut again) }, OK);
        assert_eq!(again.positions, v.positions);
        assert_eq!(again.indices, v.indices);
    }

    // ── instances ───────────────────────────────────────────────────────────

    fn copy_matrices(i: &I) -> Vec<f32> {
        let mut n = usize::MAX;
        assert_eq!(
            unsafe { mid_instances_copy_matrices(i.0, ptr::null_mut(), 0, &mut n) },
            OK
        );
        let mut buf = vec![0f32; n * 16];
        assert_eq!(
            unsafe { mid_instances_copy_matrices(i.0, buf.as_mut_ptr(), n, ptr::null_mut()) },
            OK
        );
        buf
    }

    fn visible(i: &I, local: &CAABB, vp: &[f32; 16]) -> Vec<u32> {
        let mut n = usize::MAX;
        assert_eq!(
            unsafe { mid_instances_visible(i.0, local, vp.as_ptr(), ptr::null_mut(), 0, &mut n) },
            OK
        );
        let mut out = vec![0u32; n];
        assert_eq!(
            unsafe {
                mid_instances_visible(
                    i.0,
                    local,
                    vp.as_ptr(),
                    out.as_mut_ptr(),
                    n,
                    ptr::null_mut(),
                )
            },
            OK
        );
        out
    }

    #[test]
    fn push_set_clear_and_read_back() {
        let i = I(mid_instances_new());
        unsafe {
            assert!(mid_instances_id(i.0) >= 1);
            assert_eq!(mid_instances_len(i.0), 0);
            let v0 = mid_instances_version(i.0);
            let mut idx = usize::MAX;
            assert_eq!(
                mid_instances_push(i.0, translation(1.0, 2.0, 3.0).as_ptr(), &mut idx),
                OK
            );
            assert_eq!(idx, 0);
            assert_eq!(
                mid_instances_push(i.0, translation(4.0, 5.0, 6.0).as_ptr(), &mut idx),
                OK
            );
            assert_eq!(idx, 1);
            assert_eq!(
                mid_instances_push(i.0, IDENTITY.as_ptr(), ptr::null_mut()),
                OK
            );
            assert_eq!(mid_instances_len(i.0), 3);
            assert!(mid_instances_version(i.0) > v0);

            let v1 = mid_instances_version(i.0);
            assert_eq!(
                mid_instances_set_transform(i.0, 2, translation(7.0, 8.0, 9.0).as_ptr()),
                OK
            );
            assert!(mid_instances_version(i.0) > v1);
            let flat = copy_matrices(&i);
            assert_eq!(flat.len(), 48);
            assert_eq!(&flat[12..15], &[1.0, 2.0, 3.0]);
            assert_eq!(&flat[28..31], &[4.0, 5.0, 6.0]);
            assert_eq!(&flat[44..47], &[7.0, 8.0, 9.0]);
            assert_eq!(flat[15], 1.0);

            let v2 = mid_instances_version(i.0);
            assert_eq!(mid_instances_clear(i.0), OK);
            assert_eq!(mid_instances_len(i.0), 0);
            assert!(mid_instances_version(i.0) > v2);
        }
    }

    #[test]
    fn set_transform_past_the_end_is_out_of_range_and_changes_nothing() {
        let i = I(mid_instances_new());
        unsafe {
            assert_eq!(
                mid_instances_set_transform(i.0, 0, IDENTITY.as_ptr()),
                OUT_OF_RANGE
            );
            assert_eq!(
                mid_instances_push(i.0, IDENTITY.as_ptr(), ptr::null_mut()),
                OK
            );
            let v = mid_instances_version(i.0);
            assert_eq!(
                mid_instances_set_transform(i.0, 1, translation(1.0, 1.0, 1.0).as_ptr()),
                OUT_OF_RANGE
            );
            assert_eq!(
                mid_instances_set_transform(i.0, usize::MAX, IDENTITY.as_ptr()),
                OUT_OF_RANGE
            );
            assert_eq!(mid_instances_version(i.0), v);
            assert_eq!(
                mid_instances_set_transform(i.0, 0, translation(1.0, 1.0, 1.0).as_ptr()),
                OK
            );
        }
    }

    #[test]
    fn non_finite_matrices_are_refused_everywhere() {
        let mut bad = IDENTITY;
        bad[13] = f32::NAN;
        let i = I(mid_instances_new());
        unsafe {
            assert_eq!(
                mid_instances_push(i.0, bad.as_ptr(), ptr::null_mut()),
                INVALID_ARGUMENT
            );
            assert_eq!(mid_instances_len(i.0), 0);
            assert_eq!(
                mid_instances_push(i.0, IDENTITY.as_ptr(), ptr::null_mut()),
                OK
            );
            assert_eq!(
                mid_instances_set_transform(i.0, 0, bad.as_ptr()),
                INVALID_ARGUMENT
            );
            assert_eq!(&copy_matrices(&i)[..], &IDENTITY[..]);

            let mut two = IDENTITY.to_vec();
            two.extend_from_slice(&bad);
            let mut out = junk::<MidInstances>();
            assert_eq!(
                mid_instances_from_matrices(two.as_ptr(), 2, &mut out),
                INVALID_ARGUMENT
            );
            assert!(out.is_null());

            let b = aabb([-0.5; 3], [0.5; 3]);
            assert_eq!(
                mid_instances_visible(i.0, &b, bad.as_ptr(), ptr::null_mut(), 0, ptr::null_mut()),
                INVALID_ARGUMENT
            );
            let nan_box = aabb([f32::NAN, 0.0, 0.0], [1.0; 3]);
            assert_eq!(
                mid_instances_visible(
                    i.0,
                    &nan_box,
                    IDENTITY.as_ptr(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut()
                ),
                INVALID_ARGUMENT
            );
            let mut o = b;
            assert_eq!(
                mid_instances_bounds(i.0, &nan_box, &mut o),
                INVALID_ARGUMENT
            );
        }
    }

    #[test]
    fn copy_matrices_keeps_every_element_in_place() {
        // 16 distinct values per matrix, so a swapped column or row shows up.
        let n = 7usize;
        let flat: Vec<f32> = (0..n * 16).map(|k| k as f32 + 0.5).collect();
        let mut out = ptr::null_mut();
        assert_eq!(
            unsafe { mid_instances_from_matrices(flat.as_ptr(), n, &mut out) },
            OK
        );
        let i = I(out);
        assert_eq!(copy_matrices(&i), flat);
        // And it is the layout `Instances::matrices_flat` produces: the two must not drift.
        assert_eq!(unsafe { &*i.0 }.instances().matrices_flat(), flat);
        // A buffer longer than needed keeps its tail.
        let mut buf = vec![-1.0f32; n * 16 + 5];
        let mut count = 0usize;
        assert_eq!(
            unsafe { mid_instances_copy_matrices(i.0, buf.as_mut_ptr(), n + 1, &mut count) },
            OK
        );
        assert_eq!(count, n);
        assert_eq!(&buf[..n * 16], &flat[..]);
        assert!(buf[n * 16..].iter().all(|&v| v == -1.0));
        // A refused call writes nothing.
        let mut small = vec![-1.0f32; n * 16];
        assert_eq!(
            unsafe { mid_instances_copy_matrices(i.0, small.as_mut_ptr(), n - 1, &mut count) },
            BUFFER_TOO_SMALL
        );
        assert!(small.iter().all(|&v| v == -1.0));
    }

    #[test]
    fn from_matrices_round_trips() {
        let mats: Vec<f32> = (0..5)
            .flat_map(|k| translation(k as f32, 2.0 * k as f32, -(k as f32)))
            .collect();
        let mut out = ptr::null_mut();
        assert_eq!(
            unsafe { mid_instances_from_matrices(mats.as_ptr(), 5, &mut out) },
            OK
        );
        let i = I(out);
        assert_eq!(unsafe { mid_instances_len(i.0) }, 5);
        assert_eq!(copy_matrices(&i), mats);
        // Zero instances need no pointer.
        let mut out = ptr::null_mut();
        assert_eq!(
            unsafe { mid_instances_from_matrices(ptr::null(), 0, &mut out) },
            OK
        );
        assert_eq!(unsafe { mid_instances_len(out) }, 0);
        unsafe { mid_instances_free(out) };
        // A count whose float count overflows.
        let mut out = ptr::null_mut();
        assert_eq!(
            unsafe { mid_instances_from_matrices(mats.as_ptr(), usize::MAX / 8, &mut out) },
            INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { mid_instances_from_matrices(mats.as_ptr(), usize::MAX, &mut out) },
            INVALID_ARGUMENT
        );
    }

    #[test]
    fn matrices_copy_out_follows_the_buffer_rules() {
        let i = I(mid_instances_new());
        unsafe {
            for k in 0..4 {
                mid_instances_push(
                    i.0,
                    translation(k as f32, 0.0, 0.0).as_ptr(),
                    ptr::null_mut(),
                );
            }
            let mut n = 0usize;
            let mut buf = [-1.0f32; 16 * 4 + 5];
            assert_eq!(
                mid_instances_copy_matrices(i.0, buf.as_mut_ptr(), 3, &mut n),
                BUFFER_TOO_SMALL
            );
            assert_eq!(n, 4);
            assert!(buf.iter().all(|v| *v == -1.0));
            assert_eq!(
                mid_instances_copy_matrices(i.0, buf.as_mut_ptr(), 4, &mut n),
                OK
            );
            assert_eq!(n, 4);
            assert!(
                buf[64..].iter().all(|v| *v == -1.0),
                "no write past 16 * cap"
            );
        }
    }

    #[test]
    fn instance_clone_diverges_on_edit() {
        let a = I(mid_instances_new());
        unsafe {
            mid_instances_push(a.0, translation(1.0, 0.0, 0.0).as_ptr(), ptr::null_mut());
            let b = I(mid_instances_clone(a.0));
            assert_ne!(mid_instances_id(a.0), mid_instances_id(b.0));
            assert_eq!(mid_instances_version(a.0), mid_instances_version(b.0));
            mid_instances_set_transform(a.0, 0, translation(9.0, 0.0, 0.0).as_ptr());
            assert_eq!(copy_matrices(&b)[12], 1.0);
            assert_eq!(copy_matrices(&a)[12], 9.0);
        }
    }

    #[test]
    fn culling_keeps_what_the_clip_cube_touches() {
        // With an identity view-projection the frustum is the clip cube, [-1, 1] on each axis.
        // A unit box around each instance reaches 0.5 either side of its position.
        let xs = [0.0f32, 1.4, 1.6, -3.0, -1.4, 0.0];
        let ys = [0.0f32, 0.0, 0.0, 0.0, 0.0, 1.6];
        let i = I(mid_instances_new());
        for (x, y) in xs.iter().zip(&ys) {
            unsafe { mid_instances_push(i.0, translation(*x, *y, 0.0).as_ptr(), ptr::null_mut()) };
        }
        let local = aabb([-0.5; 3], [0.5; 3]);
        assert_eq!(visible(&i, &local, &IDENTITY), vec![0, 1, 4]);

        // A bigger local box (reach 0.7) also takes the ones at 1.6, 0.9 inside the cube's edge.
        let big = aabb([-0.7; 3], [0.7; 3]);
        assert_eq!(visible(&i, &big, &IDENTITY), vec![0, 1, 2, 4, 5]);

        // A smaller clip volume (the view-projection scales by 2) halves the reach.
        let mut narrow = IDENTITY;
        narrow[0] = 2.0;
        narrow[5] = 2.0;
        assert_eq!(visible(&i, &local, &narrow), vec![0]);
    }

    #[test]
    fn culling_refuses_a_small_buffer_and_reports_the_count() {
        let i = I(mid_instances_new());
        for k in 0..5 {
            unsafe {
                mid_instances_push(
                    i.0,
                    translation(0.1 * k as f32, 0.0, 0.0).as_ptr(),
                    ptr::null_mut(),
                )
            };
        }
        let local = aabb([-0.1; 3], [0.1; 3]);
        let mut n = 0usize;
        let mut out = [42u32; 8];
        unsafe {
            assert_eq!(
                mid_instances_visible(i.0, &local, IDENTITY.as_ptr(), out.as_mut_ptr(), 4, &mut n),
                BUFFER_TOO_SMALL
            );
            assert_eq!(n, 5);
            assert!(out.iter().all(|v| *v == 42));
            assert_eq!(
                mid_instances_visible(i.0, &local, IDENTITY.as_ptr(), out.as_mut_ptr(), 5, &mut n),
                OK
            );
        }
        assert_eq!(&out[..5], &[0, 1, 2, 3, 4]);
        assert_eq!(&out[5..], &[42, 42, 42]);
    }

    #[test]
    fn instance_bounds_cover_every_instance() {
        let i = I(mid_instances_new());
        let local = aabb([-1.0; 3], [1.0; 3]);
        let mut out = aabb([9.0; 3], [9.0; 3]);
        unsafe {
            assert_eq!(mid_instances_bounds(i.0, &local, &mut out), 0);
            assert_eq!(out.min.x, 9.0, "an empty list leaves *out alone");
            mid_instances_push(i.0, translation(10.0, 0.0, 0.0).as_ptr(), ptr::null_mut());
            mid_instances_push(i.0, translation(-5.0, 3.0, 0.0).as_ptr(), ptr::null_mut());
            assert_eq!(mid_instances_bounds(i.0, &local, &mut out), 1);
        }
        assert_eq!([out.min.x, out.min.y, out.min.z], [-6.0, -1.0, -1.0]);
        assert_eq!([out.max.x, out.max.y, out.max.z], [11.0, 4.0, 1.0]);
    }

    // ── against the Rust API, on random input ───────────────────────────────

    #[test]
    fn random_primitives_agree_with_the_rust_api_in_every_column() {
        let mut rng = Lcg(0xfeed_f00d);
        for round in 0..40 {
            let r = rng.range(0.2, 3.0);
            let h = rng.range(0.2, 3.0);
            let seg = rng.int(3, 20);
            let rings = rng.int(2, 10);
            let (m, rust) = match round % 6 {
                0 => (
                    M(mid_mesh_new_grid(r, h, seg, rings)),
                    primitives::grid(r, h, seg, rings),
                ),
                1 => (
                    M(mid_mesh_new_cuboid(r, h, r + h)),
                    primitives::cuboid(Vec3::new(r, h, r + h)),
                ),
                2 => (
                    M(mid_mesh_new_uv_sphere(r, seg, rings)),
                    primitives::uv_sphere(r, seg, rings),
                ),
                3 => (
                    M(mid_mesh_new_capsule(r, h, seg, rings)),
                    primitives::capsule(r, h, seg, rings),
                ),
                4 => (
                    M(mid_mesh_new_cylinder(r, h, seg, true)),
                    primitives::cylinder(r, h, seg, true),
                ),
                _ => (
                    M(mid_mesh_new_cylinder(r, h, seg, false)),
                    primitives::cylinder(r, h, seg, false),
                ),
            };
            assert_eq!(
                read_f32(&m, mid_mesh_copy_positions),
                flatten(rust.positions()),
                "round {round}"
            );
            assert_eq!(read_u32(&m, mid_mesh_copy_edges, 2), flatten(rust.edges()));
            assert_eq!(
                read_u32(&m, mid_mesh_copy_face_offsets, 1),
                rust.face_offsets()
            );
            assert_eq!(
                read_u32(&m, mid_mesh_copy_corner_verts, 1),
                rust.corner_verts()
            );
            assert_eq!(
                read_u32(&m, mid_mesh_copy_corner_edges, 1),
                rust.corner_edges()
            );
            assert_eq!(
                read_f32(&m, mid_mesh_copy_vertex_normals),
                flatten(&rust.vertex_normals())
            );
            let tris = rust.triangulate();
            let mut n = 0usize;
            let mut verts = vec![0u32; tris.len() * 3];
            let mut faces = vec![0u32; tris.len()];
            assert_eq!(
                unsafe {
                    mid_mesh_triangulate(
                        m.0,
                        verts.as_mut_ptr(),
                        faces.as_mut_ptr(),
                        tris.len(),
                        &mut n,
                    )
                },
                OK
            );
            assert_eq!(n, tris.len());
            assert_eq!(verts, tris.vert_indices(&rust));
            assert_eq!(faces, tris.faces);

            let mut b = aabb([0.0; 3], [0.0; 3]);
            assert_eq!(unsafe { mid_mesh_bounds(m.0, &mut b) }, 1);
            let rb = rust.bounds().unwrap();
            assert_eq!([b.min.x, b.min.y, b.min.z], rb.min.to_array()[..3]);
            assert_eq!([b.max.x, b.max.y, b.max.z], rb.max.to_array()[..3]);

            let want = rust.gpu_streams();
            let (_g, v) = streams(&m);
            assert_eq!(v.vertex_count, want.vertex_count);
            unsafe {
                assert_eq!(
                    floats(v.positions, v.vertex_count * 3),
                    want.positions.as_slice()
                );
                assert_eq!(
                    floats(v.normals, v.vertex_count * 3),
                    want.normals.as_slice()
                );
                assert_eq!(floats(v.uvs, v.vertex_count * 2), want.uvs.as_slice());
            }
            assert_eq!(v.index_count, want.indices.len());

            // Rays: aimed at random points near the mesh from random directions.
            for _ in 0..40 {
                let target = [rng.range(-r, r), rng.range(-h, h), rng.range(-r, r)];
                let dir = [
                    rng.range(-1.0, 1.0),
                    rng.range(-1.0, 1.0),
                    rng.range(-1.0, 1.0),
                ];
                let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
                if len < 0.1 {
                    continue;
                }
                let dist = rng.range(2.0, 8.0);
                let origin = [
                    target[0] - dir[0] / len * dist,
                    target[1] - dir[1] / len * dist,
                    target[2] - dir[2] / len * dist,
                ];
                let scale = rng.range(0.01, 40.0);
                let max_t = if rng.int(0, 2) == 0 {
                    f32::INFINITY
                } else {
                    rng.range(0.0, 10.0)
                };
                let cull = rng.int(0, 1) == 1;
                let c = ray(origin, [dir[0] * scale, dir[1] * scale, dir[2] * scale]);
                let (st, hit) = cast(&m, &c, max_t, cull);
                let rr = Ray3::new(
                    Vec3::from_array(origin),
                    Vec3::new(dir[0] * scale, dir[1] * scale, dir[2] * scale),
                )
                .unwrap();
                let rh = rust.raycast(
                    rr,
                    RayCastOptions {
                        max_t,
                        cull_backfaces: cull,
                    },
                );
                match rh {
                    Some(h) => {
                        assert_eq!(st, 1, "round {round}: Rust hit, C missed");
                        assert_eq!(hit, MidMeshHit::from(h));
                    }
                    None => assert_eq!(st, 0, "round {round}: Rust missed, C hit"),
                }
            }
        }
    }

    #[test]
    fn random_instance_lists_agree_with_the_rust_culling() {
        let mut rng = Lcg(0xc0ffee);
        for _ in 0..20 {
            let n = rng.int(0, 200) as usize;
            let mut flat = Vec::new();
            let mut mats = Vec::new();
            for _ in 0..n {
                let m = translation(
                    rng.range(-4.0, 4.0),
                    rng.range(-4.0, 4.0),
                    rng.range(-4.0, 4.0),
                );
                flat.extend_from_slice(&m);
                mats.push(mat_from_slice(&m));
            }
            let mut out = ptr::null_mut();
            assert_eq!(
                unsafe { mid_instances_from_matrices(flat.as_ptr(), n, &mut out) },
                OK
            );
            let i = I(out);
            let local = AABB::new(Vec3::splat(-0.5), Vec3::splat(0.5));
            let mut vp = IDENTITY;
            vp[0] = rng.range(0.2, 1.5);
            vp[5] = rng.range(0.2, 1.5);
            let want = Instances::from_transforms(mats.clone())
                .visible(&local, &Frustum::from_mat4(&mat_from_slice(&vp)));
            assert_eq!(visible(&i, &CAABB::from(local), &vp), want);
            assert_eq!(
                copy_matrices(&i),
                Instances::from_transforms(mats).matrices_flat()
            );
        }
    }
}
