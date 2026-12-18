// crates/mid-geom/ffi-smoke-test/mid_geom.h
//
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "ffi-smoke-test/mid_geom.h"
//
// Hand-written to match crates/mid-geom/src/ffi.rs (shapes, by value) and
// crates/mid-geom/src/ffi_mesh.rs (meshes, instances and GPU streams, opaque
// handles) exactly -- not auto-generated, the same convention as mid_ecs.h and
// mid_net.h. If either Rust file changes, change this by hand alongside it.
// Two checks keep it honest: crates/mid-geom/tests/ffi_header.rs compares the
// function names, argument counts and status numbers with the Rust source on
// every `cargo test`, and test.c (next to this file) is compiled against it and
// run against the real library, so a layout or ABI mistake fails there.
//
// Conventions
//   * Functions that can fail return int32_t: MID_GEOM_OK (0) or a negative
//     MID_GEOM_* code. Yes/no queries that are not errors (mid_mesh_bounds,
//     mid_mesh_raycast, mid_instances_bounds) return 1 for yes, 0 for no.
//   * A handle (MidMesh, MidInstances, MidGpuStreams) is made by this library
//     and freed by its own *_free exactly once. *_free(NULL) does nothing.
//   * Reading data out of a mesh copies it into YOUR buffer: pass a NULL buffer
//     to learn the element count (written to *count), then call again with room
//     for that many elements. A buffer that is too small gets
//     MID_GEOM_BUFFER_TOO_SMALL and is left untouched. No function hands out a
//     pointer into a live mesh. The one exception is MidGpuStreams, a snapshot
//     that owns its buffers: pointers from mid_gpu_streams_view stay valid
//     until mid_gpu_streams_free.
//   * Matrices passed to the handle API are 16 floats, column-major (x axis
//     first). Boxes and rays are passed by pointer. A NaN or infinity in a
//     matrix, box or ray is refused with MID_GEOM_INVALID_ARGUMENT.
//   * Threads: a function that takes a const handle only reads it, so any
//     number of them can run at once on one handle. A function that takes a
//     non-const handle needs the handle to itself.
//   * The by-value shape functions at the end of this file (mid_rect_*,
//     mid_aabb_*, ...) pass and return structs by value, which is the older
//     style of this library. Their rays take a UNIT direction (it is not
//     normalised for you); mid_mesh_raycast normalises its own.
#ifndef MID_GEOM_H
#define MID_GEOM_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// --- Status codes (see ffi_mesh.rs's MidGeomStatus) ---
// -1, -3 and -5 mean the same as in mid_ecs.h and mid_net.h; the rest are this
// library's own.
#define MID_GEOM_OK                0
#define MID_GEOM_NULL_POINTER     -1  // a required pointer was NULL
#define MID_GEOM_INVALID_ARGUMENT -2  // NaN/infinity, zero ray direction, count overflow
#define MID_GEOM_INTERNAL_PANIC   -3  // something inside the library panicked
#define MID_GEOM_INVALID_MESH     -4  // the arrays do not describe a valid mesh
#define MID_GEOM_BUFFER_TOO_SMALL -5  // output buffer smaller than the count
#define MID_GEOM_OUT_OF_RANGE     -6  // an index past the end

// --- Math types (layouts of mid-math's CVec2/CVec3/CQuat/CMat4) ---
// Guarded so a future shared math header can define them once.
#ifndef MID_MATH_C_TYPES
#define MID_MATH_C_TYPES

typedef struct MidVec2 { float x, y; } MidVec2;

// 16 bytes: the last float is padding, always 0.
typedef struct MidVec3 { float x, y, z, _pad; } MidVec3;

typedef struct MidQuat { float x, y, z, w; } MidQuat;

// Four columns of four floats, 16-byte aligned.
#if defined(_MSC_VER)
#define MID_ALIGN16 __declspec(align(16))
#else
#define MID_ALIGN16 __attribute__((aligned(16)))
#endif
typedef struct MID_ALIGN16 MidMat4 { float cols[4][4]; } MidMat4;

#endif // MID_MATH_C_TYPES

// --- Shape types, passed by value ---
typedef struct MidRect       { MidVec2 min, max; } MidRect;
typedef struct MidCircle     { MidVec2 center; float radius; } MidCircle;
typedef struct MidAABB       { MidVec3 min, max; } MidAABB;
typedef struct MidSphere     { MidVec3 center; float radius; } MidSphere;
typedef struct MidCapsule    { MidVec3 base, tip; float radius; } MidCapsule;
typedef struct MidPlane      { MidVec3 normal; float d; } MidPlane;
typedef struct MidRay2       { MidVec2 origin, direction; } MidRay2;
typedef struct MidRay3       { MidVec3 origin, direction; } MidRay3;
typedef struct MidTransform2D { MidVec2 position; float rotation; MidVec2 scale; } MidTransform2D;
typedef struct MidTransform  { MidVec3 position; MidQuat rotation; MidVec3 scale; } MidTransform;

// --- Opaque handles ---
typedef struct MidMesh MidMesh;
typedef struct MidInstances MidInstances;
typedef struct MidGpuStreams MidGpuStreams;

// The result of one mid_mesh_raycast. 48 bytes, no padding.
typedef struct MidMeshHit {
    float t;              // distance along the ray
    float point[3];       // the hit point
    float normal[3];      // unit geometric normal of the triangle, following its winding
    uint32_t face;        // the face that was hit
    uint32_t triangle;    // the triangle hit: an index into mid_mesh_triangulate's output
    float barycentric[3]; // weights for the triangle's three corners; they sum to 1
} MidMeshHit;

// What a MidGpuStreams holds. Pointers point into the snapshot and stay valid
// until mid_gpu_streams_free. An empty stream has a NULL pointer; uvs is NULL
// when the mesh has no uv_map.
//   positions, normals: vertex_count * 3 floats
//   uvs:                vertex_count * 2 floats
//   indices:            index_count values of index_size bytes (uint16_t when
//                       index_size is 2, uint32_t when it is 4); 3 per triangle
typedef struct MidGpuStreamsView {
    uint64_t id;          // the mesh's mid_mesh_id when the snapshot was taken
    uint64_t version;     // the mesh's version then; if mid_mesh_version differs now, snapshot again
    size_t vertex_count;
    size_t index_count;
    uint32_t index_size;  // 2 or 4
    uint32_t _reserved;   // always 0
    const float *positions;
    const float *normals;
    const float *uvs;
    const void *indices;
} MidGpuStreamsView;

// ============================================================================
//  Mesh: making and freeing
// ============================================================================

// A mesh with no vertices, edges or faces. NULL only if something panicked.
MidMesh *mid_mesh_new_empty(void);

// Primitives. Sizes are taken as absolute values (NaN/infinity count as 0);
// segment, ring and cell counts are clamped to their minimum..16384.
// A flat grid in the XZ plane facing +Y (cells at least 1).
MidMesh *mid_mesh_new_grid(float size_x, float size_z, uint32_t cells_x, uint32_t cells_z);
// A single quad in the XZ plane facing +Y.
MidMesh *mid_mesh_new_plane(float size_x, float size_z);
// A box of 8 vertices and 6 quads.
MidMesh *mid_mesh_new_cuboid(float size_x, float size_y, float size_z);
// A UV sphere (segments at least 3, rings at least 2), poles on the Y axis.
MidMesh *mid_mesh_new_uv_sphere(float radius, uint32_t segments, uint32_t rings);
// A capsule along Y (segments at least 3, rings at least 1 per hemisphere).
MidMesh *mid_mesh_new_capsule(float radius, float height, uint32_t segments, uint32_t rings);
// A cylinder along Y (segments at least 3), with flat end caps when caps is true.
MidMesh *mid_mesh_new_cylinder(float radius, float height, uint32_t segments, bool caps);

// Builds a triangle mesh from vert_count*3 position floats and index_count
// vertex indices (three per triangle). Edges are derived. On success *out is a
// new handle; on any error it is NULL. err (may be NULL) receives a
// NUL-terminated message of at most err_len bytes: empty on success, the reason
// on MID_GEOM_INVALID_MESH. positions / indices may be NULL when their count is 0.
int32_t mid_mesh_from_triangles(const float *positions, size_t vert_count,
                                const uint32_t *indices, size_t index_count,
                                MidMesh **out, char *err, size_t err_len);

// Builds a mesh of any faces (n-gons included): face_offsets has face_count + 1
// values, starting at 0, the last equal to corner_count; corner_verts lists the
// vertices of each face in order (counter-clockwise seen from outside). Result
// and err as in mid_mesh_from_triangles.
int32_t mid_mesh_from_faces(const float *positions, size_t vert_count,
                            const uint32_t *face_offsets, size_t offsets_len,
                            const uint32_t *corner_verts, size_t corner_count,
                            MidMesh **out, char *err, size_t err_len);

// Frees a mesh. NULL is a no-op.
void mid_mesh_free(MidMesh *mesh);

// A copy that shares every column with the original until one side is edited,
// with a new id. NULL for a NULL mesh.
MidMesh *mid_mesh_clone(const MidMesh *mesh);

// ============================================================================
//  Mesh: identity and counts (all 0 for a NULL mesh)
// ============================================================================

// Real ids and versions start at 1. A renderer keys its GPU buffers by id and
// re-uploads when the version changes.
uint64_t mid_mesh_id(const MidMesh *mesh);
uint64_t mid_mesh_version(const MidMesh *mesh);
size_t mid_mesh_vert_count(const MidMesh *mesh);
size_t mid_mesh_edge_count(const MidMesh *mesh);
size_t mid_mesh_face_count(const MidMesh *mesh);
size_t mid_mesh_corner_count(const MidMesh *mesh);

// ============================================================================
//  Mesh: copy-out. Every function below: out may be NULL (size query), count
//  may be NULL, and *count gets the element count whenever the mesh is valid.
// ============================================================================

// 3 floats per vertex; out needs 3 * cap_verts floats.
int32_t mid_mesh_copy_positions(const MidMesh *mesh, float *out, size_t cap_verts, size_t *count);
// 2 vertex indices per edge; out needs 2 * cap_edges values.
int32_t mid_mesh_copy_edges(const MidMesh *mesh, uint32_t *out, size_t cap_edges, size_t *count);
// face_count + 1 values; face f owns corners offsets[f] .. offsets[f + 1].
int32_t mid_mesh_copy_face_offsets(const MidMesh *mesh, uint32_t *out, size_t cap, size_t *count);
// Per corner, the vertex it sits on.
int32_t mid_mesh_copy_corner_verts(const MidMesh *mesh, uint32_t *out, size_t cap_corners, size_t *count);
// Per corner, the edge from this corner to the next corner of its face.
int32_t mid_mesh_copy_corner_edges(const MidMesh *mesh, uint32_t *out, size_t cap_corners, size_t *count);

// ============================================================================
//  Mesh: normals, triangulation, measures
// ============================================================================

// One unit normal per face, 3 floats each.
int32_t mid_mesh_copy_face_normals(const MidMesh *mesh, float *out, size_t cap_faces, size_t *count);
// One smooth (angle-weighted) normal per vertex, 3 floats each.
int32_t mid_mesh_copy_vertex_normals(const MidMesh *mesh, float *out, size_t cap_verts, size_t *count);
// One normal per corner (flat on sharp faces, smooth elsewhere), 3 floats each.
int32_t mid_mesh_copy_corner_normals(const MidMesh *mesh, float *out, size_t cap_corners, size_t *count);

// Triangulates (ear clipping) and copies: out_verts gets 3 vertex indices per
// triangle, out_faces the face each triangle came from; either may be NULL. With
// both NULL only *count (the triangle count) is written. cap_tris counts
// triangles for both buffers. The triangulation is kept inside the handle, so a
// later mid_mesh_raycast does not repeat the work.
int32_t mid_mesh_triangulate(const MidMesh *mesh, uint32_t *out_verts, uint32_t *out_faces,
                             size_t cap_tris, size_t *count);

// The bounding box: 1 and *out filled when the mesh has vertices; 0 and *out
// left alone when it has none.
int32_t mid_mesh_bounds(const MidMesh *mesh, MidAABB *out);

// Total face area; signed volume (positive for a closed mesh wound
// counter-clockwise outward). 0 for NULL.
float mid_mesh_surface_area(const MidMesh *mesh);
float mid_mesh_signed_volume(const MidMesh *mesh);

// Moves every vertex by the matrix (16 floats, column-major, as a point
// transform). The version goes up, columns are unshared from any clone, and the
// kept triangulation is dropped. A non-finite matrix is refused, nothing changes.
int32_t mid_mesh_transform(MidMesh *mesh, const float *m);

// ============================================================================
//  Mesh: ray cast
// ============================================================================

// Nearest hit of a ray on the mesh: 1 and *out filled (out may be NULL) on a
// hit, 0 on a miss. The direction is normalised here (a zero or non-finite one
// is refused), so t is a distance. Hits farther than max_t are ignored (pass
// INFINITY for no limit; NaN is refused). With cull_backfaces, triangles the ray
// meets from behind are ignored. The first call on a mesh triangulates it; the
// handle keeps the result.
int32_t mid_mesh_raycast(const MidMesh *mesh, const MidRay3 *ray, float max_t,
                         bool cull_backfaces, MidMeshHit *out);

// ============================================================================
//  GPU streams snapshot
// ============================================================================

// Triangulates the mesh and flattens it into position, normal and uv streams
// plus an index list (16-bit up to 65536 vertices, else 32-bit). *out receives a
// snapshot that owns the streams (NULL on error). Later edits to the mesh do not
// change it.
int32_t mid_mesh_gpu_streams(const MidMesh *mesh, MidGpuStreams **out);
// Fills *out with pointers into the snapshot, valid until mid_gpu_streams_free.
int32_t mid_gpu_streams_view(const MidGpuStreams *streams, MidGpuStreamsView *out);
// Frees a snapshot. NULL is a no-op. Every pointer from its view is dead after.
void mid_gpu_streams_free(MidGpuStreams *streams);

// ============================================================================
//  Instances
// ============================================================================

// An empty instance list. NULL only if something panicked.
MidInstances *mid_instances_new(void);
// count instances from 16 * count floats (each a column-major matrix). matrices
// may be NULL when count is 0. A non-finite matrix refuses the whole list; *out
// is NULL on any error.
int32_t mid_instances_from_matrices(const float *matrices, size_t count, MidInstances **out);
// A copy that shares its columns until one side is edited, with a new id.
MidInstances *mid_instances_clone(const MidInstances *inst);
// Frees a list. NULL is a no-op.
void mid_instances_free(MidInstances *inst);

// 0 for a NULL list. The version goes up with every edit.
uint64_t mid_instances_id(const MidInstances *inst);
uint64_t mid_instances_version(const MidInstances *inst);
size_t mid_instances_len(const MidInstances *inst);

// Appends an instance; *index_out (may be NULL) receives its index.
int32_t mid_instances_push(MidInstances *inst, const float *m, size_t *index_out);
// Sets one transform; MID_GEOM_OUT_OF_RANGE when index is past the end.
int32_t mid_instances_set_transform(MidInstances *inst, size_t index, const float *m);
// Removes every instance.
int32_t mid_instances_clear(MidInstances *inst);

// The transforms as 16 floats each, column-major: the layout of an instance
// buffer. out needs 16 * cap floats.
int32_t mid_instances_copy_matrices(const MidInstances *inst, float *out, size_t cap, size_t *count);

// The indices of the instances that may be inside a view frustum, in order.
// local is the box of the mesh being drawn (before any instance transform);
// view_proj is 16 floats, projection * view, column-major. Conservative: it can
// keep an instance just outside a corner, never drops a visible one. The near
// plane used is OpenGL's (z >= -w); for a Direct3D/Vulkan projection (0 <= z <= w)
// that is slightly farther out, so the result is still conservative.
// Cost: a size query (out == NULL) here does the whole cull, because the count
// is the answer. Size the buffer with mid_instances_len() (always enough) and
// fill it in one call; count-then-fill runs the cull twice.
int32_t mid_instances_visible(const MidInstances *inst, const MidAABB *local,
                              const float *view_proj, uint32_t *out, size_t cap, size_t *count);

// The box around every instance of a mesh whose own box is local: 1 and *out
// filled, or 0 (out left alone) for an empty list.
int32_t mid_instances_bounds(const MidInstances *inst, const MidAABB *local, MidAABB *out);

// ============================================================================
//  Shapes, by value (crates/mid-geom/src/ffi.rs)
// ============================================================================

// --- Rect ---
MidRect mid_rect_new(MidVec2 min, MidVec2 max);
MidVec2 mid_rect_center(MidRect r);
MidVec2 mid_rect_size(MidRect r);
bool mid_rect_contains_point(MidRect r, MidVec2 p);
bool mid_rect_intersects_rect(MidRect a, MidRect b);
MidRect mid_rect_expand_to_include(MidRect r, MidVec2 p);
MidRect mid_rect_merge(MidRect a, MidRect b);

// --- Circle ---
MidCircle mid_circle_new(MidVec2 center, float radius);
bool mid_circle_contains_point(MidCircle c, MidVec2 p);
bool mid_circle_intersects_circle(MidCircle a, MidCircle b);
bool mid_circle_intersects_rect(MidCircle c, MidRect r);

// --- AABB ---
MidAABB mid_aabb_new(MidVec3 min, MidVec3 max);
MidVec3 mid_aabb_center(MidAABB a);
MidVec3 mid_aabb_size(MidAABB a);
float mid_aabb_surface_area(MidAABB a);
bool mid_aabb_contains_point(MidAABB a, MidVec3 p);
bool mid_aabb_intersects_aabb(MidAABB a, MidAABB b);
bool mid_aabb_intersects_sphere(MidAABB a, MidSphere s);
MidAABB mid_aabb_merge(MidAABB a, MidAABB b);
MidAABB mid_aabb_expand(MidAABB a, float amount);
MidVec3 mid_aabb_closest_point(MidAABB a, MidVec3 p);

// --- Sphere ---
MidSphere mid_sphere_new(MidVec3 center, float radius);
bool mid_sphere_contains_point(MidSphere s, MidVec3 p);
bool mid_sphere_intersects_sphere(MidSphere a, MidSphere b);
bool mid_sphere_intersects_aabb(MidSphere s, MidAABB a);
float mid_sphere_signed_distance(MidSphere s, MidVec3 p);
MidAABB mid_sphere_bounding_aabb(MidSphere s);

// --- Capsule ---
MidCapsule mid_capsule_new(MidVec3 base, MidVec3 tip, float radius);
bool mid_capsule_contains_point(MidCapsule c, MidVec3 p);
bool mid_capsule_intersects_sphere(MidCapsule c, MidSphere s);
bool mid_capsule_intersects_capsule(MidCapsule a, MidCapsule b);

// --- Plane ---
MidPlane mid_plane_from_normal_point(MidVec3 n, MidVec3 p);
float mid_plane_signed_distance(MidPlane pl, MidVec3 p);
MidVec3 mid_plane_project_point(MidPlane pl, MidVec3 p);

// --- Ray3 --- (direction must be a unit vector; each returns the distance t
// along the ray, or -1.0 for a miss)
MidVec3 mid_ray3_at(MidRay3 r, float t);
float mid_ray3_intersects_sphere(MidRay3 r, MidSphere s);
float mid_ray3_intersects_aabb(MidRay3 r, MidAABB a);
float mid_ray3_intersects_plane(MidRay3 r, MidPlane pl);

// --- Transform ---
MidTransform mid_transform_identity(void);
MidVec3 mid_transform_transform_point(MidTransform t, MidVec3 p);
MidVec3 mid_transform_transform_vector(MidTransform t, MidVec3 v);
MidVec3 mid_transform_inverse_transform_point(MidTransform t, MidVec3 p);
MidMat4 mid_transform_to_mat4(MidTransform t);
MidTransform mid_transform_compose(MidTransform parent, MidTransform child);

#ifdef __cplusplus
}
#endif

#endif // MID_GEOM_H
