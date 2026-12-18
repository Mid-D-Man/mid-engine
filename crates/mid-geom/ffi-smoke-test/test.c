// crates/mid-geom/ffi-smoke-test/test.c
//
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "ffi-smoke-test/test.c"
//
// Real end-to-end FFI verification of the whole mid-geom C API: an actual C
// program compiled with gcc against mid_geom.h and linked against
// libmid_geom.so (and, in a second build, libmid_geom.a). Covers the by-value
// shape functions of src/ffi.rs and the handle API of src/ffi_mesh.rs. The
// output format ("ok:   ..." / "FAIL: ... (line N)" and the closing
// "=== N check(s) failed ===" line) is what scripts/mid_geom_ffi_results.py
// parses.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mid_geom.h"

static int failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { printf("FAIL: %s (line %d)\n", msg, __LINE__); failures++; } \
    else { printf("ok:   %s\n", msg); } \
} while (0)

// ---------------------------------------------------------------------------
// Layout: what the header says must be what the Rust side lays out. A mismatch
// here would make every by-value call and every out-struct read garbage.
// ---------------------------------------------------------------------------
_Static_assert(sizeof(MidVec2) == 8, "MidVec2 is 8 bytes");
_Static_assert(sizeof(MidVec3) == 16, "MidVec3 is 16 bytes");
_Static_assert(sizeof(MidQuat) == 16, "MidQuat is 16 bytes");
_Static_assert(sizeof(MidMat4) == 64, "MidMat4 is 64 bytes");
_Static_assert(_Alignof(MidMat4) == 16, "MidMat4 is 16-byte aligned");
_Static_assert(sizeof(MidAABB) == 32, "MidAABB is 32 bytes");
_Static_assert(sizeof(MidSphere) == 20, "MidSphere is 20 bytes");
_Static_assert(sizeof(MidRay3) == 32, "MidRay3 is 32 bytes");
_Static_assert(sizeof(MidMeshHit) == 48, "MidMeshHit is 48 bytes");
_Static_assert(offsetof(MidMeshHit, point) == 4, "MidMeshHit.point at 4");
_Static_assert(offsetof(MidMeshHit, normal) == 16, "MidMeshHit.normal at 16");
_Static_assert(offsetof(MidMeshHit, face) == 28, "MidMeshHit.face at 28");
_Static_assert(offsetof(MidMeshHit, barycentric) == 36, "MidMeshHit.barycentric at 36");

static int approx(float a, float b) { return fabsf(a - b) < 1e-4f; }
static int approx3(MidVec3 v, float x, float y, float z) { return approx(v.x, x) && approx(v.y, y) && approx(v.z, z); }
static int approx2(MidVec2 v, float x, float y) { return approx(v.x, x) && approx(v.y, y); }

static MidVec2 v2(float x, float y) { MidVec2 v = { x, y }; return v; }
static MidVec3 v3(float x, float y, float z) { MidVec3 v = { x, y, z, 0.0f }; return v; }
static MidAABB box3(float lx, float ly, float lz, float hx, float hy, float hz) {
    MidAABB b = { v3(lx, ly, lz), v3(hx, hy, hz) };
    return b;
}
static MidRay3 ray3(float ox, float oy, float oz, float dx, float dy, float dz) {
    MidRay3 r = { v3(ox, oy, oz), v3(dx, dy, dz) };
    return r;
}

static const float IDENTITY[16] = {
    1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1
};

// A translation matrix, column-major: the last column holds the offset.
static void translation(float out[16], float x, float y, float z) {
    memcpy(out, IDENTITY, sizeof IDENTITY);
    out[12] = x; out[13] = y; out[14] = z;
}

static void scaling(float out[16], float s) {
    memcpy(out, IDENTITY, sizeof IDENTITY);
    out[0] = s; out[5] = s; out[10] = s;
}

static float len3(const float *v) { return sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

// ---------------------------------------------------------------------------
// Shapes, by value
// ---------------------------------------------------------------------------
static void test_shapes(void) {
    printf("\n--- shapes, by value ---\n");

    // Rect
    MidRect r = mid_rect_new(v2(0, 0), v2(4, 2));
    CHECK(approx2(mid_rect_center(r), 2, 1) && approx2(mid_rect_size(r), 4, 2), "rect: center and size");
    CHECK(mid_rect_contains_point(r, v2(1, 1)) && !mid_rect_contains_point(r, v2(5, 1)), "rect: contains_point");
    CHECK(mid_rect_intersects_rect(r, mid_rect_new(v2(3, 1), v2(6, 5))) &&
          !mid_rect_intersects_rect(r, mid_rect_new(v2(5, 5), v2(6, 6))), "rect: intersects_rect");
    MidRect grown = mid_rect_expand_to_include(r, v2(6, 0));
    CHECK(approx(grown.max.x, 6) && approx(grown.min.x, 0) && approx(grown.max.y, 2), "rect: expand_to_include");
    MidRect merged = mid_rect_merge(r, mid_rect_new(v2(-2, 1), v2(1, 7)));
    CHECK(approx(merged.min.x, -2) && approx(merged.max.y, 7) && approx(merged.max.x, 4), "rect: merge");

    // Circle
    MidCircle c = mid_circle_new(v2(0, 0), 2);
    CHECK(approx(c.radius, 2), "circle: new keeps the radius");
    CHECK(mid_circle_contains_point(c, v2(1, 1)) && !mid_circle_contains_point(c, v2(2, 2)), "circle: contains_point");
    CHECK(mid_circle_intersects_circle(c, mid_circle_new(v2(3, 0), 1.5f)) &&
          !mid_circle_intersects_circle(c, mid_circle_new(v2(5, 0), 1)), "circle: intersects_circle");
    CHECK(mid_circle_intersects_rect(c, mid_rect_new(v2(1, -1), v2(3, 1))) &&
          !mid_circle_intersects_rect(c, mid_rect_new(v2(3, 3), v2(4, 4))), "circle: intersects_rect");

    // AABB
    MidAABB a = mid_aabb_new(v3(-1, -2, -3), v3(1, 2, 3));
    CHECK(approx3(mid_aabb_center(a), 0, 0, 0) && approx3(mid_aabb_size(a), 2, 4, 6), "aabb: center and size");
    CHECK(approx(mid_aabb_surface_area(a), 88), "aabb: surface_area");
    CHECK(mid_aabb_contains_point(a, v3(0, 0, 0)) && !mid_aabb_contains_point(a, v3(2, 0, 0)), "aabb: contains_point");
    CHECK(mid_aabb_intersects_aabb(a, box3(0, 0, 0, 2, 2, 2)) &&
          !mid_aabb_intersects_aabb(a, box3(5, 5, 5, 6, 6, 6)), "aabb: intersects_aabb");
    CHECK(mid_aabb_intersects_sphere(a, mid_sphere_new(v3(2, 0, 0), 1.5f)) &&
          !mid_aabb_intersects_sphere(a, mid_sphere_new(v3(2, 0, 0), 0.5f)), "aabb: intersects_sphere");
    MidAABB am = mid_aabb_merge(a, box3(0, 0, 0, 5, 1, 1));
    CHECK(approx3(am.min, -1, -2, -3) && approx3(am.max, 5, 2, 3), "aabb: merge");
    MidAABB ae = mid_aabb_expand(a, 1);
    CHECK(approx3(ae.min, -2, -3, -4) && approx3(ae.max, 2, 3, 4), "aabb: expand");
    CHECK(approx3(mid_aabb_closest_point(a, v3(5, 0, 0)), 1, 0, 0) &&
          approx3(mid_aabb_closest_point(a, v3(0, 1, 0)), 0, 1, 0), "aabb: closest_point (outside and inside)");

    // Sphere
    MidSphere s = mid_sphere_new(v3(0, 0, 0), 2);
    CHECK(approx(s.radius, 2), "sphere: new keeps the radius");
    CHECK(mid_sphere_contains_point(s, v3(1, 1, 1)) && !mid_sphere_contains_point(s, v3(2, 2, 0)), "sphere: contains_point");
    CHECK(mid_sphere_intersects_sphere(s, mid_sphere_new(v3(3, 0, 0), 1.5f)) &&
          !mid_sphere_intersects_sphere(s, mid_sphere_new(v3(3, 0, 0), 0.5f)), "sphere: intersects_sphere");
    CHECK(mid_sphere_intersects_aabb(s, box3(1, -1, -1, 3, 1, 1)) &&
          !mid_sphere_intersects_aabb(s, box3(5, 5, 5, 6, 6, 6)), "sphere: intersects_aabb");
    CHECK(approx(mid_sphere_signed_distance(s, v3(5, 0, 0)), 3) &&
          approx(mid_sphere_signed_distance(s, v3(0, 0, 0)), -2), "sphere: signed_distance (outside and inside)");
    MidAABB sb = mid_sphere_bounding_aabb(s);
    CHECK(approx3(sb.min, -2, -2, -2) && approx3(sb.max, 2, 2, 2), "sphere: bounding_aabb");

    // Capsule
    MidCapsule cap = mid_capsule_new(v3(0, 0, 0), v3(0, 4, 0), 1);
    CHECK(approx(cap.radius, 1) && approx3(cap.tip, 0, 4, 0), "capsule: new keeps its fields");
    CHECK(mid_capsule_contains_point(cap, v3(0.5f, 2, 0)) && mid_capsule_contains_point(cap, v3(0, 4.5f, 0)) &&
          !mid_capsule_contains_point(cap, v3(2, 2, 0)) && !mid_capsule_contains_point(cap, v3(0, 6, 0)),
          "capsule: contains_point (side, cap, and outside)");
    CHECK(mid_capsule_intersects_sphere(cap, mid_sphere_new(v3(2, 2, 0), 1.5f)) &&
          !mid_capsule_intersects_sphere(cap, mid_sphere_new(v3(5, 2, 0), 1)), "capsule: intersects_sphere");
    CHECK(mid_capsule_intersects_capsule(cap, mid_capsule_new(v3(1.5f, 0, 0), v3(1.5f, 4, 0), 1)) &&
          !mid_capsule_intersects_capsule(cap, mid_capsule_new(v3(5, 0, 0), v3(5, 4, 0), 1)), "capsule: intersects_capsule");

    // Plane
    MidPlane pl = mid_plane_from_normal_point(v3(0, 1, 0), v3(0, 3, 0));
    CHECK(approx(mid_plane_signed_distance(pl, v3(0, 5, 0)), 2) &&
          approx(mid_plane_signed_distance(pl, v3(0, 1, 0)), -2), "plane: signed_distance");
    CHECK(approx3(mid_plane_project_point(pl, v3(1, 5, 2)), 1, 3, 2), "plane: project_point");

    // Ray3 (unit directions; misses are -1)
    MidRay3 along = ray3(0, 0, 0, 1, 0, 0);
    CHECK(approx3(mid_ray3_at(along, 2.5f), 2.5f, 0, 0), "ray3: at");
    CHECK(approx(mid_ray3_intersects_sphere(along, mid_sphere_new(v3(5, 0, 0), 1)), 4), "ray3: intersects_sphere hit");
    CHECK(approx(mid_ray3_intersects_sphere(along, mid_sphere_new(v3(0, 5, 0), 1)), -1), "ray3: intersects_sphere miss is -1");
    CHECK(approx(mid_ray3_intersects_aabb(along, box3(3, -1, -1, 5, 1, 1)), 3), "ray3: intersects_aabb hit");
    CHECK(approx(mid_ray3_intersects_aabb(along, box3(3, 4, -1, 5, 6, 1)), -1), "ray3: intersects_aabb miss is -1");
    MidPlane wall = mid_plane_from_normal_point(v3(1, 0, 0), v3(6, 0, 0));
    CHECK(approx(mid_ray3_intersects_plane(along, wall), 6), "ray3: intersects_plane hit");
    CHECK(approx(mid_ray3_intersects_plane(ray3(0, 0, 0, 0, 1, 0), wall), -1), "ray3: a ray parallel to the plane misses");

    // Transform: this is where a by-value MidMat4 comes back across the boundary.
    MidTransform id = mid_transform_identity();
    CHECK(approx3(id.position, 0, 0, 0) && approx(id.rotation.w, 1) && approx3(id.scale, 1, 1, 1), "transform: identity");
    MidTransform t = id;
    t.position = v3(1, 2, 3);
    t.scale = v3(2, 2, 2);
    CHECK(approx3(mid_transform_transform_point(t, v3(1, 1, 1)), 3, 4, 5), "transform: transform_point (scale then translate)");
    CHECK(approx3(mid_transform_transform_vector(t, v3(1, 1, 1)), 2, 2, 2), "transform: transform_vector ignores translation");
    CHECK(approx3(mid_transform_inverse_transform_point(t, v3(3, 4, 5)), 1, 1, 1), "transform: inverse_transform_point");
    MidMat4 m = mid_transform_to_mat4(t);
    CHECK(approx(m.cols[0][0], 2) && approx(m.cols[1][1], 2) && approx(m.cols[2][2], 2) &&
          approx(m.cols[3][0], 1) && approx(m.cols[3][1], 2) && approx(m.cols[3][2], 3) && approx(m.cols[3][3], 1),
          "transform: to_mat4 returns a 64-byte aligned struct intact");
    MidTransform parent = id, child = id;
    parent.position = v3(10, 0, 0);
    child.position = v3(1, 0, 0);
    CHECK(approx3(mid_transform_compose(parent, child).position, 11, 0, 0), "transform: compose");
}

// ---------------------------------------------------------------------------
// Meshes
// ---------------------------------------------------------------------------

// Reads a whole copy-out column the way a C caller does: size query first, then a buffer.
static float *read_floats(int32_t (*fn)(const MidMesh *, float *, size_t, size_t *), const MidMesh *m, size_t per, size_t *n_out) {
    size_t n = (size_t)-1;
    if (fn(m, NULL, 0, &n) != MID_GEOM_OK) return NULL;
    float *buf = malloc((n * per + 1) * sizeof(float));
    if (buf == NULL || fn(m, buf, n, NULL) != MID_GEOM_OK) { free(buf); return NULL; }
    *n_out = n;
    return buf;
}

static uint32_t *read_u32s(int32_t (*fn)(const MidMesh *, uint32_t *, size_t, size_t *), const MidMesh *m, size_t per, size_t *n_out) {
    size_t n = (size_t)-1;
    if (fn(m, NULL, 0, &n) != MID_GEOM_OK) return NULL;
    uint32_t *buf = malloc((n * per + 1) * sizeof(uint32_t));
    if (buf == NULL || fn(m, buf, n, NULL) != MID_GEOM_OK) { free(buf); return NULL; }
    *n_out = n;
    return buf;
}

static void test_mesh_basics(void) {
    printf("\n--- mesh: primitives, counts, copy-out ---\n");

    MidMesh *cube = mid_mesh_new_cuboid(2, 2, 2);
    CHECK(cube != NULL, "cuboid: new returns a handle");
    CHECK(mid_mesh_vert_count(cube) == 8 && mid_mesh_edge_count(cube) == 12 &&
          mid_mesh_face_count(cube) == 6 && mid_mesh_corner_count(cube) == 24, "cuboid: 8 verts, 12 edges, 6 faces, 24 corners");
    CHECK(mid_mesh_id(cube) >= 1 && mid_mesh_version(cube) >= 1, "cuboid: id and version start at 1 or more");

    size_t n = 0;
    float *pos = read_floats(mid_mesh_copy_positions, cube, 3, &n);
    CHECK(pos != NULL && n == 8, "copy_positions: size query then buffer gives 8 vertices");
    float lo = 1e9f, hi = -1e9f;
    for (size_t i = 0; pos != NULL && i < n * 3; i++) { if (pos[i] < lo) lo = pos[i]; if (pos[i] > hi) hi = pos[i]; }
    CHECK(approx(lo, -1) && approx(hi, 1), "copy_positions: a 2x2x2 cube spans -1..1");
    free(pos);

    uint32_t *edges = read_u32s(mid_mesh_copy_edges, cube, 2, &n);
    int edges_ok = edges != NULL && n == 12;
    for (size_t i = 0; edges_ok && i < n * 2; i++) if (edges[i] >= 8) edges_ok = 0;
    CHECK(edges_ok, "copy_edges: 12 edges, every index below the vertex count");
    free(edges);

    uint32_t *offs = read_u32s(mid_mesh_copy_face_offsets, cube, 1, &n);
    CHECK(offs != NULL && n == 7 && offs[0] == 0 && offs[6] == 24, "copy_face_offsets: faces + 1 values, 0 to the corner count");
    free(offs);

    uint32_t *cv = read_u32s(mid_mesh_copy_corner_verts, cube, 1, &n);
    uint32_t *ce = read_u32s(mid_mesh_copy_corner_edges, cube, 1, &n);
    int corners_ok = cv != NULL && ce != NULL && n == 24;
    for (size_t i = 0; corners_ok && i < n; i++) if (cv[i] >= 8 || ce[i] >= 12) corners_ok = 0;
    CHECK(corners_ok, "copy_corner_verts / copy_corner_edges: 24 entries in range");
    free(cv);
    free(ce);

    // Buffer rules.
    float small[3 * 8 + 4];
    for (size_t i = 0; i < sizeof small / sizeof small[0]; i++) small[i] = -1.0f;
    size_t reported = 0;
    CHECK(mid_mesh_copy_positions(cube, small, 7, &reported) == MID_GEOM_BUFFER_TOO_SMALL && reported == 8,
          "copy_positions: room for 7 of 8 is BUFFER_TOO_SMALL and reports 8");
    int untouched = 1;
    for (size_t i = 0; i < sizeof small / sizeof small[0]; i++) if (small[i] != -1.0f) untouched = 0;
    CHECK(untouched, "copy_positions: a refused call writes nothing");
    CHECK(mid_mesh_copy_positions(cube, small, 8, NULL) == MID_GEOM_OK, "copy_positions: exact room works, count may be NULL");
    int tail_ok = 1;
    for (size_t i = 24; i < sizeof small / sizeof small[0]; i++) if (small[i] != -1.0f) tail_ok = 0;
    CHECK(tail_ok, "copy_positions: nothing written past the stated capacity");

    // Normals.
    float *fnorm = read_floats(mid_mesh_copy_face_normals, cube, 3, &n);
    int unit = fnorm != NULL && n == 6;
    for (size_t i = 0; unit && i < n; i++) if (!approx(len3(fnorm + 3 * i), 1)) unit = 0;
    CHECK(unit, "copy_face_normals: 6 unit normals");
    CHECK(fnorm != NULL && approx(fnorm[0], 1) && approx(fnorm[1], 0) && approx(fnorm[2], 0), "copy_face_normals: the first cube face points +X");
    free(fnorm);
    float *vnorm = read_floats(mid_mesh_copy_vertex_normals, cube, 3, &n);
    unit = vnorm != NULL && n == 8;
    for (size_t i = 0; unit && i < n; i++) if (!approx(len3(vnorm + 3 * i), 1)) unit = 0;
    CHECK(unit, "copy_vertex_normals: 8 unit normals");
    free(vnorm);
    float *cnorm = read_floats(mid_mesh_copy_corner_normals, cube, 3, &n);
    unit = cnorm != NULL && n == 24;
    for (size_t i = 0; unit && i < n; i++) if (!approx(len3(cnorm + 3 * i), 1)) unit = 0;
    CHECK(unit, "copy_corner_normals: 24 unit normals (the cube's faces are flat)");
    free(cnorm);
    CHECK(mid_mesh_copy_face_normals(cube, small, 5, &reported) == MID_GEOM_BUFFER_TOO_SMALL && reported == 6,
          "copy_face_normals: too small a buffer is refused and reports 6");

    // Triangulation.
    uint32_t tverts[36], tfaces[12];
    CHECK(mid_mesh_triangulate(cube, NULL, NULL, 0, &reported) == MID_GEOM_OK && reported == 12, "triangulate: size query says 12 triangles");
    CHECK(mid_mesh_triangulate(cube, tverts, tfaces, 12, &reported) == MID_GEOM_OK && reported == 12, "triangulate: fills both buffers");
    int tri_ok = 1;
    for (int i = 0; i < 36; i++) if (tverts[i] >= 8) tri_ok = 0;
    for (int i = 0; i < 12; i++) if (tfaces[i] >= 6 || tfaces[i] != (uint32_t)(i / 2)) tri_ok = 0;
    CHECK(tri_ok, "triangulate: vertex indices in range, two triangles per quad face in order");
    CHECK(mid_mesh_triangulate(cube, tverts, NULL, 12, NULL) == MID_GEOM_OK, "triangulate: the face buffer may be left out");
    CHECK(mid_mesh_triangulate(cube, tverts, tfaces, 11, &reported) == MID_GEOM_BUFFER_TOO_SMALL && reported == 12,
          "triangulate: 11 triangles of room is BUFFER_TOO_SMALL");

    // Bounds and measures.
    MidAABB b = box3(9, 9, 9, 9, 9, 9);
    CHECK(mid_mesh_bounds(cube, &b) == 1 && approx3(b.min, -1, -1, -1) && approx3(b.max, 1, 1, 1), "bounds: 1 and the cube's box");
    CHECK(approx(mid_mesh_surface_area(cube), 24) && approx(mid_mesh_signed_volume(cube), 8), "surface_area 24 and signed_volume 8");

    MidMesh *empty = mid_mesh_new_empty();
    MidAABB untouched_box = box3(9, 9, 9, 9, 9, 9);
    CHECK(empty != NULL && mid_mesh_vert_count(empty) == 0 && mid_mesh_bounds(empty, &untouched_box) == 0 && approx(untouched_box.min.x, 9),
          "empty mesh: no vertices, bounds is 0 and leaves *out alone");
    mid_mesh_free(empty);
    mid_mesh_free(cube);

    // Other primitives: counts follow the formulas.
    MidMesh *grid = mid_mesh_new_grid(4, 2, 3, 2);
    CHECK(mid_mesh_vert_count(grid) == 4 * 3 && mid_mesh_face_count(grid) == 6, "grid 3x2: 12 vertices, 6 quads");
    mid_mesh_free(grid);
    MidMesh *plane = mid_mesh_new_plane(1, 1);
    CHECK(mid_mesh_face_count(plane) == 1 && mid_mesh_vert_count(plane) == 4, "plane: one quad");
    mid_mesh_free(plane);
    MidMesh *sphere = mid_mesh_new_uv_sphere(1, 16, 8);
    CHECK(mid_mesh_face_count(sphere) > 0 && mid_mesh_signed_volume(sphere) > 3.5f && mid_mesh_signed_volume(sphere) < 4.19f,
          "uv_sphere: a coarse sphere's volume is just under 4/3 pi");
    mid_mesh_free(sphere);
    MidMesh *capsule = mid_mesh_new_capsule(0.5f, 2, 12, 4);
    MidAABB cb;
    CHECK(capsule != NULL && mid_mesh_bounds(capsule, &cb) == 1 && approx(cb.max.y, 1.5f) && approx(cb.min.y, -1.5f), "capsule: total height is height + 2 * radius");
    mid_mesh_free(capsule);
    MidMesh *cyl = mid_mesh_new_cylinder(1, 2, 12, true);
    MidMesh *tube = mid_mesh_new_cylinder(1, 2, 12, false);
    CHECK(cyl != NULL && tube != NULL && mid_mesh_face_count(cyl) == mid_mesh_face_count(tube) + 2, "cylinder: caps add two faces");
    mid_mesh_free(cyl);
    mid_mesh_free(tube);

    // Generators clamp what they cannot build.
    MidMesh *clamped = mid_mesh_new_uv_sphere(NAN, 0, 0);
    CHECK(clamped != NULL && mid_mesh_vert_count(clamped) > 0, "uv_sphere: NaN radius and zero counts are clamped, not refused");
    mid_mesh_free(clamped);
}

static void test_mesh_building(void) {
    printf("\n--- mesh: from arrays, errors, clone, transform ---\n");

    // A unit quad as two triangles.
    const float pos[] = { 0, 0, 0,  1, 0, 0,  1, 1, 0,  0, 1, 0 };
    const uint32_t idx[] = { 0, 1, 2, 0, 2, 3 };
    MidMesh *quad = NULL;
    char err[128];
    memset(err, 'x', sizeof err);
    CHECK(mid_mesh_from_triangles(pos, 4, idx, 6, &quad, err, sizeof err) == MID_GEOM_OK && quad != NULL && err[0] == '\0',
          "from_triangles: a quad builds and clears err");
    CHECK(mid_mesh_vert_count(quad) == 4 && mid_mesh_edge_count(quad) == 5 && mid_mesh_face_count(quad) == 2,
          "from_triangles: 4 vertices, 5 derived edges, 2 faces");
    CHECK(approx(mid_mesh_surface_area(quad), 1), "from_triangles: area 1");

    // Bad input: refused with a reason, no handle.
    MidMesh *bad = (MidMesh *)(uintptr_t)1;
    const uint32_t odd[] = { 0, 1 };
    CHECK(mid_mesh_from_triangles(pos, 4, odd, 2, &bad, err, sizeof err) == MID_GEOM_INVALID_MESH && bad == NULL && err[0] != '\0',
          "from_triangles: two indices are refused with a message and *out = NULL");
    printf("      (reason: %s)\n", err);
    const uint32_t wild[] = { 0, 1, 99 };
    bad = (MidMesh *)(uintptr_t)1;
    CHECK(mid_mesh_from_triangles(pos, 4, wild, 3, &bad, NULL, 0) == MID_GEOM_INVALID_MESH && bad == NULL,
          "from_triangles: an index past the last vertex is refused (err may be NULL)");
    const float nanpos[] = { NAN, 0, 0,  1, 0, 0,  0, 1, 0 };
    const uint32_t tri[] = { 0, 1, 2 };
    CHECK(mid_mesh_from_triangles(nanpos, 3, tri, 3, &bad, err, sizeof err) == MID_GEOM_INVALID_MESH && bad == NULL,
          "from_triangles: a NaN position is refused");
    char tiny[8];
    memset(tiny, 'x', sizeof tiny);
    mid_mesh_from_triangles(pos, 4, odd, 2, &bad, tiny, 4);
    CHECK(tiny[3] == '\0' && tiny[4] == 'x', "from_triangles: err is cut to its length and always ends in NUL");
    CHECK(mid_mesh_from_triangles(pos, 4, tri, 3, NULL, NULL, 0) == MID_GEOM_NULL_POINTER, "from_triangles: NULL out is NULL_POINTER");
    CHECK(mid_mesh_from_triangles(NULL, 4, tri, 3, &bad, NULL, 0) == MID_GEOM_NULL_POINTER && bad == NULL,
          "from_triangles: NULL positions with a count is NULL_POINTER");
    MidMesh *nothing = NULL;
    CHECK(mid_mesh_from_triangles(NULL, 0, NULL, 0, &nothing, NULL, 0) == MID_GEOM_OK && mid_mesh_face_count(nothing) == 0,
          "from_triangles: zero counts need no pointers and give an empty mesh");
    mid_mesh_free(nothing);
    CHECK(mid_mesh_from_triangles(pos, (size_t)-1 / 2, tri, 3, &bad, NULL, 0) == MID_GEOM_INVALID_ARGUMENT,
          "from_triangles: a count whose byte size overflows is INVALID_ARGUMENT");

    // A hexagon (an n-gon) is one face and four triangles.
    float hex[6 * 3];
    for (int k = 0; k < 6; k++) {
        float a = (float)k * 6.2831853f / 6.0f;
        hex[3 * k] = cosf(a); hex[3 * k + 1] = 0; hex[3 * k + 2] = sinf(a);
    }
    const uint32_t offs[] = { 0, 6 };
    const uint32_t corners[] = { 0, 1, 2, 3, 4, 5 };
    MidMesh *poly = NULL;
    CHECK(mid_mesh_from_faces(hex, 6, offs, 2, corners, 6, &poly, err, sizeof err) == MID_GEOM_OK, "from_faces: a hexagon builds");
    size_t ntri = 0;
    CHECK(mid_mesh_face_count(poly) == 1 && mid_mesh_corner_count(poly) == 6 &&
          mid_mesh_triangulate(poly, NULL, NULL, 0, &ntri) == MID_GEOM_OK && ntri == 4, "from_faces: one face of 6 corners triangulates to 4");
    const uint32_t short_offs[] = { 0, 4 };
    CHECK(mid_mesh_from_faces(hex, 6, short_offs, 2, corners, 6, &bad, err, sizeof err) == MID_GEOM_INVALID_MESH && bad == NULL,
          "from_faces: offsets that do not end at the corner count are refused");
    CHECK(mid_mesh_from_faces(hex, 6, NULL, 0, corners, 6, &bad, err, sizeof err) == MID_GEOM_INVALID_MESH,
          "from_faces: no offsets at all is refused");
    mid_mesh_free(poly);

    // Clone shares until edited; transform moves one side only.
    MidMesh *twin = mid_mesh_clone(quad);
    CHECK(twin != NULL && mid_mesh_id(twin) != mid_mesh_id(quad) && mid_mesh_version(twin) == mid_mesh_version(quad),
          "clone: a new id, the same version");
    uint64_t v0 = mid_mesh_version(quad);
    float big[16];
    scaling(big, 3);
    CHECK(mid_mesh_transform(quad, big) == MID_GEOM_OK && mid_mesh_version(quad) == v0 + 1 && mid_mesh_version(twin) == v0,
          "transform: the edited mesh's version goes up, the clone's does not");
    MidAABB bq, bt;
    CHECK(mid_mesh_bounds(quad, &bq) == 1 && mid_mesh_bounds(twin, &bt) == 1 && approx(bq.max.x, 3) && approx(bt.max.x, 1),
          "transform: the edit did not reach the clone");
    float nanm[16];
    memcpy(nanm, IDENTITY, sizeof nanm);
    nanm[5] = NAN;
    CHECK(mid_mesh_transform(quad, nanm) == MID_GEOM_INVALID_ARGUMENT && mid_mesh_version(quad) == v0 + 1,
          "transform: a NaN matrix is refused and changes nothing");
    CHECK(mid_mesh_transform(quad, NULL) == MID_GEOM_NULL_POINTER && mid_mesh_transform(NULL, IDENTITY) == MID_GEOM_NULL_POINTER,
          "transform: NULL arguments are NULL_POINTER");
    mid_mesh_free(twin);
    mid_mesh_free(quad);
}

static void test_raycast(void) {
    printf("\n--- mesh: ray cast ---\n");
    MidMesh *cube = mid_mesh_new_cuboid(2, 2, 2);
    MidMeshHit hit;
    memset(&hit, 0, sizeof hit);

    MidRay3 down = ray3(0.25f, 0.4f, 5, 0, 0, -1);
    CHECK(mid_mesh_raycast(cube, &down, INFINITY, false, &hit) == 1, "raycast: a ray at the +Z face hits");
    CHECK(approx(hit.t, 4) && approx(hit.point[0], 0.25f) && approx(hit.point[1], 0.4f) && approx(hit.point[2], 1), "raycast: t 4 and the point on the face");
    CHECK(approx(hit.normal[0], 0) && approx(hit.normal[1], 0) && approx(hit.normal[2], 1), "raycast: the normal points +Z");
    CHECK(hit.face < 6 && hit.triangle < 12 && approx(hit.barycentric[0] + hit.barycentric[1] + hit.barycentric[2], 1),
          "raycast: face and triangle in range, barycentric weights sum to 1");

    MidRay3 stretched = ray3(0.25f, 0.4f, 5, 0, 0, -40);
    MidMeshHit hit2;
    CHECK(mid_mesh_raycast(cube, &stretched, INFINITY, false, &hit2) == 1 && approx(hit2.t, 4), "raycast: a long direction is normalised, t is still a distance");

    MidRay3 miss = ray3(5, 5, 5, 0, 0, -1);
    MidMeshHit untouched;
    untouched.t = -7;
    CHECK(mid_mesh_raycast(cube, &miss, INFINITY, false, &untouched) == 0 && approx(untouched.t, -7), "raycast: a miss is 0 and leaves *out alone");
    CHECK(mid_mesh_raycast(cube, &down, INFINITY, false, NULL) == 1, "raycast: out may be NULL for a yes/no test");
    CHECK(mid_mesh_raycast(cube, &down, 4.001f, false, NULL) == 1 && mid_mesh_raycast(cube, &down, 3.99f, false, NULL) == 0,
          "raycast: max_t cuts the cast");

    MidRay3 inside = ray3(0.25f, 0.4f, 0, 0, 0, 1);
    CHECK(mid_mesh_raycast(cube, &inside, INFINITY, false, NULL) == 1 && mid_mesh_raycast(cube, &inside, INFINITY, true, NULL) == 0,
          "raycast: from inside, backface culling turns the hit into a miss");

    MidRay3 zero = ray3(0, 0, 5, 0, 0, 0);
    CHECK(mid_mesh_raycast(cube, &zero, INFINITY, false, NULL) == MID_GEOM_INVALID_ARGUMENT, "raycast: a zero direction is INVALID_ARGUMENT");
    MidRay3 nanray = ray3(NAN, 0, 5, 0, 0, -1);
    CHECK(mid_mesh_raycast(cube, &nanray, INFINITY, false, NULL) == MID_GEOM_INVALID_ARGUMENT, "raycast: a NaN origin is INVALID_ARGUMENT");
    CHECK(mid_mesh_raycast(cube, &down, NAN, false, NULL) == MID_GEOM_INVALID_ARGUMENT, "raycast: a NaN max_t is INVALID_ARGUMENT");
    CHECK(mid_mesh_raycast(cube, NULL, INFINITY, false, NULL) == MID_GEOM_NULL_POINTER &&
          mid_mesh_raycast(NULL, &down, INFINITY, false, NULL) == MID_GEOM_NULL_POINTER, "raycast: NULL mesh or ray is NULL_POINTER");

    // Picking a grid: a ray straight down from every cell centre hits at y = 0 and reports the right face.
    MidMesh *grid = mid_mesh_new_grid(8, 8, 8, 8);
    int picked = 0;
    for (int j = 0; j < 8; j++) {
        for (int i = 0; i < 8; i++) {
            MidRay3 r = ray3(-4 + i + 0.3f, 3, -4 + j + 0.6f, 0, -1, 0);
            MidMeshHit h;
            if (mid_mesh_raycast(grid, &r, INFINITY, false, &h) == 1 && approx(h.t, 3) && approx(h.point[1], 0) && approx(h.normal[1], 1)) picked++;
        }
    }
    CHECK(picked == 64, "raycast: 64 rays down onto an 8x8 grid all hit it from above");
    MidMesh *moved = mid_mesh_clone(grid);
    float lift[16];
    translation(lift, 0, 2, 0);
    mid_mesh_transform(moved, lift);
    MidRay3 probe = ray3(0.3f, 3, 0.6f, 0, -1, 0);
    MidMeshHit hm;
    CHECK(mid_mesh_raycast(moved, &probe, INFINITY, false, &hm) == 1 && approx(hm.t, 1), "raycast: after a transform the kept triangulation still casts against the moved mesh");
    mid_mesh_free(moved);
    mid_mesh_free(grid);
    mid_mesh_free(cube);
}

static void test_gpu_streams(void) {
    printf("\n--- GPU streams snapshot ---\n");
    MidMesh *sphere = mid_mesh_new_uv_sphere(1, 24, 12);
    MidGpuStreams *g = NULL;
    MidGpuStreamsView v;
    CHECK(mid_mesh_gpu_streams(sphere, &g) == MID_GEOM_OK && g != NULL, "gpu_streams: a sphere snapshots");
    CHECK(mid_gpu_streams_view(g, &v) == MID_GEOM_OK, "gpu_streams: view fills the struct");
    CHECK(v.vertex_count > 0 && v.index_count > 0 && v.index_count % 3 == 0 && v.index_size == 2 && v._reserved == 0,
          "gpu_streams: vertices, a multiple of 3 indices, 16-bit indices");
    CHECK(v.id == mid_mesh_id(sphere) && v.version == mid_mesh_version(sphere), "gpu_streams: id and version are the mesh's");
    CHECK(v.positions != NULL && v.normals != NULL && v.uvs != NULL && v.indices != NULL, "gpu_streams: a sphere has positions, normals, uvs and indices");

    int ok = 1;
    for (size_t i = 0; i < v.vertex_count; i++) {
        if (!approx(len3(v.normals + 3 * i), 1)) ok = 0;                 // unit normals
        if (!approx(len3(v.positions + 3 * i), 1)) ok = 0;               // on the unit sphere
        if (v.uvs[2 * i] < -1e-4f || v.uvs[2 * i] > 1.0001f) ok = 0;   // uv in range
    }
    CHECK(ok, "gpu_streams: every vertex is on the unit sphere with a unit normal and a uv in range");
    const uint16_t *idx = (const uint16_t *)v.indices;
    int in_range = 1;
    for (size_t i = 0; i < v.index_count; i++) if (idx[i] >= v.vertex_count) in_range = 0;
    CHECK(in_range, "gpu_streams: every index is below the vertex count");

    // The snapshot is independent of the mesh.
    float first_before = v.positions[0];
    float s3[16];
    scaling(s3, 5);
    mid_mesh_transform(sphere, s3);
    CHECK(mid_mesh_version(sphere) > v.version, "gpu_streams: the mesh moved on (version is newer than the snapshot's)");
    mid_mesh_free(sphere);
    CHECK(approx(v.positions[0], first_before), "gpu_streams: the snapshot still reads after the mesh is edited and freed");
    MidGpuStreamsView again;
    CHECK(mid_gpu_streams_view(g, &again) == MID_GEOM_OK && again.positions == v.positions && again.indices == v.indices,
          "gpu_streams: a second view gives the same pointers");
    mid_gpu_streams_free(g);

    // A big mesh needs 32-bit indices.
    MidMesh *big = mid_mesh_new_grid(1, 1, 256, 256);
    CHECK(mid_mesh_gpu_streams(big, &g) == MID_GEOM_OK && mid_gpu_streams_view(g, &v) == MID_GEOM_OK, "gpu_streams: a 257x257 grid snapshots");
    CHECK(v.vertex_count > 65536 && v.index_size == 4 && v.index_count == 256u * 256u * 6u, "gpu_streams: more than 65536 vertices switches to 32-bit indices");
    const uint32_t *idx32 = (const uint32_t *)v.indices;
    CHECK(idx32[v.index_count - 1] < v.vertex_count, "gpu_streams: the last 32-bit index is in range");
    mid_gpu_streams_free(g);
    mid_mesh_free(big);

    // No uvs, and no vertices.
    const float pos[] = { 0, 0, 0,  1, 0, 0,  0, 1, 0 };
    const uint32_t tri[] = { 0, 1, 2 };
    MidMesh *plain = NULL;
    mid_mesh_from_triangles(pos, 3, tri, 3, &plain, NULL, 0);
    CHECK(mid_mesh_gpu_streams(plain, &g) == MID_GEOM_OK && mid_gpu_streams_view(g, &v) == MID_GEOM_OK && v.uvs == NULL && v.vertex_count == 3,
          "gpu_streams: a mesh built from arrays has no uv stream (NULL)");
    mid_gpu_streams_free(g);
    mid_mesh_free(plain);
    MidMesh *empty = mid_mesh_new_empty();
    CHECK(mid_mesh_gpu_streams(empty, &g) == MID_GEOM_OK && mid_gpu_streams_view(g, &v) == MID_GEOM_OK &&
          v.vertex_count == 0 && v.index_count == 0 && v.positions == NULL && v.indices == NULL,
          "gpu_streams: an empty mesh has empty streams with NULL pointers");
    mid_gpu_streams_free(g);
    mid_mesh_free(empty);

    CHECK(mid_mesh_gpu_streams(NULL, &g) == MID_GEOM_NULL_POINTER && g == NULL, "gpu_streams: NULL mesh is NULL_POINTER and *out is NULL");
    CHECK(mid_gpu_streams_view(NULL, &v) == MID_GEOM_NULL_POINTER, "gpu_streams: view of NULL is NULL_POINTER");
}

static void test_instances(void) {
    printf("\n--- instances ---\n");
    MidInstances *inst = mid_instances_new();
    CHECK(inst != NULL && mid_instances_len(inst) == 0 && mid_instances_id(inst) >= 1, "instances: new is empty with an id");

    float m[16];
    size_t index = (size_t)-1;
    uint64_t v0 = mid_instances_version(inst);
    translation(m, 1, 2, 3);
    CHECK(mid_instances_push(inst, m, &index) == MID_GEOM_OK && index == 0, "instances: the first push returns index 0");
    translation(m, 4, 5, 6);
    CHECK(mid_instances_push(inst, m, &index) == MID_GEOM_OK && index == 1, "instances: the second push returns index 1");
    CHECK(mid_instances_push(inst, IDENTITY, NULL) == MID_GEOM_OK && mid_instances_len(inst) == 3 && mid_instances_version(inst) > v0,
          "instances: three instances, the version went up");
    translation(m, 7, 8, 9);
    CHECK(mid_instances_set_transform(inst, 2, m) == MID_GEOM_OK, "instances: set_transform on the last one");
    CHECK(mid_instances_set_transform(inst, 3, m) == MID_GEOM_OUT_OF_RANGE, "instances: set_transform past the end is OUT_OF_RANGE");

    float out[16 * 3];
    size_t count = 0;
    CHECK(mid_instances_copy_matrices(inst, NULL, 0, &count) == MID_GEOM_OK && count == 3, "instances: copy_matrices size query says 3");
    CHECK(mid_instances_copy_matrices(inst, out, 3, NULL) == MID_GEOM_OK, "instances: copy_matrices fills 3");
    CHECK(approx(out[12], 1) && approx(out[13], 2) && approx(out[14], 3) && approx(out[28], 4) && approx(out[44], 7) && approx(out[15], 1),
          "instances: matrices come back column-major, translation in elements 12..14");
    CHECK(mid_instances_copy_matrices(inst, out, 2, &count) == MID_GEOM_BUFFER_TOO_SMALL && count == 3,
          "instances: room for 2 of 3 is BUFFER_TOO_SMALL and reports 3");

    // Culling against the clip cube (an identity view-projection).
    MidInstances *line = mid_instances_new();
    const float xs[] = { 0, 1.4f, 1.6f, -3, -1.4f };
    for (int i = 0; i < 5; i++) { translation(m, xs[i], 0, 0); mid_instances_push(line, m, NULL); }
    MidAABB local = box3(-0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f);
    uint32_t vis[8];
    CHECK(mid_instances_visible(line, &local, IDENTITY, NULL, 0, &count) == MID_GEOM_OK && count == 3, "visible: size query says 3 of 5 are in view");
    CHECK(mid_instances_visible(line, &local, IDENTITY, vis, 8, &count) == MID_GEOM_OK && count == 3 && vis[0] == 0 && vis[1] == 1 && vis[2] == 4,
          "visible: instances 0, 1 and 4 are in view, in order");
    CHECK(mid_instances_visible(line, &local, IDENTITY, vis, 2, &count) == MID_GEOM_BUFFER_TOO_SMALL && count == 3, "visible: room for 2 of 3 is BUFFER_TOO_SMALL");
    float narrow[16];
    memcpy(narrow, IDENTITY, sizeof narrow);
    narrow[0] = 2; narrow[5] = 2;
    CHECK(mid_instances_visible(line, &local, narrow, vis, 8, &count) == MID_GEOM_OK && count == 1 && vis[0] == 0, "visible: a narrower view keeps only the centre instance");

    MidAABB all;
    CHECK(mid_instances_bounds(line, &local, &all) == 1 && approx3(all.min, -3.5f, -0.5f, -0.5f) && approx3(all.max, 2.1f, 0.5f, 0.5f), "instances_bounds: the box around all five");
    MidInstances *none = mid_instances_new();
    MidAABB kept = box3(9, 9, 9, 9, 9, 9);
    CHECK(mid_instances_bounds(none, &local, &kept) == 0 && approx(kept.min.x, 9), "instances_bounds: an empty list is 0 and leaves *out alone");
    mid_instances_free(none);

    // Bad input.
    float badm[16];
    memcpy(badm, IDENTITY, sizeof badm);
    badm[13] = INFINITY;
    CHECK(mid_instances_push(inst, badm, NULL) == MID_GEOM_INVALID_ARGUMENT && mid_instances_len(inst) == 3, "instances: an infinite matrix is refused and nothing is pushed");
    CHECK(mid_instances_visible(line, &local, badm, vis, 8, &count) == MID_GEOM_INVALID_ARGUMENT, "visible: a non-finite view-projection is refused");
    MidAABB nanbox = box3(NAN, 0, 0, 1, 1, 1);
    CHECK(mid_instances_visible(line, &nanbox, IDENTITY, vis, 8, &count) == MID_GEOM_INVALID_ARGUMENT, "visible: a NaN box is refused");
    CHECK(mid_instances_push(NULL, IDENTITY, NULL) == MID_GEOM_NULL_POINTER && mid_instances_push(inst, NULL, NULL) == MID_GEOM_NULL_POINTER,
          "instances: NULL list or matrix is NULL_POINTER");

    // From an array, and clone.
    float five[16 * 2];
    translation(five, 1, 0, 0);
    translation(five + 16, 2, 0, 0);
    MidInstances *made = NULL;
    CHECK(mid_instances_from_matrices(five, 2, &made) == MID_GEOM_OK && mid_instances_len(made) == 2, "from_matrices: two instances from 32 floats");
    MidInstances *copy = mid_instances_clone(made);
    translation(m, 99, 0, 0);
    mid_instances_set_transform(made, 0, m);
    float a[16], b[16];
    mid_instances_copy_matrices(made, a, 2, NULL);
    mid_instances_copy_matrices(copy, b, 2, NULL);
    CHECK(mid_instances_id(copy) != mid_instances_id(made) && approx(a[12], 99) && approx(b[12], 1), "clone: a new id, and an edit to one side stays there");
    CHECK(mid_instances_clear(made) == MID_GEOM_OK && mid_instances_len(made) == 0, "clear: removes every instance");
    MidInstances *zero = NULL;
    CHECK(mid_instances_from_matrices(NULL, 0, &zero) == MID_GEOM_OK && mid_instances_len(zero) == 0, "from_matrices: zero instances need no pointer");
    // A failing call sets *out to NULL, so it gets its own variable: reusing `zero` would drop the
    // handle made just above (valgrind found exactly that in the first version of this test).
    MidInstances *refused = (MidInstances *)(uintptr_t)1;
    CHECK(mid_instances_from_matrices(five, (size_t)-1, &refused) == MID_GEOM_INVALID_ARGUMENT && refused == NULL,
          "from_matrices: an overflowing count is INVALID_ARGUMENT and *out is NULL");
    mid_instances_free(zero);
    mid_instances_free(copy);
    mid_instances_free(made);
    mid_instances_free(line);
    mid_instances_free(inst);
}

static void test_null_and_lifetime(void) {
    printf("\n--- NULL handles and lifetime ---\n");
    mid_mesh_free(NULL);
    mid_instances_free(NULL);
    mid_gpu_streams_free(NULL);
    CHECK(mid_mesh_clone(NULL) == NULL && mid_instances_clone(NULL) == NULL, "clone of NULL is NULL");
    CHECK(mid_mesh_id(NULL) == 0 && mid_mesh_version(NULL) == 0 && mid_mesh_vert_count(NULL) == 0 && mid_mesh_edge_count(NULL) == 0 &&
          mid_mesh_face_count(NULL) == 0 && mid_mesh_corner_count(NULL) == 0, "every mesh getter returns 0 for NULL");
    CHECK(mid_mesh_surface_area(NULL) == 0.0f && mid_mesh_signed_volume(NULL) == 0.0f, "area and volume of NULL are 0");
    CHECK(mid_instances_id(NULL) == 0 && mid_instances_version(NULL) == 0 && mid_instances_len(NULL) == 0, "every instance getter returns 0 for NULL");
    size_t n = 0;
    CHECK(mid_mesh_copy_positions(NULL, NULL, 0, &n) == MID_GEOM_NULL_POINTER && mid_mesh_triangulate(NULL, NULL, NULL, 0, &n) == MID_GEOM_NULL_POINTER,
          "copy-out and triangulate of a NULL mesh are NULL_POINTER");

    // Make and free a lot of everything: the valgrind run turns a leak here into a failure.
    for (int i = 0; i < 300; i++) {
        MidMesh *m = mid_mesh_new_uv_sphere(1, 8 + (uint32_t)(i % 8), 4 + (uint32_t)(i % 4));
        MidMesh *c = mid_mesh_clone(m);
        MidMeshHit h;
        MidRay3 r = ray3(0.1f, 0.1f, 5, 0, 0, -1);
        mid_mesh_raycast(c, &r, INFINITY, false, &h);
        MidGpuStreams *g = NULL;
        mid_mesh_gpu_streams(m, &g);
        MidInstances *in = mid_instances_new();
        mid_instances_push(in, IDENTITY, NULL);
        mid_gpu_streams_free(g);
        mid_instances_free(in);
        mid_mesh_free(c);
        mid_mesh_free(m);
    }
    CHECK(1, "300 rounds of make, clone, cast, snapshot and free completed");
}

int main(void) {
    printf("=== mid-geom FFI: real C program, real gcc, real link against libmid_geom ===\n");
    test_shapes();
    test_mesh_basics();
    test_mesh_building();
    test_raycast();
    test_gpu_streams();
    test_instances();
    test_null_and_lifetime();
    printf("\n=== %d check(s) failed ===\n", failures);
    return failures == 0 ? 0 : 1;
}
