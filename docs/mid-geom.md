# mid-geom

## Overview

Geometry for the engine: shapes, intersection tests, raycasting, planes and frustum culling, transforms,
and, since 2026-12-16, polygon meshes with a C API and a bench suite. Everything is CPU data. mid-geom depends on `mid-math` and on
nothing else, and nothing in it touches a GPU, a window or the ECS.

This doc covers the mesh module (`crates/mid-geom/src/d3/mesh/`), its C API (`ffi_mesh.rs`, the header and
the C test) and the three bench suites in full. The older parts of the crate (`d2/`, the rest of `d3/`,
`ffi.rs`) are still documented only by their Fixes and Problems entries at the end; they are filled in when those files are next touched, per
`DOCUMENTATION_AND_COMMENTING_GUIDELINES.md`.

The mesh module holds:

- **`Mesh`**, a polygon mesh in Blender's layout: flat arrays of positions, edges, face offsets and
  corner vertices/edges, plus named attribute columns on four domains (vertex, edge, face, corner).
  Faces can have any number of corners (n-gons). Columns are shared copy-on-write.
- **Normals** (face, vertex, corner), **bounds**, **triangulation** (ear clipping), **primitive
  generators** (grid, plane, cuboid, UV sphere, capsule, cylinder) and a brute-force **ray against mesh**.
- **`Instances`**: a list of transforms with per-instance attribute columns, frustum culling and a flat
  matrix stream, for drawing one mesh many times.
- **`GpuMeshStreams`**: a mesh flattened into position, normal and uv streams plus an index list.
- A stable **id and a version** on `Mesh` and on `Instances`, so a renderer knows what to re-upload.

Added 2026-12-16 to 2026-12-18:

- **A C API for meshes** (`ffi_mesh.rs`, 47 `extern "C"` functions): opaque handles for a mesh, an
  instance list and a GPU-streams snapshot; data crosses by copy-out into the caller's buffers. A
  hand-written header (`ffi-smoke-test/mid_geom.h`) covers these and the 44 older by-value shape exports,
  a real C program (`ffi-smoke-test/test.c`, 156 checks) runs against both the shared and the static
  library and under valgrind, and a Rust test keeps the header and the Rust source from drifting apart.
- **Three bench suites:** the mesh module on its own (`benches/mesh.rs`), the C API against the Rust call
  (`benches/ffi_mesh_overhead.rs`), and mid-geom against `earcutr`, `earcut` and `parry3d`
  (`benches/mesh-vs-crates/`), each with a manual-dispatch workflow and one results script.

Source: `crates/mid-geom/src/d3/mesh/` (twelve files, listed under "Modules"), `src/ffi_mesh.rs`,
`ffi-smoke-test/`, `tests/ffi_header.rs`, `benches/mesh.rs`, `benches/ffi_mesh_overhead.rs`,
`benches/mesh-vs-crates/`, `scripts/mid_geom_ffi_results.py`, `scripts/bench_mid_geom.py`, the
re-exports in `crates/mid-geom/src/lib.rs` and `d3/mod.rs`, and the `ffi` feature fix in
`crates/mid-geom/Cargo.toml`.

## Decisions

Chosen by the maintainer on 2026-12-15 and 2026-12-16, asked rather than assumed.

- **A module in `mid-geom`, not a new crate.** `crates/mid-geom/src/d3/mesh/`.
- **Blender-style storage (structure of arrays).** `positions`, `edges`, `face_offsets` (one more entry
  than there are faces), `corner_verts` and `corner_edges`, plus named attribute columns on the vertex,
  edge, face and corner domains. N-gons are allowed.
- **First pass:** normals, primitive generators, triangulation and a brute-force ray against a mesh.
- **Instancing-ready, all four pieces:** an `Instances` type, a stable id plus a version, GPU-ready
  streams, and instance culling.
- **Columns are shared copy-on-write** (`Arc`). Cloning a mesh copies nothing; the first write to a
  column copies that column only.
- **mid-geom holds CPU data only.** The `DrawMesh` and `DrawMeshInstanced` equivalents wait for a future
  render crate (see "Where drawing and instancing belong").
- **Blender was cloned and read for structure; its code is not copied.** See "Blender reference and
  licence". The licence rule for verbatim ports is not decided.
- **Long-term, kept in mind but not built:** users will make models and paint inside the engine, as an
  optional package that does not ship with the engine by default, like a Blender add-on or a Unity
  package. The mesh here is the evaluated form such a package would produce and consume.

Chosen by the maintainer on 2026-12-16 for the C API and the benches, asked rather than assumed:

- **C API scope: mesh, instances and GPU streams.** Opaque handles. A mesh is created from a primitive or
  from raw arrays; there are counts, bounds, normals, triangulation, ray cast and `gpu_streams`; an
  instance list can be pushed to, set, culled and read as matrices. **No attribute editing yet.**
- **Data crossing: a snapshot handle plus copy-out.** The GPU-streams snapshot owns its buffers, and the
  pointers it hands out stay valid until it is freed. Mesh data is copied into caller buffers. There are
  no live pointers into a mesh.
- **A hand-written C header and a C smoke test for the whole geom API**, not only the new part, plus a
  manual-dispatch workflow.
- **Benches, all three:** a mesh criterion bench with its workflow; a "versus other crates" bench (the
  maintainer asked for the exact crate list to be proposed and each one checked to build before it was
  added); and an FFI call-overhead bench modelled on `bench-mid-ecs-ffi`.

### Choices made while building, not asked

These were mine. Each is cheap to reverse; say if one should go the other way.

1. **Topology is fixed after construction.** Positions and attribute values can be written; the edge,
   face-offset and corner arrays cannot. A topology change builds a new mesh. The editing form (the
   index-linked, BMesh-like one) belongs to the modelling package.
2. **Positions are `[f32; 3]`, not `Vec3`.** `Vec3` is a 16-byte SIMD type; the array is 12 bytes, packs
   tightly and is what a GPU buffer wants. `Mesh::position(i)` returns a `Vec3`.
3. **Winding is counter-clockwise seen from outside; primitives are Y up.** Face normals follow the
   winding (Newell's method, in `f64`).
4. **Attribute names are unique across all four domains.** Four names are reserved and checked:
   `uv_map` (corner, `F32x2`), `color` (vertex or corner, `F32x4`), `sharp_face` (face, `Bool`) and
   `material_index` (face, `I32`). Anything else is free.
5. **`Mesh::clone` gives the clone a new id and keeps the version.** The two can diverge from then on
   while still sharing columns. `Instances::clone` does the same. Ids come from one global `AtomicU64`
   (so a target without 64-bit atomics would not build; x86, x86_64, ARMv7 and AArch64 have them).
6. **The version goes up on every write access**, including `positions_mut()` even if nothing is
   stored. Conservative: a renderer may re-upload once too often, never too rarely.
7. **Position writes are not checked.** Construction refuses non-finite positions
   (`MeshError::NonFinitePosition`); `set_position`, `positions_mut` and `transform` do not, so a NaN can
   get in later. `validate()` finds it. Everything downstream (triangulation, ray cast) copes with NaN
   without panicking.
8. **Triangulation runs in `f64`** on the polygon flattened onto the plane of its Newell normal (the
   axis the normal points along most is dropped). Triangle faces skip all of it. A polygon with no area
   (or non-finite values) is cut as a fan. Vertices exactly on a straight run are dropped, so a face
   with collinear points can give fewer than `n - 2` triangles. A self-overlapping polygon gets a
   best-effort result: the loop always ends, but triangles may overlap.
9. **Ray cast conventions.** Hits at `t >= 0`; a ray starting on a surface hits at `t = 0`. The hit
   normal is the triangle's geometric normal, not flipped toward the ray. Back faces count unless
   `cull_backfaces` is set. A ray nearly parallel to a triangle (determinant below
   `f32::EPSILON * |e1| * |e2|`) counts as parallel and misses it. The test is not watertight: a ray
   through an edge shared by two triangles hits one of them, both, or in rare rounding cases neither.
10. **The generators never fail.** Sizes go through `abs` (non-finite becomes 0), counts are clamped to
    `1..=16384` (`MAX_COUNT`) and raised to the smallest closed shape (a sphere has at least 3 segments
    and 2 rings), so the result is always a valid mesh. The cap is per count, not per product: a grid at
    the cap is still about 268 million vertices.
11. **Cuboid and cylinder caps are flagged `sharp_face`**, so their corner normals are flat; sphere,
    capsule and cylinder sides are smooth. Every generator writes a `uv_map`.
12. **`Instances` takes one local box for the whole list.** Bounds and culling transform that box by each
    instance's matrix; there are no per-instance boxes.
13. **`visible()` returns `u32` indices and is conservative**: it can keep an instance just outside a
    frustum corner, never drop a visible one (it uses `Frustum::intersects_aabb`, the positive-vertex
    test).
14. **GPU streams use `u16` indices up to 65,536 vertices** and `u32` above. Corners merge into one GPU
    vertex only when vertex, normal and uv all match bit for bit (`-0.0` counts as `0.0`). GPU vertices
    are numbered in order of first appearance, so the result is the same every time. Only positions,
    normals and uvs are exported; `color` and other attributes are not yet.
15. **The merge table uses a small local hasher** (`KeyHasher` in `gpu.rs`) instead of the standard one:
    about 30% faster on a 65,000-triangle sphere. The output does not depend on the hash.
16. **The generators are not re-exported at the crate root.** `capsule` and `plane` would be easy to mix
    up with `Capsule` and the plane types of `d3/shapes` and `d3/planes`. They live in
    `mid_geom::d3::mesh::primitives`. Everything else mesh-related is re-exported flat.
17. **`mid-geom` now asks `mid-math` for its `ffi` feature.** See "Fixes and Problems".
18. **Tests sit in the file under test**; helpers shared between them (a small seeded generator, 3-vector
    helpers) are in `test_util.rs`, compiled for tests only.

For the C API and the benches (2026-12-17 and 2026-12-18):

19. **Matrices cross as 16 `f32`, column-major, any alignment; boxes and rays cross by pointer.** A C
    caller then needs no 16-byte aligned type for a matrix. The 44 older exports still take their
    structs by value, unchanged.
20. **A non-finite matrix, box or ray, a NaN `max_t` and a zero-length ray direction are refused** with
    `MID_GEOM_INVALID_ARGUMENT`, not passed on. The direction is normalised inside `mid_mesh_raycast`,
    so `t` is a distance (the older `mid_ray3_*` exports expect a unit direction and say so).
21. **`mid_mesh_raycast` keeps the triangulation in the handle** (a `OnceLock`, filled by the first ray
    or the first `mid_mesh_triangulate`), so a stream of rays does not re-triangulate. `mid_mesh_transform`
    clears it, because a concave face triangulates differently once its points move. The mesh handle is
    `Send + Sync` and the calls that take `const MidMesh *` may run on several threads.
22. **Extra functions beyond the approved list:** `mid_mesh_surface_area`, `mid_mesh_signed_volume`,
    `mid_mesh_transform`, `mid_mesh_clone`, `mid_instances_bounds`, `mid_mesh_copy_face_offsets`, and an
    optional `err, err_len` buffer on the two constructors that can fail (the Rust error text, cut on a
    character boundary and always NUL-terminated).
23. **Status numbers:** 0 ok, -1 null pointer, -2 invalid argument, -3 panic caught, -4 invalid mesh,
    -5 buffer too small, -6 out of range. Only -1, -3 and -5 match `mid-ecs` and `mid-net`.
24. **Not exposed:** `Mesh::from_raw_parts` (explicit edges), attribute columns on meshes and on instance
    lists, UV import. They come with the attribute-editing pass the scope above leaves out.
25. **`mid_instances_copy_matrices` writes straight into the caller's buffer.** The first version built a
    temporary `Vec` with `matrices_flat()` and copied it, which the FFI bench showed costing about
    1.7 times the Rust call at 100,000 instances; the layout is the same and a test pins it to
    `matrices_flat`.
26. **`mid_instances_visible` does the whole cull even for a size query**, because the count is the
    answer. The documented idiom is to size the buffer from `mid_instances_len` and fill it in one call.
    Count-then-fill costs twice the cull (measured, see "Cost").
27. **The bench hooks are `#[doc(hidden)] pub`:** `MidMesh::from_mesh`, `MidMesh::mesh`,
    `MidInstances::from_instances`, `MidInstances::instances`. A bench is an external crate, and these let it
    build a mesh with the typed API and drive the very same mesh through the `extern "C"` functions.
28. **The benches are separate targets and the old workflow is pinned.** `cargo bench -p mid-geom` now
    runs three targets, so `bench-geometry.yml` was changed to `--bench geometry`; otherwise it would have
    run the new ones too and buried its own results.
29. **`benches/mesh-vs-crates` is its own workspace member**, like `benches/ecs-vs-bevy-ecs`, so the
    reference crates and their toolchain floors stay out of `mid-geom`.
30. **No pass/fail thresholds on any ratio**, in any of the three results scripts. There is no CI history
    to set one from. What fails a run is structure: a missing group, variant or size.
31. **Quick-mode numbers are not published as results.** See "Cost".
32. **No site card yet for the FFI workflow.** `deploy-site.yml` was not touched.

## Where drawing and instancing belong

Unity's `Graphics.DrawMesh` draws one mesh once; `DrawMeshInstanced` draws one mesh with an array of
transforms in one call. In this engine the split is:

- **mid-geom (here)** holds the data: `Mesh`, its bounds, `Instances`, and the streams a GPU wants
  (`GpuMeshStreams`, `Instances::matrices_flat`). No GPU handle appears anywhere in it.
- **The ECS** holds a mesh handle as a component next to the existing `GlobalTransform`. `Disabled`
  already hides an entity from every query, so disabled entities are not drawn.
- **A future render crate** (backends per Decision 14 of `docs/roadmap.md`) provides the draw calls:
  an explicit `draw_mesh(mesh, transform, material)` and `draw_mesh_instanced(mesh, &Instances,
  material)`, and an automatic pass that groups visible entities by (mesh, material) and emits one
  instanced draw per group. The CPU backend (the draw list of Decision 12) loops over the instances; a
  GPU backend uploads `GpuMeshStreams` once per `(id, version)` and the matrix stream once per instance
  list and version. Indirect, GPU-driven drawing is a later step. Whether 3D draws share the UI paint
  list is still open (`docs/goal-raylib-shape.md`).
- **Editing.** `Mesh` is the evaluated form. A mesh editor (the later modelling and painting package)
  works on an index-linked editing form and produces a `Mesh`; copy-on-write columns make undo snapshots
  cheap.

## Blender reference and licence

A shallow, read-only clone of `blender/blender` (commit `b595191`, 49 MB: `blenlib`, `geometry`,
`bmesh`, `blenkernel`, `makesdna`, `nodes`, `animrig`, `mikktspace`, `release/license`) was read for
structure and edge cases: the attribute domains, the array layout (`vert_positions`, `edges`,
`face_offsets`, `corner_verts`, `corner_edges`), reserved attribute names such as `sharp_face` and
`material_index`, how corner normals pick between flat and smooth, and how its 2D polygon fill
(`polyfill_2d`) is organised.

Blender is licensed GPL-2.0-or-later (one file, `easing.cc`, BSD-3-Clause). **No Blender code was copied;
everything here was written from the idea.** Copying GPL code into mid-geom would put the GPL on
everything that links it, which conflicts with MidManStudio keeping ownership of the engine (Decision 14
of `docs/roadmap.md`). That is a licensing observation, not legal advice.

**Not decided:** the rule for verbatim ports. It only matters if verbatim code is wanted (bevel,
boolean, UV unwrapping, and the like). Until then the rule is: read for ideas, write from them, and
ask first. The earlier general answer was "decide per crate". The source files of MikkTSpace in
Blender's tree (`intern/mikktspace`) carry `Apache-2.0` SPDX lines (only its `CMakeLists.txt` is
GPL-2.0-or-later), so it could be adapted with its notice kept when normal maps arrive.

## API

```rust
use mid_geom::{Mesh, Instances, Domain, AttrData, RayCastOptions};
use mid_geom::d3::mesh::primitives::{cuboid, uv_sphere};
use mid_math::Vec3;

let mut m = uv_sphere(1.0, 32, 16);               // or Mesh::from_faces / from_triangles
let n = m.vertex_normals();                       // one unit normal per vertex
let tris = m.triangulate();                       // corner triples + source face per triangle
let hit = m.raycast_with(&tris, ray, RayCastOptions::default());   // Option<MeshHit>

m.add_attribute("wind", Domain::Vertex, AttrData::from_f32(vec![0.0; m.vert_count()]))?;
m.set_position(0, Vec3::new(0.0, 1.0, 0.0));      // bumps m.version()

let streams = m.gpu_streams();                    // positions, normals, uvs, U16 or U32 indices
let mut inst = Instances::from_transforms(transforms);
inst.add_attribute("tint", AttrData::from_f32x4(tints))?;
let seen = inst.visible(&m.bounds().unwrap(), &frustum);   // Vec<u32> of instance indices
let flat = inst.matrices_flat();                  // 16 floats per instance, column-major
```

| Item | What it is |
|---|---|
| `Mesh` | `new`, `from_faces`, `from_triangles`, `from_raw_parts`; counts; the five arrays; `position(i)`; `face_corners(f)`, `face_verts(f)`; `positions_mut`, `set_position`, `transform`; `add_attribute`, `remove_attribute`, `attribute`, `attributes`, `attribute_data_mut`; `shares_positions_with`, `shares_topology_with`; `validate`; `id`, `version` |
| `MeshError` | Sixteen reasons a mesh or attribute is refused; `Display` and `Error` implemented |
| `Domain`, `AttrType`, `AttrData`, `Attribute` | Attribute columns; `AttrData` has `as_*`, `as_*_mut` and `from_*` for `f32`, `[f32; 2/3/4]`, `i32`, `u32`, `bool` |
| `Shared<T>` | The copy-on-write column: `new`, `as_slice`, `ptr_eq`, `share_count`, `make_mut`, `make_mut_slice` |
| `Triangulation` | `corners: Vec<[u32; 3]>` (corner indices), `faces: Vec<u32>`; `tri_verts`, `vert_indices` |
| `Mesh::{face,vertex,corner}_normals` | Unit normals; zero for a face with no area |
| `Mesh::{bounds, bounds_transformed, surface_area, signed_volume}` | Measures |
| `ray_triangle`, `Mesh::raycast`, `raycast_with`, `MeshHit`, `RayCastOptions` | Ray tests; `MeshHit` has `t`, `point`, `normal`, `face`, `triangle`, `barycentric` |
| `GpuMeshStreams`, `GpuIndices` | `Mesh::gpu_streams()` |
| `Instances`, `InstancesError` | `new`, `from_transforms`, `push`, `clear`, `transforms`, `transforms_mut`, `set_transform`, attribute methods, `bounds`, `visible`, `visible_into`, `matrices_flat`, `positions`, `id`, `version` |
| `GeomId` | The id type |
| `triangulate_polygon` | One planar polygon to triangles, without a mesh |
| `primitives::{grid, plane, cuboid, uv_sphere, capsule, cylinder}`, `MAX_COUNT` | Generators |

### C API

The header is `crates/mid-geom/ffi-smoke-test/mid_geom.h`. A mesh, an instance list and a GPU-streams
snapshot are opaque handles: made by a `mid_*_new_*` call, freed once by the matching `*_free`. Every call
returns a status (0 ok, negative on error; the numbers are in "Choices made while building" 23) or a
count, and an error leaves no output half-written.

```c
#include <math.h>
#include <stdlib.h>
#include "mid_geom.h"

MidMesh *m = mid_mesh_new_uv_sphere(1.0f, 32, 16);       // NULL only if something panicked; free it
size_t verts = 0;
mid_mesh_copy_positions(m, NULL, 0, &verts);              // NULL buffer: just the count
float *pos = malloc(verts * 3 * sizeof(float));
mid_mesh_copy_positions(m, pos, verts, &verts);           // copies; no pointer into the mesh survives

MidMeshHit hit;
MidRay3 ray = { {0, 0, 5}, {0, 0, -1} };
if (mid_mesh_raycast(m, &ray, INFINITY, false, &hit) == 1) { /* hit.t, hit.point, hit.normal ... */ }

MidGpuStreams *g = NULL;                                  // a snapshot that owns its buffers
mid_mesh_gpu_streams(m, &g);
MidGpuStreamsView v;
mid_gpu_streams_view(g, &v);                              // v.positions, v.normals, v.uvs, v.indices (index_size 2 or 4)
/* ... upload v ... */
mid_gpu_streams_free(g);                                  // the pointers in v die here
mid_mesh_free(m);
free(pos);
```

| Group | Functions |
|---|---|
| Create and free a mesh | `mid_mesh_new_empty`, `_new_grid`, `_new_plane`, `_new_cuboid`, `_new_uv_sphere`, `_new_capsule`, `_new_cylinder`; `mid_mesh_from_triangles`, `mid_mesh_from_faces` (status, `out`, optional `err` buffer); `mid_mesh_clone`; `mid_mesh_free` |
| Identity and counts | `mid_mesh_id`, `_version`, `_vert_count`, `_edge_count`, `_face_count`, `_corner_count` |
| Copy-out (NULL buffer is a size query; `*count` is always set) | `mid_mesh_copy_positions`, `_edges`, `_face_offsets`, `_corner_verts`, `_corner_edges`, `_face_normals`, `_vertex_normals`, `_corner_normals` |
| Operations | `mid_mesh_triangulate`, `mid_mesh_bounds` (1 or 0), `mid_mesh_surface_area`, `mid_mesh_signed_volume`, `mid_mesh_transform` |
| Ray cast | `mid_mesh_raycast` (1 hit, 0 miss, negative error), `MidMeshHit` |
| GPU streams | `mid_mesh_gpu_streams`, `mid_gpu_streams_view` (`MidGpuStreamsView`), `mid_gpu_streams_free` |
| Instances | `mid_instances_new`, `_from_matrices`, `_clone`, `_free`, `_id`, `_version`, `_len`, `_push`, `_set_transform`, `_clear`, `_copy_matrices`, `_visible`, `_bounds` |
| The 44 by-value exports | `mid_rect_*`, `mid_circle_*`, `mid_aabb_*`, `mid_sphere_*`, `mid_capsule_*`, `mid_plane_*`, `mid_ray3_*`, `mid_transform_*`, in `src/ffi.rs`; declared in the same header |

Rules of the buffer calls: with a NULL `out` the call only sets `*count`; with a buffer smaller than the
count it sets `*count`, writes nothing and returns `MID_GEOM_BUFFER_TOO_SMALL`; otherwise it copies
everything. `mid_instances_visible` is the exception on cost (choice 26).

## Modules

### `d3/mesh/mod.rs`
Declares the modules and re-exports the public names. `mod mesh` inside `mesh` is deliberate (one type per
file, like `d3/shapes/aabb.rs`) and carries `#[allow(clippy::module_inception)]` with that reason.

### `d3/mesh/shared.rs`
`Shared<T>`, an `Arc<Vec<T>>` with copy-on-write access. `Clone` is written by hand so it does not need
`T: Clone`; `make_mut` and `make_mut_slice` do (they may copy). `PartialEq` compares pointers first.
`share_count` and `ptr_eq` exist so tools and tests can see sharing.

### `d3/mesh/attribute.rs`
The attribute vocabulary: `Domain`, `AttrType`, `AttrData` (an enum of `Shared` columns, with accessors
generated by one macro), `Attribute { domain, data }` and the four reserved names. `AttrData::zeroed`,
`to_f32_flat` (for a vertex buffer) and the crate-private `push_zero` (used by `Instances::push`).

### `d3/mesh/mesh.rs`
`Mesh`, `MeshError` and `GeomId`. The constructors validate: face offsets start at 0 and never go
backwards, every face has at least 3 corners, indices are in range, no edge joins a vertex to itself, no
face repeats a vertex, each corner's edge joins its vertex to the next corner's, positions are finite.
`from_faces` derives the edges (first appearance, keeping the vertex order first seen); `from_raw_parts`
takes all five arrays and validates them. `validate()` repeats every check on a built mesh, including
reserved attribute names and column lengths.

### `d3/mesh/triangulate.rs`
`Mesh::triangulate`, `Triangulation` and `triangulate_polygon`. Ear clipping on `f64`: a doubly linked
list of live vertices, a cache of which vertices are not strictly convex (only those can lie inside an
ear), a tolerance of `1e-10 * extent^2` for "straight", and a fallback when a whole lap finds no ear: drop
one straight-run vertex, otherwise cut an ear anyway so the loop always ends. Worst case is quadratic in
the face's corner count; ordinary faces are small.

### `d3/mesh/normals.rs`
Face normals by Newell's method; vertex normals weighting each face by its angle at the vertex;
corner normals that are the face normal on `sharp_face` faces and the vertex normal elsewhere (the face
normal again if the vertex normal came out zero). Splitting by edge sharpness or by an angle is not built.

### `d3/mesh/bounds.rs`
`bounds` (counts every vertex, used or not), `bounds_transformed` (the box of the transformed box, so it
can be looser after a rotation), `surface_area` and `signed_volume` (positive for a closed mesh wound
outward), summed in `f64`.

### `d3/mesh/primitives.rs`
The generators and their shared builder. `revolve` makes a surface of revolution from a `(y, radius)`
profile; with `poles` the first and last points are single-vertex fans and every other point is a ring, so
a zero radius stays a valid ring of coincident vertices. UVs are per corner: `u` goes 0 to 1 around the
axis, `v` from 1 at the top to 0 at the bottom, so a seam (and every pole) has more than one uv per vertex.

### `d3/mesh/raycast.rs`
`ray_triangle` (Moller-Trumbore, with a determinant threshold of `f32::EPSILON * |e1| * |e2|`),
`Mesh::raycast` and `raycast_with`. A slab test against the mesh's box, padded a little, rejects most
misses before the triangle loop. It does not use `Ray3::intersect_aabb`, which has NaN edge cases.
Rays with NaN never hit. No acceleration structure: every triangle is tested.

### `d3/mesh/instances.rs`
`Instances`: `Shared<Mat4>` transforms, a `BTreeMap` of attribute columns that each hold exactly one value
per instance, an id and a version. `push` extends every column with a zero. `visible` transforms the
local box by each matrix and asks `Frustum::intersects_aabb`; `matrices_flat` reads `x_axis` through
`w_axis` (not `Mat4::to_cols_array`, which exists only on the scalar backend).

### `d3/mesh/gpu.rs`
`Mesh::gpu_streams`, `GpuMeshStreams`, `GpuIndices` and the local `KeyHasher`. It triangulates, takes
corner normals and the `uv_map`, merges equal corners and writes flat `f32` streams.

### `d3/mesh/test_util.rs`
Test-only: `Lcg` (seeded, so random tests reproduce), 3-vector helpers, `random_frame`, `tri_area`.

### `crates/mid-geom/Cargo.toml`, `src/lib.rs`, `src/d3/mod.rs` (changed)
The `ffi` feature for `mid-math` (see "Fixes and Problems"), the flat re-exports of the mesh types,
`pub mod mesh;`, `pub mod ffi_mesh;` and the two new `[[bench]]` targets (`mesh`, `ffi_mesh_overhead`).

### `ffi_mesh.rs`
The mesh C API: `MidMesh` (a `Mesh` plus a lazily filled `Triangulation`), `MidInstances`,
`MidGpuStreams`, the `repr(C)` `MidMeshHit` (48 bytes) and `MidGpuStreamsView`, the `MidGeomStatus`
numbers, and 47 `#[no_mangle] extern "C"` functions. Every function runs inside `ffi_guard`
(`catch_unwind`; a panic becomes `-3`), checks each pointer for NULL, and is `unsafe fn` with a
`# Safety` section where it takes a pointer. Handles are `Box::into_raw` / `Box::from_raw`. The mesh
handle is `Send + Sync`. 50 unit tests sit in the file; test helpers are `junk::<T>()` (a dangling but
non-null pointer, to prove a refused call never dereferences it) and RAII wrappers around each handle.

### `ffi-smoke-test/mid_geom.h`
The hand-written C header: status defines, `MidVec2`/`MidVec3` (16 bytes, with padding)/`MidQuat`/`MidMat4`
(64 bytes, 16-byte aligned) behind a `MID_MATH_C_TYPES` guard (so a future shared math header can define
them once), the shape structs, the opaque handle typedefs, and every function of
`ffi.rs` and `ffi_mesh.rs`. It compiles with gcc as C11, g++ as C++17 and clang as C11 under `-Wall
-Wextra -pedantic -Werror`. `tests/ffi_header.rs` keeps it honest.

### `ffi-smoke-test/test.c`
A C program with 156 `CHECK`s, each printing `ok:` or `FAIL: ... (line N)` and a closing
`=== N check(s) failed ===` line. `_Static_assert`s pin the struct sizes and offsets. It covers all 44
by-value shape exports, mesh building and every copy-out, the ray cast, GPU streams (including that a
snapshot outlives an edit of its mesh), instances and culling, NULL handling, buffer rules and a
300-round create-and-free loop for valgrind. Test rays are aimed off triangulation diagonals, where a
shared edge could make a hit ambiguous.

### `tests/ffi_header.rs`
Reads `mid_geom.h`, `src/ffi.rs` and `src/ffi_mesh.rs` as text and fails when a function exists in only
one of them, when a function's argument count differs, or when a status number differs. Four tests,
one of which runs the scanner on a known-good and a known-bad snippet so that the scanner itself cannot go
quietly blind.

### `scripts/mid_geom_ffi_results.py`
Turns the logs of `mid-geom-ffi-test.yml` into one results JSON and a job summary: `parse` (cargo logs,
the two C logs, valgrind status and log; every expected cargo test binary and every C log must be
present) and `summary <json>`. It reuses `parse_c_log`, `parse_valgrind`, `suite` and `test` from
`mid_ecs_ffi_results.py` and `parse_file` from `parse_test_results.py`. A cargo binary that is missing
or ran nothing, or a C log without its closing line, becomes a failed check, never an empty passing
suite.

### `benches/mesh.rs`
Criterion benchmarks of the mesh module: `mesh_generate`, `mesh_triangulate`, `mesh_normals`,
`mesh_bounds`, `mesh_gpu_streams`, `mesh_clone` (shared, and clone-then-edit), `mesh_raycast` (hit,
miss by the box, mixed, and one ray through `Mesh::raycast`) and `instances` (visible, bounds,
`matrices_flat`, clone shared and edited). Inputs are UV spheres of 224, 3,968, 16,128 and 65,024
triangles, and 1,000, 10,000 and 100,000 instances, from a seeded xorshift generator. The ray groups
assert at setup that the `hit` rays all hit and the `miss_box` rays all miss.

### `benches/ffi_mesh_overhead.rs`
The same operations through the `extern "C"` functions and through the Rust API, on one mesh, in one
process, in the shape of `crates/mid-ecs/benches/ffi_overhead.rs`: `rust*` against `ffi*` variants, call-only
variants, and an assertion at setup that both sides compute the same answer. The `ffi` side is called
from Rust, so the ABI crossing from a separately compiled C program is not in the number: read the
ratios as a lower bound. Groups: `ffi_mesh_lifecycle`, `_copy_positions`, `_vertex_normals`,
`_triangulate` (cold, cached, and a cold handle), `_raycast_hit`, `_raycast_miss_box`, `_gpu_streams`,
`_small_calls`, `ffi_instances_visible`, `ffi_instances_matrices`.

### `benches/mesh-vs-crates/Cargo.toml`
A workspace member, `publish = false`, that depends on `mid-geom`, `mid-math`, and the reference crates
`earcutr` 0.5 (a port of mapbox's earcut), `earcut` 0.4 (a newer implementation that reuses its buffers)
and `parry3d` 0.31 (Rapier's collision library, with a BVH triangle mesh). `earcut` is edition 2024, which
is why this is its own member; the workspace's toolchain wall was already 1.95 because of `bevy_ecs`.
Each was built in a scratch project first.

### `benches/mesh-vs-crates/src/lib.rs`
The inputs and the runners that both the bench and the tests call, so the code that is timed is the code
that is checked: convex and star polygons, hexagons, the three triangulator runners, a `MeshPair` that
holds one mesh in mid-geom's form and in `parry3d`'s, ray sets in both libraries' types, and a random
triangle-and-ray set. Nine tests prove the libraries agree: every triangulator gives `n - 2` triangles,
valid indices, one winding and the polygon's area; the two ray casters agree ray for ray (hit or miss, and
`t` to 1e-3) on spheres of 224 and 3,968 triangles; the two single-triangle casters agree.

### `benches/mesh-vs-crates/benches/vs_crates.rs`
The comparison: `tri_convex`, `tri_star` (16 to 1,024 corners), `tri_hexagons` (1,000 small polygons),
`ray_hit`, `ray_miss` (256 rays against spheres of 224 to 65,024 triangles, mid-geom brute force against
`parry3d`'s BVH), `ray_build` (mid-geom's triangulation against `parry3d`'s BVH build) and
`ray_triangle` (one ray against one triangle). Each group re-checks at setup that both sides agree.

### `scripts/bench_mid_geom.py`
The results script for all three suites: `report <suite> <raw>` prints a table per group and a ratio
table (FFI against Rust, or the other crate against mid-geom, plus a break-even-rays table derived from
`ray_hit` and `ray_build`), `check <suite> <raw>` exits 1 when a group, variant or size has no result,
and `selftest` runs the parser on a synthetic log (the workflows run it first). It reads the three id
layouts criterion produces (`group/variant/N`, `group/N`, `group/variant`). No thresholds, see choice 30.

## Cost

Release build, sandbox (Linux x86_64, rustc 1.97, SSE2), one machine, median of 9 to 15 runs,
single-threaded. Mesh: `uv_sphere(1.0, 256, 128)`, 32,514 vertices, 32,768 faces, 130,560 corners,
65,024 triangles. Instances: 100,000 translations.

| Operation | Time |
|---|---|
| `uv_sphere(1.0, 256, 128)` | 5.6 ms |
| `triangulate()` | 3.1 ms |
| `face_normals()` / `vertex_normals()` / `corner_normals()` | 0.42 / 3.2 / 3.7 ms |
| `bounds()` | 0.037 ms |
| `gpu_streams()` | about 16 to 18 ms (22.6 ms with the standard hasher) |
| `raycast_with`, a hit | 0.53 ms (about 8 ns per triangle) |
| `raycast_with`, a miss | 0.037 ms (the box is recomputed from the vertices on every call) |
| `Mesh::clone()` | 0.1 microseconds |
| clone, then write one position | 9 microseconds (copies the 390 KB position column) |
| `Instances::visible` (100,000, 250 kept) | 1.5 ms |
| `Instances::matrices_flat` (100,000) | 0.7 ms |
| `Instances::bounds` (100,000) | 0.76 ms |
| `gpu_streams()` of a cuboid | 4 microseconds |

Nothing here is on a per-frame path of its own yet: streams are built when a mesh changes, and the
instance stream when an instance list changes. **Callgrind was not run**; these are wall-clock
timings from a temporary example that was not committed. `raycast` recomputing the box is the one thing
worth fixing before it is used for many rays (cache the box by version).

### Where mid-geom stands against other crates, and against its own C API (2026-12-18)

The versus-crates bench exists to show how far mid-geom is from what already exists, so the later
optimisation pass knows what to aim at. **The maintainer has decided that pass comes after the ECS work is
done and physics is scaffolded. Nothing below has been optimised, and nothing was changed because of it**
(the one exception, `mid_instances_copy_matrices`, is a C API function written the same week; choice 25).

Sandbox, rustc 1.97, x86_64, `cargo bench -- --quick` (few samples, wide error bars). Only ratios taken
from the same log are quoted, because two sandbox machines differed by up to 1.4 times in absolute time.
The real numbers are for the three bench workflows, which have not run.

| Job | mid-geom | Other crate | Gap |
|---|---|---|---|
| Triangulate a 16-corner polygon | 0.38 µs | `earcutr` 0.54 µs, `earcut` 0.17 µs | 1.4 times faster than `earcutr`, 2.2 times slower than `earcut` |
| Triangulate a 1,024-corner convex polygon | 628 µs | `earcutr` 85 µs, `earcut` 19 µs | 7 and 33 times slower |
| Triangulate a 1,024-corner star polygon | 1.16 ms | `earcutr` 0.30 ms, `earcut` 0.19 ms | 3.9 and 6.2 times slower |
| 1,000 hexagons, one after another | 106 µs | `earcutr` 197 µs, `earcut` 37 µs | 1.9 times faster than `earcutr`, 2.9 times slower than `earcut` |
| 256 rays that hit a 65,024-triangle sphere | 107 ms | `parry3d` BVH 76 µs | about 1,400 times slower |
| 256 rays that miss it (bounding box only) | 8.4 ms | `parry3d` BVH 2.1 µs | about 4,000 times slower |
| Prepare a 65,024-triangle mesh for rays | 2.8 ms (triangulate) | `parry3d` 17.3 ms (BVH build) | the BVH costs 6 times more to make |
| One ray against one triangle | 5.7 ns | `parry3d` 8.2 ns | mid-geom is faster |

Reading it:

- **Ray against mesh is the biggest gap and has a known cause.** mid-geom tests every triangle (about
  0.42 ms a ray at 65,024 triangles) and a miss still pays a pass over every vertex because the box is
  recomputed per call (about 33 µs a ray). `parry3d` walks a BVH. Break-even for building the BVH is about
  10 rays at 224 triangles and 35 rays at 65,024, so any mesh that is cast against more than a handful of
  times wants one. The single-triangle test is already competitive, so the gap is the structure, not the
  arithmetic.
- **Polygon triangulation grows roughly with the square of the corner count** (about 12 times slower for 4
  times the corners). That is fine for the faces a mesh normally has (3 to 8 corners, where mid-geom is level
  with or ahead of `earcutr`, though not of `earcut`) and poor for large polygons such as outlines. `earcut` reuses its buffers and
  is the faster of the two references at every size.
- **The C API adds almost nothing over the Rust call,** called from Rust: ratios of 0.9 to 1.25 on copy-out,
  vertex normals, triangulation, ray cast, GPU streams, instance matrices and the small calls (the 1.25 is
  a sub-nanosecond `mid_mesh_version` call, at the timer's noise floor). The two measured costs are by
  design: `mid_mesh_clone` makes one more allocation than a Rust clone (about 1.2
  times), and `mid_instances_visible` used as count-then-fill culls twice (2.0 to 2.3 times; choice 26). A
  warm triangulation cache makes a repeat `mid_mesh_triangulate` cost about 3% of the first. These are lower
  bounds; the ABI crossing from a compiled C program is not measured (see "Not built yet").

## Tests

115 in the mesh module, in the files they test. `ffi_mesh.rs` adds 50 more. `mid-geom` has 168 lib tests (3 were
already there) and 96 in its integration tests (`aabb` 21, `capsule` 12, `ffi` 6, `ffi_header` 4,
`plane_frustum` 12, `ray` 14, `shapes_2d` 18, `sphere` 9). `mesh-vs-crates` has 9, and the C program 156
checks.

| File | Tests | What they cover |
|---|---|---|
| `shared.rs` | 6 | sharing, copy on write, no `T: Clone` for clone |
| `attribute.rs` | 5 | types and lengths, flatten, a clone's edit leaving the original alone |
| `mesh.rs` | 19 | every constructor and every `MeshError`, edge derivation, version bumps, id on clone, sharing after writes, validate |
| `triangulate.rs` | 13 | random convex polygons in random planes (area and winding), random simple star polygons (guarded by a simplicity check), L shape, dart, clockwise input, every dominant plane, degenerate, bow-tie, NaN and duplicate inputs, mapping back to faces |
| `normals.rs` | 9 | flat and smooth, angle weighting by a hand-computed case, zero-area faces, sharp faces |
| `bounds.rs` | 7 | boxes, transformed boxes, area, volume |
| `primitives.rs` | 15 | counts, Euler characteristic, outward normals, area and volume against the formulas, uv range, bad parameters |
| `raycast.rs` | 19 | triangle edges and corners, culling, parallel and grazing rays, NaN, each cuboid face, barycentric rebuild, `max_t` past the box, concave notch, flat meshes, 2,000 random rays against an independent slab method, 500 rays against a sphere mesh |
| `instances.rs` | 11 | push and columns, length checks, clone id and sharing, version on every write, flat matrices, bounds, culling against a box frustum, 3,000 random points against `contains_point` through a perspective frustum |
| `gpu.rs` | 11 | 24 vertices for a cuboid, seam splitting (43 for an 8 by 4 sphere), the `u16` to `u32` switch at exactly 65,536 vertices, order and winding against the triangulation, normals and uvs per corner, negative zero, no uv, empty meshes, determinism and versions |

| `ffi_mesh.rs` | 50 | status codes and struct layouts, `Send + Sync`, a panic caught by the guard, every primitive against the Rust generator, `from_triangles` and `from_faces` with every error and error-text truncation, NULL on every function, clone and copy on write, the copy-out buffer rules, normals, triangulation, bounds, area, volume, transform, ray cast (bad rays, culling, the cache being reset by a transform), a 6-thread ray test, GPU streams (`u16`, `u32`, no uvs, empty, a snapshot that outlives an edit), instances, culling, matrix layout with 16 distinct values per matrix, and two random tests against the Rust API |
| `tests/ffi_header.rs` | 4 | function names in both directions, argument counts and status numbers, between `mid_geom.h` and the two Rust files; the scanner on a good and a bad snippet |
| `ffi-smoke-test/test.c` | 156 checks | the whole C surface, against the `.so`, the `.a` and under valgrind (see "Modules") |
| `benches/mesh-vs-crates/src/lib.rs` | 9 | generators, the triangulation checker, `chunk3`, all three triangulators on convex, star and hexagon inputs, the two ray casters on spheres, the two triangle casters, the paired mesh |

Randomised tests use a seeded generator, so a failure reproduces from its seed. Each bench also asserts at
setup that its variants compute the same answer, and that its ray sets behave as named (every `hit` ray
hits, every `miss` ray misses).

## Not built yet

- **An editing form of the mesh** (half-edge or BMesh style) and every operation on it: extrude, bevel,
  subdivide, merge, booleans, UV unwrapping, sculpt and paint. Later package; see Decisions.
- **Normal splitting by edge sharpness or angle.** Corner normals honour `sharp_face` only.
- **Tangents** (MikkTSpace, Apache-2.0 in Blender's tree; see "Blender reference and licence").
- **An optimisation pass.** Deferred by the maintainer until the ECS work is done and physics is
  scaffolded. The measured gaps are in "Cost": a BVH for ray casts (about 1,400 times on a hit set at
  65,024 triangles, and the physics broadphase wants one anyway), a cached box on the mesh (a missed ray
  pays a vertex pass), and a triangulator that is not quadratic for large polygons.
- **A cached box on the mesh.** `raycast` recomputes it per call (see "Cost").
- **Draw calls, a mesh handle component and a render crate** (see "Where drawing and instancing belong").
- **The rest of the C API:** attribute columns on meshes and on instance lists, UV import,
  `Mesh::from_raw_parts` with explicit edges, and live pointers into a mesh (declined on purpose; the
  snapshot handle covers the GPU case).
- **A real ABI-crossing measurement.** `ffi_mesh_overhead` calls the `extern "C"` functions from Rust, so
  it is a lower bound. A bench driven from a separately compiled C program would give the rest.
- **A site card for the FFI workflow.** `deploy-site.yml` was not touched.
- **Skinning weights, blend shapes, vertex colour in the GPU streams.**
- **Per-instance bounds, sorting, LOD, GPU-driven culling** for `Instances`; ray casts against an
  instance list.
- **Holes in faces.** Faces are simple polygons.
- **More generators:** icosphere, cone, torus, and a cap on the total size of a request (the per-count
  cap does not bound the product).
- **Checked position writes** (choice 7).
- **A Blender licence rule for verbatim ports.** Open.

## Verification status

Sandbox, Linux x86_64, rustc 1.97.0, 2026-12-16. Built on `origin/main` `6e2ce71`. No CI run yet.

- **Tests:** the table above. `cargo test -p mid-geom` passes in full (118 lib tests, the seven
  integration suites, 0 doctests); the mesh tests also pass in a release build. `cargo check -p
  mid-physics` passes (it did not build on main before the `ffi` feature fix).
- **Hand mutation testing.** 22 mutants on `raycast.rs`, `instances.rs`, `gpu.rs`, `normals.rs`,
  `triangulate.rs` and `mesh.rs` (each applied, tested and restored). 15 were killed on the first
  pass. 7 survived. Four of them were real gaps and got a test, which killed them: a hit just behind the
  origin, `max_t` applied to the triangle and not only to the box, angle weighting of vertex normals,
  and a ray grazing a triangle under culling. Three are redundant checks left in as defence, and no test
  can tell them apart from the original: the upper bound on `u` (implied by `u + v <= 1` with
  `v >= 0`), the padding of the box in the ray-box test (the triangle test decides every result the box
  could change), and `area2 == 0.0` in `triangulate_polygon` (implied by the Newell normal being zero,
  which is checked just before).
- **Test bugs found by the tests:** see "Fixes and Problems".
- **`rustfmt`** is clean on the twelve new files. The older files of the crate are not formatted the same
  way and were not touched. **Clippy** (rustc 1.97, `--no-deps --all-targets`) reports nothing in
  `d3/mesh/`; the crate's older files have findings of their own (`ray3.rs`, `ffi.rs`, `rect.rs`).
  `cargo clippy` without `--no-deps` fails inside `mid-math` (deny-by-default `useless_attribute`
  errors), so it never reaches `mid-geom`.
- **Rust 1.75:** not compiled. The static toolchain could not be downloaded in the sandbox. The code was
  read for newer library calls (no `is_none_or`, `is_multiple_of`, `inspect_err`, `LazyLock`, chunk
  helpers or other post-1.75 items; `is_some_and` is 1.70) and uses none, and two clippy suggestions that
  would have needed them were rewritten instead.
- **Not verified:** CI; the scalar backend (`--features mid-math/force-scalar` does not build with `ffi`
  on, a problem in `mid-math/src/ffi/wide_float_avx2.rs`, found here and not fixed); `wasm32`, i686,
  NEON, macOS, Windows, Android, Miri; Callgrind; the C side; rustc 1.100.1 (the CI compiler); the
  `bench-geom` and `bench-geometry` benchmarks; and the new workflow `mid-geom-test.yml` was not
  dispatched.

### C API and benches, 2026-12-17 to 2026-12-18

Sandbox, Linux x86_64, rustc 1.97.0, gcc, clang and valgrind. Built on `origin/main` `4ea20f4` (checked
again on 2026-12-18; it had not moved). No CI run yet.

- **Tests:** `cargo test -p mid-geom` passes in full: 168 lib tests and the eight integration suites
  (`ffi_header` is new, 4 tests). `cargo test -p mesh-vs-crates` passes (9). `cargo check -p mid-physics -p
  mid-ecs -p mid-name` still passes with the new workspace member.
- **C program:** 156 checks pass against `libmid_geom.so` and `libmid_geom.a` with no compiler warnings,
  covering all 44 older by-value exports as well as the new API (no bug in the older exports turned up;
  `mid_transform_to_mat4` returning a 64-byte aligned struct by value works). **Valgrind** reports no
  memory error and "All heap blocks were freed", exit 0. Its first run found one definite leak, in the C
  test and not in the library (see "Fixes and Problems").
- **Header:** `mid_geom.h` compiles clean with gcc as C11, g++ as C++17 and clang as C11 under `-Wall
  -Wextra -pedantic -Werror`.
- **Hand mutation testing.** `ffi_mesh.rs`: 42 mutants, all killed (some by crash rather than by an
  assertion). The new `mid_instances_copy_matrices` body: 6 mutants (two swapped components, a dropped and an
  off-by-one capacity check, a skipped count, a NULL-buffer status), all killed. The header against the Rust
  source: 4 drift mutants (a dropped declaration, a dropped argument, a wrong status number, an extra
  declaration), all caught by `ffi_header.rs`. The comparison helpers: 11 mutants; 9 were killed at once and 2
  survived (a `>` for `>=` on the index bound, and the corner order inside `chunk3`), which got a test each
  and are killed now.
- **Results pipelines, end to end on local logs.** `mid_geom_ffi_results.py parse` and `summary` report 383
  checks, 0 failed, across 7 suites; a missing cargo binary, a C log without its closing line, a bad valgrind
  status and a missing cargo log each become a failed check. `bench_mid_geom.py selftest` passes; `check`
  passes on a current log of each of the three suites and fails, naming the missing variant, on an older
  log of the FFI bench (made before one variant was added).
- **Workflows.** All four new files parse as YAML, every `run:` step passes `bash -n`, the compile-check
  step of the FFI workflow was executed for real (5 `ok:` and `=== 0 check(s) failed ===`), and the summary
  and check steps of the three bench workflows were executed on local logs (the summaries are 20 to 50 KB, well
  under the 1024 KiB cap). `cargo bench --profile bench-nolto` builds a bench target.
- **Benches ran** in `--quick` mode in the sandbox, all three suites. Every setup assertion passed (same
  answer from both sides; the ray sets behave as named).
- **`rustfmt`** is clean on the new files (and was applied to the new bench files); **clippy** is clean on the
  new `mid-geom` files and, with CI's `-D warnings` flags, on `mesh-vs-crates`. The older files still have
  their own findings (`ffi.rs` and `rect.rs` unused imports).
- **Not verified:** CI, for any of `mid-geom-test.yml`, `mid-geom-ffi-test.yml`, `bench-mid-geom-mesh.yml`,
  `bench-mid-geom-ffi.yml` and `bench-vs-mesh-crates.yml` (none has been dispatched); full, non-quick bench
  runs, so no figure here is a result; Rust 1.75 (the new `mid-geom` files were read for newer library calls
  and use none, but `earcut` and `parry3d` have their own, newer toolchain floors, so `mesh-vs-crates` is
  outside the 1.75 promise by design); the scalar backend; `wasm32`, i686, NEON, macOS, Windows (and the
  header under MSVC), Android; Miri; AddressSanitizer and UBSan on the C test; Callgrind; a real ABI crossing
  from a separately compiled program on anything but x86-64 Linux; `cargo test --workspace` and the
  workspace clippy job with the new member; the existing `bench-geom` and `bench-geometry` workflows.

## CI and Workflows

- `.github/workflows/mid-geom-test.yml` (new): manual dispatch only. It runs `cargo test -p mid-geom`
  (unit, integration and doc tests), `cargo test -p mid-physics`, `rustfmt --check` on `d3/mesh/` and
  clippy filtered to `d3/mesh/` (both are reported and do not fail the run), a `wasm32-unknown-unknown`
  check, the tests on 32-bit x86, and the mesh tests in a release build. Every check runs; the last step
  fails the run if one failed. It reuses `scripts/parse_test_results.py`.
- **Not run yet.** The file was read back as YAML, the shell of its steps was syntax-checked with
  `bash -n`, and its parse and summary steps were run on local test logs (they work); it has not been
  dispatched.
- `.github/workflows/mid-geom-ffi-test.yml` (new, "mid-geom — FFI Tests"): manual dispatch only. Builds
  `mid-geom` as an rlib, a `cdylib` and a `staticlib`; runs the Rust FFI tests (`ffi_mesh::`, `tests/ffi.rs`,
  `tests/ffi_header.rs`); compiles `mid_geom.h` as C11 (gcc), C++17 (g++) and C11 (clang) with warnings as
  errors, and `test.c` against the `.so` and the `.a`; runs the C program against the `.so`, against the `.a`
  and under valgrind (`--error-exitcode=99 --leak-check=full --show-leak-kinds=definite
  --errors-for-leak-kinds=definite`); then parses everything with `scripts/mid_geom_ffi_results.py` into
  one job summary and an uploaded results JSON. Every step may fail on its own so the later ones still run;
  the last step fails the run if any check failed or none was collected.
- `.github/workflows/bench-mid-geom-mesh.yml` ("mid-geom — bench mesh"), `bench-mid-geom-ffi.yml`
  ("mid-geom — bench FFI") and `bench-vs-mesh-crates.yml` ("mid-geom — bench vs other crates"): manual
  dispatch only, with a `baseline_note` and a `profile` input (`bench`, or `bench-nolto`, which matters for
  the FFI bench: with LTO the optimiser can inline through the `extern "C"` boundary inside one binary, so
  `bench-nolto` is the run closer to a real cross-language call; dispatch both). Each runs
  `bench_mid_geom.py selftest`, then `cargo bench` for its target under `set -o pipefail`, then publishes
  `bench_mid_geom.py report` into the job summary (build output stripped, hard-capped at 900 KB), uploads the
  raw log and `target/criterion`, and ends with `bench_mid_geom.py check`, which fails the run if any group,
  variant or size has no result. `target/` is cached, so a later run prints criterion's own comparison to
  the previous one. They were generated from one template so they cannot drift apart. They are the only
  place real numbers come from.
- `.github/workflows/bench-geometry.yml` (changed): `cargo bench -p mid-geom` became `cargo bench -p
  mid-geom --bench geometry`, since `mid-geom` now has three bench targets (choice 28).
- **Not run yet.** None of the five geom workflows has been dispatched. Each was read back as YAML and had its
  shell syntax-checked; the steps that do not need GitHub's runner were run locally (see "Verification
  status").
- **A quirk of the results parser, not of this workflow.** `scripts/parse_test_results.py` does not match
  a test line that ends in `- should panic`, so a job summary can show one fewer test than cargo
  reports (`mid-physics` has one, `new_dynamic_rejects_non_positive_mass`). Pass or fail is not affected.

## Fixes and Problems

**`Ray3::intersect_capsule` missed the top dome** (2026-12-25, found when the editor began picking capsules with it). The end a
sphere hit belonged to was told by `core::ptr::eq(&cap_center, &capsule.base)`, which compares the address of a local copy and is
always false, so both ends were tested against the tip's axis with `<= 0`: that keeps the inner half of the top sphere and drops
its dome. A ray through the top dome alone returned `None`; the bottom dome worked by accident. Each end now carries its own
outward direction. `tests/ray.rs` gained a test of both domes and one that checks 600 random rays against capsules by walking
along the ray; both fail on the old code.

### `mid-geom` did not build: its `ffi.rs` needs `mid-math`'s `ffi` feature
`crates/mid-geom/src/ffi.rs` imports `mid_math::ffi::{CVec2, CVec3, CQuat, CMat4}`, but `mid-math`'s `ffi`
module is behind its `ffi` feature (off by default, `docs/RUST_AND_CRATE_GUIDELINES.md`, section 2) and
`mid-geom`'s dependency did not turn it on, so `cargo check -p mid-geom` failed on `main` with unresolved
imports. `mid-geom` now depends on `mid-math` with `features = ["ffi"]`, with a comment saying why. This
also unblocks `mid-physics`, which depends on `mid-geom`. Side finding, not fixed: with `ffi` on, the
scalar backend (`mid-math/force-scalar`) does not compile (`ffi/wide_float_avx2.rs` mixes the SSE2 and the
scalar `Vec3`), so `mid-geom` cannot be built on the scalar backend today.

### A random test whose generator was wrong
`random_star_polygons_cover_exactly_their_area` failed once (area 0.576 against 0.531, 7 points). The
generator sorted random points by angle around a centre, which is not always a simple polygon: when the
largest angular gap is at least pi the edges can cross. The clipper was right and the test was wrong. The
generator now skips samples with a gap of 2.8 radians or more, asserts with a segment-crossing check
that every polygon it feeds the clipper is simple, and requires more than 150 checked samples.

### A zero radius was mistaken for a pole
The first `revolve` treated a ring of radius 0 as a pole, so a NaN size (cleaned to 0) produced indices
out of range. It now takes an explicit `poles` flag: only the first and last profile points are poles; a
zero radius elsewhere stays a ring of coincident vertices.

### `Instances::clone` kept its id
`Instances` first derived `Clone`, so a clone had the same id as the original, against what its own doc
said. The test `clone_shares_until_edited_and_gets_a_new_id` caught it. `Clone` is written by hand now and
mints a new id, as `Mesh::clone` does.

### Test inputs on a triangulation diagonal
Several ray tests first aimed at the centre of a quad, which is exactly on the diagonal its two
triangles share, where the (not watertight) test may fall either way. The origins are now off every
centre line, and the L-shaped face uses points off the lines `x + y = 2` and `x = y`.

### A wrong expectation in the culling test
`visibility_against_a_box_frustum` expected an instance at z = 1.4 to be outside the identity frustum, but
a unit box centred there spans 0.9 to 1.9 and overlaps the cube that ends at 1. It sits at 1.6 now.

### A zero ray direction through the C API was a miss, not an error
`mid_mesh_raycast` first checked the direction with `(len_sq - 1.0).abs() > 1e-3`. `Ray3::new` lets a NaN
direction through when the input is zero, `len_sq` is NaN, and every comparison with NaN is false, so the
check passed and the call returned 0 (a miss) where -2 was meant. Found by the first run of the FFI tests
(`bad_rays_are_refused`). The test was right and the library was wrong. The check now reads
`!len_sq.is_finite() || (len_sq - 1.0).abs() > 1e-3`, which also satisfied clippy's
`neg_cmp_op_on_partial_ord`.

### Three wrong expectations in the first FFI tests
A hit at an exact `t == 4.0` came back as 4.0000005 (compared exactly; now approximately); a `max_t` of 4.0
sat exactly on the hit and became 4.001; and the culling expectation for a box of 0.7 either side is
`[0, 1, 2, 4, 5]`, not `[0, 1, 2, 4]`. All three were the tests, not the library.

### Valgrind found a leak, in the C test
`mid_instances_from_matrices(NULL, 0, &zero)` made a handle in `zero`; the same variable was then reused as
the out pointer of a call that was meant to fail. A failing call sets `*out = NULL`, so the first handle was
dropped unfreed: a definite leak. The library did exactly what it documents. The test now uses a
separate `refused` variable; the workflow comment records why.

### The results script matched no suite
`parse_test_results.py` turns `_` into `-` in the test-binary name (`ffi_header` appears as `ffi-header`), so
`mid_geom_ffi_results.py` could not find the suites it expected. It now compares through a small `norm()`.
A stray `scripts/__pycache__/` appeared from the import and must not be delivered.

### `mid_instances_copy_matrices` built a temporary list
The first version called `matrices_flat()` and copied the result into the caller's buffer, even for a size
query. The FFI bench showed it at about 1.7 times the Rust call at 100,000 instances. It now writes straight
into the buffer, does no work for a size query or a too-small buffer, and a test pins the layout to
`matrices_flat` with 16 distinct values per matrix.

### Two unfair variants in the FFI bench
`rust_copy` first looped over 3-float chunks while the `ffi` side did one bulk copy, so the Rust side looked
2.5 times slower; it is now one bulk copy. `ffi_cold` first returned each fresh handle for criterion to drop
later, so a batch of them stayed alive and the allocator paid in page faults (twice the time of the Rust
side); it now frees the handle inside the timed routine, as `rust_cold` drops its result.
`rust_flat_into` was added so `ffi_copy` has a Rust side that does not allocate.

### The triangle-ray set hit 18% of the time
The first `tri_rays` aimed each ray at a point near the triangle's centre, but the triangles are random and
about one unit across, so only 46 of 256 rays hit. Both libraries agreed, so the test passed, but the
micro-bench was mostly timing misses. Rays are now aimed at a random point of the triangle, moved sideways
by up to 0.5, and the test requires both outcomes to be common (more than a quarter hit, more than a quarter
miss).

### Two ray groups borrowed the criterion handle at once
The first `vs_crates.rs` opened the `ray_hit` and `ray_miss` groups together; `Criterion` can lend only one
group at a time. The groups now go through one `ray_group` function, one after the other.

### Clippy suggestions that needed Rust newer than 1.75
`manual_is_multiple_of` wants `is_multiple_of` (stable in 1.85). `from_triangles` now compares
`len / 3 * 3` with `len`, which says the same and builds on 1.75. `map_or(false, ..)` became
`is_some_and` (1.70).

---

The entries below are from the earlier pass over the crate and are kept as written.

### `d3/shapes/aabb.rs`, `d3/planes/frustum.rs`, `d3/transform/transform3d.rs`

All three files called `m.cols[c][r]` on a `mid_math::Mat4`. `Mat4`
has never stored a `cols` array; every backend (scalar, sse2, neon,
wasm, coresimd) stores four named `Vec4` fields instead: `x_axis`,
`y_axis`, `z_axis`, `w_axis`. `mid-math`'s own doc comment says this
storage changed from `[[f32; 4]; 4]` to the four named fields in an
earlier pass. These three call sites were never updated to match, and
nothing caught it because `mid-geom` was hidden behind `mid-math`'s own
unrelated compile failure (see `docs/mid-math.md`'s
`wide/float/avx2/vec3x8.rs` entry) until that failure was fixed. With
`mid-math` compiling again, these were the next thing blocking the
build, 21 real errors across the three files.

Fixed by switching every call site to the named fields. Where the
column and row were both compile-time constants (translation and
per-axis scale extraction in `aabb.rs`'s `transform` and
`transform3d.rs`'s `From<Mat4> for Transform`), this is a direct
one-to-one swap: `cols[3][0..2]` is `w_axis.x/.y/.z`, `cols[0][0..2]` is
`x_axis.x/.y/.z`, and so on. Column 0 is `x_axis` and so on all the way
through, confirmed against `Mat4::from_cols`'s own constructor, which
assigns its four `[f32; 4]` arguments to `x_axis`/`y_axis`/`z_axis`/
`w_axis` in that order.

Where the column and/or row were runtime loop variables
(`aabb.rs`'s 3x3 linear-part loop, `frustum.rs`'s row-extraction
closure), a small local closure picks the right named field by index
and then the right component of it. `Mat4::col()`/`Mat4::row()` exist
on the scalar backend and would have been a shorter fix, but they
aren't defined on sse2/neon/wasm/coresimd, so relying on them would
have broken again the moment this crate builds for anything other than
x86 scalar. The local closures use only the fields every backend has.

`mid-geom` had zero tests before this fix. Added 3 to
`d3/shapes/aabb.rs`: identity transform is a no-op, pure translation
shifts both corners equally, and non-uniform per-axis scale lands on
the right axis (this last one is the one that would have caught a
wrong column/row mapping immediately). `Frustum::from_mat4` and
`Transform::from<Mat4>` are still untested; flagging rather than
building out full coverage for the whole crate in this same pass.

`cargo test -p mid-geom --lib` passes 3/3. `mid-physics` (the only
other workspace crate depending on `mid-geom`) builds clean against
this fix.

Also noticed while in this crate, unrelated to the fix: 3 unused-import
warnings in `ffi.rs` (`Mat4`, `Vec2`, `Vec3`, `Frustum`) and in
`d2/shapes/rect.rs` (`EPSILON`). Pre-existing, not touched here.

---

### `d3/bvh.rs` (M0 addition for `mid-physics`)

Dynamic axis-aligned bounding-box tree (`DynamicBvh`, `BvhNode`, `NULL_NODE`) backing broadphase collision detection for `mid-physics` while remaining reusable for editor picking, culling, and spatial queries.

Decisions:
- Uses a flat `Vec<BvhNode>` arena with integer indices (`u32`, sentinel `NULL_NODE`) instead of heap-allocated pointers or `Box<Node>`, keeping memory contiguous and `#[forbid(unsafe_code)]`-friendly.
- Stores fattened AABBs (`DEFAULT_AABB_MARGIN`, `DEFAULT_VELOCITY_MULTIPLIER`) so small per-frame displacements avoid redundant remove/reinsert churn.
- `compute_overlap_pairs(&proxies, &mut stack, &mut pairs)` reuses caller-owned scratch vectors for zero-allocation broadphase updates.
- Exported flat from `crates/mid-geom/src/lib.rs` as `BvhNode`, `DynamicBvh`, and `NULL_NODE`.

Benchmarked against `parry3d::partitioning::Bvh` and `rstar::RTree` in `benches/physics-vs-crates/benches/vs_physics_crates.rs` (`broadphase_dynamic_overlap/{mid_geom_bvh,parry3d_bvh,rstar_rtree}/{256,1024}`).

### `d3/shapes/obb.rs` (M0 addition for `mid-physics`)

Oriented bounding box (`OBB`) primitive (`new`, `from_aabb`, `axes`, `corners`, `bounding_aabb`, `closest_point`) plus `capsule_intersects_aabb`.

Decisions:
- Kept inside `d3/shapes/` alongside `aabb.rs`, `sphere.rs`, and `capsule.rs`, and re-exported flat from `crates/mid-geom/src/lib.rs` (`OBB`, `capsule_intersects_aabb`).
- Provides the shared geometric foundation consumed by `mid-physics::collision` narrowphase without duplicating shape math across crates.

### M0 v2 packaging note

Added the repository-standard `NOTICE` header to both `d3/bvh.rs` and `d3/shapes/obb.rs` and documented them here alongside the existing `mid-geom` history. No existing `mid-geom` exports were removed or renamed.
