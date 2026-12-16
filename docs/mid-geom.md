# mid-geom

## Overview

Geometry for the engine: shapes, intersection tests, raycasting, planes and frustum culling, transforms,
and, since 2026-12-16, polygon meshes. Everything is CPU data. mid-geom depends on `mid-math` and on
nothing else, and nothing in it touches a GPU, a window or the ECS.

This doc covers the mesh module (`crates/mid-geom/src/d3/mesh/`) in full. The older parts of the crate
(`d2/`, the rest of `d3/`, `ffi.rs`) are still documented only by their Fixes and Problems entries at the
end; they are filled in when those files are next touched, per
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

Source: `crates/mid-geom/src/d3/mesh/` (twelve files, listed under "Modules"), the re-exports in
`crates/mid-geom/src/lib.rs` and `d3/mod.rs`, and the `ffi` feature fix in `crates/mid-geom/Cargo.toml`.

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
The `ffi` feature for `mid-math` (see "Fixes and Problems"), the flat re-exports of the mesh types, and
`pub mod mesh;`.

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

## Tests

115 in the mesh module, in the files they test. `mid-geom` has 118 lib tests (the other 3 were already
there) and 92 in its integration tests (`aabb` 21, `capsule` 12, `ffi` 6, `plane_frustum` 12, `ray` 14,
`shapes_2d` 18, `sphere` 9).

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

Randomised tests use a seeded generator, so a failure reproduces from its seed.

## Not built yet

- **An editing form of the mesh** (half-edge or BMesh style) and every operation on it: extrude, bevel,
  subdivide, merge, booleans, UV unwrapping, sculpt and paint. Later package; see Decisions.
- **Normal splitting by edge sharpness or angle.** Corner normals honour `sharp_face` only.
- **Tangents** (MikkTSpace, Apache-2.0 in Blender's tree; see "Blender reference and licence").
- **An acceleration structure** (BVH). Needed for many rays, large meshes and the physics broadphase.
- **A cached box on the mesh.** `raycast` recomputes it per call (see "Cost").
- **Draw calls, a mesh handle component and a render crate** (see "Where drawing and instancing belong").
- **A C API for meshes.** `ffi.rs` is untouched.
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

## CI and Workflows

- `.github/workflows/mid-geom-test.yml` (new): manual dispatch only. It runs `cargo test -p mid-geom`
  (unit, integration and doc tests), `cargo test -p mid-physics`, `rustfmt --check` on `d3/mesh/` and
  clippy filtered to `d3/mesh/` (both are reported and do not fail the run), a `wasm32-unknown-unknown`
  check, the tests on 32-bit x86, and the mesh tests in a release build. Every check runs; the last step
  fails the run if one failed. It reuses `scripts/parse_test_results.py`.
- **Not run yet.** The file was read back as YAML, the shell of its steps was syntax-checked with
  `bash -n`, and its parse and summary steps were run on local test logs (they work); it has not been
  dispatched.
- **A quirk of the results parser, not of this workflow.** `scripts/parse_test_results.py` does not match
  a test line that ends in `- should panic`, so a job summary can show one fewer test than cargo
  reports (`mid-physics` has one, `new_dynamic_rejects_non_positive_mass`). Pass or fail is not affected.

## Fixes and Problems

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
