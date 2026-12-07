# Blender and Unity as references: geometry, physics and animation

## Overview

On 2026-12-06 the maintainer asked for the Blender repository to be cloned and read, because it holds a
great deal that Mid Engine will need once `mid-geom`, `mid-physics` and `mid-anim` grow past their
first passes, with Unity as the second reference for the same three areas. This is the first document
of that series. It is mostly about Blender. The Unity part is short on purpose: only two Unity facts
were checked, and the rest is listed as not read yet.

This is reading and counting, not porting. No engine code changed and nothing was copied out of
Blender. The sizes below were counted by a script on one commit (see the method section), and function
bodies were mostly not read: the files named here were chosen from their names, their header comments
and their sizes, then spot-checked.

The first finding is not technical, and it comes before everything else: **Blender's own code is
GPL, and Mid Engine has no licence yet.** "The code is just sitting there to be used" is true of the
permissive libraries Blender vendors, and not true of Blender's own source in the way it was true of
Bevy's. The next section lays that out and ends with a stance this document uses until the
maintainer decides.

## Method and evidence levels

| Source | Version | What was read |
|---|---|---|
| `blender/blender` (the GitHub mirror) | `2c94f41`, 2026-12-05; `BLENDER_VERSION` 504, cycle alpha, so 5.4 alpha | A shallow clone (depth 1): 21,136 files checked out, 486 MB with the git data. `source/blender/` (`bmesh`, `blenlib`, `blenkernel`, `geometry`, `modifiers`, `animrig`, `depsgraph`, `simulation`, `ikplugin`, `makesdna`), `intern/` (`rigidbody`, `iksolver`, `itasc`, `opensubdiv`, `mikktspace`, `dualcon`, `slim`, `mantaflow`), `extern/` (`bullet2`, `mantaflow`, `quadriflow`, `curve_fit_nd`, `rangetree`), `COPYING`, `release/license/license.md` |
| `Mid-D-Man/mid-engine` | `5577e92` | `crates/mid-geom`, `crates/mid-physics/src/lib.rs`, `crates/mid-anim/src/lib.rs`, `docs/roadmap.md`, `docs/RUST_AND_CRATE_GUIDELINES.md`, `docs/bevy-file-adoption.md`, `docs/mid-nodes.md` |
| Unity Reference-Only License page | A stored copy retrieved 2026-12-01 | The licence text, as summarised by the fetch tool |
| Unity Physics manual (package 1.4, page for 1.4.7) | Fetched 2026-12-06 | The landing page, as summarised by the fetch tool |

Every claim carries one tag:

- **[src]** read in a file of the project named.
- **[measured]** counted by a script. The rules are below.
- **[doc]** stated in that project's own documentation.
- **[web]** read on a web page, as summarised by the fetch tool, not in a primary copy of the text.
- **[note]** this document's own reading or suggestion, not a fact about either project.
- **[gap]** searched for and not found, or not looked at yet.

Counting rules. Files are C and C++ (`.c .cc .cpp .h .hh .hpp .inl`), leaving out directories named
`tests` and files ending `_test.cc`. Lines are physical lines (`wc -l`), comments included. "DNA files"
are files that include a `DNA_` header, which is how Blender's serialised structs enter its code.
Licence is the SPDX line of each file; vendored libraries under `extern/` carry no SPDX lines, so
their licence is the one in that library's `README.blender`.

Not covered: rendering (Cycles, EEVEE, the GPU module), sculpting, Grease Pencil, the sequencer and
compositor, Python, the interface. Other Rust physics or animation libraries were not surveyed here
either. Both are separate passes if wanted.

## The licence gate

| Fact | Tag |
|---|---|
| Every file counted in `bmesh`, `geometry`, `animrig`, `blenkernel` and `depsgraph` carries `GPL-2.0-or-later` (148 of 148, 118 of 118, 41 of 41, 554 of 554, 126 of 126). `blenlib` has a few exceptions, listed below | [measured] |
| `COPYING` says: "Apart from the GNU GPL, Blender is not available under other licenses." | [src] |
| The third-party licence page says Blender as a whole is released under GPL 3.0 or later | [src] `release/license/license.md` |
| Mid Engine has no licence decision: no `LICENSE` file at the root, no `license` field in any crate, and the crate guidelines call it "a real decision still to make" | [doc] `docs/RUST_AND_CRATE_GUIDELINES.md`; [src] `ls` of the root at `5577e92` |
| `docs/bevy-file-adoption.md` judges Bevy files by two gates, external crates and internal prerequisites. It has no licence gate | [doc] |

What follows from that, in general terms and not as legal advice: putting Blender's GPL code, or a close
translation of it, into the engine makes the part that contains it a work that has to be distributed
under the GPL. Reading it to learn an algorithm and then writing an implementation from the algorithm is
a different act, though how close a close reading can get is a question for a lawyer, not for this
document. The permissive libraries inside Blender's tree do not have this problem, but they still carry
notice and attribution duties.

The permissive and weak-copyleft pieces inside Blender's tree, which are the only ones that could be
adapted today without deciding anything about the engine's licence:

| Piece | Where | Licence (source of the claim) | Size [measured] | Use |
|---|---|---|---|---|
| Bullet 3.07 | `extern/bullet2` | Zlib (`README.blender`); Blender's copy has one local change, "Fixed inertia" | 435 files, 139,535 lines | Rigid bodies and collision. Reading upstream Bullet is the better source for this, since Blender vendors it |
| Easing functions | `blenlib/BLI_easing.hh`, `intern/easing.cc` | BSD-3-Clause, "2001 Robert Penner" (file header) | 365 lines in the `.cc` | Keyframe easing, ten families |
| KD-tree | `blenlib/BLI_kdtree_new.hh`, `intern/kdtree.cc` | BSD-2-Clause (SPDX) | 915 lines | Nearest-point and range queries |
| MikkTSpace | `intern/mikktspace` | Apache-2.0 (SPDX, 4 files) | 1,316 lines | Tangent space for normal maps |
| curve_fit_nd | `extern/curve_fit_nd` | BSD-3-Clause (`README.blender`) | 9 files, 5,557 lines | Fitting cubic Béziers to point runs, with corner detection |
| Mantaflow | `extern/mantaflow` | Apache-2.0 (`README.blender`) | 114 files, 69,243 lines | Fluids; far off |
| QuadriFlow | `extern/quadriflow` | MIT (`README.blender`) | 160 files, 102,920 lines | Quad remeshing; far off |
| RangeTree | `extern/rangetree` | Apache-2.0 (`README.blender`) | 3 files, 1,136 lines | A small integer-range structure |
| tinygltf, ufbx | `extern/tinygltf`, `extern/ufbx` | MIT (`README.blender`) | 8,624 and 39,285 lines | File formats; later |
| iTaSC | `intern/itasc` | LGPL-2.1-or-later; 30 of its 83 files carry the tag, the rest have no SPDX line | 83 files, 15,533 lines | Inverse kinematics. Weak copyleft, so different duties from GPL, but still part of the licence decision |
| UV SLIM glue | `intern/slim` | MPL-2.0 in 10 of 21 files, GPL-2.0-or-later in 11 | 21 files, 3,003 lines | UV unwrapping; later |

**Stance used by this document until the maintainer decides** [note]: Blender's GPL code is read for
ideas and structure, and is not copied or closely translated. Pieces in the table above may be adapted
with their notices kept. Questions 1 to 3 at the end ask for the decision.

## How a Blender piece is judged

Three gates, in this order:

1. **Licence gate.** GPL, so ideas only for now; or permissive, so adaptable with attribution.
2. **Coupling gate.** How much of Blender's own world the code needs: serialised `DNA_` structs, the
   guarded allocator (`MEM_`), `blenlib` containers. The DNA counts in the tables are per file or per directory, as marked. It
   matters less than it did for Bevy, because Blender is C++ and the engine is Rust: nothing here is
   adopted as a file. The question is how much must be understood to re-derive the idea.
3. **Prerequisite gate.** What the engine must have first. For all three areas the answer is mostly
   the same: a mesh type, a collision shape set, a clip type, and for anything that touches entities,
   the hierarchy and transform pieces that already exist (`docs/mid-ecs-hierarchy.md`,
   `docs/mid-ecs-transform.md`).

## Summary

| Area | What to look at first | What to leave for later |
|---|---|---|
| Geometry | How `Mesh` stores topology as flat index arrays plus attribute columns, and shares them copy-on-write. The BVH and KD-tree. Exact predicates and the constrained Delaunay triangulation, when triangulation or booleans arrive | BMesh (an editing structure), OpenSubdiv, UV unwrapping, remeshing, the modifier stack |
| Physics | Bullet's shape and constraint list as a scope checklist, and the point cache idea for replay. Read upstream Bullet (Zlib) for collision | Cloth, hair, particles, boids, force fields, fluids |
| Animation | The Action, Layer, Strip and Slot model for multi-track clips and blending. Keyframe handles and the ten easing families. Dual quaternion and B-Bone skinning | Constraints, both IK solvers, drivers, shape keys, the dependency graph |

## Findings by area

### Geometry

| Piece | Where, and size [measured] | DNA includes [measured] | Licence | Verdict |
|---|---|---|---|---|
| Mesh storage and attributes | `makesdna/DNA_mesh_types.h`; `blenkernel/intern/mesh.cc` 2,272, `customdata.cc` 5,133, `attribute_storage.cc` 661, `blenlib/BLI_implicit_sharing.hh` 337 | 5 each in `mesh.cc` and `customdata.cc`; 320 of 554 files in `blenkernel` | GPL | Design reference. Read first |
| BMesh | `bmesh/`: 148 files, 84,755 lines; `bmesh_class.hh` 738, `bmesh_core.cc` 3,022, `tools/bmesh_bevel.cc` 8,485 | 21 of 148 files | GPL | Design reference for a later editing structure |
| Exact predicates, constrained Delaunay, booleans | `blenlib/intern/`: `math_boolean.cc`, `delaunay_2d.cc` 3,417, `mesh_intersect.cc` 3,138, `mesh_boolean.cc` 3,755 | 0 in `delaunay_2d.cc` and `mesh_boolean.cc` | GPL | Algorithm reference |
| BVH and KD-tree | `blenlib/intern/BLI_kdopbvh.cc` 2,399, `blenkernel/intern/bvhutils.cc` 812, `kdtree.cc` 915 | 0 in `BLI_kdopbvh.cc` and `kdtree.cc`; 2 in `bvhutils.cc` | GPL; the KD-tree is BSD-2-Clause | BVH is a design reference. The KD-tree may be adapted |
| Triangulation | `blenlib/intern/polyfill_2d.cc` 1,136, `polyfill_2d_beautify.cc` 489, `blenkernel/intern/mesh_tessellate.cc` 267 | 0 in `polyfill_2d.cc` | GPL | Algorithm reference |
| Decimation and remeshing | `bmesh/tools/bmesh_decimate_collapse.cc` 1,541, `bmesh_decimate_dissolve.cc` 578, `blenkernel/intern/mesh_remesh_voxel.cc` 755, `intern/dualcon` 11,345 | 0 in `intern/dualcon`; the rest not measured | GPL | Later |
| Subdivision surfaces | `intern/opensubdiv` 5,520 (a wrapper), `blenkernel/intern/subdiv_*.cc` | 0 in `intern/opensubdiv`; `subdiv_*.cc` not measured | GPL wrapper around Pixar's OpenSubdiv, which Blender builds as a dependency and does not vendor | Later |
| UV unwrapping and packing | `geometry/intern/uv_parametrizer.cc` 5,484, `uv_pack.cc` 2,492, `blenlib/intern/boxpack_2d.cc` 748 | 0 in `uv_parametrizer.cc` | GPL | Later |
| Tangent space | `intern/mikktspace` 1,316 | 0 | Apache-2.0 | May be adapted when normal maps arrive |
| Geometry operations and primitives | `geometry/`: 118 files, 44,795 lines (curves, primitives, `realize_instances.cc` 3,077, `join_geometries.cc` 282) | 17 of 118 files | GPL | Algorithm reference |
| Modifier stack | `modifiers/`: 108 files, 59,169 lines | 97 of 108 files | GPL | Model only; the most DNA-bound directory of the three areas |

**Mesh storage** [src]. A `Mesh` keeps topology as flat arrays: `vert_positions` (one `float3` per
vertex), edges as vertex index pairs (the `.edge_verts` attribute), `face_offsets` (where each face's
corners start), `corner_verts` and `corner_edges`. Four attribute domains (`vert_data`, `edge_data`,
`face_data`, `corner_data`) hold per-element columns as `CustomData`, and the struct also has an
`AttributeStorage` field next to them; which of the two is the future was not checked. Arrays are shared
between meshes copy-on-write through `ImplicitSharingInfo`, a user count that says whether an array may
be changed in place or must be copied first (`BLI_implicit_sharing.hh`). [note] This is the closest
thing in Blender to what `mid-geom` needs next: a structure-of-arrays mesh where attributes are columns
indexed by element, the same idea as an ECS column but indexed by vertex, edge, face or corner rather
than by entity. The copy-on-write part maps onto `Arc<[T]>` and `Arc::make_mut` in Rust.

**BMesh** [src]. A non-manifold boundary representation "designed to support advanced editing
operations", made of `BMVert`, `BMEdge`, `BMLoop` (a face corner) and `BMFace`. Edges are linked into a
cycle around each vertex (`v1_disk_link`, `v2_disk_link`) and the loops around an edge form a second
cycle (`radial_next`, `radial_prev`); a face is a circular list of loops. Two edges may join the same
two vertices while an edit is in progress. Blender keeps both forms and converts between them
(`bmesh_mesh_convert.cc`, 2,174 lines): flat arrays for evaluation, BMesh for editing. [note] The
pointer-linked design would be an index-linked one in Rust (a generational arena; `mid-collections` has
one). The editor does not need it until it edits mesh topology.

**Robust geometry** [src]. `math_boolean.cc` has `orient2d` and `incircle` in two forms: exact rational
arithmetic (`mpq`, from GMP, behind `WITH_GMP`, whose CMake description is "Enable features depending on
GMP (Exact Boolean)") and double-precision versions built on Jonathan Shewchuk's robust predicates, with
the file edited down to the functions needed. The constrained Delaunay code says its output "is also
useful for doing 2D intersection", because it detects intersections among its inputs. The boolean
interface (`geometry/GEO_mesh_boolean.hh`) has three solvers: `MeshArr`, an exact solver "based on the
Mesh Arrangements for Solid Geometry paper, by Zhou, Grinspun, Zorin, and Jacobson"; `Float`, "the
original BMesh floating point solver"; and `Manifold`, "the Manifold library fast robust floating point
solver", pinned at v3.5.2 in `build_files/build_environment/cmake/versions.cmake`. [note] The lesson that
carries over without any code: floating point predicates fail on near-degenerate input, so a triangulator
or boolean needs either exact predicates or a library that handles it. Whether Shewchuk's code can be
reused was not checked; its terms are in its own header.

**BVH** [src]. `BLI_kdopbvh.cc` is a k-DOP tree: `BLI_bvhtree_new(int maxsize, float epsilon, char
tree_type, char axis)`, and the cloth collision code builds its trees with `tree_type` 4 and `axis` 26
(`collision.cc`). The `BVHTree` struct comments `tree_type` as "type of tree (4 => quad-tree)", and a
note in `BLI_kdopbvh.cc` says "From OBB until 26-DOP --> all bounding volumes possible", so 26 is the
largest bound the tree supports. The header defines `USE_KDOPBVH_WATERTIGHT`. `bvhutils.cc` wraps a mesh in such a tree. [note] `mid-geom` has no
broadphase today (`docs/roadmap.md` lists it as a known gap waiting for `mid-physics`), and this is the
structure to read before building one.

**Triangulation** [src]. `polyfill_2d.cc` is ear clipping for single-boundary polygons; its own comment
says the simple version is `O(n^2)` and that "using a binary-tree reduces the complexity to `O(n log
n)`". `polyfill_2d_beautify.cc` then flips edges by an area-based "beauty" test
(`BLI_polyfill_edge_calc_rotate_beauty__area`).

**Decimation** [src]. `bmesh_decimate_collapse.cc` is an edge-collapse decimator using quadrics
(`BLI_quadric.hh`, 37 lines, with `quadric.cc` at 163), falling back to topology when the quadric cost is
"noise". Planar dissolve and un-subdivide are separate files.

**Geometry values** [src]. `GeometrySet` (`blenkernel/BKE_geometry_set.hh`, 846 lines in its `.cc`)
has a component type for each of seven kinds: mesh, point cloud, instances, volume, curve, edit hints
and Grease Pencil. [note] This is the one-type-for-all-geometry idea behind Geometry Nodes, and it is relevant to
the open `mid-nodes` design (`docs/mid-nodes.md`) more than to `mid-geom`.

### Physics

| Piece | Where, and size [measured] | DNA includes [measured] | Licence | Verdict |
|---|---|---|---|---|
| Rigid bodies | `intern/rigidbody`: 4 files, 1,808 lines (a C wrapper); `blenkernel/intern/rigidbody.cc` 2,520; Bullet in `extern/bullet2` | 0 in `intern/rigidbody` and `extern/bullet2`; 7 in `rigidbody.cc` | Wrapper GPL; Bullet Zlib | Read upstream Bullet. Use Blender's wrapper API as a scope checklist |
| Mass-spring cloth and hair | `simulation/`: `implicit_blender.cc` 2,345, `implicit_eigen.cc` 1,484, `SIM_mass_spring.cc` 1,366, `hair_volume.cc` 1,262; `blenkernel/intern/cloth.cc` 1,919 | 0 in `implicit_blender.cc`; 5 each in `SIM_mass_spring.cc` and `cloth.cc` | GPL | Later |
| Mesh collision | `blenkernel/intern/collision.cc` 1,752 | 5 | GPL | Algorithm reference, after a BVH exists |
| Soft bodies | `blenkernel/intern/softbody.cc` 3,534 | not measured | GPL | Later; read cloth first |
| Point cache | `blenkernel/intern/pointcache.cc` 3,954 | not measured | GPL | Design reference for replay |
| Particles, boids, force fields | `particle.cc` 5,764, `particle_system.cc` 5,102, `boids.cc` 1,803, `effect.cc` 1,423 | not measured | GPL | Later |
| Fluids | `blenkernel/intern/fluid.cc` 5,072; `intern/mantaflow` 6,280; `extern/mantaflow` | 1 file in `intern/mantaflow`; 0 in `extern/mantaflow` | Wrapper GPL; Mantaflow Apache-2.0 | Far off |

**Rigid bodies** [src]. The rigid body path goes through Bullet: `rb_bullet_api.cpp` includes
`btBulletDynamicsCommon.h` and its API header `RBI_api.h` is the whole surface Blender uses. That
surface is a useful scope list for `mid-physics`. Shapes: box, sphere, capsule, cone, cylinder, convex
hull, triangle mesh, GImpact mesh and compound. Constraints: point, fixed, hinge, slider, piston, motor,
and three six-degree-of-freedom kinds (plain, spring, spring2). In the kernel, `rigidbody.cc` owns the
world, the objects and constraints, a cache reset on change, the transform sync back to objects
(`BKE_rigidbody_sync_transforms`) and the step (`BKE_rigidbody_do_simulation`). [note] The engine's
current `mid-physics` is a semi-implicit Euler integrator and states that collision is waiting on
`mid-geom`'s gaps (`crates/mid-physics/src/lib.rs`), so the order is a broadphase, then narrowphase
shapes, then contacts and constraints. Blender does not show how to write a rigid body solver,
because it hands that to Bullet.

**Cloth** [src]. `implicit_blender.cc` is an implicit integrator on a sparse matrix of 3 by 3 blocks,
solved by a filtered conjugate gradient (`cg_filtered`, 100 iterations at most, epsilon 0.0001), with a
parallel threshold of 1,024 vertices (`CLOTH_PARALLEL_LIMIT`). `implicit_eigen.cc` is an alternative
using Eigen; a header switch picks one (`IMPLICIT_SOLVER_BLENDER` is defined and
`IMPLICIT_SOLVER_EIGEN` is commented out in `implicit.h`). No literature reference was found in the
file's header, so no lineage is claimed here.

**Point cache** [src]. `BKE_pointcache.h` has seven cache types: soft body, particles, cloth, smoke
domain, smoke high resolution, dynamic paint and rigid body. A change calls
`BKE_rigidbody_cache_reset`. [note] Caching each frame's result and discarding it on change is the
shape of a replay or scrubbing feature, and `docs/roadmap.md` already ties `mid-physics` to a fixed 60
Hz step and to `mid-net` determinism.

### Animation

| Piece | Where, and size [measured] | DNA includes [measured] | Licence | Verdict |
|---|---|---|---|---|
| Actions, layers, strips, slots | `animrig/`: 41 files, 14,962 lines; `ANIM_action.hh` 2,008, `intern/action.cc` 3,154, `intern/evaluation.cc` 372 | 25 of 41 files; `ANIM_action.hh` 2, `action.cc` 4, `evaluation.cc` 0 | GPL | Design reference. Read first |
| Keyframes and F-curves | `blenkernel/intern/fcurve.cc` 2,754, `animrig/intern/fcurve.cc` 719; `DNA_curve_types.h`, `DNA_curve_enums.h` | 3 in `fcurve.cc`, 1 in `animrig/intern/fcurve.cc` | GPL | Design reference |
| Easing | `blenlib/intern/easing.cc` 365 | 0 | BSD-3-Clause | May be adapted |
| Curve fitting | `extern/curve_fit_nd` 5,557 | 0 | BSD-3-Clause | May be adapted when keyframe reduction is wanted |
| Drivers | `blenkernel/intern/fcurve_driver.cc` 1,441, `blenlib/intern/expr_pylike_eval.cc` 1,072 | 4 in `fcurve_driver.cc`; 0 in `expr_pylike_eval.cc` | GPL | Later |
| Armature, pose, skinning | `armature.cc` 3,670, `armature_update.cc` 1,066, `armature_deform.cc` 747, `animrig/intern/pose.cc` 487, `bone_collections.cc` 1,625 | 7 in `armature_deform.cc` | GPL | Design and algorithm reference |
| Constraints | `blenkernel/intern/constraint.cc` 6,973 | 14 | GPL | Later, the small ones first |
| Inverse kinematics | `intern/iksolver` 11 files, 3,389 lines; `intern/itasc` 83 files, 15,533; `ikplugin/` 7 files, 2,980 | 0 in `iksolver` and `itasc` | GPL; iTaSC LGPL | Later |
| NLA | `blenkernel/intern/nla.cc` 2,838, `animrig/intern/nla.cc` 251 | 3 in `nla.cc` | GPL | Later |
| Shape keys and vertex groups | `blenkernel/intern/key.cc` 1,947, `deform.cc` 1,852 | 7 in `key.cc` | GPL | After a mesh exists |
| Dependency graph | `depsgraph/`: 126 files, 25,780 lines | 59 of 126 files | GPL | Concept only |

**Actions** [src]. The header comment of `ANIM_action.hh` says an `Action` "broadly consists of four
things": Layers, which contain Strips; Strips, which reference StripData; StripData, of which keyframe
data is "currently the only" type; and Slots, "used as identifiers for subsets of animation data within
StripData items". A `Channelbag` holds one slot's F-curves, and `evaluation.cc` blends layer results by
layer weight and mix mode (`blend_layer_results`). [note] This is the best-documented template for what
`crates/mid-anim/src/lib.rs` lists as deferred ("Multi-track clips" and "blending"): one clip that can
drive several targets, and layers that mix. The reason to read it before designing `mid-anim`'s clip type
is that the slot idea separates "what animation data exists" from "which object it applies to", which a
flat list of tracks does not.

**Keyframes** [src]. A `BezTriple` holds `vec[3][3]` (the left handle, the key and the right handle), an
`ipo` field that is the interpolation mode "for segment from this BezTriple to the next", and two handle
types `h1`, `h2`: `HD_FREE`, `HD_AUTO`, `HD_VECT`, `HD_ALIGN` and `HD_AUTO_ANIM`, which the source
comments as "auto-clamped handles for animation". The interpolation modes (`DNA_curve_enums.h`) are
constant, linear, Bézier, and ten easing families (back, bounce, circ, cubic, elastic, expo, quad,
quart, quint, sine), and `BLI_easing.hh` implements those ten as plain functions of `(time, begin,
change, duration)`. F-curves also carry modifiers: cycles, envelope, filter, function generator,
generator, limits, noise, Python, smooth and stepped (`FMODIFIER_TYPE_*`). [note] `mid-anim` today
samples one Catmull-Rom track (`Track<T>`); per-key interpolation and handles are the first real
difference a modeller or animator would notice.

**Drivers** [src]. `BLI_expr_pylike_eval.hh` is an expression evaluator for Python-like syntax with an
opaque pre-parsed form (`ExprPyLike_Parsed`) and status codes for division by zero, math errors and
invalid expressions. [note] Parse once and evaluate many times, without running a script engine, is the
property worth keeping in mind if the engine ever wants expressions in data.

**Skinning** [src]. `armature_deform.cc` has envelope falloff (`bone_envelope_falloff`), B-Bone segment
deformation matrices (`bbone_deform_mats`, with `bbone_segments + 2` entries) and a dual quaternion mixer
(`BoneDeformDualQuaternionMixer`). [src] `mid-math` already has a dual quaternion type, `DualQuat`
(`crates/mid-math/src/f32/dual_quat.rs`, 250 lines), whose header describes "rigid body skinning with
dual-linear blending" and cites Kavan et al., so the math side of that mixer exists. (Not to be confused
with `DQuat`, which is the double-precision quaternion.) [note] Whether the engine needs a dual quaternion
skinning path at all is a question for when it has a skinned mesh.

**Constraints and IK** [src]. `DNA_constraint_types.h` names 31 `CONSTRAINT_TYPE_` values, including a
NULL and a DEPRECATED marker, so about 30 real ones: copy location, rotation and scale, limits,
track-to, damped track, child-of, stretch-to, spline IK, shrinkwrap and others. Blender has two IK
solvers. `intern/iksolver` is a Jacobian-based solver whose segments "always point along the y-axis"
(`IK_QSegment.h`), with a 2001 to 2002 copyright header, and `intern/itasc` is a larger task-based solver
with `WDLSSolver` and `WSDLSSolver` files; `ikplugin/` has a plugin for each. The engine's own choice of
solver (a Jacobian one, CCD, FABRIK) was not surveyed here.

**Dependency graph** [src]. `DEG_depsgraph.hh` says the graph "tracks relations between various pieces
of data" and is used "to determine the set of operations need to ensure that all data has been correctly
evaluated in response to changes", and that evaluation schedules the tagged operations so that the
dependency constraints hold. It has copy-on-write evaluation code (`deg_eval_copy_on_write.cc`) and backups of animation and
modifier runtime state (`deg_eval_runtime_backup_*.cc`). [note] `mid-ecs` already has a labelled schedule with
ambiguity detection and change ticks (`docs/research-ecs-comparison.md`), so this is the same problem
solved with a different data model, and worth a read when `Changed<T>` has to drive animation or physics
re-evaluation.

**Naming** [src]. Blender makes names unique by renaming (`BLI_uniquename` in `BLI_string_utils.hh`),
which is the opposite choice to `mid-name`, where equal names are allowed and a path takes the first
match (`docs/mid-nodes.md`, N3, and gap 4 in `docs/research-ecs-comparison.md`). Noted here only because
names will matter again for bones and clips.

## Unity

Unity is closed source, and the two things checked are about how it can be used as a reference.

- **The C# layer is published under a reference-only licence.** The Unity Reference-Only License lets a
  person "reproduce and use the Software for Reference Purposes only", defined on the page as
  "inspecting functionality to understand or improve performance" of the person's Unity Engine projects;
  "no other distribution or modification of the Software is permitted", and it does not grant a right to
  build other software with it. [web] (A stored copy dated 2026-12-01; the licence text itself was not
  read.) [note] Reading the published Unity C# source to design Mid Engine looks outside those terms, because
  Mid Engine is not a Unity project; this is a reading of a summary, not legal advice. The safer reference is Unity's public manual and scripting
  API pages, which describe behaviour and API shape.
- **Unity Physics, the DOTS package, is described** as a "deterministic rigid body dynamics system and
  spatial query system" (manual for package 1.4, page for 1.4.7). [web] The page says nothing about the
  package's source or licence. [gap]

Not read yet [gap], and listed so the next pass starts from something: the `Mesh` API and its vertex
attribute layout; `Rigidbody`, colliders, joints and the fixed-update step; `AnimationClip`, `Animator`
and the Playables graph; the Animation Rigging package. Each would be read from the manual and scripting
API, for API shape and vocabulary rather than internals.

## What the engine has today

| Crate | Size | State | Source |
|---|---|---|---|
| `mid-geom` | 1,581 lines in `src` | 2D and 3D shapes (circle, rect, sphere, AABB, capsule), rays, a plane and frustum, 2D and 3D transforms, and a C API. No mesh, no broadphase, no OBB | [measured]; `docs/roadmap.md` |
| `mid-physics` | 161 lines | `RigidBody` and a linear semi-implicit Euler step. No angular motion, no collision, not wired into `mid-ecs` | [src]; `docs/roadmap.md` |
| `mid-anim` | 144 lines | `Track<T>` sampled with Catmull-Rom. No clip, no blending, not wired to anything | [src]; `docs/roadmap.md` |
| `mid-ecs` hierarchy and transform | built | `ChildOf`, `Children`, local to global transform | `docs/mid-ecs-hierarchy.md`, `docs/mid-ecs-transform.md` |
| `mid-nodes` | not started | Open design | `docs/mid-nodes.md` |

## Gaps this could fill, in the order the engine will meet them

These follow the roadmap's own triggers, and are proposals, not decisions [note].

1. **Collision for `mid-physics`**: a BVH and a broadphase, then OBB and capsule tests, then contacts.
   Blender's BVH and Bullet's shape list are the references.
2. **Keyframe interpolation and clips for `mid-anim`**: per-key interpolation modes with Bézier handles
   and the ten easing families, then the Action, Layer and Slot split for multi-track clips and blending.
3. **A mesh type for `mid-geom`**: flat index arrays with attribute columns and copy-on-write sharing,
   before any mesh algorithm. Triangulation and normals come after it, tangents when normal maps arrive.
4. **Later**: skinning and constraints, IK, shape keys, cloth, remeshing, UV unwrapping.

## Questions for the maintainer

1. **Licence.** Which of these? (a) Leave the engine's licence open and treat Blender's GPL code as
   read-only, adapting only the permissive pieces in the table above, with notices. (b) Choose a
   GPL-compatible licence for the engine, which would allow ports from Blender at the cost of every user
   of the engine having to accept the GPL. (c) Decide per crate. Until answered, this document follows (a).
2. **If (a): how close may a reading get?** Is "read, close the file, write it from the idea" the rule,
   or should anything written with a Blender file open in another window be avoided?
3. **Do the permissive pieces go in?** The easing functions, the KD-tree and MikkTSpace are small and
   fit the engine's three areas. Should a later pass adapt them, with the notice kept, or hand-roll them
   under the policy in `CONTRIBUTING.md` of hand-rolling first?
4. **Mesh storage.** Is a Blender-style structure of arrays with attribute domains the right first mesh
   for `mid-geom`, or should the first mesh be a plain indexed triangle list, with attributes later?
5. **Unity.** Is the manual and scripting API enough as the Unity reference, given the reference-only
   licence on its C# source?
6. **Order.** Which area first once the ECS gaps are done: physics (collision), animation (clips), or
   geometry (a mesh)? The ranking above follows the roadmap's triggers, not a decision.

## Also seen, not covered

Measured and not read: `source/blender/nodes` (725 files, 167,272 lines, 196 DNA files) and `functions`
(38 files, 11,740 lines, no DNA files), the Geometry Nodes layer and its value and field system, which
bears on `mid-nodes`; `makesdna` (108 files, 51,623 lines), `makesrna` (133 files, 205,603 lines) and
`blenloader` (38 files, 58,127 lines), Blender's serialised struct layer and the reflection layer over it
(the counterparts of `mid-reflect` and the scene file), which bears on versioning and saved scenes. All of
it is GPL-2.0-or-later by the SPDX lines. [measured]

## Updating this doc

The Blender clone was shallow (`--depth 1`) and lives outside the engine repository, at
`/home/claude/blender/blender` in the session that wrote this; a later session has to clone again. When a
piece here is picked up, add the file, its size and its licence to this document's table first, so the
licence gate is answered where the next reader looks. When the licence question is decided, update the
gate section and drop the stance paragraph.

## Sources

- Blender: `COPYING`, `release/license/license.md`, `release/license/licenses.json`,
  `build_files/build_environment/cmake/versions.cmake`, `source/blender/blenkernel/BKE_blender_version.h`.
- Geometry: `source/blender/bmesh/bmesh.hh`, `bmesh_class.hh`; `makesdna/DNA_mesh_types.h`;
  `blenlib/BLI_implicit_sharing.hh`, `BLI_kdopbvh.hh`, `intern/math_boolean.cc`, `BLI_math_mpq.hh`,
  `BLI_delaunay_2d.hh`, `intern/polyfill_2d.cc`, `intern/easing.cc`, `intern/kdtree.cc`;
  `geometry/GEO_mesh_boolean.hh`; `blenkernel/BKE_geometry_set.hh`, `intern/collision.cc`;
  `bmesh/tools/bmesh_decimate_collapse.cc`; `intern/mikktspace/README.md`; `extern/curve_fit_nd/README.blender`.
- Physics: `intern/rigidbody/RBI_api.h`, `rb_bullet_api.cpp`; `extern/bullet2/README.blender`;
  `source/blender/blenkernel/intern/rigidbody.cc`, `BKE_pointcache.h`; `simulation/intern/implicit_blender.cc`,
  `implicit.h`.
- Animation: `animrig/ANIM_action.hh`, `animrig/intern/evaluation.cc`; `makesdna/DNA_curve_types.h`,
  `DNA_curve_enums.h`, `DNA_anim_types.h`, `DNA_constraint_types.h`; `blenlib/BLI_easing.hh`,
  `BLI_expr_pylike_eval.hh`, `BLI_string_utils.hh`; `blenkernel/intern/armature_deform.cc`;
  `intern/iksolver/intern/IK_QSegment.h`; `depsgraph/DEG_depsgraph.hh`, `intern/eval/`.
- Unity: [Unity Reference-Only License](https://unity.com/legal/licenses/unity-reference-only-license);
  [Unity Physics manual, package 1.4](https://docs.unity3d.com/Packages/com.unity.physics@1.4/manual/index.html).
- mid-engine: `crates/mid-geom/src/`, `crates/mid-physics/src/lib.rs`, `crates/mid-anim/src/lib.rs`,
  `docs/roadmap.md`, `docs/RUST_AND_CRATE_GUIDELINES.md`, `docs/bevy-file-adoption.md`,
  `docs/mid-nodes.md`, `docs/research-ecs-comparison.md`.
