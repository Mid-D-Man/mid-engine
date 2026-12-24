# mid-parry (Vendored `dimforge/parry` Refactor Plan)

## Overview

`mid-parry` (staged first under `vendor/parry` via `.github/workflows/vendor-crate.yml`) is Mid Engine's vendored copy of `dimforge/parry` (`Apache-2.0`, Rust edition `2021`). The goal is to own the complex geometry and collision-detection algorithms directly inside `mid-engine` so we can optimize, extend, add C FFI bindings, and incrementally replace `glamx` with `mid-math` one module at a time without breaking builds along the way.

**Apache-2.0 attribution rule**: Always preserve upstream `LICENSE`, `NOTICE`, and copyright headers inside `vendor/parry` (or `crates/mid-parry`) and record modifications in `VENDOR_INFO.md` / this doc.

## Measured Upstream Footprint (`dimforge/parry` HEAD)

Measured directly against the cloned `dimforge/parry` source tree (`src/`):

| Module | Files | Total Lines | Key Contents |
|---|---:|---:|---|
| `query/` | 152 | 26,535 | GJK/EPA, SAT, contact manifolds, raycasts, shapecasts, TOI/CCD |
| `shape/` | 38 | 21,340 | `TriMesh`, `HeightField`, `ConvexPolyhedron`, `Capsule`, `Cylinder`, `Cone`, `Compound` |
| `transformation/` | 60 | 13,454 | Convex hulls, VHACD convex decomposition, voxelization, slicing, triangulation |
| `partitioning/` | 13 | 6,847 | Wide SIMD BVH, refit, binned/PLOC build, `Qbvh` |
| `utils/` | 32 | 4,849 | Sorted pairs, hashing, geometry helpers |
| `mass_properties/` | 14 | 3,055 | Inertia tensor and mass calculations for shapes/meshes |
| `bounding_volume/` | 31 | 2,774 | `Aabb`, `BoundingSphere`, bounding volume traits |
| `math/` | 2 | 468 | Thin re-export seam over `glamx` (`Vec2`/`Vec3`/`Vec3A`/`Vec4`, `Mat2`/`Mat3`, `Pose2`/`Pose3`, `Rot2`/`Rot3`, `SymmetricEigen2`/`3`, `IVec2`/`3`) |

Totals: `src/` = **344 files, 42,197 code LOC (79,527 total lines)**; `crates/parry3d` = **85 files, 8,912 code LOC**; `crates/parry2d` = **47 files, 2,962 code LOC**.

### Non-engine dependencies to track during refactor

Core/required dependencies in `parry3d`: `glamx`, `simba`, `either`, `bitflags`, `num-traits`, `num-derive`, `arrayvec`, `approx`, `log`, `ordered-float`, `thiserror`, `static_assertions`, `foldhash` (plus optional `spade`, `slab`, `smallvec`, `hashbrown`, `indexmap`, `downcast-rs`, `rayon`, `rstar`, `obj`, `ena`, `serde`, `serde_arrays`, `rkyv`, `bytemuck`, `encase`).

## `unsafe` Posture (Feature-Gated with Safe Fallback)

Per Mid Engine's updated `docs/RUST_AND_CRATE_GUIDELINES.md` (section 3), **"avoid `unsafe`" means avoid it unless justified — never "zero `unsafe` at all costs."** Every `unsafe` fast path in vendored code must:
1. Carry a `// SAFETY:` comment explaining the invariant it relies on.
2. Sit behind a dedicated Cargo feature (e.g., `unsafe-fast-bvh` or `unsafe-simd`) with a **safe fallback implementation** compiled and tested in CI when the feature is off.

Measured `unsafe` surface in `parry/src` (**25 hits across 10 files**):
- `partitioning/bvh/bvh_refit.rs` (13) — raw pointers for parallel refit
- `partitioning/bvh/bvh_insert.rs` (2) — raw pointer node access
- `partitioning/bvh/bvh_tree.rs` (2) — `transmute` helper
- `shape/triangle.rs` (2)
- `shape/polyline.rs` (1), `shape/segment.rs` (1), `shape/tetrahedron.rs` (1), `shape/trimesh.rs` (1)
- `utils/as_bytes.rs` (1), `utils/sorted_pair.rs` (1)

## Incremental Refactor Plan (`glamx` -> `mid-math`)

Do **not** rip out `glamx` in one shot. Keep both dependencies compiling side by side and remove `glamx` only after zero references remain:

1. **Vendor cleanly** — run `.github/workflows/vendor-crate.yml` (`https://github.com/dimforge/parry` -> `vendor/parry`, `commit_mode: commit_branch` or `dry_run_artifact`).
2. **Keep it building untouched** — wire as a workspace member (or standalone path crate first) with `VENDOR_INFO.md` and Apache-2.0 `LICENSE` intact, and gate `unsafe` paths behind a Cargo feature with safe fallbacks.
3. **Add conversion boundary (`math/mid_math_compat.rs`)** — lossless `From`/helper conversions between `glamx` types and `mid-math` (`Vec3`, `DVec3`, `Quat`, `Mat3`, `Mat4`), plus `#[cfg(test)]` parity checks.
4. **Add missing `mid-math` primitives as needed** — e.g., `SymmetricEigen2`/`3`, `Pose2`/`Pose3` (or `mid-geom::Transform`), `IVec2`/`IVec3` helpers, and deterministic math hooks needed by `mid-parry`.
5. **Migrate module by module** (keeping tests green after every step):
   - `bounding_volume/` -> reuse or interoperate with `mid_geom::AABB` / `Sphere`
   - `utils/` -> minimal cleanups & feature-gated `unsafe`
   - `partitioning/` -> evaluate against `mid_geom::DynamicBvh`
   - `shape/` -> align primitives with `mid_geom` (`AABB`, `OBB`, `Sphere`, `Capsule`)
   - `mass_properties/`
   - `query/` (highest value: GJK/EPA, SAT, manifolds, TOI/CCD, ray/shapecast)
   - `transformation/` (convex hull, VHACD, slicing)
6. **Drop `glamx` (and `simba` if unused)** only after every module compiles cleanly on `mid-math` alone.
7. **Expose C FFI surface** behind `feature = "ffi"` following Mid Engine's existing `mid-geom::ffi` / `mid-math::ffi` pattern.

## Coexisting With `mid-geom`

Two clean options remain open as migration proceeds (pick per module rather than forcing everything into one crate upfront):
- `mid-geom` depends on `mid-parry` for heavy queries (`TriMesh` BVH, GJK/EPA, convex hulls, VHACD) while keeping lightweight shapes/transforms/FFI fast.
- Or `mid-parry` depends on `mid-geom` for core primitives (`AABB`, `OBB`, `Sphere`, `Capsule`, `Transform`) so zero duplicate shape definitions survive after the refactor.

## Running the Reusable Vendoring Workflow

Place `.github/workflows/vendor-crate.yml` in `.github/workflows/` (kept outside `mdix-scaffold` tarballs). It works for **any** `https://` repo, supports choosing a branch/tag/SHA, subpath, destination directory, license copying, extra stripping, and defaults safely to `dry_run_artifact` (or `commit_branch` to open a `vendor/<slug>-<sha>` branch without touching `main`).
