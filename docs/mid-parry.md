# mid-parry

## Overview

`crates/mid-parry` is Mid Engine's vendored, Apache-2.0-licensed copy of `dimforge/parry` (`0.31.1`, upstream commit `b3c3584ce9be9bf6edb821fd7548b817087131ff`, Rust edition `2021`).

Why we vendored it: our M0/M1 benchmark run (`Physics Tests & Benchmarks vs Crates #2`) confirmed `mid-physics` already beats `rapier3d` and `avian3d` on rigid-body stacks and 64-body showers, while `parry3d`'s BVH broadphase is **2.6× faster at 256 bodies** (4.06 µs vs 10.45 µs) and **3.5× faster at 1,024 bodies** (25.51 µs vs 89.95 µs). Vendoring `parry` lets us adopt its mature BVH, GJK/EPA, SAT, convex-hull, trimesh, and TOI algorithms directly, trim external dependencies, expose C FFI bindings, and swap `glamx` → `mid-math` step by step.

**Apache-2.0 attribution**: `LICENSE` and `VENDOR_INFO.md` remain at `crates/mid-parry/`. Do not delete `LICENSE`.

## Step 1 Cleanup (`patch-mid-parry-rename-cleanup.mdix`)

Before applying `mid-parry-step1-seam-v1.tar.gz`, apply `.mdix/patches/patch-mid-parry-rename-cleanup.mdix`, which:
1. Deletes upstream non-code clutter from `vendor/parry/`: `ARCHITECTURE.md`, `CHANGELOG.md`, `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, `Claude.md`, `README.md`, `publish.sh`, `run_visual_examples.sh`, `rustfmt.toml`, `write_examples.sh`.
2. Moves `vendor/parry` → `crates/mid-parry` (preserving `LICENSE`, `VENDOR_INFO.md`, `Cargo.toml`, `src/`, and `crates/`).

## Step 1 Modules (Staged, Not Yet Wired Into `src/lib.rs`)

### `crates/mid-parry/src/math/mid_math_seam.rs`

Zero-`unsafe` compatibility types built strictly on `mid-math` (`Vec2`, `Vec3`, `DVec2`, `DVec3`, `Mat2`, `DMat2`, `Mat3`, `DMat3`, `Quat`, `DQuat`) covering the exact types `parry/src/math/mod.rs` takes from `glamx`:
- `Rot2` / `DRot2` (unit complex `(cos, sin)` 2D rotation)
- `Pose2` / `DPose2` (2D rigid isometry: `translation` + `rotation`)
- `Pose3` / `DPose3` (3D rigid isometry: `translation` + `Quat`/`DQuat`)
- `SymmetricEigen2` / `DSymmetricEigen2` (closed-form 2×2 eigendecomposition)
- `SymmetricEigen3` / `DSymmetricEigen3` (iterative Jacobi 3×3 eigendecomposition)
- Unit tests verifying orthogonality, inverse round-trips, and eigen reconstruction `Q * diag(λ) * Q^T ≈ A`.

### `crates/mid-parry/src/utils/either_compat.rs`

Zero-dependency drop-in replacement for the `either` crate (used in 18 files in `src/`). Implements `Either<L, R>`, combinators (`is_left`, `is_right`, `left`, `right`, `as_ref`, `as_mut`, `map_left`, `map_right`, `either`), `Iterator`, `Display`, and `Error`.

### `crates/mid-parry/src/utils/approx_compat.rs`

Zero-dependency drop-in replacement for `approx` (used in 9 files in `src/`). Implements `abs_diff_eq`, `relative_eq`, and `ulps_eq` for `f32` and `f64`.

## Step 2 Workspace Fold (`mid-parry-step2-workspace-v1.tar.gz`)

`crates/mid-parry/Cargo.toml` has been converted from a nested `[workspace]` into a direct Mid Engine workspace member (`name = "mid-parry"`, `[lib] name = "mid_parry"`, `path = "src/lib.rs"`) and registered in the root `Cargo.toml` `members` list.

- **No collision with crates.io `parry3d = "0.31"`**: naming the vendored crate `mid-parry` (without `[patch.crates-io]`) keeps `benches/physics-vs-crates` and `benches/mesh-vs-crates` benchmarking untouched upstream `parry3d 0.31` and `rapier3d 0.36`.
- **Lints kept explicit for now**: `crates/mid-parry/Cargo.toml` carries upstream's `unexpected_cfgs` and clippy lints inline instead of `[lints] workspace = true`, avoiding root `unsafe_code = "deny"` until Step 5 audits and feature-gates the 24 `unsafe` lines in `src/`.
- **Unblocked**: `crates/mid-parry` can now reference `mid-math`, `mid-collections`, and `mid-log` directly via relative path dependencies.
- **CI check**: `.github/workflows/check-vendor-parry.yml` now runs `cargo check -p mid-parry` and `cargo test -p mid-parry --lib` against the root workspace with `--no-default-features --features "dim3,f32,std,alloc"`.
- **Legacy subcrate wrappers**: `crates/mid-parry/crates/parry*` are no longer listed in any `[workspace]` and are ignored by Cargo while kept on disk as reference for integration tests/benches.

## Dependency-Reduction Roadmap

Measured usage across `src/` (344 `.rs` files):
- **Direct `glamx` imports**: only **8 / 344 files** (`lib.rs`, `math/mod.rs`, `bounding_volume/aabb.rs`, `bounding_volume/aabb_triangle.rs`, `partitioning/bvh/bvh_queries.rs`, `partitioning/bvh/bvh_tree.rs`, `utils/eigen2.rs`, `utils/eigen3.rs`).
- **Quick zero-dep kills**: `either` (18), `approx` (9), `thiserror` (4), `ordered_float` (2), `static_assertions` (1), `num_derive` (1), `ena` (1).
- **Replace with existing Mid Engine crates**: `foldhash` (2) & `slab` (2) → `mid-collections`; `log` (15) → `mid-log`.
- **Disabled by default in baseline check**: `spade`, `serde`, `rkyv`, `encase`, `obj`, `rayon`, `rstar`, `bytemuck`, `downcast-rs`.

## `unsafe` Posture (Feature-Gated With Safe Fallback)

Of the 28 lines flagged by the vendor audit, 3 are in `crates/parry3d/benches/common/macros.rs` and 1 is a doc comment — leaving **24 actual `unsafe` lines across 10 files in `src/`**. Per `docs/RUST_AND_CRATE_GUIDELINES.md` section 3:
- Keep `unsafe` only where justified (e.g., parallel BVH refit/insert in `partitioning/bvh/`).
- Document every block with `// SAFETY:`.
- Gate optional `unsafe` fast paths behind an explicit Cargo feature with a tested safe fallback.

## Next Steps

- **Step 2**: Convert `crates/mid-parry` from a nested `[workspace]` into a member crate referencing `mid-math = { path = "../mid-math" }` (and add `mid_math_seam.rs`, `either_compat.rs`, `approx_compat.rs` to `src/` with tests active in CI).
- **Step 3**: Swap `src/math/mod.rs` and the 8 direct `glamx` files onto `mid-math`, verifying parity tests on every module, then remove `glamx` once zero references remain.
- **Step 4**: Replace `foldhash`/`slab`/`log` with `mid-collections`/`mid-log`, replace `thiserror`/`ordered_float`/`static_assertions`/`num_derive`/`ena`, and add `feature = "ffi"` following `mid-geom::ffi`.
