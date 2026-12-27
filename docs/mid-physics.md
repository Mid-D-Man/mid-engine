# mid-physics

## Overview

`mid-physics` is Mid Engine's deterministic M1 rigid-body physics crate (`#![forbid(unsafe_code)]`). It depends only on `mid-math` and `mid-geom` — no external physics or ECS dependencies — so gameplay simulation remains self-contained, predictable, and safe on constrained mobile hardware (`armv7` / Galaxy A13) as well as desktop x86_64.

Key architectural boundaries:
- **Subfolder organization**: domain code is split cleanly into `math/`, `body/`, `collision/`, `solver/`, and `world/`, with flat re-exports in `src/lib.rs`.
- **Decision Gate kept open**: `ContactSolver` abstracts contact resolution so both `TgsSoftSolver` (substepped soft constraints) and `PgsSolver` (Projected Gauss-Seidel + Baumgarte/slop relaxation) can be benchmarked and tested side by side before committing to one gameplay solver.
- **LWC & fixed-point seam**: gameplay math uses `SimScalar = f32` behind the `Real` trait with `DVec3::to_view_relative` (`world_to_sim_origin`) shifting large-world coordinates into local simulation space. M3 can implement `Real` for `mid_math::fixed` types once integer `sqrt`, trig, `FixedQuat`, and `FixedMat3` helpers exist.
- **Cosmetic isolation**: jiggle physics and 3D muscle/soft-tissue bulge live in a separate client-side `jiggle_core` crate and never run inside deterministic gameplay physics ticks.

## Source Tree

```text
crates/mid-physics/src/
├── lib.rs
├── math/
│   ├── mod.rs
│   └── real.rs
├── body/
│   ├── mod.rs
│   └── rigid_body.rs
├── collision/
│   ├── mod.rs
│   ├── collider.rs
│   └── narrowphase.rs
├── solver/
│   ├── mod.rs
│   ├── traits.rs
│   ├── position.rs
│   ├── pgs.rs
│   └── tgs_soft.rs
└── world/
    ├── mod.rs
    └── physics_world.rs
```

## Modules

### `lib.rs`

Crate root enforcing `#![forbid(unsafe_code)]`, declaring the five domain modules (`body`, `collision`, `math`, `solver`, `world`), and re-exporting the public M1 API flat at the crate root.

Also hosts the crate's inline unit tests (7 tests):
- `static_body_never_moves` — verifies static bodies stay pinned across 120 `TgsSoftSolver` ticks.
- `sphere_rests_above_floor_for_both_solvers` — verifies both `TgsSoftSolver` and `PgsSolver` settle a sphere cleanly above the floor.
- `identical_runs_are_bit_deterministic` — checks bit-exact `f32::to_bits` parity across two 180-tick box-stack runs.
- `off_center_impulse_produces_angular_velocity` — checks torque/angular velocity integration from off-center impulses.
- `calm_body_eventually_sleeps` — verifies resting bodies enter sleep and update `PhysicsStats::sleeping_bodies`.
- `sim_scalar_and_lwc_shift_work` — exercises the `SimScalar` alias and `world_to_sim_origin`.
- `dynamic_body_rejects_zero_mass` — `#[should_panic]` guard on invalid dynamic mass.

### `math/mod.rs` & `math/real.rs`

Defines the `Real` scalar parity trait (implemented for `f32` and `f64`), the active `SimScalar = f32` type alias, and `world_to_sim_origin(world_pos: DVec3, sim_origin: DVec3) -> Vec3`.

Decisions:
- Keeping `SimScalar` as a concrete alias (`f32`) avoids infecting every struct and solver inner loop with generic parameters during M0/M1 while preserving a clear switch point for M3 fixed-point rollback.
- `world_to_sim_origin` delegates directly to `mid_math::DVec3::to_view_relative` so large-world coordinate shifting matches the rest of the engine (`GlobalTransformLWC`).

### `body/mod.rs` & `body/rigid_body.rs`

Defines `PhysicsMaterial`, `RigidBody`, sleep thresholds (`SLEEP_TIME_THRESHOLD`, `SLEEP_LINEAR_SPEED_SQ`, `SLEEP_ANGULAR_SPEED_SQ`), sphere/box inertia helpers, impulse application, velocity/position integration, and batch `integrate(bodies, gravity, dt)`.

Decisions:
- Dynamic bodies reject zero mass (`assert!`) to keep `inv_mass` finite without branching in solver loops.
- Sleep state tracks accumulated calm time rather than instantaneously zeroing velocity so grazing bounces settle naturally.

### `collision/mod.rs` & `collision/collider.rs`

Defines `ColliderShape`, `Collider` (sphere and box half-extents helpers), and `WorldObb` (position + quaternion orientation + half-extents).

Decisions:
- Keeps collider descriptions compact and decoupled from ECS components so `mid-physics` can run standalone in unit tests, editor Play mode, and benchmarks.

### `collision/narrowphase.rs`

Generates contact manifolds (`ContactPoint`, `ContactManifold`, `MAX_MANIFOLD_POINTS = 4`) via `generate_manifold` for sphere-sphere, sphere-OBB, and OBB-OBB pairs.

Decisions:
- Fixed-size inline point array (`MAX_MANIFOLD_POINTS = 4`) keeps manifold generation allocation-free inside the hot step loop.
- Normal orientation and pair ordering are deterministic so solver iteration order never depends on hash map iteration or pointer addresses.

### `solver/mod.rs` & `solver/traits.rs`

Defines `SolverConfig` and the `ContactSolver` trait implementing the Decision Gate seam.

Decisions:
- Both solver implementations share `SolverConfig` and the same `PhysicsWorld` step pipeline, making head-to-head benchmarking and editor toggling (`TGS Soft` vs `PGS`) trivial.

### `solver/position.rs`

Shared positional projection/relaxation helpers used by the contact solvers to eliminate residual overlap without injecting artificial bounce energy.

Decisions:
- Isolated into its own module inside `solver/` so `pgs.rs` and `tgs_soft.rs` stay concise, readable, and easy to diff during solver tuning.

### `solver/pgs.rs`

`PgsSolver`: classic Projected Gauss-Seidel sequential impulse solver with accumulated normal/tangent impulses, Coulomb friction clamp, and slop/Baumgarte stabilization.

### `solver/tgs_soft.rs`

`TgsSoftSolver`: substepped Temporal Gauss-Seidel soft-constraint solver trading slightly more work per tick for stiffer stacking and gentler high-mass-ratio behavior.

### `world/mod.rs` & `world/physics_world.rs`

`PhysicsWorld` and `PhysicsStats`: owns bodies, colliders, broadphase `mid_geom::DynamicBvh` proxies, and reusable scratch buffers for zero-allocation fixed-timestep stepping.

Decisions:
- Canonical pair sorting runs after `DynamicBvh::compute_overlap_pairs` so contact generation and solver execution remain bit-deterministic across runs.
- `reserve(capacity)` pre-sizes body, collider, proxy, and scratch buffers ahead of burst spawns (used by the shower benchmarks).

## Benchmarks

External competitor dependencies are isolated inside the separate workspace crate `benches/physics-vs-crates/` so `mid-physics` itself keeps zero external crate dependencies.

- **Default suite (`vs_physics_crates.rs`)**:
  - `broadphase_dynamic_overlap/{mid_geom_bvh,parry3d_bvh,rstar_rtree}/{256,1024}`
  - `rigid_body_step_stack/{mid_physics_tgs,mid_physics_pgs,rapier3d}/60`
  - `rigid_body_step_shower/{mid_physics_tgs,mid_physics_pgs,rapier3d}/{64,256}`
  - `narrowphase_manifold/{sphere_sphere,sphere_obb,obb_obb}/256`
  - Competitors pinned: `rapier3d 0.36`, `parry3d 0.31`, `rstar 0.12`.
- **Optional suite (`vs_avian.rs`, `--features avian`)**:
  - `avian_step_stack/avian3d/60`
  - `avian_step_shower/avian3d/64`
  - Pinned to `avian3d 0.2` + headless `bevy 0.15` (behind an optional feature flag so quick CI runs skip Bevy compilation).
- **Parser & gate**: `scripts/bench_physics_vs_crates.py` (`selftest`, `report`, `check`).
- **Workflow**: `.github/workflows/bench-vs-physics-crates.yml` (kept **outside** the `mdix-scaffold` tarball).
- **PhysX note**: `physx-rs` / NVIDIA PhysX 5 requires CMake and a C++ SDK build, so it is excluded from the default pure-Rust CI bench crate.

## Note on Running Checks

This documentation and v2 package were prepared in a Node.js environment without `rustc`/`cargo` installed. Run unit tests and benchmarks via the GitHub Actions workflow (`Physics Tests & Benchmarks vs Crates`) or locally with:

```bash
cargo test -p mid-geom -p mid-physics
cargo test -p mid-geom -p mid-physics --release
python3 scripts/bench_physics_vs_crates.py selftest
cargo bench -p physics-vs-crates --bench vs_physics_crates --profile bench
```

## Fixes and Problems

### v2 — Missing `SimScalar` export broke CI build; reorganized into subfolders

**Symptom**: Running `bench-vs-physics-crates.yml` failed with exit code 1 and reported all 18 `vs_physics_crates` entries and both `avian_step_*` entries missing from benchmark output.

**Root cause**: In v1, `crates/mid-physics/src/lib.rs` contained `pub use real::{world_to_sim_origin, Real, SimScalar};`, while `crates/mid-physics/src/real.rs` did not define `SimScalar`. Because `mid-physics` failed to compile, neither `vs_physics_crates` nor `vs_avian` could build or produce Criterion output.

**Fix**:
1. Defined `pub type SimScalar = f32;` in `crates/mid-physics/src/math/real.rs` and added unit test `sim_scalar_and_lwc_shift_work` in `src/lib.rs`.
2. Reorganized `crates/mid-physics/src/` from flat files into domain subfolders (`math/`, `body/`, `collision/`, `solver/`, `world/`) and split `solver.rs` into `solver/{mod,traits,position,pgs,tgs_soft}.rs` per `docs/DOCUMENTATION_AND_COMMENTING_GUIDELINES.md`.
3. Added the top-of-file `NOTICE` header to every `mid-physics` source file and to the new `mid-geom` files (`src/d3/bvh.rs`, `src/d3/shapes/obb.rs`), and fixed stale path comments left over from the v1 flat layout.
4. Updated `.github/workflows/bench-vs-physics-crates.yml` so compiler errors and failing step tails appear directly in the GitHub Actions step summary instead of being hidden when no Criterion output is produced.

**Cleanup note for repos that applied v1**: Remove the obsolete flat files (`crates/mid-physics/src/{real,body,collider,narrowphase,solver,world}.rs`) using `.mdix/patches/patch.mdix` or `rm`.

---

### v3 — Fixed `tests/behaviour.rs` defects, real TGS substeps, warm starting, and `mid-parry` Rust 1.75 patch

Per the maintainer's decisions against `docs/research-physics.md`:
- **Contacts (`collision/narrowphase.rs`)**: upgraded `obb_obb_sat` from 6 face axes with a single midpoint to **full 15-axis SAT** (6 face + 9 edge×edge axes) with stack-allocated **Sutherland-Hodgman face clipping** (up to 4 contact points directly under the box with deterministic feature IDs). Fixes `a_box_rests_on_a_larger_floor`.
- **Restitution (`solver/pgs.rs`, `solver/tgs_soft.rs`)**: capture pre-solve normal velocity once per tick (`restitution_bias`) before iteration 0, and disable soft-constraint impulse damping on active bounces so later iterations (or the zero-bias relaxation pass) never cancel the rebound. Fixes `a_ball_bounces` (and adds `a_ball_bounces_with_pgs`).
- **Warm starting (`solver/traits.rs`, `solver/position.rs`, `solver/pgs.rs`, `solver/tgs_soft.rs`)**: deterministic sorted `Vec<CachedImpulse>` keyed by `(body_a, body_b, feature_id)` (zero `HashMap`).
- **Real TGS Soft substeps (`solver/tgs_soft.rs`, `world/physics_world.rs`)**: `PhysicsWorld::step` runs `solver.requested_substeps(&self.config)` real substeps of `h = dt / N`, integrating positions and refreshing contact penetrations/contact arms between substeps, followed by a zero-bias relaxation pass.
- **Sleep islands (`world/physics_world.rs`)**: connected dynamic bodies (excluding static floors) share union-find islands so all members sleep together only when every member is calm for `SLEEP_TIME_THRESHOLD`. Fixes `a_stack_of_three_falls_asleep`.
- **Tests (`tests/behaviour.rs`)**: removed all three `#[ignore]` attributes and added `a_ball_bounces_with_pgs` + `obb_large_floor_produces_four_clipped_contacts`.
- **Multiplayer determinism decision**: default runtime targets **server-authoritative with client prediction** (fast `f32` SIMD + `DVec3::to_view_relative`), keeping the `Real` / `SimScalar` seam intact for an optional separate fixed-point rollback mode.
- **`mid-parry` Rust 1.75 MSRV patch** (Apache-2.0 change notice added at line 1 of each modified file):
  - Replaced `Option::is_none_or` (Rust 1.82) with `map_or(true, ...)` in `contact_composite_shape_shape.rs`, `contact_heightfield_shape.rs`, and `compound.rs`.
  - Replaced `is_multiple_of` (Rust 1.87) with `% == 0` in `bvh_optimize.rs` (2), `gjk.rs` (1), and `median.rs` (1).
- **Important**: Re-run `bench-vs-physics-crates.yml` after applying v3 so stack and shower timings are measured against working 4-point clipped contacts.

### v4: Contact damping default and a ten-box tower test

- **`solver/traits.rs`**: the default `soft_damping_ratio` goes from 1.0 to 10.0, the value Box2D 3 uses. At 1.0
  a ten-box tower drifted about 5 m in 10 s with `TgsSoftSolver`; at 10.0 it stands and falls asleep by 20 s.
  Fifteen boxes still need 8 substeps.
- **`tests/behaviour.rs`**: added `a_tower_of_ten_stays_standing`.
