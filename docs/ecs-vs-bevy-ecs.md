# ecs-vs-bevy-ecs

## Overview

`benches/ecs-vs-bevy-ecs` is the harness that compares `mid-ecs` with two other Rust-facing ECS
libraries on the same workloads: `bevy_ecs` and, since 2026-11-29, flecs through the `flecs_ecs`
crate. It answers "which storage design is faster for the workloads `mid-ecs` cares about"
(`docs/mid-ecs.md`, `docs/bevy-comparison.md`, `docs/research-ecs-comparison.md`).

Nothing depends on this crate, and `mid-ecs` does not depend on `bevy_ecs` or `flecs_ecs`. The crate
is its own workspace member so the toolchain floors of `bevy_ecs` (rustc 1.95) and `flecs_ecs`
(rustc 1.88) stay out of the rest of the workspace.

Two bench binaries share one set of group names:

| Binary | Engines | Runs when |
|---|---|---|
| `vs_bevy_ecs` | `mid-ecs`, `bevy_ecs` | always |
| `vs_flecs` | `flecs_ecs` | only with `--features flecs` |

`scripts/bench_vs_bevy_ecs.py` reads the raw output of both and prints one table per group.

Status on 2026-11-29: the flecs half compiles and every flecs group runs to completion in the AI
sandbox (rustc 1.97.0). It has not run in CI yet, so there are no flecs numbers worth comparing.

## Running it

Numbers come from the GitHub Actions workflow "ecs-vs-bevy-ecs: bench vs bevy_ecs and flecs"
(Actions, Run workflow). To run the same commands by hand:

```
cargo bench -p ecs-vs-bevy-ecs --bench vs_bevy_ecs
cargo bench -p ecs-vs-bevy-ecs --features flecs --bench vs_flecs
```

The flecs build compiles the flecs C library through the `cc` crate, so a C compiler must be
installed.

## Files

### Cargo.toml

The crate manifest. Three decisions live here.

**Reference versions.** `bevy_ecs` is pinned to the published 0.19 line, not to the `Mid-D-Man/bevy`
fork. The fork tracks an unreleased 0.20.0-dev, which is not a fixed target to bench against from
one run to the next. `flecs_ecs` is pinned to 0.2.2, the latest release on crates.io (published
2025-11-17, `rust-version` 1.88, wraps flecs 4.1.2 through `flecs_ecs_sys` 0.2.1).

**The `flecs` feature.** `flecs_ecs` is an optional dependency behind the `flecs` feature, and the
`vs_flecs` bench has `required-features = ["flecs"]`. A plain `cargo bench -p ecs-vs-bevy-ecs`
therefore never builds the C library, and the `vs_bevy_ecs` leg cannot be broken by it. `cargo tree`
on the crate without the feature shows no flecs packages.

**flecs features.** `flecs_base`, `flecs_alerts` and `flecs_force_build_release_c`.
`flecs_base` brings the safety locks that `try_get` needs. `flecs_alerts` is only there because
`flecs_ecs_sys` 0.2.1 does not compile without it (see Fixes and Problems). The last feature builds
the C library in release mode whatever the Cargo profile is.

**Toolchain.** Real timings still come from CI, because the sandbox and a CI runner are different
machines. Since 2026-11-29 the sandbox has rustc 1.97, so `cargo check` and a short criterion run of
both benches work there. An earlier version of this file said the crate could not be built in the
sandbox at all (apt rustc 1.91 was below the `bevy_ecs` floor); that no longer holds.

### benches/vs_bevy_ecs.rs

The `mid-ecs` and `bevy_ecs` groups. Not changed in the flecs pass. Its own top doc comment keeps
its decision and history notes until the file is next touched.

It was left alone on purpose. Past results in `docs/mid-ecs.md` were recorded against this binary.
The closing entry of the `Iter2` investigation ("Builds #1 and #2 (Iter1 Isolated)") found that the
dense query ratio depends on LTO and on how large the compilation unit is: once the unit grew, the
compiler stopped resolving `Iter1::next` call sites. Adding a third engine to this binary would grow
that unit, so the binary stays as it was and past builds stay comparable. Putting flecs in a
separate bench behind a feature also keeps a flecs build problem away from the `bevy_ecs` leg.

### benches/vs_flecs.rs

Adds a `flecs_ecs` variant to every group that exists in `vs_bevy_ecs.rs`, except
`raw_slice_ceiling`, which has no engine in it. It uses the same group names, the same entity count
(`N` = 10,000) and the same data. The groups:

| Group | flecs variants | What the flecs side does |
|---|---|---|
| `world_new_and_drop` | `flecs_ecs` | creates a world and drops it; flecs only, reported on its own |
| `spawn_n_entities_two_components` | `flecs_ecs` | `entity().set(Position).set(Velocity)` per entity |
| `spawn_bundle_direct` | `flecs_ecs`, `flecs_ecs_batched` | same loop; the batched variant wraps each entity in `World::defer` |
| `spawn_single_component` | `flecs_ecs`, `flecs_ecs_with_world` | `entity().set(Position)` per entity; the second variant also times world creation and teardown |
| `query_static_single_component` | `flecs_ecs` | cached query over `&Position`, `each` |
| `dense_query_iteration` | `flecs_ecs`, `flecs_ecs_uncached` | cached query over `(&Position, &Velocity)`, `each`; the second variant uses an uncached query |
| `filtered_query_iteration` | `flecs_ecs` | 5,000 tagged, 2,500 plain and 2,500 tagged-and-frozen entities; cached query with the tag required and the frozen tag excluded; the setup asserts a count of 5,000 |
| `mutable_query_single_component` | `flecs_ecs` | `each_entity` over `&mut Position`, checked after one pass |
| `mutable_query_iteration` | `flecs_ecs` | `each_entity` over `(&mut Position, &Velocity)`, checked after one pass |
| `structural_churn_insert_remove` | `flecs_ecs` | add a tag, then remove it, on every entity |
| `insert_single_component` | `flecs_ecs` | `set(Position)` on entities with no components |
| `remove_single_component` | `flecs_ecs` | remove `Position` from every entity |
| `get_component_random_access` | `flecs_ecs` | `try_get::<&Position>` per entity id |
| `insert_bundle_on_existing_entity` | `flecs_ecs`, `flecs_ecs_batched` | entities start with a tag; `set(Position).set(Velocity)` |
| `remove_bundle_two_components` | `flecs_ecs`, `flecs_ecs_batched` | entities start with tag, `Position`, `Velocity`; remove the last two |

Variant meaning:

- `flecs_ecs` is the plain flecs Rust API for the operation, with cached queries. In every group it
  is the baseline the summary compares against.
- `flecs_ecs_batched` runs the same operation with each entity's changes inside `World::defer`.
  Operations in the closure are queued and applied when it ends. It is the nearest flecs route to
  the one-step bundle of the other engines, but we have not confirmed that flecs merges the queued
  changes into a single table move, so the variant is best read as "the deferred route".
- `flecs_ecs_uncached` exists because `World::new_query` builds an uncached query, so it is what
  many flecs users end up running.
- `flecs_ecs_with_world` exists because of the timing difference described below.

Settings that change the answer, recorded here because the summary does not print them:

- **Queries are cached** (`set_cached`), which matches how flecs systems run.
- **Safety locks are on.** They come with `flecs_base`, and `try_get` crashes without them in 0.2.2.
  The on and off pair that `docs/research-ecs-comparison.md` planned cannot be run (see Fixes and
  Problems).
- **World creation and teardown are outside every timed region**, except in `world_new_and_drop`
  and `flecs_ecs_with_world`. Each routine hands the world back so criterion drops it after the
  measurement. In `vs_bevy_ecs.rs` the spawn groups also build the world in setup, but they drop it
  inside the routine, and `spawn_single_component` creates and drops the world inside the timed
  region for both engines. A flecs world loads its built-in modules and costs
  milliseconds to create, so counting it there would swamp the operation being measured. In the
  sandbox the creation and drop of one world took a few milliseconds, against about 2 to 3
  milliseconds for the whole 10,000-entity single-component spawn. These are sandbox figures and say
  nothing about CI.
- **Component types are registered up front**, in the setup closure, so no timed region pays for
  registration.
- **The mutable groups use `each_entity`** so the item shape matches the other engines' mutable
  queries, which always carry the entity. The engines track changes differently, and this harness
  does not isolate that.
- **Profile.** `cargo bench` uses `[profile.bench]` from the root `Cargo.toml` (opt-level 3, LTO on,
  one codegen unit) for the Rust side of all three engines. The flecs C library is built by `cc`
  separately. The root `Cargo.toml` also has a `bench-nolto` profile (see `docs/workspace-cargo.md`).
  The workflow does not use it, so a no-LTO run is a manual `cargo bench --profile bench-nolto`.
- **Single thread**, with no flecs threading feature.
- **Entities are held as ids** in a `Vec<Entity>` and turned into views per operation, because a
  flecs entity view borrows the world.

Not covered: hierarchies or parent-child trees. The existing harness has no such group and none was
added.

### scripts/bench_vs_bevy_ecs.py

Reads `bench-vs-bevy-ecs-raw.txt` and `bench-vs-flecs-raw.txt` from the current directory (either may
be missing) and prints one markdown table per group. Rows from both files join by group name.

- A ratio column appears for `bevy_ecs` and for `flecs_ecs` when the group has that baseline and at
  least one other row. The baseline's own row reads `baseline`.
- The `flecs_ecs` baseline matches that exact name, so `flecs_ecs_batched`, `flecs_ecs_uncached` and
  `flecs_ecs_with_world` are compared against it instead of being mistaken for it.
- After the tables it prints three recaps: `mid-ecs` against `bevy_ecs`, `mid-ecs` against
  `flecs_ecs`, and `flecs_ecs` against `bevy_ecs`.
- With no raw files it prints a one-line notice and exits cleanly.

The badge thresholds are the ones in `scripts/bench_vs_mat4_fastest.py`. The script reports ratios
and never explains them.

The parser was checked on 2026-11-29 against the real flecs output from the sandbox plus
hand-written `mid-ecs` and `bevy_ecs` lines. The ratios in that check were made up and mean nothing.

### .github/workflows/bench-vs-bevy-ecs.yml

Manual dispatch only, on purpose, because benchmarks take real time. There are no push or pull
request triggers.

Inputs:

- `baseline_note`: free text copied into the summary.
- `platforms`: `ubuntu-only` (default) or `all`, which adds `macos-latest` (Apple Silicon) and
  `ubuntu-24.04-arm`. The cross-OS and cross-architecture sweep follows the pattern of
  `test-geom.yml` and `mid-math-test-neon.yml`.
- `include_flecs`: `yes` (default) or `no`. With `no` the flecs steps are skipped and the run is the
  old two-engine comparison.

Steps, in order: toolchain, CPU model, a check that rustc clears the dependency floors, a check
that a C compiler exists (flecs only), the cargo cache, the `vs_bevy_ecs` bench, the `vs_flecs`
bench, the flecs version lookup, diagnostics, the summary, and the raw-file upload.

- The flecs bench step runs even if the `vs_bevy_ecs` step failed, so one failure does not hide the
  other engine's numbers. It does not run when the job is cancelled.
- The flecs version is read from `Cargo.lock` after the build and printed in the summary header.
- The CPU model is recorded because `ubuntu-latest` lands on different AMD EPYC tiers from run to
  run, and `get_component_random_access` has measured about 3 times slower for `mid-ecs` on one of
  them (`docs/mid-ecs.md`, `get_bisect.rs`). The model makes a run identifiable from its summary.
- Both bench steps set `pipefail`. Without it `cargo bench | tee file` reports tee's exit code, so a
  failed bench shows green. The `vs_bevy_ecs` step lacked it until this pass.
- There is no `target_cpu` or ISA-tier matrix, on purpose. See `docs/benching-standards.md`,
  "Benchmarking across runners and platforms": these workloads are archetype-migration and lookup
  bound, not SIMD bound, so there is no dispatched backend to sweep. `bench-mid-collections-sparse-set.yml`
  documents the same reasoning.
- The flecs leg has never run in CI. The first run is also the first CI compile of that half.

## CI and Workflows

| Workflow | Scripts it calls |
|---|---|
| `.github/workflows/bench-vs-bevy-ecs.yml` | `scripts/bench_vs_bevy_ecs.py` |

## Fixes and Problems

### Cargo.toml

- `flecs_ecs_sys` 0.2.1 does not compile with only `flecs_base`: the generated bindings mention
  `ecs_alert_desc_t` without gating it, and the type exists only with `flecs_alerts`
  (error E0425). Adding `flecs_alerts` is the workaround. Its cost is that `World::new` loads the
  alerts, metrics, meta and units modules, which is part of why a flecs world is slow to create.
- `flecs_ecs_sys` has no 0.2.2 release; `flecs_ecs` 0.2.2 depends on `flecs_ecs_sys` 0.2.1.
- `docs/research-ecs-comparison.md` said `flecs_ecs` needs rustc 1.97. The published 0.2.2 manifest
  says 1.88, which is the figure used here.

### benches/vs_flecs.rs

- With `flecs_safety_locks` off, `try_get::<&Position>` ended the process with a segmentation fault
  in the sandbox (`flecs_ecs` 0.2.2, features `std`, `flecs_os_api_impl`, `flecs_alerts`, rustc
  1.97.0). It failed even on an entity that has the component, and the same call worked once the
  feature was on. This was seen in a small probe program, not traced further, and has not been
  reported upstream. Consequence: the locks stay on, and a locks-off run is not possible.
- `World::new_query` builds an uncached query in this binding. The cached queries use
  `set_cached()`.

### .github/workflows/bench-vs-bevy-ecs.yml

- The `vs_bevy_ecs` step had no `pipefail`, so a failing bench could show green. Fixed in this pass.

## Open items

- Run the workflow once with `include_flecs` set to `yes` and check that the flecs leg builds on all
  three runner types.
- Decide whether the `flecs_ecs` row in `spawn_single_component` should be the version that includes
  world creation, to match the other two engines, or stay as is. Both rows are in the table.
- Decide whether to add a parent-child group to both benches, since the comparison document lists a
  tree workload that neither harness has.
