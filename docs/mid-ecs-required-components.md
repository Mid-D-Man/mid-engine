# mid-ecs required components

## Overview

Gap 9a of `docs/research-ecs-comparison.md`: a type can require other types, and adding it also adds
what it requires. `require_static::<Enemy, Transform>()` means that an entity given an `Enemy` ends up
with a `Transform` too, unless it already holds one. Prefabs (9b) and data assets with overrides (9c)
are separate packages that build on this one.

A requirement is registered at run time on a `World`, like a toggleable type or a hook. There is no
derive and no `Component` trait.

```rust
use mid_ecs::World;

#[derive(Default)]
struct Transform;
struct Health(u32);
struct Enemy;

let mut world = World::new();
world.require_static::<Enemy, Transform>().unwrap();
world
    .require_static_with::<Enemy, Health>(|| Health(100))
    .unwrap();

let e = world.spawn();
world.insert_static(e, Enemy);
assert!(world.has_static::<Transform>(e));
assert_eq!(world.get_static::<Health>(e).unwrap().0, 100);

// Removing is free, in both directions.
world.remove_static::<Health>(e);
assert!(world.has_static::<Enemy>(e));
```

Source: `crates/mid-ecs/src/required.rs` (new), `world.rs`, `archetype.rs`, `reflect_clone.rs` and
`toggle.rs`; `crates/mid-name/src/world.rs`; `crates/mid-remote/src/bridge.rs`;
`crates/mid-editor/src/world.rs`; comments in `ffi.rs` and `ffi-smoke-test/mid_ecs.h`.

## API

| Call | What it does |
|---|---|
| `require::<A, B>()` | `A` requires `B`; `B` is made with `Default` and stored in the Sparse Shell, as `insert` stores |
| `require_static::<A, B>()` | the same, with `B` stored in the Archetype Core, as `insert_static` stores |
| `require_with::<A, B>(f)`, `require_static_with::<A, B>(f)` | the value comes from `f: fn() -> B` |
| `requires::<A, B>()` | whether `A` requires `B`, directly or through others |
| `required_type_ids(type_id)` | every type that adding `type_id` can add |
| `mark_structural::<T>()` | refuses `register_toggleable::<T>` from then on (used by `mid-name`) |

`A` may live in either storage. Registration returns `RequireError`: `Cycle`, `AlreadyRequired`, or
`InUse`.

## Decisions

Chosen by the maintainer, asked rather than assumed, on 2026-12-23 and 2026-12-24.

- **Any mix of storages** for the requiring and the required type.
- **Removal is free.** `B` can be removed while `A` stays, and removing `A` leaves `B`. A requirement
  only acts when something is added.
- **Registering late is an error.** If entities already hold `A`, the registration is refused with
  `InUse` and nothing changes.
- **A given value wins over a default, whatever the order.** `A` requires `B`, a default `B` is added,
  then `insert_static(B)` with a value: the value replaces the default. So for any type something
  requires, `insert_static` overwrites, as the Shell's `insert` always has.
- **A clone or copy holds what the original holds.** An entity whose `B` was removed is copied without
  `B`.

### Choices made while building, not asked

These were mine. Each is cheap to reverse; say if one should go the other way.

1. **`require` means Shell and `require_static` means Core**, mirroring `insert` and `insert_static`.
2. **Requirements are transitive** and resolved breadth first. When two paths reach the same type, the
   nearest constructor wins, and among equals the one registered first.
3. **Cycles and repeated pairs are refused.**
4. **`InUse` covers more than `A`:** holders of any type that requires `A` also count, in either
   storage, including switched-off components and disabled entities.
5. **`B` gets its storage at registration.** A type already used in the other storage panics there,
   as an insert would.
6. **Only an add acts.** Overwriting `A`, an insert that is refused, and switching `A` back on add
   nothing.
7. **Every component is in place before any hook runs**, then all `on_add`, then all `on_insert`, with
   the required types first.
8. **An overwrite of a required type** runs `on_discard` and `on_insert`, and marks it changed, not
   added. A switched-off value is replaced in place, stays off, and nothing runs.
9. **A bundle overwrites only if every component the entity already holds is a required type.**
   Otherwise it is refused as before. The byte versions check every entry first and write nothing on an
   error.
10. **A copy gives a default for a required component that cannot be copied**, and keeps its off state,
    so the copy has the same set of components as the original.
11. **`mid-remote` inserts required components before the ones that require them**, so a value sent by
    the client is in place before a default could be made.
12. **The editor's Stop removes what a requirement filled in while it restored.** It puts components back
    one at a time, so putting `A` back would otherwise bring back a `B` that was removed before Play.
13. **There is no C call that registers a requirement.** The C insert functions follow what the Rust
    side registered, and their comments say so.

## Modules

### required.rs

`RequireError`, the registry (`RequiredRegistry`: direct edges, the resolved list per type, and every
type that is a target), the `World` methods above, and two crate-private steps:

- `add_required(entity, added)` adds what the new types require and the entity lacks. It runs no hook;
  the caller does.
- `fill_required(entity, given, wanted)` is the copy's last step: of the types the original holds and the
  copy did not get by value, it adds the default.

The resolved list is rebuilt at registration, so an insert looks up one map entry per added type.

### world.rs, archetype.rs

`insert`, `insert_static`, `insert_bundle`, `spawn_bundle`, `insert_static_bytes` and
`insert_static_bytes_many` all end in the same step, `finish_insert`. Commands, reflective inserts, the
editor and the remote protocol go through these. A world with no requirement takes one extra check and
then the code it had before.

### reflect_clone.rs

While a copy writes a value or a link, the registry is told which entity and type it is writing, and that
one add pulls nothing in. Anything a hook adds during the copy is an ordinary add.

### toggle.rs and mid-name

`World::mark_structural::<T>()` records a type whose structure the engine keeps, and
`register_toggleable` refuses it. `spawn_named` and `set_name` mark `mid_name::Name`. This closes item 11
of `docs/mid-ecs-toggle.md`, with one hole, listed under "Known limits".

## Cost

Callgrind instructions, release, rustc 1.97, 10,000 operations each, origin/main against this change.

| World with no requirement | before | after | change |
|---|---|---|---|
| `insert_static` | 587.4 | 614.9 | +27.5 (+4.7%) |
| `insert_static` with an `Add<T>` observer | 2,669.6 | 2,719.1 | +49.5 (+1.9%) |
| `insert` (Sparse Shell) | 384.9 | 388.9 | +4.0 |
| `insert_bundle` | 870.9 | 872.9 | +2.0 |
| `spawn_bundle` | 819.0 | 823.0 | +4.0 |
| `insert_static` refused (already held) | 199.0 | 226.0 | +27.0 |

The `insert_static` rows come from inlining: with a second caller, the compiler no longer inlines the
storage insert into `World::insert_static` (checked in the symbol table). Forcing it inline fixed the
refused row and made the successful one worse, so it is left for the optimisation pass.

| With requirements | instructions |
|---|---|
| `insert_static` of a type that requires nothing, while another type has a requirement | 703.9 |
| adding `A`, which requires one Core component | 1,724.8 |
| adding `A`, which requires one Shell component | 1,405.8 |
| adding `A` when the required component is already held | 1,079.8 |
| `insert_static` that overwrites a required type | 428.0 |

## Tests

| Where | New tests | What they cover |
|---|---|---|
| `required.rs` | 24 | both storages, transitivity, refusals, late registration, every add path with and without hooks, overwrite rules, switched-off values, byte inserts, relationships, and a 300-seed model fuzz of random adds and removals over a random requirement graph |
| `reflect_clone.rs` | 6 | clone and cross-world copy hold what the original holds; defaults for what cannot be copied; hooks; an add made by a hook during a copy |
| `toggle.rs` | 2 | `mark_structural` |
| `mid-name` | 2 | a name cannot be switched off |
| `mid-remote` | 2 | given values arrive before defaults; a spawn adds what is required |
| `mid-editor` | 1 | Stop does not bring back a removed required component |

One doctest (the module example).

## Known limits

- **`register_toggleable::<Name>` before anything is named still succeeds**, and the first naming then
  panics. Calling `world.mark_structural::<Name>()` at setup refuses it up front. Inserting a `Name` by
  hand or through reflection does not mark it.
- **Each required Core component is one more table move.** Nothing batches them.
- **A requirement cannot be unregistered.**
- **A constructor should not panic.** By reading the code, one that does leaves the components added so
  far in place and runs no hook for them. No test covers it.
- **No C or wire registration.**

## Verification status

Run in the sandbox (Linux x86_64, rustc 1.97) on 2026-12-24, on origin/main 6fae858 plus this change.
The "before" column is main before the change.

| | before | after |
|---|---|---|
| `mid-ecs` lib tests, default features | 1,562 | 1,588 |
| `mid-ecs` lib tests, `--features reflect` | 1,718 | 1,750 |
| `mid-ecs` lib tests, `--all-features` | 1,723 | 1,755 |
| `mid-ecs` doctests (default / `reflect`) | 46 / 49 | 47 / 50 |
| `mid-remote` lib tests, no features / `app` | 166 / 175 | 168 / 177 |
| `mid-name` unit and `tests/lookup.rs` | 37 and 34 | 39 and 34 |
| `mid-app` unit and doc tests | 62 and 2 | 62 and 2 |

`mid-editor`, `mid-editor-ffi` and `mid-paint-cpu` pass.

- **Mutation testing.** Hand-made mutants of the registry, every insert path, the copy rule,
  `mark_structural`, `mid-name`, the remote order and the editor restore. One was first missed (the copy
  mark not being used up) and got a test. All are caught now.
- **Clippy** reports nothing in the lines this change wrote (checked by line against the diff).
- **rustfmt** is clean on the new file; the other changed files have the same hunks as main.
- **`cargo check --workspace --all-targets`** fails where main already failed: `mid-log` lib tests, four
  `mid-math` benches and `mid-trace`.
- **A flaky test that predates this change:**
  `schedule::tests_parallel::nothing_new_starts_once_a_system_has_panicked` failed 1 time in 1,500 runs on
  plain main. It assumes the first system is still running when the other one panics.
- **Not run:** Rust 1.75 (checked by reading), `wasm32`, 32-bit x86 (neither target can be installed in
  the sandbox; the workflow runs both), Windows, macOS, a timing run, and the C smoke test (only
  comments changed in the C surface).

## CI and Workflows

`.github/workflows/mid-required-components-test.yml` (manual dispatch only) runs `mid-ecs` (no features,
`reflect`, all features), `mid-name`, `mid-remote` with and without `app`, `mid-editor` with what depends
on it, a `wasm32` check and the same tests on 32-bit x86.
