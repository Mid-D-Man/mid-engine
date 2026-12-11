# mid-ecs disabling

## Overview

Disabling an entity: a marker component, `Disabled`, that makes every query skip the entity while
its data stays in the world, and a second marker, `InheritedDisabled`, that the engine keeps on
everything below a disabled entity. This is gap 6, part 6a, of `docs/research-ecs-comparison.md`
(Bevy's `Disabled` and `DefaultQueryFilters`, Unity's `activeInHierarchy`). Part 6b, a per-component
toggle (`CanToggle`), is in scope and is not built; see "Not built yet".

Source: `crates/mid-ecs/src/disabled.rs`, with the per-archetype skip in `archetype.rs`,
`archetype/iter.rs`, `archetype/iter_data.rs`, `filter.rs`, `data_filter.rs`, `dyn_query.rs` and
`query.rs`, the hierarchy hook call in `relationship.rs`, the C functions in `ffi.rs`, the reflected
registration in `reflect.rs` and `reflect_clone.rs`, the JSON query key in `reflect_query.rs`, the
JSON-RPC method in `crates/mid-remote` and the editor's button in `crates/mid-editor`.

## Decisions

All of these were chosen by the maintainer on 2026-12-09, asked rather than assumed.

- **Both markers are Archetype Core components.** A disabled entity sits in an archetype whose
  signature holds `Disabled`, so the skip runs where filters already run, once per archetype, and
  costs nothing per row. (The Sparse Shell has no archetypes; see "What queries skip".)
- **Queries skip disabled entities by default, and a query opts in explicitly** (Bevy's
  `DefaultQueryFilters` style). The opt-in is the filter `IncludeDisabled`, or naming a marker.
- **The hierarchy gives inherited state.** An entity is *effectively* disabled when it carries
  `Disabled` or an ancestor does. The engine keeps `InheritedDisabled` on the entities that are
  disabled only through an ancestor. The second marker is kept in step inside the existing `ChildOf`
  hooks.
- **Names:** components `Disabled` (set by hand or by `set_disabled`) and `InheritedDisabled`
  (engine-kept); Rust `World::set_disabled(entity, bool) -> bool`, `is_disabled`,
  `is_effectively_disabled`; filter `IncludeDisabled`; naming `Disabled` or `InheritedDisabled` in
  `With`, `Without` or `Or` lifts that marker's skip; `query_json` takes `"include_disabled": true`;
  C `mid_ecs_world_set_disabled`, `mid_ecs_world_is_disabled`, `mid_ecs_world_is_effectively_disabled`;
  JSON-RPC `world.set_disabled`.
- **Copying.** A clone or a copy into another world copies `Disabled` and recomputes
  `InheritedDisabled` from the copy's new parent. The editor's play snapshot restores `Disabled` and
  recomputes `InheritedDisabled` (it is derived, so it is not stored).
- **Hooks and observers still fire for a disabled entity.** Disabling hides it from queries; it does
  not stop lifecycle events.
- **`world.stats` counts storage**, disabled entities included.
- **Editor:** a Disable/Enable button in the selected entity's panel, and dimmed rows in the
  hierarchy.
- **Golden images.** The editor's 3D golden scenes are held to their signature on every platform; only
  scenes that are exact everywhere (the 2D one) keep the hash (`docs/mid-paint-cpu.md`).

### Choices made while building, not asked

These were mine. Each is cheap to reverse; say if one should go the other way.

1. The plain Sparse Shell iterators `World::query` and `query2` skip disabled entities too, and have
   no opt-in of their own (they have no filter to lift it with). To see a disabled entity there, use
   `query_data_filtered::<(Entity, &T), IncludeDisabled>`.
2. `propagate_transforms` includes disabled entities. A disabled root and its subtree still compose, so
   their global transforms are right on the frame they are enabled.
3. `mid-name`'s root lookup (so `find_by_path` and `path_of`) and the editor's `find` include disabled
   entities. A name is an identity, not a query result, and a path that stopped resolving when an
   entity was disabled would also stop resolving for the very call that enables it.
4. The C functions that enumerate storage (`mid_ecs_world_archetypes_*`, the raw spans,
   `mid_ecs_world_static_query_since`) do not skip. They hand out raw tables. The header says so.
5. `world.query+watch` takes `include_disabled` like `world.query`.
6. In the editor, a disabled cube is not drawn and play does not move it (both follow from the default
   skip).
7. Copying into a world that never opted in turns disabling on in that world, because `Disabled`
   arrives through a reflected insert, and that insert registers the hooks.
8. A data term that names a marker (`Added<Disabled>`) does not lift the skip: it is a term, not a
   filter. A `DynQuery` `added` or `changed` term does lift it.

## API

| Surface | What |
|---|---|
| Rust | `World::set_disabled(entity, disabled) -> bool` (`false` for a dead entity; setting the state it already has is fine), `is_disabled(entity)` (the entity's own marker), `is_effectively_disabled(entity)` (own or inherited), `enable_disabling()` (opt in, idempotent) |
| Rust filters | `IncludeDisabled` (lifts both skips); `With`, `Without` and `Or` naming `Disabled` or `InheritedDisabled` lift that marker's skip |
| Rust components | `Disabled`, `InheritedDisabled`, both re-exported from `mid_ecs` |
| Dynamic query | `DynQuery::include_disabled`; a marker named in `with`, `without`, `any_of`, `added` or `changed` lifts that marker |
| JSON query (`reflect`) | `"include_disabled": true` in `query_json`; a registered name in `with` and so on lifts as above |
| C | `int32_t mid_ecs_world_set_disabled(world, entity, bool disabled)` (`MID_ECS_OK`, `MID_ECS_NULL_POINTER`, `MID_ECS_NOT_ALIVE`), `bool mid_ecs_world_is_disabled(world, entity)`, `bool mid_ecs_world_is_effectively_disabled(world, entity)` (both `false` for a null world or a dead entity) |
| JSON-RPC | `world.set_disabled {entity, disabled}`, result `null`; `include_disabled` on `world.query` and `world.query+watch` |
| Reflection | `mid_ecs::Disabled` can be inserted, removed and applied by name; `mid_ecs::InheritedDisabled` is registered read-only and every write is refused |
| Editor | `EditorWorld::set_disabled`, `is_disabled`, `is_effectively_disabled`, `HierarchyRow::disabled` (effective); the Inspector's Disable/Enable button |

## What queries skip

Every query skips an archetype holding `Disabled` or `InheritedDisabled`, unless it lifts the skip:
`query_static*`, `query_data*` (and the `_mut`, `_filtered` and `_since` forms), the change queries,
`World::query` and `query2` (Sparse Shell), the `Query` system parameter (`iter`, `get`, `contains`,
`count`, `is_empty`, `iter_many`, `par_iter`), and `DynQuery`.

Not filtered, by decision:

- access by handle, which names the entity on purpose: `World::get`, `get_static`, `get_static_mut`,
  `has_static`;
- structural enumeration: `World::entities`, `entity_count`, `archetypes_with`, `world.stats` and
  the C enumerations;
- `Added<Disabled>` and `Changed<Disabled>` as data terms (add `IncludeDisabled`).

Naming a marker in a filter lifts that marker's skip only. `With<Disabled>` lists the entities that
carry `Disabled`. `Without<Disabled>` lists the ones that do not, and still excludes the inherited
ones, because `InheritedDisabled` was not named. Inside an `Or`, any named marker lifts, so
`Or<(Without<Disabled>, With<Vel>)>` sees a disabled entity that has `Vel`.

### The Sparse Shell

The Shell has no archetypes, so its two iterators check each row. They read a flag, `any_hidden`, once
per call. The flag is `false` until the first archetype with a hide bit exists, so a world that never
disables anything iterates exactly as before. Once it is `true`, every row costs one entity-location
lookup and one byte read (`Archetypes::is_hidden`; the bytes live in a flat array indexed by archetype
number).

## How the inherited state is kept

An entity holds `InheritedDisabled` exactly when it does not hold `Disabled` itself and its parent is
effectively disabled. Never both. Three things keep this true:

- the `Disabled` hooks (`on_add`, `on_remove`), for a change of the entity's own marker;
- the `ChildOf` hooks (`relationship_on_insert`, `relationship_on_discard`), which call
  `disabled::on_relink::<R>` for a new, changed or removed parent;
- `World::enable_disabling`, which brings a world whose markers were placed by hand into line.

A hook only queues a command. The command re-derives the entity's marker from its parent and walks
down the subtree for as long as the effective state changes; the walk is iterative, so a chain of
20,000 entities does not touch the stack. A world that never calls `enable_disabling`, directly or
through `set_disabled`, registers no hook and pays nothing.

## Modules

### `disabled.rs`

**What it does:** the two markers, `lift_bit`, the `World` methods, and the hooks that keep the
inherited marker true (`own_marker_changed`, `on_relink`, `refresh_one`, `refresh_subtree`,
`sync_all`).

**Decisions:** one hook per kind per component, so `enable_disabling` takes the `on_add` and
`on_remove` of `Disabled`; a user hook on `Disabled` panics with the message the hook registry gives
(react from an observer instead). `refresh_subtree` skips an entity that is gone. `sync_all` visits
the roots and forces the walk (`force`), so a stale marker deep below an unchanged chain is removed.

**Tests:** see `tests.rs` and `tests_reflect.rs` below.

### `archetype.rs` and the iterators (changed)

Each `Archetype` has a `hide_mask: u8` (bit 0 `Disabled`, bit 1 `InheritedDisabled`), set when the
archetype is created from its signature. A query computes the bits it lifts once
(`QueryFilter::lifted`, `DataFilter::lifted`, `dyn_lifted`) and skips an archetype whose
`hide_mask & !lifted` is not zero. `Archetypes` also keeps `any_hidden`, `hide_masks` (the same bytes
as a flat array, for the per-row Shell check) and `hide_ids` (the two marker component ids).

### `filter.rs`, `data_filter.rs`, `dyn_query.rs`, `query.rs` (changed)

`IncludeDisabled`, the `lifted()` method on both filter traits (a constant: it folds at compile time),
`DynQuery::include_disabled` and the Shell filtering described above.

### `transform.rs` (changed)

`propagate_transforms` finds its roots with `IncludeDisabled` (choice 2).

### `ffi.rs`, `ffi-smoke-test/mid_ecs.h`, `ffi-smoke-test/test.c` (changed)

The three C functions, null-safe and guarded like the rest. The header says which functions do not
skip. The smoke test has a "Disabling an entity" block and, with `MID_ECS_REFLECT`, `query_json`
checks for `include_disabled`.

### `reflect.rs`, `reflect_clone.rs`, `reflect_query.rs` (changed)

`Disabled` is registered like any component, with an insert that opts the world in; `InheritedDisabled`
is registered read-only (every insert, apply and remove is refused). The clone plan skips
`InheritedDisabled` and counts it as accounted for even when a registry has no core components.
`ReflectQuery::include_disabled` and the `include_disabled` key.

### `crates/mid-remote`, `crates/mid-name`, `crates/mid-editor` (changed)

See `docs/mid-remote.md`, `docs/mid-name.md` and `docs/mid-editor.md`.

### `tests.rs`

**What it does:** 69 tests of `disabled.rs` and everything that skips: the API and its edge cases (a
dead entity, repeating a state, enabling under a disabled parent); every query family, with and
without a lift; the marker-naming rules for `With`, `Without`, `Or`, tuples, data filters and a
`DynQuery` (including `added` and `changed`); the `Query` system parameter's `get`, `contains`,
`count`, `iter_many` and `par_iter`; hierarchy transitions (reparenting in and out of a disabled
subtree, despawning a disabled parent, a root that is disabled while a child is enabled and back); a
chain of 20,000 entities and a fan-out; hand-placed markers before and after `enable_disabling`
(including stale markers on a root and three levels down); a world that never opts in; hooks and
observers firing for disabled entities; the Shell fast path and its flag; `propagate_transforms`
composing disabled roots of either kind (a root with a transform and no children, a grouping root with
children and no transform); and two seeded random runs (40 seeds of 250 steps each, one opted in first
and one opting in lazily) that compare the markers with a model recomputed from scratch and five query
families with the model after every step.

### `tests_reflect.rs`

**What it does:** 18 tests with `reflect`: registration, insert, remove and apply of `Disabled` by name,
every write to `InheritedDisabled` refused, `reflect_entity` listings, clone, subtree clone and clone
under a new parent (with the report required to be complete), copying into a fresh world turning
disabling on, a registry with no core components still accounting for the engine-kept marker, the JSON
query's `include_disabled` and its validation, and the unknown-key message.

## Cost

Callgrind, release build, 4,000 entities in four tables (plus Sparse Shell components), instruction
counts per query, each query mode in a function of its own, measured as the difference between 11
passes and 1 so that the world's setup cancels. "main" is the tree this work started from.

| Query | main | now | change | now, with one disabled entity in the world | change |
|---|---|---|---|---|---|
| `query_static::<A>` | 168,715 | 168,740 | +0.01% | 168,758 | +0.03% |
| `query2_static::<A, B>` | 39,787 | 39,826 | +0.10% | 39,836 | +0.12% |
| `query_static_filtered::<A, (With<B>, Without<C>)>` | 84,689 | 84,714 | +0.03% | 84,723 | +0.04% |
| `query_data::<(&A, &B)>` | 43,141 | 43,162 | +0.05% | 43,200 | +0.14% |
| `query_data::<(Entity, &A)>` | 57,100 | 57,122 | +0.04% | 57,156 | +0.10% |
| `query::<S>` (Shell) | 84,423 | 84,427 | +0.01% | 284,653 | +237% |
| `query2::<S, T>` (Shell) | 792,409 | 802,410 | +1.26% | 872,462 | +10.1% |

- Every Archetype Core query costs one byte test per archetype, about 25 to 40 instructions per
  query and nothing per row, whether or not anything is disabled.
- The Shell's `query2` pays about 2.5 instructions per row for the flag test while nothing is
  disabled. Once one entity is disabled, `query` pays about 50 instructions per row (its own cost is
  about 21), and `query2` about 20. This is the price of having no archetypes to test. A Shell
  component on a few thousand entities is the case that notices it.
- The first harness measured +4.8% on `query_static` and `query_static_filtered`. `Iter1::next` had
  exactly the same count (1,496,946 instructions) in both builds; the difference was two instructions
  per row in the harness's own loop, where the compiler kept the running sum in a register in one build
  and spilled it in the other (seen in the disassembly). Putting each mode in a function of its own
  removed it.
- A first version of the Shell check looked the archetype up in its sparse set per row (63
  instructions); the flat byte array cut it to 50.

## Tests

| | before | after |
|---|---|---|
| `mid-ecs` lib tests, default features | 1,353 | 1,422 (69 in `disabled::tests`) |
| `mid-ecs` lib tests, `--features reflect` | 1,484 | 1,571 (69, and 18 in `disabled::tests_reflect`) |
| `mid-ecs` lib tests, `--all-features` | 1,489 | 1,576 |
| `mid-ecs` doctests | 42 and 45 | 42 and 45 |
| `mid-remote` lib tests, no features and `--features app` | 121 and 130 | 141 and 150 |
| `mid-name` unit and `tests/lookup.rs` | 37 and 29 | 37 and 34 |
| `mid-editor` unit and `tests/editor.rs` | 115 and 33 | 122 and 41 |
| `mid-paint-cpu` | 57 | 57 |
| C smoke test checks | 365 | 380 |

## Not built yet

- **6b, a per-component toggle (`CanToggle`).** In scope. It needs its own design (opt-in per type or
  any component, storage, what a toggled-off component means to each query family, reflection and
  JSON, cost). Not started.
- **An opt-in on the plain Shell `query` and `query2`.** They skip and cannot be told not to
  (choice 1).
- **Disabling that stops lifecycle events or systems.** A disabled entity still has its hooks and
  observers run; a system is not "disabled" by this, only the entities it queries are.
- **The editor does not show `Disabled` in the Add Component list**, because the editor has no Add
  Component yet. The button and the inspector rows are what exist.

## Verification status

Sandbox, Linux x86_64, rustc 1.97.x, 2026-12-11. No CI run yet.

- **Tests:** the table above. Every suite passes: `mid-ecs` in the three feature sets, `mid-remote`
  with and without `app`, `mid-name`, `mid-editor`, `mid-editor-ffi`, `mid-paint-cpu` and `mid-app`.
- **C smoke test:** compiled with `gcc -Wall -Wextra` (silent) against the shared and the static
  library, with and without `MID_ECS_REFLECT`: 0 checks failed; valgrind on both builds: no errors, no
  leaks (3,569 allocations and 3,569 frees with `reflect`).
- **Mutation testing.** 101 hand-made mutants (each applied, tested and restored): the two bit values
  and `HIDE_ALL`, `lift_bit` for each marker, `set_disabled` (the opt-in call, the liveness test, the
  already-set guard, the removal), `is_disabled` and `is_effectively_disabled`, the two hooks, the
  relink hook and its guards, `refresh_one`'s three conditions and its return, `refresh_subtree`'s
  force flag, root refresh and child list, `sync_all`'s filter and its force, the idempotence and
  opt-in flag of `enable_disabling`, the mask built from a signature (each bit), the per-archetype
  visibility test in six variants, every call of `archetypes_visible_with`, each tuple, `Or`, `With`
  and `Without` implementation of `lifted()` in both filter traits, each term list of a `DynQuery` that
  lifts, the Shell flag and the per-row test, both transform root queries, the two relink calls, the
  clone plan's skip and known list, the editor (`find`, `DERIVED`, the row flag, the call path of
  `set_disabled`, the toggle, the dimmed row and title), the JSON-RPC method (the value, the type
  check, both `include_disabled` registrations), the C functions, and the flat mask array. 74 were
  caught by the first tests. 27 survived, and 18 of those pointed at real gaps, each now with a test:
  a relink in a world that never opted in, a stale marker on a root or deep below a clean chain (three
  mutants), `Without` and `Or` and tuples in the static and data filters (five), an `added` and a
  `changed` term of a `DynQuery` (two), the entity-free two-component query, both roots of
  `propagate_transforms` (two), the clone plan's two guards (two), and the editor's toggle of an
  entity that is disabled only through its parent and its dimmed title (two). Nine survive and are
  equivalent or defensive: an insert guarded by `has_static` that the insert would repeat harmlessly
  (hooks fire on add only); the return value of `refresh_one` and the `force` flag of the hook's own
  command, which only change how far a walk goes and not what it writes; two liveness guards that the
  world's own answers for a dead entity make redundant; `Without` lifting in a `DynQuery` (an
  archetype that matches `without: Disabled` has no `Disabled` to lift); the Shell's flag read
  forced to `true` (the same rows, the cost only); and the editor's liveness guard before the toggle
  (the selection is always alive when the button is drawn).
- **Random inputs.** A temporary test, not committed, ran random hierarchy changes, `set_disabled`,
  hand-placed and hand-removed `Disabled`, component moves between tables, Sparse Shell churn and
  despawns, with five query families, `IncludeDisabled` and a `DynQuery` (with and without
  `include_disabled`) checked against a model after every step: 69,377 runs of 100 to 600 steps in a
  release build (about 24 million steps, 240 seconds) and about 1,600 in a debug build with the
  assertions on. Nothing found.
- **Cost on existing paths:** the "Cost" table above.
- **`rustfmt`** is clean on every new file and on every changed file except the ones that already
  differed on main (`ffi.rs`, `world.rs`, `golden/scenes.rs`). **Clippy** (`--no-deps`, `-D warnings`,
  all targets) reports exactly what it reports on main for `mid-ecs`, `mid-remote`, `mid-editor`,
  `mid-name` and `mid-paint-cpu`; the one new finding in the test code was fixed.
- **On the current main.** Main moved while this was being finished (`bcd70e4` to `cf4569f`: styled spans
  in `mid-paint-cpu`, `mid-ui-mxui`). The work was merged onto `cf4569f` (one doc file,
  `docs/mid-paint-cpu.md`, was touched by both and merged without a conflict), and these were run
  again there: `mid-ecs` 1,422 (1,576 with all features) with 42 and 45 doctests, `mid-remote` 150 with
  `app`, `mid-name` 37 and 34, `mid-editor` 122 and 41, `mid-app`, `mid-editor-ffi` and `mid-paint-cpu`
  (which gained `tests/spans.rs`), all passing. The package was checked by extracting it over a clean
  export of `cf4569f` and comparing every file with the working tree.
- **Not verified:** `wasm32`, i686, macOS, Windows, Android, Miri; rustc 1.100.1 (the CI compiler
  that moved the golden hash); the new workflow `mid-disable-test.yml` was not dispatched.

## CI and Workflows

- `.github/workflows/mid-disable-test.yml` (new, gap 6a): manual dispatch only. Tests `mid-ecs` with
  and without `reflect`, `mid-remote` (with and without `app`), `mid-name` (also with all features) and
  `mid-editor` with `mid-editor-ffi` and `mid-paint-cpu` (whose golden images draw the inspector). It
  builds `libmid_ecs` with `reflect`, compiles `ffi-smoke-test/test.c` with `-DMID_ECS_REFLECT`
  against the shared and the static library and runs it, runs it under valgrind, then builds the
  library without `reflect` in a separate target directory and does the same without the define. It
  checks `wasm32-unknown-unknown` (`mid-ecs` with and without `reflect`, `mid-remote`, `mid-name`) and
  tests `mid-ecs`, `mid-name`, `mid-editor` and `mid-remote` on i686. Every check runs; the last step
  fails the run if one failed. `rustfmt` and clippy are reported and do not fail the run, and clippy
  reports only what it finds in `mid-ecs`, `mid-remote`, `mid-name` and `mid-editor`. It is modelled on
  `mid-remap-test.yml` and reuses `scripts/parse_test_results.py` and `scripts/mid_ecs_ffi_results.py`.
- **Not run yet.** The file was read back as YAML and the shell of its new step was syntax-checked
  with `bash -n`; the workflow itself has not been dispatched, and `wasm32` and i686 could not be
  installed in this sandbox.

## Fixes and Problems

### A hole in the Sparse Shell
The first version filtered every Archetype Core query and left `World::query` and `query2` (Sparse
Shell) alone, so a disabled entity still came out of them. The two now check the entity's archetype
per row once an archetype with a hide bit exists. The flag that guards the check was added after a
Callgrind run showed the unguarded version adding work to worlds that disable nothing.

### Transform propagation skipped disabled roots
`propagate_transforms` finds its roots with queries, so a disabled root and its whole subtree were not
composed, and an entity enabled later drew at a stale position for a frame. It now includes disabled
entities, with a test for both ways an entity can be a root.

### Name lookup stopped finding disabled roots
`mid-name`'s scan for the first segment of a path was a query over `Name`. A disabled root could not be
resolved, and `path_of` gave a path that `find_by_path` then refused. It now includes disabled entities
(`crates/mid-name/tests/lookup.rs` has five tests); the editor's `find` does the same.

### A test that took 61 seconds
`a_very_deep_chain_...` linked 20,000 entities top-down. The hierarchy's cycle check walks the new
parent's ancestors, so each link costs the depth and the whole build is quadratic. Disabling took 60
ms and enabling 38 ms; the time was `set_parent`. The test now spawns every node and links bottom-up,
where the walk is one step, and the suite takes about a second. The quadratic build order is on main and
was not changed.

### The 3D golden hashes
The first CI run of gap 7 failed the "default" scene's hash on rustc 1.100.1, where the hashes were taken
on 1.97. The 3D scenes are now held to their signature on every platform, as decided; the one scene whose
paint changed here (the inspector has a button) was pinned again, signature and hash.
