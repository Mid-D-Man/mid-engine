# mid-ecs table changes

## Overview

A cheap, conservative answer to "did anything in this table change since tick X?", kept next to the
per-row change ticks it summarises. This is gap 13 of `docs/research-ecs-comparison.md` (flecs counts
changes per table and component; Bevy has only per-row ticks). The per-row ticks stay the truth: a table
stamp says "provably nothing here" or "maybe", and a reader that gets "provably nothing" skips the table
without reading a row. Three stamps exist, all plain `Tick`s on the world's change-tick counter:

- **`added`**, per (table, component): at least as new as the `added` tick of every row of that column.
- **`changed`**, per (table, component): at least as new as the `changed` tick of every row of that
  column (an insert counts as a change, as it does for `Changed<T>`).
- **`structure`**, per table: the last tick at which a row entered or left the table (a spawn, a despawn,
  an archetype change either way) or a toggleable component of a row was switched on or off.

Four consumers use them: the readers inside `mid-ecs` that look for added and changed rows (they skip a
clean table), a public Rust API, three C functions and a JSON-RPC method, and the editor's refresh (it
redoes the boxes, the rows and the composed transforms only when a table says so).

Source: `crates/mid-ecs/src/archetype/table_stamps.rs` (the stamps and the two newtypes that make a
missed stamp a compile error), `table_changes.rs` (the public API), the write paths in `archetype.rs`,
`archetype/ffi_write.rs`, `archetype/iter_mut.rs`, `archetype/iter_data.rs` and
`archetype/toggle_store.rs`, the readers in `world.rs`, `query.rs`, `data_filter.rs` and `dyn_query.rs`,
the statistics in `stats.rs` and `archetype/stats.rs`, the C functions in `ffi.rs`
(`ffi-smoke-test/mid_ecs.h`, `test.c`), `crates/mid-remote/src/methods/stats.rs` and
`crates/mid-editor/src/world.rs`.

## Decisions

All of these were chosen by the maintainer on 2026-12-19, asked rather than assumed.

- **Writes are stamped conservatively now, precisely later.** A column is stamped when *mutable access to
  it is handed out* (`get_static_mut`, a `_mut` query loading a table, `WorldCell` and parallel windows,
  mutable FFI spans), not on every `DerefMut` of a `Mut`. The exact form is recorded under "Not built
  yet", to be decided after a bench run.
- **Three counters:** `changed` and `added` per (table, component), and `structure` per table.
- **All four consumers:** the internal readers, the public Rust API, the C API with JSON-RPC, and the
  editor's drawable refresh.
- **`register_toggleable` refusing `mid_name::Name`** (the open item of `docs/mid-ecs-toggle.md`, choice
  11) is part of gap 9, not of this gap.
- **The research document is corrected.** The answer was "yes, correct line 502". See choice 16: that
  line turned out to describe `blaze-ecs`, not `mid-ecs`, so it was left alone and the two statements
  that *are* about `mid-ecs` were corrected instead.

### Choices made while building, not asked

These were mine. Each is cheap to reverse; say if one should go the other way.

1. **A stamp is a superset, never an exact maximum.** It may be newer than every row (a false positive:
   the reader then looks at the rows, which stay the truth). It is never older than any row (a false
   negative would make a reader skip a table that holds a change). "The stamp is not newer than
   `last_run`" is therefore a proof that no row is. Everything below follows from this one rule, and the
   model test checks it after every step.
2. **Stamps are `AtomicU32` written with `Relaxed` ordering**, so they can be written through a shared
   `&Archetype`. A `WorldCell` query and the windows of a parallel query reach a table that way, and
   several windows of one column can stamp it at the same moment; an atomic store is data-race free there
   and costs a plain store on the targets the engine builds for. Stamps are only read where the world is
   not being written (any `&World` or `&mut World`), so no ordering is needed.
3. **Two newtypes make the invariant a compile-time property.** `TickColumns` replaces the bare
   `SparseSet` of per-row ticks and `Rows` replaces the bare `Vec<Entity>`. Both `Deref` to what they
   replaced, so every read compiled unchanged, but neither is `DerefMut`: a write path (push a row,
   remove a row, hand out a mutable tick column) has to call a method of the newtype, and each of those
   stamps. A write path added later fails to compile instead of silently skipping a stamp.
4. **`Archetypes` keeps a copy of the world's tick (`now`)** for the structural operations that take no
   tick (`despawn`, `remove`, `remove_bundle`, `remove_many_dropping`, `spawn`, a toggle's switch-off).
   `World` keeps it in step in `increment_change_tick`, `advance_change_tick_to` and the test-only
   `set_change_tick`. The operations that already carry a tick (`insert`, `spawn_bundle`,
   `insert_bundle`, `insert_many_bytes`) use that tick.
5. **A row that enters a table stamps every column of that table added and changed at the world's tick,
   not at the row's own ticks.** A row moved from another table keeps the ticks it had there, which can be
   newer than the destination's stamp, and the stamp has to cover them. This makes an archetype change
   look like an addition to every column of the destination (it is one: `Added<T>` has always treated a
   carried row's ticks as untouched, and still does, because the rows keep the truth; only the stamp is
   raised). A row that leaves stamps only `structure`.
6. **A toggle is a structure change.** Switching a component off or on changes which rows a query visits
   in that table, so `structure` is stamped; switching on also stamps the column added and changed (as it
   already stamps the rows).
7. **The data-filter skip works in shared mode only.** `Added<T>` and `Changed<T>` in a data query hand
   the filter no ticks at all for a clean table. An exclusive access (a `Mut` term) does not hold the
   table, so it answers "cannot say" and the rows are checked one by one. Recorded under "Not built yet".
8. **The stamps cover the Archetype Core only.** The Sparse Shell has no tables and no per-row ticks.
9. **The stamps are clamped by `check_change_ticks` with the rows they cover.** A stamp older than
   `MAX_CHANGE_AGE` is clamped by the rule the row ticks use, so it stays at least as new as each row. The
   contract of `check_change_ticks` is unchanged and matters more now: the clock must not jump by so much
   between checks that a clamped age plus the jump passes 2^32 (see "Fixes and Problems").
10. **A mutable query that writes nothing marks its table changed.** A direct consequence of decision 1,
    stated so nobody is surprised: `world.changed_tables` and the C `table_changed` say "maybe", and
    `query_changed` (which looks at the rows) says "no rows".
11. **The C functions answer `NotFound` on exactly the conditions of the row functions** (a component not
    registered for FFI, an unknown archetype, a signature that lacks the component). An archetype that
    lists the component but has never held a row has no column yet and answers `0`, not an error. The
    Rust id-based forms are not gated on FFI registration, like the run-time query.
12. **The enumerations include archetypes that queries hide by default** (`Disabled`). A tool asking which
    tables changed wants them, as the raw C enumerations do.
13. **`world.changed_tables` takes an optional `since`** (default 0, null as not given, at most
    4294967295), as `world.query` reads its `since`. It lists only tables with something to report, in id
    order; `changed` includes every `added` component; names are resolved as in `world.stats` (the
    registered name, else the compiler's). `world.stats` gained `structure` and `columns` per archetype;
    a key was added, none changed. A `+watch` form that skips a clean table is not built.
14. **The editor asks the stamps, with two trackers and a list of columns per piece.** Details under
    "Modules". The refresh ends by moving both trackers to the current tick and beginning the next one, so
    its own writes (the composed transforms) are not news at the next refresh and anything written after
    it is. The play-mode restore still rebuilds everything: it rewrites the scene wholesale, so asking the
    stamps there is not worth the risk. `ChildOf` and `Children` are in the transform list although a link
    change is always a structure change today (the Core never overwrites, so a move is a removal and an
    insert); they are kept so the editor does not depend on that.
15. **Both newtypes and `table_stamps.rs` are `pub(crate)`.** The public types are `TableStamps` and
    `ColumnStamps` (plain data) and the `World` methods.
16. **Line 502 of `docs/research-ecs-comparison.md` is not a claim about `mid-ecs`.** It is row 13 of the
    table in the addendum on `blaze-ecs` ("In blaze-ecs: each column keeps a changed tick per row and a
    `max_tick` ..."). I had read it as a claim about `mid-ecs` when I asked; it is a claim about another
    crate, which I did not re-read in this work, so I left it as it was. The two statements about `mid-ecs`
    were corrected: the implication at the end of "Change detection" (it said the editor rebuilds its list
    on a flag) and row 13 of "Gaps, ranked" (now marked built).

## API

Rust, on `World` (`table_changes.rs`). "Since" is a `Tick` in the id-based forms and a `ChangeTracker` in
the typed forms, compared against the world's tick now, exactly as `query_changed` and
`static_component_changed_rows` do: call `increment_change_tick` between a step's writes and the check
that should see them.

| Method | Returns |
|---|---|
| `static_component_table_changed(archetype, component, last_run)` | `Option<bool>`: `Some(false)` proves no row of the column was inserted or changed after `last_run`; `None` for an unknown archetype or a table with no column for the component yet |
| `static_component_table_added(archetype, component, last_run)` | the same for inserts |
| `archetype_structure_changed(archetype, last_run)` | `Option<bool>`, exact; `None` for an unknown archetype |
| `changed_archetypes::<T>(&tracker)` | the archetypes whose table may hold a `T` inserted or changed after the tracker's tick, in id order |
| `added_archetypes::<T>(&tracker)` | the same for inserts |
| `structure_changed_archetypes(&tracker)` | the archetypes where a row entered or left, or a toggleable component switched |
| `table_stamps(archetype)` | `Option<TableStamps>`: the raw `structure` and one `ColumnStamps { component, added, changed }` per column, for tools and tests |

`ArchetypeStats` (from `World::stats()`) has a new field `stamps: TableStamps`.

C (`ffi.rs`, `ffi-smoke-test/mid_ecs.h`): `mid_ecs_world_static_component_table_changed(world,
archetype_id, component_id, last_run)`, `mid_ecs_world_static_component_table_added(...)` and
`mid_ecs_world_archetype_structure_changed(world, archetype_id, last_run)`. Each returns `1`, `0`, or a
negative `MidEcsStatus` (`NullPointer`, `NotFound`; see choice 11).

JSON-RPC (`crates/mid-remote`):

- `world.stats`: each archetype is now `{id, rows, components, structure, columns}` where `columns` is
  `[{component, added, changed}]` (the ticks as numbers).
- `world.changed_tables {since?}` returns `{tick, since, tables: [{id, structure, added, changed}]}`:
  `structure` is a boolean, `added` and `changed` are lists of component names.

Editor: `EditorWorld::world_mut()` no longer marks anything stale; `refresh()` asks the stamps.

## Modules

### Storage: `archetype/table_stamps.rs`

New. `ColumnStamp` (two atomics), `TickColumns` (the per-row tick columns plus a stamp per column; the
methods `ensure`, `push`, `swap_remove`, `swap_remove_all`, `get_mut_at`, `get_disjoint_mut_at`,
`iter_mut_stamped` and `check_ticks`), `Rows` (the entities of a table plus the `structure` tick; `enter`,
`leave`, `mark_structure`, `check_tick`), the public data types `TableStamps` and `ColumnStamps`, and on
`Archetypes` the reads `column_dirty`, `structure_dirty`, `table_stamps_of` and `all_archetype_ids`. A
test-only `check_stamps(now)` checks the invariant of choice 1 on every table, and a test-only
`forget_column_stamp` plants a wrong stamp.

### API: `table_changes.rs`

New. The `impl World` of the "API" table above.

### `archetype.rs`, `archetype/ffi_write.rs`, `archetype/iter_mut.rs` (changed)

`Table.ticks` is a `TickColumns` and `Table.entities` is a `Rows`. Every row move calls `enter` and
`leave`; every place that handed out a mutable tick column calls `get_mut_at` with the tick of the write.
`ensure_ticks` is gone (callers use `ticks.ensure`). `Archetypes.now` and `set_now` are new (choice 4).
`check_ticks` clamps the stamps with the rows.

### `archetype/iter_data.rs` (changed)

The exclusive loader stamps each written column once when the table is loaded, the `WorldCell` loader does
the same through the shared reference, and `capture_written` stamps once on the single thread before the
windows of a parallel query are cut. `TableAccess::column_clean(id, added_only)` is the test the data
filters use (shared mode only, choice 7).

### `archetype/toggle_store.rs` (changed)

A switch-off stamps `structure` when the bit changed; a switch-on stamps the column added and changed and
`structure`.

### `world.rs`, `query.rs`, `data_filter.rs`, `dyn_query.rs` (changed): the readers

Each reader asks `column_dirty` before it looks at a row and skips the table on `Some(false)`:
`static_component_change_rows` (behind the C row functions), `change_rows` of the typed `query_added` and
`query_changed`, the `Added<T>` and `Changed<T>` data filters, and the run-time query's `dyn_change_rows`.
A `None` (no column yet) never skips. The skip cannot change what a reader returns, only how much it
reads, so the one test that shows the readers consult it plants a wrong stamp (see "Tests").

### `stats.rs`, `archetype/stats.rs` (changed)

`ArchetypeStats.stamps`.

### `ffi.rs`, `ffi-smoke-test/mid_ecs.h`, `ffi-smoke-test/test.c` (changed)

The three C functions, their documentation in the header, and four checks in the C program.

### `crates/mid-remote` (changed)

`methods/stats.rs`: the new fields of `world.stats` and `world.changed_tables`. The method table also
feeds `rpc.discover`, so the new method is described there; the list in `tests/framing.rs` has 26
entries. `tests/tables.rs` is new.

### `crates/mid-editor` (changed)

`world.rs`. The three flags (`drawables_stale`, `transforms_fresh`, `structure_stale`) are gone. Two
`ChangeTracker`s replace them: `composed` (up to which tick the composed transforms are right) and
`viewed` (up to which tick the boxes, roots and row count were built). Each piece has the list of columns
it reads:

| Piece | Redone when, since its tracker |
|---|---|
| composed transforms (`propagate_transforms`) | any structure change, or `LocalTransform`, `ChildOf`, `Children`, `GlobalTransform` or `GlobalTransformLWC` was stamped |
| roots and row count | any structure change |
| boxes (`Drawable`s) | any structure change (the entity set, a disable, a switched-off `BoxShape`), or `GlobalTransform` or `BoxShape` was stamped |

`step()` marks the transforms composed (the app's `PostUpdate` composed them) and begins a tick; the next
`refresh()` redoes the boxes from what the frame stamped. `exit_play()` sets a flag that rebuilds
everything at the next refresh. `world_mut()` is a plain borrow now. A frame of play on a world with
nothing that moves redoes nothing.

## Cost

Memory: 8 bytes per column of a table (two `AtomicU32`) and 4 bytes per table (`structure`), plus 4 bytes
in `Archetypes` (`now`). Nothing per row.

Time, as instructions per operation under Callgrind (sandbox, 2026-12-20, release profile with LTO as in the
root `Cargo.toml`, rustc 1.97.x, x86_64). The first seven rows are `crates/mid-ecs/examples/diag_ir_ops.rs`
(the existing harness: the cost of an operation is the total of a run with it minus a run with only the
setup, over 10,000 operations; `get` over 200,000); the "before" is `origin/main` at `2b1e65f` built the same
way. The last six rows come from a temporary harness that was not committed (one table of 10,000 rows,
`Position` and `Velocity`; 100 passes of the query, or 20 rounds of 10,000 `get_static_mut`).

| Operation | before | after | change |
|---|---|---|---|
| `insert_bundle` (two components) | 997.0 | 1,109.1 | +112.2 (+11.3%) |
| `remove_bundle` (two components) | 838.5 | 864.5 | +26.0 (+3.1%) |
| `spawn` (two-component bundle) | 1,049.1 | 1,130.3 | +81.2 (+7.7%) |
| `spawn` then `insert_static`, one component | 767.9 | 811.0 | +43.1 (+5.6%) |
| `insert_static` on an existing entity | 550.1 | 589.2 | +39.1 (+7.1%) |
| `remove_static` | 478.6 | 482.6 | +4.0 (+0.8%) |
| insert then remove, one component | 1,245.8 | 1,370.9 | +125.1 (+10.0%) |
| `get_static` | 111.0 | 111.0 | 0 |
| `get_static_mut` (per call) | 138.0 | 150.0 | +12.0 (+8.7%) |
| `query_static_mut`, one table (per pass, 10,000 rows) | 60,577 | 60,592 | +15 (+0.02%) |
| `query_static_mut`, eight tables (per pass) | 62,859 | 62,986 | +127 (+0.2%, about 16 per table) |
| `query_changed`, one clean table (per pass) | 57,947 | 355 | -57,592 (-99.4%) |
| `query_changed`, one table with one write (per pass) | 57,947 | 57,989 | +42 (+0.07%) |

What this says. A structural operation pays 4 to 125 instructions for the stamps: an enter stamps every
column of the destination (choice 5) and each stamp is a sparse-set lookup and two stores, so the cost
grows with the number of columns and is highest where an entity both leaves and enters a table. A write
through `get_static_mut` pays one lookup and one store. A bulk mutable query pays once per table, which is
lost in the noise. A read (`get_static`) is untouched. A reader that finds a clean table (the point of the
gap) goes from a walk of every row to a few hundred instructions for the whole pass, and a reader that
finds a dirty table pays the 42 for the lookup it did not need.

The structural rows are the ones to watch: they are the operations behind the spawn, insert and remove
groups of `benches/ecs-vs-bevy-ecs` (`docs/ecs-vs-bevy-ecs.md`), and this adds up to 11% instructions to
them. **No timing was run** (Callgrind counts instructions, not time), so what that does to those
benchmarks is not known. A cheaper enter (stamp once per column of the destination instead of once
per pushed row of a bundle, or a stamp that skips a column the row did not carry) is possible and is left
to the optimisation pass, which waits for the ECS to be complete.

## Tests

| | before | after |
|---|---|---|
| `mid-ecs` lib tests, default features | 1,476 | 1,491 (13 in `archetype::table_stamps::tests`, 2 in `ffi::tests`) |
| `mid-ecs` lib tests, `--features reflect` | 1,632 | 1,647 |
| `mid-ecs` lib tests, `--all-features` | 1,637 | 1,652 |
| `mid-ecs` doctests | 43 and 46 | 43 and 46 |
| `mid-remote` lib tests, no features and `--features app` | 157 and 166 | 166 and 175 (9 in `tests/tables.rs`) |
| `mid-name` unit and `tests/lookup.rs` | 37 and 34 | 37 and 34 |
| `mid-editor` unit and `tests/editor.rs` | 133 and 41 | 143 and 41 (9 for what a refresh redoes and 1 random-edit run, all in `world.rs`) |
| C smoke test checks, with `MID_ECS_REFLECT` and without | 396 and 354 | 400 and 358 (the four new checks in each) |

The "before" column is `origin/main` at the time gap 6b was packaged (`docs/mid-ecs-toggle.md`); `origin/main` has
moved since, but none of the commits since touch `mid-ecs`, `mid-remote` or `mid-editor` sources.

**`archetype::table_stamps::tests`** (13):

- *A new row* stamps every column of its table and the structure tick, `added` and `changed` equal.
- *A clean table* is clean for a tracker that has seen it (`added`, `changed` and `structure` all report
  "not newer").
- *`get_static_mut`* marks `changed` and leaves `added` and `structure` alone.
- *A mutable query that writes nothing* marks the table and not the rows (the false positive of choice 10,
  pinned so that it cannot become a silent change).
- *A despawn* moves `structure` only, and *a move between tables* stamps both structures and the
  destination's columns.
- *A toggle* marks `structure`, and `added` on the way back on.
- *`check_change_ticks`* clamps the stamps together with the rows they cover.
- *A filtered data query* skips a clean table and still finds a dirty one.
- *The windows of a parallel query* mark the column once, before they split.
- *`every_reader_believes_the_stamp_before_it_looks_at_a_row`* plants a zero stamp ("nothing ever
  changed here") on a table whose rows say otherwise, and requires `query_changed`, the `Changed` filter,
  the run-time query and `static_component_changed_rows` to all come back empty. It is the only test
  that shows a reader consults the stamp at all; the other tests would pass if every reader ignored it.
- *`random_operations_keep_the_stamps_covering_and_the_readers_exact`* (40 seeds of 300 steps) and
  *`one_long_random_run`* (one seed, 4,000 steps) run the model: random spawns of three shapes, inserts,
  removes, despawns, a write through `get_static_mut`, a bulk mutable query that writes some rows, a
  toggle, a disable, a tick increment and a clock jump followed by `check_change_ticks`. After every
  step it checks three things: the stamps cover every row (`check_stamps`); the structure tick moved in
  exactly the tables whose entity list changed or that saw a toggle; and for four `last_run` values
  (zero, the current tick, one before it, a few before it) a "not newer" answer of the table functions is
  never wrong (no row of that column is newer), and `query_changed` and `query_added` return exactly the
  rows a brute-force walk over the raw row ticks finds. The model does not drive the run-time query or
  the C functions; the reader test above and the two `ffi::tests` cover those.

**`ffi::tests`** (2): the three C functions follow writes, spawns and despawns (with the tick discipline
of read, increment, write), and they return the errors of the row functions: `NullPointer`, `NotFound`
for an unknown archetype or component, and for a registered component the archetype does not hold.

**`tests/tables.rs` in `mid-remote`** (9): the `structure` and `columns` of `world.stats`; a clean table
not listed; `since` defaulting to 0 and `null` counting as not given; a write listed as changed and not
added; a spawn as added, changed and structure and a despawn as structure only; only the touched table
listed; a disable as structure; `since` validated like the `since` of `world.query` (the `u32::MAX`
case asserts only that it is accepted, because a tick is a wrapping counter and that value is "two ticks
ago" in a world at tick 1); and the method working without a registry.

**`mid-editor` `world.rs`** (10): a refresh with nothing changed redoes nothing; the first refresh builds
everything once; editing a component no piece reads redoes nothing; moving an entity recomposes and
redraws but keeps the rows; changing a box redraws only; a spawn and a despawn redo the rows and the
boxes; a disable and a switched-off box leave the drawn set; a frame of play does not compose twice, and
an empty world redoes nothing; leaving play rebuilds everything; and
`random_edits_leave_the_view_equal_to_a_full_rebuild` (30 seeds of 160 steps of random spawns,
despawns, moves, reparents, box edits, disables and toggles, each step compared with a forced full
rebuild of the view).

**C smoke test**: four new checks after the "changed since last_run" check: the three functions agree
with the row functions after a write, an insert and an entering row; all three report clean at the tick
now; `NOT_FOUND` for an unknown component or archetype; `NULL_POINTER` for a null world.

## Not built yet

- **The exact write stamp** (decision 1): stamp on the `DerefMut` of a `Mut` (or on a `&mut` handed to a
  system that really wrote) instead of on the hand-out. It removes the false positive of choice 10 and
  costs a store per dereference; to be decided after a bench run of the mutable query paths.
- **The data-filter skip in exclusive mode** (choice 7): a `Mut` term holds the columns, not the table.
- **A `+watch` that skips a clean table.** The watch methods still walk what they walked.
- **Stamps for the Sparse Shell.** It has no tables.
- **A stamp per chunk of a table** (finer than per table and column), if a table is large and one row is
  written every frame.
- **`register_toggleable` refusing `mid_name::Name`:** part of gap 9.

## Verification status

Sandbox, Linux x86_64, rustc 1.97.x, 2026-12-19 and 2026-12-20. Built on `origin/main` `2b1e65f` (the
clone was fast-forwarded from `377de16` during the work; the commits in between touch only
`editor-android`, `mid-paint-cpu`, `mid-paint-cpu-ffi`, `mid-text-mdix` and their docs). No CI run yet.

- **Tests:** the table above. Every suite passes on the final tree: `mid-ecs` in the three feature sets
  with its doctests, `mid-remote` with and without `app`, `mid-name` (also all features), `mid-editor`,
  `mid-editor-ffi` and `mid-paint-cpu` (no file in the last two changed) and `mid-app` (62 tests and 2
  doctests). `cargo check --all-targets` passes for every crate that depends on `mid-ecs`
  (`mid-app`, `mid-editor`, `mid-editor-ffi`, `mid-name`, `mid-paint-cpu`, `mid-paint-cpu-ffi`,
  `mid-remote`, `mid-ui-text` and the four bench and example crates: `ecs-vs-bevy-ecs`,
  `headless-server`, `iter1-isolated`, `query2-ref-isolated`). The compiler's warnings for `mid-ecs` are
  the same per file as on `origin/main`: this gap adds none.
- **C smoke test:** compiled with `gcc -Wall -Wextra` (silent) against the shared and the static library,
  with and without `MID_ECS_REFLECT`: 0 checks failed (400 with `reflect`, 358 without); valgrind with
  `--error-exitcode=99 --leak-check=full` on the shared build: 0 errors, no leaks (3,862 allocations and
  3,862 frees with `reflect`, 1,888 and 1,888 without).
- **Mutation testing.** 48 hand-made mutants in three batches, each applied, tested and restored:
  - *The Core and its readers, 33 mutants, 30 killed.* They cover the stamp primitives (`mark_changed`
    a no-op, `mark_entered` forgetting `added` or `changed`, `Rows::enter`, `Rows::leave` and
    `mark_structure` not stamping), the push of a row, `get_mut_at` and `get_disjoint_mut_at` not
    stamping, the three places a query hands out mutable access (the exclusive `load`, `load_cell`, and
    the parallel `capture_written`), the clamp of the stamps and of the rows in `check_change_ticks`
    (five mutants), `column_dirty` ignoring `added_only` (killed in both directions), `structure_dirty`
    always false or inverted, `column_clean` always true, the toggle's `restamp` and `set_off`, the readers' handling of a table with no
    such column, the run-time query's and the data filter's skips inverted, and each of the four readers
    never skipping (killed by
    `every_reader_believes_the_stamp_before_it_looks_at_a_row`). The three survivors are equivalent:
    (21) `restamp` not marking structure, because `set_off(.., false)` marks it at the same tick; (25) the
    query's `change_rows` using `unwrap_or(false)`, and (26) the world's `change_rows` skipping on `None`,
    where `None` means the archetype has no such column and so no row to find.
  - *The API layer, 6 mutants, all killed:* the C `added` and `changed` swapped, the C structure result
    inverted, the C `NOT_FOUND` gate removed, the remote `added` and `changed` swapped, the remote
    `structure` always false, and the remote method listing clean tables.
  - *The editor, 9 runs, 6 killed.* The three survivors are `ChildOf` removed from `transforms_dirty`,
    `Children` removed, and both. They are equivalent: the Core never overwrites a component, so a
    reparent is a removal and an insert, and every link change is also a structure change, which
    `transforms_dirty` already tests. The two entries are kept on purpose (choice 14).
  - A machine restart in the middle of a run left one mutant applied in `toggle_store.rs`. It was found
    by comparing the file with a saved copy, restored byte for byte, and the mutants after it were run
    again; a final search found no mutant marker and every restored file matched its saved copy.
- **Random inputs:** the committed model (40 seeds of 300 steps and one of 4,000) and the editor's 30
  seeds of 160 steps, both in the table above. No larger temporary run was made.
- **Cost on existing paths:** the "Cost" table above, from Callgrind. Wall-time benchmarks not run.
- **`rustfmt`** is clean on every new file and on every changed line; the files that already differed on
  main (`ffi.rs`, `world.rs`) differ in the same number of hunks as on main, none in a line this gap
  changed. **Clippy** (`--no-deps`, all targets, `mid-ecs` with `reflect`, `mid-remote` with `app`,
  `mid-editor`, with `-A clippy::mut_from_ref`, which `origin/main` needs to compile `mid-ecs` under clippy)
  reported two findings in lines this gap wrote (a complex return type, which is now a type alias, and a
  loop over a map's keys); both are fixed. The findings in lines it did not write were not compared one by
  one with main.
- **Failing on `origin/main` too, not touched here:** `cargo check --workspace --all-targets` fails in
  `mid-log` (its lib tests call `LogEntry::new` with six arguments, it takes seven; confirmed on a clean
  export of `origin/main`), in four `mid-math` benches (`camera`, `vs_all`, `vs_curves`, `vs_mat4_fastest`:
  mismatched types, and `unsafe` blocks where the command line denies `unsafe-code`) and in `mid-trace`.
  None of them depends on `mid-ecs`; only `mid-log` was re-run on `origin/main`.
- **Not verified:** wall-time benchmarks; `wasm32`, i686, macOS, Windows, Android, Miri; Rust 1.75 (the
  code was written without anything newer, and read for it, but only rustc 1.97 was available); rustc
  1.100.1 (the CI compiler); the new workflow `mid-table-changes-test.yml` was not dispatched, and neither
  were `mid-toggle-test.yml` (6b) or `mid-disable-test.yml` (6a).

## CI and Workflows

- `.github/workflows/mid-table-changes-test.yml` (new, gap 13): manual dispatch only. It is
  `mid-toggle-test.yml` with the crate label `mid-table-changes`: tests `mid-ecs` with and without
  `reflect`, `mid-remote` (with and without `app`), `mid-name` (also with all features) and `mid-editor`
  with `mid-editor-ffi` and `mid-paint-cpu`; builds `libmid_ecs` with `reflect`, compiles
  `ffi-smoke-test/test.c` with `-DMID_ECS_REFLECT` against the shared and the static library, runs it, runs
  it under valgrind, then builds without `reflect` in a separate target directory and does the same without
  the define; checks `wasm32-unknown-unknown` and tests i686. Every check runs; the last step fails the run
  if one failed. `rustfmt` and clippy are reported and do not fail the run. It reuses
  `scripts/parse_test_results.py` and `scripts/mid_ecs_ffi_results.py`.
- **Not run yet.** The file was read back as YAML and the shell of its steps was syntax-checked with
  `bash -n`; it has not been dispatched, and `wasm32` and i686 could not be installed in this sandbox.
- The `mid-disable Tests` and `mid-toggle Tests` workflows have still never been dispatched.

## Fixes and Problems

### A model that jumped the clock past the contract of `check_change_ticks`
The first version of the random test moved the world's tick by up to `MAX_CHANGE_AGE + 1` per step and
ran `check_change_ticks` now and then. Two such jumps in a row broke the stamp invariant, because the
clamped age of a stamp plus the jump passed 2^32 and the age wrapped. This is the existing contract of
`check_change_ticks` (the total jump between two checks must keep the clamped age plus the jump under
2^32), not a flaw of the stamps: a row tick breaks the same way. The model now jumps by at most 10^9 per
step and checks after each jump.

### `static_component_changed_rows` is gated on FFI registration
The first brute-force comparison in the model asked it for types that were never registered for FFI and
got `None`. The brute force reads the ticks through `ticks_in` (not gated, as the run-time query does) and
the typed readers are compared through `query_changed` and `query_added`.

### An approved "fix" that was not a bug
See choice 16.
