# mid-ecs toggle

## Overview

Switching one component of one entity off without removing it: the per-component toggle (flecs'
`CanToggle`), for both storages. A type is opted in once with `World::register_toggleable::<T>()`; after
that `set_component_enabled::<T>(entity, false)` makes `T` absent to every query while its value stays
in the world, readable by handle. This is gap 6, part 6b, of `docs/research-ecs-comparison.md`; part
6a, disabling a whole entity, is in `docs/mid-ecs-disabling.md`.

Source: `crates/mid-ecs/src/toggle.rs` (the API and the lifecycle), `archetype/toggle_store.rs` (the
off bits of the Archetype Core), `archetype/toggle_match.rs` (which rows a query visits), the iterators
in `archetype/iter.rs`, `iter_mut.rs` and `iter_data.rs`, `filter.rs`, `data_filter.rs`,
`query_data.rs`, `dyn_query.rs`, `query.rs`, the Sparse Shell's off sets in `component.rs`, the row-move
sites in `archetype.rs`, `archetype/ffi_write.rs` and `world.rs`, the C functions in `ffi.rs`, the
clone and query code in `reflect_clone.rs` and `reflect_query.rs`, the JSON-RPC method in
`crates/mid-remote` and the inspector checkbox in `crates/mid-editor`.

## Decisions

All of these were chosen by the maintainer on 2026-12-11, asked rather than assumed.

- **Opt-in per type, in both storages.** `register_toggleable::<T>()` works for a type in the
  Archetype Core or in the Sparse Shell, whichever it ends up in, before or after an entity holds one.
  Every other type pays nothing.
- **Storage in the Core: a bitset per column in the table**, one bit per row, 1 = off, allocated on the
  first switch-off and dropped when the last row is back on.
- **Off means absent to queries, present by handle.** A term that needs `T` (`&T`, `Mut<T>`,
  `Ref<T>`, `Added<T>`, `Changed<T>`, `With<T>`) skips the entity; `Without<T>` matches it;
  `Option<&T>` reads `None`; `Has<T>` reads `false`. `get`, `get_static`, `get_static_mut` and
  `has_static` still see the value, and the value and the Core's change ticks are kept.
- **Switching behaves like a removal and an add.** Off runs the `on_discard` and `on_remove` hooks,
  fires `OnRemove` observers and records the removal in the removal log. On runs `on_add` and
  `on_insert`, fires `OnAdd` observers, and stamps the component's added and changed ticks, so
  `Added<T>` and `Changed<T>` see it.
- **Types the engine keeps structure for cannot be toggleable.** `register_toggleable` refuses
  `Disabled`, `InheritedDisabled`, every relationship type and every relationship target
  (`ChildOf`, `Children` and any type given to `enable_relationship`) with
  `ToggleError::StructuralType`. The answer also named `Name`; see choice 11 below.
- **Entry points:** the Rust API, two C functions, the JSON-RPC method `world.set_component_enabled`,
  the opt-in key `include_toggled` of `query_json` (and of `world.query`), and a checkbox in the
  editor's inspector.
- **A query opts in to the off rows per type**, with the filter `IncludeToggled<T>` (a tuple for
  several types); a `DynQuery` and `query_json` name the types in `include_toggled`.
- **Copying carries the off state.** A clone, a copy into another world and the editor's play snapshot
  keep a component off if it was off.
- **Raw enumerations do not skip.** The C functions that hand out spans and archetypes
  (`mid_ecs_world_archetypes_*`, the raw spans, `mid_ecs_world_static_query_since`) stay unfiltered, as
  in 6a. The header says so.

### Choices made while building, not asked

These were mine. Each is cheap to reverse; say if one should go the other way.

1. **A world-level flag keeps worlds that never toggle on the old path.** `any_off` is `false` until
   the first switch-off and never goes back. While it is `false` every query is the code it was before
   this gap. Once it is `true`, a query that mentions a toggleable type checks the off bits when it is
   created (see "Queries"), not per `next()`.
2. **Removing or despawning a component that is off does not run its removal a second time.** Switching
   it off already ran the hooks, the observers and the removal log; the later removal leaves them alone.
   Switching it on again after a removal is `NotPresent`.
3. **Inserting a `T` the entity already holds off.** In the Core, `insert_static` never replaces a
   held component (that is how it behaves for any held `T`, on or off), so it is refused (`false`) and
   the component stays off. In the Sparse Shell, `insert` replaces the value and the component stays
   off. A reflected insert and `world.insert_components` over a held, off Core value replace the value
   and the component stays off.
4. **The plain Sparse Shell iterators `World::query` and `query2` skip off rows and have no opt-in**,
   as in 6a (choice 1 there): they have no filter to lift it with. To see an off Shell row, use
   `query_data_filtered::<(Entity, &T), IncludeToggled<T>>`.
5. **`enable_relationship` panics if its type, or its target, was already registered toggleable**, with
   a message that names the type. The other order is the `StructuralType` error.
6. **The C functions work on Archetype Core ids only and cannot opt a type in.** Opting in is a decision
   of the code that registers the type, and C reaches only components registered for FFI. A type the
   typed API registered is not reachable from C.
7. **`world.query+watch` takes `include_toggled`, `world.get_components` adds an `off` key, and
   `world.list_components` still names an off component.** A `get_components` watch does not report a
   toggle; a `world.query+watch` does, as a row leaving or arriving.
8. **Optional terms pay one extra branch per row** (`OptFetch` in `query_data.rs`): an `Option<&T>`,
   `Has<T>`, `Option<Mut<T>>` or `Option<Ref<T>>` must tell "absent" from "off" for each row. Measured
   at +5.8% instructions on `Option<&T>` (see "Cost").
9. **Copying into a world that never opted the type in** copies the value and leaves it **on**, and the
   clone report says so (`SkipReason::NotToggleableInDestination`).
10. **In the editor, `Bob` and `BoxShape` are toggleable in the demo scene**, so the inspector has
    something to switch. The inspector draws a checkbox only on the lines of toggleable components.
11. **`mid_name::Name` is not refused.** On 2026-12-11 the answer was that types with structural hooks,
    `ChildOf` and `Name`, cannot be toggleable. `ChildOf` and the other relationship types are refused.
    `Name` has no hooks (it is a plain Sparse Shell component with a cached hash), `mid-ecs` cannot
    name a type of `mid-name`, and there is no step at which `mid-name` could mark it, so nothing in
    the code refuses it. No program in the repository opts it in (the editor's demo opts in `Bob` and
    `BoxShape` only). If a program did, `With<Name>` in the root scan of `mid-name` would skip an
    entity whose name is off, so a path starting at it would not resolve, while `name_of` and the
    child lookup (a walk over `Children`) would still see it. Whether to refuse it, and how, is open.
12. **The iterators were restructured while measuring this** (segments instead of archetype ids, free
    functions that load the next segment). The behaviour on a world that toggles nothing is the old
    behaviour and the query results are the same; see "Fixes and Problems", "A 3.7x regression that only
    Callgrind showed".

## API

| Surface | What |
|---|---|
| Rust | `World::register_toggleable::<T>() -> Result<(), ToggleError>` (idempotent; entities that already hold a `T` start on), `is_toggleable::<T>()`, `is_toggleable_type(TypeId)` |
| Rust | `World::set_component_enabled::<T>(entity, enabled) -> Result<bool, ToggleError>` (`Ok(true)` if the state changed, `Ok(false)` if it already was as asked and nothing ran), `is_component_enabled::<T>(entity) -> Option<bool>` (`None` for a dead entity or a component not held; `Some(true)` for any held component of a type that is not toggleable) |
| Rust | `set_component_enabled_by_type(entity, TypeId, enabled)` and `is_component_enabled_by_type`, for a type known only at run time (the C functions, the JSON-RPC method and the editor) |
| Rust errors | `ToggleError::{NotAlive, NotToggleable, NotPresent, StructuralType}`, `Display` and `Error` implemented, re-exported from `mid_ecs` |
| Rust filter | `IncludeToggled<T>`; a tuple of them for several types. Works in the typed filters and in the data filters |
| Dynamic query | `DynQuery::include_toggled: Vec<DynTerm>`; a term that is not toggleable, or `Unseen`, is ignored |
| JSON query (`reflect`) | `"include_toggled": ["game::Shield"]` in `query_json`, names checked like the other terms; `ReflectQuery::include_toggled: Vec<String>` |
| C | `int32_t mid_ecs_world_set_component_enabled(world, entity, component_id, bool enabled)`: `MID_ECS_OK`, `MID_ECS_NULL_POINTER`, `MID_ECS_NOT_ALIVE`, `MID_ECS_NOT_FOUND` (the id was never registered for FFI, or the entity does not hold the component), `MID_ECS_INVALID_ARGUMENT` (not opted in, or a structural type); nothing changes on an error. `int32_t mid_ecs_world_is_component_enabled(world, entity, component_id, bool *out_enabled)`: `*out_enabled` is written only on `MID_ECS_OK` |
| JSON-RPC | `world.set_component_enabled {entity, component, enabled}`, result `{"changed": bool}`; `include_toggled` on `world.query` and `world.query+watch`; an `off` key in the `world.get_components` result (the names of the components that are off; left out when there are none). Errors: `-32001` entity not alive, `-32004` the entity lacks the component, `-32005` not toggleable or structural, `-32602` for a missing or mistyped parameter (`enabled` must be a boolean) |
| Cloning | `SkipReason::NotToggleableInDestination { component }` |
| Editor | `Row::toggle: Option<Toggle { type_id, on }>`, `EditorWorld::set_component_enabled` and `component_name`, a checkbox on the header line of each toggleable component in the inspector (a tap is the editor's private `Action::ToggleComponent`) |

## What queries do with an off component

A component that is off is absent to the query families below, unless the query opts in with
`IncludeToggled` (or `include_toggled`): `query_static*`, `query_data*` (and the `_mut`, `_filtered`
and `_since` forms), the change queries, `World::query` and `query2` (Sparse Shell, no opt-in), the
`Query` system parameter (`iter`, `get`, `contains`, `count`, `is_empty`, `iter_many`, `par_iter`),
`DynQuery` and `query_json`.

| Term | Entity with `T` off |
|---|---|
| `&T`, `Mut<T>`, `Ref<T>` | skipped |
| `With<T>` | skipped |
| `Without<T>` | matches |
| `Added<T>`, `Changed<T>` | skipped (it is switching on that stamps them) |
| `Option<&T>`, `Option<Mut<T>>`, `Option<Ref<T>>` | the entity is visited, the term reads `None` |
| `Has<T>` | the entity is visited, reads `false` |
| `Or<(With<T>, ...)>` | `T` counts as absent in that arm |
| `IncludeToggled<T>` | `T` counts as present everywhere in the query |

Not filtered, by decision:

- access by handle: `World::get`, `get_static`, `get_static_mut`, `has_static`;
- structural enumeration: `World::entities`, `entity_count`, `archetypes_with`, `world.stats`,
  `world.list_components` and the raw C enumerations;
- the entity's archetype, which does not change when a component is switched.

## Modules

### `toggle.rs`

**What it does:** `ToggleError`, the registry of opted-in and structural types (`ToggleRegistry`), and
the `World` methods in "API". `set_component_enabled_by_type` finds where the entity holds the
component (Core or Shell), returns early if the state already is as asked, and then runs the
lifecycle: off fires the removal hooks while the component is still in place, flips the bit, and
records the removal; on flips the bit, stamps the Core's ticks (`Archetypes::restamp`), and fires the
add hooks. Queued hook commands are flushed at the end.

**Decisions:** the registry holds `TypeId`s, not component ids, so one answer covers either storage.
`register_toggleable` issues **no** Core id: the Core marks the id itself when it issues one, or at
once if the type already has one (`Archetypes::toggle_types`, `mark_toggleable_type`). Issuing an id
here once made a Shell type read as a Core type (see "Fixes and Problems").

**Tests:** 35 in `toggle::tests`, below.

### Storage: `archetype/toggle_store.rs`

**What it does:** `OffBits` (one `u64` word per 64 rows and a count of set bits), the table's
`take_toggles` and `put_toggles`, and the `Archetypes` methods that read and flip a bit
(`set_off`, `is_off`, `restamp`, `off_bits_of`).

**Decisions:** the bits are indexed by row, like the ticks, so they move with the row. Every place a
row leaves or enters a table calls `take_toggles` and `put_toggles` (insert, remove, the bundle forms,
the FFI writes, despawn), so the off state follows the entity through an archetype change, and a swap
remove carries the last row's bits into the hole it fills. A table that has no off row has an empty
`Table::off`, so a move pays one `is_empty` test. Rows at or past the table's length are always clear,
so a pushed row starts on.

**Tests:** 10 in `toggle_store::tests`: a fresh column and a default `Toggles` holding nothing, bits in
different words staying independent, `set` reporting a change only when the bit moves, clearing a row
past the words, the runs of on rows, and a swap remove in each of its four cases (the last bit moving
into the hole, an off row pulling an on row in, an on row pulling an off row in, the last row itself).

### Queries: `archetype/toggle_match.rs`

**What it does:** `Seg { id, start, end }` (an archetype and the rows of it a query visits; `end ==
Seg::WHOLE` means to the end of the table) and the functions that turn the matched archetypes into
segments (`matched_filtered`, `matched_one`, `matched_two`).

**Decisions:** a query picks its archetypes once, when it is created. Nothing off (the usual case, and
every world that never toggles): one whole `Seg` per matching archetype, chosen by exactly the test that
chose it before. A component the query mentions is off somewhere in an archetype: that archetype is
evaluated row by row with the same filter code and a presence test that says "has `T`" only for a row
whose `T` is on, and its visited rows become one `Seg` per run of consecutive rows. Only an archetype
with an off bit for a mentioned id takes that path; the cost is one pass over its rows when the query is
created, never per `next()`. A component is mentioned when it is a required term or the target of a
`With`/`Without`; `IncludeToggled<T>` takes `T` out of the mentioned set.

**Tests:** 3 in `toggle_match::tests`: a whole segment covering the table, a partial segment clamped to
it, and a data query cutting only the archetypes that have an off row.

### The iterators (changed): `archetype/iter.rs`, `iter_mut.rs`, `iter_data.rs`

`Iter1`, `Iter1Ref`, `Iter2`, `Iter2Ref` and `Iter2RefUncheckedAlways` walk segments. Loading the next
segment is a free `#[cold] #[inline(never)]` function (`load_segment`, `load_segment2`): when the
segment destructuring was inline in `next()`, `Iter1::next` stopped inlining and `query_static::<A>`
cost 3.7 times as many instructions. The mutable iterators (`IterMut1`, `IterMut2`, `IterMut2Ref`)
carve the disjoint windows out of the table's slices with `split_at_mut`, and `next()` has one
item-extraction site. The shared data iterator (`IterData`) holds a `Vec<Seg>` made by
`Archetypes::data_segments`: whole segments when nothing it reads is off, or when the query already
selects rows (`F::TRACKED` or a Shell term); otherwise the archetypes that have off rows among the
query's toggled ids are cut into runs of on rows. `IterDataMut` keeps its row-selection pass.

### `filter.rs`, `data_filter.rs`, `query_data.rs`, `query.rs`, `dyn_query.rs` (changed)

`IncludeToggled<T>` and `collect_lifted_toggles(&mut Vec<TypeId>)` on both filter traits (the lifts are
by `TypeId`); the data filters' Shell terms carry the off set and `Added`/`Changed` check it;
`OptFetch` for the optional terms; the change queries and the `Query` parameter's `get`/`contains`
check a row's bit; `DynQuery::include_toggled` and a plan in which a toggleable `without` term cannot
prune a table, because the off rows of that table lack the component.

### `component.rs` (changed): the Sparse Shell

Per toggleable Shell type, a set of the entities whose component is off (`off`), and the monotonic flag
`any_off`. Every removal path clears the entity's bit, so a reused slot never inherits one. The
Shell's own filters ask `off_set::<T>()` once per query.

### `archetype.rs`, `archetype/ffi_write.rs`, `world.rs`, `relationship.rs` (changed)

`take_toggles` and `put_toggles` at the row-moving sites; `remove_static`, `remove_bundle`, despawn and
the despawn removal log leave out ids that are off (their removal already ran); `enable_relationship`
marks its type and its target structural.

### `ffi.rs`, `ffi-smoke-test/mid_ecs.h`, `ffi-smoke-test/test.c` (changed)

The two C functions, null-safe like the rest, and `mid_ecs_test_toggle_fixture_world_new` (not part of
the public API: a world with one type registered and toggleable, one registered and not, and one
toggleable and held by nobody). The smoke test has a "Toggling a component" block.

### `reflect_clone.rs`, `reflect_query.rs` (changed)

The clone plan records which components of an entity are off and switches them off in the copy,
after the values are in, when the destination opted the type in; `SkipReason::NotToggleableInDestination`
otherwise. `ReflectQuery::include_toggled` and the `include_toggled` key.

### `crates/mid-remote`, `crates/mid-editor` (changed)

See `docs/mid-remote.md` and `docs/mid-editor.md`.

### Tests in `crates/mid-ecs/src/toggle.rs`

**What it does:** 35 tests of the API and of everything that skips: the error for each refusal and the
messages (`errors_name_what_is_wrong`); a type opted in before its first Core insert and a Shell type
getting no Core term; every Core query family with an off row; `With` and `Without`; optional terms and
`Has`; `Or` groups; `Mut` terms and a mutable plus a shared term in every run; the change filters and
change queries, and switching on stamping both `Added` and `Changed`; `IncludeToggled`, per type and as
a tuple; a row filter and a toggled term together visiting each row once; `par_iter` and `par_iter_mut`
over many batches; the `Query` parameter's `get`, `contains`, `count` and `iter_many`; the isolated
benchmark iterator; `DynQuery` over the Core and over the Shell; the Shell in `query`, `query2` and the
Shell-aware filters; hooks and observers on off and on; not running a removal a second time (a Core
removal, a by-id removal, a Shell removal, a despawn); an off bit following a row through a swap remove
and a migration; a column with no off row going back to the plain path; the Shell forgetting the state
when the component leaves; the by-handle accessors; and the insert rules of choice 3.

### `crates/mid-ecs/src/ffi.rs` tests (6 new) and the reflect tests (7 new)

The C functions: switching off and on, each status in its own test (`NULL`, not alive, not found, not
opted in), setting the state a component already has, the output left alone on an error, the raw
enumerations still listing an entity whose component is off, and a type only the typed API registered
not being reachable from C. The reflect tests: a clone keeping a component off, a copy between worlds
carrying the state when the destination allows it and holding the value on, with a report, when it does
not, a source with nothing to carry, and the JSON query's `include_toggled` (the effect, the name check
and the matching of `Without`).

## Cost

Callgrind, release build with LTO, 4,000 entities in four tables (`A+B`, `A+B+C`, `A`, `A+C`) plus Sparse
Shell components `S` and `T`, instruction counts per query, each query mode in a function of its own,
measured as the difference between 11 passes and 1 so that the world's setup cancels. "main" is the
tree this work started from (`399d46d`, a `git archive` export built with its own target directory).
The harness is not the one of 6a's table, so the absolute numbers do not compare with it.

| Query | main | now | change |
|---|---|---|---|
| `query_static::<A>` | 485,713 | 408,593 | -15.9% |
| `query2_static::<A, B>` | 266,827 | 268,599 | +0.7% |
| `query_static_filtered::<A, (With<B>, Without<C>)>` | 104,963 | 106,437 | +1.4% |
| `query_data::<(&A, &B)>` | 470,499 | 453,133 | -3.7% |
| `query_data::<(Entity, &A)>` | 688,490 | 612,057 | -11.1% |
| `query_data::<(&A, Option<&B>)>` | 750,483 | 794,350 | +5.8% |
| `query_data_filtered::<(&A, &B), With<C>>` | 200,692 | 203,339 | +1.3% |
| `query_data_mut::<(Mut<A>, &B)>` | 865,687 | 889,999 | +2.8% |
| `query_static_mut::<A>` | 690,680 | 653,556 | -5.4% |
| `query2_static_mut::<A, B>` | 711,009 | 553,169 | -22.2% |
| `query2_static_mut_ref::<A, B>` | 450,039 | 392,203 | -12.9% |
| `query::<S>` (Shell) | 884.6k | 884.6k | 0% (noise-limited: one main run read 824,595) |
| `query2::<S, T>` (Shell) | 8,244,653 | 8,204,763 | -0.5% |

- With toggleable types registered and nothing off, the numbers are identical to "now".
- With one entity off (Core `A` and Shell `S`), a query that mentions the type goes through the
  segment path and a Shell query pays the per-row set lookup: `query_static::<A>` 895,749,
  `query_static_filtered` 974,618 and the Shell `query::<S>` 2,406,823. That is the price of a world
  that uses the feature; a world that never switches anything off does not pay it.
- The Core iterators got cheaper because the restructuring (segments, free loaders, one extraction site
  in the mutable iterators) is a better shape than the one it replaced, not because of the toggle. The
  rows are the same rows in the same order.
- The two residuals are `Option<&T>` (+5.8%, the per-row branch of choice 8) and `Mut<A>` with a shared
  term in the data family (+2.8%).
- **Wall-time benchmarks were not run** (`bench-mid-ecs-archetype-core`, `bench-iter1-isolated`).
  Instruction counts are the evidence here.

## Tests

| | before | after |
|---|---|---|
| `mid-ecs` lib tests, default features | 1,422 | 1,476 (35 in `toggle::tests`, 10 in `toggle_store::tests`, 3 in `toggle_match::tests`, 6 in `ffi::tests`) |
| `mid-ecs` lib tests, `--features reflect` | 1,571 | 1,632 (also 4 in `reflect_clone::tests`, 3 in `reflect_query::tests`) |
| `mid-ecs` lib tests, `--all-features` | 1,576 | 1,637 |
| `mid-ecs` doctests | 42 and 45 | 43 and 46 (the example in `toggle.rs`) |
| `mid-remote` lib tests, no features and `--features app` | 141 and 150 | 157 and 166 (16 in `tests/toggled.rs`) |
| `mid-name` unit and `tests/lookup.rs` | 37 and 34 | 37 and 34 |
| `mid-editor` unit and `tests/editor.rs` | 122 and 41 | 133 and 41 (4 in `editor.rs`, 7 in `world.rs`) |
| `mid-paint-cpu` (five test files and one doctest) | 69 | 69 |
| C smoke test checks, with `MID_ECS_REFLECT` and without | 380 and 338 | 396 and 354 |

## Not built yet

- **An opt-in on the plain Shell `query` and `query2`.** They skip off rows and cannot be told not to
  (choice 4).
- **A toggle for a structural type** (`Disabled`, `InheritedDisabled`, relationships): refused on
  purpose. Their hooks keep structure in step with the component. `mid_name::Name` is not refused
  (choice 11); that is open.
- **A toggle that is not opt-in** (any component, with no registration): not asked for and not built;
  opting in keeps every other type free of the per-row and per-table bookkeeping.
- **A `get_components` watch that reports a toggle** (choice 7). A query watch does.
- **C access to a Shell component** (choice 6): C reaches Core components registered for FFI.

## Verification status

Sandbox, Linux x86_64, rustc 1.97.x, 2026-12-14. Built on `399d46d`; `origin/main` was still `399d46d`
when this was packaged. No CI run yet.

- **Tests:** the table above. Every suite passes on the final tree: `mid-ecs` in the three feature sets
  with its doctests, `mid-remote` with and without `app`, `mid-name` (also all features), `mid-editor`,
  `mid-editor-ffi`, `mid-paint-cpu` (the editor's golden scenes are unchanged) and `mid-app`.
- **C smoke test:** compiled with `gcc -Wall -Wextra` (silent) against the shared and the static
  library, with and without `MID_ECS_REFLECT`, with the commands of `mid-disable-test.yml`: 0 checks
  failed (396 with `reflect`, 354 without); valgrind with `--error-exitcode=99 --leak-check=full`:
  0 errors, 0 leaks (3,670 allocations and 3,670 frees with `reflect`).
- **Mutation testing.** 84 hand-made mutants in three batches (each applied, tested and restored):
  48 on the first build, 20 on the second, and 16 on the iterators after they were reworked. They cover
  the bit arithmetic, `take_toggles` and `put_toggles` at every row-moving site, the toggleable gate in
  the registry and in the Archetypes, the restamp on switching on, the off bit kept or cleared on
  removal, the segment cuts and the data-segment shortcut, each iterator's window carving, the
  `IncludeToggled` lifts, the dynamic query's pruning and presence tests, the Shell's off set, the C
  functions' checks, four in `mid-remote` (see `docs/mid-remote.md`) and four in `mid-editor` (the play
  snapshot forgetting or recording the switches, a tap that does not flip, an inspector box that shows
  "on" for an off component). Every mutant is now killed. The
  three batches had ten survivors that were real gaps (the restamp on switching on, an off
  bit kept after a removal, the Archetypes-level gate, the C call on a non-FFI id, removing a Shell
  value or a by-id component that is off, the benchmark iterator, a data query that selects rows, an
  always-cut segment, and `IterMut2Ref`'s pending window): each got a test, then was killed. One mutant
  was equivalent (a guard before `fire_removed` for an empty list); the guard was deleted. Ten older
  iterator mutants were superseded by the rework and were re-made on the new code.
- **Random inputs.** A temporary model-based test, not committed, ran random sequences over two
  toggleable Core types, a plain Core type, a toggleable and a plain Shell type, with hooks and removal
  counters, in three modes (normal, big tables, dense toggling): 300 seeds, then 6,000 seeds of 250
  operations, then 4,000 seeds of 250 operations again after the iterators were reworked (about 494
  seconds), each step checked against a model. Nothing found in the code. Two mistakes were in the
  model (the Core's `insert_static` never replaces). It was checked against twelve planted bugs: it
  caught ten (one of them, a row index masked to 5 bits, only after the dense mode was added); the
  other two are covered by unit tests, and one of those is the restamp, which the model does not
  track (it does not model ticks).
- **Cost on existing paths:** the "Cost" table above, from Callgrind. Wall-time benchmarks not run.
- **`rustfmt`** is clean on every new file and on every changed line; the three files that already
  differed on main (`ffi.rs`, `world.rs`, `golden/scenes.rs`) differ in the same number of hunks as on
  main, none of them in a line this gap changed. **Clippy** (`--no-deps`, all targets, `mid-ecs` with `reflect`, `mid-remote` with `app`,
  `mid-name`, `mid-editor`) reports exactly what it reports on main once `-A clippy::mut_from_ref` is
  given: without it, main itself fails to compile `mid-ecs` under clippy (two `mut_from_ref` errors in
  `resource.rs`, line 205). Four findings in my test code were fixed.
- **A timing test that fails now and then.** `schedule::tests_parallel::
  nothing_new_starts_once_a_system_has_panicked` depends on a thread being scheduled while another
  yields. It failed once in a full run during this work. Run alone 1,500 times, interleaved, it failed
  once on main (`399d46d`) and once on this tree: the same rate, so it is not caused by this gap.
- **Not verified:** wall-time benchmarks; `wasm32`, i686, macOS, Windows, Android, Miri; Rust 1.75 (the
  code was written without anything newer, and read for it, but only rustc 1.97 was available);
  rustc 1.100.1 (the CI compiler); the new workflow `mid-toggle-test.yml` was not dispatched; and
  `mid-disable-test.yml` (6a) was not dispatched either.

## CI and Workflows

- `.github/workflows/mid-toggle-test.yml` (new, gap 6b): manual dispatch only. It is
  `mid-disable-test.yml` with the crate label `mid-toggle`: tests `mid-ecs` with and without `reflect`,
  `mid-remote` (with and without `app`), `mid-name` (also with all features) and `mid-editor` with
  `mid-editor-ffi` and `mid-paint-cpu`; builds `libmid_ecs` with `reflect`, compiles
  `ffi-smoke-test/test.c` with `-DMID_ECS_REFLECT` against the shared and the static library, runs it,
  runs it under valgrind, then builds without `reflect` in a separate target directory and does the same
  without the define; checks `wasm32-unknown-unknown` and tests i686. Every check runs; the last step
  fails the run if one failed. `rustfmt` and clippy are reported and do not fail the run. It reuses
  `scripts/parse_test_results.py` and `scripts/mid_ecs_ffi_results.py`.
- **Not run yet.** The file was read back as YAML and the shell of its steps was syntax-checked with
  `bash -n`; it has not been dispatched, and `wasm32` and i686 could not be installed in this sandbox.

## Fixes and Problems

### A type with no Core entry was given a Core id
`register_toggleable` first asked the Core for an id for the type, so a type that lives in the Sparse
Shell got one too. The dynamic query then looked the type up by `TypeId`, found the Core id, and treated
a Shell type as a Core type. Registering now issues no id: the Core keeps the set of toggleable types by
`TypeId` and marks the id when it issues one (or at once, if the type has one). Lifts are by `TypeId` too
(`collect_lifted_toggles`). Regression tests are in `toggle.rs`.

### A 3.7x regression that only Callgrind showed
The first working iterators read the segment's fields in `next()` itself. The tests passed, and the
timing was not looked at until Callgrind ran against an export of main: `Iter1::next` had stopped
inlining, so `query_static::<A>` cost 1,808,457 instructions against 485,713 (3.7x), `query_static_filtered`
+335%, `query_data::<(Entity, &A)>` +41% and `query_static_mut` +18%. A non-inlined `&mut self` `advance`
method on `Iter1` was worse (+25%). What worked: free `#[cold] #[inline(never)]` functions that return
the next segment's slices (`load_segment`, `load_segment2`), a single item-extraction site in the mutable
iterators, and an inline cold block in the shared data iterator. A free function that returned the
data iterator's fetch was worse (`query_data::<(Entity, &A)>` +59%) and was not kept. The numbers in
"Cost" are the ones after the rework.

### A mutation runner that tested the last mutant
The mutation script restored a file from a `copy2` backup with `shutil.move`, which keeps the backup's
old modification time. Cargo then saw a file older than its build and kept the last mutant's binary: a
new test seemed to fail in a clean tree. The runners now touch the file after every restore (`os.utime`),
all modified files were touched, and the suites were run again clean. Editing `crates/` while a mutation
run is going invalidates its results for the same reason; two mutants were re-run for that.

### Two mistakes in the random test's model
The model assumed `insert_static` over a held Core component replaces it. It never does, on or off
(choice 3). The model was fixed, not the code.
