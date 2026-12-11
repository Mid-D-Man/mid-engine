# mid-name

## Overview

`mid-name` gives entities names and finds them by path. It is gap 4 of
`docs/research-ecs-comparison.md` and the `Name` part of `docs/mid-nodes.md` (N3), built 2026-12-06
and 2026-12-07.

| Piece | What it is |
|---|---|
| `Name` | A Sparse Shell component: a non-empty string and its cached hash |
| `EntityPath` | A list of names, written `Player/Arm` as text or as a list of strings |
| `WorldNames` | A trait that adds `spawn_named`, `set_name`, `name_of`, `remove_name`, `find_by_path`, `find_child_by_path` and `path_of` to `World` |
| `register_name` | Makes `Name` readable and writable through reflection, as `mid_name::Name` |
| `mid_name_*` | Five C functions over a `mid_ecs` world handle |

It is a crate of its own because `mid-ecs` stays generic (N2 in `docs/mid-nodes.md`). It depends on
`mid-ecs` (feature `reflect`) and `mid-reflect`, nothing else. `mid-remote` and `mid-editor` depend
on it.

How a lookup works, in four rules:

1. The first segment is looked for among the **root** entities, those with no parent, by scanning
   every `Name`. Among equal names the entity with the lowest index wins.
2. Each later segment is looked for among the children of the entity found so far, in the order of
   `Children`. The first child with that name wins.
3. There is no backtracking. The first match at a level is the only one tried.
4. There is no index. A root lookup is one pass over the named entities.

Two forms say the same path. The text form joins names with `/` and is strict: no leading or
trailing `/`, no empty segment, no escape. The list form is one string per segment and is the only
way to write a name that contains `/`.

```rust
use mid_ecs::World;
use mid_name::{EntityPath, WorldNames};

let mut world = World::new();
let player = world.spawn_named("Player").unwrap();
let arm = world.spawn_named("Arm").unwrap();
world.set_parent(arm, player).unwrap();

let path = EntityPath::parse("Player/Arm").unwrap();
assert_eq!(world.find_by_path(&path), Some(arm));
assert_eq!(world.path_of(arm), Some(path));
```

## Decisions

Asked of the maintainer on 2026-12-04 and 2026-12-06:

| Question | Answer |
|---|---|
| Path syntax | `/` as the separator, plus an array form. A name that contains `/` is reachable by the array form only |
| Duplicate sibling names | Allowed. The first match wins, in `Children` order |
| Where `Name` lives | A separate crate, `mid-name` 0.0.1, depending on `mid-ecs`. Not in `mid-ecs`, not in `mid-nodes` |
| Storage | Sparse Shell, so naming or renaming never moves an entity to another archetype |
| First segment | Scan the roots (entities with no parent). Lowest entity index wins. No index resource |
| Entity parameters on the wire | A number stays a number. A string or an array in any `entity` parameter is a path, and a string of digits is a path |
| Wire additions | `world.resolve_path`, `world.entity_path`, `with_path: true` in `world.query`, and a `name` term in `world.query` (exact match, not a path) |
| The editor's own `Name` | Replaced by `mid_name::Name` in the same pass |
| `mid-remote` dependency | Always, not behind a feature |
| Registry name and wire value | `mid_name::Name`, value `{"name": "Arm"}` |
| Empty names | Refused. An entity is unnamed by having no `Name` |
| String paths | Strict: an empty segment, a leading `/` or a trailing `/` is refused |
| The struct | Private fields and a cached hash. FNV-1a, 64 bit |
| Rust API | An extension trait on `World`, `WorldNames` |
| C API | By entity number: `mid_name_set`, `mid_name_get`, `mid_name_remove`, plus `mid_name_resolve` and `mid_name_path_of` |

Taken without asking, so flagged:

- **`find_child_by_path(parent, path)`** looks from a given entity instead of from the roots. Nothing
  in the protocol uses it yet.
- **`path_of` is `None` when the entity or any ancestor has no name,** and on the wire that is
  `null`, not an error. A path that skips an unnamed ancestor would lead somewhere else.
- **`path_of` and `find_by_path` agree only when names are unique at each level.** With twins, the
  first match can hide the entity or stand in for it. The tests state exactly when.
- **`Display` of an `EntityPath` is lossy for a name that contains `/`.** `has_text_form` tells
  whether the text form can say a path, and the C function `mid_name_path_of` answers
  `INVALID_ARGUMENT` for a path that fails it.
- **`NameError` has two cases,** `Empty` and `NotAlive`. `set_name` checks the text first.
- **Hosts register `Name` themselves** (`mid_name::register_name`). `mid-ecs` cannot depend on
  `mid-name`, so `register_core_components` does not know it.

## Modules

### `lib.rs`

**What it does:** crate documentation with a runnable example, the module list and the re-exports:
`Name`, `NameError`, `EntityPath`, `PathError`, `register_name`, `NAME_TYPE`, `WorldNames`. `ffi`
is a public module.

**Decisions:** `crate-type` is `lib`, `cdylib` and `staticlib`, like `mid-ecs` and `mid-remote`, so a
C host can link it.

**Tests:** the doctest on the crate.

### `name.rs`

**What it does:** `Name` and `NameError`. A `Name` keeps its text and an FNV-1a hash of it, so a
lookup compares one number before it compares text. `Name::new` refuses the empty string; `set`
replaces text and hash together and leaves the name as it was on error; `hash_of` computes the hash
of a text once for a whole scan. Equality needs the same hash and the same text.

**Decisions:**
- **The fields are private.** A public `String` field would let code change the text and leave a
  stale hash, and a lookup would then miss.
- **FNV-1a, because it is fixed by definition.** The hash is the same on every platform and in every
  release, which a `std` hasher does not promise. It is never written to the wire or to a file.
- **`matches_hashed` checks the hash and then the text.** A hash collision cannot give a wrong
  answer.

**Tests:** 11 unit tests in the file: the empty name, the published FNV test vectors, the cached
hash, `set`, `matches_hashed` with each half wrong, equality when two hashes are equal and the
texts are not (the hash is forged inside the module, because no short collision is known), and the
`std::hash::Hash` contract.

### `path.rs`

**What it does:** `EntityPath` and `PathError`. `parse` reads the text form, `from_segments` the
list form; `segments` gives the names back; `has_text_form` says whether the text form can say the
path. `PathError` is `Empty` or `EmptySegment(position)`.

**Decisions:**
- **Strict text form,** as decided: a mistyped `Player//Arm` is an error and not a lookup that
  quietly finds nothing.
- **No escape for `/`.** A name that contains `/` is written in the list form, as decided.

**Tests:** 9 unit tests in the file: splitting, each refusal and its position, spaces and dots as
ordinary characters, a slash inside a list segment, equality of the two forms, and `Display`.

### `world.rs`

**What it does:** `WorldNames` and its implementation for `World`: the seven methods in the
overview table. Roots are found by scanning `Name`; later segments by walking `Children`.

**Decisions:**
- **A scan for the root, not an index,** as decided. The scan costs one pass over the named
  entities and needs nothing kept in step with renames or reparenting.
- **Lowest index wins among equal roots, whatever the order they were named in.** A test names the
  higher index first, then the lower, then removes the lower, and checks the answer each time.
- **`find_child_by_path` checks nothing about the parent.** `World::children` already gives an
  empty slice for an entity that is not alive, so a dead parent finds nothing.
- **The scan for the root includes disabled entities (gap 6, 2026-12-11).** Queries skip a disabled
  entity by default (`docs/mid-ecs-disabling.md`), and the scan is a query, so it names
  `IncludeDisabled`. A name is an identity and not a query result: with the default, `path_of` would
  give a path for a disabled root that `find_by_path` then refused, and a disabled root could not be
  found by name to be enabled again. Later segments walk `Children`, which is not filtered. The
  lowest-index rule is unchanged and applies among disabled and enabled roots alike. A plain
  `World::query::<Name>()` still skips disabled entities. This was my choice, not asked.

**Tests:** `tests/lookup.rs`, 34 tests (5 for disabling: a disabled root found by name and by
path, a disabled child below an enabled root, a path that round-trips through a disabled ancestor,
the lowest index winning among equal root names even when that one is disabled, and a plain query for
names skipping a disabled entity). They cover naming and renaming, equal root names, equal
sibling names, an unnamed entity in the middle of a chain, moves and renames changing what a path
reaches, a despawned parent taking its named children out of every lookup, a reused slot not
inheriting a name, the exact cases where `path_of` and `find_by_path` disagree, names that look
like path syntax, and one test that compares every path of one to four segments over a small
alphabet with an independent model, on 200 random forests with parenting, despawns, renames and
unnaming.

### `reflect.rs`

**What it does:** `Reflect` for `Name`, written by hand, and `register_name`, which registers it as
a Sparse Shell component under `mid_name::Name`. The value is `{"name": "Arm"}`.

**Decisions:**
- **Written by hand, not with the macro,** because the struct keeps a hash that the value leaves
  out, and building one from a value has to refuse the empty string. The refusal is an
  out-of-range error at the field `name`.
- **The value is a map with one field,** as decided, not a bare string.
- **The hash is not in the value.**

**Tests:** 8 unit tests in the file: the value, the hash staying out of it, wrong shapes, the empty
name refused at the field, missing and unknown fields named, and a registered `Name` read and
written through a world.

### `ffi.rs`

**What it does:** the C API, declared in `ffi-smoke-test/mid_name.h`, on the `MidEcsWorld` handle of
`mid-ecs`:

| Function | Does |
|---|---|
| `mid_name_set(world, entity, name)` | Names an entity. Empty or non-UTF-8 text is `INVALID_ARGUMENT`; a dead entity is `NOT_ALIVE` |
| `mid_name_get(world, entity, buf, capacity)` | Copies the name and a NUL out. A null buffer measures. Too small a buffer writes nothing |
| `mid_name_remove(world, entity)` | Takes the name off. `NOT_FOUND` if there was none |
| `mid_name_resolve(world, path, out_entity)` | Text-form path to entity number, written only on success |
| `mid_name_path_of(world, entity, buf, capacity)` | The text-form path of an entity. `INVALID_ARGUMENT` when a name on it contains `/` |

**Decisions:**
- **By entity number,** as every other function of the `mid_ecs` C API.
- **Status codes are `mid_ecs`'s own** (`MID_ECS_*`), so a C host has one set to know.
- **Every entry point catches panics,** and a null pointer is refused before anything is used.
- **A name set from Rust can hold a NUL byte,** which a C string cannot tell from its end. The
  length returned is the full length; the C side reads up to the first NUL.

**Tests:** 9 unit tests in the file, and `ffi-smoke-test/test.c`: 56 checks.

### `tests/lookup.rs`

**What it does:** the integration tests of `WorldNames`, described under `world.rs`.

## Known limits

- **No backtracking.** `A/B` finds nothing when the first root named `A` has no child `B`, even if
  a later root named `A` has one. The same holds at every level.
- **A root lookup scans every named entity.** It costs the same however deep the path is. There is
  no index.
- **A name that contains `/` can be reached by the list form only.** The text form, the C functions
  `mid_name_resolve` and `mid_name_path_of`, and the REST model cannot say it.
- **Names are compared as written.** Case, spaces and Unicode form all matter; nothing is trimmed
  or normalized.
- **`Name` is a Sparse Shell component,** so `query_static` and archetype queries do not see it.
  Read it with `World::get` and iterate it with `World::query`.
- **A world only answers for `mid_name::Name` over the wire when the host registered it.**
  `mid-ecs` cannot register it. Path parameters do not need the registry; the `name` filter does.
- **A watch started with a path follows the entity the path found at that moment,** not the path.
  `world.query+watch` has no `name` and no `with_path`.
- **No relative paths** (`..`, `.`), no wildcards, no scene files.

## Verification

Sandbox, Linux x86_64, rustc 1.97.0, 2026-12-07. No CI run yet.

| | count |
|---|---|
| `mid-name` unit tests | 37 |
| `mid-name` `tests/lookup.rs` | 29 (34 since 2026-12-11) |
| `mid-name` doctests | 4 |
| `ffi-smoke-test/test.c` against `libmid_name.so` and `.a` | 56 checks, none failed |
| valgrind on the C program (shared library) | 175 allocations, 175 frees, no errors |

- **Mutation testing.** 38 hand-made mutants over `path.rs`, `name.rs`, `world.rs`, `reflect.rs` and
  `ffi.rs`: the empty checks, first against last match, lowest against highest root, the order of
  the checks in `set_name`, the hash constants, the status codes, the buffer size test, and others.
  Thirty-six were caught on the first run. One survived: `Name` equality that ignored the text when
  the hashes were equal. It now has a test. One is equivalent and stays alive: dropping the
  liveness check in `find_child_by_path`, because `World::children` already answers an empty slice
  for a dead entity.
- **Random requests.** The names and paths carried by `mid-remote` were fuzzed together with this
  crate: see `docs/mid-remote.md`, "Verification".
- **Cost on existing paths.** No file of `mid-ecs` changed, so there is nothing to compare under
  callgrind. (Gap 6, 2026-12-11: `world.rs` now scans with `IncludeDisabled`; the cost is that of
  `docs/mid-ecs-disabling.md`, "Cost".)
- **Disabling, 2026-12-11.** `mid-name` 37 unit and 34 in `tests/lookup.rs` (before, 29), 4 doctests,
  all passing, also with `--all-features` (75 in all); clippy reports what it reports on main and
  `rustfmt` is clean. The mutant that removes `IncludeDisabled` from the scan is caught by the
  first of the five new tests.
- **Clippy** reports nothing in `mid-name`. `rustfmt` is clean.
- **Not verified:** `wasm32` and i686 (the targets cannot be downloaded in the sandbox), macOS,
  Windows, Android. `mid-name` cannot be checked on rustc 1.75 because `mid-ecs` does not build
  there.

## CI and Workflows

- `.github/workflows/mid-name-test.yml`: manual dispatch only. Tests `mid-name`, and the crates that
  changed for it: `mid-remote` (with and without `app`) and `mid-editor`, with `mid-editor-ffi` and
  `mid-paint-cpu`, whose golden images draw the names. Builds `libmid_name`, compiles the C program
  against the shared and the static library and runs it, runs it under valgrind, checks
  `wasm32-unknown-unknown`, and tests `mid-name`, `mid-editor` and `mid-remote` on i686. Every check
  runs; the last step fails the run if one failed. `rustfmt` and clippy are reported and do not fail
  the run, and clippy reports only what it finds in `mid-name`, `mid-remote` and `mid-editor`,
  because `mid-math` has findings of its own. Results go to the job summary and an artifact.
- It reuses `scripts/parse_test_results.py` and the two C-log readers in
  `scripts/mid_ecs_ffi_results.py`. The C program ends with `=== N check(s) failed ===`, the line
  that reader looks for.
- **Not run yet.** The result parsing and summary code was run here on real local logs and the
  workflow file was read back as YAML; the workflow itself has not been dispatched.

## Fixes and Problems

### `name.rs`
- Mutation testing found that equality had no test with equal hashes and different text. A
  mutant that compared only the hashes passed every test. A test that forges the hash inside the
  module now covers it.

### `world.rs`
- **A disabled root could not be named (2026-12-11).** The scan for the first segment of a path was a
  query over `Name`, so once an entity was disabled it was skipped, `find_by_path` returned nothing
  for it and `path_of` still produced a path for it. The scan now includes disabled entities.
- The plan for the editor said its `Name` was a Sparse Shell component. It was an Archetype Core
  component in the spawn bundle. A bundle holds Core components only, so `spawn_demo` now spawns
  the bundle and names each cube afterwards (`docs/mid-editor.md`, "`scene.rs`").
