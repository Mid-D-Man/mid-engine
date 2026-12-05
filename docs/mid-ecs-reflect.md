# mid-ecs reflect

## Overview

The bridge between `mid-reflect` and `mid-ecs` (roadmap T1b). It reads, replaces, adds and removes
an entity's components by registered name, through `Value`s. A name and a value go in, a name and a
value come out, and the caller never names a Rust type. That is what an inspector, a scene loader
and the remote protocol need.

Source: `crates/mid-ecs/src/reflect.rs` and `reflect_query.rs`, behind the `reflect` feature of
`mid-ecs`, plus `World::static_component_types` in `world.rs`, which is always compiled.
`reflect_query.rs` (gap 1) adds run-time queries by name that return entities and values, a JSON
form of them, and one C function; see its section below. The shape follows Bevy's
`ReflectComponent` (read from the `Mid-D-Man/bevy` fork, `bevy_ecs/src/reflect/component.rs`): a
table of function pointers per component type, attached to the type's registration as type data,
with a constructor for hand-written tables. The differences are listed under "Decisions".

## Decisions

- **The bridge lives in `mid-ecs`, behind a feature, not in `mid-reflect`.** `mid-reflect` has no
  dependencies and builds on Rust 1.75. `mid-ecs` does not build there (`mid-collections` uses
  `usize::is_multiple_of`, and `rayon` needs 1.80). Keeping the bridge out of `mid-reflect` keeps
  that crate usable on its own. Bevy makes the same split: `ReflectComponent` is in `bevy_ecs`.
- **The feature is off by default.** A `mid-ecs` build without `reflect` has no new dependency and
  no new code. With it, `mid-reflect` comes in with its `math` feature, because the transform
  components hold `mid-math` types.
- **The enumeration is always compiled.** `World::static_component_types(entity)` yields the
  `TypeId` of every Archetype Core component the entity holds, in the order of its archetype's
  signature. It is empty for a dead entity. It checks `is_alive` itself: the archetype lookup is
  by index only, so a stale handle whose slot was reused would otherwise read the new occupant's
  components (a test covers this).
- **Archetype Core by default; Sparse Shell by opt-in.** `register_component::<T>` attaches a
  table that calls `insert_static`, `get_static`, `get_static_mut`, `has_static` and
  `remove_static`. `register_shell_component::<T>` (added with gap 1) attaches one that calls
  `insert`, `get`, `get_mut`, `has` and `remove` and is tagged `Storage::Shell`
  (`ReflectComponent::storage()`). A type lives in one storage, and the engine's own components
  live in the Core. A Shell component stamps no change tick (it has none), so `apply` on one
  changes nothing but the value.
- **`reflect_entity` lists a registered Shell component the entity holds, and counts only Core
  ones in `unreflected`.** The Core part is unchanged: it starts from the entity's Core signature.
  A Shell registration is asked directly (`contains`), because the Sparse Shell cannot list the
  types an entity holds without being told which. So an entity's Shell components that are not
  registered are not counted anywhere. No registration was a Shell one before gap 1, so no result
  changed.
- **`insert` adds or replaces.** `insert_static` is a no-op when the component is already there, so
  the table checks first and replaces through `get_static_mut`. Bevy's `insert` also replaces.
- **`apply` needs the component to be present.** A missing one is `ComponentReflectError::Missing`
  where Bevy panics. Dead entities are `NotAlive`.
- **Replacement fires no hooks and stamps the value as changed; adding fires the add hooks.** That
  follows from the calls above, and it matches how `get_static_mut` already behaves.
- **A bad value changes nothing, not even the change tick.** The value is parsed before the
  mutable access that stamps the tick. A test asserts both.
- **`ChildOf` goes through the hierarchy.** Applying or inserting it calls `World::set_parent`
  (which enables the hierarchy, refuses cycles and dead entities, and moves a child between
  parents), and removing it calls `remove_parent`. A raw `insert_static` would skip the cycle
  check. Refusals come back as `ComponentReflectError::Hierarchy`.
- **`Children` is read-only.** Apply, insert and remove all return `Refused`, because only the
  hierarchy hooks may write it. `Children::from_value` fails too, with the new
  `ErrorKind::Unsupported` in `mid-reflect`, so the registry's own `apply` and `construct` cannot
  be used to build one either.
- **An entity is its packed `u64`** (`Entity::as_ffi`), registered as `mid_ecs::Entity`. A handle
  read back from a value is checked against the world's generations like any other. Handles with a
  high generation exceed 2^53, so a JavaScript client reading the JSON would lose precision. Rust
  readers and `mid-cli` are not affected. The remote protocol sends the plain number
  (`docs/mid-remote.md`, "Decisions").
- **`reflect_entity` lists components in registration order,** not archetype order, so the list is
  stable from run to run. The cost is one pass over the registry per entity. It also reports how
  many components the entity holds that are not registered as components (`unreflected`), so an
  inspector can say so.
- **Stable names.** `mid_ecs::LocalTransform`, `mid_ecs::GlobalTransform`,
  `mid_ecs::GlobalTransformLWC`, `mid_ecs::ChildOf`, `mid_ecs::Children` and `mid_ecs::Entity`,
  chosen the way `mid-reflect` names its own types.
- **The type data carries the name,** so an error can say which component without the registry.
- **One C function, for the query.** Reflection is for Rust-side tools and the remote protocol, and
  the C surface already reads and writes spans by registered name, so the reflection operations
  above have no C counterpart. The exception is `mid_ecs_world_query_json` (gap 1), which returns
  entities and values as JSON; see "`reflect_query.rs`".

## API

| Item | What it does |
|---|---|
| `World::static_component_types(entity)` | The `TypeId`s of the entity's Archetype Core components (always compiled) |
| `ReflectComponent::of::<T>()` | Type data for a plain Archetype Core component |
| `ReflectComponent::of_shell::<T>()` | Type data for a plain Sparse Shell component |
| `ReflectComponent::storage()` | `Storage::Core` or `Storage::Shell` |
| `ReflectComponent::new(name, contains, get, apply, insert, remove)` | Type data with hand-written operations |
| `ReflectComponent::{name, contains, get, apply, insert, remove, set_path}` | The operations, on a `World` and an `Entity` |
| `register_component::<T>(&mut registry)` | Registers `T` and its contents, attaches `ReflectComponent::of::<T>()` |
| `register_shell_component::<T>(&mut registry)` | Registers `T` and its contents, attaches `ReflectComponent::of_shell::<T>()` |
| `register_component_with::<T>(&mut registry, data)` | The same with hand-written type data |
| `register_core_components(&mut registry)` | `LocalTransform`, `GlobalTransform`, `GlobalTransformLWC`, `ChildOf`, `Children` |
| `World::reflect_entity(registry, entity)` | Every registered component with its value, plus the unreflected count |
| `World::{reflect_component, has_reflected, apply_reflected, insert_reflected, remove_reflected, set_reflected_path}` | The same operations by registered name |
| `ComponentReflectError` | `NotAlive`, `UnknownComponent`, `NotAComponent`, `Missing`, `Refused`, `Value`, `Hierarchy` |
| `World::reflect_query(registry, &ReflectQuery)` | Entities by registered names, with values (see below) |
| `World::{set_type_registry, type_registry, query_json}` | The registry as a World resource; a query as JSON text |
| `ReflectQuery::{from_json, from_value}`, `QueryResponse::{to_json, to_value}` | The request and response as `Value` and JSON |
| `QueryError` | `UnknownComponent`, `NotAComponent`, `NoRegistry`, `ShellHasNoTicks`, `Spec` |
| `mid_ecs_world_query_json(...)` | The C function (feature `reflect`) |
| `ReflectResource::{of, new}`, `register_resource`, `register_resource_with` | Type data that reaches a resource by name (see below) |
| `World::{reflect_resource, insert_reflected_resource, apply_reflected_resource, remove_reflected_resource, set_reflected_resource_path}` | Resource operations by registered name |
| `ResourceReflectError` | `UnknownType`, `NotAResource`, `Missing`, `Refused`, `Value` |

## Modules

### `reflect.rs`

**What it does:** the `Reflect` implementations for `Entity`, `LocalTransform`, `GlobalTransform`,
`GlobalTransformLWC`, `ChildOf` and `Children`; the error type; `ReflectComponent` and its three
constructors (`of`, `of_shell`, `new`); the registration functions; and the `World` methods that look a component up by
registered name.

**Decisions:** the ones above. Also: the operations are plain `fn` pointers, as in Bevy, so the type
data is `Clone` and `Send + Sync` with no boxing, and a game's own components with special rules
use `ReflectComponent::new` the way `ChildOf` and `Children` do.

**Tests:** 35 in `reflect::tests` and 4 in `reflect::shell_tests` (the storage tag of each registration,
a Shell component read, replaced, inserted and removed by name, a dead entity refused, and
`reflect_entity` listing Shell components while `unreflected` counts Core only).
The 35 cover each `Reflect` implementation, registration
(idempotence, a name conflict), reading, every error, `apply` and its change stamp, `insert` as add
and as replace and its hook, `remove`, `set_path`, the hierarchy rules through reflection (insert,
move, cycle through insert and through apply, dead parent, remove, `Children` refused), and a
transform inserted from JSON feeding `propagate_transforms`.

### `world.rs`: `static_component_types`

**What it does:** the enumeration described above.

**Tests:** five in `world::tests`: the listed types, removal and other entities, a dead entity, a
Sparse Shell component not listed, and a stale handle whose slot was reused.

### `reflect_query.rs`

Gap 1 of `docs/research-ecs-comparison.md`, built 2026-12-03. The id-based core is
`World::dyn_query` (`docs/mid-ecs.md`, "`dyn_query.rs`: run-time queries (gap 1)"); this file puts
names and values on it. Feature `reflect`.

**What it does:** a `ReflectQuery` lists registered component names (`with`, `without`, `any_of`,
`added`, `changed`, `since`, `has`, `offset`, `limit`) and a `select` list. `World::reflect_query(
registry, &query)` runs it and returns a `QueryResponse { total, rows }`; each `QueryRow` holds the
entity, the `(name, Value)` of every `select` component the entity holds, and a `(name, bool)` for
every `has` name. `select` and `has` filter nothing: an entity that lacks a selected component is
returned without it.

**How a name resolves.** `registry.get(name)`, then the registration's `ReflectComponent` (no
component type data is `NotAComponent`), then the world's term for that type
(`World::dyn_term_for_type`). The *filter* follows what the world holds, not the registered storage
tag, so a registration whose tag is wrong still filters correctly (a test registers a Shell type as
Core); the *value read* goes through the tag, finds nothing for such a type and leaves it out. A
registered component nothing in this world has used is not an error: it matches nothing, as the id
layer's `Unseen` says. A name that is not registered is `QueryError::UnknownComponent`, in every
list, checked before anything is read. Repeats in `select` and `has` are answered once, in first
order, so each key of a response map appears once. A Shell name in `added`/`changed` is
`QueryError::ShellHasNoTicks(name)`, by the registered tag as well as by what the world holds, so a
Shell type no entity has yet is refused too.

**The registry lives in the World.** `World::set_type_registry(registry)` stores the `TypeRegistry`
itself as a resource (so `get_resource::<TypeRegistry>()` finds it) and returns the previous one;
`World::type_registry()` reads it. Types registered after it was stored go through
`get_resource_mut`. `World::query_json(&str) -> Result<String, QueryError>` runs a request from
JSON text against it. The text is parsed first: it is wrong whatever the world holds, so a malformed
request is `Spec` even in a world with no registry, which is `NoRegistry`.

**The JSON shape is Mid's own,** chosen by the maintainer over copying Bevy's `world.query`; the
remote protocol (gap 3, `docs/mid-remote.md`) wraps it as `world.query`. Request: one object, every key optional, **strict** (an
unknown key is an error, not ignored; `{}` matches every entity):

```json
{
  "with": ["game::Health"], "without": [], "any_of": [],
  "added": [], "changed": [], "since": 0,
  "select": ["game::Health"], "has": ["game::Shield"],
  "offset": 0, "limit": 100
}
```

The five name lists are lists of strings; `since`, `offset` and `limit` are non-negative integers
(`since` at most 4,294,967,295; `limit` may be `null`, meaning no limit). Anything else is
`QueryError::Spec` with a text saying which key and what was found. The JSON parser already
rejects a duplicate key and trailing text. Response:

```json
{"total": 3, "count": 2, "rows": [
  {"entity": 4294967296, "components": {"game::Health": {"current": 5, "max": 10}},
   "has": {"game::Shield": false}}
]}
```

`total` is every match, `count` the rows returned. All three top-level keys are always present, and
so are `components` and `has` in every row (empty objects when nothing was asked), so a client
never tests for a missing key. `entity` is `Entity::as_ffi`, the same `u64` the C API takes.
`components` is keyed by registered name in `select` order and holds only the components the entity
holds. Values are `mid-reflect` `Value`s as JSON (`Value::to_json`). **An entity above 2^53 is not exact
in a JavaScript number.** The generation is the high 32 bits and goes up by 2 each time an index is
reused (it is always odd for a live entity), so an id passes 2^53 after about a million reuses of one
index. The remote protocol sends the plain number.

**The C function** (`ffi.rs`, declared in `ffi-smoke-test/mid_ecs.h`, only in a build with the
`reflect` feature, because the names are registered through Rust):

```c
int32_t mid_ecs_world_query_json(const MidEcsWorld *world, const char *spec,
                                 char *out_buf, size_t out_buf_capacity,
                                 char *err_buf, size_t err_buf_capacity);
```

It returns the JSON's length in bytes without the NUL (`>= 0`). A NULL `out_buf` asks for the length
alone (the buffer needs one more byte); the real call runs the query again, so a world that changed
in between can need a bigger buffer, reported as `BUFFER_TOO_SMALL` like any other (nothing is
written to `out_buf` then). `err_buf` is optional; if given it **always** receives a NUL-terminated
text, empty on success (so an old message is never mistaken for this call's) and a message for a
person on failure, cut at a character boundary to fit. The status is the contract, not the text.

| Status | When |
|---|---|
| `NULL_POINTER` | NULL `world` or `spec` |
| `INVALID_ARGUMENT` | `spec` is not UTF-8, not JSON, not a valid request, names a Shell component in `added`/`changed`, or the result is over 2 GiB (narrow it with `limit`/`offset`) |
| `NOT_FOUND` | a name that is not registered or not a component, or no registry in the world |
| `BUFFER_TOO_SMALL` | `out_buf_capacity` is less than length + 1 |

The world is never changed. A test pins that `change_tick`, `entity_count` and `stats()` are the
same after a call. The fixture `mid_ecs_test_reflect_fixture_world_new` (a test fixture, like the
others) installs a registry with `"FfiHealthStatic"` (Core) and `"FfiHealth"` (Shell) and five
entities; `test.c` runs 15 checks against it when compiled with `-DMID_ECS_REFLECT`.

**Decisions not asked, so flagged:** an unknown name is an error, not an empty result (a typo
should not look like "nothing found"); the Shell in `added`/`changed` is an error, not ignored;
`limit`/`offset` are in the request (a console against a large world needs them); strict keys; the
C function reports through the existing status enum plus `err_buf`, not a new error type; the
registry is the `TypeRegistry` itself rather than a wrapper, so a game's own code and the C layer
read the same resource; `reflect_entity` lists registered Shell components (above).

**Cost,** callgrind Ir per query on the 1,000-entity world described in `docs/mid-ecs.md`, "`dyn_query.rs`":
`with A` through names, 750 rows and nothing selected, 106,472 (142 per row; the id query is 42, the
rest is building a `QueryRow` and its two empty lists); the same with `select A`, 836,102 (1,115 per
row, about 970 for the value read, the name `String` copied into each row and the row's list).
Resolving the names is a hash lookup per name, once per query. A response is built as `Value`s and
then written as text, so the copy is not avoided; a client that wants every row of a large world
should page with `limit`.

**Tests:** `reflect_query::tests` 25: values from both storages, `select` and `has` that do not
filter, names filtering across both storages together, repeated names, an unknown and a
non-component name in every one of the seven lists, a registered component nobody holds, a Shell
name in `added`/`changed` (also for one nobody holds), the wrong-tag registration above,
`added`/`changed` by name, `offset`/`limit`, a request read from every key, `{}`, `null` limit,
every kind of bad request with the text checked, the largest `since`, the response shape character
for character (including the empty forms), `count` against `total`, an entity with a full 64-bit
id, `query_json` without a registry and with the text checked first, `set_type_registry`
replacing and returning, and a randomized comparison (three seeds, 120 entities, 200 queries each)
against the existing `has_reflected`. `ffi::tests::query_json` 10: every key through C, the buffer
idiom (length query, exact, roomy with the spare capacity untouched, one short with nothing
written), every status, NULLs and bad UTF-8, the message buffer (cleared on success, cut to fit at
every size, never written past its capacity, optional, capacity 0), the C reply equal to the Rust
reply with the world untouched, and an entity id from a reply accepted by `is_alive`. `test.c` 15
checks; 342 in all, run against `libmid_ecs.so` and `libmid_ecs.a`, and clean under valgrind
(`--leak-check=full`, exit 0).

**Verified how:** see `docs/mid-ecs.md`, "`dyn_query.rs`: run-time queries (gap 1)", for the test
totals, the mutants (the name layer, the Shell reflection and the C function are in the same fifty-five,
fifty killed) and the cost on existing paths (identical). Formatting: `rustfmt` is clean on both new
files, and on every line this change touched in the files that already differed from `rustfmt`.

**CI.** `mid-ecs-test.yml` already runs the unit tests with `--features mid-ecs/reflect`, so the
Rust tests here run there with no change. The C smoke test needs `mid-ecs-ffi-test.yml` to build the
library with the feature and to compile `test.c` with `-DMID_ECS_REFLECT` (four lines; without them
the reflect checks are compiled out and the job passes as before with the 327 older checks).
`deploy-site.yml` also builds and runs the C smoke test, with default features, and is unchanged.

**Not done.** Value filters. Reading a field instead of a
whole component in `select` (`set_reflected_path` has the path syntax; reading by path would reuse
it). Reflecting a Shell component's *type list* per entity. Shell ticks, so `added`/`changed` could
cover the Shell. Not compiled for wasm32 here (the target is not installed in the sandbox).

### `reflect_resource.rs`

Built 2026-12-04 for the remote protocol (gap 3, `docs/mid-remote.md`): Bevy's `ReflectResource`.
Feature `reflect`.

**What it does:** `register_resource::<T>(&mut registry)` registers `T` and attaches a
`ReflectResource`, which reads, replaces, inserts and removes the resource by its registered name
with `Value`s. `set_path` changes one field. The `World` methods look a name up first.

**Decisions:**

- **A separate type data from `ReflectComponent`.** A type can be registered as a component, as a
  resource or as both; the two live separately in a `World`, and so do their registrations.
- **`insert` adds or replaces; `apply` needs the resource to be there** (`Missing` otherwise),
  the same split as for components.
- **The new value is built before the resource is borrowed mutably,** so a refused value changes
  nothing and does not stamp the resource changed.
- **Plain `fn` pointers,** like `ReflectComponent`. `ReflectResource::new` lets a game refuse an
  operation (a resource that must not be removed), with `ResourceReflectError::Refused`.
- **No C function.** C has no way to register a reflected type; the C side reaches resources
  through `mid-remote`.

**Tests:** eight in `reflect_resource::tests` (insert, read and remove by name; insert replacing;
`apply` on an absent resource; `set_path`; a refused value changing and stamping nothing; unknown
and non-resource names; one type as component and resource; a custom bridge that refuses) and the
module's doctest. With them `mid-ecs` has 1,428 lib tests with `--features reflect` and 1,433 with
all features (1,346 by default), and 45 doctests with `reflect` (42 without). The
module's mutants ran with the `mid-remote` ones (`docs/mid-remote.md`, "Verification").

## Not built yet

- **Entity remapping.** Bevy's `ReflectComponent::map_entities` rewrites the entity references in a
  component when a scene is loaded into another world. `ChildOf` holds one. Needed before scenes.
- **`take` and `copy`.** Removing a component and returning its value, and copying one between
  entities or worlds. Bevy has both.
- **Events when a reflected edit happens.** The editor's undo (E1) will want a before and after
  value; `apply` does not return the old one yet.
- **Reflection for the rest of the engine's components,** as they appear (`mid-nodes` names, the
  physics components, `mid-anim` players).

## Verification status

Sandbox, rustc 1.97.1, x86_64. Real CI: the maintainer reported the `mid-ecs 32-bit` workflow
(i686 tests and the `armv7-linux-androideabi` check) passing, and the `mid-ecs` test workflow
failing on its `wasm32` check, which the fix below addresses.

| | before | after |
|---|---|---|
| `mid-ecs` lib tests, default features | 1,193 | 1,198 (5 in `world.rs`) |
| `mid-ecs` lib tests, `--features reflect` | not applicable | 1,233 (35 in `reflect.rs`) |
| `mid-ecs` doctests | 40 | 40, and 41 with `reflect` (the module example) |
| lib tests with `--features reflect,scratch-arena` | not recorded | 1,238 |
| `mid-reflect` tests | 63 without `math`, 69 with | 64 without, 70 with (plus 4 doctests) |
| `mid-app` tests | not measured before | 49 (the crate is not changed) |

- Ten hand-made mutants of the bridge and the enumeration (apply without the presence check, insert
  that never replaces, `ChildOf` apply bypassing the hierarchy, `Children` apply allowed, the
  unreflected count fixed at zero, `set_path` that skips the write, `remove` that always reports
  true, the alive check removed from the enumeration, a wrong entity value, reversed registration
  order): all ten caught. Two survived the first version of the tests (the `ChildOf` bypass, which
  the cycle test did not reach through `apply`, and the missing alive check, which a plain dead
  entity does not expose); each got a test.
- `rustfmt` is clean on every file this change touches. `cargo fmt --check` on the whole crate
  still reports the same differences as on unmodified main, none in the new code. Clippy with
  `--no-deps` reports nothing in `reflect.rs`; it stops on two existing errors in `resource.rs`
  (a mutable borrow from an immutable input), which are on main as well.
- `mid-reflect` builds and passes on Rust 1.75 (74 tests with `math`, checked directly). `mid-ecs`
  does not build on 1.75 for the two reasons under "Decisions", before and after this change, so the
  floor check for the bridge itself is rustc 1.97 only.
- `cargo check --target wasm32-unknown-unknown` passes for `mid-collections`, `mid-ecs`, `mid-ecs`
  with `reflect`, `mid-reflect` with `math`, and `mid-app` with the feature. `cargo tree` for that
  target still shows no `rayon`, and shows `mid-reflect` when `reflect` is on. The first delivery
  was never checked on `wasm32`; see "Fixes and Problems".
- Not run in the sandbox: the C smoke test (no C surface changed) and the three benchmark crates
  (nothing they use changed).

## CI and Workflows

- `mid-ecs-test.yml`: the unit-test step now runs with `--features mid-ecs/reflect`, so it covers
  the default tests and the bridge in one run with the same output format; the build step and the
  `wasm32` step each gain a `cargo check` with the feature.
- `mid-ecs-32bit.yml` (new): runs `mid-ecs` (with `reflect`), `mid-app` and `mid-reflect` on
  `i686-unknown-linux-gnu`, and checks them for `armv7-linux-androideabi` without the NDK. It is
  the check the roadmap asked for on the phone's architecture, never done for the ECS before. It
  runs on a manual dispatch or on a commit or pull request title with `--mid-ecs-32bit` or
  `--mid-all`. It is separate from the editor workflow on purpose: a 32-bit failure in the ECS
  should not stop an APK build.

## Fixes and Problems

### The bridge's dependency was gated out of wasm32
The first delivery added `mid-reflect` to `crates/mid-ecs/Cargo.toml` just above
`[dev-dependencies]`. That position is inside the `[target.'cfg(not(target_arch = "wasm32"))'.dependencies]`
table that holds `rayon`, so the dependency existed on every target except wasm32, while the
`reflect` feature and `reflect.rs` still compiled there. Native and 32-bit builds passed; the
`wasm32` step of `mid-ecs-test.yml` failed with `unresolved import mid_reflect`. The sandbox had no
`wasm32` target when the change was built, so the check was never run. The dependency now sits in
the main `[dependencies]` table, and the `wasm32` checks above were run before delivering the fix.

### A mutation detector that counted failures as compile errors
The first mutation run printed "compile error" for eight of ten mutants. The detector matched
cargo's `error: test failed` line, which is what a killed mutant produces. Only the two mutants
that passed were real survivors, and they were the two that got new tests.
