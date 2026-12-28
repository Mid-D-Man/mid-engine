# mid-ecs reflect

## Overview

The bridge between `mid-reflect` and `mid-ecs` (roadmap T1b). It reads, replaces, adds and removes
an entity's components by registered name, through `Value`s. A name and a value go in, a name and a
value come out, and the caller never names a Rust type. That is what an inspector, a scene loader
and the remote protocol need.

Source: `crates/mid-ecs/src/reflect.rs` and `reflect_query.rs`, behind the `reflect` feature of
`mid-ecs`, plus `World::static_component_types` in `world.rs`, which is always compiled.
`reflect_query.rs` (gap 1) adds run-time queries by name that return entities and values, a JSON
form of them, and one C function; see its section below. `entity_map.rs` and `reflect_clone.rs`
(gap 7) add entity remapping and copying; see "Entity remapping and cloning". `Disabled` and
`InheritedDisabled` (gap 6) are registered here, and `include_disabled` is a key of the query
request; see `docs/mid-ecs-disabling.md`. A component that was switched off (gap 6b) stays off in a
copy, and `include_toggled` is another key of the query request; see `docs/mid-ecs-toggle.md`. The shape follows Bevy's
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
| `EntityMapper`, `MapEntities`, `EntityMap`, `Outside` | Entity remapping (always compiled; see "Entity remapping and cloning") |
| `World::{clone_entity, clone_entities, copy_entities_from}` and the `_with` forms | Copy entities inside a world or into another one (feature `reflect`) |
| `CloneOptions`, `CloneReport`, `CloneError`, `SkipReason`, `ClonePlan`, `EntitySchema`, `ReflectMapEntities`, `register_map_entities` | What a copy is asked for, what it reports, and how the handles in it are found |
| `mid_ecs_world_clone_entity(...)`, `mid_ecs_world_copy_entities(...)` | The C functions (feature `reflect`) |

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
  "offset": 0, "limit": 100, "include_disabled": false, "include_toggled": []
}
```

`include_disabled` (gap 6, 2026-12-11) is a boolean, `false` when absent. A query skips disabled
entities, and the entities below one, unless it is `true` or one of the name lists names
`mid_ecs::Disabled` or `mid_ecs::InheritedDisabled` (`added` and `changed` count: they lift as
`DynQuery` terms do). `total` follows the same rule. Anything but a boolean is `QueryError::Spec`.

`include_toggled` (gap 6b, 2026-12-14) is a list of registered component names, empty when absent. A
component that is switched off on an entity (`World::set_component_enabled`) is absent to the query,
as if the entity did not hold it, unless the list names it: then the entity matches with the value
present. A name that is not registered is `QueryError::UnknownComponent`, as in the other lists, and
anything but a list of strings is `QueryError::Spec`. A name whose type was never opted in with
`register_toggleable` has no effect. `total` follows the same rule (`docs/mid-ecs-toggle.md`).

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

## Entity remapping and cloning

Gap 7 of `docs/research-ecs-comparison.md`. Source: `crates/mid-ecs/src/entity_map.rs` (always
compiled, no dependency on reflection) and `reflect_clone.rs` (feature `reflect`). The shape follows
Bevy's `MapEntities` and `EntityMapper`, with the copying done through the registry because
`mid-ecs` has no per-column clone.

An `Entity` names one entity of one world. Copy an entity and every component that holds a handle
to a copied entity has to point at the copy, or the copy would act on the original. That is
remapping. Copying is what needed it: cloning an entity, copying entities from one world into
another (a scene, a prefab), and the editor bringing back an entity that play despawned.

### Decisions

All of these were chosen by the maintainer on 2026-12-08.

- **Scope.** Remap, clone inside a world, copy between two worlds, and the editor restoring
  entities that play despawned (`docs/mid-editor.md`).
- **Handles are found two ways.** Automatically, by walking the reflected type of each component
  (`EntitySchema`: a field of type `mid_ecs::Entity` at any depth, in options, lists, arrays,
  structs and newtypes, including types that contain themselves or each other), and by an explicit
  override: a type that implements `MapEntities` and is registered with `register_map_entities`
  is mapped by its own code instead, wherever it appears. The override is for a handle stored as a
  bare number, or for a type where only some handles should move.
- **The default copy is one entity, no children, no parent.** `CloneOptions::with_subtree()` adds
  everything below each source, with the hierarchy between the copies. `CloneOptions::under(p)`
  makes the roots of the copy the last children of `p`. Without it a copy has no parent, whatever
  the original had.
- **A handle to an entity that was not copied** is kept as it is when the copy stays in the same
  world (`Outside::Keep`), and becomes `Entity::dead()` when it goes into another world
  (`Outside::Dead`): a handle into the other world would name an unrelated entity there, or a dead
  one by luck. Generation 0 is never issued, so the dead handle is never alive in any world, and
  its packed value is 0.
- **A component with no `ReflectComponent` is left out and reported,** not an error. The copy of
  the rest is made.
- **Entry points:** the Rust API, two C functions (clone inside a world, copy between two worlds),
  and the JSON-RPC method `world.clone_entity` (`docs/mid-remote.md`).

### What a copy contains

- Every registered component of the original, read as a `Value`, with the handles remapped, and
  inserted into the copy. A component is matched to its copy by registered name, so between two
  worlds the destination's registry decides what the copy can hold; a name it lacks is a
  `NotInDestination` skip.
- `ChildOf` and `Children` are not copied as components. The hierarchy inside the copied set is
  rebuilt with `set_parent`, in each parent's own child order, which also fixes `Children`.
- A source listed twice, or listed and also below another source with `with_subtree`, is copied
  once. Sources come first in the copy order, then what is below each, depth first.
- Every copy exists before any value is remapped, so a handle to an entity later in the order
  already has its copy.
- A copy of a named entity has the same name as the original (`docs/mid-name.md` allows twins).
- `Disabled` is a registered component and is copied like any other, so a copy of a disabled entity is
  disabled. `InheritedDisabled` is registered read-only and is never copied: the copy's own
  `ChildOf` link, set after the components, makes the hooks recompute it from the copy's new parent
  (a copy under a disabled parent is `InheritedDisabled`; one under an enabled parent is not). The
  plan counts it as accounted for, so `CloneReport::is_complete` is not spoiled by it, even for a
  registry with no core components. Copying `Disabled` into a world that never enabled disabling
  turns it on there (the reflected insert registers the hooks), and the markers on the copies are then
  kept like any others (`docs/mid-ecs-disabling.md`).
- A component that is switched off on the original (gap 6b, `docs/mid-ecs-toggle.md`) is copied with
  its value, and the copy's is switched off after the values are in, when the destination opted the
  type in. Otherwise the copy holds it on, and the report says `NotToggleableInDestination`.

### What comes back

`CloneReport { map, skipped }`. `map` is an `EntityMap` of original to copy in the order copied
(`copy_of(e)` reads it), and `skipped` lists what was left out, each as `Skipped { source, reason }`:

| `SkipReason` | Meaning |
|---|---|
| `Unregistered { count }` | The entity holds `count` components the registry has no `ReflectComponent` for. They are counted, not named: the Archetype Core and the Sparse Shell can say how many types an entity holds, not which one a registry does not know |
| `NotInDestination { component }` | Copying between worlds, and the destination's registry has no component of that name |
| `NotToggleableInDestination { component }` | The original has the component switched off, the destination never opted the type in with `register_toggleable`, so the copy holds the value **on** (gap 6b) |
| `Failed { component, error }` | The value was refused: a write the component's bridge does not allow, a value that did not fit, or `set_parent` failing |

`is_complete()` is true when `skipped` is empty. `CloneError` (`NoRegistry`, `SourceNotAlive`,
`ParentNotAlive`) is returned when nothing was copied; nothing changes then. Both worlds of a
`copy_entities_from` need a registry.

`ClonePlan::new(&registry)` (or `of_world`) does the per-registry work once; the `_with` forms take
a plan, for many copies.

### The C functions

Both are declared in `crates/mid-ecs/ffi-smoke-test/mid_ecs.h` and exist in a build with the
`reflect` feature.
`flags` is `MID_ECS_CLONE_SUBTREE` (1) or 0; any other bit is `InvalidArgument`. `parent` is an
entity of the destination world, 0 for none. On success `err_buf` holds what was left out (empty
for nothing), `*out_skipped` how many parts. `NotAlive` is a dead source or parent, `NotFound` a
world with no registry (`World::set_type_registry` can only be called from Rust). `dst` equal to
`src` is `InvalidArgument`: use `mid_ecs_world_clone_entity`. The test fixture
`mid_ecs_test_clone_fixture_world_new()` builds a world with a link between two entities and one
unregistered component.

### Tests

46 in `reflect_clone::tests`, 7 in `entity_map::tests`, 3 in `ffi::clone_tests`, and 22 new
checks in `test.c` (run when it is compiled with `-DMID_ECS_REFLECT`). They cover: what a clone contains and that it is a different entity; the
default (one entity, no parent); handles inside the set, outside it (kept in one world, dead in
another), to the entity itself, in options, lists, arrays, nested structs, a type that contains
itself and two that contain each other; a handle stored as a number, with and without the override
and the override replacing the search; a registration for an unregistered type doing nothing; the
shape of a wrong value (a bad handle in a list is reported as `buddies[1]`); subtree order and the
hierarchy kept or cut; every root of a set going under the parent in the order given; a clone of
a child going under a new parent and leaving the old one; a clone going under something inside the
tree it was copied from; a dead source or parent changing nothing; a world with no registry;
unregistered components counted; components a registry does not know in the destination; the
reported text with two skipped parts.

## Describing a subtree and spawning from a description

What a prefab is made from (`docs/mid-prefab.md`). Both are in `reflect_clone.rs` and use the same
gathering and placing as cloning.

- `World::describe_subtree(plan, root)` reads an entity and everything below it as
  `(Entity, DescribedEntity)` pairs, parents first. A `DescribedEntity` holds its components as
  values, the ones switched off, the parent's index in the set, the required components it does not
  have (`without`), and a count of components the registry does not know. Handles in the values are
  still the world's own.
- `World::spawn_described(plan, set, parent)` makes a set. A handle to another member is
  `described_handle(index)`; any other handle becomes `Entity::dead()`. A parent index outside the
  set makes that entity a root.
- `described_handle(index)` has an even generation. A world only hands out odd ones, so it is never
  a real entity's handle.
- What is given is written as written, pulling nothing in. Then what the given components and the
  parent link require, and the entity lacks, is filled with defaults, except what `without` names.
- `EntitySchema::visit_named` with a `HandleVisitor` shows a caller every handle in a component's
  value and lets it write something else there. `mid-prefab` writes node ids that way.

Tests: in `reflect_clone.rs`, run with `--features reflect`. Without that feature they are not
compiled and a run passes without them.

## Not built yet

- **`take` and per-component `copy`.** Removing a component and returning its value, and copying
  one component between entities. Bevy has both. Whole-entity copying exists (above).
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

### Entity remapping and cloning, 2026-12-08

Sandbox, Linux x86_64, rustc 1.97.x. No CI run yet.

| | before | after |
|---|---|---|
| `mid-ecs` lib tests, default features | 1,346 | 1,353 (7 in `entity_map`) |
| `mid-ecs` lib tests, `--features reflect` | 1,428 | 1,484 (46 in `reflect_clone`, 7 in `entity_map`, 3 in `ffi::clone_tests`) |
| `mid-ecs` doctests with `reflect` | 45 | 45 |
| C smoke test (`.so`, `.a`, valgrind) | | 0 checks failed, no leaks, gcc `-Wall -Wextra` silent |

- **Mutation testing.** 97 hand-made mutants over `entity_map.rs`, `reflect_clone.rs`, the two C
  functions, the JSON-RPC method and the editor restore (see `docs/mid-editor.md` and
  `docs/mid-remote.md` for those two). For `mid-ecs`: 59 mutants (the type search and its fixpoint,
  the custom mapping taking precedence, the mapping of each container, the two outside rules, the
  parent check in both entry points, the order of children, every root going under the parent, the
  unregistered count, `Children` and `ChildOf` left out of the plan, the dead handle's value, the
  status codes and flags of the C functions, where each copy goes in `out_copies`, the text of
  the skipped list). Seven survived the first tests and each got a test: a bad handle inside a
  list not reporting its index, a clone of a child not going under the new parent (the roots
  were taken as "no parent at all"), only the first root of a set going under the parent, the
  array case of `MapEntities`, the dead handle's value, a skipped-parts list joined without its
  separator, and an unreachable guard in `map_ty` that was removed instead. Two C-function
  mutants (the empty write to `err_buf` at the start of each call) still survive: they only
  matter if a panic is caught by `ffi_guard`, which no test can cause.
- **Random inputs.** Two temporary tests, not committed. One built random types nested to depth 3
  (a type that contains itself, and two that contain each other), random maps under both outside
  rules, and compared the mapped value with a separate model: 30,000 rounds, all equal. It then
  damaged a random node of each value 60,000 times (null, a string, a negative number, a list):
  no panic, 59,154 errors and 846 values that were still valid. The other sent 36,000 random
  `world.clone_entity` requests to random worlds (twin names, links to dead entities, hierarchies,
  garbage parameters, extra keys, entities and parents given as numbers, dead handles, paths and
  `null`), and checked each answer against a model: a refused call changes nothing and has an
  allowed code; an accepted one adds exactly the entities it lists, copies every `Health` and
  `Link` as the rules say (inside the set to the copy, outside kept), keeps the child order, puts
  the copy last under the parent when one was given, and leaves every original as it was apart
  from the parent's gained child. Nothing was found. It failed twice at first because the model
  was wrong (a subtree count taken after the copy had been added to the tree, and `null` as
  "parent asked").
- **Cost on existing paths.** The only changes to existing `mid-ecs` code are `Entity::dead()`
  (new), `entity_type_ids` made `pub(crate)`, and the new modules' declarations and re-exports.
  No existing function body changed, so no Callgrind comparison was made.
- **Clippy** (`-D warnings`) reports nothing in `mid-ecs`, `mid-editor` or `mid-remote`; it stops
  on existing findings in other workspace crates. `rustfmt` is clean on the new files; `ffi.rs` and
  `world.rs` carry the same differences as on main (67 and 4).
- **Not verified:** `wasm32`, i686, macOS, Windows, Android; the new workflow
  (`mid-remap-test.yml`) was not run.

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
- `.github/workflows/mid-disable-test.yml` (new, gap 6): manual dispatch only; it runs this crate's
  tests with and without `reflect`, the C program with `-DMID_ECS_REFLECT`, and the dependents
  (`docs/mid-ecs-disabling.md`, "CI and Workflows").
- `.github/workflows/mid-toggle-test.yml` (new, gap 6b): manual dispatch only; the same shape as
  `mid-disable-test.yml`, for the toggle (`docs/mid-ecs-toggle.md`, "CI and Workflows").
- `.github/workflows/mid-remap-test.yml` (new, gap 7): manual dispatch only. Tests `mid-ecs` with
  and without `reflect`, `mid-remote` (with and without `app`) and `mid-editor` with `mid-editor-ffi`
  and `mid-paint-cpu`, whose golden images draw the hierarchy whose root order changed. Builds
  `libmid_ecs` with `reflect`, compiles `ffi-smoke-test/test.c` with `-DMID_ECS_REFLECT` against
  the shared and the static library and runs it, runs it under valgrind, checks
  `wasm32-unknown-unknown` (`mid-ecs` with and without `reflect`, `mid-remote`) and tests `mid-ecs`,
  `mid-editor` and `mid-remote` on i686. Every check runs; the last step fails the run if one
  failed. `rustfmt` and clippy are reported and do not fail the run, and clippy reports only what
  it finds in `mid-ecs`, `mid-remote` and `mid-editor`. It reuses `scripts/parse_test_results.py`
  and `scripts/mid_ecs_ffi_results.py`.
- **Not run yet.** The result parsing and summary code was run here on real local logs (all suites
  passing, 365 C checks, valgrind clean) and the workflow file was read back as YAML; the workflow
  itself has not been dispatched, and `wasm32` and i686 could not be installed in this sandbox. The
  parser's per-suite counts come from the `test ... ok` lines and ran about 90 lower than
  cargo's own totals for `mid-ecs` here; the totals in this document are cargo's.

## Fixes and Problems

### A placeholder handle could be a real entity
The first `described_handle` used generation 1, which is what a world gives the first entity in
each slot. A value holding a handle to such an entity could then be read as a handle to a member of
the set. The generation is now 2, which no world issues.

### A required component was left out when its given value could not be written
`spawn_described` did not list a required type for filling if the set gave a value for it. When that
value was refused, the entity ended up without the component. Every required type is now listed, and
filling skips what the entity already holds. Found by a surviving mutant.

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

### The editor's restore dropped a component it could not remap
In the first version of the editor restore, a component whose entity handles could not be
remapped was taken out of the snapshot. The next step removes whatever play added by looking for
components that the snapshot lacks, so a live entity lost the component outright. Found while
writing the mutants for that step. The entry now stays in the snapshot and the component is
listed as left alone: it keeps the value play left it, is counted as failed, and is not written or
removed. Two tests corrupt a snapshot value on purpose, one for a live entity and one for a
revived one.

### Roots in the editor's hierarchy were ordered by the whole handle
`rebuild_structure` sorted roots by `Entity::as_ffi`, whose high bits are the generation. An entity
brought back after play always has a higher generation, so it went to the bottom of the root
list. Roots are now ordered by slot (`Entity::index`), as `propagate_transforms` and the path
lookup (`docs/mid-name.md`) already order them. The restore also matches the new handles to the
old ones in index order, so when play only despawned things the slots come back exactly and the
panel reads as it did.
