# mid-remote

## Overview

`mid-remote` is the remote protocol: JSON-RPC 2.0 over the reflection layer of a `mid-ecs` `World`
(`docs/mid-ecs-reflect.md`). An editor, a console, a test script or an agent can list, read and
change what a running program holds, by registered name, without being compiled with it. It is
gap 3 of `docs/research-ecs-comparison.md` and Decision 8 of `docs/roadmap.md`, built 2026-12-04
and 2026-12-05.

Three layers, each usable without the next:

| Layer | Type | For |
|---|---|---|
| The protocol | `Session` | Text in, text out. No input or output of its own, and no borrow of the world between calls |
| A connection | `Server`, `serve`, `Transport` | One client over lines of text: stdio, any reader and writer, or a channel in the same process |
| A host | `RemotePlugin` (feature `app`), the C functions | A `mid_app::App`, or a program in another language |

Dependencies: `mid-ecs` (feature `reflect`), `mid-reflect` (feature `math`), `mid-name` (names and
paths, `docs/mid-name.md`), and `mid-app` behind the `app` feature. No `serde`, no async runtime.
JSON is `mid-reflect`'s own `Value`.

Try it:

```text
cargo run -p mid-remote --features app --example headless
```

The example is a small program with no window. It prints its two entity numbers to standard error
and then takes one JSON-RPC message per line on standard input:

```text
{"jsonrpc":"2.0","id":1,"method":"world.query","params":{"select":["demo::Health"],"has":["demo::Selected"],"with":["demo::Health"]}}
{"jsonrpc":"2.0","id":1,"result":{"total":1,"count":1,"rows":[{"entity":4294967296,"components":{"demo::Health":{"current":8,"max":10}},"has":{"demo::Selected":true}}]}}
```

## Decisions

Asked of the maintainer on 2026-12-04:

| Question | Answer |
|---|---|
| Protocol shape (question 3 of the research document) | Design both the JSON-RPC shape and a REST path model, build JSON-RPC first. The REST layer is proposed below ("REST path model") and not built |
| Scope beyond Bevy's reflected operations | All four offered: `registry.schema` with `world.stats`, resources, a `+watch` change feed, `world.step` |
| Hosting | A pure `handle(world, message)` core, a stdio loop, and an optional `mid-app` plugin |
| Command line | The library and a small headless demo host only. The `mid` commands come later |
| Entity ids on the wire (question 4) | Plain numbers stay numbers. A string or an array in any `entity` parameter is a path (gap 4, built 2026-12-07) |
| What can be watched | One entity, and a query, as notifications after each frame |
| Stepping | A pause control in `mid-app`. While paused `PreUpdate` and `PostUpdate` still run |
| Path syntax (question 2, for gap 4) | `/` as the separator, and an array form (`["Player","Arm"]`). Built in `mid-name` |
| Duplicate sibling names (`mid-nodes` N3) | Allowed; the first match wins |

Asked of the maintainer on 2026-12-08, for gap 7 (the rest is in `docs/mid-ecs-reflect.md`, "Entity
remapping and cloning"):

| Question | Answer |
|---|---|
| Entry points | The Rust API, two C functions, and one method here: `world.clone_entity` |
| What it copies by default | One entity, no children, no parent. `subtree: true` adds everything below; `parent` makes the copy the last child of that entity |
| What it does with components it cannot copy | Copies the rest and reports what was left out, in `skipped` |

Asked of the maintainer on 2026-12-09, for gap 6 (the rest is in `docs/mid-ecs-disabling.md`):

| Question | Answer |
|---|---|
| Entry points | The Rust API, three C functions, and one method here: `world.set_disabled` |
| Queries over the wire | Skip disabled entities by default; `include_disabled: true` in `world.query` (and `world.query+watch`, my choice) brings them back, as does naming `mid_ecs::Disabled` or `mid_ecs::InheritedDisabled` in a term |
| Reading and writing the marker | `Disabled` is an ordinary registered component, so `world.insert_components`, `world.remove_components`, `world.get_components` and `world.spawn_entity` can set and read it by name; `mid_ecs::InheritedDisabled` is engine-kept and every write to it is refused |

Asked of the maintainer on 2026-12-11, for gap 6b (the rest is in `docs/mid-ecs-toggle.md`):

| Question | Answer |
|---|---|
| Entry points | The Rust API, two C functions, and one method here: `world.set_component_enabled` |
| Queries over the wire | A component that is off is absent: `world.query` skips an entity whose off component a term needs, `without` keeps it, and `select` and `has` read it as absent. `include_toggled: [name]` in `world.query` (and `world.query+watch`, my choice) brings the named ones back |
| Reading the state | `world.get_components` reads an off component like any other and adds an `off` key with the names that are off (left out when there are none); `world.list_components` still names it |
| What it cannot do | Opt a type in: `register_toggleable` is a decision of the code that registers the type, so a component that was not opted in is refused (`-32005`) |

Asked of the maintainer on 2026-12-06, for gap 4 (the rest is in `docs/mid-name.md`):

| Question | Answer |
|---|---|
| A string of digits as an entity | A path, not a number |
| What gap 4 adds to the protocol | `world.resolve_path`, `world.entity_path`, `with_path: true` in `world.query` rows, and a `name` term in `world.query` (exact match, not a path) |
| `mid-remote` and `mid-name` | `mid-remote` depends on `mid-name` always, not behind a feature |
| Registry name and wire value of the component | `mid_name::Name`, `{"name": "Arm"}` |
| Empty names, and strict string paths | Both refused |

Taken without asking, so flagged:

- **A new crate, `mid-remote`,** not a module of `mid-ecs` or `mid-app`. The ECS keeps no
  protocol code, and a program with no `App` can still serve it.
- **Method names follow Bevy's** (`bevy_remote/src/builtin_methods.rs`); parameter and result
  shapes are Mid's own, as was already chosen for `world.query`. A Bevy client does not work
  against it unchanged.
- **Parameters are by name only and strict.** An unknown name is an error, not ignored, so a typo
  cannot look like success. An array in `params` is a valid JSON-RPC request that every method
  refuses with invalid params.
- **No `world.trigger_event` and no message writing.** Neither has a reflected form in `mid-ecs`
  yet.
- **No authentication and no transport but lines.** Anyone who holds the pipe can change anything
  the registry names. A network transport (roadmap T5) has to add its own access control.
- **The C entry point is in the same pass,** because the project's C API rule asks for it.

Taken without asking for gap 4, so flagged:

- **A new error code, `-32010` `PATH_NOT_FOUND`,** for a well-formed path that leads to no entity.
  `data.path` is the path as a list of names. A malformed path is `-32602`, like any other bad
  parameter.
- **An empty `name` in `world.query` is refused** (`-32602`), since no entity has an empty name.
  `null` is "not given", as for every optional parameter.
- **`world.query+watch` has neither `name` nor `with_path`.** It stays as it was.
- **A watch started with a path watches the entity the path found at that moment,** and goes on
  watching it if it is renamed or moved.
- **`world.entity_path` answers `null`,** not an error, for an entity or an ancestor with no name.

## Protocol

JSON-RPC 2.0. One message per line on a line transport. A message is a request object, a
notification (no `id`) or a batch (an array of either). A notification is run and never answered.
A batch is answered with one array, in order, without the notifications; an empty batch is one
`-32600` error; a batch of notifications only gets nothing back. `id` is a string, a number or
`null`, and comes back as sent.

JSON is strict: duplicate keys, trailing text and more than 128 levels of nesting are parse
errors. A float that is not finite is written as the string `"NaN"`, `"Infinity"` or
`"-Infinity"`, and read back from it.

**Names** are the type registry's (`demo::Health`, `mid_ecs::LocalTransform`). The world must hold
the registry (`World::set_type_registry`), or methods that name types answer `-32007`.

**Entities** are the number `Entity::as_ffi` gives, the same one the C API takes, or a path. A JavaScript
client reads such a number exactly up to 2^53. The generation is the high 32 bits and goes up by 2
each time an index is reused, so an id passes that after about a million reuses of one index.

**Paths** (`docs/mid-name.md`) are written two ways wherever a method takes an `entity` (or the
`entities` and `parent` of `world.reparent_entities`): a string, `"Player/Arm"`, or a list of names,
`["Player","Arm"]`. A number is an entity number, and a string of digits is a path, so `"42"` is
the entity named `42`. The string form is strict: an empty string, an empty segment and a leading or
trailing `/` are `-32602`. A name that contains `/` can only be written as a list. A path is read
when the request runs, once; a path that leads nowhere is `-32010`.

### Methods

`?` marks an optional parameter. For an optional parameter `null` means "not given", with one
exception noted under `world.query`. For `value`, `null` is data.

| Method | Parameters | Result |
|---|---|---|
| `rpc.discover` | none | An OpenRPC 1.3.2 document listing the methods of this build and their parameter names |
| `registry.schema` | none | `{name: description}` for every registered type, in registration order |
| `world.stats` | none | `{tick, entities, archetypes, shell, resources, pause?}` |
| `world.changed_tables` | `since?` | `{tick, since, tables: [{id, structure, added, changed}]}` |
| `world.query` | `with?`, `without?`, `any_of?`, `added?`, `changed?`, `since?`, `select?`, `has?`, `offset?`, `limit?`, `include_disabled?`, `include_toggled?`, `name?`, `with_path?` | `{total, count, rows: [{entity, path?, components, has}]}` |
| `world.get_components` | `entity`, `components?`, `strict?` | `{components: {name: value}, missing: [name], unreflected?, off?: [name]}` |
| `world.list_components` | `entity?` | The component names the entity holds, or every registered one |
| `world.insert_components` | `entity`, `components: {name: value}` | `null` |
| `world.remove_components` | `entity`, `components: [name]` | `{removed: [name]}` |
| `world.mutate_components` | `entity`, `component`, `path`, `value` | `null` |
| `world.spawn_entity` | `components?: {name: value}` | `{entity}`. Required components are added too, and the given values win |
| `world.despawn_entity` | `entity` | `null` |
| `world.reparent_entities` | `entities: [entity]`, `parent?` | `null`. Without `parent` the entities are detached |
| `world.clone_entity` | `entity`, `subtree?`, `parent?` | `{entity, copies: [{from, to}], skipped: [..]}` |
| `world.set_disabled` | `entity`, `disabled` | `null`. `disabled` must be a boolean; `-32001` for an entity that is not alive |
| `world.set_component_enabled` | `entity`, `component`, `enabled` | `{changed: bool}`. `enabled` must be a boolean; `-32001` for an entity that is not alive, `-32004` when the entity lacks the component, `-32005` when the type was not opted in or is one the engine keeps structure for |
| `world.capture_prefab` | `entity`, `name`, `keep_links?` | `{prefab, mdix, left_out: [{node, count}]}`. With `keep_links`, placed prefabs stay links and an instance becomes a variant |
| `world.add_prefab` | `prefab` | `{name, replaced}` |
| `world.spawn_prefab` | `name?`, `prefab?`, `parent?` | `{entity, nodes: [{id, entity}], skipped: [{node, message}], stale: [{node, message}]}`. Exactly one of `name` and `prefab` |
| `world.list_prefabs` | none | `{prefabs: [name]}` |
| `world.get_prefab` | `name` | `{prefab, mdix}` |
| `world.remove_prefab` | `name` | `null`. Entities spawned from it stay |
| `world.set_prefab_recording` | `on` | `{recording}`. Off at first. Only what is spawned while it is on can be used with the methods below |
| `world.prefab_changes` | `entity` | `{root, prefab, overrides, added: [entity], nodes: [{node, entity}]}` |
| `world.revert_prefab` | `entity`, `scope?`, `component?` | `{reverted}`. `scope` is `instance` (the default), `entity` or `component` |
| `world.prefab_apply_targets` | `entity`, `scope?`, `component?` | `{targets: [{to, at?}]}` |
| `world.apply_prefab` | `entity`, `scope?`, `component?`, `into?`, `at?` | `{applied}`. `into` is `own` (the default), `base` or `nested`, which takes `at` |
| `world.unpack_prefab` | `entity`, `completely?` | `null`. One level unless `completely` |
| `world.save_prefab_variant` | `entity`, `name` | `{prefab, mdix}` |
| `world.resolve_path` | `path` | `{entity}`. `path` is a string or a list of names; `-32010` when nothing is there |
| `world.entity_path` | `entity` | The names from the root down, as a list, or `null` when the entity or an ancestor has no name |
| `world.list_resources` | none | Every registered resource name, present or not |
| `world.get_resources` | `resource` | `{value}` |
| `world.insert_resources` | `resource`, `value` | `null` |
| `world.remove_resources` | `resource` | `{removed: bool}` |
| `world.mutate_resources` | `resource`, `path`, `value` | `null` |
| `world.get_components+watch` | `entity`, `components?` | `{watch, components, missing}`, then notifications |
| `world.query+watch` | `with?`, `without?`, `any_of?`, `select?`, `has?`, `include_disabled?`, `include_toggled?` | `{watch, total, count, rows}`, then notifications |
| `world.unwatch` | `watch` | `{removed: bool}` |
| `world.pause` | none | `{paused, pending_steps}` (feature `app`) |
| `world.resume` | none | `{paused, pending_steps}` (feature `app`) |
| `world.step` | `frames?` (default 1) | `{paused, pending_steps}` (feature `app`) |

Notes by method:

- **`registry.schema`.** A description is `{"kind":"struct","fields":[{"name","type"}]}`,
  `{"kind":"newtype","type"}` or `{"kind":"enum","variants":[..]}`, plus `component`
  (`"core"`, `"shell"` or `null`) and `resource` (a boolean).
- **`world.stats`.** `archetypes` is `[{id, rows, components, structure, columns}]`, empty tables
  included; `structure` is the tick at which a row last entered or left the table (or a toggleable
  component of one was switched), and `columns` is `[{component, added, changed}]`, the table's two
  stamps for each column (gap 13, `docs/mid-ecs-table-changes.md`); `shell` is
  `[{name, entities}]`; `observers` is the number of observers (gap 12,
  `docs/mid-ecs-observer-propagation.md`); `resources` lists the registered resources that are present. A component
  with no registration appears under its Rust type name. Works without a registry. `pause` is
  there only in an `app` build whose world has a `PauseControl`.
- **`world.query`** is `ReflectQuery` as it stands (`docs/mid-ecs-reflect.md`,
  "`reflect_query.rs`") and two terms of its own. Its lists must be lists when present: only
  `limit` may be `null`. `name` keeps the entities whose `mid_name::Name` is exactly that string
  (not a path, so a name with a `/` works); `total` counts the entities that pass, before `offset`
  and `limit`, and a bad request is refused in the same order as without `name`. `with_path: true`
  puts `path` after `entity` in each row, the list `world.entity_path` gives, `null` for an
  unnamed one. `select` and `has` read values only for the rows returned. A disabled entity, and
  every entity below one, is left out unless `include_disabled` is `true` (a boolean, otherwise
  `-32602`) or a term names `mid_ecs::Disabled` or `mid_ecs::InheritedDisabled`; `total` counts what
  the query matched, so it follows the same rule. A component that is switched off
  (`world.set_component_enabled`) is absent to the query in the same way: `with`, `any_of`, `added`
  and `changed` skip an entity whose component is off, `without` keeps it, and `select` and `has` read
  it as absent, unless `include_toggled` (a list of registered component names, otherwise `-32602`)
  names it.
- **`world.get_components`.** Without `components`, every registered component the entity holds,
  and `unreflected` counts the Archetype Core ones that have no registration. With it, the names
  not held are listed in `missing`; `strict: true` turns that into a `-32004` error with
  `data.missing`.
- **`world.insert_components` and `world.spawn_entity`** check every name, storage and value
  before changing anything, and insert `ChildOf` first, since it is the one insert the world can
  still refuse (a cycle or a dead parent). A failed spawn leaves no entity.
- **`world.remove_components`** answers with the names that were there. `Children` is maintained
  by `ChildOf` and is refused before anything is removed.
- **`path`** is the `Value::set_path` syntax (`translation.x`, `items[2].name`); an empty path is
  the whole value. The path must already exist.
- **`world.despawn_entity`** takes the children too when the hierarchy is on.
- **`world.reparent_entities`** checks all entities and the parent before moving any.
- **`world.clone_entity`** copies through the registry (`docs/mid-ecs-reflect.md`, "Entity
  remapping and cloning"): every registered component, with the entity handles inside the copy
  pointed at the copies, `ChildOf` and `Children` rebuilt. `entity` and `parent` are numbers or
  paths; `subtree` and `parent` may be `null` for not given. `entity` in the result is the copy of
  the entity asked for, `copies` is every `from` and `to` in the order copied (just the one pair
  unless `subtree`), and `skipped` is what was left out, each with the `entity` it concerns, a
  `kind` (`unregistered` with a `count`, `not_in_destination` with a `component`, which one world
  cannot produce, `not_toggleable_in_destination` with a `component`, which one world cannot produce
  either, or `failed` with a `component`) and a `message`. A dead `entity` or `parent` is
  `-32001` and a world with no registry `-32007`; nothing changes then. A handle that points at an
  entity outside the copied set is kept (the copy stays in the same world). A copy of a named
  entity has the same name.
- **`world.set_disabled`** is `World::set_disabled` (`docs/mid-ecs-disabling.md`): `disabled: true`
  adds the marker and `false` removes it, and setting the state the entity already has is not an
  error. `entity` is a number or a path. The entities below it become disabled through the hierarchy
  and the engine marks them `InheritedDisabled`; `world.get_components` and `world.list_components`
  still read a disabled entity (access by handle is not filtered) and `world.stats` counts it. The
  answer carries no state, since a hierarchy can make
  an entity disabled without its own marker: read `mid_ecs::Disabled` and `mid_ecs::InheritedDisabled`
  with `world.get_components` for that.
- **`world.set_component_enabled`** is `World::set_component_enabled_by_type`
  (`docs/mid-ecs-toggle.md`): `enabled: false` switches the component off, `true` back on, and the
  answer says whether anything changed (`false` when it already was as asked, and nothing ran). It
  runs the lifecycle of a removal or an add, so a component hook or observer sees it. `component` is a
  registered name; `entity` is a number or a path. The type must have been opted in with
  `register_toggleable` by the program that registered it (`-32005` otherwise, and for
  `mid_ecs::Disabled`, `mid_ecs::InheritedDisabled` and the relationship types). `world.get_components`
  still reads an off component and lists its name under `off`; `world.remove_components` removes it and
  drops the off state; `world.insert_components` over an off component replaces the value and it stays
  off.
- **`world.resolve_path` and `world.entity_path`.** `resolve_path` follows `docs/mid-name.md`:
  roots first, lowest index among equal names, then children in order, first match, no
  backtracking. `entity_path` of an entity that is not alive is `-32001`. With twin names the path
  `entity_path` gives can lead to a different entity than the one asked about; see "Known limits"
  in `docs/mid-name.md`.
- **Prefabs** (`docs/mid-prefab.md`) cross the wire as JSON. `get_prefab`, `capture_prefab` and
  `save_prefab_variant` also return the `.mdix` text. `.mdix` is never read from a client, because
  reading it runs its `@IMPORTS`. A missing prefab, or an entity that is not part of an instance, is
  `-32004`, an unknown component name `-32002`, a newer format `-32005`, any other bad prefab or a
  target that the changes do not fit `-32006`. Nothing is spawned or written on an error.
- **The instance methods take any entity of the instance.** `scope` `entity` and `component` are
  about that entity; `instance` is about the whole instance that holds it.
- **Naming is not a method.** `mid_name::Name` is a registered Sparse Shell component, so
  `world.insert_components`, `world.get_components`, `world.mutate_components`,
  `world.remove_components` and `world.spawn_entity` set, read, change and remove it; an empty name
  is `-32006`.

### Watches

A watch compares values; it does not read change ticks. So it sees every way a value can change,
including in the Sparse Shell (which keeps no ticks), and says nothing when a write leaves a value
as it was. Floats compare by their bits, so a NaN that stays is reported once.

Events are notifications with the method `world.watch.event`:

| Event | `params` |
|---|---|
| An entity's components changed | `{watch, changed: {name: value}, removed: [name]}` |
| The watched entity was despawned (the watch ends) | `{watch, despawned: true}` |
| A query's rows changed | `{watch, added: [row], changed: [row], removed: [entity]}` |
| The watch can no longer be read (it ends) | `{watch, error: {code, message, data?}, closed: true}` |

A session holds at most 64 watches (`MAX_WATCHES`). Numbers are not reused. A `+watch` method sent
as a notification is ignored, because the client could never learn the number to stop it.
`world.query+watch` takes no `added`, `changed`, `since`, `offset` or `limit`: the watch reports
changes itself, over every match.

When events are sent depends on the host. `Server::pump` (and so `RemotePlugin`) sends them once
per frame, before reading new messages, so they describe the world as the previous frame left it.
`serve` sends them after each message.

### Pause and step

`world.pause`, `world.resume` and `world.step` drive `mid_app::PauseControl` (`docs/mid-app.md`,
"`pause.rs`"). A step pauses first if the app was running. `step` with `frames: 0` only pauses.
In a world with no `PauseControl` they answer `-32009`.

After a `world.step` with `frames` above zero, `Server::pump` stops reading until the next frame,
so a message sent after the step sees the stepped world. With `frames` above one, the message after
it sees the world after the first of them. The hold applies between messages: the rest of a batch
runs at once.

### Errors

| Code | Name in `code` | Meaning |
|---|---|---|
| -32700 | `PARSE_ERROR` | Not JSON, or not UTF-8 |
| -32600 | `INVALID_REQUEST` | Not a request object, an empty batch, or a line over 4 MiB |
| -32601 | `METHOD_NOT_FOUND` | No method has this name |
| -32602 | `INVALID_PARAMS` | An unknown, missing or wrongly typed parameter |
| -32603 | `INTERNAL_ERROR` | Reserved; no method returns it today |
| -32001 | `ENTITY_NOT_ALIVE` | `data.entity` is the number |
| -32002 | `UNKNOWN_TYPE` | A name is not in the registry |
| -32003 | `WRONG_KIND` | Registered, but not as a component (or resource) |
| -32004 | `NOT_PRESENT` | The entity lacks the component, or the world lacks the resource |
| -32005 | `REFUSED` | Not allowed: a hierarchy cycle, a read-only type, a storage conflict |
| -32006 | `BAD_VALUE` | A value does not fit its type, or a path does not exist |
| -32007 | `NO_REGISTRY` | The world holds no type registry |
| -32008 | `WATCH_LIMIT` | Already 64 watches |
| -32009 | `NO_PAUSE_CONTROL` | The world is not run by a `mid_app::App` |
| -32010 | `PATH_NOT_FOUND` | A well-formed path leads to no entity; `data.path` is the path as a list |

## REST path model (proposed, not built)

The maintainer asked for both shapes to be designed. This one is a proposal for a thin layer over
the JSON-RPC methods: no code exists for it, and only the shape decision above has been agreed.

**Shape.** One pure function turns `(HTTP method, URL, body)` into `(JSON-RPC method, params)`, and
the answer back into `(status, body)`. It holds no state and no rules of its own, so every check
stays in the methods above. A server that speaks HTTP sits outside it.

**The entity is always the last part of a URL.** Flecs does the same. `{entity}` can be a path such
as `Player/Arm` (gap 4 is built), and a child called `components` cannot collide with a route. A
name that contains `/` cannot be written in a URL path, as in the string form. Over JSON-RPC a
string of digits is a path, so a URL like `/entity/42` cannot say "the number 42" and "the entity
named 42" at once. Open, to ask before building: which of the two it means, and how the other is
written (a query parameter, say).

| HTTP | URL | Method |
|---|---|---|
| `GET` | `/entity/{entity}` | `world.get_components` |
| `POST` | `/entity` (body: `components`) | `world.spawn_entity` |
| `DELETE` | `/entity/{entity}` | `world.despawn_entity` |
| `GET` | `/components/{entity}` | `world.list_components` |
| `GET` | `/component/{entity}?name=T` | `world.get_components`, `strict` |
| `PUT` | `/component/{entity}?name=T` (body: value) | `world.insert_components` |
| `PATCH` | `/component/{entity}?name=T&path=p` (body: value) | `world.mutate_components` |
| `DELETE` | `/component/{entity}?name=T` | `world.remove_components` |
| `PUT` | `/parent/{entity}` (body: parent) | `world.reparent_entities` |
| `DELETE` | `/parent/{entity}` | `world.reparent_entities`, no parent |
| `POST` | `/query` (body: the query object) | `world.query` |
| `GET` | `/resource` | `world.list_resources` |
| `GET` `PUT` `PATCH` `DELETE` | `/resource/{name}` | `world.{get,insert,mutate,remove}_resources` |
| `GET` | `/world` | `world.stats` |
| `GET` | `/types` | `registry.schema` |
| `POST` | `/pause`, `/resume`, `/step` | `world.pause`, `world.resume`, `world.step` |

A query is a `POST` because its JSON form does not fit a query string cleanly.

| Error codes | HTTP status |
|---|---|
| `-32700`, `-32600`, `-32602`, `-32003`, `-32006` | 400 |
| `-32601`, `-32001`, `-32002`, `-32004`, `-32010` | 404 |
| `-32005` | 409 |
| `-32008` | 429 |
| `-32007`, `-32009` | 501 |
| `-32603` | 500 |

The error object stays in the body, so a client can still read the protocol code.

**Open, to ask before building:** which HTTP server (a dependency or a small one of our own); who
may connect (this protocol has no authentication, and a socket is open to more than a pipe is); and
whether watches are served at all (server-sent events) or stay JSON-RPC only.

## Modules

### `lib.rs`

**What it does:** Crate documentation with a runnable example, the module list and the re-exports.
`code` is the public module of error codes.

**Decisions:** `crate-type` is `lib`, `cdylib` and `staticlib`, like `mid-ecs`, so a C host links
one library.

**Tests:** the doctest on the crate.

### `jsonrpc.rs`

**What it does:** the framing: reads a request object, builds success, failure and notification
objects, and holds the error codes.

**Decisions:** an invalid request is answered even without an `id` (with `id: null`), as the
specification asks. Its own `id` is echoed when it is of a legal type.

**Tests:** `tests/framing.rs`.

### `params.rs`

**What it does:** `Method` (name, summary, parameter list, function) and `Params`, which checks a
request against that list before the method runs.

**Decisions:**
- **One table drives dispatch, parameter checking and `rpc.discover`,** so the three cannot drift
  apart.
- **An entity parameter is a number, a string or a list.** A string or a list is a path, read
  strictly and looked up in the world when the parameter is read (`entity`, `entity_list`, `path`).
  A number goes through `Entity::from_ffi`. Anything else is `-32602`, naming the three forms.

**Tests:** `tests/framing.rs`, `tests/components.rs` and `tests/names.rs`.

### `bridge.rs`

**What it does:** finds components and resources by name, refuses writes that would panic or half
apply, and maps the reflection errors to protocol errors.

**Decisions:**
- **The storage check.** A world keeps a component type in one storage for life and panics on a
  write to the other. A registration made with `register_component` for a type the world already
  holds in the Sparse Shell (or the reverse) would hit that, so a write asks
  `World::dyn_term` first and answers `-32005`. Reading and removing are safe and are not checked.
- **Validate everything, then write.** `prepare_insert` builds every value once through the
  registry before the first insert.
- **`ErrorKind::Unsupported` is `REFUSED`, not `BAD_VALUE`:** it marks a type that cannot be built
  from any value (`Children`).

- **`clone_error` maps `CloneError`:** `NoRegistry` to `NO_REGISTRY`, a dead source or parent to
  `ENTITY_NOT_ALIVE`.

**Tests:** `tests/components.rs`, `tests/resources.rs`, `tests/clone.rs`.

### `methods/`

**What it does:** one file per subject, each exporting a `METHODS` table: `discover.rs`,
`schema.rs`, `stats.rs`, `query.rs`, `components.rs`, `entities.rs`, `names.rs`, `resources.rs`,
`watching.rs`, `prefabs.rs`, `control.rs` (feature `app`). `mod.rs` lists the tables. Adding a method is adding
an entry.

**Decisions:**
- **`world.stats` maps ids to registered names per storage,** because the two storages number their
  components separately.
- **`world.reparent_entities` uses `World::add_children`,** which checks every child before moving
  any.
- **`world.changed_tables` answers from the table stamps (gap 13),** not from rows: it lists the
  tables where a row entered or left or a toggleable component was switched (`structure`), and the
  components of each whose column may hold a value inserted (`added`) or inserted or changed
  (`changed`) after `since` (default 0; `null` as not given; at most 4294967295; the same reading
  as the `since` of `world.query`). A table with nothing to report is not listed. The columns are a
  hint, not rows: a mutable query that wrote nothing still marks its columns, and `world.query` with
  `changed` names the rows. It works without a registry (names fall back to the Rust type name,
  as in `world.stats`). It is not a watch: a `+watch` that skips a clean table is not built.
- **The `name` filter of `world.query` is built here and not in `mid-ecs`,** because `Name` is a
  Sparse Shell component of another crate and `reflect_query` cannot see it. It runs the query in
  three steps: the whole query with no rows, to refuse a bad request in `reflect_query`'s own
  order; the same match without `select` and `has`, unpaged, filtered by name; then `offset`,
  `limit` and the values of the returned rows only. `with_path` is added to the finished rows.

**Tests:** `tests/components.rs`, `tests/names.rs`, `tests/resources.rs`, `tests/watching.rs`,
`tests/serving.rs`, `tests/clone.rs`, `tests/tables.rs`, `tests/prefabs.rs`.

#### `methods/mod.rs`

**What it does:** joins each file's `METHODS` into the table that requests are looked up in.

#### `methods/prefabs.rs`

**What it does:** `world.capture_prefab`, `world.add_prefab`, `world.spawn_prefab`,
`world.list_prefabs`, `world.get_prefab` and `world.remove_prefab` for prefabs,
`world.set_prefab_recording`, and `world.prefab_changes`, `world.revert_prefab`, `world.prefab_apply_targets`, `world.apply_prefab`,
`world.unpack_prefab` and `world.save_prefab_variant` for instances. A prefab crosses the wire in
its JSON form. `.mdix` text is written here when asked for and never read, so a client cannot make
the engine run a DixScript `@IMPORTS`.

**Decisions:**
- **Parameters are strict.** `component` without the scope `component`, or `at` without `nested`, is
  refused and not ignored.
- **The storage check looks at the flattened prefab,** so a component that comes in through a base
  or a nested prefab is refused like one that the prefab lists itself.

### `watch.rs`

**What it does:** what a session remembers per watch, and the difference since the last look.

**Decisions:**
- **Value comparison instead of change ticks.** Ticks do not exist in the Sparse Shell, are
  stamped by writes that change nothing, and a watch would need its own tracker per component. The
  price is that every look reads everything the watch covers: its cost grows with the matched rows,
  every frame.
- **A watch that can no longer be read ends with an `error` event,** and does not fail silently or
  repeat the error every frame.

**Tests:** `tests/watching.rs`, plus two unit tests of the float comparison in the file.

### `session.rs`

**What it does:** `Session`: `handle(world, message)` returns the reply or nothing, `poll(world)`
returns the notifications owed, `watch_count` and `clear_watches` look after watches.

**Decisions:** the world is passed to each call and not held, so the program decides when the
protocol may touch it, and the same session works from a system, a loop or C.

**Tests:** all of `tests/` goes through it.

### `transport.rs`

**What it does:** the `Transport` trait (`try_receive`, `send`), the line reader,
`LineTransport` (a reader thread and a writer; `stdio()`), and `channel_transport` for a client in
the same process.

**Decisions:**
- **A thread per `LineTransport`,** because standard input has no portable non-blocking read and a
  frame must not wait for input. The queue holds 256 messages, after which the pipe holds the
  sender back. The module is not built for `wasm32`.
- **A line is capped at 4 MiB** (`MAX_MESSAGE_BYTES`). A longer one is read to its end and
  dropped, holding no more than the cap, and answered with one error.
- **Writes block.** A client that stops reading stops the program once the pipe is full.
- **The program must print nothing else to standard output** when it uses `stdio()`.

**Tests:** `tests/serving.rs`.

### `server.rs`

**What it does:** `Server<T>` joins a session to a transport for a program with frames
(`pump(world)`); `serve(world, reader, writer)` is the blocking loop for one without.

**Decisions:** events before messages; at most 256 messages per pump
(`MAX_MESSAGES_PER_PUMP`), so a client that never stops cannot hold a frame; a failed send closes
the server and drops the watches.

**Tests:** `tests/serving.rs`.

### `plugin.rs`

**What it does:** `RemotePlugin<T>` (feature `app`) adds one exclusive system to `PreUpdate` and
keeps the server in the `Remote` resource (`is_open`, `watch_count`, `last_error`).

**Decisions:**
- **`PreUpdate`,** which runs while paused, so a paused program can be inspected and stepped, and a
  pause asked for in it applies to the same frame.
- **One client per app.** A second plugin replaces the client and does not add a second system.

**Tests:** `tests/serving.rs` and the doctest.

### `ffi.rs`

**What it does:** the C API, declared by hand in `ffi-smoke-test/mid_remote.h`:

| Function | Does |
|---|---|
| `mid_remote_session_new` / `_free` | A session handle |
| `mid_remote_session_handle(session, world, request)` | Runs one message against a `MidEcsWorld`; returns the reply's length, 0 for no reply, or a negative `MidEcsStatus` |
| `mid_remote_session_poll(session, world)` | Keeps the watch notifications, one per line |
| `mid_remote_session_reply(session, out, capacity)` | Copies the kept text with a NUL |

**Decisions:**
- **Running and reading are separate calls,** so asking for the length, or a buffer that is too
  small, can never run a request twice.
- **A C host brings its own transport.** It passes text through.
- **One library.** `libmid_remote` carries `mid_ecs`'s C functions, so a C program links it alone
  and includes `mid_ecs.h` from `crates/mid-ecs/ffi-smoke-test`.
- **A C host cannot register types** (names are registered from Rust), so in a pure C program only
  the methods that name no type are useful.

**Tests:** unit tests in the file, using `mid-ecs`'s reflect fixture world, and
`ffi-smoke-test/test.c`: 24 checks.

### `tests/`

**What it does:** the crate's integration of all of the above, driven through `Session`, `Server`,
`serve` and `RemotePlugin`: `framing.rs`, `components.rs`, `names.rs`, `resources.rs`,
`watching.rs`, `serving.rs`, with shared fixtures in `mod.rs` (components in both storages, a
registration that refuses, an unregistered type, two resources, `mid_name::Name`, and `named`, which
spawns a named entity under a parent). `names.rs` covers paths as entity parameters in every method,
`world.resolve_path`, `world.entity_path`, `Name` as a component over the wire, the `name` filter
(including a seeded test that compares it with the plain query filtered and paged by hand) and
`with_path`. `clone.rs` covers `world.clone_entity`: the copy and the result's shape, the default,
`subtree` and the order of the pairs, a parent given as a number or a path (the copy last under
it), a clone inside its own tree, a link inside and outside the set, components that are not
registered or that refuse a write (reported, the rest copied), `null` for `subtree` and `parent`,
and every refusal leaving the world as it was. `disabled.rs` covers `world.set_disabled` and the
`include_disabled` parameter: the method turning an entity off and on and answering `null`, a dead
entity (`-32001` with the entity in `data`), the parameters (missing, wrong type, extra),
a path as the entity, the hierarchy over the wire, a query skipping disabled entities and the entities
below them, with `total` following, a term naming a marker, `include_disabled` as the one way to
select values of a disabled entity, the boolean check, `world.get_components`,
`world.list_components`, inserting and removing `Disabled` by name, `InheritedDisabled` refused,
spawning with `Disabled`, `world.stats`, a query watch seeing a disable as a departure and an enable as
a new row (and not at all with `include_disabled`), and `rpc.discover` listing the method and the
parameter. `toggled.rs` (16 tests) covers `world.set_component_enabled` and `include_toggled`: switching
off and on and saying whether anything changed, a Sparse Shell component, each refusal with its own code
(dead entity, component not held, type not opted in, the disabling markers), the parameter checks, a
query treating an off component as absent unless `include_toggled` names it, `without` matching it,
`select` and `has`, the `name` filter, the `include_toggled` list check, `world.get_components` and its
`off` key, `world.list_components`, removing an off component, a query watch seeing the switch as a row
leaving (and not with `include_toggled`), and `rpc.discover` listing the method and the parameter.
`tables.rs` (9 tests) covers the stamps over the wire: the `structure` and `columns` of `world.stats`
(with the numbers of the Rust API), and `world.changed_tables`: nothing listed when nothing happened,
`since` defaulting to 0 and `null` counting as not given, a write being `changed` and not `added` and
moving no structure, a spawn being added, changed and structure and a despawn structure only, only the
touched table listed, a disable showing as structure, the checks of `since` (type, negative, above
4294967295, an unknown key) and names without a registry.

#### `tests/mod.rs`

The shared fixtures: components in both storages, a registration that refuses, an unregistered
type, two resources and the helpers that send a request and read the answer.

#### `tests/framing.rs`

JSON-RPC itself and `rpc.discover`, including the list of method names a plain build offers. A new
method has to be added to that list.

#### `tests/prefabs.rs`

The twelve prefab methods over the wire: what a capture keeps, what a spawn makes, what each
instance method does to a prefab with a nested one, and every refusal, each leaving the world and
the library as they were.

#### `tests/components.rs`

The schema, stats, queries and every entity read and write. It includes that a spawn or an insert adds
what its components require, and that the values in the request win
(`docs/mid-ecs-required-components.md`).

## Known limits

- **While paused, `Clock` keeps wall time.** `elapsed` goes on growing; only `Physics` and the
  other held stages do not run.
- **Message and removal logs grow during a long pause,** because their readers in the held stages
  do not run.
- **Watches read everything they cover every frame.** A watch on a query that matches a large
  world is expensive.
- **A hand-written `ReflectComponent` that refuses during an insert** leaves the components
  inserted before it. The checks cover what the standard bridges can refuse.
- **Values are checked against the type's own `Reflect` form** before an insert, so a hand-written
  bridge that accepts a different shape is refused.
- **Standard input closing ends the client** even if steps are still owed; the demo host exits
  then.
- **`channel_transport` is unbounded** and has no length limit.
- **A batch runs whole in one frame,** however many requests it holds. The 4 MiB line limit is its
  only bound on a line transport.
- **No REST path model, no network transport, no authentication, no `mid` commands** (roadmap T4,
  T5).
- **No `world.trigger_event`,** message writing or `world.list_components+watch`.
- **Paths:** `world.query+watch` has no `name` and no `with_path`, and a watch started with a path
  follows the entity it found, not the path. A name that contains `/` is reachable by the list
  form only. Lookup rules and their limits (no backtracking, a scan for the root) are in
  `docs/mid-name.md`, "Known limits".
- **Disabling:** the answer to `world.set_disabled` is `null`, so a client reads the state back with
  `world.get_components`. A query watch with `include_disabled` false reports a disable as the entity
  leaving the rows and an enable as one arriving; there is no event that says "disabled".
- **Toggling:** a `world.get_components+watch` does not report a switch (the component is still held);
  a `world.query+watch` does, as a row leaving or arriving. There is no event that says "switched off".
  Opting a type in is not available over the wire.
- **The host registers `mid_name::Name`** (`mid_name::register_name`). A world without it answers
  `-32002` for that type name and cannot use the `name` filter; paths as parameters still work.

## Verification

Sandbox, Linux x86_64, rustc 1.97.0, 2026-12-05. No CI run yet. The pass for names and paths
(2026-12-07) is under its own heading below; the counts here are from before it.

| | count |
|---|---|
| `mid-remote` lib tests, no features | 82, plus 3 doctests |
| `mid-remote` lib tests, `--features app` | 91, plus 4 doctests |
| `ffi-smoke-test/test.c` against `libmid_remote.so` and `.a` | 24 checks each |
| valgrind on the C program (static link) | 977 allocations, 977 frees, no errors |

- **Mutation testing.** 99 hand-made mutants over `mid-remote`, `PauseControl`,
  `Clock::set_delta` and `reflect_resource.rs`. The first run left five alive. Four got tests (a
  required parameter not checked, `params` as an array accepted, only the first of several
  entities detached, the step hold not reset). The fifth is equivalent: after a line overflows,
  forgetting to drop the later chunks cannot be observed, because the line is already rejected.
- **Random requests.** A temporary test, not committed, sent random, malformed and hostile
  requests to a session over a world with Core and Shell components, a hierarchy, resources and a
  pause control: 1.2 million in a release build and 400,000 with debug assertions. It checked that
  nothing panics, every reply and event parses, a refused write changes no entity or resource, and
  the hierarchy stays consistent. It found the allocator fault under "Fixes and Problems"; with
  that fixed it found nothing more. Refused batches, garbled messages and the two deliberately
  stubborn registrations were left out of the "changes nothing" check.
- **Cost on existing paths.** `diag_ir_ops` under callgrind, main against this branch, with and
  without the `reflect` feature. Before the allocator fix the instruction count per operation was
  the same in all sixteen cases. With it, `get` goes from 108 to 110 per lookup, and the other
  modes (`insert`, `remove`, `spawn`, `spawn1`, `insert1`, `remove1`, `churn1`) move between -2
  and +5.5. The protocol itself was not benchmarked.
- **Clippy** with `--no-deps` reports nothing in `mid-remote`. `rustfmt` is clean on
  `mid-remote` and `mid-app`.
- **The workflow's steps** were run against a clean copy of the tree and passed, except the
  package install, the `wasm32` check and the i686 tests.
- **The demo host** was run with piped input: query, stats, schema, watch, pause, step and the
  error replies.
- **Not verified:** `wasm32` and i686 (the targets cannot be downloaded in the sandbox), macOS,
  Windows, Android, and any client other than the tests, the C program and a shell pipe.
  `mid-remote` cannot be checked on rustc 1.75 because `mid-ecs` does not build there.

### Names and paths, 2026-12-07

Sandbox, Linux x86_64, rustc 1.97.0. No CI run yet.

| | count |
|---|---|
| `mid-remote` lib tests, no features | 108, plus 3 doctests |
| `mid-remote` lib tests, `--features app` | 117, plus 4 doctests |
| `tests/names.rs` (part of the above) | 26 |
| `ffi-smoke-test/test.c` against `libmid_remote.so` | 24 checks, none failed |

- **Mutation testing.** 35 hand-made mutants over the path and name code of `mid-remote`: strings
  and lists not read as paths, digit strings read as numbers, slashes trimmed, a list item that is
  not a string accepted, the wrong error code or `data` key, the order of a path reversed, `null`
  for no path swapped for an empty list, the name filter inverted, `total` counted before the
  filter, `offset` and `limit` dropped, the first of the three steps dropped, duplicate `select`
  names kept, `path` put first in the row, `with_path` on by default, an empty or non-string
  `name` accepted, and, at each of the nine places a method reads an entity, a version that takes
  only numbers. All 35 were caught on the first run.
- **Random requests.** A temporary test, not committed, built random worlds of 4 to 17 named and
  unnamed entities with twin names at every level, names with `/`, digits, control characters and
  non-Latin text, and random parents. It sent `world.resolve_path` and `world.entity_path` random
  strings, lists, numbers (some of them real entity numbers), booleans, `null` and objects, and
  bent real paths a little (a segment dropped, added or replaced, the first two swapped). It
  checked every outcome against a separate model of the lookup: found, `-32010` with the right
  `data.path`, `-32602` for a malformed one, `-32001`, and `null` or the exact list from
  `world.entity_path`. A second test sent `world.query` with random `name`, `with_path`, `offset`
  and `limit` and compared the rows, `total`, `components`, `has` and `path` with the plain query
  filtered and paged by hand. About 4.8 million path requests and 0.7 million named queries over
  four seeds in a debug build found nothing in the code. Its first run failed twice because the
  test itself was wrong (entity numbers carry a generation, and the plain query had no `select`).
  It was also too weak at first: it did not catch lowest-against-highest root or first-against-last
  child, because equal names were rare. After twin names were made common it caught both.
- **Cost on existing paths.** No file of `mid-ecs` changed, so there is nothing to compare under
  callgrind. The protocol was not benchmarked.
- **Clippy** reports nothing in `mid-remote`, with and without `app`. `rustfmt` is clean.
- **Not verified:** `wasm32` and i686, macOS, Windows, Android. The two workflows were not run.

### Entity cloning, 2026-12-08

Sandbox, Linux x86_64, rustc 1.97.x. No CI run yet.

| | before | after |
|---|---|---|
| `mid-remote` lib tests, no features | 108 | 121 |
| `mid-remote` lib tests, `--features app` | 117 | 130 |
| `tests/clone.rs` (part of the above) | | 13 |

- **Mutation testing.** 13 hand-made mutants of `world.clone_entity` and `clone_error`: `subtree`
  on by default, the parent dropped (in the options and in reading the parameter), each skipped
  `kind` swapped, the `count` and `component` fields and the `message` removed or blanked, `from`
  and `to` swapped, `copies` emptied, the copy replaced by the dead handle, and each of the two
  error mappings changed. 12 were caught. One survives and is not reachable: a `not_in_destination`
  skip can only arise when copying between two worlds with different registries, which the
  method, working on one world, cannot do.
- **Random requests.** A temporary test, not committed, sent 36,000 random `world.clone_entity`
  requests to 3,000 random worlds. 16,685 were accepted (6,614 with `subtree`, 4,602 with a
  parent) and 19,315 refused. A model checked every outcome; see `docs/mid-ecs-reflect.md`,
  "Entity remapping and cloning, 2026-12-08". Nothing found in the method.
- **Clippy** reports nothing in `mid-remote`; `rustfmt` is clean on the new test file.
- **Not verified:** `wasm32` and i686, macOS, Windows, Android; no workflow was run.

### Disabling, 2026-12-11

Sandbox, Linux x86_64, rustc 1.97.x. No CI run yet.

| | before | after |
|---|---|---|
| `mid-remote` lib tests, no features | 121 | 141 |
| `mid-remote` lib tests, `--features app` | 130 | 150 |
| `tests/disabled.rs` (part of the above) | | 20 |

- **Mutation testing.** Hand-made mutants of the method and its parameters, among the 101 listed in
  `docs/mid-ecs-disabling.md`: the value written (`disabled` inverted), the boolean check on
  `disabled`, and `include_disabled` removed from the parameter list of
  `world.query` and of `world.query+watch`. All caught.
- **Clippy** reports exactly what it reports on main; `rustfmt` is clean on the new test file.
- **Not verified:** `wasm32` and i686, macOS, Windows, Android; no workflow was run.

### Toggling, 2026-12-14

Sandbox, Linux x86_64, rustc 1.97.x. No CI run yet.

| | before | after |
|---|---|---|
| `mid-remote` lib tests, no features | 141 | 157 |
| `mid-remote` lib tests, `--features app` | 150 | 166 |
| `tests/toggled.rs` (part of the above) | | 16 |

- **Mutation testing.** Four hand-made mutants of this crate, among the 84 listed in
  `docs/mid-ecs-toggle.md`: "not toggleable" reported as "not present", the by-name query ignoring the
  off state, the `off` list naming the components that are on, and `changed` always `true`. All
  caught.
- **Clippy** reports exactly what it reports on main; `rustfmt` is clean on the new test file.
- **Not verified:** `wasm32` and i686, macOS, Windows, Android; no workflow was run.

### Table changes, 2026-12-20

Sandbox, Linux x86_64, rustc 1.97.x. No CI run yet.

| | before | after |
|---|---|---|
| `mid-remote` lib tests, no features | 157 | 166 |
| `mid-remote` lib tests, `--features app` | 166 | 175 |
| `tests/tables.rs` (part of the above) | | 9 |

`rpc.discover` lists 26 methods (`world.changed_tables` is the new one); `BASE_METHODS` in
`tests/framing.rs` is that list.

- **Mutation testing.** Three hand-made mutants of this crate, among the 48 listed in
  `docs/mid-ecs-table-changes.md`: `added` and `changed` swapped, `structure` always false, and a method
  that lists clean tables too. All caught.
- **Clippy** found nothing in the lines this gap wrote in this crate; `rustfmt` is clean on the new test
  file and on the changed lines.
- **Not verified:** `wasm32` and i686, macOS, Windows, Android; no workflow was run.

### Observer propagation, 2026-12-22

Sandbox, Linux x86_64, rustc 1.97.x. No CI run yet.

| | before | after |
|---|---|---|
| `mid-remote` lib tests, no features | 166 | 166 |
| `mid-remote` lib tests, `--features app` | 175 | 175 |

No test was added: the expected keys of the `world.stats` result in `tests/components.rs` gained
`observers`, and the same test now checks that the value is 0 and that it is 1 after an observer is
added.

- **Mutation testing.** One hand-made mutant of this crate, among the 64 listed in
  `docs/mid-ecs-observer-propagation.md`: `observers` always 0. Caught.
- **Not verified:** `wasm32` and i686, macOS, Windows, Android; no workflow was run.

### Prefabs, 2026-12-27

Sandbox, Linux x86_64, rustc 1.100. 176 tests without features and 186 with `app` pass. No CI run
yet; `wasm32` and i686 were not run here.

### Prefab instances, 2026-12-31

Sandbox, Linux x86_64, rustc 1.100. 178 tests without features and 188 with `app` pass, doctests
included. No CI run yet; `wasm32` and i686 were not run here.

## CI and Workflows

- `.github/workflows/mid-prefab-test.yml` runs `mid-remote`'s tests again with `mid-prefab`; see
  `docs/mid-prefab.md`, "CI and Workflows".
- `.github/workflows/mid-remote-test.yml`: manual dispatch only. Tests `mid-remote` with and
  without `app`, tests `mid-app` and `mid-time`, pipes three requests through the demo host,
  compiles and runs the C program against both libraries and under valgrind, checks
  `wasm32-unknown-unknown`, and tests on i686. Every check runs; the last step fails the run if
  one failed. `rustfmt` and clippy are reported only. Results go to the job summary and an
  artifact.
- It reuses `scripts/parse_test_results.py` and the two C-log readers in
  `scripts/mid_ecs_ffi_results.py`. The first does not list a doctest that has no item name or is
  compile-only, so its totals are lower than cargo's; such a failure still fails its step.
- `.github/workflows/mid-disable-test.yml` runs `mid-remote`'s tests again with `mid-ecs` and
  `mid-editor`; see `docs/mid-ecs-disabling.md`, "CI and Workflows".
- `.github/workflows/mid-toggle-test.yml` runs `mid-remote`'s tests again with `mid-ecs` and
  `mid-editor`; see `docs/mid-ecs-toggle.md`, "CI and Workflows".
- `.github/workflows/mid-table-changes-test.yml` runs `mid-remote`'s tests again with `mid-ecs` and
  `mid-editor`; see `docs/mid-ecs-table-changes.md`, "CI and Workflows".
- `.github/workflows/mid-observer-propagation-test.yml` runs `mid-remote`'s tests again with `mid-ecs` and
  `mid-editor`; see `docs/mid-ecs-observer-propagation.md`, "CI and Workflows".
- `.github/workflows/mid-name-test.yml` runs `mid-remote`'s tests again with `mid-name` and
  `mid-editor`; see `docs/mid-name.md`, "CI and Workflows".

## Fixes and Problems

### `mid-ecs`, `entity_alloc.rs`
- A client could send a small number as an entity and, if that slot was empty, have it treated as
  alive. `world.despawn_entity` then corrupted the id allocator. This was a fault in `mid-ecs`,
  not in the protocol; the fix and its cost are in `docs/mid-ecs.md`, "`entity_alloc.rs`".
  `a_small_number_cannot_stand_for_an_empty_slot` in `tests/components.rs` covers it from this side.

### `params.rs`
- A test expected a string or a list in an entity parameter to answer "entity paths are not
  supported yet". It was rewritten to check the new refusals. The method list that `rpc.discover`
  must give and the `list_components` test of every registered type had to include the two new
  methods and `mid_name::Name`. These were expected changes, not faults.

### `watch.rs`
- A test expected an entity watch to fail when the registry was replaced with an empty one. It
  reports the components as `removed` instead, which is right: nothing registered is held. The
  query watch is the one that fails, since it names a type.

### `methods/control.rs` and `server.rs`
- The first design read every waiting message in one pump, so a client that sent `world.step` and
  a query together got the world from before the step. The pump now stops after a step.
