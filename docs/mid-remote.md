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

Dependencies: `mid-ecs` (feature `reflect`), `mid-reflect` (feature `math`), and `mid-app` behind
the `app` feature. No `serde`, no async runtime. JSON is `mid-reflect`'s own `Value`.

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
| Entity ids on the wire (question 4) | Plain numbers. A string or an array will mean a path once gap 4 is built |
| What can be watched | One entity, and a query, as notifications after each frame |
| Stepping | A pause control in `mid-app`. While paused `PreUpdate` and `PostUpdate` still run |
| Path syntax (question 2, for gap 4) | `/` as the separator, and an array form (`["Player","Arm"]`). Not built yet |
| Duplicate sibling names (`mid-nodes` N3) | Allowed; the first match wins |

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

**Entities** are the number `Entity::as_ffi` gives, the same one the C API takes. A JavaScript
client reads such a number exactly up to 2^53. The generation is the high 32 bits and goes up by 2
each time an index is reused, so an id passes that after about a million reuses of one index.

### Methods

`?` marks an optional parameter. For an optional parameter `null` means "not given", with one
exception noted under `world.query`. For `value`, `null` is data.

| Method | Parameters | Result |
|---|---|---|
| `rpc.discover` | none | An OpenRPC 1.3.2 document listing the methods of this build and their parameter names |
| `registry.schema` | none | `{name: description}` for every registered type, in registration order |
| `world.stats` | none | `{tick, entities, archetypes, shell, resources, pause?}` |
| `world.query` | `with?`, `without?`, `any_of?`, `added?`, `changed?`, `since?`, `select?`, `has?`, `offset?`, `limit?` | `{total, count, rows: [{entity, components, has}]}` |
| `world.get_components` | `entity`, `components?`, `strict?` | `{components: {name: value}, missing: [name], unreflected?}` |
| `world.list_components` | `entity?` | The component names the entity holds, or every registered one |
| `world.insert_components` | `entity`, `components: {name: value}` | `null` |
| `world.remove_components` | `entity`, `components: [name]` | `{removed: [name]}` |
| `world.mutate_components` | `entity`, `component`, `path`, `value` | `null` |
| `world.spawn_entity` | `components?: {name: value}` | `{entity}` |
| `world.despawn_entity` | `entity` | `null` |
| `world.reparent_entities` | `entities: [entity]`, `parent?` | `null`. Without `parent` the entities are detached |
| `world.list_resources` | none | Every registered resource name, present or not |
| `world.get_resources` | `resource` | `{value}` |
| `world.insert_resources` | `resource`, `value` | `null` |
| `world.remove_resources` | `resource` | `{removed: bool}` |
| `world.mutate_resources` | `resource`, `path`, `value` | `null` |
| `world.get_components+watch` | `entity`, `components?` | `{watch, components, missing}`, then notifications |
| `world.query+watch` | `with?`, `without?`, `any_of?`, `select?`, `has?` | `{watch, total, count, rows}`, then notifications |
| `world.unwatch` | `watch` | `{removed: bool}` |
| `world.pause` | none | `{paused, pending_steps}` (feature `app`) |
| `world.resume` | none | `{paused, pending_steps}` (feature `app`) |
| `world.step` | `frames?` (default 1) | `{paused, pending_steps}` (feature `app`) |

Notes by method:

- **`registry.schema`.** A description is `{"kind":"struct","fields":[{"name","type"}]}`,
  `{"kind":"newtype","type"}` or `{"kind":"enum","variants":[..]}`, plus `component`
  (`"core"`, `"shell"` or `null`) and `resource` (a boolean).
- **`world.stats`.** `archetypes` is `[{id, rows, components}]`, empty tables included; `shell` is
  `[{name, entities}]`; `resources` lists the registered resources that are present. A component
  with no registration appears under its Rust type name. Works without a registry. `pause` is
  there only in an `app` build whose world has a `PauseControl`.
- **`world.query`** is `ReflectQuery` as it stands (`docs/mid-ecs-reflect.md`,
  "`reflect_query.rs`"). Its lists must be lists when present: only `limit` may be `null`.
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

## REST path model (proposed, not built)

The maintainer asked for both shapes to be designed. This one is a proposal for a thin layer over
the JSON-RPC methods: no code exists for it, and only the shape decision above has been agreed.

**Shape.** One pure function turns `(HTTP method, URL, body)` into `(JSON-RPC method, params)`, and
the answer back into `(status, body)`. It holds no state and no rules of its own, so every check
stays in the methods above. A server that speaks HTTP sits outside it.

**The entity is always the last part of a URL.** Flecs does the same. Once names exist (gap 4)
`{entity}` can be a path such as `Player/Arm`, and a child called `components` cannot collide with a
route. Until then it is the entity's number.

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
| `-32601`, `-32001`, `-32002`, `-32004` | 404 |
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
- **A string or array where an entity is expected** says "entity paths are not supported yet"
  instead of "wrong type", because those two forms are reserved for gap 4.

**Tests:** `tests/framing.rs`.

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

**Tests:** `tests/components.rs`, `tests/resources.rs`.

### `methods/`

**What it does:** one file per subject, each exporting a `METHODS` table: `discover.rs`,
`schema.rs`, `stats.rs`, `query.rs`, `components.rs`, `entities.rs`, `resources.rs`,
`watching.rs`, `control.rs` (feature `app`). `mod.rs` lists the tables. Adding a method is adding
an entry.

**Decisions:**
- **`world.stats` maps ids to registered names per storage,** because the two storages number their
  components separately.
- **`world.reparent_entities` uses `World::add_children`,** which checks every child before moving
  any.

**Tests:** `tests/components.rs`, `tests/resources.rs`, `tests/watching.rs`, `tests/serving.rs`.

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
`serve` and `RemotePlugin`: `framing.rs`, `components.rs`, `resources.rs`, `watching.rs`,
`serving.rs`, with shared fixtures in `mod.rs` (components in both storages, a registration that
refuses, an unregistered type, two resources).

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
- **No `world.trigger_event`,** message writing, entity paths or `world.list_components+watch`.

## Verification

Sandbox, Linux x86_64, rustc 1.97.0, 2026-12-05. No CI run yet.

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

## CI and Workflows

- `.github/workflows/mid-remote-test.yml`: manual dispatch only. Tests `mid-remote` with and
  without `app`, tests `mid-app` and `mid-time`, pipes three requests through the demo host,
  compiles and runs the C program against both libraries and under valgrind, checks
  `wasm32-unknown-unknown`, and tests on i686. Every check runs; the last step fails the run if
  one failed. `rustfmt` and clippy are reported only. Results go to the job summary and an
  artifact.
- It reuses `scripts/parse_test_results.py` and the two C-log readers in
  `scripts/mid_ecs_ffi_results.py`. The first does not list a doctest that has no item name or is
  compile-only, so its totals are lower than cargo's; such a failure still fails its step.

## Fixes and Problems

### `mid-ecs`, `entity_alloc.rs`
- A client could send a small number as an entity and, if that slot was empty, have it treated as
  alive. `world.despawn_entity` then corrupted the id allocator. This was a fault in `mid-ecs`,
  not in the protocol; the fix and its cost are in `docs/mid-ecs.md`, "`entity_alloc.rs`".
  `a_small_number_cannot_stand_for_an_empty_slot` in `tests/components.rs` covers it from this side.

### `watch.rs`
- A test expected an entity watch to fail when the registry was replaced with an empty one. It
  reports the components as `removed` instead, which is right: nothing registered is held. The
  query watch is the one that fails, since it names a type.

### `methods/control.rs` and `server.rs`
- The first design read every waiting message in one pump, so a client that sent `world.step` and
  a query together got the world from before the step. The pump now stops after a step.
