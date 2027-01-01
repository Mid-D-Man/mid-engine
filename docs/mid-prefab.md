# mid-prefab

## Overview

Prefabs: a subtree of entities kept as data. `Prefab::capture` reads an entity and everything below it, `Prefab::spawn` makes it again, `Prefab::to_mdix` writes the file and `Prefab::from_mdix` reads it. A `PrefabLibrary` held by the world names them, which is what the C API, the remote protocol and the editor use.

**Built:** capture, save, load and spawn from Rust, C, JSON-RPC and the editor. A prefab may be a variant of another or have others nested in it. A spawned instance can be compared with what was spawned, reverted, applied to a prefab, saved as a variant or unpacked.

**Scenes:** a `Scene` is the same nodes with any number of roots, saved to a file in a project (see "`scene.rs`"). The editor saves and opens a level with it. There is no C or JSON-RPC use.

**Not built:** data assets and their overrides, and bringing instances that are already placed up to date when their prefab is edited.

## The file

`<name>.prefab.mdix`. This is what a captured `Gun` with one child looks like:

```
// Brought to u by MidManStudio
@CONFIG(
  version -> "1.0.0"
  features -> "data"
)

@DATA(
  format_version = 1
  name = "Gun"

  nodes::
    { id = "Gun", components = [
      { type = "mid_ecs::LocalTransform", value = { rotation = { w = 1.0, x = 0.0, y = 0.0, z = 0.0 }, scale = { x = 1.0, y = 1.0, z = 1.0 }, translation = { x = 0.0, y = 0.0, z = 0.0 } } },
      { type = "mid_name::Name", value = { name = "Gun" } }
    ] }
    { id = "Barrel", parent = "Gun", components = [
      { type = "mid_ecs::LocalTransform", value = { rotation = { w = 1.0, x = 0.0, y = 0.0, z = 0.0 }, scale = { x = 1.0, y = 1.0, z = 1.0 }, translation = { x = 0.0, y = 0.0, z = 0.0 } } },
      { type = "mid_name::Name", value = { name = "Barrel" } }
    ] }
)
```

The file's own keys:

| Key | Meaning |
|---|---|
| `format_version` | `1`. May be left out of a hand-written file. A larger number is refused. |
| `id` | The asset ID, 32 hex digits. A library gives one to a prefab without it, and it stays through renames. |
| `name` | What the library calls it. |
| `base` | The prefab this is a variant of. |
| `overrides` | What this changes in the base and in nested prefabs. |
| `nodes` | The nodes this prefab adds. Without a `base` the first is the root. Every node is after its parent, siblings in child order. |

A node's keys:

| Key | Meaning |
|---|---|
| `id` | Unique in the prefab, readable, without `/`. |
| `parent` | The parent's `id`, or the address of a node inside a nested prefab. Only the root has none. |
| `prefab` | Another prefab that stands here. |
| `off` | Components that are switched off. |
| `removed` | Required components the entity does not have, so that spawning does not fill them in. |
| `components` | `{ type, value }`, or `{ type, json }`, or `{ type }` alone for the type's default. |

A value that holds an entity handle points at a node by its `id` or address.

### Variants and nested prefabs

A variant holds only what it changes and adds. This one is a `Tank` with a longer left barrel,
without its antenna, and with a second gun:

```
@DATA(
  format_version = 1
  id = "3f1c9a0b7d2e4c58a1b6e0f94d7c2a15"
  name = "HeavyTank"
  base = { id = "9b0e5d3a41c84f7e8a2d6c1b0f3e7d92", name = "Tank" }

  overrides::
    { node = "LeftGun/Barrel", type = "mid_ecs::LocalTransform", field = "scale.z", value = 2.0 }
    { node = "Antenna", remove = true }

  nodes::
    { id = "RearGun", parent = "Tank", prefab = { id = "0c7a2f19e6b34d05b8c4a9d1537e6f48", name = "Gun" }, components = [] }
)
```

**Addresses.** A node inside a nested prefab is addressed by the id of the node that places it and
its own id, `LeftGun/Barrel`, to any depth. The root of a nested prefab has the address of the node
that places it.

**Placing.** The components, `off` and `removed` of a node with `prefab` are laid over that
prefab's root, so each placement has its own position and name.

**References.** `base` and `prefab` are a name, or `{ id, name }`. The ID decides when it is there
and the name is a label that a library keeps current. A hand-written file may give the name alone.

**Overrides.** Each names a `node` and one of these. `json` may stand for `value`.

| Keys | Effect |
|---|---|
| `type`, `field`, `value` | Sets one field. `field` is a dot path of any depth. A list is replaced whole. |
| `type`, `value` | Adds the component, or replaces it. |
| `type` | The same with the type's default. |
| `type`, `remove = true` | Takes the component away. |
| `type`, `off = true` or `false` | Switches the component off or on. |
| `remove = true` | Takes the node and everything below it away. |

**What no longer applies** is skipped and reported, and stays in the file: a node, component or
field that a base or nested prefab has since lost, or a handle whose target is gone (it is dead).
A node a variant adds under an id its base has since taken gets a new id (`Gun.001`).

A prefab cannot contain itself. At most 16 prefabs sit inside one another, and a prefab with its
nested ones comes to at most 65,536 nodes.

`<name>.scene.mdix` has the same keys. Any number of nodes may lack a `parent`, an empty scene is
`nodes = []`, and an entity spawned from a prefab lists its `mid_prefab::PrefabMember`.

## Instances

Spawning marks every entity with `PrefabMember`. While the library is recording, it also marks the
root with `PrefabInstance`, which holds a *record* of what was spawned. The changes of an instance
are what differs from that record, not from the prefab as it is now. Editing a prefab changes what is
spawned afterwards, and applying writes only what was changed on that instance.

Recording is **off until turned on**: `World::set_prefab_recording` or
`PrefabLibrary::set_recording` in Rust, `mid_prefab_set_recording` in C,
`world.set_prefab_recording` in JSON-RPC. The editor turns it on. An entity spawned while it was off
cannot be listed, reverted, applied, saved as a variant or unpacked, and a capture that keeps links
copies it in.

| Operation | Rust | What it does |
|---|---|---|
| List | `changes` | The changes as overrides, and the entities added. |
| Revert | `revert` | Puts the instance back the way it was spawned. |
| Apply | `PrefabLibrary::apply` | Writes the changes into the instance's prefab, a nested one, or the base of a variant. |
| Save as variant | `PrefabLibrary::save_variant` | A new variant holding the changes; the instance becomes one of it. |
| Unpack | `unpack` | Ordinary entities again, one level or completely. |

Revert and apply take a `Scope`: the whole instance, one entity, or one component of one entity.
The root's `LocalTransform` and `Name` are where the instance was put and what it is called, so they
are never reverted or applied.

"Make a prefab" over a tree that holds placed prefabs comes in two forms. `Prefab::capture` copies
them in and gives a plain prefab. `PrefabLibrary::capture_linked` keeps them as nested prefabs, and
gives a variant when the root is itself an instance.

## Limits

- Keeping the record makes spawning slower. In a release build on an x86-64 server, a prefab whose
  nodes have a transform and a name took:

  | Nodes | Without a record | With a record | Record size |
  |---|---|---|---|
  | 1 | 6 µs | 13 µs | 0.3 KB |
  | 8 | 27 µs | 77 µs | 2 KB |
  | 64 | 240 µs | 690 µs | 16 KB |

  Recording is therefore off until turned on.
- `changes` on 64 nodes took 0.23 ms and on 512 nodes 1.9 ms, on the same machine. A tool that
  shows marks every frame has to keep the answer.
- Not measured on a phone.

## Modules

### `lib.rs`

**What it does:** the crate's public names.

**Decisions:**
- A separate crate, so that `mid-ecs` does not depend on a file format or on DixScript.
- Reading `.mdix` is behind the `dixscript` feature. Writing needs no feature.
- The crate builds as a Rust library, a shared library and a static library.

### `member.rs`

**What it does:** `PrefabMember { prefab, node }` on every spawned entity and
`PrefabInstance { prefab, asset, record }` on the root of an instance, both Sparse Shell components.

**Decisions:**
- `node` is the node's address, and capturing a spawned entity keeps the last part of it as the id
  even after a rename, so references to it survive.
- The record is JSON text in a field, so that it is cloned, saved with a scene and read back like
  any other component.
- Neither is written into a prefab file. A scene keeps both, so a loaded level can still list,
  revert and apply the instances that had a record when it was saved.

### `prefab.rs`

**What it does:** the data, its shape checks, and its form as a `mid_reflect::Value`, which JSON, `.mdix` and the remote protocol all carry.

**Decisions:**
- Nodes are addressed by a readable unique id, not by index or path.
- An unknown key is an error, so that a misspelling is not silently ignored.
- A variant is a prefab with a `base`, not a second type, and a nested prefab is a node with
  `prefab`. Everything that holds prefabs holds all three.
- `validate` checks what the prefab alone can show. Addresses into other prefabs are checked when it
  is spawned, so a prefab may be loaded before the ones it names.
- `format_version` is written from the first delivery, so that a later change of form can be told
  apart. A build from before asset IDs refuses a file that has one, as an unknown key.
- A scene shares the node checks (`check_nodes`) and the document form (`document_value`, `read_document`); only the rule of one root differs.

**Tests:** in the file.

### `capture.rs`

**What it does:** reads live subtrees into nodes (`read_nodes`), and one of them into a `Prefab`.

**Decisions:**
- Node ids come from the entity's name (`Gun`, `Gun.001`), or `Node`. A spawned entity keeps the id it has.
- A handle to an entity outside the subtree is written as dead.
- `GlobalTransform` and `GlobalTransformLWC` are listed without a value: the engine computes them, and moving an object then changes one line of the file.
- A component the registry does not know is left out and counted, per node.
- A component registered for one storage and held in the other is not captured.
- Several roots are read with one id index, so a handle from under one root to under another is kept.
  Capturing them apart and joining the results would lose it.
- The next number for each repeated name is remembered, so ids are made in linear time.
- `Prefab::capture` copies placed prefabs in. Keeping links is `compose.rs`, which needs a library.

**Tests:** in the file.

### `spawn.rs`

**What it does:** checks nodes against the world's registry, then makes their entities (`make_nodes`, for a prefab and a scene). `Prefab::spawn` then marks them and, if the library is recording, records what was made. `Prefab::flatten` gives the same nodes without spawning.

**Decisions:**
- Everything is checked before anything is made. An error leaves the world as it was.
- A prefab that takes nothing from another is spawned from its own nodes, without resolving or
  copying them.
- The record is read back from the entities, not copied from the prefab. It then holds defaults,
  filled requirements and what hooks changed, and none of those shows as a change.
- What a hook hangs below an instance while it is spawned is not in the record.
- A required component the node neither lists nor removes is filled with its default.
- A number written by hand where a handle is expected becomes a dead handle, so that it cannot land on an entity by accident. A string that names no node is an error.
- A type that maps its own handles (`MapEntities`) stores a number in the file, since there is no place to write a node id.

**Tests:** in the file, including a round trip over random trees.

### `scene.rs`

**What it does:** `Scene`: `capture` from a list of roots, `spawn`, the `.mdix` form, and `save` and
`load` at a `mid_storage::ProjectPath`.

**Decisions:**
- A scene is a prefab's nodes with any number of roots, not a second format.
- The caller says which entities are roots. A world also holds cameras, gizmos and other things that
  are not part of a level.
- `spawn` adds to the world. It does not remove the scene that was there.
- `spawn` marks nothing. `PrefabMember` is there only where the file lists it.
- Instances of prefabs are stored flattened, with their marks. A scene does not store a reference
  and the changes in place of the entities, so it loads without the prefabs.
- `save` writes through `mid_storage::write_atomic`; both file functions refuse a path that does not
  end in `.scene.mdix` and return `mid_storage::StorageError`, which keeps the path of an I/O error.

**Limits:**
- Loading 5,000 nodes of three components took 1.2 s in a release build on an x86-64 server, almost
  all of it DixScript; 1,000 took 0.15 s. Not measured on a phone, which will be slower. Spawn and
  capture of 20,000 bare nodes took under 20 ms each.
- A handle to an entity outside the scene is written as dead, without a report.

**Tests:** in the file.

### `library.rs`

**What it does:** `PrefabLibrary`, a world resource of prefabs by name, each with an asset ID, and the `WorldPrefabs` methods on `World`.

**Decisions:**
- Prefabs are named, not handed out as handles, so that the C API has nothing to free.
- The ID is what a reference means, so renaming a prefab breaks nothing. Replacing a prefab by name
  keeps its ID. A second prefab carrying an ID already held is refused.
- A prefab may be added before the ones it names. Their IDs are written into the reference when they
  arrive.
- A cycle is refused when a prefab is added, not only when it is spawned.
- A prefab that others use may be removed. Spawning them then fails and names the missing one, and
  `dependants` lets a tool ask first.
- A prefab with the same name as a removed one but another ID is not taken for it. The error says
  that it is a different prefab.
- Recording is off until turned on. A game spawns many times and seldom reverts or applies, and
  keeping the record more than doubles the cost of a spawn. The tool that needs it asks for it.

**Tests:** in the file.

### `write.rs`

**What it does:** writes the `.mdix` text of a prefab or a scene. The header and the string quoting are `mid_storage::mdix`'s.

**Decisions:**
- Written by this crate rather than by DixScript. DixScript keeps object fields in a hash map, so its output changes order from run to run.
- Keys are sorted. The same prefab is always the same text.
- A value DixScript cannot hold as data is written as JSON text under `json`.

DixScript 1.0.0 limits found by probing, and what the writer does about each:

| Limit | What happens in DixScript | What the writer does |
|---|---|---|
| Array with mixed element types | rejected | `json` |
| Integer above `i64::MAX` | rejected | `json` |
| More than 12 levels of nesting | rejected; very deep nesting can lose the value without an error | `json` past 9 levels |
| Key that is not a plain word, or is `true` or `false` | a quoted key parses and the property is lost | `json` |
| Raw newline inside a string | the property is lost without an error | written as `\n` |
| Object field order | not kept | sorted |

**Tests:** in `load.rs`, which needs the reader.

### `load.rs`

**What it does:** `read_value`, the `@DATA` of a file as a `Value`, and `Prefab::from_mdix`.

**Decisions:**
- Reading is `mid_storage::mdix::read`, which refuses `@IMPORTS`, `@DLM` and `@SECURITY` and takes
  DixScript without its default features, so that no network code is built.

**Tests:** in the file: random values written and read back.

### `ffi.rs`

**What it does:** the C API, matched by `ffi-smoke-test/mid_prefab.h`.

**Decisions:**
- A world with no type registry is given one with the engine's components, `Name`, `PrefabMember` and `PrefabInstance`. A registry that a Rust host installed is used as it is.
- A function that works on an instance takes any entity of it.
- `mid_prefab_capture_with` takes `MID_PREFAB_KEEP_LINKS`; `mid_prefab_capture` copies placed
  prefabs in.
- Changes, apply targets and what no longer applies are returned as JSON, with the
  length-then-copy pattern of the other text functions.
- C cannot register types, so components registered only from C are counted as left out.
- Entities are the same `uint64_t` numbers as in `mid_ecs.h`, and the status codes are its `MID_ECS_*` values.

**Tests:** `ffi-smoke-test/test.c`, run against the shared and the static library and under valgrind.

### `reference.rs`

**What it does:** `PrefabRef`, `Override` and `Change`, and their form in a file.

**Decisions:**
- An override changes one field, one component or one node, so that the rest keeps following the
  base.
- `superseded_by` says when a later override leaves nothing of an earlier one, so that applying
  many times does not grow the file.

**Tests:** in the file.

### `resolve.rs`

**What it does:** works a variant or a prefab with nested ones out into one flat list of nodes, and
reports what no longer applies (`Stale`).

**Decisions:**
- The base first, then removals, then the prefab's own nodes with nested ones opened out, then the
  other overrides in the order written. A removal therefore makes room for a node of the same id.
- What has no target is reported and skipped, not refused, so that editing one prefab cannot make
  the ones built from it unusable.
- A handle value is an address inside one prefab and is rewritten as the prefab is placed inside
  another. A type that maps its own handles has numbers instead, which are renumbered the same way.
- A stack of the prefabs being worked out finds a cycle in a library that was changed by hand.

**Tests:** in `linked_tests.rs`.

### `record.rs`

**What it does:** `Record`, what an instance looked like when it was spawned, and its JSON form.

**Decisions:**
- Changes are worked out against the record and not against the prefab, so an instance keeps the
  version it was spawned from.
- It also holds each nested prefab and the base as that prefab alone, which applying into them and
  unpacking one level need.

**Tests:** in `linked_tests.rs`.

### `live.rs`

**What it does:** reads a live subtree and puts the handles in its values into other terms: node
ids, addresses or positions. Capture, recording, comparing and applying all read through it.

### `instance.rs`

**What it does:** matches a live instance against its record and lists what differs (`changes`,
`Changes`, `Scope`).

**Decisions:**
- An entity is a node of the instance when its `PrefabMember` names that node, it hangs under the
  node's parent and no other entity has taken the node. Anything else is added. Moving a node to
  another parent therefore reads as removing it and adding an entity, and a copy of a node is an
  added one.
- A changed component is listed field by field. One that holds handles, or whose shape changed, is
  listed whole.
- The root's transform and name are left out, and so are the transforms the engine computes.
- A prefab placed under an instance is one added entity, with its own record.

**Tests:** in `linked_tests.rs`.

### `revert.rs`

**What it does:** `revert`.

**Decisions:**
- Added entities are despawned, removed nodes made again and changed components restored.
- A node made again is a new entity, last among its parent's children. A handle kept outside the
  instance to the removed one stays dead.
- Restoring repeats a few times, because putting back one component can pull in another that it
  requires and the record does not have.

**Tests:** in `linked_tests.rs`.

### `apply.rs`

**What it does:** `PrefabLibrary::apply_targets` and `apply`.

**Decisions:**
- The instance's own prefab is always a target. A nested prefab is one when every chosen change lies
  inside it, and the base when the base has every changed node. With more than one, a tool asks.
- A change to a node the target holds edits the node. A change to one it takes from elsewhere
  becomes an override.
- Writing into a nested prefab or the base also removes the overrides further out that would hide
  the change. Other prefabs' overrides stay.
- Added entities become nodes, a placed prefab among them stays a link, and they join the instance.
- A handle the target cannot name, such as one out of a nested prefab, is written there as dead and
  stays a change on the instance.
- It works on a copy of the library and reads the world before writing it, so an error changes
  nothing.

**Tests:** in `linked_tests.rs`.

### `compose.rs`

**What it does:** builds a prefab from a live tree with its links kept (`capture_linked`,
`save_variant`).

**Decisions:**
- A link holds the changes made on the placed instance, not a copy of it. Spawning gives the nested
  prefab as it is then, with those changes.

**Tests:** in `linked_tests.rs`.

### `unpack.rs`

**What it does:** `unpack`.

**Decisions:**
- One level makes the prefab's own nodes ordinary, turns its nested prefabs into instances of their
  own, and turns a variant into an instance of its base.
- A prefab placed on the instance after spawning stays an instance unless everything is unpacked.

**Tests:** in `linked_tests.rs`.

### `linked_tests.rs`

**What it does:** tests of variants, nesting and instances through the public API, including 1,500
seeded rounds of random edits followed by revert, apply or save as variant. It is built only for
tests.

### `testing.rs`

**What it does:** what the unit tests share: components in both storages (one that requires
another, one that refers to entities), a world that knows them and a small seeded random source for
the fuzz tests. It is built only for tests.

## CI and Workflows

- `.github/workflows/mid-prefab-test.yml` (manual dispatch): tests for `mid-prefab`, `mid-ecs` with `reflect`, `mid-remote`, `mid-editor` and `mid-editor-ffi`, the C smoke test, valgrind, a wasm32 check and 32-bit x86 tests. Uses `scripts/parse_test_results.py` for the Rust logs and the C log and valgrind parsers in `scripts/mid_ecs_ffi_results.py`.
- `.github/workflows/editor-android.yml` builds the APK that carries the editor's prefab screens.

## Fixes and Problems

### `apply.rs`
- **Applying into the base of a variant could write a handle as dead** although the base had its
  target. What a target can name is now taken from the record of that target (`Reach`).
- **A type that maps its own handles could keep an old position in the record** after applying
  added or removed nodes. The numbers are now redone (`Patch`, `compose::renumber`).
- **Removing the last nested prefab was refused** when an override pointed at a node that was never
  there. A prefab left with nothing to override now drops its overrides.

### `load.rs`
- **A large file took most of a minute to read.** 5,000 nodes took 45 s:
  `DixData::to_structural_hashmap` compares every flattened key with every other. Fixed in
  `mid_storage::mdix::read`.
- **A file with `@IMPORTS` read other files.** An import could name any path on the machine. Such a
  file is now refused, so a prefab that used one no longer loads.

- **The reason a file could not be read began twice with "cannot read the file".** `read_value`
  now passes DixScript's reason on alone.

### `capture.rs`
- **Many things of one name were numbered in quadratic time.** Each search for a free id started
  again at `.001`.

### `spawn.rs`
- A node whose required component had a value that could not be written ended up without that component. Fixed in `mid-ecs` `spawn_described` (see `docs/mid-ecs-reflect.md`).
