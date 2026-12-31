# mid-prefab

## Overview

Prefabs: a subtree of entities kept as data. `Prefab::capture` reads an entity and everything below it, `Prefab::spawn` makes it again, `Prefab::to_mdix` writes the file and `Prefab::from_mdix` reads it. A `PrefabLibrary` held by the world names them, which is what the C API, the remote protocol and the editor use.

**Built (delivery 1):** capture, save, load and spawn of a single tree, from Rust, C, JSON-RPC and the editor.

**Scenes:** a `Scene` is the same nodes with any number of roots, saved to a file in a project (see "`scene.rs`"). Rust only so far: no C, JSON-RPC or editor use.

**Not built:** nested prefabs and variants (delivery 2), per-instance override records, data assets.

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

| Key | Meaning |
|---|---|
| `format_version` | `1`. May be left out of a hand-written file. A larger number is refused. |
| `name` | What the library calls it. |
| `nodes` | The root first, every other node after its parent, siblings in child order. |
| `id` | Unique in the prefab, readable, without `/`. |
| `parent` | The parent's `id`. Only the root has none. |
| `off` | Components that are switched off. |
| `removed` | Required components the entity does not have, so that spawning does not fill them in. |
| `components` | `{ type, value }`, or `{ type, json }`, or `{ type }` alone for the type's default. |

A value that holds an entity handle points at a node by its `id`.

`<name>.scene.mdix` has the same keys. Any number of nodes may lack a `parent`, an empty scene is
`nodes = []`, and an entity spawned from a prefab lists its `mid_prefab::PrefabMember`.

## Modules

### `lib.rs`

**What it does:** the crate's public names.

**Decisions:**
- A separate crate, so that `mid-ecs` does not depend on a file format or on DixScript.
- Reading `.mdix` is behind the `dixscript` feature. Writing needs no feature.
- The crate builds as a Rust library, a shared library and a static library.

### `member.rs`

**What it does:** `PrefabMember { prefab, node }`, a Sparse Shell component on every spawned entity.

**Decisions:**
- It records which prefab an instance came from, which per-instance overrides will need.
- Capturing a spawned entity keeps its node id even after a rename, so references to it survive.
- It is never written into a prefab file. A scene keeps it: it is how a level remembers what its
  things were spawned from.

### `prefab.rs`

**What it does:** the data, its shape checks, and its form as a `mid_reflect::Value`, which JSON, `.mdix` and the remote protocol all carry.

**Decisions:**
- Nodes are addressed by a readable unique id, not by index or path.
- An unknown key is an error, so that a misspelling is not silently ignored.
- `base` and `overrides` are refused as not built, so that a variant file is never read as a plain prefab.
- `format_version` is written from the first delivery, so that a later change of form can be told apart.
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

**Tests:** in the file.

### `spawn.rs`

**What it does:** checks nodes against the world's registry, then makes their entities (`make_nodes`, for a prefab and a scene). `Prefab::spawn` then marks them.

**Decisions:**
- Everything is checked before anything is made. An error leaves the world as it was.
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
- Instances of prefabs are stored flattened, with their mark. Storing a reference and the changes is
  nested-prefab work.
- `save` writes through `mid_storage::write_atomic`; both file functions refuse a path that does not
  end in `.scene.mdix` and return `mid_storage::StorageError`, which keeps the path of an I/O error.

**Limits:**
- Loading 5,000 nodes of three components took 1.2 s in a release build on an x86-64 server, almost
  all of it DixScript; 1,000 took 0.15 s. Not measured on a phone, which will be slower. Spawn and
  capture of 20,000 bare nodes took under 20 ms each.
- A handle to an entity outside the scene is written as dead, without a report.

**Tests:** in the file.

### `library.rs`

**What it does:** `PrefabLibrary`, a world resource of prefabs by name, and the `WorldPrefabs` methods on `World`.

**Decisions:**
- Prefabs are named, not handed out as handles, so that the C API has nothing to free.

**Tests:** in the file.

### `write.rs`

**What it does:** writes the `.mdix` text of a prefab or a scene (`document`). The header and the string quoting are `mid_storage::mdix`'s.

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
- A world with no type registry is given one with the engine's components, `Name` and `PrefabMember`. A registry that a Rust host installed is used as it is.
- C cannot register types, so components registered only from C are counted as left out.
- Entities are the same `uint64_t` numbers as in `mid_ecs.h`, and the status codes are its `MID_ECS_*` values.

**Tests:** `ffi-smoke-test/test.c`, run against the shared and the static library and under valgrind.

### `testing.rs`

**What it does:** what the unit tests share: components in both storages (one that requires
another, one that refers to entities), a world that knows them and a small seeded random source for
the fuzz tests. It is built only for tests.

## CI and Workflows

- `.github/workflows/mid-prefab-test.yml` (manual dispatch): tests for `mid-prefab`, `mid-ecs` with `reflect`, `mid-remote`, `mid-editor` and `mid-editor-ffi`, the C smoke test, valgrind, a wasm32 check and 32-bit x86 tests. Uses `scripts/parse_test_results.py` for the Rust logs and the C log and valgrind parsers in `scripts/mid_ecs_ffi_results.py`.
- `.github/workflows/editor-android.yml` builds the APK that carries the editor's prefab screens.

## Fixes and Problems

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
