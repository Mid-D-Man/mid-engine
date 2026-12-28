# mid-prefab

## Overview

Prefabs: a subtree of entities kept as data. `Prefab::capture` reads an entity and everything below it, `Prefab::spawn` makes it again, `Prefab::to_mdix` writes the file and `Prefab::from_mdix` reads it. A `PrefabLibrary` held by the world names them, which is what the C API, the remote protocol and the editor use.

**Built (delivery 1):** capture, save, load and spawn of a single tree, from Rust, C, JSON-RPC and the editor.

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
- It is never written into a prefab file.

### `prefab.rs`

**What it does:** the data, its shape checks, and its form as a `mid_reflect::Value`, which JSON, `.mdix` and the remote protocol all carry.

**Decisions:**
- Nodes are addressed by a readable unique id, not by index or path.
- An unknown key is an error, so that a misspelling is not silently ignored.
- `base` and `overrides` are refused as not built, so that a variant file is never read as a plain prefab.
- `format_version` is written from the first delivery, so that a later change of form can be told apart.

**Tests:** in the file.

### `capture.rs`

**What it does:** reads a live subtree into a `Prefab`.

**Decisions:**
- Node ids come from the entity's name (`Gun`, `Gun.001`), or `Node`. A spawned entity keeps the id it has.
- A handle to an entity outside the subtree is written as dead.
- `GlobalTransform` and `GlobalTransformLWC` are listed without a value: the engine computes them, and moving an object then changes one line of the file.
- A component the registry does not know is left out and counted, per node.
- A component registered for one storage and held in the other is not captured.

**Tests:** in the file.

### `spawn.rs`

**What it does:** checks a prefab against the world's registry, then makes its entities.

**Decisions:**
- Everything is checked before anything is made. An error leaves the world as it was.
- A required component the node neither lists nor removes is filled with its default.
- A number written by hand where a handle is expected becomes a dead handle, so that it cannot land on an entity by accident. A string that names no node is an error.
- A type that maps its own handles (`MapEntities`) stores a number in the file, since there is no place to write a node id.

**Tests:** in the file, including a round trip over random trees.

### `library.rs`

**What it does:** `PrefabLibrary`, a world resource of prefabs by name, and the `WorldPrefabs` methods on `World`.

**Decisions:**
- Prefabs are named, not handed out as handles, so that the C API has nothing to free.

**Tests:** in the file.

### `write.rs`

**What it does:** writes the `.mdix` text.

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

**What it does:** `Prefab::from_mdix`.

**Decisions:**
- DixScript is taken with `default-features = false`, so that no network code is built.
- The text is run as any `.mdix` file is. `@IMPORTS` can read local files, so only trusted text may be given to it. The remote protocol therefore never reads `.mdix`.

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

### `spawn.rs`
- A node whose required component had a value that could not be written ended up without that component. Fixed in `mid-ecs` `spawn_described` (see `docs/mid-ecs-reflect.md`).
