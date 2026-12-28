# mid-prefab

Prefabs: a subtree of entities kept as data. Capture an entity and everything below
it, save it as a `.prefab.mdix` file, load it, and spawn as many copies as you like.
Built on `mid-ecs`, with a C API, JSON-RPC methods in `mid-remote` and screens in
the editor.

**Modules:**

- [`prefab`](mid-prefab/prefab.md): `Prefab`, `Node`, `PrefabError`
- [`capture`](mid-prefab/capture.md): a live subtree read into data
- [`spawn`](mid-prefab/spawn.md): data made into entities
- [`library`](mid-prefab/library.md): `PrefabLibrary`, prefabs by name in a world
- [`write`](mid-prefab/write.md): the `.mdix` text
- [`load`](mid-prefab/load.md): reading `.mdix`
- [`member`](mid-prefab/member.md): `PrefabMember`, where an entity came from
- [`ffi`](mid-prefab/ffi.md): the C functions

**Status:** single trees work. Nested prefabs and variants are not built. Built and
tested in the sandbox; no CI run yet. Full write-up: `docs/mid-prefab.md`.
