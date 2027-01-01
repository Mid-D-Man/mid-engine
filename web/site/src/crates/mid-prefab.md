# mid-prefab

Prefabs: a subtree of entities kept as data. Capture an entity and everything below
it, save it as a `.prefab.mdix` file, load it, and spawn as many copies as you like.
A prefab can be a variant of another or have others nested in it, and a placed copy
can be reverted, applied back, saved as a variant or unpacked.
Built on `mid-ecs`, with a C API, JSON-RPC methods in `mid-remote` and screens in
the editor.

**Modules:**

- [`prefab`](mid-prefab/prefab.md): `Prefab`, `Node`, `PrefabError`
- [`capture`](mid-prefab/capture.md): a live subtree read into data
- [`spawn`](mid-prefab/spawn.md): data made into entities
- [`library`](mid-prefab/library.md): `PrefabLibrary`, prefabs by name in a world
- [`write`](mid-prefab/write.md): the `.mdix` text
- [`load`](mid-prefab/load.md): reading `.mdix`
- [`member`](mid-prefab/member.md): `PrefabMember` and `PrefabInstance`, where an entity came from
- [`reference`](mid-prefab/reference.md): variants, nesting and overrides
- [`resolve`](mid-prefab/resolve.md): them worked out, and what no longer applies
- [`instance`](mid-prefab/instance.md): what a placed copy changed
- [`revert`](mid-prefab/revert.md): putting it back
- [`apply`](mid-prefab/apply.md): writing it into a prefab
- [`compose`](mid-prefab/compose.md): keeping links, and saving variants
- [`unpack`](mid-prefab/unpack.md): ordinary entities again
- [`ffi`](mid-prefab/ffi.md): the C functions

**Status:** single trees, variants and nested prefabs work. Data assets are not built.
Built and tested in the sandbox; no CI run yet. Full write-up: `docs/mid-prefab.md`.
