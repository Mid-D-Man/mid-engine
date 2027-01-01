# ffi

The C functions, declared in `ffi-smoke-test/mid_prefab.h`.

## What it does

`mid_prefab_capture`, `spawn`, `node`, `remove`, `count`, `name_at`, `to_mdix`,
`to_json`, `load_mdix` and `load_json` work on a `mid_ecs` world. For variants, nesting
and placed prefabs there are `mid_prefab_capture_with`, `set_recording`, `changes`,
`revert`, `apply_targets`, `apply`, `unpack`, `save_variant`, `stale` and `id`. Call
`mid_prefab_set_recording(world, true)` before spawning what is to be reverted or applied. Prefabs are named,
so there is nothing to free. C cannot register component types, so a prefab made from
C keeps the hierarchy, names and transforms.

## Example usage

```c
char err[256];
uint64_t copy = 0;
mid_prefab_capture(world, tank, "tank", NULL, err, sizeof err);
mid_prefab_spawn(world, "tank", 0, &copy, err, sizeof err);
```

## Status

Done. Design write-up: `docs/mid-prefab.md`, "`ffi.rs`".
