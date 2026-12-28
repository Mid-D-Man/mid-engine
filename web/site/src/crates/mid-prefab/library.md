# library

`PrefabLibrary`: prefabs by name, held by a world.

## What it does

`use mid_prefab::WorldPrefabs;` adds `prefabs`, `add_prefab`, `capture_prefab`,
`spawn_prefab` and `remove_prefab` to `World`. The C API and the remote protocol use
the same library.

## Example usage

```rust,no_run
use mid_ecs::{Entity, World};
use mid_prefab::WorldPrefabs;

fn stamp(world: &mut World, source: Entity) {
    world.capture_prefab(source, "Crate").unwrap();
    for _ in 0..10 {
        world.spawn_prefab("Crate", None).unwrap();
    }
}
```

## Status

Done. Design write-up: `docs/mid-prefab.md`, "`library.rs`".
