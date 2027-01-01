# library

`PrefabLibrary`: prefabs by name, held by a world.

## What it does

`use mid_prefab::WorldPrefabs;` adds `prefabs`, `add_prefab`, `capture_prefab`,
`spawn_prefab`, `remove_prefab` and the operations on a placed prefab to `World`. The C
API and the remote protocol use the same library. Each prefab has an asset ID, so renaming
one breaks no reference. `dependants` lists the prefabs built on one.

Keeping what each instance was spawned from costs time and memory: a 64 node prefab
spawned in about 690 µs with it and 240 µs without on an x86-64 server.
`set_recording(false)` turns it off for a program that never reverts or applies.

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
