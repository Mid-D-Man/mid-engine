# library

`PrefabLibrary`: prefabs by name, held by a world.

## What it does

`use mid_prefab::WorldPrefabs;` adds `prefabs`, `add_prefab`, `capture_prefab`,
`spawn_prefab`, `remove_prefab` and the operations on a placed prefab to `World`. The C
API and the remote protocol use the same library. Each prefab has an asset ID, so renaming
one breaks no reference. `dependants` lists the prefabs built on one.

Keeping what each instance was spawned from costs time and memory: a 64 node prefab
spawned in about 690 µs with it and 240 µs without on an x86-64 server. So it is off until
turned on, with `set_prefab_recording(true)`. A tool that reverts or applies turns it on.

## Example usage

```rust,no_run
use mid_ecs::{Entity, World};
use mid_prefab::WorldPrefabs;

fn stamp(world: &mut World, source: Entity) {
    world.capture_prefab(source, "Crate").unwrap();
    // Only an authoring tool needs this.
    world.set_prefab_recording(true);
    for _ in 0..10 {
        world.spawn_prefab("Crate", None).unwrap();
    }
}
```

## Status

Done. Design write-up: `docs/mid-prefab.md`, "`library.rs`".
