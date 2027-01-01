# resolve

Variants and nested prefabs worked out into one list of nodes.

## What it does

Spawning takes the base and the nested prefabs from the `PrefabLibrary` and applies the
overrides. What no longer has anything to apply to, because a prefab it builds on has
changed, is skipped, stays in the file, and is listed as `Stale` in `Spawned::stale`. A
prefab cannot contain itself.

## Example usage

```rust,no_run
use mid_ecs::World;
use mid_prefab::WorldPrefabs;

fn place(world: &mut World) {
    let spawned = world.spawn_prefab("HeavyTank", None).unwrap();
    for stale in &spawned.stale {
        println!("{stale}");
    }
}
```

## Status

Done. Design write-up: `docs/mid-prefab.md`, "`resolve.rs`".
