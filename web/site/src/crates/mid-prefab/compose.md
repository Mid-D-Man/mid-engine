# compose

Prefabs made from a live tree with its links kept.

## What it does

`PrefabLibrary::capture_linked` keeps placed prefabs under the entity as nested prefabs,
and makes a variant when the entity is itself an instance. `save_variant` does that for an
instance, adds the variant and makes the instance one of it. `Prefab::capture` copies
everything in.

## Example usage

```rust,no_run
use mid_ecs::{Entity, World};
use mid_prefab::WorldPrefabs;

fn keep(world: &mut World, garage: Entity, tank: Entity) {
    world.capture_prefab_linked(garage, "Garage").unwrap();
    world.save_prefab_variant(tank, "HeavyTank").unwrap();
}
```

## Status

Done. Design write-up: `docs/mid-prefab.md`, "`compose.rs`".
