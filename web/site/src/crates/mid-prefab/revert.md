# revert

`revert`: a placed prefab put back the way it was spawned.

## What it does

Despawns what was added, makes removed nodes again and restores changed components, for
the whole instance, one entity or one component. A node made again is a new entity. The
root's transform and name are left alone.

## Example usage

```rust,no_run
use mid_ecs::{Entity, World};
use mid_prefab::{revert, Scope};

fn undo(world: &mut World, instance: Entity) -> usize {
    revert(world, instance, &Scope::Instance).unwrap()
}
```

## Status

Done. Design write-up: `docs/mid-prefab.md`, "`revert.rs`".
