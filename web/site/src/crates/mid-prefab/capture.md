# capture

`Prefab::capture`: a live subtree read into data.

## What it does

Reads an entity and everything below it. Every registered component is kept. Node ids
come from the entities' names, with `.001` and so on for twins. A handle that points
outside the subtree is written as dead. Components the registry does not know are
left out and counted in `Captured::unregistered`. Placed prefabs are copied in; see
[`compose`](compose.md) to keep them linked. The world is not changed.

## Example usage

```rust,no_run
use mid_ecs::{Entity, World};
use mid_prefab::Prefab;

fn keep(world: &World, turret: Entity) -> String {
    let captured = Prefab::capture(world, turret, "Turret").unwrap();
    captured.prefab.to_mdix()
}
```

## Status

Done. Design write-up: `docs/mid-prefab.md`, "`capture.rs`".
