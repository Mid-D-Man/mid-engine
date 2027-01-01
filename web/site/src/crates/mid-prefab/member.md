# member

`PrefabMember` and `PrefabInstance`: where an entity came from.

## What it does

`PrefabMember` is on every spawned entity and holds the prefab's name and the node's
address. Capturing the entity again keeps its id, even after a rename. `PrefabInstance` is
on the root, records what was spawned and is there only if recording was on. Both are Sparse Shell components, saved with a
scene and never written into a prefab file. `register` makes them visible to inspectors
and cloning.

## Example usage

```rust,no_run
use mid_ecs::{Entity, World};
use mid_prefab::PrefabMember;

fn origin(world: &World, entity: Entity) -> Option<&str> {
    world.get::<PrefabMember>(entity).map(|m| m.prefab.as_str())
}
```

## Status

Done. Design write-up: `docs/mid-prefab.md`, "`member.rs`".
