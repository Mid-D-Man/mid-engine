# member

`PrefabMember`: where an entity came from.

## What it does

A Sparse Shell component on every spawned entity, holding the prefab's name and the
node's id. Capturing the entity again keeps the id, even after a rename. It is never
written into a prefab file. `register` makes it visible to inspectors and cloning.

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
