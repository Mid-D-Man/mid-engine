# unpack

`unpack`: a placed prefab turned back into ordinary entities.

## What it does

`Unpack::OneLevel` makes the prefab's own nodes ordinary, leaves nested prefabs as
instances and turns a variant into an instance of its base. `Unpack::Completely` removes
every link. Nothing else about the entities changes.

## Example usage

```rust,no_run
use mid_ecs::{Entity, World};
use mid_prefab::{unpack, Unpack};

fn release(world: &mut World, instance: Entity) {
    unpack(world, instance, Unpack::Completely).unwrap();
}
```

## Status

Done. Design write-up: `docs/mid-prefab.md`, "`unpack.rs`".
