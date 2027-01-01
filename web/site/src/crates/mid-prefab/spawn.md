# spawn

`Prefab::spawn`: data made into entities.

## What it does

Checks the whole prefab against the world's registry first, so an error spawns
nothing. Then makes one entity per node, under a parent if one is given, and points
handles between nodes at the new entities. A required component that a node neither
lists nor removes is added with its default. Every entity gets a `PrefabMember`, and,
while the library is recording, the root a `PrefabInstance` that records what was spawned. `Prefab::flatten` gives the nodes
without spawning them.

## Example usage

```rust,no_run
use mid_ecs::World;
use mid_prefab::Prefab;

fn place(world: &mut World, prefab: &Prefab) {
    let spawned = prefab.spawn(world, None).unwrap();
    let barrel = spawned.entity("Barrel");
    println!("{} {:?}", spawned.root, barrel);
}
```

## Status

Done. Design write-up: `docs/mid-prefab.md`, "`spawn.rs`".
