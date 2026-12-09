# mid-ecs

Data-oriented Entity Component System using a hybrid Archetype-core /
Sparse-set-shell layout, built on `mid-collections`. Benchmarked directly
against `bevy_ecs` (see [Benchmarks](/benchmarks/)).

**Status:** started — archetype core and sparse shell both underway.

## Copying entities

Entity handles inside components are found from the reflected type (or by a `MapEntities`
override) and pointed at the copies, so a copy acts on itself and not on the original.
`World::clone_entity` copies one entity (no children, no parent unless asked), `clone_entities`
copies a set, and `copy_entities_from` copies into another world, where a handle to something that
was not copied becomes a dead handle. What cannot be copied is left out and listed in the result.
The same operations are available from C (`mid_ecs_world_clone_entity`,
`mid_ecs_world_copy_entities`) and over the wire (`world.clone_entity`).

```rust,no_run
use mid_ecs::{CloneOptions, World};

fn duplicate(world: &mut World, source: mid_ecs::Entity) {
    // Needs the `reflect` feature and a type registry on the world.
    let report = world
        .clone_entity(source, &CloneOptions::new().with_subtree())
        .unwrap();
    let copy = report.copy_of(source).unwrap();
    assert!(report.is_complete() && world.is_alive(copy));
}
```

**Status:** done. Design write-up: `docs/mid-ecs-reflect.md`, "Entity remapping and cloning".

