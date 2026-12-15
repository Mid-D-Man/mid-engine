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

## Disabling entities

`World::set_disabled(entity, true)` hides an entity from queries without removing it: the
entity keeps its data, and its children are hidden too (they carry an engine-kept
`InheritedDisabled`). Every query skips what is hidden unless it asks for it, by naming `Disabled`
or by adding the `IncludeDisabled` filter, and the skip is made once per archetype, so a world that
disables nothing is not slower. Reading an entity by its handle still works, and hooks and observers
still fire. Dynamic and JSON queries take `include_disabled`, and C and the wire have
`mid_ecs_world_set_disabled` and `world.set_disabled`.

```rust,no_run
use mid_ecs::{Entity, IncludeDisabled, World};

fn hide_and_count(world: &mut World, boss: Entity) {
    world.set_disabled(boss, true);
    let shown = world.query_data::<Entity>().count();
    let all = world.query_data_filtered::<Entity, IncludeDisabled>().count();
    assert!(all > shown);
    assert!(world.is_disabled(boss));
}
```

**Status:** done. Design write-up: `docs/mid-ecs-disabling.md`. The per-component toggle follows.

## Switching a component off

`World::register_toggleable::<T>()` opts a type in, and `set_component_enabled::<T>(entity, false)`
then makes that one component absent to every query while its value stays: a term that needs it
skips the entity, `Without` matches it, an optional term reads `None`, and reading by handle still
works. A switch off runs the removal hooks and observers, and a switch on runs the add hooks and
observers and stamps the component as added and changed, so a change query sees it. A query that wants
the off rows back adds `IncludeToggled<T>`; dynamic and JSON queries take `include_toggled`. It works
for components in the Archetype Core and in the Sparse Shell. A world that never switches anything
off runs every query as before, and the Core keeps one bit per row only for a column that has an off
row. C has `mid_ecs_world_set_component_enabled`, the wire has `world.set_component_enabled`, and the
editor's inspector has a checkbox.

```rust,no_run
use mid_ecs::{IncludeToggled, World};

struct Shield(u32);

fn switch_off(world: &mut World) {
    world.register_toggleable::<Shield>().unwrap();
    let e = world.spawn();
    world.insert_static(e, Shield(3));

    world.set_component_enabled::<Shield>(e, false).unwrap();
    assert_eq!(world.query_data::<&Shield>().count(), 0);
    assert!(world.get_static::<Shield>(e).is_some());
    let all = world.query_data_filtered::<&Shield, IncludeToggled<Shield>>();
    assert_eq!(all.count(), 1);
}
```

**Status:** done. Design write-up: `docs/mid-ecs-toggle.md`.

