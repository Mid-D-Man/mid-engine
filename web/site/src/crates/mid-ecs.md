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


## Asking whether a table changed

Each table keeps three kinds of stamp next to its per-row change ticks: a `changed` and an `added` tick
per column, and one `structure` tick for the table. A stamp is never older than the newest row it
covers, so "not newer than my last run" proves that no row of that column changed and the table can be
skipped without reading a row. The readers inside `mid-ecs` (`query_changed`, `Added<T>` and `Changed<T>`
in a data query, the run-time query) do that themselves: a pass over a table nothing touched costs a few
hundred instructions instead of a walk over every row. The `structure` tick moves when a row enters or
leaves the table or a toggleable component is switched, which is what a tool that keeps a list of
entities needs, because a despawn changes no row's tick.

A write is stamped when mutable access is handed out, not when a value is assigned, so a mutable query
that writes nothing still marks its table; the per-row ticks stay exact. C has three functions for the
same questions, the wire has `world.changed_tables` (and `world.stats` lists the stamps), and the
editor's refresh redoes the boxes, the rows and the composed transforms only for what a table reports.

```rust,no_run
use mid_ecs::{ChangeTracker, World};

struct Health(u32);

fn redraw_if_needed(world: &mut World, seen: &mut ChangeTracker) {
    if !world.changed_archetypes::<Health>(seen).is_empty() {
        // some table may hold a Health written or inserted since the last look
    }
    if !world.structure_changed_archetypes(seen).is_empty() {
        // a row entered or left a table, or a toggleable component was switched
    }
    seen.update(world);
    world.increment_change_tick();
}
```

**Status:** done. Design write-up: `docs/mid-ecs-table-changes.md`.

## Observers that propagate and replay

An event normally stays at the entity it was triggered at. An event type that writes `impl Propagates`
names a `Relationship` as its route and moves along it: up to the entity each source points at, or down
to every entity that points at the target, nearest first. It can start each step with the flag off, so
an observer has to ask (`on.propagate(true)`) for the event to go on. An observer scoped to an entity
can ask, when it is added, to hear what happens to the entities below it (`descendants`), so an `Add<T>`
on a child reaches the panel that holds it. And an `Add<T>` or `Insert<T>` observer can ask to be run
once for every entity that already has `T` (`yield_existing`), told apart from a live delivery by
`on.is_replay()`. The number of observers is in `world.stats` and in a C function.

```rust,no_run
use mid_ecs::hierarchy::ChildOf;
use mid_ecs::observer::{Add, Direction, ObserverOptions, On, Propagates};
use mid_ecs::World;

struct Health(u32);

// An event with a route: it goes down the hierarchy, one step at a time.
struct Pressed;
impl Propagates for Pressed {
    type Route = ChildOf;
    const DIRECTION: Direction = Direction::Down;
    const AUTO: bool = false;
}

fn on_pressed(mut on: On<Pressed>) {
    on.propagate(true); // ask for the next step
}

fn on_health(on: On<Add<Health>>) {
    if on.is_replay() {
        // the entity had Health before this observer was added
    }
}

fn setup(world: &mut World) {
    world.add_observer(on_pressed);
    // Run once for every entity that already has Health, then for each new one.
    world.add_observer_with(on_health, ObserverOptions::new().yield_existing());
    // An observer on a panel that also hears what happens to its children.
    let panel = world.spawn();
    world.observe_with(panel, on_health, ObserverOptions::new().descendants());
}
```

A despawn is heard from above too, also when a whole subtree goes. An observer on an entity that is itself
despawned hears nothing.

**Status:** done. Design write-up: `docs/mid-ecs-observer-propagation.md`.

## Required components

A type can require others. Adding it also adds what it requires and the entity does not have yet.
Removing stays free in both directions, and a value you give always wins over the default.

```rust,no_run
use mid_ecs::World;

#[derive(Default)]
struct Transform;
struct Health(u32);
struct Enemy;

fn setup(world: &mut World) {
    world.require_static::<Enemy, Transform>().unwrap();
    world
        .require_static_with::<Enemy, Health>(|| Health(100))
        .unwrap();

    let e = world.spawn();
    world.insert_static(e, Enemy);
    assert!(world.has_static::<Transform>(e));
}
```

Register requirements at setup: once entities hold the requiring type, the registration is refused.

**Status:** done. Design write-up: `docs/mid-ecs-required-components.md`.

## Describing and spawning a subtree

`World::describe_subtree` reads an entity and everything below it as values, and
`World::spawn_described` makes such a set again. [`mid-prefab`](mid-prefab.md) is built on
them. Both need the `reflect` feature.

**Status:** done. Design write-up: `docs/mid-ecs-reflect.md`.
