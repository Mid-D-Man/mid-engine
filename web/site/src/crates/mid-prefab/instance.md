# instance

`changes`: what differs between a placed prefab and what was spawned.

## What it does

`changes` gives the overrides made on an instance and the entities added under it,
compared with what was spawned and not with the prefab as it is now. It needs recording to
have been on at the spawn (`set_prefab_recording`). The root's transform
and name are the instance's own. `Scope` chooses the whole instance, one entity or one
component for `revert` and `apply`. It takes time in proportion to the instance, so a
tool that shows it every frame keeps the answer.

## Example usage

```rust,no_run
use mid_ecs::{Entity, World};
use mid_prefab::changes;

/// `entity` was spawned while recording was on.
fn describe(world: &World, entity: Entity) {
    let found = changes(world, entity).unwrap();
    println!(
        "{}: {} changed, {} added",
        found.prefab,
        found.overrides.len(),
        found.added.len()
    );
}
```

## Status

Done. Design write-up: `docs/mid-prefab.md`, "`instance.rs`".
