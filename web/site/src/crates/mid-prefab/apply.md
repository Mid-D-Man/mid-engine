# apply

`PrefabLibrary::apply`: the changes of a placed prefab written into a prefab.

## What it does

`apply_targets` lists where the chosen changes can go: the instance's own prefab, a
prefab nested in it, or the base of a variant. `apply` writes them there, and removes the
overrides further out that would hide them. Only what was changed on this instance is
written. Instances already placed stay as they are. On an error nothing changes.

## Example usage

```rust,no_run
use mid_ecs::{Entity, World};
use mid_prefab::{ApplyTo, Scope, WorldPrefabs};

fn keep(world: &mut World, instance: Entity) {
    let scope = Scope::Instance;
    let targets = world.prefab_apply_targets(instance, &scope).unwrap();
    if targets.contains(&ApplyTo::Own) {
        world.apply_prefab(instance, &scope, &ApplyTo::Own).unwrap();
    }
}
```

## Status

Done. Design write-up: `docs/mid-prefab.md`, "`apply.rs`".
