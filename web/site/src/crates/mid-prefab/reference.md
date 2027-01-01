# reference

`PrefabRef`, `Override` and `Change`: how one prefab builds on another.

## What it does

A variant names its base in `Prefab::base`, and a nested prefab is a `Node` with
`Node::prefab`. Both hold only what they change, as overrides of a node's address:
`LeftGun/Barrel` is the `Barrel` inside the prefab placed as `LeftGun`. An override sets
one field, adds, replaces, removes or switches one component, or removes a node. A
reference is a name, or an asset ID and a name; the ID survives renaming.

## Example usage

```rust,no_run
use mid_prefab::{Change, Override, Prefab, PrefabRef};
use mid_reflect::Value;

fn heavy(base: &Prefab) -> Prefab {
    Prefab {
        name: "HeavyTank".into(),
        base: Some(PrefabRef::named(&base.name)),
        overrides: vec![Override::new(
            "LeftGun/Barrel",
            Change::Field {
                component: "mid_ecs::LocalTransform".into(),
                path: "scale.z".into(),
                value: Value::Float(2.0),
            },
        )],
        ..Prefab::default()
    }
}
```

## Status

Done. Design write-up: `docs/mid-prefab.md`, "`reference.rs`".
