# prefab

`Prefab`: the data of a subtree.

## What it does

A `Prefab` has a name and a list of `Node`s, the root first and every other node
after its parent. A node has a readable unique `id`, its parent's id, its components
with their values, the ones switched off, and the required components it does without.
A value that holds an entity handle holds a node id instead. A prefab also has an asset
ID, and may have a base and overrides. It converts to and from JSON, and `validate` checks
its shape.

## Example usage

```rust
use mid_prefab::Prefab;

let prefab = Prefab::from_json(
    r#"{"name":"Pair","nodes":[
        {"id":"Root","components":[]},
        {"id":"Child","parent":"Root","components":[]}
    ]}"#,
)
.unwrap();
assert_eq!(prefab.nodes.len(), 2);
```

## Status

Done. Design write-up: `docs/mid-prefab.md`, "`prefab.rs`".
