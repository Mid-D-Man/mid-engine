# load

`Prefab::from_mdix`, with the `dixscript` feature.

## What it does

Reads `.mdix` text into a `Prefab`, written by the engine or by hand. Text with
`@IMPORTS`, `@DLM` or `@SECURITY` is refused. DixScript 1.0.0 needs rustc 1.85.

## Example usage

```rust,ignore
let prefab = mid_prefab::Prefab::from_mdix(&std::fs::read_to_string("Gun.prefab.mdix")?)?;
```

## Status

Done. Design write-up: `docs/mid-prefab.md`, "`load.rs`".
