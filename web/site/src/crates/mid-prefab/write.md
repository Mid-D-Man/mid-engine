# write

`Prefab::to_mdix`: the `.mdix` text.

## What it does

Writes the same text for the same prefab, so that a change to one value changes one
line. A value that DixScript cannot hold as data is written as JSON text under
`json`. Needs no feature and no DixScript.

## Example usage

```rust,no_run
use mid_prefab::Prefab;

fn save(prefab: &Prefab) -> std::io::Result<()> {
    std::fs::write(format!("{}.prefab.mdix", prefab.name), prefab.to_mdix())
}
```

## Status

Done. Design write-up: `docs/mid-prefab.md`, "`write.rs`".
