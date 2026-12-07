# reflect

`Name` through the reflection layer.

## What it does

`register_name(&mut registry)` registers `Name` as a Sparse Shell component called
`mid_name::Name`. Its value is `{"name": "Arm"}`. Building one from a value refuses
the empty string, naming the field `name`, and refuses missing and unknown fields.
Once it is registered, `mid-remote` reads, writes and removes names with its ordinary
component methods, and an inspector can show them. A host registers it itself,
because `mid-ecs` cannot depend on this crate.

## Example usage

```rust
use mid_ecs::reflect::register_core_components;
use mid_name::register_name;
use mid_reflect::TypeRegistry;

let mut registry = TypeRegistry::new();
register_core_components(&mut registry).unwrap();
register_name(&mut registry).unwrap();
```

## Status

Done. Design write-up: `docs/mid-name.md`, "`reflect.rs`".
