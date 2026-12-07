# name

`Name`: the text an entity is called, as a component.

## What it does

`Name` holds a non-empty string and a 64-bit FNV-1a hash of it, so a lookup compares
one number before it compares text. `Name::new` refuses the empty string with
`NameError::Empty`; `set` replaces the text and the hash together. It is a Sparse
Shell component, so naming or renaming an entity does not move it to another
archetype. Read it with `World::get` and walk it with `World::query`. Two entities
may have the same name, and so may two siblings.

## Example usage

```rust
use mid_name::Name;

let mut name = Name::new("Arm").unwrap();
assert_eq!(name.as_str(), "Arm");
assert!(Name::new("").is_err());

name.set("Leg").unwrap();
assert_eq!(name, Name::new("Leg").unwrap());
```

## Status

Done. Design write-up: `docs/mid-name.md`, "`name.rs`".
