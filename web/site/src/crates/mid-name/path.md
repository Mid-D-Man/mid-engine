# path

`EntityPath`: a list of names that leads to an entity.

## What it does

`EntityPath::parse("Player/Arm")` reads the text form, with names joined by `/`.
`EntityPath::from_segments(["Player", "Arm"])` reads the list form, which is the only
way to write a name that contains `/`. Both refuse an empty path and an empty
segment; the text form therefore refuses a leading `/`, a trailing `/` and `//`.
`segments()` gives the names back, and `has_text_form()` says whether the text form
can say this path.

## Example usage

```rust
use mid_name::EntityPath;

let path = EntityPath::parse("Player/Arm").unwrap();
assert_eq!(path.segments(), ["Player", "Arm"]);
assert_eq!(path, EntityPath::from_segments(["Player", "Arm"]).unwrap());
assert!(EntityPath::parse("Player//Arm").is_err());
```

## Status

Done. Design write-up: `docs/mid-name.md`, "`path.rs`".
