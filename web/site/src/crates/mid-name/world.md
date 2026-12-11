# world

`WorldNames`: naming entities and finding them, as methods on `World`.

## What it does

`use mid_name::WorldNames;` adds seven methods to `World`: `spawn_named`, `set_name`,
`name_of`, `remove_name`, `find_by_path`, `find_child_by_path` and `path_of`.
`find_by_path` looks for the first name among the root entities, then follows the
children in order, taking the first match at each level and never backing up.
`path_of` gives the names from the root down, or `None` when the entity or an ancestor
has no name. With twin names the two can disagree, and the tests say exactly when. A
root lookup is one pass over the named entities, and it includes disabled entities, so a
disabled root can still be found by its name and enabled.

## Example usage

```rust
use mid_ecs::World;
use mid_name::{EntityPath, WorldNames};

let mut world = World::new();
let player = world.spawn_named("Player").unwrap();
let arm = world.spawn_named("Arm").unwrap();
world.set_parent(arm, player).unwrap();

let path = EntityPath::parse("Player/Arm").unwrap();
assert_eq!(world.find_by_path(&path), Some(arm));
assert_eq!(world.path_of(arm), Some(path));
```

## Status

Done. Design write-up: `docs/mid-name.md`, "`world.rs`".
