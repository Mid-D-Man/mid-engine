# session

`Session` runs protocol messages against a world.

## What it does

`Session::handle(&mut world, message)` runs one message (a request, a
notification or a batch) and returns the reply text, or `None` when none is owed.
`Session::poll(&world)` returns the watch notifications that are due. The session
does no input or output and does not hold the world, so a program decides when the
protocol may touch it. Types are found by name in the world's `TypeRegistry`.

## Example usage

```rust
use mid_ecs::reflect_resource::register_resource;
use mid_ecs::World;
use mid_reflect::{impl_reflect_struct, TypeRegistry};
use mid_remote::Session;

struct Score {
    points: u32,
}
impl_reflect_struct!("game::Score" => Score { points: u32 });

let mut registry = TypeRegistry::new();
register_resource::<Score>(&mut registry).unwrap();
let mut world = World::new();
world.insert_resource(Score { points: 1 });
world.set_type_registry(registry);

let mut session = Session::new();
let reply = session.handle(
    &mut world,
    r#"{"jsonrpc":"2.0","id":1,"method":"world.get_resources","params":{"resource":"game::Score"}}"#,
);
assert_eq!(reply.unwrap(), r#"{"jsonrpc":"2.0","id":1,"result":{"value":{"points":1}}}"#);
```

## Status

Done. Design write-up: `docs/mid-remote.md`, "`session.rs`".
