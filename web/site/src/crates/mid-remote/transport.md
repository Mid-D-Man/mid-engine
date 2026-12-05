# transport

How messages get in and out.

## What it does

`Transport` is two calls: `try_receive`, which never blocks, and `send`.
`LineTransport` carries one message per line over a reader and a writer, reading on
its own thread; `LineTransport::stdio()` uses standard input and output, and the
program must then print nothing else to standard output. `channel_transport()`
connects a client in the same process. A line may be at most 4 MiB. `LineTransport`
is not built for `wasm32`.

## Example usage

```rust
use mid_ecs::World;
use mid_remote::{channel_transport, Server};

let mut world = World::new();
let (transport, client) = channel_transport();
let mut server = Server::new(transport);

client.send(r#"{"jsonrpc":"2.0","id":1,"method":"world.spawn_entity"}"#);
server.pump(&mut world).unwrap();
assert!(client.try_receive().unwrap().contains("entity"));
```

## Status

Done for lines and channels. TCP and WebSocket are not built. Design write-up:
`docs/mid-remote.md`, "`transport.rs`".
