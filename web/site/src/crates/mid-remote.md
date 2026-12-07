# mid-remote

A JSON-RPC 2.0 protocol for looking into and changing a running `mid-ecs` world
from outside: list, read, write and query components and resources by name,
watch them, and pause or step the program. Messages are one per line over
standard input and output, a channel in the same process, or any transport a
program supplies. Built on `mid-reflect`, with no `serde` and no async runtime.

**Modules:**

- [`session`](mid-remote/session.md): `Session`, text in and text out
- [methods](mid-remote/methods.md): what can be asked
- [watches](mid-remote/watch.md): change notifications
- [`transport`](mid-remote/transport.md): `Transport`, `LineTransport`, `channel_transport`
- [`server`](mid-remote/server.md): `Server`, `serve`
- [`plugin`](mid-remote/plugin.md): `RemotePlugin`, for a `mid_app::App` (feature `app`)
- [`ffi`](mid-remote/ffi.md): the C functions

**Try it:** `cargo run -p mid-remote --features app --example headless`, then type one
JSON-RPC message per line.

**Status:** built over standard input and output and in-process channels. An entity can
be a number or a path (see [mid-name](mid-name.md)). No network transport, no
authentication. Full write-up: `docs/mid-remote.md`.
