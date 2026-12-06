# plugin

The protocol inside a `mid_app::App` (feature `app`).

## What it does

`RemotePlugin` serves one client from a system in `PreUpdate`, which keeps running
while the app is paused, so a paused program can be inspected, edited and stepped.
The `Remote` resource says whether the client is still there, how many watches it
holds and the last transport error.

## Example usage

```rust,no_run
use mid_app::App;
use mid_remote::{Remote, RemotePlugin};

let mut app = App::new();
app.add_plugin(RemotePlugin::stdio());
// Run until the client closes standard input. A real program would also
// sleep or wait for vsync here.
app.run_until(|app| !app.world.get_resource::<Remote>().is_some_and(Remote::is_open));
```

## Status

Done. Design write-up: `docs/mid-remote.md`, "`plugin.rs`" and "Pause and step".
