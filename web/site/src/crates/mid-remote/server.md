# server

One client, joined to a world.

## What it does

`Server::pump(&mut world)` is for a program with frames: it sends the watch events
that are due, then runs the messages waiting, at most 256 of them, and stops early
after a `world.step` so that later messages see the stepped world. `serve` is the
blocking loop for a program without frames: it reads lines until the input ends.

## Example usage

```rust,no_run
use mid_ecs::World;
use mid_remote::serve;

let mut world = World::new();
serve(&mut world, std::io::stdin().lock(), std::io::stdout().lock()).unwrap();
```

## Status

Done, one client at a time. Design write-up: `docs/mid-remote.md`, "`server.rs`".
