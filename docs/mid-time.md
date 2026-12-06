# mid-time

## Overview

The engine's clock: `Clock` (the time since the previous frame, and a running total) and
`FixedTimestep` (how many fixed simulation steps a frame's time has made ready). No Cargo
dependencies. `mid-app` keeps one of each as resources and drives them (`docs/mid-app.md`).

## Modules

### `lib.rs`

**What it does:** `Instant` and `Duration`, `Clock` and `FixedTimestep`.

| Item | What it does |
|---|---|
| `Clock::tick` | Reads the platform clock and updates `delta` and `elapsed` |
| `Clock::tick_with(delta)` | The same with a delta from the caller, for tests, replay and lockstep |
| `Clock::set_delta(delta)` | Replaces the delta of the tick already made and moves `elapsed` by the difference |
| `FixedTimestep::new(hz, max)`, `accumulate(delta)` | Steps ready, at most `max` per call; the rest is dropped |

**Decisions:**

- **A crate of its own,** not part of `mid-common` (`docs/roadmap.md`, Decision 2): the
  accumulator has real per-tick logic that other crates drive their step rate from.
- **No `wasm-bindgen`, `web-sys` or `web-time`.** `std::time::Instant::now()` panics on
  `wasm32-unknown-unknown`, the one platform split here. One hand-written `extern "C"` import
  (one `f64` out) and one line of JavaScript in the loader cover it, which keeps the crate free of
  dependencies (`docs/bevy-comparison.md`, section 5).
- **`Clock` takes a delta from the caller as well as reading its own,** as
  `mid-net::reliable` takes time from its caller (`docs/mid-net.md`, "Platform Design
  Principles").
- **Nothing here calls `tick`.** The host does: `mid_app::App::update`.
- **`set_delta`** (added 2026-12-04 for stepping a paused app, `docs/mid-app.md`, "`pause.rs`"):
  a stepped frame has to look exactly one step long to the systems in it, and the clock has
  already ticked by then. It does not touch the stored instant, so the next `tick` still measures
  real time from the last one.

**Tests:** three in the file (deterministic accumulation, the steps drained at 60 Hz, the cap).
`set_delta` is covered through `mid-app`'s stepping tests, which check the delta and the elapsed
time systems see.

**Not verified:** the `wasm32` path. It was written against the import rules and has never been
built for that target or run in a JavaScript host.

## CI and Workflows

None of its own. `mid-remote-test.yml` and `mid-ecs-32bit.yml` build it as a dependency of
`mid-app`.

## Fixes and Problems

None recorded.
