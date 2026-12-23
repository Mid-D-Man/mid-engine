# mid-ecs observer propagation

## Overview

Four additions to the observers of `docs/mid-ecs-events.md`, which together are gap 12 of
`docs/research-ecs-comparison.md` (flecs has observer propagation and `yield_existing`). An event that
climbed `ChildOf` already existed (`Event::PROPAGATE`, `On::original_target`, `on.propagate(false)`); the
research document's claim that `mid-ecs` had no event propagation was stale and is corrected in this change.
What is new:

- **`yield_existing`.** An observer of `Add<T>` or `Insert<T>` can ask, when it is added, to be run once for
  every entity that already has `T`. The observer tells that replay from a live delivery with
  `on.is_replay()`.
- **Other routes.** An event type names a `Relationship` as its route with a second trait, `Propagates`,
  and goes up it (to the entity the source points at) or down it (to every entity that points at the
  target). `ChildOf` stays the route of an event with only `PROPAGATE` set.
- **Opt-in propagation.** A `Propagates` event can start each step with the flag off, so each observer that
  wants the event to move on has to say `on.propagate(true)`.
- **Lifecycle events that climb.** An observer scoped to an entity can ask to hear what happens to the
  entities below it, following `ChildOf` or any other relationship (`ObserverOptions::descendants`,
  `descendants_via`). It applies to every event that does not propagate by itself, so `Add<T>` and the
  other lifecycle events, and a custom event, can be heard from above.

The observer count is also in `World::stats`, in the C stats functions and in `world.stats`.

Source: `crates/mid-ecs/src/observer/route.rs` (`Propagates`, `Direction`, the three delivery loops),
`observer/options.rs` (`ObserverOptions`, the replay), `observer.rs` (the registry and `deliver`, changed),
`commands.rs`, `stats.rs`, `ffi.rs` (`ffi-smoke-test/mid_ecs.h`, `test.c`) and
`crates/mid-remote/src/methods/stats.rs`.

## Decisions

All of these were chosen by the maintainer, asked rather than assumed: five rounds of questions on
2026-12-20, and the last one on 2026-12-22, after the first delivery listed it as not built.

- **All four pieces in one package:** `yield_existing`, other routes, opt-in propagation, and lifecycle
  events that climb.
- **`yield_existing` replays what a default query sees:** an entity that is disabled (or has a disabled
  ancestor) and a component that is switched off are left out. It is asked for with a flag when the observer
  is added, through a second method that takes options (`add_observer_with`, `observe_with`);
  `add_observer` and `observe` are unchanged.
- **The route is chosen through a second trait, with a `Relationship`.** Routes go up and down: down means
  an event at a parent reaches every descendant, read from the `RelationshipTarget` collection.
- **Lifecycle events climb per observer.** An observer scoped to a parent says, with an option, that it
  also wants what happens to its descendants. It follows any `Relationship`, `ChildOf` by default
  (`ObserverOptions::descendants()` and `descendants_via::<R>()`).
- **A replay is told apart from a live delivery by `on.is_replay()`.**
- **One direction per event type** (`const DIRECTION` on `Propagates`).
- **What a despawn says climbs too** (choice 17).
- **Down delivery is nearest first** (breadth first), and `on.propagate(false)` prunes only the subtree
  below that entity; its siblings still hear the event.
- **A replay goes in storage order:** archetype by archetype and row by row for the Archetype Core, then
  the Sparse Shell, with no sort. An observer scoped to an entity that asked for `yield_existing` and
  `descendants` is replayed for that entity and for every descendant that already holds `T`.
- **The surfaces are the Rust API, an observer count in `world.stats`, and the C stats functions.**
  Nothing else outside Rust (observers are not on the C or wire surface, decided with hooks).
- **A blanket impl, `impl<T: Propagates> Event for T`.** Rust cannot see from `E: Event` whether `E` has a
  route, so the route is found through this impl: an event with a route writes only
  `impl Propagates for X { type Route = ...; }` and gets `Event` from it (writing `impl Event for X` as
  well is a conflicting implementation, E0119). Plain events and events with only `PROPAGATE = true` are
  written as before. This was checked in a scratch two-crate project before it was chosen.

### Choices made while building, not asked

These were mine. Each is cheap to reverse; say if one should go the other way.

1. **`Propagates` has defaults for `DIRECTION` (`Up`) and `AUTO` (`true`), and none for `Route`.**
   Associated type defaults are unstable on Rust 1.75, so a default route cannot be written.
   `ChildOf` is written out (`type Route = ChildOf;`).
2. **`Event` got a hidden method, `fn propagation() -> Propagation`,** with a default that is the
   hierarchy going up (what `PROPAGATE` alone means). The blanket impl overrides it. `Propagation` and
   `Route` are `pub` and `#[doc(hidden)]` because they appear in a public trait's signature; they are not
   API.
3. **The flag is reset at the start of every step to `AUTO`,** not once at the start of the trigger. With
   `AUTO = true` this is what it already was. With `AUTO = false` it means that every step has to ask
   again, so an observer that says `propagate(true)` at the first entity does not carry the event through
   the rest of the route.
4. **A downward walk keeps a visited set,** and an upward one keeps Brent's check. The upward route is a
   single chain (every entity has at most one target), so the check needs no memory; the downward one is
   a breadth-first walk over a tree that can also contain a loop, so each entity is queued once.
5. **A downward walk skips an entity that is dead when its turn comes,** and with it what is below it (an
   observer despawned it, or one of the entities above it). The children of an entity are read after the
   observers of its step and their commands have run, the same order as upward propagation uses.
6. **The flag is read per entity on the way down:** off at an entity means that entity's descendants are
   not queued, and the rest of the walk goes on. This is the "prune below only" of the decision, and for an
   upward walk it ends the climb, as before.
7. **An event without a target runs once whatever its route and direction,** as an event that climbed
   already did.
8. **The observers of a trigger are fixed when it starts,** for a walk in either direction and for a
   climb of an observer that asked: one added during the walk does not hear the rest of it, one removed
   during it is skipped from then on. (Read from the code; no test adds or removes an observer in the
   middle of a walk.)
9. **`descendants` panics when the observer is global, or when the event propagates by itself.** A global
   observer already hears every event; an event with a route already reaches the entities along it, and
   both together would deliver it twice. Registration panics as it does for a wrong number of `On`
   parameters, and nothing is added.
10. **`yield_existing` panics for an observer that is not of `Add<T>` or `Insert<T>`.** For `Discard`,
    `Remove`, `Despawn` and every custom event there is nothing that "already exists". Nothing is added.
11. **A replay is queued like a trigger.** Added with `&mut World` it runs before the method returns.
    Added from inside an observer (`Commands::add_observer_with`) it runs when the commands are applied,
    after that observer has finished and in the queue of the triggers that were already waiting. Which
    entities it covers is decided when it starts, not when the observer is added.
12. **A replay is delivered to the entity, with `original_target` the entity that holds the component and
    `target` the entity the observer is scoped to** (the holder itself for a global observer). So the
    observer scoped to a parent reads the same two values in a replay as in a live climb.
13. **A replay of a scoped observer with `descendants` goes in storage order, not in tree order.** The
    holders are listed in storage order and then filtered to the entity and what is below it.
14. **A replay survives what its own deliveries do:** an entity despawned by an earlier delivery is skipped,
    and an observer that removes itself (or is removed) stops its replay.
15. **An observer that asked for `descendants` is heard once per entity.** The event is delivered at its own
    entity first, as always (so an observer scoped to that entity hears it there). Then each route that
    some observer asked for is followed up from that entity, one route after another in the order its
    first observer was added, nearest ancestor first, and at each ancestor the observers of that route
    scoped to it run in the order they were added. `On::target` is the ancestor, `On::original_target`
    the entity the event was triggered at.
16. **A world in which nobody asked pays almost nothing for the climb.** The registry keeps the routes
    observers asked for, each with how many asked (`climbing`). While the list is empty a delivery skips
    the climb and a despawn notes nothing. A scoped observer whose entity was despawned stays in the count
    until something is triggered at that entity and drops it (the existing rule for scoped observers).
17. **What a despawn says climbs through what was noted before it.** `Discard<T>`, `Remove<T>` and
    `Despawn<T>` are delivered after the entity is gone (`docs/mid-ecs-events.md`), with its `ChildOf`. So,
    while an observer has asked, `World::despawn` notes where each asked-for route leads from the entity
    before removing anything, and a climb that comes to a dead entity follows the note. A subtree that goes
    together is climbed through to the first living entity above it, and each entity of it says so once.
    The notes are dropped when no trigger is running and no hook commands are being applied, and when a
    delivery panics. An observer scoped to an entity that was despawned does not hear its own despawn, or
    that of what was below it (the existing rule: a dead scope drops the observer), also when the whole
    subtree goes at once.
18. **The observer count is `observers` in `world.stats`, after `shell`,** and the C function is
    `mid_ecs_world_observer_count`, which returns 0 for a null world like the other counts.
19. **`add_observer_with` is not on `App`.** `App::add_observer` is unchanged; `app.world_mut()` reaches the
    new method.

## API

```rust
// An event with a route (the route is the only thing to write):
struct Pressed;
impl Propagates for Pressed {
    type Route = ChildOf;            // any Relationship
    const DIRECTION: Direction = Direction::Down; // default Up
    const AUTO: bool = false;        // default true: observers ask for each step
}

// Observers, with options:
world.add_observer_with(system, ObserverOptions::new().yield_existing());
world.observe_with(panel, system, ObserverOptions::new().descendants());
world.observe_with(group, system, ObserverOptions::new().descendants_via::<Follows>());
commands.add_observer_with(system, options);
commands.entity(e).observe_with(system, options);

// Inside an observer:
fn on_add(on: On<Add<Health>>) {
    if on.is_replay() { /* an entity that was there already */ }
}

// Statistics:
world.stats().observers            // usize
mid_ecs_world_observer_count(world) // C, 0 on NULL
// JSON-RPC: world.stats -> { "tick", "entities", "archetypes", "shell", "observers", "resources" }
```

## Modules

### Routes: `observer/route.rs`

**What it does:** `Propagates` and `Direction`; the blanket `impl<T: Propagates> Event for T`; the hidden
`Route` (a relationship as three things delivery needs: a key, "the entity this one points at", "the
entities that point at this one") and `Propagation` (direction, the starting flag, the route); and the
three loops that `World::deliver` calls.

- `deliver_up`: at the target, then the next entity of the route, until the flag is off, the route ends,
  or Brent's check finds a loop.
- `deliver_down`: at the target, then every entity that points at it, breadth first, each entity once.
- `deliver_to_ancestors`: for an event that does not propagate, the climb of the observers that asked
  (choice 15). `remember_ancestry` takes the notes that let it pass entities that were despawned
  (choice 17).

**Decisions:** choices 3 to 8 and 15 to 17 above. The loops use the same helpers, `step_to` (set the target
and the starting flag for a step) and `flag_is_on`, so the flag is handled in one place.

### Options and replay: `observer/options.rs`

**What it does:** `ObserverOptions` (`new`, `yield_existing`, `descendants`, `descendants_via`, a manual
`Debug`), the validation that panics for an option the observer cannot honour (`check`), the two methods
`World::add_observer_with` and `observe_with`, and the replay (`queue_replay`, `replay`, `replay_one`).

**Decisions:** choices 9 to 14. `replay_one` fills the same slot a live delivery fills, with `replay: true`,
and calls `run_observers` for the one observer, so a replayed delivery runs the system exactly as a live one
does (commands applied after it, resources, queries).

### `observer.rs` (changed)

`Lifecycle` (the table that stands for each lifecycle event) gained two function pointers, one that lists
the visible holders of `T` (the Core's query, then the Shell's) and one that replays them. `Event` gained
the hidden `propagation()`; `On` gained `is_replay`; `Delivery` gained `replay`; `ObserverEntry` gained the
route that was asked for; `ObserverRegistry` gained `climbing` and `gone` (the notes of choice 17), and
`forget_gone_if_idle` drops the notes. `register_observer` takes the options and validates them before
anything is added. `deliver` now picks the loop from `E::PROPAGATE` and the event's `Propagation`; the old
propagation loop is `deliver_up`.

### `world.rs` (changed)

`despawn` calls `remember_ancestry` (in `observer/route.rs`) before the removal hooks fire, and
`forget_gone_if_idle` after the hook commands are applied; `flush_hook_commands` calls it too, for a
despawn that happens among the hooks of another operation.

### `commands.rs`, `stats.rs`, `ffi.rs`, `crates/mid-remote` (changed)

`Commands::add_observer_with` and `EntityCommands::observe_with`; `WorldStats::observers`;
`mid_ecs_world_observer_count` (declared in `ffi-smoke-test/mid_ecs.h`, one check in `test.c`); the
`observers` key of the `world.stats` result (`docs/mid-remote.md`).

## Cost

Instructions per operation, counted with Callgrind on a release build (the repository profile) in the
sandbox, 10,000 operations per run with the setup subtracted; origin/main (4610af2) against this change. They
are instruction counts, not times, and the sandbox is one machine.

| Operation | before | after | change |
|---|---|---|---|
| `trigger`, one global observer | 1,420.1 | 1,425.1 | +5.0 (+0.35%) |
| `trigger_targets`, one global and one scoped observer | 2,147.1 | 2,152.1 | +5.0 (+0.23%) |
| `PROPAGATE` event, four steps up, one global observer | 4,422.1 | 4,462.1 | +40.0 (+0.90%) |
| spawn + `insert_static` with an `Add<T>` observer | 2,820.5 | 2,825.4 | +5.0 (+0.18%) |

So an event that does not use any of this pays about five instructions per trigger (the check that nobody
asked to climb and the choice of loop), and a climb by the `PROPAGATE` flag pays ten more per step. I take
that to be the call through the route's function pointers; I did not check.

New operations (no "before"):

| Operation | instructions |
|---|---|
| `Propagates` event (route `ChildOf`, up), same chain and observer as the `PROPAGATE` row | 4,574.1 per trigger |
| trigger at the leaf of a four-deep chain, one observer scoped to the root that did not ask | 908.1 per trigger |
| the same, with the observer scoped to the root having asked for `descendants` | 3,444.1 per trigger (+2,536.0 for three ancestor steps and the observer run) |
| event that goes down a tree of 21 entities (1 + 4 + 16), one global observer | 35,643 per trigger, 1,697 per delivery |
| `yield_existing` over 10,000 holders of `T`, one global observer | 1,068.7 per entity |

The `Propagates` row is 112 instructions above the flag-only row for the same chain; the two should walk
the same route, and I did not find why. A world in which no observer asked for `descendants` skips the climb
altogether (`climbing` is empty); when some observer asked for an event, each trigger of it allocates the
list of routes and one list of observers per route. While a despawn is being delivered there is also one
map entry per despawned entity and asked-for route. Memory: an observer entry grows by an `Option<Route>` (a `TypeId` and two function
pointers, about 32 bytes), the lifecycle table by two function pointers per event, and a delivery by a
`bool`. Nothing was timed; the optimisation pass is deferred until the ECS is done.

Despawns, same method, origin/main (897b167) against the follow-up of choice 17: 10,000 children of one
parent, each with one component, despawned one at a time.

| Instructions per despawn | before | after | change |
|---|---|---|---|
| no observer (the hooks of `ChildOf` only) | 1,345.6 | 1,350.6 | +5.0 (+0.37%) |
| a global `Despawn<T>` observer, nobody asked to climb | 3,393.5 | 3,401.5 | +8.0 (+0.24%) |
| one observer on the parent that asked for `descendants` | 3,542.5 (not heard) | 5,124.6 (heard) | +1,582.1 |

A despawn walks the list of asked-for routes, not the observers, so its cost does not grow with the number
of observers. A world without any hook pays nothing: `despawn` does not get as far as either call.

## Tests

In `crates/mid-ecs/src/observer/route.rs` (40) and `observer/options.rs` (24), plus one in `stats.rs` and one in
`ffi.rs`. The `observer.rs` tests from before (90 of them, `docs/mid-ecs-events.md`) all still pass.

| Group | Tests |
|---|---|
| Up along a route | the route is climbed and the hierarchy is not; `ChildOf` as the route behaves as `PROPAGATE`; `PROPAGATE` alone means up `ChildOf`; a `Propagates` impl gives the flag and the route; `propagate(false)` ends it; an event that asks for each step moves only as far as it is asked (three counts, and a step that is not reached cannot ask); a loop in the route ends the climb; no target runs once |
| Down along a route | nearest first; started in the middle stays below its start; `propagate(false)` skips only what is below that entity; stopping at the start ends it there; asking for each step; a loop delivers each entity once; a wide and deep walk delivers each once; an entity despawned before its turn (before it was queued and after) is skipped with what is below it; an observer that despawns its own entity ends the walk below it; a scoped observer hears a downward event at its own entity only |
| Observers that hear below | asked and heard; not asked and not heard; once per observer, nearest ancestor first, globals once; a custom event; `descendants_via` another route; two routes in the order they were asked; a loop in the route ends the climb; every lifecycle event of a live descendant climbs (Add, Insert, Discard, Remove; a Shell overwrite; toggling off and on) |
| What a despawn says | heard from above together with a removal; through several entities that went with it; a whole subtree, once for each entity; not by an observer on an entity that went too; asked for inside an observer, and among the hooks of an insert; every asked-for route; the notes dropped when nothing is delivered and after a panic; only asked-for routes noted, and a route kept while anyone asks for it |
| Refused options | an option the observer cannot honour panics and adds nothing; removing an observer that asked takes it off the count, and so does a dead scope once it is triggered at |
| `yield_existing` | not asked, not replayed; default options equal `add_observer`; Core storage order with `is_replay`; Shell; Insert; what a query leaves out (disabled, switched off, dead, and a disabled Shell holder); nothing to replay; a scoped observer replayed for its own entity only; with `descendants` the subtree in storage order; without it nothing below; another route; a loop in the route; the replay is done before the method returns; an observer added from inside an observer is replayed after that one; one that removes itself stops its replay; an earlier delivery that despawns a later holder; removed before its queued replay runs; the `Commands` methods carry the options; refused options |
| Surfaces | the count in `stats`; `mid_ecs_world_observer_count` (Rust test and one C check); `world.stats` in `mid-remote` |
| Model fuzz | four, against models written again from the rules: random `Follows` graphs, four kinds of event (up/down, automatic/asked), random stop and go sets, 60 seeds each way; random forests of `ChildOf` and `Follows` with random scoped observers that asked or did not (80 seeds), compared on who hears what, in which order, with which `target` and `original_target`; random worlds with random disabled, switched-off and nested entities and a random scope (150 seeds), compared on the replay set and order; random `ChildOf` forests with random despawns, one at a time or several asked for by one observer (400 seeds), compared on who hears which entity's `Despawn<T>` |

Doctests: three new (the module examples of `route.rs` and `options.rs`, and the `Propagates` example).

## Not built yet

- **The `Discard` and `Remove` of a link itself, heard from above.** Detaching or reparenting a child takes
  its `ChildOf` off before those events are delivered, so there is no route left, and an observer above does
  not hear them. A global observer does.
- **`App::add_observer_with`.** `app.world_mut().add_observer_with(..)` does it.
- **Several routes, or both directions, for one event type** (decided: one each).
- **`yield_existing` for the other events, and for hidden matches** (decided and refused with a panic).
- **`descendants` on an event that propagates by itself** (refused with a panic).
- **Observers from C or over the wire** (decided with hooks).
- **A timing run** on real hardware, and the cost of the route lists' allocation per climb.

## Verification status

Run in the sandbox (Linux x86_64, rustc 1.97) on 2026-12-22, on origin/main 4414fe9 plus this change. The
"before" column is the same tree without it (the figures of `docs/mid-ecs-table-changes.md`, "Tests"; the
commits since touch `mid-ui` only).

| | before | after |
|---|---|---|
| `mid-ecs` lib tests, default features | 1,491 | 1,548 (31 in `observer::route`, 24 in `observer::options`, 1 in `stats`, 1 in `ffi`) |
| `mid-ecs` lib tests, `--features reflect` | 1,647 | 1,704 |
| `mid-ecs` lib tests, `--all-features` | 1,652 | 1,709 |
| `mid-ecs` doctests (default / `reflect`) | 43 / 46 | 46 / 49 |
| `mid-remote` lib tests, no features / `app` | 166 / 175 | 166 / 175 (one test changed) |
| `mid-name` unit and `tests/lookup.rs` | 37 and 34 | 37 and 34 |
| `mid-editor` unit tests | 143 | 143 (with `mid-editor-ffi` and `mid-paint-cpu`: all pass) |
| `mid-app` unit and doc tests | 62 and 2 | 62 and 2 |
| C smoke test (checks, 0 failed) | 400 (reflect) / 358 (no reflect) | 401 / 359, shared and static, valgrind clean |

- **Mutation testing.** 64 hand-made mutants (55 of `route.rs`, `options.rs` and `observer.rs`; 8 more of the
  lifecycle holders, stats, C, `Commands` and registration glue; 1 of `mid-remote`). 59 caught, five of them by a hang (a
  loop that no longer ends, killed by a 20 second limit). One was first missed (a downward walk that does
  not skip a dead entity: the test only despawned before the entity was queued); the test was changed to
  cover both orders and the mutant is caught now. Five survive, each equivalent:
  - the downward walk does not clear its list of children before reading the next entity's (the visited
    set drops every one already seen);
  - the skip when nobody asked to climb removed (a climb with nobody asking does nothing; the skip only
    saves cost, which the table above shows);
  - the starting flag of a delivery always on (every step sets it before an observer can read it, and
    an event that does not propagate has no reader);
  - the check, in the replay, that the observer is still there, removed; and the same check in the replay of
    one entity, removed. Each is covered by the other and by `run_observers`, which skips an observer that
    is not there; removing one alone changes nothing.
  The mutants and the equivalent ones are in the scratch scripts of the session, not in the repository.
- **rustfmt** is clean on the two new files, and on the changed lines of the others (the hunk counts of
  `observer.rs`, `commands.rs`, `stats.rs` and both `mid-remote` files are 0 as on main; `ffi.rs` has the
  same 67 as main).
- **Clippy** reports nothing in the lines this change wrote (checked by line against the diff). The
  findings in the new test modules were fixed.
- **`cargo check --all-targets`** passes for the 13 crates that depend on `mid-ecs`. The workspace check
  still fails where it failed on main: `mid-log` lib tests, four `mid-math` benches and `mid-trace`; none
  depends on `mid-ecs`.
- **`mid docs lint`** is run on the new and changed documents; see "Fixes and Problems".
- **Not verified:** no CI run (the workflow below is new and was only parsed and its shell blocks checked with
  `bash -n`); `wasm32`, i686, macOS, Windows, Android; Miri; Rust 1.75 for the new code was checked by
  reading, not by a compiler (`mid-ecs` itself needs 1.80); no timing; the other manual workflows
  (`mid-disable`, `mid-toggle`, `mid-table-changes`) were not dispatched.

**The follow-up of choice 17**, the same sandbox, on origin/main 897b167:

| | before | after |
|---|---|---|
| `mid-ecs` lib tests (default / `reflect` / all features) | 1,548 / 1,704 / 1,709 | 1,557 / 1,713 / 1,718 |
| `mid-ecs` doctests, `mid-remote`, `mid-name`, `mid-editor`, `mid-app` | as above | unchanged, all pass |

- **Mutation testing:** 18 more mutants. 17 caught; the one that survives notes the ancestry after the
  removal hooks instead of before them, which is equivalent because a hook only queues its changes.
- **rustfmt** adds no hunk to any file it touched (`world.rs` has the same 4 as on main), and **clippy**
  reports nothing in the changed lines.
- **Not verified:** no CI run, the same platforms as above, and the C smoke test was not run again (no C
  surface changed).

## CI and Workflows

`.github/workflows/mid-observer-propagation-test.yml`: manual dispatch only, a copy of
`mid-table-changes-test.yml` with its names changed. It tests `mid-ecs` (default and `reflect`),
`mid-remote` (with and without `app`), `mid-name` and `mid-editor` with the crates that depend on it,
compiles and runs the C smoke test against the shared and static libraries (with and without `reflect`)
and under valgrind, and tests on i686. Every check runs; the last step fails the run if one failed.
`rustfmt` and clippy are reported only. Results go to the job summary and an artifact. It has not been run.

## Fixes and Problems

- **A limit found by a test written to look.** A probe for "does a despawn climb" showed that it did not.
  The first delivery documented it; the follow-up built it (choice 17).
- **Two faults in the first version of the follow-up, found by reading it again.** The notes were only
  dropped by a delivery or a hook flush, so a despawn that caused neither left them in the map for good;
  and a despawn walked every observer to find the routes, which grows with the number of observers. Both
  are fixed, the first with a test.
- **Found, older than this work, fixed right after:** if a command queued by a component hook panicked
  (a lifecycle observer is run by one) and the panic was caught, `hooks.flushing` stayed set, so no
  lifecycle observer ran again in that world. See `docs/mid-ecs.md`, "Component hooks".
- **A wrong expectation of mine.** I expected an observer scoped to a despawned entity to be dropped at once;
  it is dropped when something is next triggered at that entity (the rule that was already there), so the
  test now pins that, for the count of climbers as well.
- **Insert does not fire when `insert_static` finds the value already there** (existing behaviour); the
  test for `Insert<T>` replay uses a second entity and a Shell overwrite instead.
- **A weak test, found by a mutant** (see "Verification status"), and two tests of mine that did not test
  what their names said (self-removal during a replay, removal before a queued replay), rewritten.
- **A stale claim in the research document.** `docs/research-ecs-comparison.md` said `mid-ecs` had no event
  propagation; propagation up `ChildOf` existed (`docs/mid-ecs-events.md`). The paragraph in "Hooks,
  observers and events" and row 12 of "Gaps, ranked" are corrected; the row for `blaze-ecs` in the survey
  table is about another engine and is not touched.
- **A design snag, asked.** Rust cannot see `E: Propagates` from `E: Event`, so an event with a route would
  have needed two impls with a hidden constant; the blanket impl was chosen after the question.
- **`mid docs lint`** passes for the two new source files (their NOTICE headers point at existing sections
  of this document) and for the documents. For the files this change only edited it reports three problems
  of a class that was there before: `mid-remote`'s `methods/stats.rs` and `tests/components.rs` have no
  heading in the `mid-remote` docs, and `tests/components.rs` has no NOTICE header. Not touched here.
- **Unexplained:** the 112 instructions between the flag-only and the `Propagates` climb in "Cost".
