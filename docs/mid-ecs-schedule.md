# mid-ecs: schedule (design part)

This is a separate part of the `mid-ecs` documentation (see "Large crates:
splitting by part" in `docs/DOCUMENTATION_AND_COMMENTING_GUIDELINES.md`). The
main file is `docs/mid-ecs.md`. **Status: phase 1 is built** (labels, sets, the
config builder, run conditions, the graph, a single-threaded executor, `Schedules`
and the `World` methods). Phase 2 (`Send`, deferred-work flags, the parallel
executor) is built too and documented in `docs/mid-ecs-schedule-parallel.md`.
Phase 3 (`mid-app`) is built and documented in `docs/mid-app.md`; it also added a
small piece to `mid-ecs`, described under "Phase 3 additions in `mid-ecs`" below.
Phase 4 (messages, states and observers) is built and documented in
`docs/mid-ecs-events.md`. The sections down to
"Test plan for phase 1" are the design as agreed; where the code differs, the
text says "As built". The per-file sections after the test plan describe what is
actually in `crates/mid-ecs/src/schedule/`.

## Overview

Systems exist (`System`, `IntoSystem`, `SystemParam`, `Commands`, access sets)
and nothing runs them in an order. `mid-app` runs a fixed list of
`Box<dyn FnMut(&mut World)>` in five hard-wired stages, and says in its own header
that it is waiting for the ECS system-parameter convention, which now exists. The
gap-list item is *the schedule*: declare systems, say what must run before what,
say when a system should be skipped, and have something run them correctly.
`bevy_ecs`'s version of this is about 16,000 lines including tests and features
this engine does not need; this part describes the smaller thing that covers what
a game or a server loop actually uses.

It is also the keystone for three other open items, which is why it comes next:

- nothing yet calls `System::check_change_tick` for you (the tick-wraparound work
  made that the owner's job);
- the removal log is never trimmed (it needs a frame owner that knows the oldest
  `last_run` of every reader);
- events and observers need a per-frame update to run somewhere.

## What already exists (verified against the code)

| piece | where | what a scheduler can build on |
|---|---|---|
| `System` | `system.rs` | `name`, `initialize`, `access() -> &FilteredAccessSet`, `is_exclusive`, `unsafe run_unchecked(WorldCell, this_run)`, `apply_deferred`, `check_change_tick`, and `run` (initialize, run at the world's tick, advance it, apply deferred) |
| `IntoSystem` | `system.rs` | for a `System`, for a function of system parameters, and for `FnMut(&mut World)` (so `mid-app`'s existing closures become exclusive systems unchanged) |
| conflict test | `access.rs` | `FilteredAccessSet` / `Access::get_conflicts` and `is_compatible`; the conflicts carry component and resource *names*, enough for an ambiguity report |
| deferred work | `system_param.rs`, `commands.rs` | `Commands` buffer per system, applied by `apply_deferred` |
| ticks | `world.rs`, `tick.rs` | `System::run` advances the tick once per system run; `World::check_change_ticks` runs itself; a system's own last run is the owner's to clamp |
| resources | `resource.rs` | a `Schedules` collection can live as a resource |

What does **not** exist: any notion of order between systems, labels or sets, a
way to say "skip this system", a `Send` bound on `System` (`System: 'static`
only), and a return value from a system (`SystemParamFunction::run` returns
`()`), which run conditions need.

## Where it lives

**The graph and the executor go in `mid-ecs`; the app loop goes in `mid-app`.**
This is `bevy`'s split (`bevy_ecs::schedule`, `bevy_app::{App, Plugin}`), and it
follows from what the code needs: building a schedule reads each system's access
set and runs systems through `run_unchecked` on a `WorldCell`, both internal to
`mid-ecs`, and it must be testable without a loop. The roadmap's Decision 1
describes `mid-app` as "the schedule-runner"; read that as the *loop driver and
plugin assembly*: `mid-app` keeps the fixed stages (`PreUpdate`, `Update`, `Net`,
`Physics`, `PostUpdate`) and the `Plugin` trait, and its stages become labels of
real schedules instead of `Vec<Box<dyn FnMut>>`.

## The shape

```rust
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Update;                       // a schedule label: any such type is one
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Phase { Input, Simulate }       // a system set: any such type is one

let mut schedule = Schedule::new(Update);
schedule
    .configure_sets((Phase::Input, Phase::Simulate).chain())
    .add_systems((
        read_input.in_set(Phase::Input),
        (move_units, apply_damage).chain().in_set(Phase::Simulate),
        trim_log.after(Phase::Simulate).run_if(resource_changed::<Log>),
    ));
world.add_schedule(schedule);
world.run_schedule(Update);          // build on first run, then execute
```

- **Labels and sets without a derive macro.** `mid-ecs` has no proc-macro crate.
  `ScheduleLabel` is blanket-implemented for every
  `Debug + Clone + Eq + Hash + 'static` type, compared through a small
  dyn-equality shim (a boxed value plus a `TypeId`), so a unit struct or an enum
  with the usual `#[derive]` is a label. **As built, `SystemSet` is not
  blanket-implemented**: it is the same bounds with an empty opt-in impl
  (`impl SystemSet for Phase {}`), because a blanket impl makes a tuple of two
  enums a set as well as a tuple of sets, and `(Phase::Input, Phase::Simulate).chain()`
  becomes ambiguous (see "Fixes and Problems"). A system function can be named as a
  set (`after(move_units)`), identified by the function item's type: the set of "the
  system made from that function".
- **Configuration is a builder over a tuple.** `IntoScheduleConfigs` is
  implemented for systems, sets, and tuples of them (by macro, up to a fixed
  arity, as the parameter tuples are), producing a `ScheduleConfigs<T>` with
  `.before(x)`, `.after(x)`, `.in_set(s)`, `.chain()`, `.run_if(cond)`,
  `.ambiguous_with(x)`. A config applies to everything in its tuple, as in bevy.
- **A schedule is built lazily, once, and rebuilt when changed.** Two graphs, as
  in bevy: the *hierarchy* (system in set, set in set; must be acyclic) and the
  *dependency* graph (`before`/`after`, `chain`). Ordering a set before another
  expands to every member of one before every member of the other.
- **Build produces one flat order.** A topological sort of the systems with ties
  broken by insertion order, so a schedule runs the same way every time. The result
  is the system list in that order, plus the set-membership and condition tables
  the executor needs.

## Run conditions (needs one change to `System`)

A condition is a system that returns `bool` and takes only read-only parameters:
`run_if(resource_changed::<Gauge>)` passes a function `fn(Res<Gauge>) -> bool`.
That needs `SystemParamFunction` to carry an output type
(`fn run(...) -> Self::Out`; the existing impls become `Out = ()`), which touches
the macro-generated impls in `system.rs` and nothing else, and a `Condition`
trait (`IntoCondition`, a `ConditionSystem`) alongside `System`. In exchange the
whole `common_conditions` library comes for free and reads like bevy's:
`resource_exists`, `resource_changed`, `resource_added`, `not`, `and`, `or`
(and `on_message` once events exist).

Semantics: a condition runs just before its system, on the same thread, through the
same `this_run` / last-run machinery as a system (so `resource_changed` inside a
condition measures "since this condition last ran"); a system whose condition is
false is skipped and its last run does **not** advance, so what it missed
accumulates and it sees all of it next time it runs. A condition on a *set* is
evaluated once per run and gates every member.

As built, there is no `ConditionSystem` type. `Condition` is its own trait, and
`FunctionSystem` implements it when the function returns `bool` (and `System` when
it returns `()`), so a function condition is the same struct a system is. Reading
only is enforced when the condition is initialized, by checking that the
combined access writes nothing (`Access::is_read_only`); a `Commands` parameter
passes that check, and what it queues is never applied.

## Execution, phase 1: single-threaded

One executor runs the flat order on the calling thread:

```text
for each system in order:
    evaluate set conditions (once per set per run) and the system's conditions
    if any is false: skip
    else: this_run = world.change_tick(); world.increment_change_tick();
          run (exclusive or not); apply its deferred work immediately
after the loop: system.check_change_tick(world.change_tick()) for every system
```

As built, the condition rules in that sketch are: every set above a system answers
(each set once per run, the first time any of its members is reached, and none is
skipped because another said no); then, only if all of them said yes, the
system's own conditions answer, all of them (none is skipped because another said
no). A system a set has turned away does not consult its own conditions, so what
they would have seen is still there when the set lets it back in. bevy evaluates a
system's own conditions even then; this is deliberate and the one place the
executor reads differently.

- **Deferred work is applied right after each system**, not at bevy's sync points.
  This is the simplest correct policy, and it is *stronger* than bevy's: a later
  system sees the earlier one's commands whether or not they were ordered, where
  bevy only promises it after a sync point. Nothing that is right under bevy's rule
  is wrong under this one. Phase 2 (parallel) needs real sync points; see below.
- **Tick wraparound closes here.** Every run sweeps `check_change_tick` over every
  system and condition: one comparison each, once per schedule run.
- **Removal-log trimming** needs the oldest last run of all readers, which only the
  owner of the systems can compute: the schedule exposes
  `Schedule::oldest_last_run()` and `mid-app`'s main loop passes it to
  `World::trim_removals`. A `ChangeTracker` held outside the schedule is that
  holder's to include.

## Ambiguity and errors

- **Build errors** (a `ScheduleBuildError`, returned by `try_run` / `build`, and a
  panic with names from `run`): a dependency cycle (every cycle, with system and
  set names), a hierarchy cycle (a set containing itself), and ordering a set
  against one of its own members (which can never be satisfied). As built the
  last is the general case "both sides of an ordering contain the same system"
  (`OverlappingOrder`), which also covers a thing ordered against itself and two
  sets that overlap.
- **Ambiguity detection**: two systems *conflict* if their access sets are
  incompatible (an exclusive system conflicts with everything) and neither
  reaches the other in the dependency graph, directly or transitively. A
  schedule has a setting, `Ignore` (the default), `Warn` or `Error`, and an
  `ambiguities()` query that returns the pairs and the component and resource names
  that clash (`AccessConflicts::names()` already provides them). `ambiguous_with`
  silences a pair. This matters for phase 1 less than for phase 2, because a
  single-threaded schedule is deterministic regardless; it is what makes parallel
  execution safe to reason about, so the query exists from the start. As built,
  `Warn` prints each pair to standard error with `eprintln!` (there is no logging
  dependency), `Error` makes the build fail with `ScheduleBuildError::Ambiguities`,
  and an exclusive system conflicts with every system that touches *anything*
  (a system with no parameters at all conflicts with nothing, since there is
  nothing for the order to matter to).
- A panic inside a system propagates (there is no fallible-system error handler;
  that is a separate gap). The schedule being run is taken out of `Schedules` for the
  duration, so the run holds a guard that puts it back during unwinding rather than
  losing it.

## World integration

`Schedules` is a resource (a map from label to `Schedule`). `World` gets
`add_schedule`, `run_schedule(label)`, `schedule_scope(label, |world, schedule| ..)`
(the take-out and put-back that `run_schedule` is built on, exposed because
`mid-app`'s `Main` schedule needs to run others from inside itself), and `init_schedule`
for adding systems without owning the `Schedule`. A `Main` schedule that runs
labelled schedules in order is `mid-app`'s, not `mid-ecs`'s.

## Phases

1. **Phase 1, single-threaded schedule** (build now): labels and sets, the config
   builder, run conditions (with the `SystemParamFunction` change), graph build with
   cycle and ordering errors, ambiguity query, the single-threaded executor,
   `Schedules`, the `World` methods, the tick sweep. New module `schedule/`:
   `label.rs`, `config.rs`, `condition.rs`, `graph.rs`, `executor.rs`, `mod.rs`.
   Estimate: 3,000 lines with tests, two working sessions. No FFI surface yet.
2. **Phase 2, parallel executor** (built; see `docs/mid-ecs-schedule-parallel.md`,
   where the sync points differ from this sketch: they are found when a system
   needs one, not inserted into the graph). Needs: `Send` on `System` (see decision 5),
   sync points inserted automatically between a system with deferred work and
   anything ordered after it, a per-system tick assigned by the executor before
   the parallel section (the world's tick is a plain `u32`, so systems cannot
   advance it from inside), and a conflict-aware scheduler over `rayon` (already a
   dependency off wasm32, used by `par_iter`; the wasm32 path would run the
   schedule on one thread, as `par_iter` runs its batches serially there). The
   ambiguity query is the correctness argument for it.
3. **Phase 3, `mid-app` on top** (built; see `docs/mid-app.md`). `App`, `Plugin`,
   `Main`, the fixed stages as labels, the loop with `mid-time`'s fixed timestep,
   the trim call. Separate crate, small. As built, the trim call is
   `World::trim_removals_for_schedules`, not `trim_removals` fed with
   `Schedule::oldest_last_run`: that counts every system, so one that runs rarely
   would hold the log back for good (see "Phase 3 additions in `mid-ecs`").
4. **Phase 4, events/messages and observers** (the rest of gap-list item 6) and
   states. Both need a schedule to run their update. Built (see `docs/mid-ecs-events.md`): messages
   (4a), states (4b) and observers (4c).

## Decisions, with the recommendation taken

1. **Where:** graph and executor in `mid-ecs`, loop and plugins in `mid-app`
   (above). Alternative: everything in `mid-app`. Rejected: it would have to reach
   `mid-ecs` internals, and could not be tested without a loop.
2. **Labels and sets without a derive macro.** Alternative: a proc-macro
   crate. Rejected: a new crate and a build-time cost for something a trait with
   provided methods does. **As built:** `ScheduleLabel` is a blanket impl as
   agreed; `SystemSet` is an opt-in empty impl instead, because the blanket impl
   cannot coexist with tuples of sets in the config builder (E0283, found while
   building; see "Fixes and Problems"). The cost is one line per set type.
3. **Conditions are bool-returning systems with read-only parameters**, which needs
   `SystemParamFunction` to have an output type. Alternative: conditions as closures
   over `&World`. Rejected: they cannot take `Res<T>` or a `Query`, so
   `resource_changed` and every condition like it would need a bespoke form.
4. **Phase 1 applies deferred work after every system.** Alternative: bevy's sync
   points from the start. Deferred: they matter only once systems run in parallel,
   and doing them first adds a graph pass with nothing to test it against.
5. **`System: Send` arrives with phase 2**, not before. Today a system may hold
   something non-`Send`, and phase 1 runs on one thread. Adding the bound is a
   breaking change for any such system, so it is made once, with the executor that
   needs it, and with a compile-fail test. **As built** it reaches further than
   the system type: the parameters' state and items must be `Send` too (a `Res<T>`
   needs `T: Sync`), and labels, sets and queued commands with it.
6. **Ambiguity detection defaults to `Ignore`**, with the query always available.
   Alternative: warn by default. Rejected: a single-threaded schedule is
   deterministic, and the engine has no logging dependency in `mid-ecs` to warn
   through.
7. **Out of scope, named so it is not forgotten:** states (`bevy_state`'s role),
   stepping and debug tooling, schedule build passes (plugin hooks into the build),
   removing systems from a built schedule, fallible systems and an error handler,
   a C surface (C cannot register a Rust system; a later decision is whether C can
   run a *named* schedule).

## Risks

- The `SystemParamFunction` change is mechanical but touches every arity of the
  macro-generated impls; mutation testing of the existing system tests is the check.
- Set ordering expands to a product of edges, quadratic in the worst case
  (two large sets ordered against each other); at engine scale (hundreds of
  systems) this is fine, and bevy does the same expansion before reducing.
- Condition ticks: evaluating a condition advances the world tick like a system
  run, which makes the wraparound clock tick faster (already true per system; see
  "Tick wraparound" in `docs/mid-ecs.md`).

## Test plan for phase 1, and what it found

Done as planned. Property tests against a brute-force oracle (`graph.rs`):
random acyclic orderings checked for every declared `before`/`after`, for the
exact order (the lexicographically smallest topological order, computed the slow
way), for determinism and for reachability against a Floyd-Warshall closure; one
random back edge injected per case and the reported cycles compared with the
oracle's strongly connected components; random sets with random orderings,
checked for the expected overlap errors, cycles, expanded edges, each set's
systems and each system's sets; random hierarchies checked for cycles; graphs
wider than a machine word for the reachability matrix; and a chain, a hierarchy
and a cycle of twenty thousand nodes to show nothing recurses. End-to-end tests
cover the rest (see "tests.rs" below).

Results, rustc 1.91 in the sandbox:

| | before | after |
|---|---|---|
| `mid-ecs` lib tests | 742 | 924 (181 in `schedule`, 1 in `access`) |
| with `--features scratch-arena` | 747 | 929 |
| doctests | 19 | 26 (four examples, three `compile_fail`) |

The three `compile_fail` doctests (a set passed to `add_systems`, a system passed
to `configure_sets`, a non-set passed to `in_set`) were each checked in a scratch
example to fail with E0277 for that reason, with a passing control.

Mutation testing, about a hundred mutants over `graph.rs`, `mod.rs`,
`executor.rs`, `config.rs`, `condition.rs`, `label.rs`, `Access::is_read_only` and
`FunctionSystem`: every mutant is caught except four that change nothing anyone
can observe. Two in `graph.rs` (removing the "advance the second index" step in
`intersect`, which sorted unique input makes redundant, and removing the dedup of
child and parent lists in the hierarchy, which the later per-set dedup makes
redundant) and two in `mod.rs` (skipping the "already built" early return in
`prepare`, and the filter that keeps only sets that carry conditions): the last
two change how much work a run does, not what it does. They were left in. What
the first pass missed, and tests were added for:

- the reachability matrix only ever had bits below 32 of a word checked (`graph.rs`);
- the tick sweep after a run reaching system conditions and set conditions that
  were never evaluated that run, which needs a system turned away by its set and
  a set with no members;
- `AndCondition`/`OrCondition::check_change_tick` reporting a clamp when only the
  half that was skipped was out of range;
- `Access::is_read_only` for each whole-world flag on its own.

Not run here: the C smoke test and valgrind on the schedule tests are part of the
verification of the delivery, not of this section; real CI on the newest stable
rustc, Miri, and wasm32 are not run.

## Implementation, phase 1

Source: `crates/mid-ecs/src/schedule/`. The module is public as
`mid_ecs::schedule`. Each file below starts with a notice pointing at its section
here.

### label.rs

`ScheduleLabel` (blanket, see above) and `SystemSet` (opt-in) both reduce to a
boxed value that can be cloned, compared and hashed without its type: an
`Interned` over a private `DynValue` trait, where equality needs the same
`TypeId` on both sides and the hash includes it. `LabelKey` and `SetKey` wrap
that. A `LabelKey` is itself a `ScheduleLabel` and `label_key()` on it returns
a clone, so passing a stored key where a label is expected does not nest one key
in another.

A `SetKey` is a user set, "the system made from this function" (the `TypeId` and
name of `S::System`), or an anonymous set the builder made (a number unique within
one schedule). `IntoSystemSet<Marker>` is what `before`, `after` and
`ambiguous_with` take: a `SystemSet` value, or anything that is `IntoSystem`.
A function item does not implement `SystemSet`, so it matches only the second
impl and the call is not ambiguous.

The two key methods are named `label_key` and `set_key`, not both `intern`, because
a type that is both a label (everything is) and a set would otherwise have two
methods of one name in scope and every call would be ambiguous.

### config.rs

`ScheduleConfigs<T>` is a tree: a leaf (`ScheduleSystem` for systems, `SetKey`
for sets) or a group, each with the settings given to it (`in_set`, `before`,
`after`, `ambiguous_with`, conditions) and, for a group, whether it is chained.
`IntoScheduleConfigs<T, Marker>` converts a `ScheduleConfigs`, a set, a system,
or a tuple of up to twelve of them, and carries the same methods so they can be
called on anything that converts. The markers are distinct types (`IsConfigs`,
`IsUserSet`, `(IsSystemTypeSet, M)`, `(IsTuple, (M0, ...))`) so no two impls
overlap.

`flatten` reduces the tree to leaves with everything their groups said about them
(`in_sets`, `before`, `after` and `ambiguous_with` are inherited outside in), the
chain orderings as pairs of leaf-index lists (every leaf of the first before every
leaf of the second; a member with no leaves is skipped so it cannot break a
chain), and the anonymous sets. A condition on a leaf stays on the leaf. A
condition on a group makes one anonymous set that carries it, and every leaf of
the group lists that set in `in_sets`, which is what makes the condition run once
per run for the whole group. The counter that numbers anonymous sets belongs to
the schedule.

### condition.rs

See "Run conditions" above for the rules. `Condition` mirrors `System`
(`initialize`, `access`, `run_unchecked`, `check_change_tick`, `run`) with one
difference: `oldest_last_run(now)` instead of a single last run, because a
combined condition holds two. `run` initializes if needed, evaluates at the
world's tick, and advances it by one, as `System::run` does.

`not`, `and` and `or` build `NotCondition`, `AndCondition` and `OrCondition`.
`and` and `or` short-circuit, so the second half's last run does not advance when
it is skipped and what it missed accumulates, as for a skipped system; both
halves' access is merged into one set at initialization, and
`check_change_tick` clamps both halves without short-circuiting.
`common_conditions` has `resource_exists`, `resource_added`, `resource_changed`
and the two `resource_exists_and_*` forms that are `false` instead of panicking
when the resource is missing, plus re-exports of `not`, `and` and `or`.

### graph.rs

Pure algorithms over indices and names, so the whole file is tested against brute
force without a single system. `build` takes the set membership list and the
ordering list and returns the run order, each set's systems, each system's
sets, and the system-to-system edges, or the first group of errors that applies:

1. the hierarchy is checked for cycles (Tarjan, iterative, so a chain of twenty
   thousand sets does not overflow the stack) and each set's systems are
   collected children first;
2. every ordering is expanded to the product of its two sides' systems; if the
   two sides share a system the ordering is `OverlappingOrder` and none of the
   orderings is expanded;
3. Kahn's algorithm with a min-heap on the system number, so the lowest-numbered
   ready system always goes first (this is what makes the order identical on every
   build, and it equals the lexicographically smallest topological order, which
   is what the oracle test checks);
4. if systems are left over, every strongly connected component is reported with
   the orderings, as asked for, that join its members.

`Built::reachability` (which system must run before which, transitively) is a
bit matrix computed on request, because it costs a bit per pair of systems and
only the ambiguity query uses it.

### executor.rs

One function, `Schedule::execute`, as in "Execution, phase 1" above. The per-run
set results are a vector reused between runs.

With timing on (`Schedule::set_timing`) the clock is read around each
`System::run`, which already covers the system and what it deferred; see
"timing.rs" below.

### mod.rs

`Schedule` holds the declared graph (systems with their conditions, sets with
theirs, membership, orderings, silenced pairs) and, once built, the graph result
and for each system the sets above it that carry conditions. Anything that adds
to the schedule discards the build; `prepare` initializes every system and
condition (idempotent, so a rebuild keeps their state: a system's `Local` and
last run survive) and runs the graph build; `build` adds the ambiguity setting on
top. `ambiguities` is a pairwise check over the order's reachability and
`get_conflicts`, with `ambiguous_with` pairs expanded to system pairs and
normalized so the order of the pair does not matter.

`Schedules` is the resource. A schedule being run is taken out of it and its
label recorded as running, so running or replacing it from inside itself is a
`ScheduleRunError::Running` (or a panic from `add_schedule` and
`init_schedule`) rather than a use of a schedule that is not there. `ScopeGuard`
owns the world borrow and the schedule for the closure's duration and puts the
schedule back in `Drop`, so it is back after a panic too.

Gap 2 added a `timing: TimingData` to each `SystemNode` and a `timing: bool` to
`Schedule` (false). Both are read only by `timing.rs` and the two executors.

### tests.rs

End to end: order (by insertion, `chain`, `before`/`after` against functions and
sets, nesting, determinism), sets, errors, conditions (skip, accumulation of
missed changes, once per run, all asked, a set turning a system away), ticks (one
per system run, none for a skip, one per condition, the sweep), deferred work,
exclusive systems and nested schedules, state kept across rebuilds, labels and the
world methods, panic safety, ambiguity (including `ambiguous_with` and the
levels), and a few hundred systems in phases.

### tests_removals.rs

The removal-reader flag and what is built on it (see "Phase 3 additions in
`mid-ecs`"). The flag on a system, an exclusive system and a condition, through
`not`, `and`, `or` and a boxed condition, in either position; a hand-written
system and condition that say nothing take the safe default; the schedule's
`oldest_removal_reader` (empty, not set up yet, readers and non-readers, a reader
skipped by its own condition, a condition that reads on a system, on a set and
nested); the world's trim (no schedules, no readers, a reader that has not run
since the removals, a reader that runs less often than another, a schedule that
reads nothing and never runs again, called from inside a running schedule); sixty
seeds of random removals, re-insertions, runs of two readers and trims, checking
that both readers see every removal exactly once and the log ends empty; and
two hundred frames of trimming that keep the log at length zero.

### timing.rs

Gap 2 of `docs/research-ecs-comparison.md` (built 2026-12-02): how long each system
takes. The maintainer's choices, asked: the clock is `mid-time`, and collection is a
runtime toggle on the schedule, off by default. The world half of gap 2 is
`World::stats()` (`docs/mid-ecs.md`, "`stats.rs`: world statistics (gap 2)").

**API**, all on `Schedule`: `set_timing(bool)` (returns `&mut Self`),
`timing_enabled()`, `system_timings()` and `reset_timings()`. A `SystemTiming` has
`index` (the order added), `rank` (the order run; `None` until the schedule is built
and again after anything is added, until it runs), `name` (`System::name`), `runs`,
`last`, `total` and `max`, and `mean()` (total over runs, zero with no runs; done in
`u128` nanoseconds, so a huge run count cannot overflow). `system_timings` returns
the systems in the order they were added; sort on `rank` for the run order. Under
the multi-threaded executor `rank` is the order systems are *considered* in, not
the order they finish.

**What is measured, the same on both executors:** the system's own run plus the
application of whatever it deferred through `Commands`. Not counted: the
conditions that gated it, and waiting for a lock or a thread. A system that a
condition turned away has no run recorded, and neither has one that panicked. The
time of deferred work goes to the system that queued it. That is natural on the
single-threaded executor (`System::run` applies it) and is put back on the
multi-threaded one, which applies it later at a sync point, so the two report the
same thing.

**Where it lives.** Four numbers and a count in `TimingData` on each
`SystemNode`, updated once per run by whichever executor ran the system.
`reset_timings` clears them; turning timing off keeps them and turning it on adds
to them; nothing else clears them.

**Single-threaded** (`executor.rs`): `timing.then(Instant::now)` before the run,
`record(started.elapsed())` after. A panic unwinds past the record.
**Multi-threaded** (`parallel.rs`, "Timing" in `docs/mid-ecs-schedule-parallel.md`):
the body is timed in the task (and in `run_exclusive`), each system's
`apply_deferred` in `apply_pending`; both are added into `Run::durations` under the
lock the run already holds and moved into the records after the run, with nothing
running, so there are no atomics. With timing off `durations` is empty and nothing
reads the clock.

**The clock.** `mid_time::Instant`: `std::time::Instant` natively, and on `wasm32`
a read of the host import `env.mid_time_now_ms`, because `std::time::Instant::now()`
panics on `wasm32-unknown-unknown`. `mid-ecs` now depends on `mid-time` (a path
dependency with no target gate: `mid-time` does the platform split). **Consequence:**
the call is compiled in whether or not timing is on, so a wasm32 build that links
the schedule needs the host to provide that import. `mid-app` (and through it
`mid-editor`) already depend on `mid-time`, and the wasm editor module already
imports `env.mid_time_now_ms` and has its host supply it (`docs/mid-paint-cpu.md`,
"The wasm editor module needs a clock from its host"); the other crates that
depend on `mid-ecs` (the headless server, the benches) have no wasm32 target that I
found. A standalone wasm32 build of the `mid-ecs` cdylib would gain the import. The
wasm32 dependency graph gains only `mid-time`, which has no dependencies of its own
(`cargo tree --target wasm32-unknown-unknown -p mid-ecs`: no `rayon`, the existing
gate is intact). **Not verified by compiling for wasm32:** the sandbox has no
wasm32 target and cannot download one (the download is blocked), so the existing CI
step (`cargo check -p mid-ecs --target wasm32-unknown-unknown`, with and without
`reflect`) is the first real check; I read both platform implementations of `now`
and `elapsed`, and `parallel.rs` is non-wasm only.

**Measured** (sandbox, rustc 1.97, callgrind Ir, `bench` profile, a schedule of 32
no-op systems run repeatedly; the cost is the difference between two run counts, so
the build and the start-up cancel; base is `cfe52ca`):

| executor | base | timing off | timing on |
|---|---|---|---|
| single-threaded, Ir per system run | 94.38 | 99.50 (+5.12) | 239.50 (+145.12) |
| multi-threaded, Ir per system run, two repetitions | 8,394 / 8,384 | 8,474 / 8,424 | 8,614 / 8,637 |

Reading it: with timing off the single-threaded executor pays about 5 Ir per system
run, and the branch is not where it goes. By function the extra is in slice indexing
and iteration over the systems (about 1 Ir per system run each), because `SystemNode`
grew by the 56-byte record. Writing the loop branch-first gave identical Ir, so it
was reverted. A system with any work of its own dwarfs 5 Ir. If it ever matters, the
records can move to a `Vec<TimingData>` beside `systems`. With timing on, the cost
is two clock reads and a record, about 145 Ir. The multi-threaded numbers are
dominated by the pool; the timing-off difference (40 to 80 Ir per system run) is
within the spread between the two repetitions, so it is not separable from noise,
and the timing-on difference is about 220 to 250.

### tests_timing.rs

Twenty tests, each run for every executor (single-threaded and, off wasm, the
multi-threaded one on a two-thread pool): off by default and records nothing;
`set_timing` returns the schedule and reads back; each run adds one run; one record
per system; records in the order systems were added; off keeps the record and stops
adding; reset clears the records but not the setting; a system turned away by its
own condition and by its set's condition has no run; deferred work is counted
(a closure that sleeps); the body and the deferred work *add up* (both sleep, the
record is at least both); an exclusive system is timed; a panicking system records
nothing and the ones before it do; `rank` is the run order and `None` until built;
timing changes nothing a schedule does (a counter resource); records survive being
run through `World::add_schedule`/`run_schedule`/`schedule_scope`; and four for
`mean`. Every duration check is a lower bound taken with `thread::sleep`, which
never returns early, so nothing depends on the machine being fast; 25 repeated runs
of the file passed 25 times.

Forty-three hand-made mutants over the statistics, the timing and the C functions
were run against these and the statistics tests (tally in `docs/mid-ecs.md`, the
statistics section): the nineteen timing mutants (nothing recorded, `last` not
updated, `max` keeping the smallest, `total` overwritten, `runs` doubled, rank off by
one, `set_timing` inverted, `mean` over `runs + 1`, reset doing nothing, timing
always on or on by default, skipped systems running, and in `parallel.rs` the body,
the deferred application, the exclusive system, the merge, the allocation and the
flag each dropped) were all killed once the test above was added. Not covered by any
test: that the multi-threaded task reads the clock before taking the lock (a sleep
cannot tell the two apart).

### Phase 3 additions in `mid-ecs`

`mid-app` needed one thing from `mid-ecs` that was not there: a way to say how far
the removal log may be trimmed that does not depend on every system in every
schedule having run recently. `Schedule::oldest_last_run` counts all systems and
conditions, so a system that is skipped for long, a schedule that is run on demand
or a one-shot would pin the answer at its old tick, and the log of a type that is
removed often would grow without bound in exactly the apps that have such a
system. What matters is only the ones that read the log.

- `SystemMeta::set_reads_removals` / `reads_removals`, set by
  `RemovedComponents::init_state`.
- `System::reads_removals` and `Condition::reads_removals`, provided methods
  (not required, so nothing outside the repo breaks). The default is `true`, the
  safe answer: a system that does not say only keeps the log longer. A function
  system answers from its meta, an exclusive system answers `false` (what it reads
  through a `ChangeTracker` of its own is its owner's to account for), a
  function condition from its meta, `not` from its inner condition, `and` and
  `or` from either half, a boxed condition from what it holds.
- `Schedule::oldest_removal_reader(now)`: the same as `oldest_last_run`, over the
  systems and conditions (including a set's) that read the log, or `None` if there
  are none. One that is not set up yet counts, since its flag is not known until
  its parameters are built.
- `Schedules::oldest_removal_reader(now)` over every schedule that is not being
  run, and `Schedules::any_running`.
- `World::trim_removals_for_schedules()`: trims at that tick and returns whether it
  did. It does nothing when no schedule system reads removals, and nothing while
  any schedule is being run, because a running schedule is out of the map and its
  systems may be the ones that still need the log. An exclusive system runs inside
  one, so it cannot call this usefully; `mid-app` calls it after `Main` returns.

What it does not count: a `ChangeTracker` or any reader held outside the
schedules. With one of those, call `World::trim_removals` yourself at the oldest
of its last run and this one's (`App::set_trim_removals(false)` leaves the
trimming to the caller). A reader skipped by its conditions holds the log back for
as long as it is skipped. That is the correct behavior, since the run that ends
the skipping must see what was removed meanwhile, and the cost is a log that grows
while it waits.

### Changes outside `schedule/`

- `system.rs`: `SystemParamFunction` gains `type Out` and `fn run` returns it;
  the macro-generated impls take the output type as part of the marker
  (`fn(P0, ...) -> Out`), so a function returning `()` and one returning `bool`
  have different markers and never overlap. `IntoSystem` and `System` for
  `FunctionSystem` require `Out = ()`. `FunctionSystem` gets crate-private
  `new`, `init_params`, `call`, `check_tick` and friends that both `System`
  and `Condition` share. **`System` gains a required method, `last_run`** (a
  breaking change for any outside implementor; the two in the repo are updated).
- `access.rs`: `Access::is_read_only`.
- `lib.rs`: `pub mod schedule`.
- Gap 2: `Cargo.toml` gains `mid-time` (the clock, see "timing.rs").
- Phase 3: `system.rs` gains the provided method `System::reads_removals`;
  `system_param.rs` gains the `SystemMeta` flag, set by `RemovedComponents`.

## Fixes and Problems

- **The blanket `SystemSet` could not stay.** With `impl<T: Debug + Clone + Eq +
  Hash + 'static> SystemSet for T`, the tuple `(Phase::Input, Phase::Simulate)` is
  a set (it meets the bounds) and also a tuple of sets, so
  `configure_sets((Phase::Input, Phase::Simulate).chain())` has two applicable
  impls and fails with E0283. It showed up when the tuple impls were written. The
  fix is the opt-in `impl SystemSet for Phase {}`. `ScheduleLabel` keeps the blanket
  impl, since nothing takes a tuple of labels.
- **Two methods named `intern`** (one on each trait) made every call on a type
  that is both a label and a set ambiguous (E0034). Renamed `label_key` and
  `set_key`.
- **The reachability matrix is not part of the build.** The first version built it
  in `build`, a bit per pair of systems, which for twenty thousand systems is
  about fifty megabytes the default `Ignore` setting never reads. It is computed in
  `Built::reachability` when the ambiguity query asks.
- **The world's change tick starts at 1, not 0.** Zero is "never ran". Tests that
  expect "the first run is at tick zero" are wrong; compare against
  `world.change_tick()` taken before the run.
- **Phase 3: trimming by `oldest_last_run` pins the log.** The plan was to call
  `World::trim_removals` with `Schedule::oldest_last_run`. That counts every
  system, so a system that never runs again (skipped for good, or in a schedule
  that is run once) fixes the answer at its last run and nothing newer is ever
  dropped. Found by reading the code before writing the call, not by a failing
  test. Fixed with the `reads_removals` flag (see "Phase 3 additions in
  `mid-ecs`"); `oldest_last_run` is unchanged.
- **A system that is not set up yet cannot say whether it reads removals** (the
  flag is set when its parameters are built, at the first build of the schedule).
  Counting it as a reader is the safe choice. Without it, a schedule added after
  the first frame could have the removals it would have seen at its first run
  trimmed before it ran.
- **Phase 3 is done on the `mid-app` side.** `App`, `Plugin`, `Main`, the stages as
  labels, the fixed timestep and the trim call are in `docs/mid-app.md`, and
  `mid-app`'s closures are exclusive systems (they are `Send`; none of them held
  anything that was not).
- **Gap 2: "one extra branch" was wrong.** The first comment in `timing.rs` said
  timing off costs each system one branch. Measured, it is about 5 Ir per system
  run, almost all of it from `SystemNode` growing by the record (see "timing.rs").
  The comment now says so. Found by measuring, not by a test.
- **Gap 2: a lower bound cannot see an overwrite.** Mutation testing replaced the
  parallel executor's `add_duration` (add) with an overwrite and the timing tests
  still passed: the deferred-work test only checks `last >= NAP` for a system whose
  body does not sleep, and the second write alone satisfies that. Fixed with a
  system that sleeps in its body and in what it defers, asserting at least twice
  the sleep.
- **Open:** what `docs/mid-ecs-events.md` lists as not built (phase 4 and observer
  propagation are built); no workflow runs the schedule or `mid-app` tests yet.
