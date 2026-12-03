// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-schedule.md, section "tests_timing.rs"
// ============================================================================
//! Per-system timing (`Schedule::set_timing`, `Schedule::system_timings`), on
//! both executors: off by default, what is counted and what is not, and that
//! turning it on changes nothing a schedule does.
//!
//! A clock cannot be asserted to an exact value, so every duration check is a
//! lower bound set by `thread::sleep` (which never returns early) or an
//! ordering between recorded numbers, never an upper bound a loaded machine
//! could break.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Duration;

use super::*;
use crate::commands::Commands;
use crate::system_param::ResMut;
use crate::world::World;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Update;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Group;
impl SystemSet for Group {}

const NAP: Duration = Duration::from_millis(5);

fn nap() {
    std::thread::sleep(NAP);
}

fn long_nap() {
    std::thread::sleep(NAP * 3);
}

fn nothing() {}

fn never() -> bool {
    false
}

fn queues_a_nap(mut commands: Commands) {
    commands.queue(|_world: &mut World| std::thread::sleep(NAP));
}

fn naps_then_queues_a_nap(mut commands: Commands) {
    std::thread::sleep(NAP);
    commands.queue(|_world: &mut World| std::thread::sleep(NAP));
}

fn exclusive_nap(_world: &mut World) {
    std::thread::sleep(NAP);
}

fn boom() {
    panic!("timing test panic");
}

struct Count(u32);

fn bump(mut count: ResMut<Count>) {
    count.0 += 1;
}

/// Every executor this target has.
fn kinds() -> Vec<ExecutorKind> {
    let mut kinds = vec![ExecutorKind::SingleThreaded];
    #[cfg(not(target_arch = "wasm32"))]
    kinds.push(ExecutorKind::MultiThreaded);
    kinds
}

fn schedule(kind: ExecutorKind) -> Schedule {
    let mut s = Schedule::new(Update);
    s.set_executor(kind);
    #[cfg(not(target_arch = "wasm32"))]
    if kind == ExecutorKind::MultiThreaded {
        s.set_thread_pool(Some(std::sync::Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap(),
        )));
    }
    s
}

fn timing_of<'a>(timings: &'a [SystemTiming], name_ends_with: &str) -> &'a SystemTiming {
    timings
        .iter()
        .find(|t| t.name.ends_with(name_ends_with))
        .unwrap_or_else(|| panic!("no system named *{name_ends_with} in {timings:?}"))
}

fn is_zero(t: &SystemTiming) -> bool {
    t.runs == 0 && t.last == Duration::ZERO && t.total == Duration::ZERO && t.max == Duration::ZERO
}

// ── off by default ───────────────────────────────────────────────────

#[test]
fn timing_is_off_by_default_and_records_nothing() {
    for kind in kinds() {
        let mut world = World::new();
        let mut s = schedule(kind);
        s.add_systems((nap, exclusive_nap));
        assert!(!s.timing_enabled(), "{kind:?}");
        s.run(&mut world);
        s.run(&mut world);
        for t in s.system_timings() {
            assert!(is_zero(&t), "{kind:?}: {t:?}");
        }
    }
}

#[test]
fn set_timing_returns_the_schedule_and_is_readable() {
    let mut s = Schedule::new(Update);
    assert!(s.set_timing(true).timing_enabled());
    assert!(!s.set_timing(false).timing_enabled());
}

// ── recording ────────────────────────────────────────────────────────

#[test]
fn each_run_adds_one_run_to_the_record() {
    for kind in kinds() {
        let mut world = World::new();
        let mut s = schedule(kind);
        s.add_systems(nap).set_timing(true);
        for _ in 0..3 {
            s.run(&mut world);
        }
        let timings = s.system_timings();
        let t = timing_of(&timings, "nap");
        assert_eq!(t.runs, 3, "{kind:?}");
        assert!(t.last >= NAP, "{kind:?}: {t:?}");
        assert!(t.max >= t.last, "{kind:?}: {t:?}");
        assert!(t.total >= NAP * 3, "{kind:?}: {t:?}");
        assert!(t.total >= t.max, "{kind:?}: {t:?}");
        assert!(t.mean() >= NAP && t.mean() <= t.total, "{kind:?}: {t:?}");
    }
}

#[test]
fn every_system_has_its_own_record() {
    for kind in kinds() {
        let mut world = World::new();
        let mut s = schedule(kind);
        s.add_systems((nap, long_nap, nothing)).set_timing(true);
        s.run(&mut world);
        let timings = s.system_timings();
        assert_eq!(timings.len(), 3, "{kind:?}");
        assert!(timing_of(&timings, "::nap").last >= NAP, "{kind:?}");
        assert!(timing_of(&timings, "long_nap").last >= NAP * 3, "{kind:?}");
        let nothing = timing_of(&timings, "nothing");
        assert_eq!(nothing.runs, 1, "{kind:?}");
    }
}

#[test]
fn records_come_back_in_the_order_systems_were_added() {
    for kind in kinds() {
        let mut s = schedule(kind);
        s.add_systems((nap, long_nap, nothing));
        let timings = s.system_timings();
        let indexes: Vec<usize> = timings.iter().map(|t| t.index).collect();
        assert_eq!(indexes, [0, 1, 2], "{kind:?}");
        assert!(timings[0].name.ends_with("nap") && !timings[0].name.ends_with("long_nap"));
        assert!(timings[1].name.ends_with("long_nap"));
        assert!(timings[2].name.ends_with("nothing"));
    }
}

// ── toggling and reset ───────────────────────────────────────────────

#[test]
fn turning_it_off_keeps_the_record_and_stops_adding_to_it() {
    for kind in kinds() {
        let mut world = World::new();
        let mut s = schedule(kind);
        s.add_systems(nap).set_timing(true);
        s.run(&mut world);
        assert_eq!(s.system_timings()[0].runs, 1, "{kind:?}");

        s.set_timing(false);
        s.run(&mut world);
        let after_off = s.system_timings()[0].clone();
        assert_eq!(after_off.runs, 1, "{kind:?}: off adds nothing");
        assert!(
            after_off.total >= NAP,
            "{kind:?}: off keeps what was recorded"
        );

        s.set_timing(true);
        s.run(&mut world);
        let after_on = s.system_timings()[0].clone();
        assert_eq!(after_on.runs, 2, "{kind:?}");
        assert!(after_on.total >= after_off.total + NAP, "{kind:?}");
    }
}

#[test]
fn reset_clears_the_records_but_not_the_setting() {
    for kind in kinds() {
        let mut world = World::new();
        let mut s = schedule(kind);
        s.add_systems(nap).set_timing(true);
        s.run(&mut world);
        assert!(!is_zero(&s.system_timings()[0]));

        s.reset_timings();
        assert!(is_zero(&s.system_timings()[0]), "{kind:?}");
        assert!(s.timing_enabled(), "{kind:?}: reset leaves timing on");

        s.run(&mut world);
        assert_eq!(s.system_timings()[0].runs, 1, "{kind:?}: records again");
    }
}

// ── what is and is not counted ───────────────────────────────────────

#[test]
fn a_system_its_own_condition_turned_away_has_no_run() {
    for kind in kinds() {
        let mut world = World::new();
        let mut s = schedule(kind);
        s.add_systems((nap.run_if(never), nothing)).set_timing(true);
        s.run(&mut world);
        let timings = s.system_timings();
        assert!(is_zero(timing_of(&timings, "::nap")), "{kind:?}");
        assert_eq!(timing_of(&timings, "nothing").runs, 1, "{kind:?}");
    }
}

#[test]
fn a_system_its_set_condition_turned_away_has_no_run() {
    for kind in kinds() {
        let mut world = World::new();
        let mut s = schedule(kind);
        s.configure_sets(Group.run_if(never));
        s.add_systems((nap.in_set(Group), nothing)).set_timing(true);
        s.run(&mut world);
        let timings = s.system_timings();
        assert!(is_zero(timing_of(&timings, "::nap")), "{kind:?}");
        assert_eq!(timing_of(&timings, "nothing").runs, 1, "{kind:?}");
    }
}

#[test]
fn what_a_system_deferred_is_counted_for_that_system() {
    for kind in kinds() {
        let mut world = World::new();
        let mut s = schedule(kind);
        s.add_systems(queues_a_nap).set_timing(true);
        s.run(&mut world);
        let t = s.system_timings()[0].clone();
        // The system body queues a closure and returns at once; the nap is
        // in the closure, which runs when the deferred work is applied.
        assert_eq!(t.runs, 1, "{kind:?}");
        assert!(
            t.last >= NAP,
            "{kind:?}: deferred work is in the time: {t:?}"
        );
    }
}

#[test]
fn the_body_and_what_it_deferred_add_up() {
    // The two are measured in different places (the multi-threaded executor
    // times the body in the task and the deferred work at the sync point), so
    // the record has to be their sum, not whichever came last.
    for kind in kinds() {
        let mut world = World::new();
        let mut s = schedule(kind);
        s.add_systems(naps_then_queues_a_nap).set_timing(true);
        s.run(&mut world);
        s.run(&mut world);
        let t = s.system_timings()[0].clone();
        assert_eq!(t.runs, 2, "{kind:?}");
        assert!(t.last >= NAP * 2, "{kind:?}: body + deferred: {t:?}");
        assert!(t.max >= NAP * 2, "{kind:?}: {t:?}");
        assert!(t.total >= NAP * 4, "{kind:?}: two runs of both: {t:?}");
    }
}

#[test]
fn an_exclusive_system_is_timed() {
    for kind in kinds() {
        let mut world = World::new();
        let mut s = schedule(kind);
        s.add_systems((exclusive_nap, nothing)).set_timing(true);
        s.run(&mut world);
        let timings = s.system_timings();
        let t = timing_of(&timings, "exclusive_nap");
        assert_eq!(t.runs, 1, "{kind:?}");
        assert!(t.last >= NAP, "{kind:?}: {t:?}");
    }
}

#[test]
fn a_system_that_panics_records_nothing_and_the_ones_before_it_do() {
    for kind in kinds() {
        let mut world = World::new();
        let mut s = schedule(kind);
        s.add_systems((nap, boom.after(nap))).set_timing(true);
        let result = catch_unwind(AssertUnwindSafe(|| s.run(&mut world)));
        assert!(result.is_err(), "{kind:?}: the panic comes out of the run");
        let timings = s.system_timings();
        assert_eq!(timing_of(&timings, "::nap").runs, 1, "{kind:?}");
        assert!(is_zero(timing_of(&timings, "boom")), "{kind:?}");
    }
}

// ── rank ─────────────────────────────────────────────────────────────

#[test]
fn rank_is_the_run_order_and_none_while_the_schedule_is_not_built() {
    for kind in kinds() {
        let mut world = World::new();
        let mut s = schedule(kind);
        // added in the opposite order to the one they run in
        s.add_systems((long_nap.after(nap), nap)).set_timing(true);
        assert!(
            s.system_timings().iter().all(|t| t.rank.is_none()),
            "{kind:?}: not built yet"
        );

        s.run(&mut world);
        let timings = s.system_timings();
        let long_nap = timing_of(&timings, "long_nap");
        let nap = timing_of(&timings, "::nap");
        assert_eq!((long_nap.index, long_nap.rank), (0, Some(1)), "{kind:?}");
        assert_eq!((nap.index, nap.rank), (1, Some(0)), "{kind:?}");

        // Adding anything un-builds the schedule; what was recorded stays.
        s.add_systems(nothing);
        let timings = s.system_timings();
        assert!(timings.iter().all(|t| t.rank.is_none()), "{kind:?}");
        assert_eq!(timing_of(&timings, "::nap").runs, 1, "{kind:?}");
        assert_eq!(timing_of(&timings, "nothing").runs, 0, "{kind:?}");
    }
}

// ── no effect on what the schedule does ──────────────────────────────

#[test]
fn timing_changes_nothing_a_schedule_does() {
    for kind in kinds() {
        for on in [false, true] {
            let mut world = World::new();
            world.insert_resource(Count(0));
            let mut s = schedule(kind);
            s.add_systems((bump, nothing)).set_timing(on);
            for _ in 0..5 {
                s.run(&mut world);
            }
            assert_eq!(
                world.get_resource::<Count>().unwrap().0,
                5,
                "{kind:?}, timing {on}"
            );
        }
    }
}

#[test]
fn records_survive_a_schedule_being_run_through_the_world() {
    for kind in kinds() {
        let mut world = World::new();
        let mut s = schedule(kind);
        s.add_systems(nap).set_timing(true);
        world.add_schedule(s);
        world.run_schedule(Update);
        world.run_schedule(Update);
        let timings = world.schedule_scope(Update, |_, s| s.system_timings());
        assert_eq!(timings[0].runs, 2, "{kind:?}");
        assert!(timings[0].total >= NAP * 2, "{kind:?}");
    }
}

// ── SystemTiming::mean ───────────────────────────────────────────────

fn record(runs: u64, total: Duration) -> SystemTiming {
    SystemTiming {
        index: 0,
        rank: None,
        name: String::new(),
        runs,
        last: Duration::ZERO,
        total,
        max: Duration::ZERO,
    }
}

#[test]
fn mean_is_total_over_runs() {
    assert_eq!(
        record(4, Duration::from_millis(10)).mean(),
        Duration::from_micros(2500)
    );
    assert_eq!(
        record(1, Duration::from_millis(7)).mean(),
        Duration::from_millis(7)
    );
}

#[test]
fn mean_without_runs_is_zero() {
    assert_eq!(record(0, Duration::ZERO).mean(), Duration::ZERO);
    assert_eq!(record(0, Duration::from_secs(1)).mean(), Duration::ZERO);
}

#[test]
fn mean_carries_whole_seconds() {
    assert_eq!(
        record(2, Duration::from_secs(5)).mean(),
        Duration::from_millis(2500)
    );
    assert_eq!(
        record(3, Duration::new(10, 500_000_000)).mean(),
        Duration::new(3, 500_000_000)
    );
}

#[test]
fn mean_does_not_overflow_for_huge_run_counts() {
    // u64::MAX runs of one second each: the intermediate nanosecond count is
    // far past u64, and the mean must come out at exactly one second.
    let t = record(u64::MAX, Duration::from_secs(u64::MAX));
    assert_eq!(t.mean(), Duration::from_secs(1));
}
