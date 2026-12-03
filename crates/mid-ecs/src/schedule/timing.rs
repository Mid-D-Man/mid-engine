// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-schedule.md, section "timing.rs"
// ============================================================================
//! How long each system of a schedule takes to run.
//!
//! Off by default. [`Schedule::set_timing`] turns it on for that schedule;
//! from then on every run reads the clock around each system that runs and
//! adds the result to that system's record, which [`Schedule::system_timings`]
//! returns as plain data. With timing off a run reads no clock; what is left
//! is a branch per system and the record's 56 bytes in each system's node
//! (measured at about 5 instructions per system run, in `docs/mid-ecs-schedule.md`,
//! "timing.rs").
//!
//! What is measured is the same on both executors: the system's own run, plus
//! the application of whatever it deferred through `Commands`. The conditions
//! that gated it are not counted, a system that a condition turned away has
//! no run recorded, and neither has one that panicked.
//!
//! The clock is `mid_time::Instant`: `std::time::Instant` everywhere but
//! `wasm32`, where the host supplies the time (see `mid-time`).

use mid_time::Duration;

use crate::schedule::Schedule;

/// What one system's record holds. Four numbers and a count, updated once per
/// run of that system, by whichever code ran it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct TimingData {
    runs: u64,
    last: Duration,
    total: Duration,
    max: Duration,
}

impl TimingData {
    /// Adds one run that took `duration`.
    pub(super) fn record(&mut self, duration: Duration) {
        self.runs += 1;
        self.last = duration;
        self.total = self.total.saturating_add(duration);
        if duration > self.max {
            self.max = duration;
        }
    }
}

/// One system's record, as [`Schedule::system_timings`] returns it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemTiming {
    /// Where the system was added: 0 for the first one added to the schedule.
    pub index: usize,
    /// Where the system runs: 0 for the one that runs first. `None` while the
    /// schedule is not built (before its first run, and after anything is
    /// added, until it runs again). Under the multi-threaded executor this is
    /// the order systems are *considered* in, not the order they finish.
    pub rank: Option<usize>,
    /// The system's name (`System::name`).
    pub name: String,
    /// How many runs are recorded.
    pub runs: u64,
    /// How long the most recent recorded run took. Zero if there is none.
    pub last: Duration,
    /// All recorded runs added up.
    pub total: Duration,
    /// The longest recorded run.
    pub max: Duration,
}

impl SystemTiming {
    /// The average recorded run: [`Self::total`] over [`Self::runs`], zero if
    /// there are none.
    pub fn mean(&self) -> Duration {
        if self.runs == 0 {
            return Duration::ZERO;
        }
        let nanos = self.total.as_nanos() / u128::from(self.runs);
        Duration::new(
            (nanos / 1_000_000_000) as u64,
            (nanos % 1_000_000_000) as u32,
        )
    }
}

impl Schedule {
    /// Turns per-system timing on or off for this schedule. Off by default.
    ///
    /// Takes effect from the next run. Turning it off keeps what was recorded
    /// (read it with [`Self::system_timings`], clear it with
    /// [`Self::reset_timings`]); turning it on again adds to it.
    pub fn set_timing(&mut self, on: bool) -> &mut Self {
        self.timing = on;
        self
    }

    /// Whether runs of this schedule are being timed.
    pub fn timing_enabled(&self) -> bool {
        self.timing
    }

    /// Every system's record, in the order the systems were added (see
    /// [`SystemTiming::index`]; [`SystemTiming::rank`] gives the run order).
    ///
    /// A system that has not been recorded (timing was off, or it never ran)
    /// has zero runs and zero times.
    pub fn system_timings(&self) -> Vec<SystemTiming> {
        let mut rank = vec![None; self.systems.len()];
        if let Some(built) = &self.built {
            for (position, &system) in built.graph.order.iter().enumerate() {
                rank[system] = Some(position);
            }
        }
        self.systems
            .iter()
            .enumerate()
            .map(|(index, node)| SystemTiming {
                index,
                rank: rank[index],
                name: node.system.name().to_owned(),
                runs: node.timing.runs,
                last: node.timing.last,
                total: node.timing.total,
                max: node.timing.max,
            })
            .collect()
    }

    /// Forgets every recorded run. Whether timing is on does not change.
    pub fn reset_timings(&mut self) {
        for node in &mut self.systems {
            node.timing = TimingData::default();
        }
    }
}
