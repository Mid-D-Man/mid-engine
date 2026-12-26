// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui.md, section "controls.rs"
// ============================================================================
//! The small controls: a slider, a switch and a progress bar. They hold the
//! state and the geometry; the caller declares their nodes and paints them.

use crate::geom::Rect;
use crate::input::EventKind;
use crate::real::Real;
use crate::tree::NodeId;

/// A number picked by sliding along a track, from left to right.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slider {
    value: f64,
    min: f64,
    max: f64,
    step: f64,
}

impl Slider {
    /// A slider from `min` to `max` standing at `value`. Ends given the wrong
    /// way round are swapped, and ends that are not numbers make it 0 to 1.
    pub fn new(value: f64, min: f64, max: f64) -> Self {
        let (min, max) = match (min.is_finite() && max.is_finite(), min <= max) {
            (true, true) => (min, max),
            (true, false) => (max, min),
            (false, _) => (0.0, 1.0),
        };
        let mut slider = Self {
            value: min,
            min,
            max,
            step: 0.0,
        };
        slider.set(value);
        slider
    }

    /// Makes the slider move in steps of `step` from its low end; 0 (the
    /// default) moves it freely.
    #[must_use]
    pub fn with_step(mut self, step: f64) -> Self {
        self.step = if step.is_finite() { step.max(0.0) } else { 0.0 };
        let value = self.value;
        self.set(value);
        self
    }

    /// Where it stands.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Where it stands, from 0 at the low end to 1 at the high one.
    pub fn fraction(&self) -> f64 {
        if self.max > self.min {
            (self.value - self.min) / (self.max - self.min)
        } else {
            0.0
        }
    }

    /// Puts it at the step nearest `value`, inside its ends. `true` if it
    /// moved. A value that is not a number is ignored.
    pub fn set(&mut self, value: f64) -> bool {
        if value.is_nan() {
            return false;
        }
        let mut to = value.clamp(self.min, self.max);
        // An end is always reachable, even one that no step lands on.
        if self.step > 0.0 && to > self.min && to < self.max {
            let steps = ((to - self.min) / self.step).round();
            to = (self.min + steps * self.step).min(self.max);
        }
        let moved = to != self.value;
        self.value = to;
        moved
    }

    /// Puts it where `x` is along `track`; returns the value when it moved.
    pub fn set_at<R: Real>(&mut self, x: R, track: Rect<R>) -> Option<f64> {
        let (x, left, width) = (x.to_f64(), track.x.to_f64(), track.w.to_f64());
        if width <= 0.0 || !x.is_finite() {
            return None;
        }
        let along = ((x - left) / width).clamp(0.0, 1.0);
        self.set(self.min + along * (self.max - self.min))
            .then_some(self.value)
    }

    /// Acts on an event of the slider's `node`, which takes presses and
    /// sideways drags: a tap puts it at `tap_x`, a drag follows the finger.
    pub fn on_event<R: Real>(
        &mut self,
        node: NodeId,
        kind: &EventKind<R>,
        track: Rect<R>,
        tap_x: R,
    ) -> Option<f64> {
        match *kind {
            EventKind::Activated { node: n } if n == node => self.set_at(tap_x, track),
            EventKind::Drag { node: n, pos, .. } if n == node => self.set_at(pos.x, track),
            _ => None,
        }
    }
}

/// A switch that is on or off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Toggle {
    /// Whether it is on.
    pub on: bool,
}

impl Toggle {
    /// A switch standing `on` or off.
    pub fn new(on: bool) -> Self {
        Self { on }
    }

    /// Flips on a tap of its `node`, and says how it stands then.
    pub fn on_event<R: Real>(&mut self, node: NodeId, kind: &EventKind<R>) -> Option<bool> {
        match *kind {
            EventKind::Activated { node: n } if n == node => {
                self.on = !self.on;
                Some(self.on)
            }
            _ => None,
        }
    }
}

/// The part of a progress bar's `track` that is filled when `fraction` of the
/// work is done.
pub fn progress_fill<R: Real>(fraction: f64, track: Rect<R>) -> Rect<R> {
    let done = if fraction.is_nan() {
        0.0
    } else {
        fraction.clamp(0.0, 1.0)
    };
    Rect {
        w: track.w * R::from_f64(done),
        ..track
    }
}

/// The lit part of a bar for work of unknown length, `time` seconds in: a
/// block a third of the track wide that comes in at the left, crosses in
/// `period` seconds, leaves at the right and comes again.
pub fn progress_sweep<R: Real>(time: f64, period: f64, track: Rect<R>) -> Rect<R> {
    let turn = if period > 0.0 && time.is_finite() {
        (time / period).rem_euclid(1.0)
    } else {
        0.0
    };
    let block = track.w.to_f64() / 3.0;
    let start = turn * (track.w.to_f64() + block) - block;
    let from = start.max(0.0);
    let to = (start + block).min(track.w.to_f64()).max(from);
    Rect {
        x: track.x + R::from_f64(from),
        w: R::from_f64(to - from),
        ..track
    }
}
