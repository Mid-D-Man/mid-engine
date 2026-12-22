// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui.md, section "scroll.rs" (the contract is docs/mid-ui-input.md, section 4)
// ============================================================================
//! Scrolling along one axis: where the content is, how a drag moves it, and how it coasts after a release.
//!
//! [`ScrollState`] holds numbers and no nodes. A widget gives it the extent of its content and of its window, feeds it the
//! drag events of its node ([`ScrollState::handle`]), steps it once a frame ([`ScrollState::step`]) and reads the offset to place
//! its content, for example to ask [`crate::LazyRows`] which rows are in view.

use crate::input::EventKind;
use crate::real::Real;
use crate::tree::NodeId;

/// The two axes a pointer or a scroll area has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// Left to right.
    X,
    /// Top to bottom.
    Y,
}

/// How a fling feels. The defaults are chosen values, not measured ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScrollTuning<R: Real = f32> {
    /// How fast a fling slows: its speed is multiplied by `exp(-friction * t)`, so a release at `v` units a second travels about
    /// `v / friction` units. 4 a second gives a time constant of a quarter of a second.
    pub friction: R,
    /// A release slower than this, in units a second, does not fling.
    pub min_fling: R,
    /// A fling slower than this, in units a second, has stopped.
    pub stop_speed: R,
}

impl<R: Real> Default for ScrollTuning<R> {
    fn default() -> Self {
        ScrollTuning { friction: R::from_f32(4.0), min_fling: R::from_f32(50.0), stop_speed: R::from_f32(5.0) }
    }
}

/// The scroll position of one area along one axis, and the fling it may be in.
///
/// The offset is how far the content has moved past the start of the window: 0 shows the start, [`ScrollState::max_offset`] the end.
/// Dragging the pointer toward the start of the axis moves the offset up, because the content follows the finger.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScrollState<R: Real = f32> {
    tuning: ScrollTuning<R>,
    content: R,
    viewport: R,
    offset: R,
    /// Offset units a second, positive toward the end; zero when not flinging.
    velocity: R,
    dragging: bool,
}

impl<R: Real> Default for ScrollState<R> {
    fn default() -> Self {
        Self::new()
    }
}

// A length that is a number and not below zero; anything else is 0.
fn length<R: Real>(v: R) -> R {
    if v.is_finite() {
        v.non_neg()
    } else {
        R::ZERO
    }
}

fn abs<R: Real>(v: R) -> R {
    if v < R::ZERO {
        -v
    } else {
        v
    }
}

impl<R: Real> ScrollState<R> {
    /// A state with no content, at the start, with the default tuning.
    pub fn new() -> Self {
        Self::with_tuning(ScrollTuning::default())
    }

    /// A state with no content, at the start, with the given tuning.
    pub fn with_tuning(tuning: ScrollTuning<R>) -> Self {
        ScrollState { tuning, content: R::ZERO, viewport: R::ZERO, offset: R::ZERO, velocity: R::ZERO, dragging: false }
    }

    /// Tells the state how long the content and the window are along the axis. The offset is brought back inside, and a fling that
    /// was pushing out of the new range stops. A length that is not a number or is negative counts as 0.
    pub fn set_extent(&mut self, content: R, viewport: R) {
        self.content = length(content);
        self.viewport = length(viewport);
        let before = self.offset;
        self.offset = self.clamp(self.offset);
        if self.offset != before {
            self.velocity = R::ZERO;
        }
    }

    fn clamp(&self, v: R) -> R {
        v.max(R::ZERO).min(self.max_offset())
    }

    /// The largest offset: how much of the content is past the end of the window (0 when it all fits).
    pub fn max_offset(&self) -> R {
        (self.content - self.viewport).non_neg()
    }

    /// Where the content is.
    pub fn offset(&self) -> R {
        self.offset
    }

    /// The speed of the fling in units a second, positive toward the end; 0 when there is none.
    pub fn velocity(&self) -> R {
        self.velocity
    }

    /// `true` while a drag owns the area.
    pub fn is_dragging(&self) -> bool {
        self.dragging
    }

    /// `true` while the content is coasting after a release. This is what a host passes to [`crate::UiState::set_moving`], so a touch
    /// that lands on it stops it.
    pub fn is_flinging(&self) -> bool {
        self.velocity != R::ZERO
    }

    /// Jumps to `offset` (clamped), and stops any fling.
    pub fn scroll_to(&mut self, offset: R) {
        if offset.is_finite() {
            self.offset = self.clamp(offset);
        }
        self.velocity = R::ZERO;
    }

    /// Moves by `delta` toward the end, for a mouse wheel; stops any fling.
    pub fn wheel(&mut self, delta: R) {
        if delta.is_finite() {
            self.offset = self.clamp(self.offset + delta);
        }
        self.velocity = R::ZERO;
    }

    /// Stops a fling where it is.
    pub fn catch(&mut self) {
        self.velocity = R::ZERO;
    }

    /// A drag took the area: any fling stops.
    pub fn drag_start(&mut self) {
        self.dragging = true;
        self.velocity = R::ZERO;
    }

    /// The pointer moved by `delta` along the axis. Moving it toward the start of the axis moves the content up, so the offset grows.
    pub fn drag(&mut self, delta: R) {
        if self.dragging && delta.is_finite() {
            self.offset = self.clamp(self.offset - delta);
        }
    }

    /// The drag ended with the pointer going `velocity` units a second along the axis. A release that is fast enough, and not pushing
    /// against the end it is already at, starts a fling; a cancelled one does not.
    pub fn drag_end(&mut self, velocity: R, cancelled: bool) {
        self.dragging = false;
        let v = -velocity;
        let at_start = self.offset <= R::ZERO;
        let at_end = self.offset >= self.max_offset();
        let pushing_out = (v < R::ZERO && at_start) || (v > R::ZERO && at_end);
        self.velocity =
            if cancelled || !v.is_finite() || abs(v) < self.tuning.min_fling || pushing_out { R::ZERO } else { v };
    }

    /// Advances a fling by `dt` seconds. The result does not depend on how the time is cut into frames: the speed falls as
    /// `exp(-friction * t)` and the distance is the integral of that. A fling that reaches an end stops there. Returns `true` when the
    /// offset changed. Nothing happens during a drag, or for a `dt` that is not a positive number.
    pub fn step(&mut self, dt: R) -> bool {
        if self.dragging || self.velocity == R::ZERO || !(dt.is_finite() && dt > R::ZERO) {
            return false;
        }
        let before = self.offset;
        let k = self.tuning.friction.non_neg();
        let (travel, decayed) = if k > R::ZERO {
            let e = R::from_f64((-(k * dt).to_f64()).exp());
            (self.velocity * (R::ONE - e) / k, self.velocity * e)
        } else {
            (self.velocity * dt, self.velocity)
        };
        let target = self.offset + travel;
        if target <= R::ZERO || target >= self.max_offset() {
            self.offset = self.clamp(target);
            self.velocity = R::ZERO;
        } else {
            self.offset = target;
            self.velocity = if abs(decayed) < self.tuning.stop_speed { R::ZERO } else { decayed };
        }
        self.offset != before
    }

    /// Takes one event of the input layer, and uses it if it is about `node`: a catch stops the fling, a drag moves the content, and the
    /// end of a drag may start a fling. `axis` says which part of a position or a speed counts. Returns `true` when the event was
    /// about `node`.
    pub fn handle(&mut self, node: NodeId, axis: Axis, kind: &EventKind<R>) -> bool {
        let part = |p: crate::geom::Point<R>| match axis {
            Axis::X => p.x,
            Axis::Y => p.y,
        };
        match *kind {
            EventKind::Caught { node: n } if n == node => self.catch(),
            EventKind::DragStart { node: n, .. } if n == node => self.drag_start(),
            EventKind::Drag { node: n, delta, .. } if n == node => self.drag(part(delta)),
            EventKind::DragEnd { node: n, velocity, cancelled } if n == node => self.drag_end(part(velocity), cancelled),
            _ => return false,
        }
        true
    }
}
