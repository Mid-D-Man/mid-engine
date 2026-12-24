// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui.md, section "input.rs" (the contract is docs/mid-ui-input.md)
// ============================================================================
//! Pointer routing: which node a press, a drag and a release belong to.
//!
//! [`UiState`] takes pointer events (touch or mouse, up to five at once), asks [`hit_test`] what is under
//! them, and says what happened as [`UiEvent`]s: a node was pressed, activated or had its press cancelled,
//! a drag started on a node, moved and ended (with the speed the finger left at), focus moved, hover
//! changed. It holds no widget state and draws nothing; a widget reads the events that name its node.

use core::ops::BitOr;

use crate::geom::Point;
use crate::hit::hit_test;
use crate::real::Real;
use crate::tree::{NodeId, Tree};

/// At most this many pointers are tracked; a down for a sixth is ignored.
pub const MAX_POINTERS: usize = 5;
const MAX_SAMPLES: usize = 8;
// How far back from the last move the speed of a release is taken, and how long a finger may rest before it lifts for the release to
// count as a stop, in seconds. Two moves closer in time than the minimum say nothing about speed.
const VELOCITY_WINDOW: f32 = 0.1;
const VELOCITY_STALE: f32 = 0.08;
const VELOCITY_MIN_DT: f32 = 0.001;

/// What a node does with a pointer that lands on it, or on anything inside it that does not do it first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Caps(u8);

impl Caps {
    /// Nothing.
    pub const NONE: Caps = Caps(0);
    /// Takes a press, and is activated by a release over it: a button, a tab, a row.
    pub const PRESS: Caps = Caps(1);
    /// Takes the focus when tapped: a text field, a numeric field.
    pub const FOCUS: Caps = Caps(2);
    /// Takes a drag along x that starts on it or inside it.
    pub const DRAG_X: Caps = Caps(4);
    /// Takes a drag along y that starts on it or inside it: a vertical scroll area.
    pub const DRAG_Y: Caps = Caps(8);
    /// Takes a drag along either axis.
    pub const DRAG: Caps = Caps(12);

    /// Both sets together.
    #[inline]
    pub const fn union(self, other: Caps) -> Caps {
        Caps(self.0 | other.0)
    }

    /// `true` when every capability of `other` is in `self`.
    #[inline]
    pub const fn contains(self, other: Caps) -> bool {
        self.0 & other.0 == other.0
    }

    /// `true` when at least one capability of `other` is in `self`.
    #[inline]
    pub const fn intersects(self, other: Caps) -> bool {
        self.0 & other.0 != 0
    }

    /// `true` for [`Caps::NONE`].
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl BitOr for Caps {
    type Output = Caps;
    #[inline]
    fn bitor(self, rhs: Caps) -> Caps {
        self.union(rhs)
    }
}

/// The four things a pointer does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerPhase {
    /// Touched down, or a button went down.
    Down,
    /// Moved while down.
    Move,
    /// Lifted.
    Up,
    /// The system took it away (a gesture claimed it, the window lost focus). No activation, no fling.
    Cancel,
}

/// One pointer event, in the same coordinates as the tree's rectangles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointerEvent<R: Real = f32> {
    /// The pointer's number, stable from its down to its up.
    pub id: u32,
    /// What happened.
    pub phase: PointerPhase,
    /// Where.
    pub pos: Point<R>,
    /// When, in seconds from any fixed start; only differences are used.
    pub time: R,
}

/// What [`UiState`] says happened.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EventKind<R: Real = f32> {
    /// A pointer went down on a [`Caps::PRESS`] node.
    Pressed {
        /// The node that was pressed.
        node: NodeId,
    },
    /// A press that will not activate: the pointer was released elsewhere, was cancelled, or became a drag.
    PressCancelled {
        /// The node whose press was cancelled.
        node: NodeId,
    },
    /// The pointer was released over the node it pressed, without having dragged.
    Activated {
        /// The node that was activated.
        node: NodeId,
    },
    /// A touch landed on an area that was coasting after a release (see [`UiState::set_moving`]). The area stops, and the touch is a
    /// drag owned by it from the start: a `DragStart` follows at once, and nothing under the touch is pressed.
    Caught {
        /// The area that was caught.
        node: NodeId,
    },
    /// A drag began, owned by `node`; `start` is where the pointer went down.
    DragStart {
        /// The node that owns the drag.
        node: NodeId,
        /// Where the pointer went down.
        start: Point<R>,
    },
    /// The pointer moved. `delta` is the movement since the last event of this drag; the first one carries the whole distance from `start`.
    Drag {
        /// The node that owns the drag.
        node: NodeId,
        /// Where the pointer is.
        pos: Point<R>,
        /// How far it moved.
        delta: Point<R>,
    },
    /// The drag ended. `velocity` is the speed in units a second the pointer left at (zero when it rested before lifting, or when
    /// `cancelled`).
    DragEnd {
        /// The node that owned the drag.
        node: NodeId,
        /// The speed the pointer left at.
        velocity: Point<R>,
        /// `true` when the system took the pointer or the node went away, so there is no fling.
        cancelled: bool,
    },
    /// The focus moved to `node`, or was cleared.
    Focused {
        /// The node that has the focus now.
        node: Option<NodeId>,
    },
    /// The hovered node changed.
    Hovered {
        /// The node that is hovered now.
        node: Option<NodeId>,
    },
}

/// An event, and the pointer it came from (`None` for hover, and for focus or pruning done by the host).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiEvent<R: Real = f32> {
    /// The pointer's number, if one caused it.
    pub pointer: Option<u32>,
    /// What happened.
    pub kind: EventKind<R>,
}

struct Track<R: Real> {
    id: u32,
    start: Point<R>,
    /// Where the last move put the pointer; the drag's deltas are taken from it.
    last: Point<R>,
    /// The topmost interactive node the pointer went down on.
    target: Option<NodeId>,
    /// The node pressed, while the press can still activate.
    pressed: Option<NodeId>,
    /// The node that took the drag.
    owner: Option<NodeId>,
    /// The pointer went down on an interactive node, so the app's world does not get it.
    owns: bool,
    /// The pointer moved past the slop and nothing took the drag: nothing more will come of it.
    dead: bool,
    samples: [(Point<R>, R); MAX_SAMPLES],
    head: usize,
    len: usize,
}

impl<R: Real> Track<R> {
    fn new(id: u32, pos: Point<R>, time: R) -> Self {
        let mut t = Track {
            id,
            start: pos,
            last: pos,
            target: None,
            pressed: None,
            owner: None,
            owns: false,
            dead: false,
            samples: [(Point::ZERO, R::ZERO); MAX_SAMPLES],
            head: 0,
            len: 0,
        };
        t.push_sample(pos, time);
        t
    }

    fn push_sample(&mut self, pos: Point<R>, time: R) {
        let at = (self.head + self.len) % MAX_SAMPLES;
        self.samples[at] = (pos, time);
        if self.len < MAX_SAMPLES {
            self.len += 1;
        } else {
            self.head = (self.head + 1) % MAX_SAMPLES;
        }
    }

    fn sample(&self, back: usize) -> (Point<R>, R) {
        self.samples[(self.head + self.len - 1 - back) % MAX_SAMPLES]
    }

    // The speed at `now`, from the samples up to one window back from the newest.
    fn velocity(&self, now: R) -> Point<R> {
        let zero = Point::ZERO;
        let (newest_pos, newest_time) = self.sample(0);
        if now - newest_time > R::from_f32(VELOCITY_STALE) {
            return zero;
        }
        let mut oldest = (newest_pos, newest_time);
        for back in 1..self.len {
            let s = self.sample(back);
            if newest_time - s.1 > R::from_f32(VELOCITY_WINDOW) {
                break;
            }
            oldest = s;
        }
        let dt = newest_time - oldest.1;
        if dt >= R::from_f32(VELOCITY_MIN_DT) {
            Point::new((newest_pos.x - oldest.0.x) / dt, (newest_pos.y - oldest.0.y) / dt)
        } else {
            zero
        }
    }
}

/// Where the pointers are, what they pressed or dragged, what has the focus, what is hovered.
pub struct UiState<R: Real = f32> {
    slop: R,
    tracks: Vec<Track<R>>,
    hovered: Option<NodeId>,
    focused: Option<NodeId>,
    /// Areas that are coasting; a touch landing on one catches it.
    moving: Vec<NodeId>,
}

fn abs<R: Real>(v: R) -> R {
    if v < R::ZERO {
        -v
    } else {
        v
    }
}

// The nearest node from `from` upward, `from` included, that has one of `want`.
fn bubble<R: Real>(tree: &Tree<R>, from: NodeId, want: Caps) -> Option<NodeId> {
    let mut cur = Some(from);
    while let Some(id) = cur {
        if tree.caps(id).intersects(want) {
            return Some(id);
        }
        cur = tree.parent(id);
    }
    None
}

const ANY: Caps = Caps(1 | 2 | 4 | 8);

impl<R: Real> UiState<R> {
    /// A state that tells a tap from a drag by `slop`: how far a pointer may move before the press stops being a tap.
    pub fn new(slop: R) -> Self {
        UiState { slop, tracks: Vec::new(), hovered: None, focused: None, moving: Vec::new() }
    }

    /// The slop distance.
    pub fn slop(&self) -> R {
        self.slop
    }

    /// Changes the slop distance, for a screen whose unit changed.
    pub fn set_slop(&mut self, slop: R) {
        self.slop = slop;
    }

    /// Says whether `node`, a node that takes drags, is coasting after a release. A touch that lands on it, or on anything inside it, then
    /// catches it ([`EventKind::Caught`]) instead of pressing what is under the finger, so the tap that stops a fling does not press a
    /// button. A widget calls this every frame with [`crate::ScrollState::is_flinging`].
    pub fn set_moving(&mut self, node: NodeId, moving: bool) {
        let at = self.moving.iter().position(|n| *n == node);
        match (moving, at) {
            (true, None) => self.moving.push(node),
            (false, Some(i)) => {
                self.moving.swap_remove(i);
            }
            _ => {}
        }
    }

    /// `true` while `node` is marked as coasting by [`UiState::set_moving`] (and has not been removed and pruned).
    pub fn is_moving(&self, node: NodeId) -> bool {
        self.moving.contains(&node)
    }

    // The nearest area from `from` upward that is coasting and takes drags.
    fn caught_by(&self, tree: &Tree<R>, from: NodeId) -> Option<NodeId> {
        if self.moving.is_empty() {
            return None;
        }
        let mut cur = Some(from);
        while let Some(id) = cur {
            if self.moving.contains(&id) && tree.caps(id).intersects(Caps::DRAG) {
                return Some(id);
            }
            cur = tree.parent(id);
        }
        None
    }

    /// The node under the mouse that takes a press, focus or drag (as of the last [`UiState::hover`]).
    pub fn hovered(&self) -> Option<NodeId> {
        self.hovered
    }

    /// The node with the focus.
    pub fn focused(&self) -> Option<NodeId> {
        self.focused
    }

    /// `true` while the pointer is down and went down on an interactive node: the host does not give it to the app's world.
    pub fn owns(&self, pointer: u32) -> bool {
        self.track(pointer).is_some_and(|t| t.owns)
    }

    /// The node that took the pointer's drag, once there is one.
    pub fn dragging(&self, pointer: u32) -> Option<NodeId> {
        self.track(pointer).and_then(|t| t.owner)
    }

    /// The node the pointer pressed, while that press can still activate.
    pub fn pressed(&self, pointer: u32) -> Option<NodeId> {
        self.track(pointer).and_then(|t| t.pressed)
    }

    fn track(&self, id: u32) -> Option<&Track<R>> {
        self.tracks.iter().find(|t| t.id == id)
    }

    fn index(&self, id: u32) -> Option<usize> {
        self.tracks.iter().position(|t| t.id == id)
    }

    /// Takes one pointer event and appends what it caused to `out`. An event with a position or time that is not finite is ignored,
    /// except a cancel, which needs neither.
    pub fn pointer(&mut self, tree: &Tree<R>, ev: PointerEvent<R>, out: &mut Vec<UiEvent<R>>) {
        if ev.phase == PointerPhase::Cancel {
            self.cancel(ev.id, out);
            return;
        }
        if !(ev.pos.x.is_finite() && ev.pos.y.is_finite() && ev.time.is_finite()) {
            return;
        }
        match ev.phase {
            PointerPhase::Down => self.down(tree, ev, out),
            PointerPhase::Move => self.moved(tree, ev, out),
            PointerPhase::Up => self.up(tree, ev, out),
            PointerPhase::Cancel => {}
        }
    }

    fn down(&mut self, tree: &Tree<R>, ev: PointerEvent<R>, out: &mut Vec<UiEvent<R>>) {
        // A down for a pointer still tracked means its up never came: that touch is over.
        self.cancel(ev.id, out);
        if self.tracks.len() >= MAX_POINTERS {
            return;
        }
        let mut t = Track::new(ev.id, ev.pos, ev.time);
        if let Some(target) = hit_test(tree, ev.pos) {
            t.owns = true;
            t.target = Some(target);
            if let Some(node) = self.caught_by(tree, target) {
                t.owner = Some(node);
                out.push(UiEvent { pointer: Some(ev.id), kind: EventKind::Caught { node } });
                out.push(UiEvent { pointer: Some(ev.id), kind: EventKind::DragStart { node, start: ev.pos } });
            } else {
                t.pressed = bubble(tree, target, Caps::PRESS);
                if let Some(node) = t.pressed {
                    out.push(UiEvent { pointer: Some(ev.id), kind: EventKind::Pressed { node } });
                }
            }
        }
        self.tracks.push(t);
    }

    fn moved(&mut self, tree: &Tree<R>, ev: PointerEvent<R>, out: &mut Vec<UiEvent<R>>) {
        let Some(i) = self.index(ev.id) else { return };
        let slop = self.slop;
        let t = &mut self.tracks[i];
        t.push_sample(ev.pos, ev.time);
        if !t.owns || t.dead {
            t.last = ev.pos;
            return;
        }
        if let Some(node) = t.owner {
            let delta = Point::new(ev.pos.x - t.last.x, ev.pos.y - t.last.y);
            out.push(UiEvent { pointer: Some(ev.id), kind: EventKind::Drag { node, pos: ev.pos, delta } });
            t.last = ev.pos;
            return;
        }
        let total = Point::new(ev.pos.x - t.start.x, ev.pos.y - t.start.y);
        if total.x * total.x + total.y * total.y <= slop * slop {
            t.last = ev.pos;
            return;
        }
        // Past the slop: the press is not a tap any more, and the drag goes to whoever above the target takes the axis it mostly moved on.
        let want = if abs(total.x) > abs(total.y) { Caps::DRAG_X } else { Caps::DRAG_Y };
        if let Some(node) = t.pressed.take() {
            out.push(UiEvent { pointer: Some(ev.id), kind: EventKind::PressCancelled { node } });
        }
        match t.target.and_then(|n| bubble(tree, n, want)) {
            Some(node) => {
                t.owner = Some(node);
                out.push(UiEvent { pointer: Some(ev.id), kind: EventKind::DragStart { node, start: t.start } });
                out.push(UiEvent { pointer: Some(ev.id), kind: EventKind::Drag { node, pos: ev.pos, delta: total } });
            }
            None => t.dead = true,
        }
        t.last = ev.pos;
    }

    fn up(&mut self, tree: &Tree<R>, ev: PointerEvent<R>, out: &mut Vec<UiEvent<R>>) {
        let Some(i) = self.index(ev.id) else { return };
        let t = self.tracks.remove(i);
        if let Some(node) = t.owner {
            let velocity = t.velocity(ev.time);
            out.push(UiEvent { pointer: Some(ev.id), kind: EventKind::DragEnd { node, velocity, cancelled: false } });
            return;
        }
        if t.dead {
            return;
        }
        let dx = ev.pos.x - t.start.x;
        let dy = ev.pos.y - t.start.y;
        if dx * dx + dy * dy > self.slop * self.slop {
            // Not in the slop yet no move said so (the up came first): not a tap either.
            if let Some(node) = t.pressed {
                out.push(UiEvent { pointer: Some(ev.id), kind: EventKind::PressCancelled { node } });
            }
            return;
        }
        // A tap. It activates the node pressed if the pointer lifted over it, and moves the focus.
        let lifted = hit_test(tree, ev.pos);
        if let Some(node) = t.pressed {
            let kind = if lifted.and_then(|n| bubble(tree, n, Caps::PRESS)) == Some(node) {
                EventKind::Activated { node }
            } else {
                EventKind::PressCancelled { node }
            };
            out.push(UiEvent { pointer: Some(ev.id), kind });
        }
        let down_focus = t.target.and_then(|n| bubble(tree, n, Caps::FOCUS));
        let up_focus = lifted.and_then(|n| bubble(tree, n, Caps::FOCUS));
        if down_focus.is_some() && down_focus == up_focus {
            self.set_focus(down_focus, Some(ev.id), out);
        } else if t.target.and_then(|n| bubble(tree, n, Caps::PRESS | Caps::FOCUS)).is_none() {
            // A tap on nothing that takes a press or the focus: whatever had the focus lets go of it. The blank space of a scroll area is
            // such a place, though the area takes drags. A tap on a button leaves the focus, so a keypad can type into a field.
            self.set_focus(None, Some(ev.id), out);
        }
    }

    fn cancel(&mut self, id: u32, out: &mut Vec<UiEvent<R>>) {
        let Some(i) = self.index(id) else { return };
        let t = self.tracks.remove(i);
        if let Some(node) = t.owner {
            out.push(UiEvent { pointer: Some(id), kind: EventKind::DragEnd { node, velocity: Point::ZERO, cancelled: true } });
        } else if let Some(node) = t.pressed {
            out.push(UiEvent { pointer: Some(id), kind: EventKind::PressCancelled { node } });
        }
    }

    /// Ends every touch in progress as cancelled, for a window that lost focus or a host that is pausing.
    pub fn cancel_all(&mut self, out: &mut Vec<UiEvent<R>>) {
        while let Some(t) = self.tracks.first() {
            let id = t.id;
            self.cancel(id, out);
        }
    }

    fn set_focus(&mut self, node: Option<NodeId>, pointer: Option<u32>, out: &mut Vec<UiEvent<R>>) {
        if self.focused != node {
            self.focused = node;
            out.push(UiEvent { pointer, kind: EventKind::Focused { node } });
        }
    }

    /// Gives the focus to `node`, or clears it with `None`. A node that is gone or does not take the focus is ignored.
    pub fn focus(&mut self, tree: &Tree<R>, node: Option<NodeId>, out: &mut Vec<UiEvent<R>>) {
        match node {
            Some(n) if !(tree.contains(n) && tree.caps(n).contains(Caps::FOCUS)) => {}
            _ => self.set_focus(node, None, out),
        }
    }

    /// Tells the state where the mouse is, or `None` when it left the window. Touch hosts never call this. A host with a mouse calls it on
    /// moves while no button is down.
    pub fn hover(&mut self, tree: &Tree<R>, pos: Option<Point<R>>, out: &mut Vec<UiEvent<R>>) {
        let now = pos.filter(|p| p.x.is_finite() && p.y.is_finite()).and_then(|p| hit_test(tree, p)).and_then(|n| bubble(tree, n, ANY));
        if now != self.hovered {
            self.hovered = now;
            out.push(UiEvent { pointer: None, kind: EventKind::Hovered { node: now } });
        }
    }

    /// Lets go of every node that was removed from the tree: the hovered and focused ones, a press, and a drag (ended as cancelled).
    /// A host calls it once a frame, after it changed the tree.
    pub fn prune(&mut self, tree: &Tree<R>, out: &mut Vec<UiEvent<R>>) {
        self.moving.retain(|n| tree.contains(*n));
        if self.hovered.is_some_and(|n| !tree.contains(n)) {
            self.hovered = None;
            out.push(UiEvent { pointer: None, kind: EventKind::Hovered { node: None } });
        }
        if self.focused.is_some_and(|n| !tree.contains(n)) {
            self.set_focus(None, None, out);
        }
        for t in &mut self.tracks {
            if let Some(node) = t.owner.filter(|n| !tree.contains(*n)) {
                t.owner = None;
                t.dead = true;
                out.push(UiEvent { pointer: Some(t.id), kind: EventKind::DragEnd { node, velocity: Point::ZERO, cancelled: true } });
            }
            if let Some(node) = t.pressed.filter(|n| !tree.contains(*n)) {
                t.pressed = None;
                out.push(UiEvent { pointer: Some(t.id), kind: EventKind::PressCancelled { node } });
            }
        }
    }
}
