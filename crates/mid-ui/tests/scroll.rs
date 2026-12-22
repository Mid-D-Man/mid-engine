// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui.md, section "scroll.rs"
// ============================================================================
//! Scrolling: the offset and its range, drags, the fling, and the catch of a moving area by a new touch.

use mid_ui::{layout, Axis, Caps, EventKind as K, Insets, LazyRows, NodeId, Point, PointerEvent, PointerPhase as P, Real, ScrollState, ScrollTuning, Size, Sizing, Style, Tree, UiEvent, UiState};

fn list(content: f32, viewport: f32) -> ScrollState {
    let mut s = ScrollState::new();
    s.set_extent(content, viewport);
    s
}

fn fling_at(v_pointer: f32, offset: f32) -> ScrollState {
    let mut s = list(100_000.0, 400.0);
    s.scroll_to(offset);
    s.drag_start();
    s.drag_end(v_pointer, false);
    s
}

fn two_nodes() -> (NodeId, NodeId) {
    let mut t = Tree::<f32>::new(Style::default());
    let a = t.add_child(t.root(), Style::default()).unwrap();
    let b = t.add_child(t.root(), Style::default()).unwrap();
    (a, b)
}

// ── the range ───────────────────────────────────────────────────────────────

#[test]
fn the_extent_sets_the_range_and_pulls_the_offset_back_inside() {
    let mut s = list(1000.0, 400.0);
    assert_eq!(s.max_offset(), 600.0);
    s.scroll_to(700.0);
    assert_eq!(s.offset(), 600.0);
    s.set_extent(500.0, 400.0);
    assert_eq!(s.offset(), 100.0, "the content got shorter");
    s.set_extent(300.0, 400.0);
    assert_eq!((s.max_offset(), s.offset()), (0.0, 0.0), "everything fits");
}

#[test]
fn lengths_that_are_not_numbers_or_are_negative_count_as_zero() {
    for bad in [f32::NAN, f32::INFINITY, -50.0] {
        let mut s = list(1000.0, 400.0);
        s.scroll_to(300.0);
        s.set_extent(bad, 400.0);
        assert_eq!((s.max_offset(), s.offset()), (0.0, 0.0), "content {bad}");
        s.set_extent(1000.0, bad);
        assert_eq!(s.max_offset(), 1000.0, "viewport {bad}");
    }
}

#[test]
fn a_fling_pushing_out_of_a_shrunken_range_stops() {
    let mut s = list(100_000.0, 400.0);
    s.scroll_to(1000.0);
    s.drag_start();
    s.drag_end(-1000.0, false);
    assert!(s.is_flinging());
    s.set_extent(1200.0, 400.0); // max offset 800 < 1000
    assert_eq!(s.offset(), 800.0);
    assert!(!s.is_flinging());
}

// ── dragging ────────────────────────────────────────────────────────────────

#[test]
fn the_content_follows_the_finger() {
    let mut s = list(1000.0, 400.0);
    s.drag_start();
    s.drag(-30.0); // the finger moved up 30: the content went up, the offset grew
    assert_eq!(s.offset(), 30.0);
    s.drag(10.0);
    assert_eq!(s.offset(), 20.0);
    s.drag(500.0);
    assert_eq!(s.offset(), 0.0, "clamped at the start");
    s.drag(-5000.0);
    assert_eq!(s.offset(), 600.0, "clamped at the end");
}

#[test]
fn a_drag_that_was_not_started_or_is_not_a_number_does_nothing() {
    let mut s = list(1000.0, 400.0);
    s.drag(-30.0);
    assert_eq!(s.offset(), 0.0);
    s.drag_start();
    s.drag(f32::NAN);
    s.drag(f32::INFINITY);
    assert_eq!(s.offset(), 0.0);
    assert!(s.is_dragging());
    s.drag_end(0.0, false);
    assert!(!s.is_dragging());
}

// ── the release ─────────────────────────────────────────────────────────────

#[test]
fn a_release_flings_the_way_the_finger_was_going() {
    let up = fling_at(-1000.0, 0.0); // finger moving up, content toward the end
    assert_eq!(up.velocity(), 1000.0);
    assert!(up.is_flinging());
    let down = fling_at(1000.0, 5000.0);
    assert_eq!(down.velocity(), -1000.0);
}

#[test]
fn slow_cancelled_and_unreal_releases_do_not_fling() {
    assert!(!fling_at(-49.0, 0.0).is_flinging(), "under the minimum");
    assert!(fling_at(-51.0, 0.0).is_flinging());
    let mut s = list(100_000.0, 400.0);
    s.drag_start();
    s.drag_end(-1000.0, true);
    assert!(!s.is_flinging(), "cancelled");
    for bad in [f32::NAN, f32::INFINITY] {
        s.drag_start();
        s.drag_end(bad, false);
        assert!(!s.is_flinging(), "{bad}");
    }
}

#[test]
fn a_release_against_the_end_it_is_already_at_does_not_fling() {
    let at_start = fling_at(1000.0, 0.0); // finger down, content wants to go below the start
    assert!(!at_start.is_flinging());
    let mut s = list(1000.0, 400.0);
    s.scroll_to(600.0);
    s.drag_start();
    s.drag_end(-1000.0, false);
    assert!(!s.is_flinging(), "finger up at the end");
}

// ── the fling ───────────────────────────────────────────────────────────────

#[test]
fn a_fling_travels_about_speed_over_friction_and_then_stops() {
    let mut s = fling_at(-2000.0, 0.0);
    let mut frames = 0;
    while s.is_flinging() {
        s.step(1.0 / 60.0);
        frames += 1;
        assert!(frames < 2000, "it must stop");
    }
    // 2000 / 4 = 500, less what is left when the speed falls under 5 a second (about 5 / 4).
    assert!(s.offset() > 497.0 && s.offset() <= 500.0, "{}", s.offset());
    assert_eq!(s.velocity(), 0.0);
    assert!(!s.step(1.0 / 60.0), "nothing left to move");
}

#[test]
fn how_the_time_is_cut_into_frames_does_not_change_the_fling() {
    let mut one = fling_at(-2000.0, 0.0);
    one.step(0.5);
    let mut many = fling_at(-2000.0, 0.0);
    for _ in 0..30 {
        many.step(0.5 / 30.0);
    }
    assert!((one.offset() - many.offset()).abs() < 0.05, "{} against {}", one.offset(), many.offset());
    assert!((one.velocity() - many.velocity()).abs() < 0.5, "{} against {}", one.velocity(), many.velocity());
    // and the closed form: after 0.5 s at friction 4 the speed is 2000 * e^-2
    assert!((one.velocity() - 2000.0 * (-2.0f32).exp()).abs() < 0.5);
}

#[test]
fn a_fling_that_reaches_an_end_stops_there() {
    let mut s = list(1000.0, 400.0);
    s.scroll_to(550.0);
    s.drag_start();
    s.drag_end(-3000.0, false);
    assert!(s.step(0.1));
    assert_eq!(s.offset(), 600.0);
    assert!(!s.is_flinging());
    assert!(!s.step(0.1));
    let mut up = list(1000.0, 400.0);
    up.scroll_to(50.0);
    up.drag_start();
    up.drag_end(3000.0, false);
    up.step(0.1);
    assert_eq!((up.offset(), up.is_flinging()), (0.0, false));
}

#[test]
fn a_fling_whose_speed_falls_under_the_stop_speed_has_stopped() {
    let mut s = fling_at(-60.0, 0.0); // just over the minimum
    s.step(1.0); // 60 * e^-4 = 1.1, under 5
    assert_eq!(s.velocity(), 0.0);
    assert!(s.offset() > 0.0 && s.offset() < 15.0);
}

#[test]
fn friction_zero_coasts_at_a_constant_speed_until_the_end() {
    let mut s = ScrollState::with_tuning(ScrollTuning { friction: 0.0, ..ScrollTuning::default() });
    s.set_extent(100_000.0, 400.0);
    s.drag_start();
    s.drag_end(-500.0, false);
    s.step(1.0);
    s.step(1.0);
    assert_eq!((s.offset(), s.velocity()), (1000.0, 500.0));
}

#[test]
fn steps_with_a_dt_that_is_not_a_positive_number_change_nothing() {
    let mut s = fling_at(-1000.0, 0.0);
    for dt in [0.0, -0.016, f32::NAN, f32::INFINITY] {
        assert!(!s.step(dt), "{dt}");
        assert_eq!((s.offset(), s.velocity()), (0.0, 1000.0));
    }
}

#[test]
fn a_drag_stops_a_fling_and_the_fling_does_not_move_during_it() {
    let mut s = fling_at(-1000.0, 0.0);
    s.drag_start();
    assert_eq!(s.velocity(), 0.0);
    assert!(!s.step(0.016));
}

#[test]
fn the_wheel_and_a_jump_move_and_stop_a_fling() {
    let mut s = fling_at(-1000.0, 100.0);
    s.wheel(50.0);
    assert_eq!((s.offset(), s.is_flinging()), (150.0, false));
    s.wheel(-1000.0);
    assert_eq!(s.offset(), 0.0);
    s.wheel(f32::NAN);
    assert_eq!(s.offset(), 0.0);
    let mut j = fling_at(-1000.0, 0.0);
    j.scroll_to(250.0);
    assert_eq!((j.offset(), j.is_flinging()), (250.0, false));
    j.scroll_to(f32::NAN);
    assert_eq!(j.offset(), 250.0);
}

#[test]
fn a_catch_stops_a_fling_where_it_is() {
    let mut s = fling_at(-1000.0, 0.0);
    s.step(0.1);
    let at = s.offset();
    s.catch();
    assert!(!s.is_flinging());
    assert_eq!(s.offset(), at);
}

// ── events ──────────────────────────────────────────────────────────────────

#[test]
fn handle_uses_only_the_events_about_its_node_and_reads_the_axis_it_was_given() {
    let (n, other) = two_nodes();
    let mut s = list(1000.0, 400.0);
    let p = |x: f32, y: f32| Point::new(x, y);
    assert!(s.handle(n, Axis::Y, &K::DragStart { node: n, start: p(0.0, 0.0) }));
    assert!(s.is_dragging());
    assert!(s.handle(n, Axis::Y, &K::Drag { node: n, pos: p(0.0, 0.0), delta: p(7.0, -30.0) }));
    assert_eq!(s.offset(), 30.0, "y, not x");
    assert!(!s.handle(n, Axis::Y, &K::Drag { node: other, pos: p(0.0, 0.0), delta: p(0.0, -30.0) }), "another node's drag is not ours");
    assert_eq!(s.offset(), 30.0);
    assert!(!s.handle(n, Axis::Y, &K::Pressed { node: n }), "a press is not a scroll event");
    assert!(s.handle(n, Axis::Y, &K::DragEnd { node: n, velocity: p(900.0, -1000.0), cancelled: false }));
    assert_eq!(s.velocity(), 1000.0);
    let mut x = list(1000.0, 400.0);
    x.handle(n, Axis::X, &K::DragStart { node: n, start: p(0.0, 0.0) });
    x.handle(n, Axis::X, &K::Drag { node: n, pos: p(0.0, 0.0), delta: p(-40.0, 5.0) });
    assert_eq!(x.offset(), 40.0, "x, not y");
}

#[test]
fn a_caught_event_stops_the_fling() {
    let (n, _) = two_nodes();
    let mut s = fling_at(-1000.0, 0.0);
    assert!(s.handle(n, Axis::Y, &K::Caught { node: n }));
    assert!(!s.is_flinging());
}

// ── with the input layer ────────────────────────────────────────────────────

struct Rig {
    tree: Tree<f32>,
    ui: UiState<f32>,
    out: Vec<UiEvent<f32>>,
    list: NodeId,
    button: NodeId,
    scroll: ScrollState,
}

fn style(x: f32, y: f32, w: f32, h: f32) -> Style<f32> {
    Style {
        width: Sizing::Fixed(w),
        height: Sizing::Fixed(h),
        margin: Insets::new(x, y, 0.0, 0.0),
        interactive: true,
        ..Style::default()
    }
}

fn rig() -> Rig {
    let mut tree = Tree::new(Style::default());
    let list = tree.add_child(tree.root(), style(0.0, 0.0, 400.0, 600.0)).unwrap();
    tree.set_caps(list, Caps::DRAG_Y);
    let button = tree.add_child(list, style(10.0, 100.0, 100.0, 40.0)).unwrap();
    tree.set_caps(button, Caps::PRESS);
    layout::compute(&mut tree, Size::new(400.0, 600.0));
    let mut scroll = ScrollState::new();
    scroll.set_extent(100_000.0, 600.0);
    Rig { tree, ui: UiState::new(10.0), out: Vec::new(), list, button, scroll }
}

impl Rig {
    fn send(&mut self, phase: P, x: f32, y: f32, t: f32) -> Vec<K<f32>> {
        let ev = PointerEvent { id: 0, phase, pos: Point::new(x, y), time: t };
        self.ui.pointer(&self.tree, ev, &mut self.out);
        let kinds: Vec<K<f32>> = self.out.drain(..).map(|e| e.kind).collect();
        for k in &kinds {
            self.scroll.handle(self.list, Axis::Y, k);
        }
        kinds
    }

    // One frame: step the fling and tell the input layer whether the list is coasting.
    fn frame(&mut self, dt: f32) {
        self.scroll.step(dt);
        self.ui.set_moving(self.list, self.scroll.is_flinging());
    }

    // A fast swipe up that ends at the given time, leaving the list flinging.
    fn swipe(&mut self, t0: f32) -> f32 {
        self.send(P::Down, 200.0, 500.0, t0);
        let mut t = t0;
        let mut y = 500.0;
        for _ in 0..8 {
            t += 0.016;
            y -= 16.0; // 1000 units a second
            self.send(P::Move, 200.0, y, t);
        }
        self.send(P::Up, 200.0, y, t + 0.005);
        self.frame(0.0);
        t + 0.005
    }
}

#[test]
fn a_swipe_scrolls_and_leaves_the_list_coasting() {
    let mut r = rig();
    r.swipe(0.0);
    assert_eq!(r.scroll.offset(), 128.0, "8 moves of 16");
    assert!(r.scroll.is_flinging());
    assert!(r.scroll.velocity() > 900.0 && r.scroll.velocity() < 1100.0, "{}", r.scroll.velocity());
    let before = r.scroll.offset();
    for _ in 0..30 {
        r.frame(1.0 / 60.0);
    }
    assert!(r.scroll.offset() > before + 100.0, "it kept going");
}

#[test]
fn a_touch_on_the_coasting_list_stops_it_and_presses_nothing() {
    let mut r = rig();
    r.swipe(0.0);
    for _ in 0..10 {
        r.frame(1.0 / 60.0);
    }
    assert!(r.scroll.is_flinging());
    let at = r.scroll.offset();
    // The finger lands right on the button, which is inside the list.
    let down = r.send(P::Down, 50.0, 120.0, 2.0);
    assert_eq!(down, vec![K::Caught { node: r.list }, K::DragStart { node: r.list, start: Point::new(50.0, 120.0) }], "no Pressed");
    assert!(!r.scroll.is_flinging());
    assert_eq!(r.scroll.offset(), at, "it stopped where it was");
    r.frame(1.0 / 60.0);
    assert_eq!(r.scroll.offset(), at, "and stays");
    // The finger lifts without moving: the drag ends, with no speed, and nothing activates.
    let up = r.send(P::Up, 50.0, 120.0, 2.05);
    assert!(matches!(up.as_slice(), [K::DragEnd { velocity, cancelled: false, .. }] if *velocity == Point::new(0.0, 0.0)), "{up:?}");
    assert!(!r.scroll.is_flinging());
    r.frame(1.0 / 60.0);
    assert!(r.ui.pressed(0).is_none());
    assert_eq!(r.scroll.offset(), at);
}

#[test]
fn after_the_catch_the_same_button_can_be_tapped() {
    let mut r = rig();
    r.swipe(0.0);
    r.send(P::Down, 50.0, 120.0, 1.0); // caught
    r.send(P::Up, 50.0, 120.0, 1.05);
    r.frame(1.0 / 60.0); // not moving now: the input layer is told
    let down = r.send(P::Down, 50.0, 120.0, 2.0);
    assert_eq!(down, vec![K::Pressed { node: r.button }]);
    let up = r.send(P::Up, 50.0, 120.0, 2.04);
    assert_eq!(up, vec![K::Activated { node: r.button }]);
}

#[test]
fn a_caught_touch_that_drags_scrolls_from_where_the_list_stopped_and_can_fling_again() {
    let mut r = rig();
    r.swipe(0.0);
    r.frame(0.02);
    let at = r.scroll.offset();
    r.send(P::Down, 200.0, 500.0, 1.0);
    let mut t = 1.0;
    let mut y = 500.0;
    for _ in 0..8 {
        t += 0.016;
        y -= 16.0;
        r.send(P::Move, 200.0, y, t);
    }
    r.send(P::Up, 200.0, y, t + 0.005);
    assert_eq!(r.scroll.offset(), at + 128.0, "no slop to lose: the finger was already the list's");
    assert!(r.scroll.is_flinging());
}

#[test]
fn a_list_that_stopped_by_itself_is_not_caught() {
    let mut r = rig();
    r.swipe(0.0);
    for _ in 0..600 {
        r.frame(1.0 / 60.0);
    }
    assert!(!r.scroll.is_flinging());
    let down = r.send(P::Down, 50.0, 120.0, 20.0);
    assert_eq!(down, vec![K::Pressed { node: r.button }]);
}

// ── scalar and lists ────────────────────────────────────────────────────────

#[test]
fn f64_flings_the_same_way_as_f32() {
    fn run<R: Real>() -> (f64, f64) {
        let mut s = ScrollState::<R>::new();
        s.set_extent(R::from_f32(100_000.0), R::from_f32(400.0));
        s.drag_start();
        s.drag(R::from_f32(-100.0));
        s.drag_end(R::from_f32(-2000.0), false);
        for _ in 0..30 {
            s.step(R::from_f32(1.0 / 60.0));
        }
        (s.offset().to_f64(), s.velocity().to_f64())
    }
    let (a, av) = run::<f32>();
    let (b, bv) = run::<f64>();
    assert!((a - b).abs() < 0.1 && (av - bv).abs() < 0.1, "{a} {b} {av} {bv}");
}

#[test]
fn the_offset_tells_lazy_rows_which_rows_to_make() {
    let rows = LazyRows::new(1000, 40.0, 0.0);
    let mut s = ScrollState::new();
    s.set_extent(rows.extent(), 400.0);
    assert_eq!(rows.visible(s.offset(), 400.0), 0..10);
    s.drag_start();
    s.drag_end(-200_000.0, false); // 200000 / 4 = 50000 units of travel, more than the 39600 there are
    for _ in 0..600 {
        s.step(1.0 / 60.0);
    }
    assert_eq!(s.offset(), s.max_offset(), "it ended at the bottom");
    assert_eq!(rows.visible(s.offset(), 400.0), 990..1000);
}
