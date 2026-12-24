// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui.md, section "input.rs"
// ============================================================================
//! Pointer routing: press, activate, cancel, drag arbitration, capture, release speed, focus, hover, pruning.

use mid_ui::{layout, Caps, EventKind as K, Insets, NodeId, Point, PointerEvent, PointerPhase as P, Real, Size, Sizing, Style, Tree, UiEvent, UiState};

type S = Style<f32>;
const SLOP: f32 = 10.0;

fn style<R: Real>(x: f32, y: f32, w: f32, h: f32, interactive: bool) -> Style<R> {
    Style {
        width: Sizing::Fixed(R::from_f32(w)),
        height: Sizing::Fixed(R::from_f32(h)),
        margin: Insets::new(R::from_f32(x), R::from_f32(y), R::ZERO, R::ZERO),
        interactive,
        ..Style::default()
    }
}

struct Rig<R: Real = f32> {
    tree: Tree<R>,
    ui: UiState<R>,
    out: Vec<UiEvent<R>>,
}

impl<R: Real> Rig<R> {
    fn new() -> Self {
        Rig { tree: Tree::new(Style::default()), ui: UiState::new(R::from_f32(SLOP)), out: Vec::new() }
    }

    fn add(&mut self, parent: Option<NodeId>, x: f32, y: f32, w: f32, h: f32, caps: Caps) -> NodeId {
        let parent = parent.unwrap_or(self.tree.root());
        let id = self.tree.add_child(parent, style(x, y, w, h, true)).unwrap();
        self.tree.set_caps(id, caps);
        id
    }

    fn layout(&mut self) {
        layout::compute(&mut self.tree, Size::new(R::from_f32(400.0), R::from_f32(600.0)));
    }

    fn send(&mut self, id: u32, phase: P, x: f32, y: f32, t: f32) {
        let ev = PointerEvent { id, phase, pos: Point::new(R::from_f32(x), R::from_f32(y)), time: R::from_f32(t) };
        self.ui.pointer(&self.tree, ev, &mut self.out);
    }

    fn take(&mut self) -> Vec<(Option<u32>, K<R>)> {
        self.out.drain(..).map(|e| (e.pointer, e.kind)).collect()
    }

    fn kinds(&mut self) -> Vec<K<R>> {
        self.take().into_iter().map(|e| e.1).collect()
    }
}

fn rig() -> Rig {
    Rig::new()
}

fn p(x: f32, y: f32) -> Point<f32> {
    Point::new(x, y)
}

// A button at (10,10) 100x40.
fn one_button() -> (Rig, NodeId) {
    let mut r = rig();
    let b = r.add(None, 10.0, 10.0, 100.0, 40.0, Caps::PRESS);
    r.layout();
    (r, b)
}

// ── capabilities ────────────────────────────────────────────────────────────

#[test]
fn caps_combine_and_are_stored_on_the_node() {
    let c = Caps::PRESS | Caps::FOCUS;
    assert!(c.contains(Caps::PRESS) && c.contains(Caps::FOCUS) && !c.contains(Caps::DRAG_X));
    assert!(c.intersects(Caps::FOCUS | Caps::DRAG_Y) && !c.intersects(Caps::DRAG));
    assert!(Caps::DRAG.contains(Caps::DRAG_X) && Caps::DRAG.contains(Caps::DRAG_Y));
    assert!(Caps::NONE.is_empty() && !c.is_empty() && c.contains(Caps::NONE));
    assert_eq!(Caps::default(), Caps::NONE);

    let mut t = Tree::<f32>::new(S::default());
    let n = t.add_child(t.root(), S::default()).unwrap();
    assert_eq!(t.caps(n), Caps::NONE, "a new node takes nothing");
    assert!(t.set_caps(n, c));
    assert_eq!(t.caps(n), c);
    t.remove(n);
    assert!(!t.set_caps(n, c), "a stale id changes nothing");
    assert_eq!(t.caps(n), Caps::NONE);
}

// ── press and activate ──────────────────────────────────────────────────────

#[test]
fn a_tap_on_a_button_presses_then_activates_it() {
    let (mut r, b) = one_button();
    r.send(7, P::Down, 50.0, 30.0, 0.0);
    assert_eq!(r.take(), vec![(Some(7), K::Pressed { node: b })]);
    assert_eq!(r.ui.pressed(7), Some(b));
    r.send(7, P::Up, 50.0, 30.0, 0.05);
    assert_eq!(r.take(), vec![(Some(7), K::Activated { node: b })]);
    assert_eq!(r.ui.pressed(7), None);
}

#[test]
fn moving_inside_the_slop_still_activates() {
    let (mut r, b) = one_button();
    r.send(0, P::Down, 50.0, 30.0, 0.0);
    r.send(0, P::Move, 55.0, 33.0, 0.02);
    r.send(0, P::Move, 52.0, 28.0, 0.04);
    r.send(0, P::Up, 52.0, 28.0, 0.05);
    assert_eq!(r.kinds(), vec![K::Pressed { node: b }, K::Activated { node: b }]);
}

#[test]
fn lifting_off_the_button_cancels_the_press() {
    let mut r = rig();
    let b = r.add(None, 10.0, 10.0, 6.0, 40.0, Caps::PRESS); // narrower than the slop
    r.layout();
    r.send(0, P::Down, 13.0, 30.0, 0.0);
    r.send(0, P::Up, 19.0, 30.0, 0.05); // 6 units to the right: inside the slop, outside the button
    assert_eq!(r.kinds(), vec![K::Pressed { node: b }, K::PressCancelled { node: b }]);
}

#[test]
fn a_down_on_nothing_interactive_is_not_the_uis_and_says_nothing() {
    let (mut r, _) = one_button();
    r.send(3, P::Down, 300.0, 300.0, 0.0);
    assert!(!r.ui.owns(3), "the host gives it to the world");
    r.send(3, P::Move, 320.0, 340.0, 0.02);
    r.send(3, P::Up, 320.0, 340.0, 0.04);
    assert!(r.take().is_empty());
}

#[test]
fn a_down_on_an_interactive_node_that_takes_nothing_is_still_the_uis() {
    let mut r = rig();
    r.add(None, 0.0, 0.0, 400.0, 300.0, Caps::NONE); // a panel that only blocks the world
    r.layout();
    r.send(0, P::Down, 50.0, 50.0, 0.0);
    assert!(r.ui.owns(0));
    r.send(0, P::Up, 50.0, 50.0, 0.04);
    assert!(r.take().is_empty());
}

#[test]
fn a_press_bubbles_from_a_label_to_the_button_around_it() {
    let mut r = rig();
    let button = r.add(None, 10.0, 10.0, 100.0, 40.0, Caps::PRESS);
    let _label = r.add(Some(button), 14.0, 14.0, 40.0, 20.0, Caps::NONE); // interactive, takes nothing
    r.layout();
    r.send(0, P::Down, 20.0, 20.0, 0.0);
    r.send(0, P::Up, 20.0, 20.0, 0.03);
    assert_eq!(r.kinds(), vec![K::Pressed { node: button }, K::Activated { node: button }]);
}

#[test]
fn the_nearest_pressable_wins_over_the_one_around_it() {
    let mut r = rig();
    let outer = r.add(None, 0.0, 0.0, 200.0, 100.0, Caps::PRESS);
    let inner = r.add(Some(outer), 10.0, 10.0, 50.0, 30.0, Caps::PRESS);
    r.layout();
    r.send(0, P::Down, 20.0, 20.0, 0.0);
    r.send(0, P::Up, 20.0, 20.0, 0.03);
    assert_eq!(r.kinds(), vec![K::Pressed { node: inner }, K::Activated { node: inner }]);
    r.send(0, P::Down, 150.0, 50.0, 1.0);
    r.send(0, P::Up, 150.0, 50.0, 1.03);
    assert_eq!(r.kinds(), vec![K::Pressed { node: outer }, K::Activated { node: outer }]);
}

#[test]
fn the_later_sibling_is_pressed_where_two_overlap() {
    let mut r = rig();
    let _under = r.add(None, 0.0, 0.0, 100.0, 100.0, Caps::PRESS);
    let over = r.add(None, 20.0, 20.0, 50.0, 50.0, Caps::PRESS);
    r.layout();
    r.send(0, P::Down, 30.0, 30.0, 0.0);
    assert_eq!(r.kinds(), vec![K::Pressed { node: over }]);
}

// ── drags and who takes them ────────────────────────────────────────────────

// A vertical list (400 wide, from y=100 to 400) with a button at (10,120) and a numeric field at (10,200).
struct Scene {
    r: Rig,
    list: NodeId,
    button: NodeId,
    field: NodeId,
}

fn scene() -> Scene {
    let mut r = rig();
    let list = r.add(None, 0.0, 100.0, 400.0, 300.0, Caps::DRAG_Y);
    let button = r.add(Some(list), 10.0, 20.0, 100.0, 40.0, Caps::PRESS);
    let field = r.add(Some(list), 10.0, 100.0, 120.0, 40.0, Caps::PRESS | Caps::FOCUS | Caps::DRAG_X);
    r.layout();
    Scene { r, list, button, field }
}

#[test]
fn a_vertical_drag_that_starts_on_a_button_in_a_list_scrolls_the_list_and_cancels_the_press() {
    let Scene { mut r, list, button, .. } = scene();
    r.send(0, P::Down, 50.0, 140.0, 0.0); // the button: list y 100 + 20 .. 160
    assert_eq!(r.kinds(), vec![K::Pressed { node: button }]);
    r.send(0, P::Move, 50.0, 135.0, 0.016); // 5 inside the slop
    assert!(r.take().is_empty());
    r.send(0, P::Move, 52.0, 120.0, 0.032); // 20 up, past the slop
    let got = r.kinds();
    assert_eq!(
        got,
        vec![
            K::PressCancelled { node: button },
            K::DragStart { node: list, start: p(50.0, 140.0) },
            K::Drag { node: list, pos: p(52.0, 120.0), delta: p(2.0, -20.0) },
        ],
        "the first drag carries the whole distance from the start, so the content does not lag by the slop"
    );
    assert_eq!(r.ui.dragging(0), Some(list));
    r.send(0, P::Move, 52.0, 110.0, 0.048);
    assert_eq!(r.kinds(), vec![K::Drag { node: list, pos: p(52.0, 110.0), delta: p(0.0, -10.0) }]);
    r.send(0, P::Up, 52.0, 110.0, 0.05);
    let ends = r.kinds();
    assert!(matches!(ends.as_slice(), [K::DragEnd { node, cancelled: false, .. }] if *node == list), "{ends:?}: no Activated after a drag");
}

#[test]
fn a_numeric_field_takes_the_horizontal_drag_and_leaves_the_vertical_one_to_the_list() {
    let Scene { mut r, list, field, .. } = scene();
    // Horizontal: the field scrubs.
    r.send(0, P::Down, 40.0, 220.0, 0.0);
    r.take();
    r.send(0, P::Move, 70.0, 224.0, 0.02);
    let got = r.kinds();
    assert!(matches!(got.as_slice(), [K::PressCancelled { .. }, K::DragStart { node, .. }, K::Drag { node: n2, .. }] if *node == field && *n2 == field), "{got:?}");
    r.send(0, P::Up, 70.0, 224.0, 0.5);
    r.take();
    // Vertical: the list scrolls, the field does not take it.
    r.send(0, P::Down, 40.0, 220.0, 1.0);
    r.take();
    r.send(0, P::Move, 44.0, 190.0, 1.02);
    let got = r.kinds();
    assert!(matches!(got.as_slice(), [K::PressCancelled { .. }, K::DragStart { node, .. }, K::Drag { .. }] if *node == list), "{got:?}");
}

#[test]
fn the_axis_is_the_one_the_pointer_mostly_moved_on_when_it_passed_the_slop() {
    let Scene { mut r, list, field, .. } = scene();
    r.send(0, P::Down, 40.0, 220.0, 0.0);
    r.take();
    r.send(0, P::Move, 55.0, 205.0, 0.02); // 15 across, 15 up: a tie goes to y
    assert!(r.kinds().iter().any(|k| matches!(k, K::DragStart { node, .. } if *node == list)));
    r.send(0, P::Up, 55.0, 205.0, 0.3);
    r.take();
    r.send(0, P::Down, 40.0, 220.0, 1.0);
    r.take();
    r.send(0, P::Move, 56.0, 214.0, 1.02); // 16 across, 6 up: x
    assert!(r.kinds().iter().any(|k| matches!(k, K::DragStart { node, .. } if *node == field)));
}

#[test]
fn a_drag_nobody_takes_cancels_the_press_and_then_nothing_more_happens() {
    let mut r = rig();
    let b = r.add(None, 10.0, 10.0, 100.0, 40.0, Caps::PRESS);
    r.layout();
    r.send(0, P::Down, 50.0, 30.0, 0.0);
    r.take();
    r.send(0, P::Move, 80.0, 30.0, 0.02);
    assert_eq!(r.kinds(), vec![K::PressCancelled { node: b }]);
    r.send(0, P::Move, 90.0, 31.0, 0.04);
    r.send(0, P::Move, 50.0, 30.0, 0.06); // back over the button: still no activation
    r.send(0, P::Up, 50.0, 30.0, 0.08);
    assert!(r.take().is_empty());
}

#[test]
fn the_drag_stays_with_its_owner_after_the_pointer_leaves_it() {
    let Scene { mut r, list, .. } = scene();
    r.send(0, P::Down, 200.0, 300.0, 0.0);
    r.take();
    r.send(0, P::Move, 200.0, 270.0, 0.02);
    r.take();
    r.send(0, P::Move, 200.0, 10.0, 0.04); // far above the list
    assert_eq!(r.kinds(), vec![K::Drag { node: list, pos: p(200.0, 10.0), delta: p(0.0, -260.0) }]);
    r.send(0, P::Up, 200.0, 590.0, 0.06); // lifted far below it
    assert!(matches!(r.kinds().as_slice(), [K::DragEnd { node, .. }] if *node == list));
}

#[test]
fn a_drag_that_starts_on_nothing_interactive_belongs_to_the_world() {
    let Scene { mut r, .. } = scene();
    r.send(0, P::Down, 200.0, 500.0, 0.0);
    r.send(0, P::Move, 260.0, 540.0, 0.02);
    r.send(0, P::Up, 260.0, 540.0, 0.04);
    assert!(r.take().is_empty());
}

// ── the speed a drag leaves at ──────────────────────────────────────────────

fn fling(step: f32, dt: f32, moves: usize) -> (Rig, NodeId) {
    let mut r = rig();
    let list = r.add(None, 0.0, 0.0, 400.0, 600.0, Caps::DRAG_Y);
    r.layout();
    r.send(0, P::Down, 100.0, 500.0, 0.0);
    for i in 1..=moves {
        r.send(0, P::Move, 100.0, 500.0 + step * i as f32, dt * i as f32);
    }
    r.take();
    (r, list)
}

fn end_velocity(r: &mut Rig, y: f32, t: f32) -> Point<f32> {
    r.send(0, P::Up, 100.0, y, t);
    match r.kinds().as_slice() {
        [K::DragEnd { velocity, cancelled: false, .. }] => *velocity,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_steady_drag_leaves_at_its_speed() {
    // 8 units every 16 ms upward is 500 units a second.
    let (mut r, _) = fling(-8.0, 0.016, 10);
    let v = end_velocity(&mut r, 500.0 - 80.0, 0.17);
    assert!((v.y + 500.0).abs() < 5.0 && v.x.abs() < 0.01, "{v:?}");
}

#[test]
fn only_the_last_tenth_of_a_second_counts() {
    // Slow for a long time, then fast. Moves 30 ms apart: the last four are at 1000 units a second and the four before them at 33, so of the
    // eight samples held, the window of 100 ms reaches back to the first fast move and no further.
    let mut r = rig();
    r.add(None, 0.0, 0.0, 400.0, 600.0, Caps::DRAG_Y);
    r.layout();
    r.send(0, P::Down, 100.0, 500.0, 0.0);
    let mut y = 500.0;
    for i in 1..=10 {
        y -= 1.0;
        r.send(0, P::Move, 100.0, y, 0.03 * i as f32);
    }
    for i in 11..=14 {
        y -= 30.0;
        r.send(0, P::Move, 100.0, y, 0.03 * i as f32);
    }
    r.take();
    let v = end_velocity(&mut r, y, 0.03 * 14.0 + 0.01);
    assert!((v.y + 1000.0).abs() < 10.0, "{v:?}: the slow samples before the window are left out");
}

#[test]
fn a_finger_that_rested_before_lifting_leaves_at_zero() {
    let (mut r, _) = fling(-8.0, 0.016, 10);
    let v = end_velocity(&mut r, 420.0, 0.16 + 0.2); // 200 ms after the last move
    assert_eq!(v, Point::new(0.0, 0.0));
}

#[test]
fn two_moves_a_hair_apart_say_nothing_about_speed() {
    let mut r = rig();
    r.add(None, 0.0, 0.0, 400.0, 600.0, Caps::DRAG_Y);
    r.layout();
    r.send(0, P::Down, 100.0, 500.0, 0.0);
    r.send(0, P::Move, 100.0, 440.0, 0.0002);
    r.take();
    let v = end_velocity(&mut r, 440.0, 0.0004);
    assert_eq!(v, Point::new(0.0, 0.0));
}

#[test]
fn many_moves_do_not_overflow_the_samples() {
    let (mut r, _) = fling(-1.0, 0.004, 100); // 250 units a second, 100 moves, only 8 samples held
    let v = end_velocity(&mut r, 400.0, 0.404);
    assert!((v.y + 250.0).abs() < 3.0, "{v:?}");
}

// ── cancel and several pointers ─────────────────────────────────────────────

#[test]
fn a_cancel_during_a_press_cancels_it_and_during_a_drag_ends_it_without_speed() {
    let Scene { mut r, list, button, .. } = scene();
    r.send(0, P::Down, 50.0, 140.0, 0.0);
    r.send(0, P::Cancel, 0.0, 0.0, 0.01);
    assert_eq!(r.kinds(), vec![K::Pressed { node: button }, K::PressCancelled { node: button }]);
    r.send(0, P::Down, 200.0, 300.0, 1.0);
    r.send(0, P::Move, 200.0, 250.0, 1.016);
    r.take();
    r.send(0, P::Cancel, 0.0, 0.0, 1.03);
    assert_eq!(r.kinds(), vec![K::DragEnd { node: list, velocity: p(0.0, 0.0), cancelled: true }]);
    r.send(0, P::Up, 200.0, 250.0, 1.05);
    assert!(r.take().is_empty(), "the pointer is gone");
}

#[test]
fn cancel_all_ends_every_touch() {
    let mut r = rig();
    let a = r.add(None, 0.0, 0.0, 100.0, 100.0, Caps::PRESS);
    let b = r.add(None, 200.0, 0.0, 100.0, 100.0, Caps::PRESS);
    r.layout();
    r.send(1, P::Down, 10.0, 10.0, 0.0);
    r.send(2, P::Down, 210.0, 10.0, 0.0);
    r.take();
    let mut out = Vec::new();
    r.ui.cancel_all(&mut out);
    let nodes: Vec<NodeId> = out.iter().map(|e| match e.kind {
        K::PressCancelled { node } => node,
        other => panic!("{other:?}"),
    }).collect();
    assert_eq!(nodes, vec![a, b]);
    r.send(1, P::Up, 10.0, 10.0, 0.1);
    assert!(r.take().is_empty());
}

#[test]
fn two_fingers_press_two_buttons_independently() {
    let mut r = rig();
    let a = r.add(None, 0.0, 0.0, 100.0, 100.0, Caps::PRESS);
    let b = r.add(None, 200.0, 0.0, 100.0, 100.0, Caps::PRESS);
    r.layout();
    r.send(1, P::Down, 10.0, 10.0, 0.0);
    r.send(2, P::Down, 210.0, 10.0, 0.01);
    r.send(2, P::Up, 210.0, 10.0, 0.05);
    r.send(1, P::Up, 10.0, 10.0, 0.06);
    assert_eq!(
        r.take(),
        vec![
            (Some(1), K::Pressed { node: a }),
            (Some(2), K::Pressed { node: b }),
            (Some(2), K::Activated { node: b }),
            (Some(1), K::Activated { node: a }),
        ]
    );
}

#[test]
fn a_down_for_a_pointer_that_never_lifted_cancels_the_old_touch_first() {
    let (mut r, b) = one_button();
    r.send(0, P::Down, 50.0, 30.0, 0.0);
    r.send(0, P::Down, 60.0, 30.0, 1.0);
    assert_eq!(r.kinds(), vec![K::Pressed { node: b }, K::PressCancelled { node: b }, K::Pressed { node: b }]);
}

#[test]
fn a_sixth_pointer_is_ignored() {
    let mut r = rig();
    let a = r.add(None, 0.0, 0.0, 400.0, 400.0, Caps::PRESS);
    r.layout();
    for id in 0..6 {
        r.send(id, P::Down, 10.0 + id as f32, 10.0, 0.0);
    }
    assert_eq!(r.take().len(), 5);
    assert!(!r.ui.owns(5));
    r.send(5, P::Up, 15.0, 10.0, 0.1);
    assert!(r.take().is_empty());
    r.send(0, P::Up, 10.0, 10.0, 0.2);
    assert_eq!(r.kinds(), vec![K::Activated { node: a }]);
}

#[test]
fn events_with_a_position_or_time_that_is_not_finite_are_ignored() {
    let (mut r, b) = one_button();
    r.send(0, P::Down, f32::NAN, 30.0, 0.0);
    r.send(0, P::Down, 50.0, f32::INFINITY, 0.0);
    r.send(0, P::Down, 50.0, 30.0, f32::NAN);
    assert!(r.take().is_empty());
    r.send(0, P::Down, 50.0, 30.0, 0.0);
    r.send(0, P::Move, f32::NAN, f32::NAN, 0.01);
    r.send(0, P::Up, 50.0, 30.0, 0.02);
    assert_eq!(r.kinds(), vec![K::Pressed { node: b }, K::Activated { node: b }]);
}

// ── focus ───────────────────────────────────────────────────────────────────

// A text field (FOCUS), a button (PRESS only) and a numeric field (PRESS|FOCUS|DRAG_X).
fn focus_rig() -> (Rig, NodeId, NodeId, NodeId) {
    let mut r = rig();
    let text = r.add(None, 0.0, 0.0, 200.0, 40.0, Caps::FOCUS);
    let key = r.add(None, 0.0, 100.0, 60.0, 40.0, Caps::PRESS);
    let num = r.add(None, 0.0, 200.0, 120.0, 40.0, Caps::PRESS | Caps::FOCUS | Caps::DRAG_X);
    r.layout();
    (r, text, key, num)
}

fn tap(r: &mut Rig, x: f32, y: f32, t: f32) {
    r.send(0, P::Down, x, y, t);
    r.send(0, P::Up, x, y, t + 0.04);
}

#[test]
fn tapping_a_field_focuses_it_and_tapping_nothing_lets_go() {
    let (mut r, text, _, _) = focus_rig();
    tap(&mut r, 50.0, 20.0, 0.0);
    assert_eq!(r.kinds(), vec![K::Focused { node: Some(text) }]);
    assert_eq!(r.ui.focused(), Some(text));
    tap(&mut r, 50.0, 20.0, 1.0);
    assert!(r.take().is_empty(), "already focused: no event");
    tap(&mut r, 300.0, 400.0, 2.0); // nothing there
    assert_eq!(r.kinds(), vec![K::Focused { node: None }]);
    assert_eq!(r.ui.focused(), None);
}

#[test]
fn tapping_the_blank_space_of_a_scroll_area_lets_go_of_the_focus() {
    let mut r = rig();
    let list = r.add(None, 0.0, 0.0, 200.0, 400.0, Caps::DRAG_Y);
    let field = r.add(Some(list), 0.0, 0.0, 200.0, 40.0, Caps::FOCUS);
    r.layout();
    tap(&mut r, 50.0, 20.0, 0.0);
    assert_eq!(r.kinds(), vec![K::Focused { node: Some(field) }]);
    tap(&mut r, 50.0, 300.0, 1.0); // on the list, on none of its rows
    assert_eq!(r.kinds(), vec![K::Focused { node: None }]);
}

#[test]
fn tapping_a_button_leaves_the_focus_where_it_is_so_a_keypad_can_type_into_a_field() {
    let (mut r, text, key, _) = focus_rig();
    tap(&mut r, 50.0, 20.0, 0.0);
    r.take();
    tap(&mut r, 30.0, 120.0, 1.0);
    assert_eq!(r.kinds(), vec![K::Pressed { node: key }, K::Activated { node: key }]);
    assert_eq!(r.ui.focused(), Some(text));
}

#[test]
fn a_drag_on_a_numeric_field_scrubs_it_without_focusing_and_a_tap_focuses_it() {
    let (mut r, _, _, num) = focus_rig();
    r.send(0, P::Down, 30.0, 220.0, 0.0);
    r.send(0, P::Move, 80.0, 222.0, 0.02);
    r.send(0, P::Up, 80.0, 222.0, 0.04);
    assert_eq!(r.ui.focused(), None);
    r.take();
    tap(&mut r, 30.0, 220.0, 1.0);
    assert_eq!(r.kinds(), vec![K::Pressed { node: num }, K::Activated { node: num }, K::Focused { node: Some(num) }]);
}

#[test]
fn a_tap_that_lifts_off_the_field_does_not_focus_it() {
    let mut r = rig();
    r.add(None, 10.0, 10.0, 6.0, 40.0, Caps::FOCUS); // narrower than the slop
    r.layout();
    r.send(0, P::Down, 13.0, 30.0, 0.0);
    r.send(0, P::Up, 19.0, 30.0, 0.05); // 6 to the right: inside the slop, off the field
    assert!(r.take().is_empty());
    assert_eq!(r.ui.focused(), None);
}

#[test]
fn a_drag_that_ends_on_a_blank_area_does_not_take_the_focus_away() {
    let (mut r, text, _, _) = focus_rig();
    tap(&mut r, 50.0, 20.0, 0.0);
    r.take();
    r.send(0, P::Down, 300.0, 400.0, 1.0);
    r.send(0, P::Move, 300.0, 300.0, 1.02);
    r.send(0, P::Up, 300.0, 300.0, 1.04);
    assert!(r.take().is_empty());
    assert_eq!(r.ui.focused(), Some(text));
}

#[test]
fn the_host_can_set_and_clear_the_focus_but_only_on_a_node_that_takes_it() {
    let (mut r, text, key, _) = focus_rig();
    let mut out = Vec::new();
    r.ui.focus(&r.tree, Some(key), &mut out);
    assert!(out.is_empty() && r.ui.focused().is_none(), "a button takes no focus");
    r.ui.focus(&r.tree, Some(text), &mut out);
    assert_eq!(out, vec![UiEvent { pointer: None, kind: K::Focused { node: Some(text) } }]);
    out.clear();
    r.ui.focus(&r.tree, Some(text), &mut out);
    assert!(out.is_empty());
    r.ui.focus(&r.tree, None, &mut out);
    assert_eq!(out, vec![UiEvent { pointer: None, kind: K::Focused { node: None } }]);
}

// ── hover ───────────────────────────────────────────────────────────────────

#[test]
fn hover_reports_changes_only_and_bubbles_to_the_node_that_takes_something() {
    let mut r = rig();
    let button = r.add(None, 10.0, 10.0, 100.0, 40.0, Caps::PRESS);
    let _label = r.add(Some(button), 14.0, 14.0, 40.0, 20.0, Caps::NONE);
    let _panel = r.add(None, 200.0, 200.0, 100.0, 100.0, Caps::NONE);
    r.layout();
    let mut out = Vec::new();
    r.ui.hover(&r.tree, Some(p(20.0, 20.0)), &mut out); // over the label
    assert_eq!(out, vec![UiEvent { pointer: None, kind: K::Hovered { node: Some(button) } }]);
    out.clear();
    r.ui.hover(&r.tree, Some(p(90.0, 40.0)), &mut out); // over the button itself: same node, no event
    assert!(out.is_empty());
    r.ui.hover(&r.tree, Some(p(220.0, 220.0)), &mut out); // a panel that takes nothing: nothing hovered
    assert_eq!(out, vec![UiEvent { pointer: None, kind: K::Hovered { node: None } }]);
    out.clear();
    r.ui.hover(&r.tree, Some(p(20.0, 20.0)), &mut out);
    out.clear();
    r.ui.hover(&r.tree, None, &mut out); // the mouse left the window
    assert_eq!(out, vec![UiEvent { pointer: None, kind: K::Hovered { node: None } }]);
    assert_eq!(r.ui.hovered(), None);
}

// ── nodes that go away ──────────────────────────────────────────────────────

#[test]
fn removing_the_pressed_node_cancels_the_press_and_the_release_activates_nothing() {
    let (mut r, b) = one_button();
    r.send(0, P::Down, 50.0, 30.0, 0.0);
    r.take();
    r.tree.remove(b);
    let mut out = Vec::new();
    r.ui.prune(&r.tree, &mut out);
    assert_eq!(out, vec![UiEvent { pointer: Some(0), kind: K::PressCancelled { node: b } }]);
    r.send(0, P::Up, 50.0, 30.0, 0.05);
    assert!(r.take().is_empty());
}

#[test]
fn removing_the_drag_owner_ends_the_drag_as_cancelled_and_the_rest_of_the_touch_is_dead() {
    let Scene { mut r, list, .. } = scene();
    r.send(0, P::Down, 200.0, 300.0, 0.0);
    r.send(0, P::Move, 200.0, 250.0, 0.02);
    r.take();
    r.tree.remove(list);
    let mut out = Vec::new();
    r.ui.prune(&r.tree, &mut out);
    assert_eq!(out, vec![UiEvent { pointer: Some(0), kind: K::DragEnd { node: list, velocity: p(0.0, 0.0), cancelled: true } }]);
    r.send(0, P::Move, 200.0, 200.0, 0.04);
    r.send(0, P::Up, 200.0, 200.0, 0.06);
    assert!(r.take().is_empty());
}

#[test]
fn removing_the_focused_or_hovered_node_clears_them() {
    let (mut r, text, _, _) = focus_rig();
    tap(&mut r, 50.0, 20.0, 0.0);
    let mut out = Vec::new();
    r.ui.hover(&r.tree, Some(p(50.0, 20.0)), &mut out);
    r.take();
    out.clear();
    r.tree.remove(text);
    r.ui.prune(&r.tree, &mut out);
    assert_eq!(
        out,
        vec![
            UiEvent { pointer: None, kind: K::Hovered { node: None } },
            UiEvent { pointer: None, kind: K::Focused { node: None } },
        ]
    );
    out.clear();
    r.ui.prune(&r.tree, &mut out);
    assert!(out.is_empty(), "nothing left to let go of");
}

// ── the scalar ──────────────────────────────────────────────────────────────

#[test]
fn f64_gives_the_same_events_as_f32() {
    fn run<R: Real>() -> Vec<String> {
        let mut r = Rig::<R>::new();
        let list = r.add(None, 0.0, 100.0, 400.0, 300.0, Caps::DRAG_Y);
        let _b = r.add(Some(list), 10.0, 20.0, 100.0, 40.0, Caps::PRESS);
        r.layout();
        r.send(0, P::Down, 50.0, 140.0, 0.0);
        r.send(0, P::Move, 52.0, 120.0, 0.016);
        r.send(0, P::Move, 52.0, 100.0, 0.032);
        r.send(0, P::Up, 52.0, 100.0, 0.04);
        r.kinds().iter().map(|k| match k {
            K::Pressed { .. } => "pressed",
            K::PressCancelled { .. } => "cancelled",
            K::Activated { .. } => "activated",
            K::Caught { .. } => "caught",
            K::DragStart { .. } => "start",
            K::Drag { .. } => "drag",
            K::DragEnd { .. } => "end",
            K::Focused { .. } => "focus",
            K::Hovered { .. } => "hover",
        }.to_string()).collect()
    }
    assert_eq!(run::<f32>(), run::<f64>());
    assert_eq!(run::<f32>(), ["pressed", "cancelled", "start", "drag", "drag", "end"]);
}

// ── a long random run ───────────────────────────────────────────────────────

#[test]
fn a_long_run_of_random_touches_keeps_the_events_consistent() {
    let mut s = scene();
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut t = 0.0f32;
    let mut down = [false; 3];
    // Per pointer: what is armed.
    let mut pressed: [Option<NodeId>; 3] = [None; 3];
    let mut dragging: [Option<NodeId>; 3] = [None; 3];
    for _ in 0..4000 {
        let id = (rnd() % 3) as u32;
        let i = id as usize;
        t += (rnd() % 30) as f32 / 1000.0;
        let x = (rnd() % 440) as f32 - 20.0;
        let y = (rnd() % 640) as f32 - 20.0;
        let phase = match (down[i], rnd() % 10) {
            (false, _) => P::Down,
            (true, 0) => P::Cancel,
            (true, 1..=3) => P::Up,
            (true, _) => P::Move,
        };
        match phase {
            P::Down => down[i] = true,
            P::Up | P::Cancel => down[i] = false,
            P::Move => {}
        }
        s.r.send(id, phase, x, y, t);
        for (who, kind) in s.r.take() {
            let k = who.unwrap() as usize;
            match kind {
                K::Pressed { node } => {
                    assert!(pressed[k].is_none() && dragging[k].is_none());
                    pressed[k] = Some(node);
                }
                K::PressCancelled { node } | K::Activated { node } => {
                    assert_eq!(pressed[k].take(), Some(node), "a press ends once, on the node that was pressed");
                }
                K::DragStart { node, .. } => {
                    assert!(pressed[k].is_none(), "the press is cancelled before the drag starts");
                    assert!(dragging[k].replace(node).is_none());
                }
                K::Drag { node, .. } => assert_eq!(dragging[k], Some(node)),
                K::DragEnd { node, .. } => assert_eq!(dragging[k].take(), Some(node)),
                other => panic!("{other:?}"),
            }
        }
        if !down[i] {
            assert!(pressed[i].is_none() && dragging[i].is_none(), "nothing is left armed after an up or a cancel");
        }
    }
}

// ── catching an area that is coasting ───────────────────────────────────────

// An outer list (DRAG_Y) holding an inner list (DRAG_Y) holding a button, and a button beside them, outside both.
fn nested() -> (Rig, NodeId, NodeId, NodeId, NodeId) {
    let mut r = rig();
    let outer = r.add(None, 0.0, 0.0, 300.0, 600.0, Caps::DRAG_Y);
    let inner = r.add(Some(outer), 10.0, 100.0, 200.0, 300.0, Caps::DRAG_Y);
    let inside = r.add(Some(inner), 10.0, 20.0, 100.0, 40.0, Caps::PRESS);
    let beside = r.add(None, 320.0, 100.0, 70.0, 40.0, Caps::PRESS);
    r.layout();
    (r, outer, inner, inside, beside)
}

#[test]
fn a_touch_on_a_coasting_list_is_caught_and_the_button_under_it_is_not_pressed() {
    let (mut r, outer, _, _, _) = nested();
    r.ui.set_moving(outer, true);
    r.send(0, P::Down, 30.0, 140.0, 0.0); // on the inner button
    assert_eq!(r.kinds(), vec![K::Caught { node: outer }, K::DragStart { node: outer, start: p(30.0, 140.0) }]);
    assert!(r.ui.owns(0));
    assert_eq!(r.ui.dragging(0), Some(outer));
    assert_eq!(r.ui.pressed(0), None);
}

#[test]
fn the_nearest_coasting_area_above_the_touch_is_the_one_caught() {
    let (mut r, outer, inner, _, _) = nested();
    r.ui.set_moving(outer, true);
    r.ui.set_moving(inner, true);
    r.send(0, P::Down, 30.0, 140.0, 0.0);
    assert!(matches!(r.kinds().first(), Some(K::Caught { node }) if *node == inner));
}

#[test]
fn only_a_coasting_area_catches_and_only_a_touch_inside_it() {
    let (mut r, outer, inner, inside, beside) = nested();
    r.send(0, P::Down, 30.0, 140.0, 0.0);
    assert_eq!(r.kinds(), vec![K::Pressed { node: inside }], "nothing is coasting");
    r.send(0, P::Up, 30.0, 140.0, 0.04);
    r.take();
    r.ui.set_moving(inner, true);
    r.send(0, P::Down, 340.0, 120.0, 1.0); // beside the lists
    assert_eq!(r.kinds(), vec![K::Pressed { node: beside }], "a coasting list does not catch a touch outside it");
    r.send(0, P::Up, 340.0, 120.0, 1.04);
    r.take();
    r.ui.set_moving(inner, false);
    r.ui.set_moving(outer, false);
    r.send(0, P::Down, 30.0, 140.0, 2.0);
    assert_eq!(r.kinds(), vec![K::Pressed { node: inside }], "no longer coasting");
}

#[test]
fn marking_a_node_moving_is_idempotent_and_a_node_that_takes_no_drags_cannot_be_caught() {
    let (mut r, _, inner, inside, _) = nested();
    r.ui.set_moving(inner, true);
    r.ui.set_moving(inner, true);
    r.ui.set_moving(inner, false);
    assert!(!r.ui.is_moving(inner));
    r.send(0, P::Down, 30.0, 140.0, 0.0);
    assert_eq!(r.kinds(), vec![K::Pressed { node: inside }], "one false undoes any number of trues");
    r.send(0, P::Up, 30.0, 140.0, 0.04);
    r.take();
    r.ui.set_moving(inside, true); // a button: it takes no drag, so there is nothing to catch
    r.send(0, P::Down, 30.0, 140.0, 1.0);
    assert_eq!(r.kinds(), vec![K::Pressed { node: inside }]);
}

#[test]
fn a_caught_touch_is_a_drag_from_the_first_move_and_ends_like_one() {
    let (mut r, _, inner, _, _) = nested();
    r.ui.set_moving(inner, true);
    r.send(0, P::Down, 30.0, 300.0, 0.0);
    r.take();
    r.send(0, P::Move, 30.0, 297.0, 0.016); // 3 units: well inside the slop, and still a drag
    assert_eq!(r.kinds(), vec![K::Drag { node: inner, pos: p(30.0, 297.0), delta: p(0.0, -3.0) }]);
    r.send(0, P::Cancel, 0.0, 0.0, 0.03);
    assert_eq!(r.kinds(), vec![K::DragEnd { node: inner, velocity: p(0.0, 0.0), cancelled: true }]);
}

#[test]
fn a_catch_leaves_the_focus_alone() {
    let mut r = rig();
    let field = r.add(None, 0.0, 700.0, 200.0, 40.0, Caps::FOCUS);
    let list = r.add(None, 0.0, 0.0, 300.0, 600.0, Caps::DRAG_Y);
    let inside_field = r.add(Some(list), 10.0, 100.0, 200.0, 40.0, Caps::FOCUS);
    r.layout();
    let mut out = Vec::new();
    r.ui.focus(&r.tree, Some(field), &mut out);
    r.ui.set_moving(list, true);
    r.send(0, P::Down, 30.0, 120.0, 0.0);
    r.send(0, P::Up, 30.0, 120.0, 0.05);
    r.take();
    assert_eq!(r.ui.focused(), Some(field), "stopping a fling is not tapping {inside_field:?}");
}

#[test]
fn removed_coasting_areas_are_forgotten_by_prune() {
    let (mut r, _, inner, inside, _) = nested();
    r.ui.set_moving(inner, true);
    assert!(r.ui.is_moving(inner));
    r.tree.remove(inner);
    let mut out = Vec::new();
    r.ui.prune(&r.tree, &mut out);
    assert!(out.is_empty());
    assert!(!r.ui.is_moving(inner), "forgotten once the node is gone");
    // The slot may be reused by a new node with the same index: the old id must not catch for it.
    let again = r.add(None, 10.0, 100.0, 200.0, 300.0, Caps::DRAG_Y);
    let button = r.add(Some(again), 10.0, 20.0, 100.0, 40.0, Caps::PRESS);
    r.layout();
    r.send(0, P::Down, 30.0, 140.0, 0.0);
    assert_eq!(r.kinds(), vec![K::Pressed { node: button }]);
    let _ = inside;
}
