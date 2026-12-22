// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui.md, section "keypad.rs"
// ============================================================================
//! The keypad: its keys in the tree, what each tells the field, and typing into a numeric field through the real input layer.

use mid_ui::{
    layout, Caps, EventKind as K, Insets, Key, Keypad, NodeId, NumberField, Point, PointerEvent, PointerPhase as P, Rect, ScrollState, Size,
    Sizing, Style, TextEvent as T, Tree, UiEvent, UiState,
};

fn key_style() -> Style<f32> {
    Style::default()
}

// A 400 x 300 keypad at (0, 200) with 10-unit gaps, in a 400 x 600 root.
fn pad() -> (Tree<f32>, Keypad) {
    let mut tree = Tree::new(Style::default());
    let root = tree.root();
    let container = Style { width: Sizing::Fixed(400.0), height: Sizing::Fixed(300.0), margin: Insets::new(0.0, 200.0, 0.0, 0.0), interactive: true, ..Style::default() };
    let pad = Keypad::new(&mut tree, root, container, key_style(), 10.0).unwrap();
    layout::compute(&mut tree, Size::new(400.0, 600.0));
    (tree, pad)
}

fn rect(tree: &Tree<f32>, n: NodeId) -> Rect<f32> {
    tree.rect(n).unwrap()
}

// ── the keys ────────────────────────────────────────────────────────────────

#[test]
fn there_are_fifteen_keys_in_reading_order_each_taking_presses() {
    let (tree, pad) = pad();
    assert_eq!(pad.keys.len(), 15);
    let order: Vec<Key> = pad.keys.iter().map(|k| k.1).collect();
    assert_eq!(
        order,
        vec![
            Key::Digit(7), Key::Digit(8), Key::Digit(9), Key::Backspace,
            Key::Digit(4), Key::Digit(5), Key::Digit(6), Key::Negate,
            Key::Digit(1), Key::Digit(2), Key::Digit(3), Key::Cancel,
            Key::Digit(0), Key::Point, Key::Done,
        ]
    );
    for (node, key) in &pad.keys {
        assert_eq!(tree.caps(*node), Caps::PRESS, "{key:?}");
        assert!(tree.style(*node).unwrap().interactive);
        assert_eq!(pad.key_of(*node), Some(*key));
        assert_eq!(pad.node_of(*key), Some(*node));
    }
    assert_eq!(pad.key_of(pad.root), None);
    for d in 0..10 {
        assert_eq!(pad.keys.iter().filter(|k| k.1 == Key::Digit(d)).count(), 1, "digit {d}");
    }
}

#[test]
fn labels_are_ascii_and_each_key_says_what_it_does() {
    let (_, pad) = pad();
    let mut seen = Vec::new();
    for (_, k) in &pad.keys {
        let l = k.label();
        assert!(!l.is_empty() && l.is_ascii(), "{k:?}");
        assert!(!seen.contains(&l), "{l} twice");
        seen.push(l);
    }
    assert_eq!(Key::Digit(7).event(), T::Insert("7".into()));
    assert_eq!(Key::Digit(0).event(), T::Insert("0".into()));
    assert_eq!(Key::Point.event(), T::Insert(".".into()));
    assert_eq!(Key::Negate.event(), T::ToggleSign);
    assert_eq!(Key::Backspace.event(), T::Backspace);
    assert_eq!(Key::Cancel.event(), T::Cancel);
    assert_eq!(Key::Done.event(), T::Commit);
    assert_eq!(Key::Digit(12).label(), "9", "a digit past 9 does not go out of range");
}

#[test]
fn the_keys_fill_the_pad_in_equal_rows_with_the_gaps_between() {
    let (tree, pad) = pad();
    let at = |k: Key| rect(&tree, pad.node_of(k).unwrap());
    let (seven, eight, four, one, zero, point, done) =
        (at(Key::Digit(7)), at(Key::Digit(8)), at(Key::Digit(4)), at(Key::Digit(1)), at(Key::Digit(0)), at(Key::Point), at(Key::Done));
    let eps = 0.01;
    // Four rows of (300 - 3 gaps of 10) / 4 = 67.5.
    assert!((seven.h - 67.5).abs() < eps && (four.h - 67.5).abs() < eps && (zero.h - 67.5).abs() < eps, "{seven:?}");
    assert!((four.y - (seven.y + seven.h + 10.0)).abs() < eps && (one.y - (four.y + four.h + 10.0)).abs() < eps);
    assert!((seven.y - 200.0).abs() < eps);
    // Four columns of (400 - 3 gaps of 10) / 4 = 92.5.
    assert!((seven.w - 92.5).abs() < eps && (eight.x - (seven.x + seven.w + 10.0)).abs() < eps);
    // The last row: 0, point, and Done twice as wide as the others, filling to the right edge.
    assert!((zero.w - point.w).abs() < eps);
    assert!((done.w - 2.0 * zero.w).abs() < eps, "{done:?} {zero:?}");
    assert!((done.x + done.w - 400.0).abs() < eps);
    for (n, _) in &pad.keys {
        let r = rect(&tree, *n);
        assert!(r.x >= -eps && r.y >= 200.0 - eps && r.x + r.w <= 400.0 + eps && r.y + r.h <= 500.0 + eps, "{r:?}");
    }
}

#[test]
fn a_keypad_cannot_be_added_under_a_node_that_is_gone() {
    let mut tree = Tree::<f32>::new(Style::default());
    let gone = tree.add_child(tree.root(), Style::default()).unwrap();
    tree.remove(gone);
    assert!(Keypad::new(&mut tree, gone, Style::default(), key_style(), 4.0).is_none());
}

#[test]
fn an_activated_key_is_a_text_event_and_nothing_else_is() {
    let (_, pad) = pad();
    let done = pad.node_of(Key::Done).unwrap();
    assert_eq!(pad.on_event(&K::<f32>::Activated { node: done }), Some(T::Commit));
    assert_eq!(pad.on_event(&K::<f32>::Pressed { node: done }), None, "pressing is not typing");
    assert_eq!(pad.on_event(&K::<f32>::PressCancelled { node: done }), None);
    assert_eq!(pad.on_event(&K::<f32>::Focused { node: Some(done) }), None);
    assert_eq!(pad.on_event(&K::<f32>::Activated { node: pad.root }), None, "the pad itself is not a key");
}

// ── typing into a field through the input layer ─────────────────────────────

struct Rig {
    tree: Tree<f32>,
    ui: UiState<f32>,
    pad: Keypad,
    field: NodeId,
    nf: NumberField,
    changes: Vec<f64>,
    out: Vec<UiEvent<f32>>,
}

fn rig() -> Rig {
    let mut tree = Tree::new(Style::default());
    let root = tree.root();
    let field = tree
        .add_child(root, Style { width: Sizing::Fixed(200.0), height: Sizing::Fixed(40.0), margin: Insets::new(10.0, 10.0, 0.0, 0.0), interactive: true, ..Style::default() })
        .unwrap();
    tree.set_caps(field, Caps::PRESS | Caps::FOCUS | Caps::DRAG_X);
    let container = Style { width: Sizing::Fixed(400.0), height: Sizing::Fixed(300.0), margin: Insets::new(0.0, 200.0, 0.0, 0.0), interactive: true, ..Style::default() };
    let pad = Keypad::new(&mut tree, root, container, key_style(), 10.0).unwrap();
    layout::compute(&mut tree, Size::new(400.0, 600.0));
    Rig { tree, ui: UiState::new(10.0), pad, field, nf: NumberField::new(25.6).with_scrub(0.1), changes: Vec::new(), out: Vec::new() }
}

impl Rig {
    // One pointer event, then everything it caused goes to the field and the keypad the way a widget would route it.
    fn send(&mut self, phase: P, x: f32, y: f32, t: f32) {
        let ev = PointerEvent { id: 0, phase, pos: Point::new(x, y), time: t };
        self.ui.pointer(&self.tree, ev, &mut self.out);
        self.route();
    }

    fn route(&mut self) {
        let events = std::mem::take(&mut self.out);
        for e in events {
            if let Some(v) = self.nf.handle(self.field, &e.kind) {
                self.changes.push(v);
            }
            if let Some(te) = self.pad.on_event(&e.kind) {
                if let Some(v) = self.nf.text_event(&te) {
                    self.changes.push(v);
                }
                // Done and Cancel end the edit: the field lets go of the focus.
                if matches!(te, T::Commit | T::Cancel) {
                    self.ui.focus(&self.tree, None, &mut self.out);
                }
            }
        }
        if !self.out.is_empty() {
            self.route();
        }
    }

    fn tap(&mut self, x: f32, y: f32, t: f32) {
        self.send(P::Down, x, y, t);
        self.send(P::Up, x, y, t + 0.04);
    }

    fn tap_field(&mut self, t: f32) {
        self.tap(50.0, 30.0, t);
    }

    fn tap_key(&mut self, k: Key, t: f32) {
        let r = rect(&self.tree, self.pad.node_of(k).unwrap());
        self.tap(r.x + r.w * 0.5, r.y + r.h * 0.5, t);
    }
}

#[test]
fn tapping_the_field_opens_the_line_and_keys_type_into_it_without_taking_the_focus() {
    let mut r = rig();
    r.tap_field(0.0);
    assert_eq!(r.ui.focused(), Some(r.field));
    assert!(r.nf.is_editing());
    assert_eq!((r.nf.display(), r.nf.selection()), ("25.60".to_string(), Some(0..5)));
    for (i, k) in [Key::Digit(7), Key::Point, Key::Digit(5)].into_iter().enumerate() {
        r.tap_key(k, 1.0 + i as f32);
        assert_eq!(r.ui.focused(), Some(r.field), "a key tap leaves the focus on the field");
    }
    assert_eq!(r.nf.display(), "7.5", "the first digit replaced the selected value");
    assert!(r.changes.is_empty(), "nothing is taken until Done");
    r.tap_key(Key::Done, 5.0);
    assert_eq!(r.changes, vec![7.5]);
    assert_eq!((r.nf.value(), r.nf.display(), r.nf.is_editing()), (7.5, "7.50".to_string(), false));
    assert_eq!(r.ui.focused(), None, "Done lets go of the focus");
}

#[test]
fn backspace_negate_and_cancel_work_on_the_line() {
    let mut r = rig();
    r.tap_field(0.0);
    r.tap_key(Key::Digit(4), 1.0);
    r.tap_key(Key::Digit(2), 2.0);
    r.tap_key(Key::Backspace, 3.0);
    assert_eq!(r.nf.display(), "4");
    r.tap_key(Key::Negate, 4.0);
    assert_eq!(r.nf.display(), "-4");
    r.tap_key(Key::Cancel, 5.0);
    assert_eq!((r.nf.value(), r.nf.display(), r.ui.focused()), (25.6, "25.60".to_string(), None));
    assert!(r.changes.is_empty());
}

#[test]
fn tapping_the_field_again_after_done_opens_it_again() {
    let mut r = rig();
    r.tap_field(0.0);
    r.tap_key(Key::Digit(3), 1.0);
    r.tap_key(Key::Done, 2.0);
    assert_eq!(r.nf.value(), 3.0);
    r.tap_field(3.0);
    assert!(r.nf.is_editing());
    assert_eq!(r.nf.display(), "3.00");
    r.tap_key(Key::Digit(9), 4.0);
    r.tap_key(Key::Done, 5.0);
    assert_eq!(r.changes, vec![3.0, 9.0]);
}

#[test]
fn tapping_the_field_again_while_typing_keeps_what_was_typed() {
    let mut r = rig();
    r.tap_field(0.0);
    r.tap_key(Key::Digit(8), 1.0);
    r.tap_field(2.0); // the field still has the focus: this is a tap on it, not a new edit
    assert_eq!(r.nf.display(), "8", "the line was not reset");
    r.tap_key(Key::Digit(1), 3.0);
    r.tap_key(Key::Done, 4.0);
    assert_eq!(r.changes, vec![81.0]);
}

#[test]
fn tapping_blank_space_takes_what_was_typed() {
    let mut r = rig();
    r.tap_field(0.0);
    r.tap_key(Key::Digit(4), 1.0);
    r.tap_key(Key::Digit(2), 2.0);
    r.tap(300.0, 100.0, 3.0); // nothing there
    assert_eq!(r.ui.focused(), None);
    assert_eq!(r.changes, vec![42.0], "losing the focus takes the line");
    assert_eq!((r.nf.value(), r.nf.is_editing()), (42.0, false));
}

#[test]
fn a_sideways_drag_on_the_field_scrubs_it_and_does_not_open_the_line() {
    let mut r = rig();
    r.send(P::Down, 50.0, 30.0, 0.0);
    r.send(P::Move, 90.0, 31.0, 0.02); // 40 across: past the slop
    r.send(P::Move, 110.0, 31.0, 0.04);
    r.send(P::Up, 110.0, 31.0, 0.05);
    assert_eq!(r.ui.focused(), None);
    assert!(!r.nf.is_editing());
    assert_eq!(r.nf.value(), 31.6, "60 units at 0.1 each");
    assert_eq!(r.changes, vec![29.6, 31.6]);
}

#[test]
fn a_vertical_drag_on_a_field_inside_a_scrolling_list_scrolls_the_list_and_leaves_the_value() {
    // The same field in a list that scrolls vertically.
    let mut tree = Tree::<f32>::new(Style::default());
    let list = tree.add_child(tree.root(), Style { width: Sizing::Fixed(400.0), height: Sizing::Fixed(600.0), interactive: true, ..Style::default() }).unwrap();
    tree.set_caps(list, Caps::DRAG_Y);
    let field = tree.add_child(list, Style { width: Sizing::Fixed(200.0), height: Sizing::Fixed(40.0), margin: Insets::new(10.0, 100.0, 0.0, 0.0), interactive: true, ..Style::default() }).unwrap();
    tree.set_caps(field, Caps::PRESS | Caps::FOCUS | Caps::DRAG_X);
    layout::compute(&mut tree, Size::new(400.0, 600.0));
    let mut ui = UiState::new(10.0);
    let mut out = Vec::new();
    let mut nf = NumberField::new(10.0);
    let mut scroll = ScrollState::new();
    scroll.set_extent(5000.0, 600.0);
    let send = |ui: &mut UiState<f32>, out: &mut Vec<UiEvent<f32>>, phase, x: f32, y: f32, t: f32| {
        ui.pointer(&tree, PointerEvent { id: 0, phase, pos: Point::new(x, y), time: t }, out);
    };
    send(&mut ui, &mut out, P::Down, 50.0, 120.0, 0.0);
    send(&mut ui, &mut out, P::Move, 52.0, 80.0, 0.02);
    send(&mut ui, &mut out, P::Move, 52.0, 60.0, 0.04);
    send(&mut ui, &mut out, P::Up, 52.0, 60.0, 0.05);
    for e in &out {
        nf.handle(field, &e.kind);
        scroll.handle(list, mid_ui::Axis::Y, &e.kind);
    }
    assert_eq!(nf.value(), 10.0, "the field did not scrub");
    assert_eq!(scroll.offset(), 60.0, "the list scrolled by the 60 the finger went up");
}

#[test]
fn a_field_with_nothing_typed_that_loses_the_focus_changes_nothing() {
    let mut r = rig();
    r.tap_field(0.0);
    r.tap(300.0, 100.0, 1.0);
    assert!(r.changes.is_empty());
    assert_eq!(r.nf.value(), 25.6);
}
