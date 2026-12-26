//! The slider, the switch, the progress bar and the dialog.

use mid_ui::{
    layout, progress_fill, progress_sweep, Caps, Dialog, EventKind, NodeId, Point, PointerEvent,
    PointerPhase, Rect, Size, Slider, Style, Toggle, Tree, UiEvent, UiState,
};

const TRACK: Rect<f32> = Rect {
    x: 100.0,
    y: 50.0,
    w: 200.0,
    h: 20.0,
};

#[test]
fn a_slider_goes_where_the_finger_is_and_stops_at_its_ends() {
    let mut s = Slider::new(0.5, 0.0, 2.0);
    assert_eq!(s.fraction(), 0.25);
    assert_eq!(s.set_at(200.0, TRACK), Some(1.0));
    assert_eq!(s.set_at(200.0, TRACK), None, "it did not move");
    assert_eq!(s.set_at(-900.0, TRACK), Some(0.0));
    assert_eq!(s.set_at(900.0, TRACK), Some(2.0));
    assert_eq!(s.set_at(f32::NAN, TRACK), None);
    assert_eq!(s.set_at(150.0, Rect { w: 0.0, ..TRACK }), None);
}

#[test]
fn a_stepped_slider_lands_on_steps_and_can_still_reach_both_ends() {
    let mut s = Slider::new(0.0, 0.0, 1.0).with_step(0.3);
    assert!(s.set(0.4));
    assert!((s.value() - 0.3).abs() < 1e-12);
    s.set(1.0);
    assert_eq!(s.value(), 1.0, "no step lands on it");
    s.set(-5.0);
    assert_eq!(s.value(), 0.0);
}

#[test]
fn a_slider_made_wrong_is_still_a_slider() {
    let s = Slider::new(5.0, 10.0, 0.0);
    assert_eq!((s.value(), s.fraction()), (5.0, 0.5));
    let s = Slider::new(f64::NAN, f64::NAN, 4.0).with_step(f64::INFINITY);
    assert_eq!((s.value(), s.fraction()), (0.0, 0.0));
    let s = Slider::new(3.0, 3.0, 3.0);
    assert_eq!((s.value(), s.fraction()), (3.0, 0.0));
}

#[test]
fn progress_fills_from_the_left_and_a_sweep_stays_on_the_track() {
    assert_eq!(progress_fill(0.25, TRACK).w, 50.0);
    for f in [-1.0, f64::NAN] {
        assert_eq!(progress_fill(f, TRACK).w, 0.0);
    }
    assert_eq!(progress_fill(7.0, TRACK).w, 200.0);
    let mut seen = 0;
    for i in -50..150 {
        let r = progress_sweep(f64::from(i) * 0.037, 1.5, TRACK);
        assert!(r.w >= 0.0 && r.x >= TRACK.x, "{r:?}");
        assert!(r.x + r.w <= TRACK.x + TRACK.w + 1e-3, "{r:?}");
        seen += u32::from(r.w > 60.0);
    }
    assert!(seen > 50, "most of the time the whole block shows");
    assert_eq!(progress_sweep(f64::NAN, 0.0, TRACK).w, 0.0);
}

fn events(tree: &Tree<f32>, path: &[(PointerPhase, f32, f32)]) -> Vec<EventKind<f32>> {
    let mut ui = UiState::new(10.0);
    let mut out: Vec<UiEvent<f32>> = Vec::new();
    for (i, &(phase, x, y)) in path.iter().enumerate() {
        let event = PointerEvent {
            id: 0,
            phase,
            pos: Point::new(x, y),
            time: i as f32 * 0.016,
        };
        ui.pointer(tree, event, &mut out);
    }
    out.into_iter().map(|e| e.kind).collect()
}

fn tap(tree: &Tree<f32>, x: f32, y: f32) -> Vec<EventKind<f32>> {
    events(
        tree,
        &[(PointerPhase::Down, x, y), (PointerPhase::Up, x, y)],
    )
}

fn one_node(caps: Caps) -> (Tree<f32>, NodeId) {
    let mut tree = Tree::new(Style::default());
    let style = Style {
        width: mid_ui::Sizing::Fixed(200.0),
        height: mid_ui::Sizing::Fixed(40.0),
        interactive: true,
        ..Style::default()
    };
    let node = tree.add_child(tree.root(), style).unwrap();
    tree.set_caps(node, caps);
    layout::compute(&mut tree, Size::new(400.0, 400.0));
    (tree, node)
}

#[test]
fn a_slider_follows_taps_and_drags_of_its_node() {
    let (tree, node) = one_node(Caps::PRESS | Caps::DRAG_X);
    let track = tree.rect(node).unwrap();
    let mut s = Slider::new(0.0, 0.0, 100.0);
    for kind in tap(&tree, 50.0, 20.0) {
        s.on_event(node, &kind, track, 50.0);
    }
    assert_eq!(s.value(), 25.0);
    let drag = [
        (PointerPhase::Down, 50.0, 20.0),
        (PointerPhase::Move, 150.0, 22.0),
        (PointerPhase::Up, 150.0, 22.0),
    ];
    for kind in events(&tree, &drag) {
        s.on_event(node, &kind, track, 0.0);
    }
    assert_eq!(s.value(), 75.0);
}

#[test]
fn a_switch_flips_on_each_tap_of_its_node() {
    let (tree, node) = one_node(Caps::PRESS);
    let mut t = Toggle::new(false);
    for expected in [true, false] {
        let said: Vec<bool> = tap(&tree, 20.0, 20.0)
            .iter()
            .filter_map(|k| t.on_event(node, k))
            .collect();
        assert_eq!(said, [expected]);
    }
    assert!(tap(&tree, 300.0, 300.0)
        .iter()
        .all(|k| t.on_event(node, k).is_none()));
}

#[test]
fn a_dialog_is_in_the_middle_and_only_its_buttons_say_anything() {
    let mut tree = Tree::new(Style::default());
    let root = tree.root();
    let bounds = Size::new(400.0, 800.0);
    let d = Dialog::open(
        &mut tree,
        root,
        bounds,
        Size::new(300.0, 200.0),
        2,
        44.0,
        10.0,
    )
    .unwrap();
    layout::compute(&mut tree, bounds);
    let frame = tree.rect(d.root).unwrap();
    assert_eq!(
        (frame.x, frame.y, frame.w, frame.h),
        (50.0, 300.0, 300.0, 200.0)
    );
    let (a, b) = (
        tree.rect(d.buttons[0]).unwrap(),
        tree.rect(d.buttons[1]).unwrap(),
    );
    assert_eq!((a.x, a.y, a.w, a.h), (60.0, 446.0, 135.0, 44.0));
    assert_eq!(b.x, 205.0);
    let said = |x, y| -> Vec<usize> {
        tap(&tree, x, y)
            .iter()
            .filter_map(|k| d.on_event(k))
            .collect()
    };
    assert_eq!(said(61.0, 447.0), [0]);
    assert_eq!(said(300.0, 470.0), [1]);
    assert!(
        said(60.0, 310.0).is_empty(),
        "the frame is not a way to dismiss it"
    );
    assert!(said(5.0, 5.0).is_empty(), "nor is what is outside");
    let (scrim, first) = (d.scrim, d.buttons[0]);
    d.close(&mut tree);
    assert!(!tree.contains(scrim) && !tree.contains(first));
}
