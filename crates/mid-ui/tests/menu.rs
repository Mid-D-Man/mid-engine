//! The dropdown menu: where it opens, and what a tap on it, or outside it, means.

use mid_ui::menu::place;
use mid_ui::{
    layout, Menu, MenuEvent, NodeId, Point, PointerEvent, PointerPhase, Rect, Size, Style, Tree,
    UiEvent, UiState,
};

const SCREEN: (f32, f32) = (400.0, 800.0);

fn rect(x: f32, y: f32, w: f32, h: f32) -> Rect<f32> {
    Rect { x, y, w, h }
}

fn size(w: f32, h: f32) -> Size<f32> {
    Size::new(w, h)
}

fn open(anchor: Rect<f32>, items: usize) -> (Tree<f32>, Menu) {
    let mut tree = Tree::new(Style::default());
    let root = tree.root();
    let bounds = size(SCREEN.0, SCREEN.1);
    let menu = Menu::open(&mut tree, root, anchor, bounds, items, 160.0, 40.0, 6.0).unwrap();
    layout::compute(&mut tree, bounds);
    (tree, menu)
}

fn middle(tree: &Tree<f32>, node: NodeId) -> (f32, f32) {
    let r = tree.rect(node).unwrap();
    (r.x + r.w * 0.5, r.y + r.h * 0.5)
}

/// What the menu made of a touch down at `from` and up at `to`.
fn touch(tree: &Tree<f32>, menu: &Menu, from: (f32, f32), to: (f32, f32)) -> Vec<MenuEvent> {
    let mut ui = UiState::new(10.0);
    let mut events: Vec<UiEvent<f32>> = Vec::new();
    for (phase, at, time) in [
        (PointerPhase::Down, from, 0.0),
        (PointerPhase::Move, to, 0.016),
        (PointerPhase::Up, to, 0.032),
    ] {
        let pos = Point::new(at.0, at.1);
        ui.pointer(
            tree,
            PointerEvent {
                id: 0,
                phase,
                pos,
                time,
            },
            &mut events,
        );
    }
    events
        .iter()
        .filter_map(|e| menu.on_event(&e.kind))
        .collect()
}

fn tap(tree: &Tree<f32>, menu: &Menu, at: (f32, f32)) -> Vec<MenuEvent> {
    touch(tree, menu, at, at)
}

#[test]
fn it_opens_under_the_anchor_with_the_right_edges_in_line() {
    let at = place(
        rect(300.0, 100.0, 40.0, 36.0),
        size(160.0, 200.0),
        size(400.0, 800.0),
    );
    assert_eq!(at, rect(180.0, 136.0, 160.0, 200.0));
}

#[test]
fn it_opens_over_the_anchor_when_there_is_no_room_under_it() {
    let at = place(
        rect(300.0, 700.0, 40.0, 36.0),
        size(160.0, 200.0),
        size(400.0, 800.0),
    );
    assert_eq!(at, rect(180.0, 500.0, 160.0, 200.0));
}

#[test]
fn it_stays_on_the_screen_whatever_the_anchor_and_size() {
    let screen = size(400.0, 300.0);
    for x in [-50.0, 0.0, 200.0, 390.0, 900.0] {
        for y in [-50.0, 0.0, 150.0, 290.0, 900.0] {
            for (w, h) in [(160.0, 200.0), (500.0, 500.0), (1.0, 1.0)] {
                let r = place(rect(x, y, 40.0, 36.0), size(w, h), screen);
                assert!(r.x >= 0.0 && r.y >= 0.0, "{r:?}");
                assert!(r.x + r.w <= 400.0 && r.y + r.h <= 300.0, "{r:?}");
            }
        }
    }
}

#[test]
fn a_tap_on_an_item_picks_it() {
    let (tree, menu) = open(rect(300.0, 100.0, 40.0, 36.0), 3);
    for (i, &node) in menu.items.iter().enumerate() {
        assert_eq!(
            tap(&tree, &menu, middle(&tree, node)),
            [MenuEvent::Picked(i)]
        );
    }
    let top = tree.rect(menu.items[0]).unwrap();
    assert_eq!((top.y, top.h, top.w), (142.0, 40.0, 148.0));
}

#[test]
fn a_tap_outside_dismisses_and_one_on_the_edge_of_the_frame_does_not() {
    let (tree, menu) = open(rect(300.0, 100.0, 40.0, 36.0), 3);
    assert_eq!(tap(&tree, &menu, (20.0, 700.0)), [MenuEvent::Dismissed]);
    let frame = tree.rect(menu.root).unwrap();
    assert_eq!(tap(&tree, &menu, (frame.x + 2.0, frame.y + 2.0)), []);
}

#[test]
fn a_drag_outside_does_not_dismiss() {
    let (tree, menu) = open(rect(300.0, 100.0, 40.0, 36.0), 3);
    assert_eq!(touch(&tree, &menu, (20.0, 700.0), (20.0, 600.0)), []);
}

#[test]
fn closing_takes_its_nodes_out() {
    let (mut tree, menu) = open(rect(300.0, 100.0, 40.0, 36.0), 3);
    let (scrim, root, first) = (menu.scrim, menu.root, menu.items[0]);
    menu.close(&mut tree);
    assert!(!tree.contains(scrim) && !tree.contains(root) && !tree.contains(first));
}
