//! The editor through its public interface, as a host uses it.

use mid_editor::camera::{Area, Perspective};
use mid_editor::paint::{KIND_LINE, KIND_POP_CLIP, KIND_PUSH_CLIP, KIND_RECT, KIND_TEXT};
use mid_editor::text::TextMeasure;
use mid_editor::{Editor, FixedWidth, Mode, Phase, Tab};

const W: f32 = 1080.0;
const H: f32 = 2408.0;

fn editor(w: f32, h: f32) -> Editor {
    let mut e = Editor::new(w, h, Box::new(FixedWidth(0.5)));
    e.frame(0.016);
    e
}

/// The top-left corner and the size of the first text item that reads `s`.
fn find_text(e: &Editor, s: &str) -> Option<(f32, f32, f32)> {
    let p = e.paint();
    p.items
        .iter()
        .find(|i| i.kind == KIND_TEXT && p.text_of(i) == Some(s))
        .map(|i| (i.a, i.b, i.extra))
}

fn tap(e: &mut Editor, x: f32, y: f32) {
    e.pointer(Phase::Down, 0, x, y);
    e.frame(0.016);
    e.pointer(Phase::Up, 0, x, y);
    e.frame(0.016);
}

fn tap_text(e: &mut Editor, s: &str) {
    let (x, y, size) = find_text(e, s).unwrap_or_else(|| panic!("no text {s:?} on screen"));
    tap(e, x + 4.0, y + size * 0.5);
}

fn drag(e: &mut Editor, from: (f32, f32), to: (f32, f32)) {
    e.pointer(Phase::Down, 0, from.0, from.1);
    let steps = 6;
    for i in 1..=steps {
        let t = i as f32 / steps as f32;
        e.pointer(
            Phase::Move,
            0,
            from.0 + (to.0 - from.0) * t,
            from.1 + (to.1 - from.1) * t,
        );
        e.frame(0.016);
    }
    e.pointer(Phase::Up, 0, to.0, to.1);
    e.frame(0.016);
}

/// Every box's world position, in a fixed order.
fn positions(e: &Editor) -> Vec<(u64, [f32; 3])> {
    let mut v: Vec<(u64, [f32; 3])> = e
        .world()
        .drawables()
        .iter()
        .map(|d| (d.entity.as_ffi(), d.center()))
        .collect();
    v.sort_by_key(|(id, _)| *id);
    v
}

/// The numbers of the `Cube.NNN` rows on screen.
fn visible_cube_numbers(e: &Editor) -> Vec<usize> {
    texts(e)
        .iter()
        .filter_map(|s| s.strip_prefix("Cube."))
        .filter_map(|n| n.parse().ok())
        .collect()
}

/// Drags up (or down) in the panel `times` times, hard enough to cross many rows.
fn scroll_panel(e: &mut Editor, up: bool, times: usize) {
    let panel = e.areas().panel;
    let (a, b) = (panel.y + panel.h - 60.0, panel.y + 60.0);
    let (from, to) = if up { (a, b) } else { (b, a) };
    for _ in 0..times {
        drag(e, (panel.x + 200.0, from), (panel.x + 200.0, to));
        settle(e);
    }
}

/// Lets a list that was flung come to rest.
fn settle(e: &mut Editor) {
    for _ in 0..150 {
        e.frame(0.016);
    }
}

fn texts(e: &Editor) -> Vec<String> {
    let p = e.paint();
    p.items
        .iter()
        .filter_map(|i| p.text_of(i).map(str::to_string))
        .collect()
}

#[test]
fn portrait_stacks_top_bar_viewport_tabs_and_panel_as_cards_with_a_gap_and_a_status_bar_below() {
    let e = editor(W, H);
    let a = e.areas();
    let g = 6.0 * e.unit();
    assert!((a.top.y - g).abs() < 0.01, "the window's padding above the top bar");
    for (above, below) in [(a.top, a.viewport), (a.viewport, a.tabs), (a.tabs, a.panel), (a.panel, a.status)] {
        assert!((above.y + above.h + g - below.y).abs() < 0.01, "a gap of one unit step between {above:?} and {below:?}");
    }
    assert!((a.status.y + a.status.h + g - H).abs() < 0.01, "the window's padding below the status bar");
    assert!(
        a.viewport.h > a.panel.h,
        "the viewport is the larger of the two"
    );
    for r in [a.top, a.viewport, a.tabs, a.panel, a.status] {
        assert!((r.x - g).abs() < 0.01 && (r.w - (W - 2.0 * g)).abs() < 0.01, "{r:?} stands in by the padding on both sides");
    }
    assert!((e.unit() - W / 411.0).abs() < 1e-4);
}

#[test]
fn landscape_puts_the_viewport_beside_the_panel() {
    let e = editor(H, W);
    let a = e.areas();
    let g = 6.0 * e.unit();
    assert!((a.viewport.x - g).abs() < 0.01, "the window's padding at the left");
    assert!((a.panel.x - (a.viewport.x + a.viewport.w + g)).abs() < 0.01, "a gap between the viewport and the panel");
    assert!(a.panel.x == a.tabs.x);
    assert!((a.tabs.y + a.tabs.h + g - a.panel.y).abs() < 0.01);
    assert!((a.viewport.y - (a.top.y + a.top.h + g)).abs() < 0.01);
    assert!((a.status.y + a.status.h + g - W).abs() < 0.01, "the status bar runs under both columns, at the bottom");
    assert!((a.status.x - g).abs() < 0.01 && (a.status.w - (H - 2.0 * g)).abs() < 0.01);
}

#[test]
fn resizing_rebuilds_the_layout_and_bad_sizes_are_ignored() {
    let mut e = editor(W, H);
    e.resize(H, W);
    assert!(e.areas().viewport.w > e.areas().viewport.h * 0.5);
    let unit = e.unit();
    for bad in [
        (0.0, 10.0),
        (10.0, -1.0),
        (f32::NAN, 10.0),
        (10.0, f32::INFINITY),
    ] {
        e.resize(bad.0, bad.1);
    }
    assert_eq!(e.size(), (H, W));
    assert_eq!(e.unit(), unit);
}

#[test]
fn a_bad_initial_size_falls_back_to_a_phone_sized_screen() {
    let e = Editor::new(0.0, f32::NAN, Box::new(FixedWidth(0.5)));
    assert_eq!(e.size(), (411.0, 891.0));
}

#[test]
fn the_top_bar_and_tab_strip_show_their_labels() {
    let e = editor(W, H);
    let t = texts(&e);
    for want in [
        "Edit",
        "Play",
        "3D",
        "2D",
        "Hierarchy",
        "Inspector",
        "Project",
        "Console",
    ] {
        assert!(t.iter().any(|s| s == want), "missing {want}: {t:?}");
    }
}

#[test]
fn tapping_a_tab_switches_the_panel() {
    let mut e = editor(W, H);
    assert_eq!(e.tab(), Tab::Hierarchy);
    tap_text(&mut e, "Inspector");
    assert_eq!(e.tab(), Tab::Inspector);
    assert!(texts(&e).iter().any(|s| s == "Nothing selected."));
    tap_text(&mut e, "Project");
    assert_eq!(e.tab(), Tab::Project);
    assert!(texts(&e).iter().any(|s| s.contains("demo.scene")));
    tap_text(&mut e, "Console");
    assert_eq!(e.tab(), Tab::Console);
    assert!(texts(&e).iter().any(|s| s.starts_with("fps ")));
    tap_text(&mut e, "Hierarchy");
    assert_eq!(e.tab(), Tab::Hierarchy);
}

#[test]
fn the_hierarchy_lists_the_cubes_and_a_tap_on_a_row_selects_it() {
    let mut e = editor(W, H);
    assert!(texts(&e).iter().any(|s| s == "Cube.002"));
    tap_text(&mut e, "Cube.002");
    assert_eq!(e.selected(), e.world().find("Cube.002"));
    tap_text(&mut e, "Inspector");
    let t = texts(&e);
    assert!(t.iter().any(|s| s.starts_with("Cube.002  #")), "{t:?}");
    for want in ["LocalTransform", "translation", "rotation", "scale"] {
        assert!(t.iter().any(|s| s == want), "{want} in {t:?}");
    }
}

#[test]
fn a_list_that_does_not_fit_has_a_scrollbar_and_one_that_fits_has_none() {
    // The bar is 3 units wide at the right edge of the panel.
    fn bar(e: &Editor) -> Option<(f32, f32)> {
        let (u, panel) = (e.unit(), e.areas().panel);
        e.paint()
            .items
            .iter()
            .find(|i| {
                i.kind == KIND_RECT
                    && (i.c - 3.0 * u).abs() < 0.01
                    && (i.a - (panel.x + panel.w - 5.0 * u)).abs() < 0.01
            })
            .map(|i| (i.b, i.d))
    }
    let mut e = editor(W, H);
    tap_text(&mut e, "Console");
    tap_text(&mut e, "1000");
    tap_text(&mut e, "Hierarchy");
    let (top, len) = bar(&e).expect("1000 rows do not fit");
    scroll_panel(&mut e, true, 1);
    let (after, same) = bar(&e).unwrap();
    assert!(after > top && same == len, "it moves down and keeps its length");
    tap_text(&mut e, "Project");
    assert!(bar(&e).is_none());
}

#[test]
fn tapping_a_cube_in_the_viewport_selects_it_and_tapping_empty_space_clears_it() {
    let mut e = editor(W, H);
    let vp = e.areas().viewport;
    let cam = Perspective::new(&e.viewport().orbit, vp);
    let target = e.world().find("Cube.005").unwrap();
    let (c, _) = cam.project(e.world().position_of(target).unwrap()).unwrap();
    tap(&mut e, c[0], c[1]);
    assert!(e.selected().is_some(), "a cube was under the finger");
    tap(&mut e, vp.x + 3.0, vp.y + vp.h - 3.0);
    assert_eq!(e.selected(), None);
}

#[test]
fn a_drag_in_the_viewport_orbits_and_a_drag_in_the_panel_does_not() {
    let mut e = editor(W, H);
    let yaw = e.viewport().orbit.yaw;
    let vp = e.areas().viewport;
    drag(
        &mut e,
        (vp.x + 100.0, vp.y + 300.0),
        (vp.x + 400.0, vp.y + 300.0),
    );
    assert_ne!(e.viewport().orbit.yaw, yaw);

    let yaw = e.viewport().orbit.yaw;
    let panel = e.areas().panel;
    drag(
        &mut e,
        (panel.x + 100.0, panel.y + 300.0),
        (panel.x + 500.0, panel.y + 300.0),
    );
    assert_eq!(e.viewport().orbit.yaw, yaw);
}

#[test]
fn a_drag_that_starts_in_the_viewport_keeps_orbiting_when_it_leaves_it() {
    let mut e = editor(W, H);
    let yaw = e.viewport().orbit.yaw;
    let vp = e.areas().viewport;
    drag(
        &mut e,
        (vp.x + 500.0, vp.y + vp.h - 20.0),
        (vp.x + 800.0, vp.y + vp.h + 400.0),
    );
    assert_ne!(e.viewport().orbit.yaw, yaw);
}

#[test]
fn two_fingers_zoom_the_viewport() {
    let mut e = editor(W, H);
    let d = e.viewport().orbit.dist;
    let vp = e.areas().viewport;
    let (cx, cy) = (vp.x + vp.w * 0.5, vp.y + vp.h * 0.5);
    e.pointer(Phase::Down, 0, cx - 100.0, cy);
    e.pointer(Phase::Down, 1, cx + 100.0, cy);
    e.pointer(Phase::Move, 1, cx + 300.0, cy);
    e.frame(0.016);
    e.pointer(Phase::Up, 1, cx + 300.0, cy);
    e.pointer(Phase::Up, 0, cx - 100.0, cy);
    assert!(e.viewport().orbit.dist < d, "fingers apart moves in");
}

#[test]
fn the_2d_button_switches_to_a_top_down_view_and_3d_switches_back() {
    let mut e = editor(W, H);
    let lines_3d = e.paint().items.len();
    tap_text(&mut e, "2D");
    assert!(e.viewport().mode2d);
    assert_ne!(e.paint().items.len(), lines_3d);
    let scale = e.viewport().ortho.scale;
    let vp = e.areas().viewport;
    let (cx, cy) = (vp.x + vp.w * 0.5, vp.y + vp.h * 0.5);
    e.pointer(Phase::Down, 0, cx - 100.0, cy);
    e.pointer(Phase::Down, 1, cx + 100.0, cy);
    e.pointer(Phase::Move, 1, cx + 300.0, cy);
    assert!(e.viewport().ortho.scale > scale);
    e.pointer(Phase::Up, 1, cx + 300.0, cy);
    e.pointer(Phase::Up, 0, cx - 100.0, cy);
    tap_text(&mut e, "3D");
    assert!(!e.viewport().mode2d);
}

#[test]
fn play_mode_moves_the_world_and_edit_mode_puts_it_back() {
    let mut e = editor(W, H);
    let rest = positions(&e);
    tap_text(&mut e, "Play");
    assert_eq!(e.mode(), Mode::Play);
    for _ in 0..30 {
        e.frame(0.033);
    }
    let moved = positions(&e);
    assert_ne!(rest, moved);
    tap_text(&mut e, "Edit");
    assert_eq!(e.mode(), Mode::Edit);
    let back = positions(&e);
    assert_eq!(rest, back);
    e.frame(0.5);
    let still = positions(&e);
    assert_eq!(rest, still, "edit mode does not step the world");
}

#[test]
fn the_console_chips_change_the_cube_count_and_clear_the_selection() {
    let mut e = editor(W, H);
    tap_text(&mut e, "Cube.001");
    assert_eq!(e.selected(), e.world().find("Cube.001"));
    tap_text(&mut e, "Console");
    for n in [200usize, 5000, 12] {
        tap_text(&mut e, &n.to_string());
        assert_eq!(e.world().box_count(), n);
        assert_eq!(e.selected(), None);
    }
}

#[test]
fn the_console_shows_statistics_and_the_log_after_frames() {
    let mut e = editor(W, H);
    tap_text(&mut e, "Play");
    tap_text(&mut e, "Console");
    for _ in 0..60 {
        e.frame(0.020);
    }
    let t = texts(&e);
    assert!(t.iter().any(|s| s.starts_with("fps 50.0")), "{t:?}");
    assert!(t.iter().any(|s| s.starts_with("screen 1080 x 2408")));
    assert!(t.iter().any(|s| s.starts_with("touch: tap")));
    assert!(
        t.iter().any(|s| s == "mode Play"),
        "the log shows the last actions: {t:?}"
    );
}

#[test]
fn the_version_text_is_shown_when_it_fits_and_never_longer_than_24_characters() {
    let mut e = editor(W, H);
    e.set_version("1.2.3");
    e.frame(0.016);
    assert!(texts(&e).iter().any(|s| s == "v1.2.3"));

    e.set_version(&"x".repeat(40));
    e.frame(0.016);
    let long = texts(&e).into_iter().find(|s| s.starts_with("vx"));
    assert!(
        long.map(|s| s.len() <= 25).unwrap_or(true),
        "kept to 24 characters or left out"
    );
    assert!(!texts(&e).iter().any(|s| s.contains(&"x".repeat(25))));
}

#[test]
fn cancelling_pointers_lets_the_next_touch_tap() {
    let mut e = editor(W, H);
    let vp = e.areas().viewport;
    e.pointer(Phase::Down, 0, vp.x + 50.0, vp.y + 50.0);
    e.pointer(Phase::Down, 1, vp.x + 90.0, vp.y + 50.0);
    e.cancel_pointers();
    tap_text(&mut e, "Console");
    assert_eq!(e.tab(), Tab::Console);
}

#[test]
fn every_text_item_fits_on_the_screen_in_every_tab_and_orientation() {
    let m = FixedWidth(0.5);
    for (w, h) in [(W, H), (H, W), (411.0, 891.0), (320.0, 480.0)] {
        let mut e = editor(w, h);
        for tab in ["Hierarchy", "Inspector", "Project", "Console"] {
            tap_text(&mut e, tab);
            let p = e.paint();
            for i in p.items.iter().filter(|i| i.kind == KIND_TEXT) {
                let s = p.text_of(i).unwrap();
                assert!(
                    i.a >= -0.5 && i.a + m.width(s, i.extra) <= w + 0.5,
                    "{w}x{h} {tab}: {s:?} at {} width {}",
                    i.a,
                    m.width(s, i.extra)
                );
            }
        }
    }
}

#[test]
fn paint_lists_are_always_finite_balanced_and_valid_utf8() {
    for (w, h) in [
        (W, H),
        (H, W),
        (1.0, 1.0),
        (50.0, 3000.0),
        (10_000.0, 10_000.0),
    ] {
        let mut e = editor(w, h);
        let mut rng = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f32 / (1u64 << 53) as f32
        };
        for step in 0..400 {
            let phase = match (next() * 4.0) as u32 {
                0 => Phase::Down,
                1 => Phase::Move,
                2 => Phase::Up,
                _ => Phase::Cancel,
            };
            e.pointer(
                phase,
                (next() * 6.0) as i32,
                next() * w * 1.2 - 0.1 * w,
                next() * h * 1.2 - 0.1 * h,
            );
            if step % 50 == 0 {
                e.resize(w * (0.5 + next()), h * (0.5 + next()));
            }
            e.frame(next() * 0.05);
            let p = e.paint();
            let mut depth = 0i32;
            for i in &p.items {
                assert!(
                    [i.a, i.b, i.c, i.d, i.extra].iter().all(|v| v.is_finite()),
                    "{i:?}"
                );
                if i.kind == KIND_PUSH_CLIP {
                    depth += 1;
                }
                if i.kind == KIND_POP_CLIP {
                    depth -= 1;
                    assert!(depth >= 0, "a pop with no push");
                }
                if i.kind == KIND_TEXT {
                    assert!(p.text_of(i).is_some());
                }
            }
            assert_eq!(depth, 0, "clips are balanced");
        }
    }
}

#[test]
fn odd_frame_times_do_not_break_anything() {
    let mut e = editor(W, H);
    tap_text(&mut e, "Play");
    for dt in [f32::NAN, -1.0, f32::INFINITY, 0.0, 1.0e9, 0.016] {
        e.frame(dt);
    }
    assert!(e
        .paint()
        .items
        .iter()
        .all(|i| i.a.is_finite() && i.b.is_finite()));
    assert!(positions(&e)
        .iter()
        .all(|(_, p)| p.iter().all(|v| v.is_finite())));
}

#[test]
fn a_big_scene_still_paints_in_a_bounded_number_of_items() {
    let mut e = editor(W, H);
    tap_text(&mut e, "Console");
    tap_text(&mut e, "5000");
    e.frame(0.016);
    let n = e.paint().items.len();
    assert!(n < 5000 * 12 + 500, "{n}");
    assert!(e.stats().core_ms() >= 0.0);
}

#[test]
fn the_area_helper_matches_what_the_editor_reports() {
    let e = editor(W, H);
    let a = e.areas();
    let _ = Area {
        x: a.viewport.x,
        y: a.viewport.y,
        w: a.viewport.w,
        h: a.viewport.h,
    };
    assert!(a.viewport.contains(a.viewport.x + 1.0, a.viewport.y + 1.0));
}

#[test]
fn children_are_indented_under_their_parent_in_the_hierarchy() {
    let e = editor(W, H);
    let root = find_text(&e, "Cube").expect("the root row");
    let child = find_text(&e, "Cube.001").expect("a child row");
    let grandchild = find_text(&e, "Cube.003").expect("a grandchild row");
    assert!(child.0 > root.0, "{child:?} vs {root:?}");
    assert!(grandchild.0 > child.0, "{grandchild:?} vs {child:?}");
}

#[test]
fn dragging_in_the_hierarchy_scrolls_it_and_dragging_back_returns() {
    let mut e = editor(W, H);
    tap_text(&mut e, "Console");
    tap_text(&mut e, "1000");
    tap_text(&mut e, "Hierarchy");
    assert!(find_text(&e, "Cube").is_some());
    assert!(visible_cube_numbers(&e).iter().all(|n| *n < 20));
    let yaw = e.viewport().orbit.yaw;

    scroll_panel(&mut e, true, 12);
    assert!(
        find_text(&e, "Cube").is_none(),
        "the first row scrolled away"
    );
    assert!(
        visible_cube_numbers(&e).iter().any(|n| *n >= 30),
        "{:?}",
        visible_cube_numbers(&e)
    );
    assert_eq!(e.viewport().orbit.yaw, yaw, "a panel drag never orbits");
    scroll_panel(&mut e, false, 12);
    assert!(find_text(&e, "Cube").is_some(), "back at the top");
}

#[test]
fn the_hierarchy_stops_scrolling_at_the_last_row() {
    let mut e = editor(W, H);
    tap_text(&mut e, "Console");
    tap_text(&mut e, "200");
    tap_text(&mut e, "Hierarchy");
    scroll_panel(&mut e, true, 80);
    assert!(
        find_text(&e, "Cube.199").is_some(),
        "the last row is reachable"
    );
    assert!(
        texts(&e).iter().all(|s| !s.starts_with("+ ")),
        "nothing is left below the last row"
    );
    scroll_panel(&mut e, true, 5);
    assert!(
        find_text(&e, "Cube.199").is_some(),
        "scrolling further stays put"
    );
}

#[test]
fn tapping_a_row_after_scrolling_selects_that_row() {
    let mut e = editor(W, H);
    tap_text(&mut e, "Console");
    tap_text(&mut e, "200");
    tap_text(&mut e, "Hierarchy");
    scroll_panel(&mut e, true, 10);
    // The last row in sight may be cut by the foot of the panel.
    let n = visible_cube_numbers(&e).iter().max().unwrap() - 1;
    let name = format!("Cube.{n:03}");
    tap_text(&mut e, &name);
    assert_eq!(e.selected(), e.world().find(&name));
}

#[test]
fn the_inspector_shows_the_selected_entitys_components_and_scrolls() {
    let mut e = editor(W, H);
    tap_text(&mut e, "Cube.003");
    tap_text(&mut e, "Inspector");
    let t = texts(&e);
    assert!(t.iter().any(|s| s == "LocalTransform"), "{t:?}");
    assert!(
        t.iter().all(|s| s != "Bob"),
        "the last component starts off screen"
    );
    // Cube.003 hangs under Cube.002 and the inspector says so by name.
    scroll_panel(&mut e, true, 4);
    let t = texts(&e);
    assert!(t.iter().any(|s| s == "Name"), "{t:?}");
    assert!(t.iter().any(|s| s == "Cube.002"), "{t:?}");
    assert!(t.iter().any(|s| s == "Bob"), "{t:?}");
    scroll_panel(&mut e, false, 4);
    assert!(texts(&e).iter().any(|s| s == "LocalTransform"));
}

#[test]
fn switching_tabs_puts_the_scroll_back_at_the_top() {
    let mut e = editor(W, H);
    tap_text(&mut e, "Console");
    tap_text(&mut e, "200");
    tap_text(&mut e, "Hierarchy");
    scroll_panel(&mut e, true, 10);
    assert!(find_text(&e, "Cube").is_none());
    tap_text(&mut e, "Project");
    tap_text(&mut e, "Hierarchy");
    assert!(find_text(&e, "Cube").is_some());
}

#[test]
fn the_selection_survives_play_and_the_console_says_what_was_restored() {
    let mut e = editor(W, H);
    tap_text(&mut e, "Cube.002");
    let chosen = e.selected();
    assert!(chosen.is_some());
    tap_text(&mut e, "Play");
    for _ in 0..20 {
        e.frame(0.033);
    }
    tap_text(&mut e, "Edit");
    assert_eq!(e.selected(), chosen);
    tap_text(&mut e, "Console");
    let t = texts(&e);
    assert!(
        t.iter().any(|s| s.starts_with("restored 12 entities")),
        "{t:?}"
    );
}

#[test]
fn changing_the_cube_count_while_playing_keeps_playing_and_edit_still_restores() {
    let mut rest: Vec<(u64, [f32; 3])> = mid_editor::world::EditorWorld::demo(200)
        .drawables()
        .iter()
        .map(|d| (d.entity.as_ffi(), d.center()))
        .collect();
    rest.sort_by_key(|(id, _)| *id);
    let mut e = editor(W, H);
    tap_text(&mut e, "Play");
    tap_text(&mut e, "Console");
    tap_text(&mut e, "200");
    assert!(e.world().is_playing());
    for _ in 0..20 {
        e.frame(0.033);
    }
    assert_ne!(rest, positions(&e), "the new world is being played");
    tap_text(&mut e, "Edit");
    assert!(!e.world().is_playing());
    assert_eq!(rest, positions(&e));
}

#[test]
fn an_empty_inspector_and_hierarchy_never_scroll_or_panic() {
    let mut e = editor(W, H);
    tap_text(&mut e, "Inspector");
    scroll_panel(&mut e, true, 3);
    assert!(texts(&e).iter().any(|s| s == "Nothing selected."));
    tap_text(&mut e, "Hierarchy");
    scroll_panel(&mut e, true, 3);
    scroll_panel(&mut e, false, 3);
    assert!(find_text(&e, "Cube").is_some(), "back at the top");
}

#[test]
fn a_scroll_in_the_inspector_does_not_carry_over_to_the_hierarchy() {
    let mut e = editor(W, H);
    tap_text(&mut e, "Console");
    tap_text(&mut e, "200");
    tap_text(&mut e, "Hierarchy");
    tap_text(&mut e, "Cube.003");
    tap_text(&mut e, "Inspector");
    scroll_panel(&mut e, true, 4);
    assert!(texts(&e).iter().any(|s| s == "Bob"), "scrolled to the end");
    tap_text(&mut e, "Hierarchy");
    assert!(
        find_text(&e, "Cube").is_some(),
        "the hierarchy starts at its top"
    );
}

// ── disabling an entity ─────────────────────────────────────────────────────

/// The color of the first text item that reads `s`.
fn text_color(e: &Editor, s: &str) -> Option<u32> {
    let p = e.paint();
    p.items
        .iter()
        .find(|i| i.kind == KIND_TEXT && p.text_of(i) == Some(s))
        .map(|i| i.color)
}

fn select_and_open_inspector(e: &mut Editor, name: &str) {
    tap_text(e, name);
    tap_text(e, "Inspector");
}

#[test]
fn the_inspector_button_disables_the_selected_entity_and_enables_it_again() {
    let mut e = editor(W, H);
    select_and_open_inspector(&mut e, "Cube.002");
    let cube = e.world().find("Cube.002").unwrap();
    assert!(!e.world().is_disabled(cube));
    assert!(find_text(&e, "Disable").is_some());
    assert!(find_text(&e, "Enable").is_none());

    tap_text(&mut e, "Disable");
    assert!(e.world().is_disabled(cube));
    assert!(
        find_text(&e, "Enable").is_some(),
        "the button now offers the way back"
    );
    assert!(find_text(&e, "Disable").is_none());

    tap_text(&mut e, "Enable");
    assert!(!e.world().is_disabled(cube));
    assert!(find_text(&e, "Disable").is_some());
}

#[test]
fn disabling_hides_the_cube_and_its_children_from_the_viewport_but_not_the_list() {
    let mut e = editor(W, H);
    let before = e.world().box_count();
    select_and_open_inspector(&mut e, "Cube.002");
    tap_text(&mut e, "Disable");
    // Cube.002 and its child Cube.003.
    assert_eq!(e.world().box_count(), before - 2);
    tap_text(&mut e, "Hierarchy");
    let rows = texts(&e);
    for name in ["Cube.002", "Cube.003"] {
        assert!(
            rows.iter().any(|s| s == name),
            "{name} is still listed: {rows:?}"
        );
    }
    tap_text(&mut e, "Inspector");
    tap_text(&mut e, "Enable");
    assert_eq!(e.world().box_count(), before);
}

#[test]
fn a_disabled_row_and_the_rows_below_it_are_dimmed_in_the_hierarchy() {
    let mut e = editor(W, H);
    let normal = text_color(&e, "Cube.002").unwrap();
    select_and_open_inspector(&mut e, "Cube.002");
    tap_text(&mut e, "Disable");
    tap_text(&mut e, "Hierarchy");
    let dimmed = text_color(&e, "Cube.002").unwrap();
    assert_ne!(dimmed, normal, "the disabled row is dimmer");
    assert_eq!(
        text_color(&e, "Cube.003"),
        Some(dimmed),
        "its child is disabled through it and looks the same"
    );
    assert_eq!(
        text_color(&e, "Cube.001"),
        Some(normal),
        "a sibling is untouched"
    );
    assert_eq!(text_color(&e, "Cube"), Some(normal), "so is the parent");
}

#[test]
fn a_cube_disabled_only_by_its_parent_offers_disable_and_names_the_marker() {
    let mut e = editor(W, H);
    select_and_open_inspector(&mut e, "Cube.002");
    tap_text(&mut e, "Disable");
    tap_text(&mut e, "Hierarchy");
    tap_text(&mut e, "Cube.003");
    tap_text(&mut e, "Inspector");
    assert!(find_text(&e, "Disable").is_some(), "its own switch is off");
    scroll_panel(&mut e, true, 6);
    let t = texts(&e);
    assert!(t.iter().any(|s| s == "InheritedDisabled"), "{t:?}");
    assert!(t.iter().all(|s| s != "Disabled"), "{t:?}");
}

#[test]
fn a_disabled_subtree_does_not_move_in_play_and_the_rest_do() {
    let mut e = editor(W, H);
    // `Cube` is the root of Cube.001, Cube.002 and Cube.003; the other cubes
    // are roots of their own, and only `Cube` is on the first screen.
    select_and_open_inspector(&mut e, "Cube");
    tap_text(&mut e, "Disable");
    let root = e.world().find("Cube").unwrap();
    let child = e.world().find("Cube.001").unwrap();
    let other = e.world().find("Cube.005").unwrap();
    let at = |e: &Editor, c| e.world().position_of(c).unwrap();
    let (rest_root, rest_child, rest_other) = (at(&e, root), at(&e, child), at(&e, other));
    tap_text(&mut e, "Play");
    for _ in 0..30 {
        e.frame(0.033);
    }
    assert_ne!(at(&e, other), rest_other, "Cube.005 bobbed");
    // Nothing in the disabled subtree ran, so neither it nor its composed
    // child position changed.
    assert_eq!(at(&e, root), rest_root);
    assert_eq!(at(&e, child), rest_child);
    tap_text(&mut e, "Edit");
    assert!(e.world().is_disabled(root), "still disabled after play");
    assert!(e.world().is_effectively_disabled(child));
}

#[test]
fn play_puts_the_disabled_state_back_as_it_found_it() {
    let mut e = editor(W, H);
    select_and_open_inspector(&mut e, "Cube.002");
    tap_text(&mut e, "Disable");
    let cube = e.world().find("Cube.002").unwrap();
    let kid = e.world().find("Cube.003").unwrap();
    let before = e.world().box_count();
    tap_text(&mut e, "Play");
    // Enable it in play: the restore has to disable it again.
    tap_text(&mut e, "Enable");
    assert!(!e.world().is_effectively_disabled(kid));
    tap_text(&mut e, "Edit");
    assert!(e.world().is_disabled(cube));
    assert!(e.world().is_effectively_disabled(kid));
    assert_eq!(e.world().box_count(), before);
    tap_text(&mut e, "Console");
    let t = texts(&e);
    assert!(
        t.iter()
            .any(|s| s.starts_with("restored 12 entities") && !s.contains("failed")),
        "{t:?}"
    );
}

#[test]
fn a_cube_disabled_through_its_parent_can_still_be_switched_on_and_off_itself() {
    let mut e = editor(W, H);
    select_and_open_inspector(&mut e, "Cube.002");
    tap_text(&mut e, "Disable");
    tap_text(&mut e, "Hierarchy");
    tap_text(&mut e, "Cube.003");
    tap_text(&mut e, "Inspector");
    let kid = e.world().find("Cube.003").unwrap();
    assert!(!e.world().is_disabled(kid));
    assert!(e.world().is_effectively_disabled(kid));
    // Its own switch is off, so the button turns it on.
    tap_text(&mut e, "Disable");
    assert!(e.world().is_disabled(kid));
    assert!(find_text(&e, "Enable").is_some());
    tap_text(&mut e, "Enable");
    assert!(!e.world().is_disabled(kid));
    assert!(
        e.world().is_effectively_disabled(kid),
        "its parent still disables it"
    );
    assert!(find_text(&e, "Disable").is_some());
}

/// The color of the inspector's title line for the entity named `name`:
/// the text is the name and then `  #` and the entity number.
fn title_color(e: &Editor, name: &str) -> Option<u32> {
    let p = e.paint();
    let head = format!("{name}  #");
    p.items
        .iter()
        .find(|i| i.kind == KIND_TEXT && p.text_of(i).is_some_and(|t| t.starts_with(&head)))
        .map(|i| i.color)
}

#[test]
fn the_inspector_title_is_dimmed_for_a_cube_that_is_disabled_in_any_way() {
    use mid_editor::paint::rgba;
    let dim = rgba(0x5D, 0x67, 0x6D, 0xFF);
    let mut e = editor(W, H);
    select_and_open_inspector(&mut e, "Cube.002");
    let normal = title_color(&e, "Cube.002").unwrap();
    assert_ne!(normal, dim);
    tap_text(&mut e, "Disable");
    assert_eq!(title_color(&e, "Cube.002"), Some(dim), "disabled itself");
    tap_text(&mut e, "Hierarchy");
    tap_text(&mut e, "Cube.003");
    tap_text(&mut e, "Inspector");
    assert_eq!(
        title_color(&e, "Cube.003"),
        Some(dim),
        "disabled through its parent"
    );
    tap_text(&mut e, "Hierarchy");
    tap_text(&mut e, "Cube.001");
    tap_text(&mut e, "Inspector");
    assert_eq!(
        title_color(&e, "Cube.001"),
        Some(normal),
        "a sibling is untouched"
    );
}

// ---- The look: cards, status bar, dots, value fields ----

/// The text items of the paint list with their color and position.
fn text_items(e: &Editor) -> Vec<(String, u32, f32, f32)> {
    let p = e.paint();
    p.items
        .iter()
        .filter(|i| i.kind == KIND_TEXT)
        .filter_map(|i| p.text_of(i).map(|t| (t.to_string(), i.color, i.a, i.b)))
        .collect()
}

/// The rectangles of the paint list that are exactly `color`, as (x, y, w, h, radius).
fn rects_of(e: &Editor, color: u32) -> Vec<(f32, f32, f32, f32, f32)> {
    e.paint()
        .items
        .iter()
        .filter(|i| i.kind == KIND_RECT && i.color == color)
        .map(|i| (i.a, i.b, i.c, i.d, i.extra))
        .collect()
}

#[test]
fn the_regions_are_rounded_cards_on_the_window_color() {
    use mid_editor::paint::rgba;
    let e = editor(W, H);
    let a = e.areas();
    let u = e.unit();
    let card = rgba(0x25, 0x29, 0x2D, 0xFF);
    let cards = rects_of(&e, card);
    for (name, r) in [("top bar", a.top), ("tab strip", a.tabs), ("panel", a.panel)] {
        assert!(
            cards.iter().any(|c| (c.0 - r.x).abs() < 0.01 && (c.1 - r.y).abs() < 0.01 && (c.2 - r.w).abs() < 0.01 && (c.3 - r.h).abs() < 0.01 && (c.4 - 10.0 * u).abs() < 0.01),
            "the {name} is a card with a corner radius of 10 units"
        );
    }
    assert!(rects_of(&e, rgba(0x16, 0x19, 0x1D, 0xFF)).iter().any(|w| w.2 >= W - 0.01 && w.3 >= H - 0.01), "the window is painted behind the cards");
}

#[test]
fn the_status_bar_shows_the_entity_count_the_version_and_what_the_editor_is_doing() {
    let mut e = editor(W, H);
    e.set_version("1.2.3");
    e.frame(0.016);
    let st = e.areas().status;
    let inside = |y: f32| y >= st.y && y <= st.y + st.h;
    let items = text_items(&e);
    let find = |s: &str| items.iter().find(|t| t.0 == s).cloned();
    let count = items.iter().find(|t| t.0.ends_with(" entities")).expect("the entity count tag");
    assert!(inside(count.3) && count.2 < st.x + st.w * 0.3, "the count is a tag at the left: {count:?}");
    let editing = find("editing").expect("the mode tag");
    assert!(inside(editing.3) && editing.2 > st.x + st.w * 0.6, "the mode is a tag at the right: {editing:?}");
    let ver = find("v1.2.3").expect("the version");
    assert!(inside(ver.3) && ver.2 > count.2 && ver.2 < editing.2, "the version is between the tags: {ver:?}");
    tap_text(&mut e, "Play");
    assert!(find_text(&e, "playing").is_some() && find_text(&e, "editing").is_none());
}

#[test]
fn the_status_bar_takes_no_taps() {
    let mut e = editor(W, H);
    let st = e.areas().status;
    let before = e.paint().items.len();
    tap(&mut e, st.x + st.w * 0.5, st.y + st.h * 0.5);
    tap(&mut e, st.x + 20.0, st.y + st.h * 0.5);
    assert_eq!(e.mode(), Mode::Edit);
    assert_eq!(e.paint().items.len(), before);
}

#[test]
fn each_hierarchy_row_has_a_dot_green_when_on_white_when_selected_and_grey_when_disabled() {
    use mid_editor::paint::rgba;
    let on = rgba(0x65, 0xB7, 0x87, 0xFF);
    let selected = rgba(0xDC, 0xDE, 0xE3, 0xFF);
    let grey = rgba(0x5D, 0x67, 0x6D, 0xFF);
    let round = |r: &(f32, f32, f32, f32, f32)| (r.4 - r.2 * 0.5).abs() < 0.01 && (r.2 - r.3).abs() < 0.01;
    let mut e = editor(W, H);
    let visible_rows = |e: &Editor| text_items(e).iter().filter(|t| t.0.starts_with("Cube")).count();
    let rows = visible_rows(&e);
    assert!(rows >= 3, "the test screen shows several rows");
    let dots = |e: &Editor, c: u32| rects_of(e, c).into_iter().filter(round).count();
    assert_eq!(dots(&e, on), rows, "an on dot for every visible row");
    assert_eq!(dots(&e, selected) + dots(&e, grey), 0);

    tap_text(&mut e, "Cube.001");
    assert_eq!(dots(&e, selected), 1, "the selected row's dot is white");
    assert_eq!(dots(&e, on), rows - 1);
    let dot = rects_of(&e, selected).into_iter().find(round).unwrap();
    let name = find_text(&e, "Cube.001").unwrap();
    assert!(dot.0 + dot.2 <= name.0 && (dot.1 + dot.3 * 0.5 - (name.1 + 8.0 * e.unit())).abs() < 4.0 * e.unit(), "the dot is left of the name, on its line: {dot:?} {name:?}");

    select_and_open_inspector(&mut e, "Cube.002");
    tap_text(&mut e, "Disable");
    tap_text(&mut e, "Hierarchy");
    // Disabling a cube dims its children too, so the grey dots are the rows whose names are dimmed.
    let dimmed = text_items(&e).iter().filter(|t| t.0.starts_with("Cube") && t.1 == grey).count();
    assert!(dimmed >= 1);
    assert_eq!(dots(&e, grey), dimmed, "a disabled row's dot is grey");
}

#[test]
fn the_selected_row_is_a_dark_blue_pill_standing_in_from_the_card_edge() {
    use mid_editor::paint::rgba;
    let mut e = editor(W, H);
    tap_text(&mut e, "Cube.001");
    let pills = rects_of(&e, rgba(0x12, 0x33, 0x6A, 0xFF));
    let p = e.areas().panel;
    let u = e.unit();
    let row = pills.iter().find(|r| r.1 >= p.y && r.3 > 40.0 * u).expect("the selected row's fill, below the tab strip");
    assert!((row.0 - (p.x + 6.0 * u)).abs() < 0.01 && (row.2 - (p.w - 12.0 * u)).abs() < 0.01 && (row.4 - 6.0 * u).abs() < 0.01, "{row:?}");
}

#[test]
fn the_inactive_tabs_are_plain_dim_text_and_the_active_one_is_a_pill() {
    use mid_editor::paint::rgba;
    let (text, dim, pill) = (rgba(0xE3, 0xE9, 0xED, 0xFF), rgba(0x8E, 0x99, 0x9F, 0xFF), rgba(0x12, 0x33, 0x6A, 0xFF));
    let mut e = editor(W, H);
    let color_of = |e: &Editor, label: &str| text_items(e).into_iter().find(|t| t.0 == label).map(|t| t.1);
    assert_eq!(color_of(&e, "Hierarchy"), Some(text));
    for t in ["Inspector", "Project", "Console"] {
        assert_eq!(color_of(&e, t), Some(dim), "{t}");
    }
    let tabs = e.areas().tabs;
    let pills_in_strip = |e: &Editor| rects_of(e, pill).into_iter().filter(|r| r.1 >= tabs.y && r.1 + r.3 <= tabs.y + tabs.h).count();
    assert_eq!(pills_in_strip(&e), 1);
    tap_text(&mut e, "Console");
    assert_eq!(color_of(&e, "Console"), Some(text));
    assert_eq!(color_of(&e, "Hierarchy"), Some(dim));
    assert_eq!(pills_in_strip(&e), 1, "still exactly one");
}

#[test]
fn the_inspector_puts_each_value_in_a_dark_field_and_numbers_are_green() {
    use mid_editor::paint::rgba;
    let (field, green, text) = (rgba(0x1C, 0x1E, 0x21, 0xFF), rgba(0xB4, 0xE1, 0xC0, 0xFF), rgba(0xE3, 0xE9, 0xED, 0xFF));
    let mut e = editor(W, H);
    select_and_open_inspector(&mut e, "Cube.001");
    let items = text_items(&e);
    let color = |s: &str| items.iter().find(|t| t.0 == s).map(|t| (t.1, t.2, t.3));
    // The translation and scale can be changed, a box to a number; the rotation and the derived position cannot, a box to a line.
    for numbers in ["2.50", "0.00  0.00  0.00  1.00", "1.00", "pos -1.25  0.50  -3.75"] {
        let (c, x, y) = color(numbers).unwrap_or_else(|| panic!("{numbers:?} is shown"));
        assert_eq!(c, green, "{numbers:?} is a number");
        let boxed = rects_of(&e, field).into_iter().any(|f| f.0 < x && x < f.0 + f.2 && f.1 < y && y < f.1 + f.3);
        assert!(boxed, "{numbers:?} sits in a field");
    }
    let (c, _, _) = color("Cube").expect("the parent's name is shown as the ChildOf value");
    assert_eq!(c, text, "a name is not a number");
    assert!(rects_of(&e, field).iter().all(|f| (f.4 - 4.0 * e.unit()).abs() < 0.01), "fields have a radius of 4 units");
}

// ── fields and the keypad ───────────────────────────────────────────────────

/// An editor with `name` selected and the inspector showing.
fn inspecting(name: &str) -> Editor {
    let mut e = editor(W, H);
    tap_text(&mut e, name);
    tap_text(&mut e, "Inspector");
    e
}

/// The number at `path` of the entity called `name`, as the world holds it.
fn number(e: &Editor, name: &str, path: &str) -> f64 {
    let who = e.world().find(name).unwrap();
    e.world()
        .inspect(who)
        .iter()
        .flat_map(|r| &r.numbers)
        .find(|n| n.path == path)
        .unwrap_or_else(|| panic!("no number {path}"))
        .value
}

fn keypad_up(e: &Editor) -> bool {
    find_text(e, "Done").is_some()
}

fn press_keys(e: &mut Editor, keys: &[&str]) {
    for k in keys {
        tap_text(e, k);
    }
}

#[test]
fn a_number_typed_on_the_keypad_moves_the_entity() {
    let mut e = inspecting("Cube.001");
    let before = positions(&e);
    assert!(!keypad_up(&e));
    tap_text(&mut e, "2.50"); // translation.x
    assert!(keypad_up(&e));
    press_keys(&mut e, &["1", ".", "5"]);
    assert!(find_text(&e, "1.5").is_some(), "the box shows what is typed");
    assert_eq!(number(&e, "Cube.001", "translation.x"), 2.5, "not taken yet");
    tap_text(&mut e, "Done");
    assert!(!keypad_up(&e));
    assert_eq!(number(&e, "Cube.001", "translation.x"), 1.5);
    assert!(find_text(&e, "1.50").is_some());
    assert_ne!(positions(&e), before, "the boxes in the viewport moved");
    tap_text(&mut e, "Console");
    let line = "Cube.001 LocalTransform.translation.x = 1.50";
    assert!(texts(&e).iter().any(|s| s == line), "{:?}", texts(&e));
}

#[test]
fn a_field_tapped_again_after_done_opens_again_with_the_new_value() {
    let mut e = inspecting("Cube.001");
    tap_text(&mut e, "2.50");
    press_keys(&mut e, &["4", "Done"]);
    tap_text(&mut e, "4.00");
    assert!(keypad_up(&e));
    press_keys(&mut e, &["6", "Done"]);
    assert_eq!(number(&e, "Cube.001", "translation.x"), 6.0);
}

#[test]
fn esc_and_a_line_that_is_no_number_leave_the_value_alone() {
    let mut e = inspecting("Cube.001");
    tap_text(&mut e, "2.50");
    press_keys(&mut e, &["9", "Esc"]);
    assert!(!keypad_up(&e));
    assert_eq!(number(&e, "Cube.001", "translation.x"), 2.5);
    tap_text(&mut e, "2.50");
    press_keys(&mut e, &["Del", "Done"]);
    assert_eq!(number(&e, "Cube.001", "translation.x"), 2.5);
    tap_text(&mut e, "2.50");
    press_keys(&mut e, &["+/-", "Done"]);
    assert_eq!(number(&e, "Cube.001", "translation.x"), -2.5);
}

#[test]
fn tapping_anywhere_else_takes_what_was_typed() {
    // A tab, an empty corner of the viewport, and the title of the inspector.
    for place in ["tab", "viewport", "title"] {
        let mut e = inspecting("Cube.001");
        tap_text(&mut e, "2.50");
        press_keys(&mut e, &["7"]);
        match place {
            "tab" => tap_text(&mut e, "Console"),
            "viewport" => {
                let vp = e.areas().viewport;
                tap(&mut e, vp.x + 5.0, vp.y + 5.0);
                assert_eq!(e.selected(), None, "and the tap did its own job");
            }
            _ => {
                let title = texts(&e)
                    .into_iter()
                    .find(|s| s.starts_with("Cube.001  #"))
                    .unwrap();
                tap_text(&mut e, &title);
            }
        }
        assert!(!keypad_up(&e), "{place}");
        assert_eq!(number(&e, "Cube.001", "translation.x"), 7.0, "{place}");
    }
}

#[test]
fn a_sideways_drag_on_a_number_changes_it_and_an_upright_one_scrolls() {
    let mut e = inspecting("Cube.001");
    let (x, y, size) = find_text(&e, "2.50").unwrap();
    let (x, y) = (x + 4.0, y + size * 0.5);
    let u = e.unit();
    // 50 units of travel for a change of one.
    drag(&mut e, (x, y), (x + 100.0 * u, y));
    assert!((number(&e, "Cube.001", "translation.x") - 4.5).abs() < 1e-6);
    assert!(!keypad_up(&e), "a drag does not open the field");
    drag(&mut e, (x, y), (x - 50.0 * u, y));
    assert!((number(&e, "Cube.001", "translation.x") - 3.5).abs() < 1e-6);

    let value = number(&e, "Cube.001", "translation.x");
    let (_, top, _) = find_text(&e, "LocalTransform").unwrap();
    drag(&mut e, (x, y), (x, y - 100.0 * u));
    settle(&mut e);
    assert_eq!(number(&e, "Cube.001", "translation.x"), value);
    assert!(find_text(&e, "LocalTransform").is_none_or(|(_, now, _)| now < top));
    tap_text(&mut e, "Console");
    let lines = texts(&e)
        .into_iter()
        .filter(|s| s.starts_with("Cube.001 LocalTransform.translation.x = "))
        .count();
    assert_eq!(lines, 2, "one line for each drag, not one for each move");
}

#[test]
fn a_box_cannot_be_typed_below_nothing() {
    let mut e = inspecting("Cube.001");
    scroll_panel(&mut e, true, 1);
    let (lx, ly, _) = find_text(&e, "half").expect("scrolled to BoxShape");
    let first = e
        .paint()
        .items
        .iter()
        .filter(|i| i.kind == KIND_TEXT && (i.b - ly).abs() < 1.0 && i.a > lx)
        .map(|i| (i.a, i.b, i.extra))
        .next()
        .unwrap();
    tap(&mut e, first.0 + 4.0, first.1 + first.2 * 0.5);
    press_keys(&mut e, &["+/-", "Done"]);
    assert_eq!(number(&e, "Cube.001", "half.x"), 0.0);
}

#[test]
fn read_only_values_open_nothing() {
    let mut e = inspecting("Cube.001");
    for value in ["0.00  0.00  0.00  1.00", "pos -1.25  0.50  -3.75", "Cube"] {
        tap_text(&mut e, value);
        assert!(!keypad_up(&e), "{value}");
    }
}

#[test]
fn leaving_play_puts_a_typed_value_back() {
    let mut e = inspecting("Cube.001");
    tap_text(&mut e, "Play");
    tap_text(&mut e, "1.00"); // scale.x
    press_keys(&mut e, &["3", "Done"]);
    assert_eq!(number(&e, "Cube.001", "scale.x"), 3.0);
    tap_text(&mut e, "Edit");
    assert_eq!(number(&e, "Cube.001", "scale.x"), 1.0);
}

#[test]
fn turning_the_screen_while_typing_takes_the_value() {
    let mut e = inspecting("Cube.001");
    tap_text(&mut e, "2.50");
    press_keys(&mut e, &["8"]);
    e.resize(H, W);
    e.frame(0.016);
    assert!(!keypad_up(&e));
    assert_eq!(number(&e, "Cube.001", "translation.x"), 8.0);
}

#[test]
fn the_keypad_stays_in_the_viewport_so_the_field_stays_in_sight() {
    for (w, h) in [(W, H), (H, W), (411.0, 891.0), (320.0, 480.0)] {
        let mut e = editor(w, h);
        let target = e.world().find("Cube.001").unwrap();
        tap_text(&mut e, "Cube.001");
        assert_eq!(e.selected(), Some(target), "{w}x{h}");
        tap_text(&mut e, "Inspector");
        let Some(_) = find_text(&e, "2.50") else {
            continue; // too short a panel to show the field without scrolling
        };
        tap_text(&mut e, "2.50");
        let vp = e.areas().viewport;
        for key in ["Done", "Esc", "Del", "0", "7", "9"] {
            let (x, y, size) = find_text(&e, key).unwrap_or_else(|| panic!("{key} at {w}x{h}"));
            assert!(vp.contains(x, y) && vp.contains(x, y + size), "{key} at {w}x{h}");
        }
    }
}

#[test]
fn a_finger_on_the_ui_leaves_the_other_one_to_turn_the_view() {
    let mut e = editor(W, H);
    let (tabs, vp) = (e.areas().tabs, e.areas().viewport);
    let yaw = e.viewport().orbit.yaw;
    e.pointer(Phase::Down, 0, tabs.x + 20.0, tabs.y + tabs.h * 0.5);
    let (x, y) = (vp.x + vp.w * 0.5, vp.y + vp.h * 0.5);
    e.pointer(Phase::Down, 1, x, y);
    e.pointer(Phase::Move, 1, x + 200.0, y);
    e.frame(0.016);
    assert_ne!(e.viewport().orbit.yaw, yaw, "one finger in the view orbits");
}

// ── touch scrolling ─────────────────────────────────────────────────────────

fn rows_of_200() -> Editor {
    let mut e = editor(W, H);
    tap_text(&mut e, "Console");
    tap_text(&mut e, "200");
    tap_text(&mut e, "Hierarchy");
    e
}

#[test]
fn a_touch_on_a_coasting_list_stops_it_and_selects_nothing() {
    let mut e = rows_of_200();
    let panel = e.areas().panel;
    let x = panel.x + 200.0;
    drag(&mut e, (x, panel.y + panel.h - 60.0), (x, panel.y + 150.0));
    let moving = visible_cube_numbers(&e);
    e.frame(0.1);
    assert_ne!(visible_cube_numbers(&e), moving, "it coasts");
    let y = panel.y + panel.h * 0.5;
    e.pointer(Phase::Down, 0, x, y);
    e.frame(0.016);
    let stopped = visible_cube_numbers(&e);
    e.frame(0.1);
    assert_eq!(visible_cube_numbers(&e), stopped);
    e.pointer(Phase::Up, 0, x, y);
    e.frame(0.016);
    assert_eq!(e.selected(), None);
}

#[test]
fn a_held_row_lights_up_after_a_moment_and_a_swipe_selects_nothing() {
    let pressed = mid_editor::paint::rgba(0x48, 0x50, 0x59, 0xFF);
    let lit = |e: &Editor| {
        e.paint()
            .items
            .iter()
            .any(|i| i.kind == KIND_RECT && i.color == pressed)
    };
    let mut e = editor(W, H);
    let (x, y, size) = find_text(&e, "Cube.002").unwrap();
    let (x, y) = (x + 4.0, y + size * 0.5);
    e.pointer(Phase::Down, 0, x, y);
    e.frame(0.016);
    assert!(!lit(&e), "not at once");
    for _ in 0..8 {
        e.frame(0.016);
    }
    assert!(lit(&e));
    e.pointer(Phase::Move, 0, x, y - 40.0 * e.unit());
    e.frame(0.016);
    assert!(!lit(&e), "a swipe is not a press");
    e.pointer(Phase::Up, 0, x, y - 40.0 * e.unit());
    e.frame(0.016);
    assert_eq!(e.selected(), None);
}

#[test]
fn a_list_scrolls_by_pixels_and_keeps_its_rows_inside_a_clip() {
    let mut e = rows_of_200();
    let (_, before, _) = find_text(&e, "Cube.001").unwrap();
    let panel = e.areas().panel;
    let (x, y) = (panel.x + 200.0, panel.y + panel.h * 0.5);
    let slide = 15.0 * e.unit(); // past the slop, less than a row
    e.pointer(Phase::Down, 0, x, y);
    e.frame(0.016);
    e.pointer(Phase::Move, 0, x, y - slide);
    e.frame(0.016);
    let (_, after, _) = find_text(&e, "Cube.001").unwrap();
    assert!((before - after - slide).abs() < 0.5, "{before} to {after}");
    let clips = e
        .paint()
        .items
        .iter()
        .filter(|i| i.kind == KIND_PUSH_CLIP)
        .count();
    assert_eq!(clips, 3, "the viewport, the panel and its rows");
}

#[test]
fn random_touches_over_the_inspector_never_break_it() {
    let mut e = inspecting("Cube.001");
    let mut seed = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let mut down = [(0.0f32, 0.0f32); 3];
    let mut typed = 0u32;
    for _ in 0..6000 {
        // A stray tap can leave the inspector or clear the selection.
        if e.tab() != Tab::Inspector || e.selected().is_none() {
            e = inspecting("Cube.001");
        }
        let id = next(3) as usize;
        let phase = [Phase::Down, Phase::Move, Phase::Up, Phase::Up, Phase::Cancel]
            [next(5) as usize];
        // Mostly on the panel and the keypad over the view, seldom the tabs or
        // the top bar, so that the inspector stays on screen.
        let (vp, panel) = (e.areas().viewport, e.areas().panel);
        if phase == Phase::Down {
            let area = if keypad_up(&e) && next(2) == 0 { vp } else { panel };
            down[id] = (
                area.x + next(area.w as u64) as f32,
                area.y + next(area.h as u64) as f32,
            );
        }
        // Lift near where it landed, so that many touches are taps; move far.
        let reach = if phase == Phase::Move { 201 } else { 9 };
        let x = down[id].0 + next(reach) as f32 - (reach / 2) as f32;
        let y = down[id].1 + next(reach) as f32 - (reach / 2) as f32;
        e.pointer(phase, id as i32, x, y);
        if next(2) == 0 {
            e.frame(0.016);
        }
        // Random touches seldom make a clean tap on a box: make one now and
        // then, so that the rest of the run happens with a field open.
        if next(40) == 0 {
            let boxes: Vec<(f32, f32)> = e
                .paint()
                .items
                .iter()
                .filter(|i| i.kind == KIND_TEXT && panel.contains(i.a, i.b))
                .filter(|i| e.paint().text_of(i).is_some_and(|s| s.parse::<f64>().is_ok()))
                .map(|i| (i.a + 2.0, i.b + i.extra * 0.5))
                .collect();
            if !boxes.is_empty() {
                let (bx, by) = boxes[next(boxes.len() as u64) as usize];
                e.cancel_pointers();
                tap(&mut e, bx, by);
            }
        }
        typed += u32::from(keypad_up(&e));
        let mut depth = 0i32;
        for i in &e.paint().items {
            assert!(i.a.is_finite() && i.b.is_finite() && i.c.is_finite() && i.d.is_finite());
            depth += i32::from(i.kind == KIND_PUSH_CLIP) - i32::from(i.kind == KIND_POP_CLIP);
            assert!(depth >= 0);
        }
        assert_eq!(depth, 0);
    }
    assert!(typed > 500, "the keypad was up for {typed} steps");
}

#[test]
fn a_tap_between_two_keys_does_nothing_and_no_text_shows_through_the_keypad() {
    let mut e = inspecting("Cube.001");
    assert!(texts(&e).iter().any(|s| s.starts_with("12 cubes") || s.ends_with("12 cubes")));
    tap_text(&mut e, "2.50");
    press_keys(&mut e, &["7"]);
    assert!(
        texts(&e).iter().all(|s| !s.ends_with("12 cubes") && !s.contains(" fps ")),
        "a host that draws text last would draw these over the keys"
    );
    let (a, y, size) = find_text(&e, "7").map(|_| find_text(&e, "8").unwrap()).unwrap();
    // The key and the typed line both read "7": take the key on the row of "8".
    let seven = e
        .paint()
        .items
        .iter()
        .find(|i| i.kind == KIND_TEXT && e.paint().text_of(i) == Some("7") && (i.b - y).abs() < 0.5)
        .map(|i| i.a)
        .unwrap();
    let gap_x = (seven + a) * 0.5 + size * 0.25;
    tap(&mut e, gap_x, y + size * 0.5);
    assert!(keypad_up(&e));
    assert_eq!(number(&e, "Cube.001", "translation.x"), 2.5, "nothing was taken");
    press_keys(&mut e, &["Done"]);
    assert_eq!(number(&e, "Cube.001", "translation.x"), 7.0);
}

// ── opening, closing, adding, deleting, and the system bars ──────────────────

/// Taps the mark that opens and closes the row of `name`.
fn tap_mark(e: &mut Editor, name: &str) {
    let (x, y, size) = find_text(e, name).unwrap();
    let u = e.unit();
    // The mark is left of the dot, which is left of the name.
    tap(e, x - 29.0 * u, y + size * 0.5);
}

#[test]
fn tapping_the_mark_closes_and_opens_a_row_without_selecting_it() {
    let mut e = editor(W, H);
    assert!(find_text(&e, "Cube.001").is_some());
    tap_mark(&mut e, "Cube");
    assert!(find_text(&e, "Cube.001").is_none());
    assert_eq!(e.selected(), None);
    assert!(texts(&e).iter().any(|s| s == "12 entities"), "only not shown");
    tap_mark(&mut e, "Cube");
    assert!(find_text(&e, "Cube.001").is_some());
}

#[test]
fn the_add_menu_adds_at_the_top_level_and_selects_what_it_added() {
    let mut e = editor(W, H);
    assert!(find_text(&e, "New cube").is_none());
    tap_text(&mut e, "+");
    assert!(find_text(&e, "New cube").is_some());
    assert!(find_text(&e, "Child cube").is_none(), "nothing is selected");
    tap_text(&mut e, "New cube");
    e.frame(0.016);
    assert!(find_text(&e, "New empty").is_none(), "the menu closed");
    let added = e.world().find("Cube.012").unwrap();
    assert_eq!(e.selected(), Some(added));
    assert_eq!(e.world().world().parent(added), None);
    assert!(find_text(&e, "Cube.012").is_some(), "scrolled into sight");
    assert!(texts(&e).iter().any(|s| s == "13 entities"));
}

#[test]
fn a_child_is_added_under_the_selection_and_delete_takes_the_subtree() {
    let mut e = editor(W, H);
    tap_text(&mut e, "Cube");
    let parent = e.selected().unwrap();
    tap_text(&mut e, "+");
    tap_text(&mut e, "Child empty");
    e.frame(0.016);
    let child = e.world().find("Empty").unwrap();
    assert_eq!(e.world().world().parent(child), Some(parent));
    // Delete the parent: its subtree goes with it.
    let before = e.world().entity_count();
    scroll_panel(&mut e, false, 2);
    tap_text(&mut e, "Cube");
    tap_text(&mut e, "+");
    tap_text(&mut e, "Delete Cube");
    assert_eq!(e.selected(), None);
    assert!(e.world().find("Cube").is_none() && e.world().find("Empty").is_none());
    assert!(e.world().entity_count() < before - 1);
}

#[test]
fn a_tap_outside_the_menu_closes_it_and_does_nothing_else() {
    let mut e = editor(W, H);
    tap_text(&mut e, "+");
    let tabs = e.areas().tabs;
    tap(&mut e, tabs.x + tabs.w - 20.0, tabs.y + tabs.h * 0.5); // the Console tab
    assert!(find_text(&e, "New cube").is_none());
    assert_eq!(e.tab(), Tab::Hierarchy, "the tap was the menu's");
    tap_text(&mut e, "+");
    tap_text(&mut e, "+");
    assert!(find_text(&e, "New cube").is_none(), "closed by the same spot");
}

#[test]
fn a_cube_picked_in_the_view_gets_a_row_even_inside_a_closed_one() {
    let mut e = editor(W, H);
    let target = e.world().find("Cube.001").unwrap();
    tap_mark(&mut e, "Cube");
    assert!(find_text(&e, "Cube.001").is_none());
    let cam = Perspective::new(&e.viewport().orbit, e.areas().viewport);
    let (at, _) = cam.project(e.world().position_of(target).unwrap()).unwrap();
    tap(&mut e, at[0], at[1]);
    e.frame(0.016);
    let picked = e.selected().expect("a cube was under the finger");
    assert!(find_text(&e, &e.world().name_of(picked)).is_some(), "and it has a row");
}

#[test]
fn everything_stays_above_what_the_system_draws_over() {
    let mut e = editor(W, H);
    let status = e.areas().status;
    let lowest = |e: &Editor| {
        e.paint()
            .items
            .iter()
            .filter(|i| i.kind == KIND_TEXT)
            .map(|i| i.b + i.extra)
            .fold(0.0f32, f32::max)
    };
    assert!(lowest(&e) > H - 126.0, "without insets the status bar is under a bar that tall");
    e.set_insets(0.0, 0.0, 0.0, 126.0);
    let moved = e.areas().status;
    assert!((status.y - moved.y - 126.0).abs() < 1.0);
    assert!(moved.y + moved.h <= H - 126.0);
    assert!(lowest(&e) <= H - 126.0);
    // A rotation keeps them; no value can push the layout off the screen.
    e.resize(H, W);
    e.frame(0.016);
    let a = e.areas().status;
    assert!(a.y + a.h <= W - 126.0);
    e.set_insets(f32::NAN, -5.0, f32::INFINITY, 1.0e9);
    let a = e.areas().status;
    assert!(a.y + a.h <= W * 0.75 && a.h > 0.0);
}

// ── the widget gallery ───────────────────────────────────────────────────────

fn gallery() -> Editor {
    let mut e = editor(W, H);
    tap_text(&mut e, "Project");
    e
}

#[test]
fn the_gallery_shows_every_widget_without_scrolling_on_a_phone() {
    // The A13: its window, and the navigation bar over the foot of it.
    let mut e = editor(1080.0, 2338.0);
    e.set_insets(0.0, 0.0, 0.0, 126.0);
    tap_text(&mut e, "Project");
    for s in [
        "WIDGETS",
        "Play speed",
        "1.00x",
        "Grid",
        "Loading",
        "0%",
        "Run",
        "Busy",
        "Reset scene...",
    ] {
        assert!(find_text(&e, s).is_some(), "{s}");
    }
    let (panel, u) = (e.areas().panel, e.unit());
    let (_, y, size) = find_text(&e, "demo.scene (not saved)  |  assets: none yet").unwrap();
    assert!(y + size <= panel.y + panel.h, "the last line is whole");
    let bar = e.paint().items.iter().any(|i| {
        i.kind == KIND_RECT && (i.a - (panel.x + panel.w - 5.0 * u)).abs() < 0.01
    });
    assert!(!bar, "no scrollbar");
}

#[test]
fn the_speed_slider_is_tapped_and_dragged_and_play_runs_at_it() {
    let mut e = gallery();
    let (_, y, size) = find_text(&e, "Play speed").unwrap();
    let (vx, _, _) = find_text(&e, "1.00x").unwrap();
    let (y, u) = (y + size * 0.5, e.unit());
    tap(&mut e, vx - 16.0 * u, y);
    assert!(find_text(&e, "2.00x").is_some(), "{:?}", texts(&e));
    let left = e.areas().panel.x + e.areas().panel.w * 0.3;
    drag(&mut e, (vx - 40.0 * u, y), (left, y));
    assert!(find_text(&e, "0.00x").is_some(), "{:?}", texts(&e));
    tap_text(&mut e, "Play");
    let still = positions(&e);
    for _ in 0..20 {
        e.frame(0.05);
    }
    assert_eq!(positions(&e), still, "nothing moves at no speed");
    tap(&mut e, vx - 16.0 * u, y);
    for _ in 0..20 {
        e.frame(0.05);
    }
    assert_ne!(positions(&e), still);
}

#[test]
fn the_grid_switch_hides_the_grid_and_brings_it_back() {
    let mut e = gallery();
    let lines = |e: &Editor| {
        e.paint()
            .items
            .iter()
            .filter(|i| i.kind == KIND_LINE)
            .count()
    };
    let all = lines(&e);
    let (_, y, size) = find_text(&e, "Grid").unwrap();
    let panel = e.areas().panel;
    let switch = (panel.x + panel.w - 30.0 * e.unit(), y + size * 0.5);
    tap(&mut e, switch.0, switch.1);
    assert!(lines(&e) < all, "{} of {all}", lines(&e));
    tap(&mut e, switch.0, switch.1);
    assert_eq!(lines(&e), all);
}

#[test]
fn run_fills_the_loading_bar_over_two_seconds() {
    let mut e = gallery();
    tap_text(&mut e, "Run");
    for _ in 0..60 {
        e.frame(1.0 / 60.0);
    }
    let half = texts(&e)
        .into_iter()
        .filter_map(|s| s.strip_suffix('%').and_then(|n| n.parse::<u32>().ok()))
        .next()
        .unwrap();
    assert!((45..60).contains(&half), "{half}");
    for _ in 0..90 {
        e.frame(1.0 / 60.0);
    }
    assert!(find_text(&e, "100%").is_some());
}

#[test]
fn reset_asks_first_and_nothing_else_answers_while_it_does() {
    let mut e = editor(W, H);
    tap_text(&mut e, "+");
    tap_text(&mut e, "New sphere");
    tap_text(&mut e, "Project");
    tap_text(&mut e, "Reset scene...");
    assert!(find_text(&e, "Reset the scene?").is_some());
    tap_text(&mut e, "Hierarchy");
    assert_eq!(e.tab(), Tab::Project, "the dialog is in the way");
    tap_text(&mut e, "Cancel");
    assert!(find_text(&e, "Reset the scene?").is_none());
    assert_eq!(e.world().entity_count(), 13);
    tap_text(&mut e, "Reset scene...");
    tap_text(&mut e, "Reset");
    assert!(find_text(&e, "Reset the scene?").is_none());
    assert_eq!(e.world().entity_count(), 12);
    assert!(e.world().find("Sphere").is_none());
}

// ── primitives ───────────────────────────────────────────────────────────────

/// Adds one of each round shape and returns the editor with the top of the
/// scene in view.
fn with_primitive(label: &str, name: &str) -> (Editor, mid_ecs::Entity) {
    let mut e = editor(W, H);
    tap_text(&mut e, "+");
    tap_text(&mut e, label);
    e.frame(0.016);
    let id = e.world().find(name).unwrap();
    (e, id)
}

#[test]
fn a_sphere_and_a_capsule_can_be_added_drawn_and_edited() {
    for (label, name, field) in [
        ("New sphere", "Sphere", "radius"),
        ("New capsule", "Capsule", "half_height"),
    ] {
        let (mut e, id) = with_primitive(label, name);
        assert_eq!(e.selected(), Some(id));
        assert_eq!(e.world().box_count(), 13, "{name} is drawn");
        tap_text(&mut e, "Inspector");
        let numbers: Vec<String> = e
            .world()
            .inspect(id)
            .iter()
            .flat_map(|r| r.numbers.iter().map(|n| n.path.clone()))
            .collect();
        assert!(numbers.iter().any(|p| p == field), "{numbers:?}");
    }
}

#[test]
fn a_finger_on_the_dome_of_a_capsule_picks_it() {
    let (mut e, id) = with_primitive("New capsule", "Capsule");
    let vp = e.areas().viewport;
    // Empty the selection first.
    tap(&mut e, vp.x + 3.0, vp.y + vp.h - 3.0);
    assert_eq!(e.selected(), None);
    let c = e.world().position_of(id).unwrap();
    let cam = Perspective::new(&e.viewport().orbit, vp);
    // Just inside the top of the dome: well away from the centre.
    let (top, _) = cam.project([c[0], c[1] + 0.5 + 0.3, c[2]]).unwrap();
    let (mid, _) = cam.project(c).unwrap();
    assert!((top[1] - mid[1]).abs() > 10.0 * e.unit(), "beyond the slop");
    tap(&mut e, top[0], top[1]);
    assert_eq!(e.selected(), Some(id));
}

#[test]
fn an_added_sphere_falls_when_play_is_tapped_and_returns_on_edit() {
    let (mut e, id) = with_primitive("New sphere", "Sphere");
    let start = e.world().position_of(id).unwrap();
    tap_text(&mut e, "Play");
    for _ in 0..90 {
        e.frame(1.0 / 60.0);
    }
    assert!(e.world().position_of(id).unwrap()[1] < start[1] - 1.0);
    tap_text(&mut e, "Inspector");
    let paths: Vec<String> = e
        .world()
        .inspect(id)
        .iter()
        .flat_map(|r| r.numbers.iter().map(|n| n.path.clone()))
        .collect();
    assert!(paths.iter().any(|p| p == "mass") && paths.iter().any(|p| p == "bounce"), "{paths:?}");
    tap_text(&mut e, "Edit");
    assert_eq!(e.world().position_of(id).unwrap(), start);
}

// ── the axis gizmo ───────────────────────────────────────────────────────────

/// Taps the middle of the gizmo ball labelled `label`.
fn tap_ball(e: &mut Editor, label: &str) {
    let (x, y, size) = find_text(e, label).unwrap_or_else(|| panic!("no ball {label}"));
    // The label is centred on its ball.
    let w = label.len() as f32 * size * 0.5;
    tap(e, x + w * 0.5, y + size * 0.5);
}

fn view_direction(e: &Editor) -> [f32; 3] {
    e.viewport().view_basis().2
}

#[test]
fn the_gizmo_shows_all_six_ends_in_the_corner_of_the_view() {
    let e = editor(W, H);
    let vp = e.areas().viewport;
    for label in ["X", "-X", "Y", "-Y", "Z", "-Z"] {
        let (x, y, size) = find_text(&e, label).unwrap_or_else(|| panic!("{label}"));
        assert!(x > vp.x + vp.w * 0.6 && y < vp.y + vp.h * 0.4, "{label} at {x},{y}");
        assert!(x + size <= vp.x + vp.w && y >= vp.y, "{label}");
    }
}

#[test]
fn a_tap_on_a_ball_looks_from_that_end_and_again_from_the_other() {
    let mut e = editor(W, H);
    tap_ball(&mut e, "Y");
    assert!(view_direction(&e)[1] < -0.999, "{:?}", view_direction(&e));
    assert_eq!(e.selected(), None, "nothing under the gizmo was picked");
    tap_ball(&mut e, "-Y");
    assert!(view_direction(&e)[1] > 0.999, "the same place: the other end");
    tap_ball(&mut e, "X");
    assert!(view_direction(&e)[0] < -0.999);
    tap_text(&mut e, "Console");
    assert!(texts(&e).iter().any(|s| s == "view from X"));
}

#[test]
fn dragging_the_gizmo_turns_the_camera() {
    let mut e = editor(W, H);
    let (x, y, size) = find_text(&e, "Z").unwrap();
    let before = view_direction(&e);
    drag(&mut e, (x, y + size * 0.5), (x - 150.0, y + 40.0));
    assert_ne!(view_direction(&e), before);
    assert_eq!(e.selected(), None);
}

#[test]
fn in_the_2d_view_the_gizmo_chooses_the_plane() {
    let mut e = editor(W, H);
    tap_text(&mut e, "2D");
    assert!(texts(&e).iter().any(|s| s == "Edit | 2D top | 12 cubes"));
    tap_ball(&mut e, "Z");
    assert!(
        texts(&e).iter().any(|s| s == "Edit | 2D front | 12 cubes"),
        "{:?}",
        texts(&e)
    );
    // Seen from the front, y is up: a raised cube is drawn higher.
    let id = e.world().find("Cube").unwrap();
    let at = e.world().position_of(id).unwrap();
    let area = e.areas().viewport;
    let low = e.viewport().ortho.project(area, at);
    let high = e.viewport().ortho.project(area, [at[0], at[1] + 2.0, at[2]]);
    assert!(high[1] < low[1] - 1.0 && (high[0] - low[0]).abs() < 1e-3);
    // Back in 3D, the camera is where it was left.
    let ortho = e.viewport().ortho;
    tap_text(&mut e, "3D");
    assert!(view_direction(&e)[1] < 0.0 && view_direction(&e)[2] < 0.0);
    tap_text(&mut e, "2D");
    assert_eq!(e.viewport().ortho, ortho);
}
