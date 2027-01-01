//! Prefabs in the editor, through the interface a host uses: taps, the
//! requests the host takes, and the files it hands back.

use mid_ecs::{Entity, LocalTransform};
use mid_editor::text::TextMeasure;
use mid_editor::{Editor, FixedWidth, HostRequest, Phase, Tab};
use mid_prefab::{Node, Prefab, PrefabInstance, PrefabMember};

const W: f32 = 1080.0;
const H: f32 = 2408.0;

fn editor(w: f32, h: f32) -> Editor {
    let measure: Box<dyn TextMeasure> = Box::new(FixedWidth(0.5));
    let mut e = Editor::new(w, h, measure);
    e.frame(0.016);
    e
}

fn texts(e: &Editor) -> Vec<String> {
    let p = e.paint();
    p.items
        .iter()
        .filter_map(|i| p.text_of(i).map(str::to_string))
        .collect()
}

/// Where the text items that read `s` are, in paint order.
fn found(e: &Editor, s: &str) -> Vec<(f32, f32, f32)> {
    let p = e.paint();
    p.items
        .iter()
        .filter(|i| p.text_of(i) == Some(s))
        .map(|i| (i.a, i.b, i.extra))
        .collect()
}

fn shown(e: &Editor, s: &str) -> bool {
    !found(e, s).is_empty()
}

fn tap(e: &mut Editor, at: (f32, f32, f32)) {
    let (x, y) = (at.0 + 4.0, at.1 + at.2 * 0.5);
    e.pointer(Phase::Down, 0, x, y);
    e.frame(0.016);
    e.pointer(Phase::Up, 0, x, y);
    e.frame(0.016);
}

#[track_caller]
fn tap_text(e: &mut Editor, s: &str) {
    let at = *found(e, s)
        .first()
        .unwrap_or_else(|| panic!("no text {s:?} on screen: {:?}", texts(e)));
    tap(e, at);
}

/// The one painted last, which is the one on top.
#[track_caller]
fn tap_top(e: &mut Editor, s: &str) {
    let at = *found(e, s)
        .last()
        .unwrap_or_else(|| panic!("no text {s:?} on screen: {:?}", texts(e)));
    tap(e, at);
}

fn requests(e: &mut Editor) -> Vec<HostRequest> {
    std::iter::from_fn(|| e.next_request()).collect()
}

/// Selects the hierarchy row `row` and makes a prefab of it from the menu.
#[track_caller]
fn make(e: &mut Editor, row: &str) {
    tap_text(e, "Hierarchy");
    tap_text(e, row);
    tap_text(e, "+");
    tap_text(e, "Make prefab");
}

fn names(e: &Editor) -> Vec<String> {
    e.prefabs().names().map(str::to_string).collect()
}

fn small(name: &str) -> String {
    let node = Node {
        id: "n".into(),
        ..Node::default()
    };
    Prefab::new(name, vec![node]).to_json()
}

#[test]
fn making_a_prefab_lists_it_and_asks_the_host_to_write_it() {
    let mut e = editor(W, H);
    make(&mut e, "Cube");
    assert_eq!(e.tab(), Tab::Project);
    assert_eq!(names(&e), ["Cube"]);
    assert!(shown(&e, "Cube"));
    assert!(shown(&e, "4 parts"), "Cube and the three under it");
    let written = e.prefabs().get("Cube").unwrap().to_mdix();
    assert_eq!(
        requests(&mut e),
        [HostRequest::Write {
            file: "Cube.prefab.mdix".into(),
            text: written
        }]
    );
}

#[test]
fn a_second_prefab_of_one_entity_gets_its_own_name_and_file() {
    let mut e = editor(W, H);
    make(&mut e, "Cube");
    make(&mut e, "Cube");
    assert_eq!(names(&e), ["Cube", "Cube.001"]);
    let files: Vec<String> = requests(&mut e)
        .into_iter()
        .filter_map(|r| match r {
            HostRequest::Write { file, .. } => Some(file),
            _ => None,
        })
        .collect();
    assert_eq!(files, ["Cube.prefab.mdix", "Cube.001.prefab.mdix"]);
}

#[test]
fn a_tap_on_a_prefab_places_a_copy_in_front_of_the_camera_and_selects_it() {
    let mut e = editor(W, H);
    make(&mut e, "Cube");
    let before = e.world().entity_count();
    tap_text(&mut e, "Cube");
    assert_eq!(e.world().entity_count(), before + 4);
    let root = e.selected().expect("the copy is selected");
    assert_eq!(e.world().name_of(root), "Cube.012", "a free name");
    let world = e.world().world();
    assert_eq!(world.parent(root), None);
    assert_eq!(world.children(root).len(), 2);
    let target = e.viewport().orbit.target;
    let at = world
        .get_static::<LocalTransform>(root)
        .unwrap()
        .translation;
    assert_eq!([at.x, at.y, at.z], [target[0], target[1] + 2.0, target[2]]);
    let member = world.get::<PrefabMember>(root).unwrap();
    assert_eq!(
        (member.prefab.as_str(), member.node.as_str()),
        ("Cube", "Cube")
    );
    // It is drawn, and has a row in sight.
    assert_eq!(e.world().box_count(), 16);
    tap_text(&mut e, "Hierarchy");
    assert!(shown(&e, "Cube.012"));
}

#[test]
fn copies_placed_one_after_another_stand_apart() {
    let mut e = editor(W, H);
    make(&mut e, "Cube");
    tap_text(&mut e, "Cube");
    let first = e.selected().unwrap();
    tap_text(&mut e, "Cube");
    let second = e.selected().unwrap();
    assert_ne!(first, second);
    let x = |e: &Editor, id| {
        let world = e.world().world();
        world
            .get_static::<LocalTransform>(id)
            .unwrap()
            .translation
            .x
    };
    assert!((x(&e, second) - x(&e, first) - 1.25).abs() < 1e-5);
    assert_ne!(e.world().name_of(first), e.world().name_of(second));
}

#[test]
fn a_prefab_of_a_placed_copy_keeps_the_node_ids() {
    let mut e = editor(W, H);
    make(&mut e, "Cube");
    tap_text(&mut e, "Cube");
    let copy = e.selected().unwrap();
    tap_text(&mut e, "Hierarchy");
    tap_text(&mut e, "+");
    tap_text(&mut e, "Make prefab");
    assert_eq!(names(&e), ["Cube"], "a placed copy: it asks first");
    tap_text(&mut e, "Copy everything in");
    assert_eq!(e.selected(), Some(copy));
    assert_eq!(names(&e), ["Cube", "Cube.012"]);
    let ids = |name: &str| -> Vec<String> {
        let prefab = e.prefabs().get(name).unwrap();
        prefab.nodes.iter().map(|n| n.id.clone()).collect()
    };
    assert_eq!(ids("Cube.012"), ids("Cube"));
}

#[test]
fn a_reset_of_the_scene_keeps_the_prefabs() {
    let mut e = editor(W, H);
    make(&mut e, "Cube");
    tap_text(&mut e, "WIDGETS");
    tap_text(&mut e, "Reset scene...");
    tap_text(&mut e, "Reset");
    assert_eq!(e.world().entity_count(), 12);
    assert_eq!(names(&e), ["Cube"]);
    tap_text(&mut e, "PREFABS");
    tap_text(&mut e, "Cube");
    assert_eq!(e.world().entity_count(), 16);
}

#[test]
fn deleting_a_prefab_asks_first_and_leaves_placed_copies() {
    let mut e = editor(W, H);
    make(&mut e, "Cube");
    tap_text(&mut e, "Cube");
    requests(&mut e);
    tap_text(&mut e, "Delete");
    assert!(shown(&e, "Delete Cube?"));
    tap_text(&mut e, "Cancel");
    assert!(!shown(&e, "Delete Cube?"));
    assert_eq!(names(&e), ["Cube"]);
    assert_eq!(requests(&mut e), []);

    tap_text(&mut e, "Delete");
    tap_top(&mut e, "Delete");
    assert!(names(&e).is_empty());
    assert!(shown(&e, "No prefabs yet."));
    assert_eq!(
        requests(&mut e),
        [HostRequest::Remove {
            file: "Cube.prefab.mdix".into()
        }]
    );
    assert_eq!(e.world().entity_count(), 16);
}

#[test]
fn copy_asks_the_host_for_the_clipboard() {
    let mut e = editor(W, H);
    make(&mut e, "Cube");
    requests(&mut e);
    tap_text(&mut e, "Copy");
    let text = e.prefabs().get("Cube").unwrap().to_mdix();
    assert_eq!(requests(&mut e), [HostRequest::Copy { text }]);
}

#[cfg(feature = "mdix")]
#[test]
fn what_one_run_wrote_the_next_loads_and_places() {
    let mut first = editor(W, H);
    make(&mut first, "Cube");
    let Some(HostRequest::Write { file, text }) = first.next_request() else {
        panic!("a write was asked for");
    };
    let mut second = editor(W, H);
    assert!(second.load_prefab(&file, &text));
    second.frame(0.016);
    tap_text(&mut second, "Project");
    tap_text(&mut second, "Cube");
    assert_eq!(second.world().entity_count(), 16);
    // The same file text: the order of a value's keys in memory does not count.
    let written = |e: &Editor| e.prefabs().get("Cube").unwrap().to_mdix();
    assert_eq!(written(&second), written(&first));
    assert_eq!(requests(&mut second), [], "loading asks for nothing");
}

#[test]
fn a_file_that_cannot_be_read_is_logged_and_never_written_over() {
    let mut e = editor(W, H);
    assert!(!e.load_prefab("Cube.prefab.mdix", "{ nonsense"));
    e.frame(0.016);
    tap_text(&mut e, "Console");
    assert!(
        texts(&e)
            .iter()
            .any(|s| s.starts_with("Cube.prefab.mdix: ")),
        "{:?}",
        texts(&e)
    );
    make(&mut e, "Cube");
    assert_eq!(names(&e), ["Cube.001"]);
    assert!(matches!(
        &requests(&mut e)[..],
        [HostRequest::Write { file, .. }] if file == "Cube.001.prefab.mdix"
    ));
}

#[test]
fn a_copy_placed_while_playing_is_gone_when_play_ends() {
    let mut e = editor(W, H);
    make(&mut e, "Cube");
    tap_text(&mut e, "Play");
    tap_text(&mut e, "Cube");
    assert_eq!(e.world().entity_count(), 16);
    tap_text(&mut e, "Edit");
    assert_eq!(e.world().entity_count(), 12);
    assert_eq!(names(&e), ["Cube"]);
}

#[test]
fn a_copy_placed_before_play_comes_back_as_it_was() {
    let mut e = editor(W, H);
    make(&mut e, "Cube");
    tap_text(&mut e, "Cube");
    let copy = e.selected().unwrap();
    tap_text(&mut e, "Play");
    for _ in 0..20 {
        e.frame(0.05);
    }
    tap_text(&mut e, "Edit");
    let member = e.world().world().get::<PrefabMember>(copy).unwrap();
    assert_eq!(member.prefab, "Cube");
}

#[test]
fn a_new_prefab_is_scrolled_into_sight_in_a_long_list() {
    let mut e = editor(W, H);
    for i in 0..30 {
        assert!(e.load_prefab(&format!("A{i:02}.mdix"), &small(&format!("A{i:02}"))));
    }
    e.frame(0.016);
    make(&mut e, "Cube");
    assert!(shown(&e, "4 parts"), "{:?}", texts(&e));
    assert!(!shown(&e, "A00"));
}

#[test]
fn the_project_tab_switches_between_widgets_and_prefabs() {
    let mut e = editor(W, H);
    tap_text(&mut e, "Project");
    assert!(shown(&e, "Reset scene..."));
    tap_text(&mut e, "PREFABS");
    assert!(shown(&e, "No prefabs yet."));
    assert!(!shown(&e, "Reset scene..."));
    tap_text(&mut e, "WIDGETS");
    assert!(shown(&e, "Reset scene..."));
    assert!(!shown(&e, "No prefabs yet."));
}

#[test]
fn the_menu_with_a_selection_fits_the_screen_both_ways_up() {
    for (w, h) in [(W, H), (H, W)] {
        let mut e = editor(w, h);
        tap_text(&mut e, "Cube");
        tap_text(&mut e, "+");
        for item in ["New cube", "Child empty", "Make prefab", "Delete Cube"] {
            let at = found(&e, item);
            assert_eq!(at.len(), 1, "{item} at {w}x{h}");
            let (x, y, size) = at[0];
            assert!(
                x >= 0.0 && x < w && y >= 0.0 && y + size <= h,
                "{item} at {w}x{h}"
            );
        }
    }
}

#[test]
fn a_copy_placed_while_playing_falls_like_any_added_shape() {
    let mut e = editor(W, H);
    tap_text(&mut e, "Hierarchy");
    tap_text(&mut e, "+");
    tap_text(&mut e, "New sphere");
    tap_text(&mut e, "+");
    tap_text(&mut e, "Make prefab");
    // Play has stepped before the copy exists: only new bodies can move it.
    tap_text(&mut e, "Play");
    e.frame(1.0 / 60.0);
    tap_text(&mut e, "Sphere");
    let copy = e.selected().unwrap();
    let start = e.world().position_of(copy).unwrap()[1];
    for _ in 0..90 {
        e.frame(1.0 / 60.0);
    }
    let end = e.world().position_of(copy).unwrap()[1];
    assert!(end < start - 1.0, "from {start} to {end}");
}

// ── placed instances ────────────────────────────────────────────────────────

/// Tall enough that the whole inspector of one entity is in sight.
const TALL: f32 = 4800.0;

/// A `Cube` prefab and one copy of it, selected, with its inspector showing.
#[track_caller]
fn placed() -> (Editor, Entity) {
    let mut e = editor(W, TALL);
    make(&mut e, "Cube");
    tap_text(&mut e, "Cube");
    let copy = e.selected().unwrap();
    tap_text(&mut e, "Inspector");
    requests(&mut e);
    (e, copy)
}

fn half_x(e: &Editor, id: Entity) -> f64 {
    let rows = e.world().inspect(id);
    let mut numbers = rows.iter().flat_map(|r| &r.numbers);
    numbers.find(|n| n.path == "half.x").unwrap().value
}

/// Types `to` into the first half extent of the selected box.
#[track_caller]
fn set_half_x(e: &mut Editor, to: &str) {
    tap_text(e, "0.50");
    tap_text(e, to);
    tap_text(e, "Done");
}

/// Whether the console has a line with `s` in it. The inspector shows again
/// afterwards.
#[track_caller]
fn logged(e: &mut Editor, s: &str) -> bool {
    tap_text(e, "Console");
    let found = texts(e).iter().any(|line| line.contains(s));
    tap_text(e, "Inspector");
    found
}

/// Places another copy of the prefab `name` from the project tab.
#[track_caller]
fn place_another(e: &mut Editor, name: &str) -> Entity {
    tap_text(e, "Project");
    tap_text(e, name);
    e.selected().unwrap()
}

#[test]
fn a_changed_component_is_marked_and_the_mark_puts_it_back() {
    let (mut e, copy) = placed();
    assert!(!shown(&e, "changed"));
    set_half_x(&mut e, "2");
    assert_eq!(half_x(&e, copy), 2.0);
    assert!(shown(&e, "Cube, 1 changed"), "{:?}", texts(&e));
    tap_text(&mut e, "changed");
    assert!(shown(&e, "Apply BoxShape"));
    tap_text(&mut e, "Revert BoxShape");
    assert_eq!(half_x(&e, copy), 0.5);
    assert!(!shown(&e, "changed"));
    assert!(!shown(&e, "Apply BoxShape"), "the menu is gone");
    assert!(logged(&mut e, "reverted 1 on Cube.012"));
    assert_eq!(requests(&mut e), [], "nothing to write");
}

#[test]
fn the_prefab_button_offers_what_can_be_done_and_a_tap_outside_closes_it() {
    let (mut e, _) = placed();
    tap_text(&mut e, "Prefab");
    for item in [
        "Revert entity",
        "Apply entity",
        "Revert all",
        "Apply all",
        "Save as variant",
        "Unpack",
        "Unpack completely",
    ] {
        assert!(shown(&e, item), "{item}");
    }
    tap(&mut e, (10.0, 400.0, 10.0));
    assert!(!shown(&e, "Revert all"));
    // Only an instance has the button.
    tap_text(&mut e, "Hierarchy");
    tap_text(&mut e, "Cube.007");
    tap_text(&mut e, "Inspector");
    assert!(!shown(&e, "Prefab"), "{:?}", texts(&e));
}

#[test]
fn applying_writes_the_prefab_and_the_next_copy_has_it() {
    let (mut e, copy) = placed();
    set_half_x(&mut e, "2");
    requests(&mut e);
    tap_text(&mut e, "Prefab");
    tap_text(&mut e, "Apply all");
    assert!(!shown(&e, "changed"), "{:?}", texts(&e));
    let written = e.prefabs().get("Cube").unwrap().to_mdix();
    assert_eq!(
        requests(&mut e),
        [HostRequest::Write {
            file: "Cube.prefab.mdix".into(),
            text: written
        }]
    );
    assert!(logged(&mut e, "applied 1"));
    let next = place_another(&mut e, "Cube");
    assert_ne!(next, copy);
    assert_eq!(half_x(&e, next), 2.0);
}

#[test]
fn a_variant_is_saved_and_applying_to_it_then_asks_where() {
    let (mut e, copy) = placed();
    set_half_x(&mut e, "2");
    tap_text(&mut e, "Prefab");
    tap_text(&mut e, "Save as variant");
    assert_eq!(names(&e), ["Cube", "Cube.001"]);
    let variant = e.prefabs().get("Cube.001").unwrap();
    assert_eq!(variant.base.as_ref().unwrap().name, "Cube");
    assert!(shown(&e, "Cube.001"), "the instance says what it is of now");
    assert!(!shown(&e, "changed"), "{:?}", texts(&e));
    assert!(matches!(
        &requests(&mut e)[..],
        [HostRequest::Write { file, .. }] if file == "Cube.001.prefab.mdix"
    ));

    tap_text(&mut e, "2.00"); // the height it was placed at comes first
    tap_text(&mut e, "Esc");
    let at = *found(&e, "2.00").last().unwrap();
    tap(&mut e, at);
    tap_text(&mut e, "3");
    tap_text(&mut e, "Done");
    assert_eq!(half_x(&e, copy), 3.0);
    tap_text(&mut e, "Prefab");
    tap_text(&mut e, "Apply all");
    assert_eq!(requests(&mut e), [], "it asks first");
    assert!(shown(&e, "Into Cube.001"));
    tap_text(&mut e, "Into base Cube");
    // The base takes the value and the variant stops overriding it.
    let mut written: Vec<String> = requests(&mut e)
        .into_iter()
        .filter_map(|r| match r {
            HostRequest::Write { file, .. } => Some(file),
            _ => None,
        })
        .collect();
    written.sort();
    assert_eq!(written, ["Cube.001.prefab.mdix", "Cube.prefab.mdix"]);
    assert!(e.prefabs().get("Cube.001").unwrap().overrides.is_empty());
    assert_eq!(half_x(&e, copy), 3.0);
    assert!(!shown(&e, "changed"), "{:?}", texts(&e));
    let next = place_another(&mut e, "Cube");
    assert_eq!(half_x(&e, next), 3.0);
}

#[test]
fn unpacking_leaves_ordinary_entities() {
    let (mut e, copy) = placed();
    let before = e.world().entity_count();
    tap_text(&mut e, "Prefab");
    tap_text(&mut e, "Unpack");
    assert!(!shown(&e, "Prefab"), "{:?}", texts(&e));
    let world = e.world().world();
    assert!(world.get::<PrefabInstance>(copy).is_none());
    assert!(world.get::<PrefabMember>(copy).is_none());
    assert_eq!(e.world().entity_count(), before);
    assert!(logged(&mut e, "unpacked Cube.012"));
}

#[test]
fn a_prefab_made_of_a_placed_copy_can_keep_the_link() {
    let (mut e, _) = placed();
    tap_text(&mut e, "Hierarchy");
    tap_text(&mut e, "+");
    tap_text(&mut e, "Make prefab");
    tap_text(&mut e, "Keep links");
    assert_eq!(names(&e), ["Cube", "Cube.012"]);
    let made = e.prefabs().get("Cube.012").unwrap();
    assert_eq!(made.base.as_ref().unwrap().name, "Cube");
    assert!(made.nodes.is_empty());
    assert!(shown(&e, "variant"), "{:?}", texts(&e));
}

#[test]
fn child_is_offered_only_with_a_selection() {
    let mut e = editor(W, TALL);
    assert!(e.load_prefab("Box.prefab.mdix", &small("Box")));
    e.frame(0.016);
    tap_text(&mut e, "Project");
    tap_text(&mut e, "PREFABS");
    assert!(shown(&e, "Box"));
    assert!(!shown(&e, "Child"));
    tap_text(&mut e, "Hierarchy");
    tap_text(&mut e, "Cube.007");
    tap_text(&mut e, "Project");
    assert!(shown(&e, "Child"));
}

#[test]
fn a_prefab_placed_under_the_selection_is_nested_in_what_is_made_of_it() {
    let mut e = editor(W, TALL);
    make(&mut e, "Cube");
    tap_text(&mut e, "Hierarchy");
    tap_text(&mut e, "Cube.007");
    let holder = e.selected().unwrap();
    tap_text(&mut e, "Project");
    tap_text(&mut e, "Child");
    let copy = e.selected().unwrap();
    assert_ne!(copy, holder);
    let world = e.world().world();
    assert_eq!(world.parent(copy), Some(holder));
    let at = world
        .get_static::<LocalTransform>(copy)
        .unwrap()
        .translation;
    assert_eq!([at.x, at.y, at.z], [0.0, 1.5, 0.0]);

    make(&mut e, "Cube.007");
    assert_eq!(names(&e), ["Cube"], "it asks first");
    tap_text(&mut e, "Keep links");
    assert_eq!(names(&e), ["Cube", "Cube.007"]);
    let outer = e.prefabs().get("Cube.007").unwrap();
    let nested = outer.nodes.iter().find_map(|n| n.prefab.as_ref()).unwrap();
    assert_eq!(nested.name, "Cube");

    // Deleting the inner one names who needs it.
    tap_text(&mut e, "Delete");
    assert!(shown(&e, "Delete Cube?"));
    assert!(shown(&e, "Needed by Cube.007."), "{:?}", texts(&e));
    tap_text(&mut e, "Cancel");
    assert_eq!(names(&e), ["Cube", "Cube.007"]);
}

#[test]
fn the_prefab_menu_fits_the_screen_both_ways_up() {
    for (w, h) in [(W, H), (H, W)] {
        let mut e = editor(w, h);
        make(&mut e, "Cube");
        tap_text(&mut e, "Cube");
        tap_text(&mut e, "Inspector");
        tap_text(&mut e, "Prefab");
        for item in ["Revert entity", "Unpack completely"] {
            let (x, y, size) = *found(&e, item).first().expect(item);
            assert!(x >= 0.0 && y >= 0.0, "{item} at {x} {y}");
            assert!(x < w && y + size <= h, "{item} at {x} {y} of {w} x {h}");
        }
    }
}
