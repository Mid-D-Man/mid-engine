// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui.md, section "edit.rs"
// ============================================================================
//! Editing a line of text and a numeric field: the caret and selection, what is accepted, commit and cancel, scrubbing.

use mid_ui::{Cursor, EventKind as K, LineEdit, NumberField, Point, Style, TextEvent as T, Tree};

fn ins(s: &str) -> T {
    T::Insert(s.to_string())
}

fn digits(s: &str) -> bool {
    s.chars().all(|c| c.is_ascii_digit())
}

// ── LineEdit ────────────────────────────────────────────────────────────────

#[test]
fn typing_puts_text_at_the_caret_and_moves_it() {
    let mut e = LineEdit::new();
    assert!(e.insert("ab"));
    assert_eq!((e.text(), e.caret(), e.has_selection()), ("ab", 2, false));
    e.move_caret(Cursor::Left, false);
    assert!(e.insert("X"));
    assert_eq!((e.text(), e.caret()), ("aXb", 2));
    assert!(!e.insert(""), "nothing to insert");
}

#[test]
fn typing_over_a_selection_replaces_it() {
    let mut e = LineEdit::new();
    e.set_text("hello");
    e.select_all();
    assert_eq!(e.selection(), 0..5);
    assert!(e.insert("x"));
    assert_eq!((e.text(), e.caret(), e.has_selection()), ("x", 1, false));
    e.set_text("abcdef");
    e.move_caret(Cursor::Start, false);
    e.move_caret(Cursor::Right, true);
    e.move_caret(Cursor::Right, true);
    assert_eq!(e.selection(), 0..2);
    e.insert("Z");
    assert_eq!(e.text(), "Zcdef");
}

#[test]
fn backspace_and_delete_remove_a_character_or_the_selection() {
    let mut e = LineEdit::new();
    e.set_text("abc");
    assert!(e.backspace());
    assert_eq!((e.text(), e.caret()), ("ab", 2));
    e.move_caret(Cursor::Start, false);
    assert!(!e.backspace(), "nothing before the caret");
    assert!(e.delete());
    assert_eq!((e.text(), e.caret()), ("b", 0));
    e.move_caret(Cursor::End, false);
    assert!(!e.delete(), "nothing after the caret");
    e.select_all();
    assert!(e.delete());
    assert_eq!((e.text(), e.caret()), ("", 0));
    e.set_text("xyz");
    e.select_all();
    assert!(e.backspace());
    assert_eq!(e.text(), "");
}

#[test]
fn characters_of_more_than_one_byte_are_never_split() {
    let mut e = LineEdit::new();
    e.set_text("a\u{e9}\u{65e5}b"); // 1, 2, 3 and 1 bytes
    assert_eq!(e.caret(), 7);
    e.move_caret(Cursor::Left, false);
    e.move_caret(Cursor::Left, false);
    assert_eq!(e.caret(), 3, "before the 3-byte character");
    e.move_caret(Cursor::Left, false);
    assert_eq!(e.caret(), 1);
    assert!(e.delete(), "deletes the 2-byte character whole");
    assert_eq!(e.text(), "a\u{65e5}b");
    e.move_caret(Cursor::Right, false);
    assert!(e.backspace(), "and the 3-byte one whole");
    assert_eq!((e.text(), e.caret()), ("ab", 1));
}

#[test]
fn a_move_without_select_collapses_a_selection_to_the_end_it_goes_toward() {
    let mut e = LineEdit::new();
    e.set_text("abcdef");
    e.move_caret(Cursor::Start, false);
    e.move_caret(Cursor::Right, false);
    e.move_caret(Cursor::Right, true);
    e.move_caret(Cursor::Right, true); // selects 1..3, caret at 3
    e.move_caret(Cursor::Left, false);
    assert_eq!((e.caret(), e.has_selection()), (1, false), "left goes to the start of the selection");
    e.move_caret(Cursor::Right, true);
    e.move_caret(Cursor::Right, true);
    e.move_caret(Cursor::Right, false);
    assert_eq!((e.caret(), e.has_selection()), (3, false), "right goes to the end of it");
    e.move_caret(Cursor::End, true);
    e.move_caret(Cursor::Left, true);
    assert_eq!(e.selection(), 3..5, "a move with select shrinks it from the caret end");
}

#[test]
fn a_line_the_accept_function_refuses_is_not_made_and_the_edit_is_all_or_nothing() {
    let mut e = LineEdit::with_accept(digits);
    assert!(e.insert("12"));
    assert!(!e.insert("a"));
    assert!(!e.insert("3x"), "one bad character refuses the whole text");
    assert_eq!((e.text(), e.caret()), ("12", 2));
    let mut e = LineEdit::with_accept(|s| !s.contains("--"));
    assert!(e.insert("-"));
    assert!(!e.insert("-"), "the accept function sees the whole line, not the character");
    assert_eq!(e.text(), "-");
}

#[test]
fn the_length_limit_counts_characters_and_refuses_the_whole_insert() {
    let mut e = LineEdit::new().with_max_chars(3);
    assert!(e.insert("ab"));
    assert!(!e.insert("cd"), "would make 4");
    assert!(e.insert("c"));
    assert!(!e.insert("d"));
    assert_eq!(e.text(), "abc");
    e.set_text("\u{65e5}\u{65e5}\u{65e5}\u{65e5}\u{65e5}");
    assert_eq!(e.text().chars().count(), 3, "set_text cuts to the limit by characters");
}

#[test]
fn apply_says_whether_anything_changed() {
    let mut e = LineEdit::new();
    assert!(e.apply(&ins("hi")));
    assert!(!e.apply(&T::Move { to: Cursor::End, select: false }), "already there");
    assert!(e.apply(&T::Move { to: Cursor::Start, select: true }));
    assert!(e.apply(&T::SelectAll) || e.selection() == (0..2), "selected already by the move");
    assert!(!e.apply(&T::SelectAll), "second time is nothing");
    for ev in [T::Commit, T::Cancel, T::ToggleSign] {
        assert!(!e.apply(&ev), "{ev:?} is not the line's");
    }
    assert!(e.apply(&T::Backspace));
    assert!(!e.apply(&T::Delete), "empty");
}

#[test]
fn set_text_puts_the_caret_at_the_end_and_clears_the_selection() {
    let mut e = LineEdit::new();
    e.set_text("abc");
    e.select_all();
    e.set_text("xy");
    assert_eq!((e.caret(), e.has_selection(), e.text()), (2, false, "xy"));
}

#[test]
fn a_long_run_of_random_edits_keeps_the_caret_on_a_boundary_and_the_text_accepted() {
    fn ok(s: &str) -> bool {
        !s.contains("zz")
    }
    let mut e = LineEdit::with_accept(ok).with_max_chars(12);
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let pieces = ["a", "z", "zz", "\u{e9}", "\u{65e5}", "12", " ", "abc"];
    for _ in 0..20_000 {
        let ev = match rnd() % 9 {
            0 => ins(pieces[(rnd() % pieces.len() as u64) as usize]),
            1 => T::Backspace,
            2 => T::Delete,
            3 => T::Move { to: Cursor::Left, select: rnd() % 2 == 0 },
            4 => T::Move { to: Cursor::Right, select: rnd() % 2 == 0 },
            5 => T::Move { to: Cursor::Start, select: rnd() % 2 == 0 },
            6 => T::Move { to: Cursor::End, select: rnd() % 2 == 0 },
            7 => T::SelectAll,
            _ => ins(pieces[(rnd() % pieces.len() as u64) as usize]),
        };
        e.apply(&ev);
        let t = e.text();
        let r = e.selection();
        assert!(e.caret() <= t.len() && t.is_char_boundary(e.caret()), "caret {} in {t:?}", e.caret());
        assert!(r.end <= t.len() && t.is_char_boundary(r.start) && t.is_char_boundary(r.end), "{r:?} in {t:?}");
        assert!(ok(t) && t.chars().count() <= 12, "{t:?}");
    }
}

// ── NumberField: the value and how it is shown ──────────────────────────────

#[test]
fn the_value_is_shown_with_its_decimals_and_held_the_same_way() {
    let mut f = NumberField::new(25.6);
    assert_eq!(f.display(), "25.60");
    f.set_value(1.23456);
    assert_eq!((f.value(), f.display()), (1.23, "1.23".to_string()), "rounded to the decimals it shows");
    let g = NumberField::new(3.0).with_decimals(0);
    assert_eq!(g.display(), "3");
    let h = NumberField::new(-0.001);
    assert_eq!(h.display(), "0.00", "not -0.00");
    let wide = NumberField::new(1.0).with_decimals(200);
    assert_eq!(wide.display().len(), "1.".len() + 9, "at most 9 decimals");
}

#[test]
fn the_range_holds_the_value_and_a_bound_that_is_not_a_number_is_ignored() {
    let mut f = NumberField::new(50.0).with_range(0.0, 10.0);
    assert_eq!(f.value(), 10.0, "brought inside when the range is set");
    f.set_value(-5.0);
    assert_eq!(f.value(), 0.0);
    let swapped = NumberField::new(5.0).with_range(10.0, 0.0);
    assert_eq!(swapped.value(), 5.0);
    let mut kept = NumberField::new(5.0).with_range(0.0, 10.0).with_range(f64::NAN, 1.0);
    kept.set_value(8.0);
    assert_eq!(kept.value(), 8.0, "the NaN bound changed nothing");
    f.set_value(f64::NAN);
    f.set_value(f64::INFINITY);
    assert_eq!(f.value(), 0.0, "not numbers: ignored");
}

// ── NumberField: typing ─────────────────────────────────────────────────────

#[test]
fn opening_the_line_selects_it_all_so_the_first_digit_replaces_the_value() {
    let mut f = NumberField::new(25.6);
    f.begin_edit();
    assert!(f.is_editing());
    assert_eq!((f.display(), f.selection(), f.caret()), ("25.60".to_string(), Some(0..5), Some(5)));
    assert_eq!(f.text_event(&ins("7")), None, "typing does not change the value yet");
    assert_eq!(f.display(), "7");
    assert_eq!(f.text_event(&T::Commit), Some(7.0));
    assert_eq!((f.is_editing(), f.display()), (false, "7.00".to_string()));
}

#[test]
fn only_a_number_in_the_making_can_be_typed() {
    let mut f = NumberField::new(0.0);
    f.begin_edit();
    f.text_event(&ins("1"));
    for refused in ["a", "e", "-", "1-", " ", "1.2.3", "1,5"] {
        f.text_event(&ins(refused));
        assert_eq!(f.display(), "1", "{refused:?} is refused");
    }
    f.text_event(&ins("."));
    assert_eq!(f.display(), "1.");
    f.text_event(&ins("."));
    assert_eq!(f.display(), "1.", "a second point");
    f.text_event(&ins("5"));
    assert_eq!(f.display(), "1.5");
    f.text_event(&T::Move { to: Cursor::Start, select: false });
    f.text_event(&ins("-"));
    assert_eq!(f.display(), "-1.5", "a minus at the start");
    f.text_event(&ins("-"));
    assert_eq!(f.display(), "-1.5", "not two");
    f.text_event(&T::SelectAll);
    f.text_event(&ins("-"));
    f.text_event(&ins("."));
    f.text_event(&ins("5"));
    assert_eq!(f.display(), "-.5");
    assert_eq!(f.text_event(&T::Commit), Some(-0.5));
}

#[test]
fn a_line_that_is_not_a_number_goes_back_to_the_value_when_committed() {
    for junk in ["", "-", ".", "-."] {
        let mut f = NumberField::new(4.0);
        f.begin_edit();
        f.text_event(&T::SelectAll);
        f.text_event(&T::Backspace);
        if !junk.is_empty() {
            f.text_event(&ins(junk));
        }
        assert_eq!(f.display(), junk);
        assert_eq!(f.text_event(&T::Commit), None, "{junk:?}");
        assert_eq!((f.value(), f.is_editing(), f.display()), (4.0, false, "4.00".to_string()));
    }
}

#[test]
fn a_committed_value_is_rounded_and_brought_inside_the_range() {
    let mut f = NumberField::new(1.0).with_range(0.0, 10.0);
    f.begin_edit();
    f.text_event(&ins("99"));
    assert_eq!(f.text_event(&T::Commit), Some(10.0));
    f.begin_edit();
    f.text_event(&ins("1.239"));
    assert_eq!(f.text_event(&T::Commit), Some(1.24));
    f.begin_edit();
    f.text_event(&ins("-5"));
    assert_eq!(f.text_event(&T::Commit), Some(0.0));
}

#[test]
fn committing_the_same_value_says_nothing_changed_and_still_ends_the_line() {
    let mut f = NumberField::new(2.5);
    f.begin_edit();
    assert_eq!(f.text_event(&T::Commit), None);
    assert!(!f.is_editing());
    f.begin_edit();
    f.text_event(&ins("2.50"));
    assert_eq!(f.text_event(&T::Commit), None, "typed the same number");
}

#[test]
fn cancel_goes_back_and_a_value_set_meanwhile_is_what_it_goes_back_to() {
    let mut f = NumberField::new(2.5);
    f.begin_edit();
    f.text_event(&ins("9"));
    f.set_value(7.0);
    assert_eq!(f.display(), "9", "the line being typed is left alone");
    assert_eq!(f.text_event(&T::Cancel), None);
    assert_eq!((f.is_editing(), f.value(), f.display()), (false, 7.0, "7.00".to_string()));
}

#[test]
fn the_sign_flips_in_the_line_and_only_while_typing() {
    let mut f = NumberField::new(5.0);
    f.text_event(&T::ToggleSign);
    assert_eq!(f.display(), "5.00", "not typing: nothing");
    f.begin_edit();
    f.text_event(&T::ToggleSign);
    assert_eq!(f.display(), "-5.00");
    f.text_event(&T::ToggleSign);
    assert_eq!(f.display(), "5.00");
    f.text_event(&T::SelectAll);
    f.text_event(&T::Backspace);
    f.text_event(&T::ToggleSign);
    assert_eq!(f.display(), "-");
    assert_eq!(f.text_event(&T::Commit), None, "a lone minus is not a number");
    assert_eq!(f.value(), 5.0);
}

#[test]
fn typing_events_do_nothing_when_no_line_is_open() {
    let mut f = NumberField::new(1.0);
    for ev in [ins("5"), T::Backspace, T::Delete, T::SelectAll, T::Move { to: Cursor::End, select: false }, T::Commit, T::Cancel] {
        assert_eq!(f.text_event(&ev), None);
    }
    assert_eq!((f.value(), f.is_editing(), f.caret(), f.selection()), (1.0, false, None, None));
}

// ── NumberField: scrubbing ──────────────────────────────────────────────────

#[test]
fn dragging_sideways_changes_the_value_by_the_scrub_rate() {
    let mut f = NumberField::new(10.0).with_scrub(0.5);
    assert_eq!(f.scrub(4.0), None, "no drag started");
    f.scrub_start();
    assert_eq!(f.scrub(10.0), Some(15.0));
    assert_eq!(f.scrub(10.0), Some(20.0), "it adds up from where the drag began");
    assert_eq!(f.scrub(-40.0), Some(0.0));
    f.scrub_end();
    assert_eq!(f.scrub(4.0), None, "the drag is over");
    assert_eq!(f.value(), 0.0);
}

#[test]
fn a_scrub_is_rounded_clamped_and_ignores_what_is_not_a_number() {
    let mut f = NumberField::new(0.0).with_scrub(0.01).with_range(-1.0, 1.0).with_decimals(2);
    f.scrub_start();
    assert_eq!(f.scrub(1.0), Some(0.01));
    assert_eq!(f.scrub(0.4), None, "0.014 rounds back to 0.01");
    assert_eq!(f.scrub(f64::NAN), None);
    assert_eq!(f.scrub(10_000.0), Some(1.0), "clamped");
    assert_eq!(f.scrub(10_000.0), None, "and stays");
    assert_eq!(f.scrub(-1_000_000.0), Some(-1.0));
}

#[test]
fn starting_a_drag_takes_what_was_being_typed_first() {
    let mut f = NumberField::new(1.0);
    f.begin_edit();
    f.text_event(&ins("3"));
    assert_eq!(f.scrub_start(), Some(3.0));
    assert!(!f.is_editing());
    assert_eq!(f.scrub(10.0), Some(4.0), "the drag starts from the typed value");
}

// ── NumberField and the input layer's events ────────────────────────────────

#[test]
fn a_drag_event_scrubs_by_its_sideways_part_and_only_for_its_own_node() {
    let (mine, other) = {
        let mut t = Tree::<f32>::new(Style::default());
        (t.add_child(t.root(), Style::default()).unwrap(), t.add_child(t.root(), Style::default()).unwrap())
    };
    let mut f = NumberField::new(0.0).with_scrub(1.0);
    let p = |x: f32, y: f32| Point::new(x, y);
    assert_eq!(f.handle(mine, &K::DragStart { node: mine, start: p(0.0, 0.0) }), None);
    assert_eq!(f.handle(mine, &K::Drag { node: mine, pos: p(0.0, 0.0), delta: p(5.0, -40.0) }), Some(5.0), "x, not y");
    assert_eq!(f.handle(mine, &K::Drag { node: other, pos: p(0.0, 0.0), delta: p(5.0, 0.0) }), None);
    assert_eq!(f.handle(mine, &K::DragEnd { node: mine, velocity: p(0.0, 0.0), cancelled: false }), None);
    assert_eq!(f.handle(mine, &K::Drag { node: mine, pos: p(0.0, 0.0), delta: p(5.0, 0.0) }), None, "the drag ended");
    assert_eq!(f.value(), 5.0);
}

#[test]
fn the_focus_opens_the_line_and_losing_it_takes_what_was_typed() {
    let (mine, other) = {
        let mut t = Tree::<f32>::new(Style::default());
        (t.add_child(t.root(), Style::default()).unwrap(), t.add_child(t.root(), Style::default()).unwrap())
    };
    let mut f = NumberField::new(1.0);
    assert_eq!(f.handle(mine, &K::<f32>::Focused { node: Some(mine) }), None);
    assert!(f.is_editing());
    f.text_event(&ins("8"));
    assert_eq!(f.handle(mine, &K::<f32>::Focused { node: Some(other) }), Some(8.0), "the focus went to another field");
    assert!(!f.is_editing());
    f.handle(mine, &K::<f32>::Focused { node: Some(mine) });
    f.text_event(&ins("9"));
    assert_eq!(f.handle(mine, &K::<f32>::Focused { node: None }), Some(9.0), "the focus was cleared");
    f.handle(mine, &K::<f32>::Focused { node: Some(other) });
    assert_eq!(f.value(), 9.0, "another field's focus with nothing typed changes nothing");
}

#[test]
fn a_tap_on_a_field_that_kept_the_focus_opens_the_line_again() {
    let (mine, other) = {
        let mut t = Tree::<f32>::new(Style::default());
        (t.add_child(t.root(), Style::default()).unwrap(), t.add_child(t.root(), Style::default()).unwrap())
    };
    let mut f = NumberField::new(1.0);
    f.begin_edit();
    f.text_event(&T::Commit);
    assert!(!f.is_editing());
    f.handle(mine, &K::<f32>::Activated { node: other });
    assert!(!f.is_editing(), "a tap on another node");
    f.handle(mine, &K::<f32>::Activated { node: mine });
    assert!(f.is_editing());
}

#[test]
fn handle_takes_events_of_either_scalar() {
    let (mine, _) = {
        let mut t = Tree::<f64>::new(Style::default());
        (t.add_child(t.root(), Style::default()).unwrap(), ())
    };
    let mut f = NumberField::new(0.0).with_scrub(0.5);
    f.handle(mine, &K::DragStart { node: mine, start: Point::new(0.0f64, 0.0) });
    assert_eq!(f.handle(mine, &K::Drag { node: mine, pos: Point::new(0.0f64, 0.0), delta: Point::new(8.0f64, 0.0) }), Some(4.0));
}

// ── a long run ──────────────────────────────────────────────────────────────

#[test]
fn a_long_run_of_random_typing_and_scrubbing_keeps_the_value_inside_and_the_display_honest() {
    let mut f = NumberField::new(3.0).with_range(-100.0, 100.0).with_decimals(2).with_scrub(0.25);
    let mut seed = 0x1234_5678_9ABC_DEF1u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let pieces = ["0", "1", "5", "9", ".", "-", "12", "7.5", "a", "e"];
    for _ in 0..30_000 {
        match rnd() % 10 {
            0 => f.begin_edit(),
            1..=3 => {
                f.text_event(&ins(pieces[(rnd() % pieces.len() as u64) as usize]));
            }
            4 => {
                f.text_event(&T::Backspace);
            }
            5 => {
                f.text_event(&T::ToggleSign);
            }
            6 => {
                f.text_event(&T::Commit);
            }
            7 => {
                f.text_event(&T::Cancel);
            }
            8 => {
                f.scrub_start();
                f.scrub((rnd() % 400) as f64 - 200.0);
                f.scrub_end();
            }
            _ => f.set_value((rnd() % 1000) as f64 / 3.0 - 150.0),
        }
        let v = f.value();
        assert!(v.is_finite() && (-100.0..=100.0).contains(&v), "{v}");
        if !f.is_editing() {
            let shown: f64 = f.display().parse().expect("a value shows as a number");
            assert!((shown - v).abs() < 1e-9, "{shown} against {v}");
            assert!(f.display().split('.').nth(1).is_some_and(|d| d.len() == 2), "{}", f.display());
        }
    }
}
