// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui-text.md, section "book.rs"
// ============================================================================
//! The book behind the content keys and the measure it gives the solver: the three numbers worked out by hand, the keys it does not know,
//! and the solver using it on a real tree.

mod common;

use common::*;
use mid_text::{Align, Span};
use mid_ui::{layout, ContentKey, Measure, Size, Sizing, Style, Tree};
use mid_ui_text::TextBook;

fn line<M: Measure<f32>>(m: &M, k: ContentKey) -> f32 {
    m.line_width(k)
}

#[test]
fn the_three_numbers_of_one_text_are_the_widths_and_the_height_of_its_layout() {
    let mut b = pixel_book();
    let k = b.plain("ab cd efg", style(10.0), white());
    // One pixel a letter: nine in all, the widest word three. A line is 11 high.
    assert_eq!(line(&b, k), 9.0);
    assert_eq!(Measure::<f32>::min_content_width(&b, k), 3.0);
    let h = |w: f32| Measure::<f32>::wrapped_height(&b, k, w);
    assert_eq!(h(f32::INFINITY), 11.0);
    assert_eq!(h(9.0), 11.0);
    assert_eq!(h(8.0), 22.0, "'efg' no longer fits beside 'ab cd'");
    assert_eq!(h(5.0), 22.0);
    assert_eq!(h(4.0), 33.0);
    assert_eq!(h(0.0), 33.0, "a width of nothing is the widest word, one word to a line");
    assert_eq!(h(-5.0), 33.0);
    assert_eq!(h(f32::NAN), 11.0, "no number is no limit");
}

#[test]
fn hard_breaks_make_lines_and_the_widest_line_is_the_width() {
    let mut b = pixel_book();
    let k = b.plain("ab\ncdef\n\ng", style(10.0), white());
    assert_eq!(line(&b, k), 4.0);
    assert_eq!(Measure::<f32>::min_content_width(&b, k), 4.0);
    assert_eq!(Measure::<f32>::wrapped_height(&b, k, f32::INFINITY), 44.0, "four lines, one of them empty");
}

#[test]
fn spans_of_two_sizes_are_measured_as_the_layout_of_all_of_them() {
    let mut b = pixel_book();
    let k = b.add(vec![Span::new("ab", style(10.0), white()), Span::new("cd", style(20.0), white())]);
    // 1 + 1 + 2 + 2 pixels. The 20 pixel span has the box: 16 above the baseline and 6 below.
    assert_eq!(line(&b, k), 6.0);
    assert_eq!(Measure::<f32>::wrapped_height(&b, k, f32::INFINITY), 22.0);
}

#[test]
fn a_key_the_book_does_not_have_has_no_size() {
    let mut b = pixel_book();
    let k = b.plain("abc", style(10.0), white());
    for other in [ContentKey(k.0 + 1), ContentKey(u64::MAX), ContentKey(99)] {
        assert_eq!(line(&b, other), 0.0);
        assert_eq!(Measure::<f32>::min_content_width(&b, other), 0.0);
        assert_eq!(Measure::<f32>::wrapped_height(&b, other, 100.0), 0.0);
        assert!(b.spans(other).is_none());
    }
}

#[test]
fn a_span_in_a_font_that_is_not_loaded_has_no_size() {
    let mut b = pixel_book();
    let k = b.add(vec![Span::new("abc", mid_text::TextStyle::new(mid_text::FontId(7), 10.0), white())]);
    assert_eq!(line(&b, k), 0.0);
    assert_eq!(Measure::<f32>::wrapped_height(&b, k, 100.0), 0.0);
}

#[test]
fn keys_count_up_from_zero_and_the_spans_come_back() {
    let mut b = pixel_book();
    assert!(b.is_empty());
    let a = b.plain("a", style(10.0), white());
    let c = b.add(vec![Span::new("b", style(12.0), white()), Span::new("c", style(14.0), white())]);
    assert_eq!((a, c, b.len(), b.is_empty()), (ContentKey(0), ContentKey(1), 2, false));
    assert_eq!(b.spans(a).unwrap().len(), 1);
    assert_eq!(b.spans(c).unwrap()[1].text, "c");
    assert_eq!(b.library().id("box"), Some(mid_text::FontId(0)));
}

#[test]
fn the_f64_measure_gives_the_same_numbers() {
    let mut b = pixel_book();
    let k = b.plain("ab cd efg", style(10.0), white());
    assert_eq!(Measure::<f64>::line_width(&b, k), 9.0);
    assert_eq!(Measure::<f64>::min_content_width(&b, k), 3.0);
    assert_eq!(Measure::<f64>::wrapped_height(&b, k, 5.0), 22.0);
}

fn fit_leaf(b: &mut TextBook, tree: &mut Tree<f32>, parent: mid_ui::NodeId, text: &str, style_: Style<f32>) -> mid_ui::NodeId {
    let id = tree.add_child(parent, style_).unwrap();
    let k = b.plain(text, style(10.0), white());
    tree.set_content(id, Some(k));
    id
}

#[test]
fn a_fit_leaf_is_as_big_as_its_text_and_wraps_in_the_room_it_is_given() {
    let mut b = pixel_book();
    let fit = Style { width: Sizing::Fit, height: Sizing::Fit, ..Style::default() };
    let mut t = Tree::new(Style { width: Sizing::Fixed(100.0), height: Sizing::Fixed(100.0), ..Style::default() });
    let root = t.root();
    let free = fit_leaf(&mut b, &mut t, root, "ab cd efg", fit);
    layout::compute_with(&mut t, Size::new(100.0, 100.0), &b);
    let r = t.rect(free).unwrap();
    assert_eq!((r.w, r.h), (9.0, 11.0));

    // Given a fixed width of 5 and a height that fits, the same text wraps into two lines.
    let mut b = pixel_book();
    let mut t = Tree::new(Style { width: Sizing::Fixed(100.0), height: Sizing::Fixed(100.0), ..Style::default() });
    let root = t.root();
    let narrow = fit_leaf(&mut b, &mut t, root, "ab cd efg", Style { width: Sizing::Fixed(5.0), height: Sizing::Fit, ..Style::default() });
    layout::compute_with(&mut t, Size::new(100.0, 100.0), &b);
    let r = t.rect(narrow).unwrap();
    assert_eq!((r.w, r.h), (5.0, 22.0));
}

#[test]
fn padding_comes_off_the_width_the_text_wraps_in() {
    let mut b = pixel_book();
    let mut t = Tree::new(Style { width: Sizing::Fixed(100.0), height: Sizing::Fixed(100.0), ..Style::default() });
    let root = t.root();
    // A width of 9 with 2 pixels of padding on each side leaves 5: "ab cd" and "efg".
    let leaf = fit_leaf(
        &mut b,
        &mut t,
        root,
        "ab cd efg",
        Style { width: Sizing::Fixed(9.0), height: Sizing::Fit, padding: mid_ui::Insets::new(2.0, 1.0, 2.0, 3.0), ..Style::default() },
    );
    layout::compute_with(&mut t, Size::new(100.0, 100.0), &b);
    let r = t.rect(leaf).unwrap();
    assert_eq!((r.w, r.h), (9.0, 22.0 + 1.0 + 3.0));
}

// Padding is added to the measured width and taken off again to find the width the text wraps in, in f32 both ways, so the second can
// come out a hair under the first. A Fit leaf must never wrap because of that.
#[test]
fn a_fit_leaf_with_fractional_padding_stays_on_one_line() {
    for advance in [333u16, 137, 211, 97] {
        for pad in [0.1f32, 0.3, 0.7, 1.1, 2.3, 3.7, 5.9, 11.3] {
            let mut b = TextBook::new(library(advance));
            let mut t = Tree::new(Style { width: Sizing::Fixed(400.0), height: Sizing::Fixed(100.0), ..Style::default() });
            let root = t.root();
            let leaf = fit_leaf(
                &mut b,
                &mut t,
                root,
                "ab cd efgh ij",
                Style { width: Sizing::Fit, height: Sizing::Fit, padding: mid_ui::Insets::all(pad), ..Style::default() },
            );
            layout::compute_with(&mut t, Size::new(400.0, 100.0), &b);
            let r = t.rect(leaf).unwrap();
            let line = Measure::<f32>::line_width(&b, ContentKey(0));
            assert!((r.w - (line + 2.0 * pad)).abs() < 1e-3, "advance {advance} pad {pad}: width {} vs {}", r.w, line + 2.0 * pad);
            assert!((r.h - (11.0 + 2.0 * pad)).abs() < 1e-3, "advance {advance} pad {pad}: wrapped, height {}", r.h);
        }
    }
}

#[test]
fn alignment_is_kept_with_the_content_and_defaults_to_the_start() {
    let mut b = pixel_book();
    let plain = b.plain("ab", style(10.0), white());
    let added = b.add(vec![Span::new("cd", style(10.0), white())]);
    let centered = b.plain_aligned("ef", style(10.0), white(), Align::CENTER);
    let spans = b.add_aligned(vec![Span::new("gh", style(10.0), white())], Align::new(1.0, 0.25));
    assert_eq!((b.align(plain), b.align(added)), (Some(Align::START), Some(Align::START)));
    assert_eq!((b.align(centered), b.align(spans)), (Some(Align::CENTER), Some(Align::new(1.0, 0.25))));
    assert_eq!(b.align(ContentKey(99)), None);
    assert_eq!(b.spans(centered).unwrap()[0].text, "ef");
}

#[test]
fn alignment_does_not_change_what_the_solver_is_told() {
    let mut b = pixel_book();
    let start = b.plain("ab cd efg", style(10.0), white());
    let center = b.plain_aligned("ab cd efg", style(10.0), white(), Align::CENTER);
    let end = b.plain_aligned("ab cd efg", style(10.0), white(), Align::new(1.0, 1.0));
    for key in [center, end] {
        assert_eq!(line(&b, key), line(&b, start));
        assert_eq!(Measure::<f32>::min_content_width(&b, key), Measure::<f32>::min_content_width(&b, start));
        for w in [f32::INFINITY, 8.0, 5.0, 0.0] {
            assert_eq!(Measure::<f32>::wrapped_height(&b, key, w), Measure::<f32>::wrapped_height(&b, start, w), "{w}");
        }
    }
}
