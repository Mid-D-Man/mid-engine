// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "rich.rs"
// ============================================================================
//! The layout of spans: one span is the plain layout, spans of other fonts and sizes make taller line boxes, a word runs through spans,
//! and the empty line gets its box from the span that holds its break.

mod synth;

use mid_text::{layout_in, layout_spans, Font, FontId, Fonts, Look, Span, TextStyle};
use synth::*;

const DEJAVU: &[u8] = include_bytes!("../../../apps/editor-android/assets/fonts/DejaVuSans.ttf");

// A font where space and 'a' to 'z' are 100 units wide (a pixel at size 10), with the given vertical metrics in units of 1000 to the em.
fn mono_font(ascent: i16, descent: i16, gap: i16) -> Font {
    let glyphs = vec![glyph(100, 0, Vec::new()), glyph(100, 0, Vec::new()), glyph(100, 0, simple_glyph(&[vec![(0, 0, true), (50, 0, true), (50, 50, true)]]))];
    let mut map = vec![(0x20u32, 1u16)];
    map.extend((b'a'..=b'z').map(|c| (c as u32, 2u16)));
    let mut spec = Spec::new(glyphs, map);
    spec.ascent = ascent;
    spec.descent = descent;
    spec.gap = gap;
    Font::parse(spec.build()).unwrap()
}

// Font 0 "tall above": ascent 8 and 3 below at size 10. Font 1 "deep below": ascent 4 and 6 below. Font 2: DejaVu.
fn fonts() -> (Fonts, FontId, FontId, FontId) {
    let mut f = Fonts::new();
    let a = f.add(mono_font(800, -200, 100));
    let b = f.add(mono_font(400, -600, 0));
    let d = f.add(Font::parse(DEJAVU.to_vec()).unwrap());
    (f, a, b, d)
}

fn span(text: &str, font: FontId, size: f32) -> Span {
    Span::new(text, TextStyle::new(font, size), Look::new(0xFFFF_FFFF))
}

fn counts(l: &mid_text::RichLayout) -> Vec<usize> {
    l.lines.iter().map(|x| x.glyphs.len()).collect()
}

#[test]
fn one_span_is_the_plain_layout() {
    let (f, _, _, d) = fonts();
    let style = TextStyle::new(d, 16.0);
    let texts = ["Hello, world", "The quick brown fox jumps over the lazy dog", "AVAVAV To Wa", "line one\nline two is a bit longer\n\nafter an empty line", "", "  leading and trailing  "];
    for text in texts {
        for w in [f32::INFINITY, 300.0, 120.0, 40.0, 0.0] {
            let plain = layout_in(&f, &style, text, w).unwrap();
            let rich = layout_spans(&f, &[Span::new(text, style, Look::new(0))], w).unwrap();
            assert_eq!(rich.glyphs, plain.glyphs, "{text:?} at {w}");
            assert_eq!(rich.lines.len(), plain.lines.len(), "{text:?} at {w}");
            for (r, p) in rich.lines.iter().zip(&plain.lines) {
                assert_eq!(r.glyphs, p.glyphs);
                assert_eq!(r.width, p.width);
                assert!((r.baseline - p.baseline).abs() < 1e-3, "{} vs {}", r.baseline, p.baseline);
                assert!((r.height - plain.line_height).abs() < 1e-3);
            }
            assert!((rich.height - plain.height).abs() < 1e-2, "{} vs {}", rich.height, plain.height);
            assert!(rich.owners.iter().all(|&o| o == 0));
        }
    }
}

#[test]
fn two_spans_of_one_style_lay_out_like_one_text_in_a_font_without_kerning() {
    let (f, a, _, _) = fonts();
    let whole = layout_spans(&f, &[span("red fox jumps over a lazy dog", a, 10.0)], 12.0).unwrap();
    for cut in [1, 3, 4, 9, 20] {
        let (l, r) = "red fox jumps over a lazy dog".split_at(cut);
        let parts = layout_spans(&f, &[span(l, a, 10.0), span(r, a, 10.0)], 12.0).unwrap();
        assert_eq!(counts(&parts), counts(&whole), "cut at {cut}");
        assert_eq!(parts.glyphs.len(), whole.glyphs.len());
        assert_eq!(parts.height, whole.height);
    }
}

#[test]
fn kerning_does_not_cross_the_edge_of_two_spans() {
    let (f, _, _, d) = fonts();
    let one = layout_spans(&f, &[span("AV", d, 32.0)], f32::INFINITY).unwrap();
    let two = layout_spans(&f, &[span("A", d, 32.0), span("V", d, 32.0)], f32::INFINITY).unwrap();
    let a = layout_spans(&f, &[span("A", d, 32.0)], f32::INFINITY).unwrap().width();
    let v = layout_spans(&f, &[span("V", d, 32.0)], f32::INFINITY).unwrap().width();
    assert_eq!(two.width(), a + v);
    assert!(one.width() < two.width(), "AV kerns in one span: {} vs {}", one.width(), two.width());
}

#[test]
fn a_word_runs_through_spans_and_wraps_as_one_word() {
    let (f, a, b, _) = fonts();
    // "re" + "d" are one word of three pixels; at a width of 5 the second word of "red fox" does not fit beside it.
    let l = layout_spans(&f, &[span("re", a, 10.0), span("d fox", b, 10.0)], 5.0).unwrap();
    assert_eq!(counts(&l), vec![3, 3], "red | fox, the space at the soft break dropped");
    assert_eq!(l.owners, vec![0, 0, 1, 1, 1, 1]);
    assert_eq!(l.lines[0].width, 3.0);
    // The same words in one span break the same way.
    let one = layout_spans(&f, &[span("red fox", a, 10.0)], 5.0).unwrap();
    assert_eq!(counts(&one), counts(&l));
}

#[test]
fn a_line_box_is_the_largest_ascent_and_the_largest_space_below_of_its_spans() {
    let (f, a, b, _) = fonts();
    let l = layout_spans(&f, &[span("aa", a, 10.0), span("bb", b, 10.0)], f32::INFINITY).unwrap();
    // a: ascent 8 and 3 below; b: ascent 4 and 6 below. The line needs 8 above and 6 below, not the 11 of either font.
    assert_eq!(l.lines.len(), 1);
    assert_eq!((l.lines[0].top, l.lines[0].baseline, l.lines[0].height), (0.0, 8.0, 14.0));
    assert_eq!(l.height, 14.0);
}

#[test]
fn each_wrapped_line_takes_the_spans_that_are_on_it() {
    let (f, a, b, _) = fonts();
    let l = layout_spans(&f, &[span("aaa ", a, 10.0), span("bbb", b, 10.0)], 3.0).unwrap();
    assert_eq!(counts(&l), vec![3, 3]);
    assert_eq!((l.lines[0].top, l.lines[0].baseline, l.lines[0].height), (0.0, 8.0, 11.0));
    assert_eq!((l.lines[1].top, l.lines[1].baseline, l.lines[1].height), (11.0, 15.0, 10.0));
    assert_eq!(l.height, 21.0);
}

#[test]
fn spans_of_two_sizes_have_advances_and_boxes_of_their_sizes() {
    let (f, a, _, _) = fonts();
    let l = layout_spans(&f, &[span("ab", a, 10.0), span("cd", a, 20.0)], f32::INFINITY).unwrap();
    let adv: Vec<f32> = l.glyphs.iter().map(|g| g.x_advance).collect();
    assert_eq!(adv, vec![1.0, 1.0, 2.0, 2.0]);
    assert_eq!(l.width(), 6.0);
    // The 20 pixel span: ascent 16 and 6 below. The 10 pixel one: 8 and 3.
    assert_eq!((l.lines[0].baseline, l.lines[0].height), (16.0, 22.0));
}

#[test]
fn an_empty_line_takes_its_box_from_the_span_that_holds_its_break() {
    let (f, a, b, _) = fonts();
    // The empty middle line's break is the first character of the second span, so that span (height 10) is its box.
    let l = layout_spans(&f, &[span("a\n", a, 10.0), span("\nb", b, 10.0)], f32::INFINITY).unwrap();
    let heights: Vec<f32> = l.lines.iter().map(|x| x.height).collect();
    assert_eq!(heights, vec![11.0, 10.0, 10.0]);
    assert_eq!(counts(&l), vec![1, 0, 1]);
    assert_eq!(l.lines[1].baseline, 11.0 + 4.0);
}

#[test]
fn the_span_that_holds_the_break_is_not_the_last_span() {
    let (f, a, b, _) = fonts();
    // The empty middle line's break is in the second span (height 10); the last span is the first font again (height 11).
    let l = layout_spans(&f, &[span("a\n", a, 10.0), span("\nb", b, 10.0), span("c", a, 10.0)], f32::INFINITY).unwrap();
    assert_eq!(counts(&l), vec![1, 0, 2]);
    assert_eq!(l.lines.iter().map(|x| x.height).collect::<Vec<_>>(), vec![11.0, 10.0, 14.0]);
}

#[test]
fn the_empty_line_at_the_end_takes_its_box_from_the_last_span() {
    let (f, a, b, _) = fonts();
    let l = layout_spans(&f, &[span("a\n", a, 10.0)], f32::INFINITY).unwrap();
    assert_eq!(l.lines.iter().map(|x| x.height).collect::<Vec<_>>(), vec![11.0, 11.0]);
    let l = layout_spans(&f, &[span("a\n", a, 10.0), span("", b, 10.0)], f32::INFINITY).unwrap();
    assert_eq!(l.lines.iter().map(|x| x.height).collect::<Vec<_>>(), vec![11.0, 10.0]);
}

#[test]
fn no_spans_and_empty_spans() {
    let (f, a, _, _) = fonts();
    let none = layout_spans(&f, &[], f32::INFINITY).unwrap();
    assert_eq!((none.lines.len(), none.height, none.width(), none.glyphs.len()), (1, 0.0, 0.0, 0));
    assert_eq!((none.lines[0].glyphs.clone(), none.lines[0].baseline), (0..0, 0.0));
    let one = layout_spans(&f, &[span("", a, 10.0)], f32::INFINITY).unwrap();
    assert_eq!((one.lines.len(), one.height), (1, 11.0));
    // Empty spans among others add nothing and change nothing.
    let with = layout_spans(&f, &[span("", a, 10.0), span("ab", a, 10.0), span("", a, 10.0)], f32::INFINITY).unwrap();
    let without = layout_spans(&f, &[span("ab", a, 10.0)], f32::INFINITY).unwrap();
    assert_eq!(with.glyphs, without.glyphs);
    assert_eq!(with.height, without.height);
}

#[test]
fn a_font_that_is_not_in_the_set_gives_nothing() {
    let (f, a, _, _) = fonts();
    assert!(layout_spans(&f, &[span("a", a, 10.0), span("b", FontId(99), 10.0)], f32::INFINITY).is_none());
}

#[test]
fn width_rules_are_the_plain_layouts() {
    let (f, a, b, _) = fonts();
    let spans = [span("aaaaa ", a, 10.0), span("bb cc", b, 10.0)];
    let unlimited = layout_spans(&f, &spans, f32::INFINITY).unwrap();
    assert_eq!(unlimited.lines.len(), 1);
    assert_eq!(layout_spans(&f, &spans, f32::NAN).unwrap(), unlimited);
    // A width below the widest word ("aaaaa", five pixels) is the widest word.
    let narrow = layout_spans(&f, &spans, 1.0).unwrap();
    let exact = layout_spans(&f, &spans, 5.0).unwrap();
    assert_eq!(narrow, exact);
    // "bb cc" is five pixels with its space, so it fits the five of the first line's width.
    assert_eq!(counts(&narrow), vec![5, 5]);
    assert_eq!(narrow.width(), 5.0);
}

#[test]
fn a_line_feed_breaks_the_line_inside_a_span_and_clusters_count_bytes_across_spans() {
    let (f, a, _, _) = fonts();
    let l = layout_spans(&f, &[span("ab\ncd", a, 10.0), span("ef", a, 10.0)], f32::INFINITY).unwrap();
    assert_eq!(counts(&l), vec![2, 4]);
    let clusters: Vec<u32> = l.glyphs.iter().map(|g| g.cluster).collect();
    // "ab\ncd" is five bytes, so the second span starts at byte 5.
    assert_eq!(clusters, vec![0, 1, 3, 4, 5, 6]);
    assert_eq!(l.owners, vec![0, 0, 0, 0, 1, 1]);
}

#[test]
fn spans_in_a_fallback_chain_font_report_the_font_each_glyph_came_from() {
    let (mut f, a, b, _) = fonts();
    f.set_fallbacks(a, &[b]);
    let l = layout_spans(&f, &[span("ab", a, 10.0)], f32::INFINITY).unwrap();
    assert!(l.glyphs.iter().all(|g| g.font == a), "both mono fonts have these letters, the first wins");
    // 'é' is in neither, and the root font's missing glyph is used.
    let m = layout_spans(&f, &[span("\u{e9}", a, 10.0)], f32::INFINITY).unwrap();
    assert_eq!(m.glyphs[0].glyph.0, 0);
}

// A text measured to fit its own width must still fit it after f32 rounding (a host adds padding to the width and takes it off again), so
// a line may be over the width by a thousandth of a pixel and a few epsilons of the width without breaking.
#[test]
fn a_line_over_the_width_by_rounding_slack_does_not_break_and_one_over_by_more_does() {
    let (f, a, _, _) = fonts();
    // Two words of 5 and 4 letters and a space: nine pixels, so 5 + 1 + 4 = 10... one pixel a letter at an em of 10.
    let text = "aaaaa bbbb";
    let style = TextStyle::new(a, 10.0);
    let lines = |w: f32| layout_in(&f, &style, text, w).unwrap().lines.len();
    let rich = |w: f32| layout_spans(&f, &[span(text, a, 10.0)], w).unwrap().lines.len();
    for (w, expect) in [(10.0, 1), (10.0 - 0.0005, 1), (10.0 - 0.0009, 1), (10.0 - 0.01, 2), (10.0 - 0.5, 2)] {
        assert_eq!(lines(w), expect, "plain at {w}");
        assert_eq!(rich(w), expect, "spans at {w}");
    }
}

#[test]
fn the_slack_grows_with_the_width_for_wide_lines() {
    let (f, a, _, _) = fonts();
    // Two words of 2000 letters and a space: 4001 pixels. An absolute slack of a thousandth would not cover 0.002 of a wide line; the
    // relative part does (4 epsilons of 4001 is about 0.0019, and the sum a little under 0.003).
    let text = format!("{} {}", "a".repeat(2000), "a".repeat(2000));
    let style = TextStyle::new(a, 10.0);
    let lines = |w: f32| layout_in(&f, &style, &text, w).unwrap().lines.len();
    assert_eq!(lines(4001.0), 1);
    assert_eq!(lines(4001.0 - 0.002), 1, "inside the relative slack of a wide line");
    assert_eq!(lines(4001.0 - 0.02), 2, "well outside it");
}
