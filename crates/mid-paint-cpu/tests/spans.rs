// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu.md, section "text.rs"
// ============================================================================
//! The lowering of styled spans to paint items: what each item is, where it stands, the order of the items, and the pixels the list draws.
//!
//! Positions are worked out by hand on fonts written for the test (100 or 1000 units wide at 1000 to the em, an ascent of 800 and a line
//! of 1100), and the one-span case is compared with `lower_text`, a different route to the same glyph run.

use mid_math::Color32;
use mid_paint_cpu::paint::{PaintItem, PaintView, KIND_GLYPHS, KIND_RECT, KIND_TEXT};
use mid_paint_cpu::text::{em_for_height, lower_spans, lower_text, TextContext};
use mid_paint_cpu::render_with_text;
use mid_raster::{Canvas, Surface};
use mid_text::{Font, FontId, Fonts, Look, Span, TextStyle};

#[path = "../../mid-text/tests/synth/mod.rs"]
mod synth;
use synth::{glyph, simple_glyph, Spec};

const DEJAVU: &[u8] = include_bytes!("../../../apps/editor-android/assets/fonts/DejaVuSans.ttf");

// A font of the given characters (and space), each `advance` units wide, drawn as a box `advance` wide and 700 high. Ascent 800, descent
// 200 and a gap of 100, so 11 pixels of line at an em of 10.
fn boxes(chars: &str, advance: u16) -> Font {
    let sq = vec![(0i16, 0i16, true), (0, 700, true), (advance as i16, 700, true), (advance as i16, 0, true)];
    let mut glyphs = vec![glyph(advance, 0, Vec::new()), glyph(advance, 0, Vec::new())];
    let mut cmap = vec![(0x20u32, 1u16)];
    for c in chars.chars() {
        glyphs.push(glyph(advance, 0, simple_glyph(std::slice::from_ref(&sq))));
        cmap.push((c as u32, glyphs.len() as u16 - 1));
    }
    let mut spec = Spec::new(glyphs, cmap);
    spec.ascent = 800;
    spec.descent = -200;
    spec.gap = 100;
    Font::parse(spec.build()).unwrap()
}

// Font 0 has a to z at one pixel (an em of 10). Font 1 is DejaVu.
fn fonts() -> Fonts {
    let mut f = Fonts::new();
    f.add(boxes("abcdefghijklmnopqrstuvwxyz", 100));
    f.add(Font::parse(DEJAVU.to_vec()).unwrap());
    f
}

fn span(text: &str, font: u32, em: f32, look: Look) -> Span {
    Span::new(text, TextStyle::new(FontId(font), em), look)
}

fn color(c: u32) -> Look {
    Look::new(c)
}

fn kinds(items: &[PaintItem]) -> Vec<u32> {
    items.iter().map(|i| i.kind).collect()
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-4
}

#[test]
fn one_span_lowers_like_one_text_item() {
    let f = fonts();
    let dejavu = f.get(FontId(1)).unwrap();
    let height = 18.0;
    let em = em_for_height(dejavu, height);
    for text in ["Hello, world", "A", "AVAV To", "kerned Wa"] {
        let item = PaintItem { kind: KIND_TEXT, color: 0x11223344, a: 7.5, b: 3.25, extra: height, text_start: 0, text_len: text.len() as u32, ..PaintItem::default() };
        let plain = lower_text(&[item], text.as_bytes(), &f, FontId(1), 0);
        let rich = lower_spans(7.5, 3.25, &[span(text, 1, em, color(0x11223344))], &f, f32::INFINITY, 0);
        assert_eq!(rich.dropped, 0);
        assert_eq!(rich.items, plain.items, "{text:?}");
        assert_eq!(rich.glyphs, plain.glyphs, "{text:?}");
    }
}

#[test]
fn spans_of_two_colors_make_two_items_that_share_the_baseline_and_the_pen() {
    let f = fonts();
    let spans = [span("ab", 0, 10.0, color(0xFF0000FF)), span("cd", 0, 20.0, color(0x00FF00FF))];
    let low = lower_spans(5.0, 100.0, &spans, &f, f32::INFINITY, 0);
    assert_eq!(kinds(&low.items), vec![KIND_GLYPHS, KIND_GLYPHS]);
    // The 20 pixel span has the tall box: its ascent is 16, so the baseline of the line is 16 below the top.
    let (a, b) = (low.items[0], low.items[1]);
    assert_eq!((a.a, a.b, a.color, a.extra, a.text_start, a.text_len), (5.0, 116.0, 0xFF0000FF, 10.0, 0, 2));
    assert_eq!((b.a, b.b, b.color, b.extra, b.text_start, b.text_len), (5.0, 116.0, 0x00FF00FF, 20.0, 2, 2));
    let xs: Vec<f32> = low.glyphs.iter().map(|g| g.x).collect();
    let ys: Vec<f32> = low.glyphs.iter().map(|g| g.y).collect();
    assert_eq!(xs, vec![0.0, 1.0, 2.0, 4.0], "the pen runs on through the second span, advances of 1, 1, 2 and 2 pixels");
    assert_eq!(ys, vec![0.0; 4]);
    assert_eq!(low.glyphs.iter().map(|g| g.glyph).collect::<Vec<_>>().len(), 4);
}

#[test]
fn a_run_that_comes_from_another_font_is_a_glyph_item_of_its_own() {
    // Font 0 has 'a' to 'z'. Font 2 has only 'x' and 'y', and is the fallback of font 3, which has only 'p'.
    let mut f = fonts();
    let p_only = f.add(boxes("p", 100));
    let xy = f.add(boxes("xy", 200));
    f.set_fallbacks(p_only, &[xy]);
    let low = lower_spans(0.0, 0.0, &[span("pxyp", p_only.0, 10.0, color(1))], &f, f32::INFINITY, 0);
    let runs: Vec<(f32, u32, u32)> = low.items.iter().map(|i| (i.c, i.text_start, i.text_len)).collect();
    assert_eq!(runs, vec![(p_only.0 as f32, 0, 1), (xy.0 as f32, 1, 2), (p_only.0 as f32, 3, 1)]);
    let xs: Vec<f32> = low.glyphs.iter().map(|g| g.x).collect();
    assert_eq!(xs, vec![0.0, 1.0, 3.0, 5.0], "'p' is one pixel and 'x' and 'y' two");
    assert!(low.items.iter().all(|i| i.extra == 10.0 && i.color == 1));
}

#[test]
fn a_highlight_is_a_rectangle_behind_the_glyphs_of_its_span_only() {
    let f = fonts();
    let marked = Look { highlight: Some(0x00FFFFFF), ..color(0xFFFFFFFF) };
    let low = lower_spans(10.0, 20.0, &[span("ab", 0, 10.0, color(0xFFFFFFFF)), span("cde", 0, 10.0, marked), span("f", 0, 10.0, color(0xFFFFFFFF))], &f, f32::INFINITY, 0);
    assert_eq!(kinds(&low.items), vec![KIND_RECT, KIND_GLYPHS, KIND_GLYPHS, KIND_GLYPHS]);
    let r = low.items[0];
    // From the pen of 'c' (2 pixels in), 3 pixels wide, the whole line box: 11 pixels from the top.
    assert_eq!((r.color, r.a, r.b, r.c, r.d, r.extra), (0x00FFFFFF, 12.0, 20.0, 3.0, 11.0, 0.0));
}

#[test]
fn underline_and_strike_are_rectangles_in_the_color_of_the_span_after_the_glyphs() {
    let f = fonts();
    let both = Look { underline: true, strike: true, ..color(0xAA0000FF) };
    let under = Look { underline: true, ..color(0x00BB00FF) };
    let low = lower_spans(3.0, 5.0, &[span("ab", 0, 20.0, both), span("c", 0, 20.0, under)], &f, f32::INFINITY, 0);
    assert_eq!(kinds(&low.items), vec![KIND_GLYPHS, KIND_GLYPHS, KIND_RECT, KIND_RECT, KIND_RECT]);
    // An em of 20: ascent 16, so the baseline is 5 + 16 = 21. The line is a sixteenth of an em thick, 1.25 pixels.
    let (u1, s1, u2) = (low.items[2], low.items[3], low.items[4]);
    assert_eq!((u1.color, u1.a, u1.c), (0xAA0000FF, 3.0, 4.0));
    assert!(near(u1.b, 21.0 + 2.0) && near(u1.d, 1.25), "{u1:?}");
    assert_eq!((s1.color, s1.a, s1.c), (0xAA0000FF, 3.0, 4.0));
    assert!(near(s1.b, 21.0 - 6.0 - 0.625) && near(s1.d, 1.25), "{s1:?}");
    assert_eq!((u2.color, u2.a, u2.c), (0x00BB00FF, 7.0, 2.0));
}

#[test]
fn a_decoration_is_at_least_a_pixel_thick() {
    let f = fonts();
    let low = lower_spans(0.0, 0.0, &[span("a", 0, 8.0, Look { underline: true, ..color(1) })], &f, f32::INFINITY, 0);
    assert_eq!(low.items.last().unwrap().d, 1.0, "an eighth of 8 is half a pixel, so one pixel");
}

#[test]
fn a_span_that_wraps_stays_one_item_with_a_highlight_and_decorations_for_each_line() {
    let f = fonts();
    let look = Look { highlight: Some(0xFF00FFFF), underline: true, ..color(0x112233FF) };
    // At one pixel a letter and a width of 2, "ab cd" wraps into "ab" and "cd".
    let low = lower_spans(1.0, 2.0, &[span("ab cd", 0, 10.0, look)], &f, 2.0, 0);
    assert_eq!(kinds(&low.items), vec![KIND_RECT, KIND_RECT, KIND_GLYPHS, KIND_RECT, KIND_RECT]);
    let rects = [low.items[0], low.items[1]];
    assert_eq!((rects[0].a, rects[0].b, rects[0].c, rects[0].d), (1.0, 2.0, 2.0, 11.0));
    assert_eq!((rects[1].a, rects[1].b, rects[1].c, rects[1].d), (1.0, 13.0, 2.0, 11.0));
    let run = low.items[2];
    assert_eq!((run.a, run.b, run.text_start, run.text_len), (1.0, 10.0, 0, 4));
    let pos: Vec<(f32, f32)> = low.glyphs.iter().map(|g| (g.x, g.y)).collect();
    assert_eq!(pos, vec![(0.0, 0.0), (1.0, 0.0), (0.0, 11.0), (1.0, 11.0)], "the second line starts at the left, a line below");
    // An underline on each line, 1.0 pixel below each baseline plus a tenth of an em.
    let (u1, u2) = (low.items[3], low.items[4]);
    assert!(near(u1.b, 2.0 + 8.0 + 1.0) && near(u2.b, 2.0 + 19.0 + 1.0), "{u1:?} {u2:?}");
}

#[test]
fn glyph_items_start_at_the_glyph_base_given() {
    let f = fonts();
    let low = lower_spans(0.0, 0.0, &[span("ab", 0, 10.0, color(1)), span("c", 0, 10.0, color(2))], &f, f32::INFINITY, 100);
    let starts: Vec<(u32, u32)> = low.items.iter().map(|i| (i.text_start, i.text_len)).collect();
    assert_eq!(starts, vec![(100, 2), (102, 1)]);
    assert_eq!(low.glyphs.len(), 3);
}

// A font whose only letter 'm' has no advance, like a combining mark.
fn zero_width_font() -> Font {
    let sq = vec![(0i16, 0i16, true), (0, 700, true), (100, 700, true), (100, 0, true)];
    let glyphs = vec![glyph(100, 0, Vec::new()), glyph(100, 0, Vec::new()), glyph(0, 0, simple_glyph(&[sq]))];
    let mut spec = Spec::new(glyphs, vec![(0x20, 1), (b'm' as u32, 2)]);
    spec.ascent = 800;
    spec.descent = -200;
    spec.gap = 100;
    Font::parse(spec.build()).unwrap()
}

#[test]
fn a_span_of_glyphs_with_no_advance_has_no_highlight_and_no_underline() {
    let mut f = fonts();
    let zero = f.add(zero_width_font());
    let look = Look { highlight: Some(0xFF00FFFF), underline: true, strike: true, ..color(0x112233FF) };
    let low = lower_spans(0.0, 0.0, &[span("a", 0, 10.0, color(1)), span("m", zero.0, 10.0, look)], &f, f32::INFINITY, 0);
    assert_eq!(kinds(&low.items), vec![KIND_GLYPHS, KIND_GLYPHS], "the glyph is there and no rectangle is made for a width of nothing");
    assert_eq!(low.glyphs.len(), 2);
}

#[test]
fn nothing_to_draw_adds_nothing() {
    let f = fonts();
    let empty = lower_spans(0.0, 0.0, &[], &f, f32::INFINITY, 0);
    assert!(empty.items.is_empty() && empty.glyphs.is_empty() && empty.dropped == 0);
    let marked = Look { highlight: Some(1), underline: true, ..color(2) };
    let none = lower_spans(0.0, 0.0, &[span("", 0, 10.0, marked)], &f, f32::INFINITY, 0);
    assert!(none.items.is_empty() && none.glyphs.is_empty() && none.dropped == 0, "an empty span has no width to highlight or underline");
}

#[test]
fn a_bad_origin_a_missing_font_and_a_bad_size_are_dropped_and_counted() {
    let f = fonts();
    let good = span("ab", 0, 10.0, color(1));
    for (x, y) in [(f32::NAN, 0.0), (0.0, f32::INFINITY), (f32::NEG_INFINITY, 0.0)] {
        let low = lower_spans(x, y, &[good.clone(), good.clone()], &f, f32::INFINITY, 0);
        assert!(low.items.is_empty() && low.glyphs.is_empty(), "{x} {y}");
        assert_eq!(low.dropped, 2);
    }
    let missing = lower_spans(0.0, 0.0, &[good.clone(), span("c", 9, 10.0, color(2))], &f, f32::INFINITY, 0);
    assert!(missing.items.is_empty());
    assert_eq!(missing.dropped, 2);

    let want = lower_spans(4.0, 4.0, &[good.clone(), span("cd", 0, 10.0, color(3))], &f, f32::INFINITY, 0);
    for bad in [0.0f32, -3.0, f32::NAN, f32::INFINITY] {
        let low = lower_spans(4.0, 4.0, &[good.clone(), span("xx", 0, bad, color(9)), span("cd", 0, 10.0, color(3))], &f, f32::INFINITY, 0);
        assert_eq!(low.dropped, 1, "{bad}");
        assert_eq!(low.items, want.items, "{bad}");
        assert_eq!(low.glyphs, want.glyphs, "{bad}");
    }
}

fn pixel(bytes: &[u8], w: u32, x: u32, y: u32) -> u32 {
    let i = ((y * w + x) * 4) as usize;
    u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]])
}

// The pixels: "a" in red, "b" in green over a blue highlight, boxes ten pixels wide and seven high on a line eleven high.
#[test]
fn the_list_draws_the_colors_the_highlight_and_the_underline_where_they_were_worked_out() {
    let mut fs = Fonts::new();
    fs.add(boxes("ab", 1000));
    let mut ctx = TextContext::new(fs);
    let red = 0xFF0000FF;
    let green_marked = Look { highlight: Some(0x0000FFFF), underline: true, ..color(0x00FF00FF) };
    let spans = [span("a", 0, 10.0, color(red)), span("b", 0, 10.0, green_marked)];
    let low = lower_spans(0.0, 0.0, &spans, ctx.fonts(), f32::INFINITY, 0);
    let (w, h) = (24u32, 14u32);
    let bg = 0x101830FF;
    let mut s = Surface::new(w, h);
    s.as_mut().clear(Color32::from_u32_rgba(bg));
    let report = {
        let mut c = Canvas::new(s.as_mut());
        render_with_text(&mut c, &PaintView { items: &low.items, glyphs: &low.glyphs }, &mut ctx)
    };
    assert_eq!(report.glyphs, 2);
    let px = s.bytes();
    // The baseline is 8 below the top, so the boxes cover rows 1 to 7, 'a' in columns 0 to 9 and 'b' in columns 10 to 19.
    assert_eq!(pixel(px, w, 5, 4), red);
    assert_eq!(pixel(px, w, 15, 4), 0x00FF00FF);
    // Below the baseline and inside the line box: blue behind 'b', nothing behind 'a'.
    assert_eq!(pixel(px, w, 15, 10), 0x0000FFFF);
    assert_eq!(pixel(px, w, 5, 10), bg);
    // Above the glyph box but in the line: highlight too. Past the end of 'b' is the background.
    assert_eq!(pixel(px, w, 15, 0), 0x0000FFFF);
    assert_eq!(pixel(px, w, 21, 4), bg);
    // The underline is a pixel thick (an em of 10 gives 0.625, so one), starting 1 pixel below the baseline: row 9, in the color of 'b'.
    assert_eq!(pixel(px, w, 15, 9), 0x00FF00FF);
    assert_eq!(pixel(px, w, 5, 9), bg, "no underline under 'a'");
}
