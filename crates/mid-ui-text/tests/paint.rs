// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui-text.md, section "paint.rs"
// ============================================================================
//! The paint list made of a draw list: the three shared shapes as the contract converts them, content lowered in its place, keys the book
//! does not have, and a laid out tree drawn to pixels.

mod common;

use common::*;
use mid_math::Color32;
use mid_paint_cpu::paint::{PaintView, KIND_GLYPHS, KIND_POP_CLIP, KIND_PUSH_CLIP, KIND_RECT};
use mid_paint_cpu::render_with_text;
use mid_paint_cpu::text::TextContext;
use mid_raster::{Canvas, Surface};
use mid_text::{Align, Span};
use mid_ui::{draw, layout, ContentKey, DrawCmd, Rect, Size, Sizing, Style, Tree};
use mid_ui_text::TextBook;

fn kinds(o: &mid_ui_text::PaintOut) -> Vec<u32> {
    o.items.iter().map(|i| i.kind).collect()
}

#[test]
fn the_three_shared_commands_convert_as_the_contract_says() {
    let b = pixel_book();
    let cmds = [
        DrawCmd::FillRect { rect: Rect::new(1.5, 2.5, 30.0, 40.0), color: Color32::RED, radius: 6.0 },
        DrawCmd::PushClip(Rect::new(3.0, 4.0, 50.0, 60.0)),
        DrawCmd::PopClip,
    ];
    let out = b.paint(&cmds);
    assert_eq!((out.dropped, out.skipped), (0, 0));
    assert!(out.glyphs.is_empty());
    let r = out.items[0];
    assert_eq!((r.kind, r.color, r.a, r.b, r.c, r.d, r.extra), (KIND_RECT, Color32::RED.to_u32_rgba(), 1.5, 2.5, 30.0, 40.0, 6.0));
    assert_eq!((r.text_start, r.text_len), (0, 0));
    let c = out.items[1];
    assert_eq!((c.kind, c.a, c.b, c.c, c.d, c.extra, c.color), (KIND_PUSH_CLIP, 3.0, 4.0, 50.0, 60.0, 0.0, 0));
    let p = out.items[2];
    assert_eq!((p.kind, p.a, p.b, p.c, p.d, p.extra, p.color), (KIND_POP_CLIP, 0.0, 0.0, 0.0, 0.0, 0.0, 0));
}

#[test]
fn f64_commands_are_narrowed_to_f32_by_rounding() {
    let b = pixel_book();
    let out = b.paint(&[DrawCmd::<f64>::FillRect { rect: Rect::new(0.1, 0.2, 0.3, 16_777_217.0), color: Color32::BLUE, radius: 0.7 }, DrawCmd::PushClip(Rect::new(0.1, 0.1, 0.1, 0.1))]);
    let r = out.items[0];
    assert_eq!((r.a, r.b, r.c, r.d, r.extra), (0.1f64 as f32, 0.2f64 as f32, 0.3f64 as f32, 16_777_217.0f64 as f32, 0.7f64 as f32));
    assert_eq!(out.items[1].a, 0.1f64 as f32);
}

#[test]
fn content_becomes_the_items_of_its_spans_at_the_corner_of_its_box_in_place() {
    let mut b = pixel_book();
    let k = b.plain("ab cd", style(10.0), white());
    let cmds = [
        DrawCmd::FillRect { rect: Rect::new(0.0, 0.0, 50.0, 50.0), color: Color32::BLUE, radius: 0.0 },
        DrawCmd::Content { key: k, rect: Rect::new(4.0, 6.0, 2.0, 30.0) },
        DrawCmd::FillRect { rect: Rect::new(9.0, 9.0, 1.0, 1.0), color: Color32::RED, radius: 0.0 },
    ];
    let out = b.paint(&cmds);
    assert_eq!(kinds(&out), vec![KIND_RECT, KIND_GLYPHS, KIND_RECT], "the text sits between the fills around it");
    let g = out.items[1];
    // The box's corner is (4, 6) and the first baseline 8 below it; a width of 2 breaks "ab cd" into "ab" and "cd".
    assert_eq!((g.a, g.b, g.color, g.extra, g.text_start, g.text_len), (4.0, 14.0, 0xFFFF_FFFF, 10.0, 0, 4));
    let pos: Vec<(f32, f32)> = out.glyphs.iter().map(|p| (p.x, p.y)).collect();
    assert_eq!(pos, vec![(0.0, 0.0), (1.0, 0.0), (0.0, 11.0), (1.0, 11.0)]);
}

#[test]
fn content_is_placed_in_its_box_as_its_alignment_says() {
    let mut b = pixel_book();
    let start = b.plain("ab", style(10.0), white());
    let centered = b.plain_aligned("ab", style(10.0), white(), Align::CENTER);
    let end = b.plain_aligned("ab", style(10.0), white(), Align::new(1.0, 1.0));
    let rect = Rect::new(4.0, 6.0, 20.0, 30.0);
    let at = |k: ContentKey| {
        let out = b.paint(&[DrawCmd::Content { key: k, rect }]);
        (out.items[0].a, out.items[0].b, out.glyphs.iter().map(|g| g.x).collect::<Vec<_>>())
    };
    // "ab" is two pixels wide and a line 11 high; the box is 20 by 30, so 18 across and 19 down are unused.
    assert_eq!(at(start), (4.0, 14.0, vec![0.0, 1.0]));
    assert_eq!(at(centered), (4.0, 6.0 + 9.5 + 8.0, vec![9.0, 10.0]));
    assert_eq!(at(end), (4.0, 6.0 + 19.0 + 8.0, vec![18.0, 19.0]));
}

#[test]
fn an_unknown_key_has_no_alignment_and_the_default_is_the_start() {
    let b = pixel_book();
    assert_eq!(b.align(ContentKey(0)), None);
    assert_eq!(Align::default(), Align::START);
}

#[test]
fn each_content_takes_its_place_in_the_glyph_pool() {
    let mut b = pixel_book();
    let one = b.plain("abc", style(10.0), white());
    let two = b.add(vec![Span::new("de", style(10.0), white()), Span::new("fg", style(10.0), red())]);
    let cmds = [DrawCmd::Content { key: one, rect: Rect::new(0.0, 0.0, 99.0, 99.0) }, DrawCmd::Content { key: two, rect: Rect::new(0.0, 20.0, 99.0, 99.0) }];
    let out = b.paint(&cmds);
    let starts: Vec<(u32, u32)> = out.items.iter().map(|i| (i.text_start, i.text_len)).collect();
    assert_eq!(starts, vec![(0, 3), (3, 2), (5, 2)]);
    assert_eq!(out.glyphs.len(), 7);
    assert_eq!(out.items[2].color, 0xFF00_00FF);
}

#[allow(non_snake_case)]
fn red() -> mid_text::Look {
    mid_text::Look::new(0xFF00_00FF)
}

#[test]
fn a_key_the_book_does_not_have_is_counted_and_everything_else_still_converts() {
    let mut b = pixel_book();
    let k = b.plain("a", style(10.0), white());
    let cmds = [
        DrawCmd::Content { key: ContentKey(40), rect: Rect::new(0.0, 0.0, 10.0, 10.0) },
        DrawCmd::FillRect { rect: Rect::new(0.0, 0.0, 5.0, 5.0), color: Color32::RED, radius: 0.0 },
        DrawCmd::Content { key: k, rect: Rect::new(0.0, 0.0, 10.0, 10.0) },
        DrawCmd::Content { key: ContentKey(41), rect: Rect::new(0.0, 0.0, 10.0, 10.0) },
    ];
    let out = b.paint(&cmds);
    assert_eq!(out.dropped, 2);
    assert_eq!(kinds(&out), vec![KIND_RECT, KIND_GLYPHS]);
}

#[test]
fn spans_the_lowering_drops_are_counted_in_the_total() {
    let mut b = pixel_book();
    let k = b.add(vec![Span::new("ab", style(10.0), white()), Span::new("zz", style(f32::NAN), white())]);
    let out = b.paint(&[DrawCmd::Content { key: k, rect: Rect::new(0.0, 0.0, 99.0, 99.0) }]);
    assert_eq!(out.dropped, 1);
    assert_eq!(out.items.len(), 1);
}

#[test]
fn an_empty_draw_list_is_an_empty_paint_list() {
    let b = pixel_book();
    assert_eq!(b.paint::<f32>(&[]), mid_ui_text::PaintOut::default());
}

fn pixel(bytes: &[u8], w: u32, x: u32, y: u32) -> u32 {
    let i = ((y * w + x) * 4) as usize;
    u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]])
}

// The whole path on a small tree: a blue panel with a text leaf in it, solved with the book as the measure, drawn to pixels.
#[test]
fn a_laid_out_tree_with_text_draws_the_text_over_its_panel() {
    // Boxes ten pixels wide: at an em of 10 each letter is a box 10 wide and 7 high, on a line 11 high with the baseline 8 down.
    let mut b = TextBook::new(library(1000));
    let mut t = Tree::new(Style { width: Sizing::Fixed(40.0), height: Sizing::Fixed(24.0), background: Color32::BLUE, ..Style::default() });
    let leaf = t.add_child(t.root(), Style { width: Sizing::Fit, height: Sizing::Fit, ..Style::default() }).unwrap();
    let k = b.plain("ab", style(10.0), mid_text::Look::new(0xFF00_00FF));
    t.set_content(leaf, Some(k));
    layout::compute_with(&mut t, Size::new(40.0, 24.0), &b);
    let r = t.rect(leaf).unwrap();
    assert_eq!((r.x, r.y, r.w, r.h), (0.0, 0.0, 20.0, 11.0), "the leaf is as big as its text");

    let mut cmds = Vec::new();
    draw::build_draw_list(&t, &mut cmds);
    assert_eq!(cmds.len(), 2, "the panel's fill and the leaf's content");
    let out = b.paint(&cmds);
    assert_eq!(kinds(&out), vec![KIND_RECT, KIND_GLYPHS]);

    let (w, h) = (40u32, 24u32);
    let mut s = Surface::new(w, h);
    s.as_mut().clear(Color32::from_u32_rgba(0x0000_00FF));
    let mut ctx = TextContext::new(b.fonts().clone());
    let report = {
        let mut c = Canvas::new(s.as_mut());
        render_with_text(&mut c, &PaintView { items: &out.items, glyphs: &out.glyphs }, &mut ctx)
    };
    assert_eq!(report.glyphs, 2);
    let px = s.bytes();
    let (red, blue) = (0xFF00_00FF, Color32::BLUE.to_u32_rgba());
    // Both letters are red where their boxes are (columns 0 to 19, rows 1 to 7), the panel is blue around and below them, and the
    // surface behind the panel stays black (the panel is 40 by 24, so it fills this surface: the bottom right corner is the panel).
    assert_eq!(pixel(px, w, 5, 4), red);
    assert_eq!(pixel(px, w, 15, 4), red);
    assert_eq!(pixel(px, w, 25, 4), blue);
    assert_eq!(pixel(px, w, 5, 10), blue);
    assert_eq!(pixel(px, w, 39, 23), blue);
}

// A label centered in a fixed box, solved and drawn: the layout gave the box and the alignment put the letter in the middle of it.
#[test]
fn a_centered_label_in_a_fixed_box_is_drawn_in_the_middle_of_it() {
    let mut b = TextBook::new(library(1000));
    let mut t = Tree::new(Style { width: Sizing::Fixed(60.0), height: Sizing::Fixed(31.0), background: Color32::BLUE, ..Style::default() });
    let k = b.plain_aligned("a", style(10.0), mid_text::Look::new(0xFF00_00FF), Align::CENTER);
    let root = t.root();
    t.set_content(root, Some(k));
    layout::compute_with(&mut t, Size::new(60.0, 31.0), &b);
    let mut cmds = Vec::new();
    draw::build_draw_list(&t, &mut cmds);
    let out = b.paint(&cmds);

    let (w, h) = (60u32, 31u32);
    let mut s = Surface::new(w, h);
    s.as_mut().clear(Color32::from_u32_rgba(0));
    let mut ctx = TextContext::new(b.fonts().clone());
    {
        let mut c = Canvas::new(s.as_mut());
        render_with_text(&mut c, &PaintView { items: &out.items, glyphs: &out.glyphs }, &mut ctx);
    }
    let px = s.bytes();
    let (red, blue) = (0xFF00_00FF, Color32::BLUE.to_u32_rgba());
    // The letter is 10 wide in 60: columns 25 to 34. The line is 11 high in 31: 10 down, baseline 18, so rows 11 to 17.
    for (x, y) in [(25, 11), (30, 14), (34, 17)] {
        assert_eq!(pixel(px, w, x, y), red, "({x}, {y})");
    }
    for (x, y) in [(24, 14), (35, 14), (30, 10), (30, 18), (2, 2)] {
        assert_eq!(pixel(px, w, x, y), blue, "({x}, {y})");
    }
}
