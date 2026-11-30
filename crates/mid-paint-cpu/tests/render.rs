// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu.md, section "render.rs"
// ============================================================================
//! Drawing a paint list: each kind, clips, what is skipped and counted, and
//! robustness against lists no producer should send.

use mid_math::Color32;
use mid_paint_cpu::{
    render, GlyphPos, PaintItem, PaintView, KIND_CUSTOM, KIND_GLYPHS, KIND_LINE, KIND_POP_CLIP,
    KIND_PUSH_CLIP, KIND_RECT, KIND_TEXT,
};
use mid_raster::{BlendSpace, Canvas, Surface};

const RED: u32 = 0xFF0000FF;
const BLUE: u32 = 0x0000FFFF;

fn item(kind: u32, color: u32, a: f32, b: f32, c: f32, d: f32, extra: f32) -> PaintItem {
    PaintItem { kind, color, a, b, c, d, extra, text_start: 0, text_len: 0 }
}

fn run(items: &[PaintItem], w: u32, h: u32) -> (Surface, mid_paint_cpu::Report) {
    let mut s = Surface::new(w, h);
    s.as_mut().clear(Color32::new(0, 0, 0, 255));
    let r = render(&mut Canvas::new(s.as_mut()), &PaintView { items, glyphs: &[] });
    (s, r)
}

fn count(s: &Surface, c: Color32) -> usize {
    (0..s.height()).flat_map(|y| (0..s.width()).map(move |x| (x, y))).filter(|&(x, y)| s.pixel(x, y) == c).count()
}

#[test]
fn a_rectangle_is_drawn_with_the_item_color() {
    let (s, r) = run(&[item(KIND_RECT, RED, 1.0, 1.0, 3.0, 2.0, 0.0)], 8, 8);
    assert_eq!(count(&s, Color32::new(255, 0, 0, 255)), 6);
    assert_eq!(s.pixel(1, 1), Color32::new(255, 0, 0, 255));
    assert_eq!(s.pixel(4, 1), Color32::new(0, 0, 0, 255));
    assert_eq!(r.drawn, 1);
}

#[test]
fn the_color_is_unpacked_as_rrggbbaa() {
    let (s, _) = run(&[item(KIND_RECT, 0x11223380, 0.0, 0.0, 1.0, 1.0, 0.0)], 2, 2);
    // 0x80 alpha over opaque black: each channel is div255(c * 128).
    assert_eq!(s.pixel(0, 0), Color32::new(9, 17, 26, 255));
}

#[test]
fn a_radius_rounds_the_corners_and_zero_does_not() {
    let (round, _) = run(&[item(KIND_RECT, RED, 0.0, 0.0, 20.0, 20.0, 8.0)], 20, 20);
    let (square, _) = run(&[item(KIND_RECT, RED, 0.0, 0.0, 20.0, 20.0, 0.0)], 20, 20);
    assert!(round.pixel(0, 0).r < 20);
    assert_eq!(square.pixel(0, 0), Color32::new(255, 0, 0, 255));
    assert_eq!(round.pixel(10, 10), Color32::new(255, 0, 0, 255));
}

#[test]
fn a_line_is_drawn_as_a_rectangle_with_its_width() {
    let (s, r) = run(&[item(KIND_LINE, BLUE, 2.0, 4.0, 10.0, 4.0, 2.0)], 16, 8);
    assert_eq!(count(&s, Color32::new(0, 0, 255, 255)), 16);
    assert_eq!(r.drawn, 1);
}

#[test]
fn a_clip_limits_the_items_after_it_and_a_pop_lifts_it() {
    let items = [
        item(KIND_PUSH_CLIP, 0, 2.0, 2.0, 4.0, 4.0, 0.0),
        item(KIND_RECT, RED, 0.0, 0.0, 8.0, 8.0, 0.0),
        item(KIND_POP_CLIP, 0, 0.0, 0.0, 0.0, 0.0, 0.0),
        item(KIND_RECT, BLUE, 0.0, 0.0, 1.0, 1.0, 0.0),
    ];
    let (s, r) = run(&items, 8, 8);
    assert_eq!(count(&s, Color32::new(255, 0, 0, 255)), 16);
    assert_eq!(s.pixel(0, 0), Color32::new(0, 0, 255, 255));
    assert_eq!(r.drawn, 4);
    assert_eq!(r.canvas.closed_clips, 0);
}

#[test]
fn text_and_glyph_items_are_skipped_and_counted_and_draw_nothing() {
    let items = [
        PaintItem { kind: KIND_TEXT, color: RED, a: 0.0, b: 0.0, extra: 8.0, text_len: 3, ..Default::default() },
        PaintItem { kind: KIND_GLYPHS, color: RED, a: 0.0, b: 8.0, extra: 8.0, text_len: 2, ..Default::default() },
        PaintItem { kind: KIND_GLYPHS, color: RED, a: 0.0, b: 8.0, extra: 8.0, text_len: 2, ..Default::default() },
    ];
    let glyphs = [GlyphPos::default(); 2];
    let mut s = Surface::new(8, 8);
    s.as_mut().clear(Color32::new(0, 0, 0, 255));
    let r = render(&mut Canvas::new(s.as_mut()), &PaintView { items: &items, glyphs: &glyphs });
    assert_eq!((r.skipped_text, r.skipped_glyphs, r.drawn), (1, 2, 0));
    assert_eq!(count(&s, Color32::new(0, 0, 0, 255)), 64);
}

#[test]
fn a_custom_item_is_reported_with_its_clip_and_draws_nothing() {
    let items = [
        item(KIND_PUSH_CLIP, 0, 2.0, 2.0, 10.0, 6.0, 0.0),
        PaintItem { kind: KIND_CUSTOM, a: 1.0, b: 1.0, c: 6.0, d: 5.0, text_start: 42, ..Default::default() },
        item(KIND_POP_CLIP, 0, 0.0, 0.0, 0.0, 0.0, 0.0),
        PaintItem { kind: KIND_CUSTOM, a: 0.0, b: 0.0, c: 4.0, d: 4.0, text_start: 7, ..Default::default() },
    ];
    let (s, r) = run(&items, 16, 8);
    assert_eq!(count(&s, Color32::new(0, 0, 0, 255)), 128);
    assert_eq!(r.slots.len(), 2);
    assert_eq!((r.slots[0].id, r.slots[0].x, r.slots[0].w), (42, 1.0, 6.0));
    assert_eq!((r.slots[0].clip.x0, r.slots[0].clip.y0, r.slots[0].clip.x1, r.slots[0].clip.y1), (2, 2, 12, 8));
    assert_eq!(r.slots[1].id, 7);
    assert_eq!((r.slots[1].clip.x1, r.slots[1].clip.y1), (16, 8), "outside the clip it is the whole surface");
}

#[test]
fn an_unknown_kind_is_skipped_and_counted_never_an_error() {
    let items = [item(99, RED, 0.0, 0.0, 8.0, 8.0, 0.0), item(7, RED, 0.0, 0.0, 8.0, 8.0, 0.0), item(KIND_RECT, BLUE, 0.0, 0.0, 1.0, 1.0, 0.0)];
    let (s, r) = run(&items, 8, 8);
    assert_eq!((r.skipped_unknown, r.drawn), (2, 1));
    assert_eq!(s.pixel(0, 0), Color32::new(0, 0, 255, 255));
    assert_eq!(s.pixel(5, 5), Color32::new(0, 0, 0, 255));
}

#[test]
fn bad_lists_are_repaired_and_counted() {
    let items = [
        item(KIND_POP_CLIP, 0, 0.0, 0.0, 0.0, 0.0, 0.0),
        item(KIND_PUSH_CLIP, 0, 0.0, 0.0, 4.0, 4.0, 0.0),
        item(KIND_PUSH_CLIP, 0, 0.0, 0.0, 2.0, 2.0, 0.0),
        item(KIND_RECT, RED, 0.0, 0.0, -3.0, 4.0, 0.0),
        item(KIND_RECT, RED, f32::NAN, 0.0, 4.0, 4.0, 0.0),
        item(KIND_LINE, RED, 1.0, 1.0, 1.0, 1.0, 2.0),
    ];
    let (_, r) = run(&items, 8, 8);
    assert_eq!(r.canvas.ignored_pops, 1);
    assert_eq!(r.canvas.closed_clips, 2);
    assert_eq!(r.canvas.skipped_shapes, 3);
}

#[test]
fn an_empty_list_draws_nothing_and_reports_nothing() {
    let (s, r) = run(&[], 4, 4);
    assert_eq!(r, mid_paint_cpu::Report::default());
    assert_eq!(count(&s, Color32::new(0, 0, 0, 255)), 16);
}

#[test]
fn the_blend_space_of_the_canvas_is_honored() {
    let items = [item(KIND_RECT, 0xFFFFFF80, 0.0, 0.0, 2.0, 2.0, 0.0)];
    let mut a = Surface::new(2, 2);
    a.as_mut().clear(Color32::new(0, 0, 0, 255));
    render(&mut Canvas::new(a.as_mut()), &PaintView { items: &items, glyphs: &[] });
    let mut b = Surface::new(2, 2);
    b.as_mut().clear(Color32::new(0, 0, 0, 255));
    render(&mut Canvas::new(b.as_mut()).with_blend_space(BlendSpace::Linear), &PaintView { items: &items, glyphs: &[] });
    assert_eq!(a.pixel(0, 0).r, 128);
    assert_eq!(b.pixel(0, 0).r, 188);
}

#[test]
fn a_list_of_random_garbage_never_panics_or_hangs() {
    let mut state = 0xFEED_FACE_CAFE_BEEFu64;
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    let items: Vec<PaintItem> = (0..5000)
        .map(|_| {
            let r = next();
            PaintItem {
                kind: (r % 9) as u32,
                color: (r >> 8) as u32,
                a: f32::from_bits((next() >> 32) as u32),
                b: f32::from_bits((next() >> 32) as u32),
                c: f32::from_bits((next() >> 32) as u32),
                d: f32::from_bits((next() >> 32) as u32),
                extra: f32::from_bits((next() >> 32) as u32),
                text_start: next() as u32,
                text_len: next() as u32,
            }
        })
        .collect();
    let (_, r) = run(&items, 24, 24);
    assert!(r.drawn + r.skipped_text + r.skipped_glyphs + r.skipped_unknown + r.slots.len() as u32 == 5000);
}
