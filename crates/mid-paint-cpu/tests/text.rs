// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu.md, section "text.rs"
// ============================================================================
//! Glyph masks, the cache, glyph runs and the lowering of text items, against
//! the bundled DejaVu Sans and a font written for the test.
//!
//! Where a result can be stated by hand it is (snapping, the baseline row,
//! where ink may and may not be); where it is compared with another drawing
//! the other drawing is made by a different route (the outline filled as a
//! path, a cold render against a cached one).

use std::panic::{catch_unwind, AssertUnwindSafe};

use mid_math::Color32;
use mid_paint_cpu::paint::{GlyphPos, PaintItem, PaintView, KIND_GLYPHS, KIND_LINE, KIND_POP_CLIP, KIND_PUSH_CLIP, KIND_RECT, KIND_TEXT};
use mid_paint_cpu::text::{em_for_height, glyph_mask, lower_text, snap, Snapped, TextContext};
use mid_paint_cpu::{render, render_with_text};
use mid_raster::{Canvas, FillRule, Path, Surface};
use mid_text::{advance_px, layout, layout_in, scale_for, Font, FontId, Fonts, GlyphId, OutlineSink, Scaled, TextMeasure, TextStyle};

#[path = "../../mid-text/tests/synth/mod.rs"]
mod synth;
use synth::{glyph, simple_glyph, Spec};

const DEJAVU: &[u8] = include_bytes!("../../../apps/editor-android/assets/fonts/DejaVuSans.ttf");
const BG: u32 = 0x101830FF;
const INK: u32 = 0xF0C060FF;

fn dejavu() -> Font {
    Font::parse(DEJAVU.to_vec()).expect("bundled font")
}

// Glyph 2 ('A') is a plain box here, so it differs from DejaVu's glyph 2.
fn box_font() -> Font {
    let sq = |x0: i16, y0: i16, x1: i16, y1: i16| vec![(x0, y0, true), (x0, y1, true), (x1, y1, true), (x1, y0, true)];
    let spec = Spec::new(
        vec![
            glyph(500, 50, simple_glyph(&[sq(50, 0, 450, 700)])),
            glyph(300, 0, Vec::new()),
            glyph(600, 100, simple_glyph(&[sq(100, 0, 500, 700)])),
        ],
        vec![(0x20, 1), (0x41, 2)],
    );
    Font::parse(spec.build()).expect("synthetic font")
}

fn context() -> TextContext {
    let mut fonts = Fonts::new();
    fonts.add(dejavu());
    fonts.add(box_font());
    TextContext::new(fonts)
}

fn run(font: u32, size: f32, x: f32, y: f32, color: u32, start: u32, len: u32) -> PaintItem {
    PaintItem { kind: KIND_GLYPHS, color, a: x, b: y, c: font as f32, extra: size, text_start: start, text_len: len, ..PaintItem::default() }
}

fn gp(glyph: u32, x: f32, y: f32) -> GlyphPos {
    GlyphPos { glyph, x, y }
}

fn clip(kind: u32, x: f32, y: f32, w: f32, h: f32) -> PaintItem {
    PaintItem { kind, a: x, b: y, c: w, d: h, ..PaintItem::default() }
}

fn draw(ctx: &mut TextContext, items: &[PaintItem], glyphs: &[GlyphPos], w: u32, h: u32) -> (Surface, mid_paint_cpu::Report) {
    let mut s = Surface::new(w, h);
    s.as_mut().clear(Color32::from_u32_rgba(BG));
    let report = {
        let mut c = Canvas::new(s.as_mut());
        render_with_text(&mut c, &PaintView { items, glyphs }, ctx)
    };
    (s, report)
}

fn pixels(ctx: &mut TextContext, items: &[PaintItem], glyphs: &[GlyphPos], w: u32, h: u32) -> Vec<u8> {
    draw(ctx, items, glyphs, w, h).0.bytes().to_vec()
}

fn background(w: u32, h: u32) -> Vec<u8> {
    let mut s = Surface::new(w, h);
    s.as_mut().clear(Color32::from_u32_rgba(BG));
    s.bytes().to_vec()
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

// ── Snapping, by hand ─────────────────────────────────────────────────────────

#[test]
fn x_snaps_to_the_nearest_quarter_and_halfway_goes_right() {
    let at = |x: f32| snap(x, 0.0).map(|s| (s.x, s.step));
    assert_eq!(at(10.0), Some((10, 0)));
    assert_eq!(at(10.12), Some((10, 0)));
    assert_eq!(at(10.125), Some((10, 1)), "halfway between 10 and 10.25");
    assert_eq!(at(10.25), Some((10, 1)));
    assert_eq!(at(10.4), Some((10, 2)));
    assert_eq!(at(10.74), Some((10, 3)));
    assert_eq!(at(10.9), Some((11, 0)));
    assert_eq!(at(-0.1), Some((0, 0)));
    assert_eq!(at(-0.2), Some((-1, 3)), "minus a quarter is a quarter left of pixel 0");
    assert_eq!(at(-3.0), Some((-3, 0)));
}

#[test]
fn y_snaps_to_the_nearest_row_and_halfway_goes_down() {
    let at = |y: f32| snap(0.0, y).map(|s| s.y);
    assert_eq!(at(30.0), Some(30));
    assert_eq!(at(30.49), Some(30));
    assert_eq!(at(30.5), Some(31));
    assert_eq!(at(-0.5), Some(0));
    assert_eq!(at(-0.51), Some(-1));
}

#[test]
fn positions_that_are_not_finite_or_absurdly_far_do_not_snap() {
    for (x, y) in [(f32::NAN, 0.0), (0.0, f32::NAN), (f32::INFINITY, 0.0), (0.0, f32::NEG_INFINITY), (1.0e5, 0.0), (0.0, -1.0e5), (1.0e30, 0.0)] {
        assert_eq!(snap(x, y), None, "({x}, {y})");
    }
    assert_eq!(snap(99_999.0, -99_999.0), Some(Snapped { x: 99_999, step: 0, y: -99_999 }));
}

// ── The mask ──────────────────────────────────────────────────────────────────

#[test]
fn a_mask_lies_above_the_baseline_and_a_space_has_none() {
    let f = dejavu();
    let h = glyph_mask(&f, f.glyph_id('H'), 24.0, 0).expect("mask");
    // Capital H of DejaVu is 0.729 em tall: 17.5 px at 24, so the rows are about -18..0, none below the baseline.
    assert!(h.region.y1 <= 1 && h.region.y0 <= -17 && h.region.y0 >= -19, "{:?}", h.region);
    assert!(h.region.x0 >= 0 && h.region.width() >= 10);
    let space = glyph_mask(&f, f.glyph_id(' '), 24.0, 0).expect("a space has an empty mask");
    assert!(space.region.is_empty() && space.data.is_empty());
}

#[test]
fn a_quarter_step_moves_the_ink_a_quarter_pixel_right_and_keeps_its_amount() {
    // A wide stem (the 'l' at 120 px is about 11 px across) so that the bias of a centroid taken on pixel centers is small.
    let f = dejavu();
    let stats = |step: u8| {
        let m = glyph_mask(&f, f.glyph_id('l'), 120.0, step).unwrap();
        let (mut sum, mut moment) = (0u64, 0i64);
        for y in m.region.y0..m.region.y1 {
            for x in m.region.x0..m.region.x1 {
                let c = m.at(x, y) as u64;
                sum += c;
                moment += c as i64 * (x as i64 * 1000 + 500);
            }
        }
        (sum, moment as f64 / sum as f64 / 1000.0)
    };
    let all: Vec<(u64, f64)> = (0..4u8).map(stats).collect();
    for k in 0..3 {
        let shift = all[k + 1].1 - all[k].1;
        assert!((shift - 0.25).abs() < 0.03, "step {k}: moved {shift}");
    }
    let (lo, hi) = (all.iter().map(|a| a.0).min().unwrap(), all.iter().map(|a| a.0).max().unwrap());
    assert!(((hi - lo) as f64 / hi as f64) < 0.01, "the amount of ink changes with the step: {lo}..{hi}");
}

#[test]
fn a_size_that_is_not_usable_or_a_mask_that_is_too_big_gives_none() {
    let f = dejavu();
    for size in [0.0, -5.0, f32::NAN, f32::INFINITY, 1.0e30] {
        assert!(glyph_mask(&f, f.glyph_id('A'), size, 0).is_none(), "size {size}");
    }
    // 'A' at 6,000 px is about 4,000 by 4,400 pixels: over the limit of 4 million.
    assert!(glyph_mask(&f, f.glyph_id('A'), 6000.0, 0).is_none());
}

// ── Drawing a run ─────────────────────────────────────────────────────────────

// The reference: the same mask, blended by the canvas at a position worked out by hand.
#[allow(clippy::too_many_arguments)]
fn by_hand(font: &Font, glyph_id: u32, size: f32, ix: i32, step: u8, iy: i32, color: u32, w: u32, h: u32) -> Vec<u8> {
    let mut s = Surface::new(w, h);
    s.as_mut().clear(Color32::from_u32_rgba(BG));
    {
        let mut c = Canvas::new(s.as_mut());
        let m = glyph_mask(font, GlyphId(glyph_id), size, step).unwrap();
        c.draw_mask(&m, ix, iy, Color32::from_u32_rgba(color));
    }
    s.bytes().to_vec()
}

#[test]
fn a_glyph_run_is_the_mask_at_the_position_snapped_by_hand() {
    let f = dejavu();
    let mut ctx = context();
    let g = f.glyph_id('R').0;
    // (pen x, pen y, whole x, quarter step, baseline row), each worked out by hand.
    let cases = [(10.3, 30.4, 10, 1u8, 30), (10.0, 30.5, 10, 0, 31), (10.9, 29.99, 11, 0, 30), (12.62, 31.2, 12, 2, 31), (9.98, 30.0, 10, 0, 30)];
    for (x, y, ix, step, iy) in cases {
        for size in [9.0, 12.5, 16.0, 24.0, 48.0] {
            let got = pixels(&mut ctx, &[run(0, size, x, y, INK, 0, 1)], &[gp(g, 0.0, 0.0)], 80, 70);
            assert_eq!(got, by_hand(&f, g, size, ix, step, iy, INK, 80, 70), "pen ({x}, {y}) size {size}");
        }
    }
}

#[test]
fn glyph_offsets_add_to_the_run_origin_before_snapping() {
    let f = dejavu();
    let mut ctx = context();
    let (a, b) = (f.glyph_id('a').0, f.glyph_id('b').0);
    let got = pixels(&mut ctx, &[run(0, 16.0, 4.1, 20.0, INK, 0, 2)], &[gp(a, 0.0, 0.0), gp(b, 9.4, 3.0)], 60, 40);
    // Second glyph: 4.1 + 9.4 is 13.5, which is whole pixel 13 and step 2; its row is 20 + 3.
    let mut s = Surface::new(60, 40);
    s.as_mut().clear(Color32::from_u32_rgba(BG));
    {
        let mut c = Canvas::new(s.as_mut());
        let col = Color32::from_u32_rgba(INK);
        // 4.1 * 4 + 0.5 = 16.9 -> 16 -> x 4, step 0.
        c.draw_mask(&glyph_mask(&f, GlyphId(a), 16.0, 0).unwrap(), 4, 20, col);
        c.draw_mask(&glyph_mask(&f, GlyphId(b), 16.0, 2).unwrap(), 13, 23, col);
    }
    assert_eq!(got, s.bytes());
}

fn outline_path(font: &Font, glyph_id: u32, size: f32, dx: f32, dy: f32) -> Path {
    struct S<'a>(&'a mut Path);
    impl OutlineSink for S<'_> {
        fn move_to(&mut self, x: f32, y: f32) {
            self.0.move_to(x, y);
        }
        fn line_to(&mut self, x: f32, y: f32) {
            self.0.line_to(x, y);
        }
        fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
            self.0.quad_to(cx, cy, x, y);
        }
        fn close(&mut self) {
            self.0.close();
        }
    }
    let scale = scale_for(font, size);
    let mut p = Path::new();
    {
        let mut s = S(&mut p);
        let mut sc = Scaled::new(&mut s, scale, -scale, dx, dy);
        font.outline(GlyphId(glyph_id), &mut sc);
    }
    p
}

#[test]
fn a_glyph_run_agrees_with_filling_the_outline_as_a_path() {
    // A different route to the same picture: the outline filled directly at the snapped position. The two differ only where a
    // coordinate falls on a rounding tie of the 24.8 grid after the float shift, so the allowance is two levels, not zero.
    let f = dejavu();
    let mut ctx = context();
    let mut worst = 0i32;
    for ch in ['H', 'e', 'g', 'W', '@', 'é'] {
        let g = f.glyph_id(ch).0;
        for size in [10.0, 16.0, 24.0, 40.0] {
            let got = pixels(&mut ctx, &[run(0, size, 12.5, 44.0, INK, 0, 1)], &[gp(g, 0.0, 0.0)], 72, 64);
            let mut s = Surface::new(72, 64);
            s.as_mut().clear(Color32::from_u32_rgba(BG));
            {
                let mut c = Canvas::new(s.as_mut());
                // 12.5 is exactly step 2 of pixel 12; the baseline 44.0 is row 44.
                c.fill_path(&outline_path(&f, g, size, 12.5, 44.0), FillRule::NonZero, Color32::from_u32_rgba(INK));
            }
            for (a, b) in got.iter().zip(s.bytes()) {
                worst = worst.max((*a as i32 - *b as i32).abs());
            }
        }
    }
    assert!(worst <= 2, "worst channel difference {worst}");
}

#[test]
fn ink_sits_on_the_baseline_and_nowhere_below_it() {
    let f = dejavu();
    let mut ctx = context();
    let g = f.glyph_id('H').0;
    let s = draw(&mut ctx, &[run(0, 24.0, 10.0, 40.0, INK, 0, 1)], &[gp(g, 0.0, 0.0)], 40, 60).0;
    let row_has_ink = |y: u32| (0..40).any(|x| s.pixel(x, y) != Color32::from_u32_rgba(BG));
    for y in 40..60 {
        assert!(!row_has_ink(y), "row {y} is below the baseline");
    }
    for y in 24..40 {
        assert!(row_has_ink(y), "row {y} is inside the capital's height");
    }
    for y in 0..21 {
        assert!(!row_has_ink(y), "row {y} is above the capital");
    }
}

#[test]
fn glyph_items_obey_clips_and_paint_order() {
    let f = dejavu();
    let mut ctx = context();
    let g = f.glyph_id('H').0;
    let list = [
        PaintItem { kind: KIND_RECT, color: 0x203060FF, a: 0.0, b: 0.0, c: 60.0, d: 60.0, ..PaintItem::default() },
        clip(KIND_PUSH_CLIP, 14.0, 0.0, 6.0, 60.0),
        run(0, 40.0, 8.0, 48.0, INK, 0, 1),
        clip(KIND_POP_CLIP, 0.0, 0.0, 0.0, 0.0),
    ];
    let (s, report) = draw(&mut ctx, &list, &[gp(g, 0.0, 0.0)], 60, 60);
    assert_eq!((report.drawn, report.glyphs, report.skipped_glyphs), (4, 1, 0));
    let panel = Color32::from_u32_rgba(0x203060FF);
    let mut inside = false;
    for y in 0..60 {
        for x in 0..60 {
            let p = s.pixel(x, y);
            if (14..20).contains(&x) {
                inside |= p != panel;
            } else {
                assert_eq!(p, panel, "({x}, {y}) is outside the clip");
            }
        }
    }
    assert!(inside, "the clip let some ink through");
}

// ── The cache ─────────────────────────────────────────────────────────────────

fn word(f: &Font, s: &str) -> Vec<GlyphPos> {
    let (_, glyphs) = mid_text::shape_line(f, &TextStyle::new(FontId(0), 16.0), s);
    let mut pen = 0.0;
    glyphs
        .iter()
        .map(|g| {
            let p = gp(g.glyph.0, pen, 0.0);
            pen += g.x_advance;
            p
        })
        .collect()
}

#[test]
fn the_second_draw_finds_every_mask_and_draws_the_same_bytes() {
    let f = dejavu();
    let glyphs = word(&f, "Hello, world");
    let items = [run(0, 16.0, 3.0, 20.0, INK, 0, glyphs.len() as u32)];
    let mut ctx = context();
    let cold = pixels(&mut ctx, &items, &glyphs, 120, 30);
    let after_first = ctx.cache().stats();
    assert_eq!(after_first.hits + after_first.misses, glyphs.len() as u64);
    assert!(after_first.misses > 0 && after_first.hits > 0, "'l' and 'o' repeat inside the text at the same quarter step: {after_first:?}");
    let warm = pixels(&mut ctx, &items, &glyphs, 120, 30);
    let after_second = ctx.cache().stats();
    assert_eq!(cold, warm);
    assert_eq!(after_second.misses, after_first.misses, "no mask was made again");
    assert_eq!(after_second.hits, after_first.hits + glyphs.len() as u64);
    assert_eq!(pixels(&mut context(), &items, &glyphs, 120, 30), cold, "a fresh context draws the same");
}

#[test]
fn size_step_glyph_and_font_each_make_a_different_mask() {
    let f = dejavu();
    let (a, b) = (f.glyph_id('A').0, f.glyph_id('B').0);
    // DejaVu's glyph 2 has no outline and the test font's glyph 2 is a box, so one id means two different masks.
    assert!(f.glyph_id('A').0 != 2 && glyph_mask(&f, GlyphId(2), 16.0, 0).unwrap().data.is_empty());
    let mut ctx = context();
    let one = |ctx: &mut TextContext, font: u32, glyph: u32, size: f32, x: f32| pixels(ctx, &[run(font, size, x, 30.0, INK, 0, 1)], &[gp(glyph, 0.0, 0.0)], 50, 40);
    let variants: Vec<(u32, u32, f32, f32)> = vec![(0, a, 16.0, 5.0), (0, a, 16.5, 5.0), (0, a, 16.0, 5.25), (0, b, 16.0, 5.0), (1, 2, 16.0, 5.0), (0, 2, 16.0, 5.0)];
    // Warm the cache with every variant, then each must still equal its own cold render.
    let warm: Vec<Vec<u8>> = variants.iter().map(|&(fo, gl, sz, x)| one(&mut ctx, fo, gl, sz, x)).collect();
    for (i, &(fo, gl, sz, x)) in variants.iter().enumerate() {
        assert_eq!(one(&mut ctx, fo, gl, sz, x), warm[i], "variant {i} again, with every other mask in the cache");
        assert_eq!(one(&mut context(), fo, gl, sz, x), warm[i], "variant {i} cold");
    }
    for i in 0..variants.len() {
        for j in i + 1..variants.len() {
            assert_ne!(warm[i], warm[j], "variants {i} and {j} must not share a mask");
        }
    }
    assert_eq!(ctx.cache().stats().misses as usize, variants.len());
}

#[test]
fn the_cache_stays_inside_its_budget_and_never_changes_a_picture() {
    let f = dejavu();
    let glyphs: Vec<GlyphPos> = (0..60u32).map(|i| gp(f.glyph_id(char::from_u32(0x41 + i).unwrap()).0, (i % 12) as f32 * 14.0, (i / 12) as f32 * 20.0)).collect();
    let items = [run(0, 16.0, 2.0, 18.0, INK, 0, glyphs.len() as u32)];
    let reference = pixels(&mut context(), &items, &glyphs, 180, 110);
    let mut small = TextContext::with_cache_limit(context().fonts().clone(), 2048);
    for _ in 0..3 {
        assert_eq!(pixels(&mut small, &items, &glyphs, 180, 110), reference);
        assert!(small.cache().bytes() <= 2048, "{} bytes held", small.cache().bytes());
    }
    assert!(small.cache().stats().clears > 0, "60 masks of about 100 bytes do not fit in 2 KiB");
}

#[test]
fn a_mask_too_big_to_keep_is_used_once_and_drawn_the_same() {
    let f = dejavu();
    let g = f.glyph_id('W').0;
    let items = [run(0, 100.0, 4.0, 90.0, INK, 0, 1)];
    let reference = pixels(&mut context(), &items, &[gp(g, 0.0, 0.0)], 130, 100);
    let mut tiny = TextContext::with_cache_limit(context().fonts().clone(), 8192);
    assert_eq!(pixels(&mut tiny, &items, &[gp(g, 0.0, 0.0)], 130, 100), reference);
    let st = tiny.cache().stats();
    assert_eq!((st.uncached, tiny.cache().len(), tiny.cache().bytes()), (1, 0, 0), "{st:?}");
}

// ── Lists that are wrong ──────────────────────────────────────────────────────

#[test]
fn without_fonts_glyph_items_are_skipped_and_counted() {
    let items = [run(0, 16.0, 1.0, 10.0, INK, 0, 1)];
    let mut s = Surface::new(20, 20);
    let report = render(&mut Canvas::new(s.as_mut()), &PaintView { items: &items, glyphs: &[gp(36, 0.0, 0.0)] });
    assert_eq!((report.drawn, report.skipped_glyphs, report.glyphs), (0, 1, 0));
}

#[test]
fn an_item_that_cannot_be_read_is_skipped_and_draws_nothing() {
    let pool = [gp(36, 0.0, 0.0), gp(37, 8.0, 0.0)];
    let bad = [
        run(2, 16.0, 1.0, 10.0, INK, 0, 1),          // no font 2
        run(0, 16.0, 1.0, 10.0, INK, 1, 2),          // range ends past the pool
        run(0, 16.0, 1.0, 10.0, INK, 2, 1),          // starts at the end
        run(0, 16.0, 1.0, 10.0, INK, u32::MAX, 5),   // start plus length overflows u32 and usize on 32 bits
        run(0, 16.0, 1.0, 10.0, INK, 0, u32::MAX),   // length beyond anything
        run(0, 0.0, 1.0, 10.0, INK, 0, 1),           // size zero
        run(0, -3.0, 1.0, 10.0, INK, 0, 1),          // negative size
        run(0, f32::NAN, 1.0, 10.0, INK, 0, 1),      // NaN size
        run(0, 16.0, f32::NAN, 10.0, INK, 0, 1),     // NaN origin
        run(0, 16.0, 1.0, f32::INFINITY, INK, 0, 1), // infinite origin
        PaintItem { c: 0.5, ..run(0, 16.0, 1.0, 10.0, INK, 0, 1) },        // font index not an integer
        PaintItem { c: -1.0, ..run(0, 16.0, 1.0, 10.0, INK, 0, 1) },       // negative font index
        PaintItem { c: f32::NAN, ..run(0, 16.0, 1.0, 10.0, INK, 0, 1) },   // NaN font index
        PaintItem { c: 3.0e9, ..run(0, 16.0, 1.0, 10.0, INK, 0, 1) },      // beyond 2^24
    ];
    let mut ctx = context();
    let (s, report) = draw(&mut ctx, &bad, &pool, 30, 30);
    assert_eq!((report.skipped_glyphs, report.drawn, report.glyphs), (bad.len() as u32, 0, 0), "{report:?}");
    assert_eq!(s.bytes(), background(30, 30).as_slice());
}

#[test]
fn a_bad_entry_in_a_good_run_is_left_out_and_counted_and_the_rest_is_drawn() {
    let f = dejavu();
    let (a, b) = (f.glyph_id('a').0, f.glyph_id('b').0);
    let mut ctx = context();
    let pool = [gp(a, 0.0, 0.0), gp(b, f32::NAN, 0.0), gp(b, 1.0e9, 0.0), gp(b, 10.0, 0.0)];
    let (s, report) = draw(&mut ctx, &[run(0, 16.0, 2.0, 20.0, INK, 0, 4)], &pool, 40, 30);
    assert_eq!((report.drawn, report.glyphs, report.left_out_glyphs), (1, 2, 2), "{report:?}");
    let clean = pixels(&mut context(), &[run(0, 16.0, 2.0, 20.0, INK, 0, 2)], &[gp(a, 0.0, 0.0), gp(b, 10.0, 0.0)], 40, 30);
    assert_eq!(s.bytes(), clean.as_slice(), "the same picture as the run without the bad entries");
}

#[test]
fn a_glyph_whose_mask_is_too_big_is_left_out_and_counted_and_a_space_beside_it_is_not() {
    let f = dejavu();
    let mut ctx = context();
    let pool = [gp(f.glyph_id('A').0, 0.0, 0.0), gp(f.glyph_id(' ').0, 4000.0, 0.0)];
    let (s, report) = draw(&mut ctx, &[run(0, 6000.0, 0.0, 10.0, INK, 0, 2)], &pool, 30, 30);
    assert_eq!((report.drawn, report.glyphs, report.left_out_glyphs), (1, 1, 1), "{report:?}");
    assert_eq!(s.bytes(), background(30, 30).as_slice());
}

#[test]
fn a_glyph_past_the_end_of_the_font_and_a_space_draw_nothing_and_are_not_errors() {
    let mut ctx = context();
    let (s, report) = draw(&mut ctx, &[run(0, 16.0, 2.0, 20.0, INK, 0, 2)], &[gp(999_999, 0.0, 0.0), gp(3, 6.0, 0.0)], 30, 30);
    assert_eq!((report.glyphs, report.left_out_glyphs), (2, 0), "{report:?}");
    assert_eq!(s.bytes(), background(30, 30).as_slice());
}

#[test]
fn nothing_the_list_holds_can_make_the_backend_panic() {
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let weird = [0.0f32, -0.0, 1.0, -1.0, 0.5, 16.0, 1.0e-30, 1.0e30, -1.0e30, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 4096.0, 16_777_216.0, 100_000.0];
    let pick = |r: u64| weird[(r % weird.len() as u64) as usize];
    let mut ctx = context();
    let r = catch_unwind(AssertUnwindSafe(|| {
        for _ in 0..400 {
            let pool: Vec<GlyphPos> = (0..6).map(|_| gp((next() % 400) as u32, pick(next()), pick(next()))).collect();
            let items: Vec<PaintItem> = (0..8)
                .map(|_| PaintItem {
                    kind: (next() % 8) as u32,
                    color: next() as u32,
                    a: pick(next()),
                    b: pick(next()),
                    c: pick(next()),
                    d: pick(next()),
                    extra: if next() % 3 == 0 { pick(next()) } else { 8.0 + (next() % 50) as f32 },
                    text_start: (next() % 9) as u32,
                    text_len: (next() % 9) as u32,
                })
                .collect();
            let mut s = Surface::new(48, 48);
            let mut c = Canvas::new(s.as_mut());
            let _ = render_with_text(&mut c, &PaintView { items: &items, glyphs: &pool }, &mut ctx);
        }
    }));
    assert!(r.is_ok());
}

// ── Lowering text items ───────────────────────────────────────────────────────

fn text_item(x: f32, y: f32, size: f32, color: u32, start: u32, len: u32) -> PaintItem {
    PaintItem { kind: KIND_TEXT, color, a: x, b: y, extra: size, text_start: start, text_len: len, ..PaintItem::default() }
}

fn fonts() -> Fonts {
    let mut fonts = Fonts::new();
    fonts.add(dejavu());
    fonts
}

#[test]
fn other_kinds_pass_through_in_order_and_text_becomes_a_glyph_item_in_its_place() {
    let items = [
        PaintItem { kind: KIND_RECT, color: 1, a: 1.0, b: 2.0, c: 3.0, d: 4.0, ..PaintItem::default() },
        text_item(5.0, 6.0, 16.0, 0xAABBCCDD, 0, 2),
        PaintItem { kind: KIND_LINE, color: 2, a: 1.0, b: 2.0, c: 3.0, d: 4.0, extra: 2.0, ..PaintItem::default() },
        PaintItem { kind: 77, color: 3, ..PaintItem::default() },
    ];
    let lowered = lower_text(&items, b"Hi", &fonts(), FontId(0), 0);
    assert_eq!(lowered.items.len(), 4);
    assert_eq!(lowered.items[0], items[0]);
    assert_eq!(lowered.items[2], items[2]);
    assert_eq!(lowered.items[3], items[3], "an unknown kind passes through for the backend to count");
    let g = lowered.items[1];
    assert_eq!((g.kind, g.color, g.a, g.extra, g.c, g.d), (KIND_GLYPHS, 0xAABBCCDD, 5.0, em_for_height(&dejavu(), 16.0), 0.0, 0.0));
    assert_eq!((g.text_start, g.text_len, lowered.glyphs.len(), lowered.dropped), (0, 2, 2, 0));
}

#[test]
fn a_text_item_is_as_tall_as_its_size_from_the_top_of_the_ascent_to_the_bottom_of_the_descent() {
    // The meaning of a font size in raylib, stb_truetype and Dear ImGui, and what the editor's layout was made around. Stated by hand from
    // DejaVu's hhea numbers: ascent 1901, descent -483, 2048 units to the em, so a height of 20 is an em of 20 * 2048 / 2384.
    let f = dejavu();
    assert_eq!((f.ascent(), f.descent(), f.units_per_em()), (1901, -483, 2048));
    for height in [8.0f32, 12.0, 14.0, 16.0, 20.0, 33.3, 64.0] {
        let em = em_for_height(&f, height);
        assert!((em - height * 2048.0 / 2384.0).abs() < height * 1e-6, "{height}: em {em}");
        let scale = scale_for(&f, em);
        let top_to_bottom = (f.ascent() as f32 - f.descent() as f32) * scale;
        assert!((top_to_bottom - height).abs() < height * 1e-5, "{height}: {top_to_bottom} tall");
    }
}

#[test]
fn the_first_baseline_is_the_top_plus_the_ascent_and_the_glyphs_sit_on_the_pen() {
    let f = dejavu();
    let height = 20.0;
    let lowered = lower_text(&[text_item(7.5, 100.0, height, 0xFFFFFFFF, 0, 3)], b"AVa", &fonts(), FontId(0), 0);
    let em = em_for_height(&f, height);
    let scale = scale_for(&f, em);
    let g = lowered.items[0];
    assert_eq!(g.extra, em, "the glyph item's size is an em");
    assert_eq!(g.b, 100.0 + f.ascent() as f32 * scale, "the baseline is the top plus the hhea ascent at that em");
    let by_hand = 100.0 + height * 1901.0 / 2384.0;
    assert!((g.b - by_hand).abs() < 1e-3, "{} against {by_hand}: ascent over ascent plus descent of the height", g.b);
    let (a, v, l) = (f.glyph_id('A'), f.glyph_id('V'), f.glyph_id('a'));
    assert_eq!(lowered.glyphs[0], gp(a.0, 0.0, 0.0));
    let x1 = advance_px(&f, scale, a, Some(v));
    assert!(f.kern_units(a, v) < 0, "the pair is kerned, so this checks the kerning is in the position");
    assert_eq!(lowered.glyphs[1], gp(v.0, x1, 0.0));
    let x2 = x1 + advance_px(&f, scale, v, Some(l));
    assert_eq!(lowered.glyphs[2], gp(l.0, x2, 0.0), "sums are taken left to right");
}

#[test]
fn a_hard_break_starts_a_new_line_below_the_first_baseline() {
    let f = dejavu();
    let size = 16.0;
    let lowered = lower_text(&[text_item(0.0, 0.0, size, 1, 0, 5)], b"ab\ncd", &fonts(), FontId(0), 0);
    assert_eq!(lowered.items.len(), 1, "one glyph item for the whole text");
    let lay = layout(&f, &TextStyle::new(FontId(0), em_for_height(&f, size)), "ab\ncd", f32::INFINITY);
    assert_eq!(lowered.glyphs.len(), 4);
    assert_eq!((lowered.glyphs[0].y, lowered.glyphs[1].y), (0.0, 0.0));
    // A line's y is the difference of two baselines, so it is the line height to within a rounding of the f32 subtraction.
    assert!((lowered.glyphs[2].y - lay.line_height).abs() < 1e-4, "{} against {}", lowered.glyphs[2].y, lay.line_height);
    assert_eq!(lowered.glyphs[2].y, lowered.glyphs[3].y);
    assert_eq!(lowered.glyphs[2].x, 0.0, "the second line starts at the left again");
}

#[test]
fn the_glyph_range_starts_at_the_base_it_was_given() {
    let lowered = lower_text(&[text_item(0.0, 0.0, 16.0, 1, 0, 1), text_item(0.0, 0.0, 16.0, 1, 1, 2)], b"abc", &fonts(), FontId(0), 10);
    assert_eq!((lowered.items[0].text_start, lowered.items[0].text_len), (10, 1));
    assert_eq!((lowered.items[1].text_start, lowered.items[1].text_len), (11, 2));
    assert_eq!(lowered.glyphs.len(), 3);
}

#[test]
fn text_that_cannot_be_drawn_adds_nothing_and_a_bad_item_is_dropped_and_counted() {
    let pool = b"ok\xFF\xFEbad";
    let items = [
        text_item(0.0, 0.0, 16.0, 1, 0, 0),         // empty: nothing, not an error
        text_item(0.0, 0.0, 16.0, 1, 0, 2),         // "ok": kept
        text_item(0.0, 0.0, 16.0, 1, 2, 2),         // not UTF-8
        text_item(0.0, 0.0, 16.0, 1, 4, 9),         // past the pool
        text_item(0.0, 0.0, 16.0, 1, u32::MAX, 9),  // overflow
        text_item(0.0, 0.0, 0.0, 1, 0, 2),          // size zero
        text_item(0.0, 0.0, f32::NAN, 1, 0, 2),     // NaN size
        text_item(f32::NAN, 0.0, 16.0, 1, 0, 2),    // NaN origin
        text_item(0.0, f32::INFINITY, 16.0, 1, 0, 2), // infinite origin
        text_item(0.0, 0.0, 16.0, 1, 4, 3),         // "bad"
    ];
    let lowered = lower_text(&items, pool, &fonts(), FontId(0), 0);
    assert_eq!(lowered.dropped, 7);
    assert_eq!(lowered.items.len(), 2);
    assert_eq!(lowered.glyphs.len(), 5);
    let only_spaces = lower_text(&[text_item(0.0, 0.0, 16.0, 1, 0, 1)], b"\t", &fonts(), FontId(0), 0);
    assert!(only_spaces.items.is_empty() && only_spaces.dropped == 0, "a control character has no glyph: nothing to draw");
    let missing = lower_text(&items[1..2], pool, &fonts(), FontId(5), 0);
    assert_eq!((missing.items.len(), missing.dropped), (0, 1), "a font that is not in the set");
}

#[test]
fn a_font_other_than_the_first_is_carried_into_the_glyph_item_and_drawn_with() {
    let mut ctx = context();
    // Font 1 is the box font: its 'A' is glyph 2, a box 400 units wide and 700 tall, and its ascent is 800 units.
    let lowered = lower_text(&[text_item(3.0, 2.0, 20.0, INK, 0, 1)], b"A", ctx.fonts(), FontId(1), 0);
    assert_eq!(lowered.items.len(), 1);
    let g = lowered.items[0];
    assert_eq!((g.c, g.b), (1.0, 18.0), "font 1, baseline 2 + 0.8 * 20");
    assert_eq!(lowered.glyphs, vec![gp(2, 0.0, 0.0)]);
    let got = pixels(&mut ctx, &lowered.items, &lowered.glyphs, 40, 40);
    assert_eq!(got, by_hand(&box_font(), 2, 20.0, 3, 0, 18, INK, 40, 40));
}

#[test]
fn what_is_drawn_ends_where_the_measure_says_the_line_ends() {
    // Contract rule 6: the measure returns what the renderer draws. The last glyph's pen position plus its own advance is the
    // line's width, bit for bit, for text of every sort that has one line.
    let f = dejavu();
    let fonts = fonts();
    let mut seed = 0x2545F4914F6CDD1Du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let alphabet: Vec<char> = "AVWTLYo.,: iljfrt1é@\u{3b1}\u{436}".chars().collect();
    for _ in 0..1500 {
        let n = 1 + (next() % 24) as usize;
        let text: String = (0..n).map(|_| alphabet[(next() % alphabet.len() as u64) as usize]).collect();
        let size = [8.0f32, 9.5, 12.0, 16.0, 24.0, 33.3][(next() % 6) as usize];
        let lowered = lower_text(&[text_item(0.0, 0.0, size, 1, 0, text.len() as u32)], text.as_bytes(), &fonts, FontId(0), 0);
        let em = em_for_height(&f, size);
        let style = TextStyle::new(FontId(0), em);
        let width = fonts.line_width(&text, &style);
        let Some(last) = lowered.glyphs.last() else {
            assert_eq!(width, 0.0, "{text:?}");
            continue;
        };
        let scale = scale_for(&f, em);
        let end = last.x + advance_px(&f, scale, GlyphId(last.glyph), None);
        assert_eq!(end.to_bits(), width.to_bits(), "{text:?} at {size}");
    }
}

#[test]
fn lowering_then_drawing_equals_drawing_the_glyph_item_by_hand() {
    let f = dejavu();
    let mut ctx = context();
    let lowered = lower_text(&[text_item(6.0, 4.0, 16.0, INK, 0, 5)], b"Hello", ctx.fonts(), FontId(0), 0);
    let got = pixels(&mut ctx, &lowered.items, &lowered.glyphs, 70, 30);
    assert_ne!(got, background(70, 30), "something was drawn");
    let em = em_for_height(&f, 16.0);
    let (_, glyphs) = mid_text::shape_line(&f, &TextStyle::new(FontId(0), em), "Hello");
    let scale = scale_for(&f, em);
    let baseline = 4.0 + f.ascent() as f32 * scale;
    let mut pen = 0.0f32;
    let mut s = Surface::new(70, 30);
    s.as_mut().clear(Color32::from_u32_rgba(BG));
    {
        let mut c = Canvas::new(s.as_mut());
        for g in &glyphs {
            let at = snap(6.0 + pen, baseline).unwrap();
            c.draw_mask(&glyph_mask(&f, g.glyph, em, at.step).unwrap(), at.x, at.y, Color32::from_u32_rgba(INK));
            pen += g.x_advance;
        }
    }
    assert_eq!(got, s.bytes());
}

// ── Pinned ────────────────────────────────────────────────────────────────────

#[test]
fn a_text_scene_has_the_pinned_bytes() {
    // [run] a hash of a lowered and drawn scene, to be the same on every target: only f32 arithmetic of fixed order and integer
    // rasterizing are involved. Pinned on x86_64 Linux.
    let mut ctx = context();
    let pool = b"The quick brown fox\nAV To Wa jumps 0123";
    let items = [
        PaintItem { kind: KIND_RECT, color: 0x203060FF, a: 2.0, b: 2.0, c: 196.0, d: 76.0, extra: 6.0, ..PaintItem::default() },
        text_item(8.0, 6.0, 14.0, 0xF0F0F0FF, 0, 19),
        text_item(8.5, 40.0, 12.0, 0xFFC040FF, 20, 19),
    ];
    let lowered = lower_text(&items, pool, ctx.fonts(), FontId(0), 0);
    let bytes = pixels(&mut ctx, &lowered.items, &lowered.glyphs, 200, 80);
    if let Ok(path) = std::env::var("MID_DUMP_TEXT_SCENE") {
        std::fs::write(path, &bytes).unwrap();
    }
    assert_eq!(fnv(&bytes), PINNED, "got {:#018x}", fnv(&bytes));
}

const PINNED: u64 = 0x8a00c6cb0efa4c91;

// ── Fallback fonts in text items ──────────────────────────────────────────────

// A font with two kanji, 1,000 units to the em and 1,000 wide each: the fallback DejaVu Sans needs for them.
fn kanji_font() -> Font {
    let sq = vec![(50i16, -100i16, true), (50, 800, true), (950, 800, true), (950, -100, true)];
    let spec = Spec::new(
        vec![glyph(500, 0, Vec::new()), glyph(1000, 50, simple_glyph(std::slice::from_ref(&sq))), glyph(1000, 50, simple_glyph(&[sq]))],
        vec![(0x4E00, 1), (0x4E8C, 2)],
    );
    Font::parse(spec.build()).expect("kanji font")
}

fn fonts_with_kanji() -> Fonts {
    let mut f = Fonts::new();
    let main = f.add(dejavu());
    let kanji = f.add(kanji_font());
    f.set_fallbacks(main, &[kanji]);
    f
}

#[test]
fn a_text_that_uses_a_fallback_lowers_to_one_glyph_item_for_each_run_on_one_origin() {
    let fonts = fonts_with_kanji();
    let text = "ab\u{4E00}\u{4E8C}cd";
    let lowered = lower_text(&[text_item(5.0, 7.0, 16.0, INK, 0, text.len() as u32)], text.as_bytes(), &fonts, FontId(0), 0);
    assert_eq!(lowered.items.len(), 3);
    let (r0, r1, r2) = (lowered.items[0], lowered.items[1], lowered.items[2]);
    assert_eq!((r0.c, r1.c, r2.c), (0.0, 1.0, 0.0), "main, kanji, main");
    assert_eq!((r0.a, r1.a, r2.a), (5.0, 5.0, 5.0));
    assert_eq!((r0.b, r1.b), (r1.b, r2.b), "one baseline");
    assert!(r0.extra == r1.extra && r1.extra == r2.extra && r0.extra == em_for_height(&dejavu(), 16.0), "one em for every font");
    assert_eq!(((r0.text_start, r0.text_len), (r1.text_start, r1.text_len), (r2.text_start, r2.text_len)), ((0, 2), (2, 2), (4, 2)));
    assert_eq!(lowered.glyphs.len(), 6);
    assert_eq!(lowered.glyphs[2].glyph, 1);
    assert_eq!(lowered.glyphs[3].glyph, 2);
    // The positions go on across the runs: the kanji start where b ends and 'c' where the second kanji ends.
    let em = em_for_height(&dejavu(), 16.0);
    let lay = layout_in(&fonts, &TextStyle::new(FontId(0), em), text, f32::INFINITY).unwrap();
    let mut pen = 0.0f32;
    for (k, g) in lay.glyphs.iter().enumerate() {
        assert_eq!(lowered.glyphs[k].x, pen, "glyph {k}");
        pen += g.x_advance;
    }
    assert_eq!(lowered.glyphs[2].x, lay.glyphs[0].x_advance + lay.glyphs[1].x_advance);
    // A kanji is 1,000 units of a 1,000 unit em: exactly the em.
    assert_eq!(lay.glyphs[2].x_advance, em);
}

#[test]
fn a_text_that_is_all_fallback_is_one_item_in_the_fallback_font_and_one_that_is_all_main_is_one_in_main() {
    let fonts = fonts_with_kanji();
    let only = lower_text(&[text_item(0.0, 0.0, 16.0, 1, 0, 6)], "\u{4E00}\u{4E8C}".as_bytes(), &fonts, FontId(0), 0);
    assert_eq!((only.items.len(), only.items[0].c, only.items[0].text_len), (1, 1.0, 2));
    let plain = lower_text(&[text_item(0.0, 0.0, 16.0, 1, 0, 3)], b"abc", &fonts, FontId(0), 0);
    assert_eq!((plain.items.len(), plain.items[0].c), (1, 0.0));
    // Two text items keep their own runs and the glyph base carries on through all of them: "a", a kanji and "b" in the first, "cd" after.
    let pool = "a\u{4E00}bcd".as_bytes();
    let both = lower_text(&[text_item(0.0, 0.0, 16.0, 1, 0, 5), text_item(0.0, 20.0, 16.0, 1, 5, 2)], pool, &fonts, FontId(0), 10);
    assert_eq!(both.items.len(), 4, "three runs and one");
    let starts: Vec<(u32, u32)> = both.items.iter().map(|i| (i.text_start, i.text_len)).collect();
    assert_eq!(starts[0], (10, 1), "the first run of the first text starts at the base");
    let mut next = 10;
    for (s, n) in starts {
        assert_eq!(s, next, "the runs of all items are contiguous");
        next += n;
    }
    assert_eq!(next as usize, 10 + both.glyphs.len());
}

#[test]
fn a_text_over_two_fonts_is_drawn_glyph_by_glyph_from_each_fonts_own_outline() {
    let fonts = fonts_with_kanji();
    let mut ctx = TextContext::new(fonts.clone());
    let text = "ab\u{4E00}\u{4E8C}cd";
    let lowered = lower_text(&[text_item(6.0, 4.0, 16.0, INK, 0, text.len() as u32)], text.as_bytes(), ctx.fonts(), FontId(0), 0);
    let got = pixels(&mut ctx, &lowered.items, &lowered.glyphs, 90, 30);
    assert_ne!(got, background(90, 30));
    let em = em_for_height(&dejavu(), 16.0);
    let lay = layout_in(&fonts, &TextStyle::new(FontId(0), em), text, f32::INFINITY).unwrap();
    let main = fonts.get(FontId(0)).unwrap();
    let baseline = 4.0 + main.ascent() as f32 * scale_for(main, em);
    let mut s = Surface::new(90, 30);
    s.as_mut().clear(Color32::from_u32_rgba(BG));
    {
        let mut c = Canvas::new(s.as_mut());
        let mut pen = 0.0f32;
        for g in &lay.glyphs {
            let at = snap(6.0 + pen, baseline).unwrap();
            let font = fonts.get(g.font).unwrap();
            c.draw_mask(&glyph_mask(font, g.glyph, em, at.step).unwrap(), at.x, at.y, Color32::from_u32_rgba(INK));
            pen += g.x_advance;
        }
    }
    assert_eq!(got, s.bytes());
}

#[test]
fn what_is_drawn_ends_where_the_measure_says_across_a_change_of_font() {
    let fonts = fonts_with_kanji();
    let main = dejavu();
    let kanji = kanji_font();
    let mut seed = 0x7A3C_91E5_0B2D_4F68u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let alphabet: Vec<char> = "AVWTo.,: iljfr1\u{4E00}\u{4E8C}\u{4E00}".chars().collect();
    for _ in 0..800 {
        let n = 1 + (next() % 20) as usize;
        let text: String = (0..n).map(|_| alphabet[(next() % alphabet.len() as u64) as usize]).collect();
        let height = [9.0f32, 12.0, 16.5, 24.0][(next() % 4) as usize];
        let lowered = lower_text(&[text_item(0.0, 0.0, height, 1, 0, text.len() as u32)], text.as_bytes(), &fonts, FontId(0), 0);
        let em = em_for_height(&main, height);
        let width = fonts.line_width(&text, &TextStyle::new(FontId(0), em));
        let lay = layout_in(&fonts, &TextStyle::new(FontId(0), em), &text, f32::INFINITY).unwrap();
        let (Some(last), Some(lg)) = (lowered.glyphs.last(), lay.glyphs.last()) else {
            assert_eq!(width, 0.0);
            continue;
        };
        let font = if lg.font == FontId(0) { &main } else { &kanji };
        let end = last.x + advance_px(font, scale_for(font, em), GlyphId(last.glyph), None);
        assert_eq!(end.to_bits(), width.to_bits(), "{text:?} at {height}");
    }
}
