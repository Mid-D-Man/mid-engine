// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu.md, section "text.rs"
// ============================================================================
//! `TextContext::replace_fonts`: the new set answers for every font id, and no mask made for the old set is found afterwards.

use mid_math::Color32;
use mid_paint_cpu::paint::{GlyphPos, PaintItem, PaintView, KIND_GLYPHS};
use mid_paint_cpu::render_with_text;
use mid_paint_cpu::text::TextContext;
use mid_raster::{Canvas, Surface};
use mid_text::{Font, Fonts};

#[path = "../../mid-text/tests/synth/mod.rs"]
mod synth;
use synth::{glyph, simple_glyph, Spec};

const DEJAVU: &[u8] = include_bytes!("../../../apps/editor-android/assets/fonts/DejaVuSans.ttf");
const BG: u32 = 0x101830FF;
const INK: u32 = 0xF0C060FF;

fn dejavu() -> Font {
    Font::parse(DEJAVU.to_vec()).expect("bundled font")
}

// Glyph 2 is a plain box here; in DejaVu Sans glyph 2 has no outline.
fn box_font() -> Font {
    let sq = |x0: i16, y0: i16, x1: i16, y1: i16| vec![(x0, y0, true), (x0, y1, true), (x1, y1, true), (x1, y0, true)];
    let spec = Spec::new(
        vec![glyph(500, 50, simple_glyph(&[sq(50, 0, 450, 700)])), glyph(300, 0, Vec::new()), glyph(600, 100, simple_glyph(&[sq(100, 0, 500, 700)]))],
        vec![(0x20, 1), (0x41, 2)],
    );
    Font::parse(spec.build()).expect("synthetic font")
}

fn fonts_of(list: Vec<Font>) -> Fonts {
    let mut fonts = Fonts::new();
    for f in list {
        fonts.add(f);
    }
    fonts
}

fn item() -> PaintItem {
    PaintItem { kind: KIND_GLYPHS, color: INK, a: 5.0, b: 30.0, c: 0.0, extra: 16.0, text_start: 0, text_len: 1, ..PaintItem::default() }
}

fn draw(ctx: &mut TextContext, glyph: u32) -> Vec<u8> {
    let mut s = Surface::new(40, 40);
    s.as_mut().clear(Color32::from_u32_rgba(BG));
    let glyphs = [GlyphPos { glyph, x: 0.0, y: 0.0 }];
    {
        let mut c = Canvas::new(s.as_mut());
        render_with_text(&mut c, &PaintView { items: &[item()], glyphs: &glyphs }, ctx);
    }
    s.bytes().to_vec()
}

fn background() -> Vec<u8> {
    let mut s = Surface::new(40, 40);
    s.as_mut().clear(Color32::from_u32_rgba(BG));
    s.bytes().to_vec()
}

#[test]
fn a_mask_made_for_the_old_font_is_not_found_for_the_new_one_under_the_same_id() {
    let mut ctx = TextContext::new(fonts_of(vec![dejavu()]));
    // DejaVu's glyph 2 has no outline: the picture is the background, and the empty mask is now in the cache.
    assert_eq!(draw(&mut ctx, 2), background());
    assert!(!ctx.cache().is_empty(), "the old mask is held");

    ctx.replace_fonts(fonts_of(vec![box_font()]));
    assert!(ctx.cache().is_empty() && ctx.cache().bytes() == 0, "replacing the fonts empties the cache");

    // Font 0 is the box font now: its glyph 2 must be drawn, not the old empty mask.
    let after = draw(&mut ctx, 2);
    assert_ne!(after, background(), "the box is drawn");
    let cold = draw(&mut TextContext::new(fonts_of(vec![box_font()])), 2);
    assert_eq!(after, cold, "the same picture as a context made over the new fonts");
}

#[test]
fn the_counters_of_the_cache_stay_and_the_budget_stays() {
    let mut ctx = TextContext::with_cache_limit(fonts_of(vec![dejavu()]), 4096);
    let _ = draw(&mut ctx, 2);
    let before = ctx.cache().stats();
    assert!(before.misses >= 1);
    ctx.replace_fonts(fonts_of(vec![box_font()]));
    assert_eq!(ctx.cache().stats(), before, "counters are not reset");
    for _ in 0..3 {
        let _ = draw(&mut ctx, 2);
    }
    assert!(ctx.cache().bytes() <= 4096);
}

#[test]
fn the_fallback_lists_of_the_new_set_come_with_it() {
    let mut set = fonts_of(vec![dejavu(), box_font()]);
    set.set_general_fallbacks(&[mid_text::FontId(1)]);
    let mut ctx = TextContext::new(fonts_of(vec![dejavu()]));
    ctx.replace_fonts(set);
    assert_eq!(ctx.fonts().len(), 2);
    assert_eq!(ctx.fonts().general_fallbacks(), [mid_text::FontId(1)]);
}
