// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "measure.rs"
// ============================================================================
//! The fallback chain: which font draws a character, a text shaped and laid out over several fonts, and the measure over them.
//!
//! The fonts are written for the test, with numbers that can be worked by hand: advances in font units, different units per em and
//! different vertical metrics from font to font, and kerning pairs that exist in one font only.

use mid_text::{layout, layout_in, scale_for, Font, FontId, Fonts, GlyphId, TextMeasure, TextStyle};

#[path = "synth/mod.rs"]
mod synth;
use synth::{glyph, simple_glyph, Spec};

const DEJAVU: &[u8] = include_bytes!("../../../apps/editor-android/assets/fonts/DejaVuSans.ttf");

/// A font of boxes: each `(char, advance)` gets glyph 1, 2, ... in order (glyph 0 is a notdef of half the em), and a box as wide as the
/// advance less 100 units. A space has no outline. `kern` pairs are by character.
fn font(upem: u16, ascent: i16, descent: i16, gap: i16, chars: &[(char, u16)], kern: &[(char, char, i16)]) -> Font {
    let sq = |x1: i16| vec![(50i16, 0i16, true), (50, 700, true), (x1, 700, true), (x1, 0, true)];
    let mut glyphs = vec![glyph(upem / 2, 0, Vec::new())];
    let mut cmap = Vec::new();
    for (i, &(c, adv)) in chars.iter().enumerate() {
        let data = if c == ' ' { Vec::new() } else { simple_glyph(&[sq(adv as i16 - 50)]) };
        glyphs.push(glyph(adv, if c == ' ' { 0 } else { 50 }, data));
        cmap.push((c as u32, i as u16 + 1));
    }
    let index = |c: char| chars.iter().position(|&(x, _)| x == c).unwrap() as u16 + 1;
    let mut spec = Spec::new(glyphs, cmap);
    spec.upem = upem;
    spec.ascent = ascent;
    spec.descent = descent;
    spec.gap = gap;
    if !kern.is_empty() {
        spec.kern = Some(kern.iter().map(|&(a, b, v)| (index(a), index(b), v)).collect());
    }
    Font::parse(spec.build()).expect("test font")
}

// P: 1000 units to the em, ascent 800, descent 200, gap 100. A, space, B; A then B is kerned by minus 100.
fn p() -> Font {
    font(1000, 800, -200, 100, &[('A', 600), (' ', 300), ('B', 400)], &[('A', 'B', -100)])
}
// Q: 2000 units to the em, ascent 1900 (a taller font than P), descent 300. A, B, C, space; A then B is kerned by minus 400.
fn q() -> Font {
    font(2000, 1900, -300, 0, &[('A', 1000), ('B', 1200), ('C', 1600), (' ', 800)], &[('A', 'B', -400)])
}
// R: D only.
fn r() -> Font {
    font(1000, 800, -200, 0, &[('D', 700)], &[])
}
// S: D and E.
fn s() -> Font {
    font(1000, 800, -200, 0, &[('D', 650), ('E', 550)], &[])
}
// T: F only.
fn t() -> Font {
    font(1000, 800, -200, 0, &[('F', 500)], &[])
}
// U: A only, so that B falls to a fallback.
fn u() -> Font {
    font(1000, 800, -200, 0, &[('A', 600)], &[])
}

const P: FontId = FontId(0);
const Q: FontId = FontId(1);
const R: FontId = FontId(2);
const S: FontId = FontId(3);
const T: FontId = FontId(4);
const U: FontId = FontId(5);

fn set() -> Fonts {
    let mut f = Fonts::new();
    for font in [p(), q(), r(), s(), t(), u()] {
        f.add(font);
    }
    f
}

// ── Which font draws a character ──────────────────────────────────────────────

#[test]
fn a_character_comes_from_the_first_font_that_has_it() {
    let mut f = set();
    assert!(f.set_fallbacks(P, &[Q]));
    // A and B are in P itself, even though Q has them too; C is only in Q.
    assert_eq!(f.resolve(P, 'A'), Some((P, GlyphId(1))));
    assert_eq!(f.resolve(P, 'B'), Some((P, GlyphId(3))));
    assert_eq!(f.resolve(P, 'C'), Some((Q, GlyphId(3))), "Q's third glyph");
    assert_eq!(f.resolve(P, 'Z'), None, "no font has it");
    assert_eq!(f.resolve(Q, 'D'), None, "Q has no fallbacks");
    assert_eq!(f.resolve(FontId(77), 'A'), None, "a root that is not in the set");
}

#[test]
fn the_search_goes_deep_before_it_goes_across() {
    // P lists Q then S. Q lists R. R and S both have D. Depth first reaches R (inside Q's list) before S.
    let mut f = set();
    f.set_fallbacks(P, &[Q, S]);
    f.set_fallbacks(Q, &[R]);
    assert_eq!(f.resolve(P, 'D').map(|x| x.0), Some(R));
    assert_eq!(f.resolve(P, 'E').map(|x| x.0), Some(S), "only S has E");
    assert_eq!(f.fallbacks(P), &[Q, S]);
    assert_eq!(f.fallbacks(FontId(50)), &[] as &[FontId]);
}

#[test]
fn general_fallbacks_come_after_the_whole_chain_of_the_text_font() {
    let mut f = set();
    f.set_fallbacks(P, &[Q]);
    f.set_fallbacks(Q, &[R]);
    f.set_general_fallbacks(&[S, T]);
    assert_eq!(f.general_fallbacks(), &[S, T]);
    assert_eq!(f.resolve(P, 'D').map(|x| x.0), Some(R), "R is in P's own chain and S is general");
    assert_eq!(f.resolve(P, 'E').map(|x| x.0), Some(S));
    assert_eq!(f.resolve(P, 'F').map(|x| x.0), Some(T));
    assert_eq!(f.resolve(R, 'E').map(|x| x.0), Some(S), "the general list serves every font");
    assert_eq!(f.resolve(R, 'F').map(|x| x.0), Some(T));
}

#[test]
fn general_fallbacks_are_tried_in_the_order_given() {
    // R and S both have D; the first listed wins.
    let mut f = set();
    f.set_general_fallbacks(&[R, S]);
    assert_eq!(f.resolve(T, 'D').map(|x| x.0), Some(R));
    f.set_general_fallbacks(&[S, R]);
    assert_eq!(f.resolve(T, 'D').map(|x| x.0), Some(S));
    // The same for a font's own list.
    f.set_fallbacks(T, &[R, S]);
    f.set_general_fallbacks(&[]);
    assert_eq!(f.resolve(T, 'D').map(|x| x.0), Some(R));
    f.set_fallbacks(T, &[S, R]);
    assert_eq!(f.resolve(T, 'D').map(|x| x.0), Some(S));
}

#[test]
fn a_cycle_ends_and_a_font_is_tried_once() {
    let mut f = set();
    f.set_fallbacks(P, &[Q, P]);
    f.set_fallbacks(Q, &[P, Q]);
    assert_eq!(f.resolve(P, 'Z'), None);
    assert_eq!(f.resolve(Q, 'Z'), None);
    assert_eq!(f.resolve(Q, 'A').map(|x| x.0), Some(Q));
    f.set_general_fallbacks(&[P, Q, P]);
    assert_eq!(f.resolve(R, 'C').map(|x| x.0), Some(Q));
}

#[test]
fn ids_that_are_not_in_the_set_are_skipped_and_later_fonts_can_be_named_early() {
    let mut f = Fonts::new();
    let first = f.add(p());
    f.set_fallbacks(first, &[FontId(1), FontId(40), FontId(u32::MAX)]);
    assert_eq!(f.resolve(first, 'C'), None, "font 1 is not added yet");
    let second = f.add(q());
    assert_eq!(second, FontId(1));
    assert_eq!(f.resolve(first, 'C').map(|x| x.0), Some(second), "named before it was added");
    assert!(!f.set_fallbacks(FontId(9), &[first]), "a font that is not in the set takes no list");
    assert_eq!((f.len(), f.is_empty()), (2, false));
    assert!(Fonts::new().is_empty());
}

// ── Text over several fonts ───────────────────────────────────────────────────

#[test]
fn glyphs_say_which_font_they_are_in_and_each_scales_to_the_same_em() {
    let mut f = set();
    f.set_fallbacks(P, &[Q]);
    let size = 20.0f32;
    let l = layout_in(&f, &TextStyle::new(P, size), "ABC", f32::INFINITY).unwrap();
    let fonts: Vec<FontId> = l.glyphs.iter().map(|g| g.font).collect();
    assert_eq!(fonts, vec![P, P, Q]);
    let sp = size / 1000.0; // P: 1000 units to the em
    let sq = size / 2000.0; // Q: 2000
    // A then B inside P is kerned by minus 100: A is 500 units wide, B 400. C is Q's 1600 units at Q's scale.
    assert_eq!(l.glyphs[0].x_advance, 500.0 * sp);
    assert_eq!(l.glyphs[1].x_advance, 400.0 * sp);
    assert_eq!(l.glyphs[2].x_advance, 1600.0 * sq);
    assert_eq!(l.glyphs.iter().map(|g| g.glyph.0).collect::<Vec<_>>(), vec![1, 3, 3]);
    assert_eq!(l.glyphs.iter().map(|g| g.cluster).collect::<Vec<_>>(), vec![0, 1, 2]);
    assert_eq!(l.lines[0].width, 500.0 * sp + 400.0 * sp + 1600.0 * sq);
}

#[test]
fn kerning_applies_inside_a_font_and_never_across_a_change_of_font() {
    let size = 20.0f32;
    let sp = size / 1000.0;
    let sq = size / 2000.0;
    // U has only A; B falls to Q, which has the pair A, B (minus 400). The pair is not used: A is in U and B in Q.
    let mut f = set();
    f.set_fallbacks(U, &[Q]);
    let l = layout_in(&f, &TextStyle::new(U, size), "AB", f32::INFINITY).unwrap();
    assert_eq!((l.glyphs[0].font, l.glyphs[1].font), (U, Q));
    assert_eq!(l.glyphs[0].x_advance, 600.0 * sp, "no kerning against a glyph of another font");
    assert_eq!(l.glyphs[1].x_advance, 1200.0 * sq);
    // With Q as the text's font both are in Q and the pair applies.
    let l = layout_in(&f, &TextStyle::new(Q, size), "AB", f32::INFINITY).unwrap();
    assert_eq!(l.glyphs[0].x_advance, (1000.0 - 400.0) * sq);
}

#[test]
fn the_last_glyph_of_a_stretch_is_not_kerned_against_anything() {
    // V has the pair B then A (minus 250). Text "BC" puts B last in its stretch, with C in Q after it: B keeps its full advance. "BA"
    // is the pair inside one font and is kerned.
    let v = font(1000, 800, -200, 0, &[('A', 600), ('B', 500)], &[('B', 'A', -250)]);
    let mut f = Fonts::new();
    let vid = f.add(v);
    let qid = f.add(q());
    f.set_fallbacks(vid, &[qid]);
    let sp = 20.0f32 / 1000.0;
    let bc = layout_in(&f, &TextStyle::new(vid, 20.0), "BC", f32::INFINITY).unwrap();
    assert_eq!((bc.glyphs[0].font, bc.glyphs[1].font), (vid, qid));
    assert_eq!(bc.glyphs[0].x_advance, 500.0 * sp);
    let ba = layout_in(&f, &TextStyle::new(vid, 20.0), "BA", f32::INFINITY).unwrap();
    assert_eq!(ba.glyphs[0].x_advance, (500.0 - 250.0) * sp);
    // And the last glyph of a whole text, with no stretch after it.
    let b = layout_in(&f, &TextStyle::new(vid, 20.0), "B", f32::INFINITY).unwrap();
    assert_eq!(b.glyphs[0].x_advance, 500.0 * sp);
}

#[test]
fn the_line_box_is_the_text_fonts_alone_even_when_a_fallback_is_taller() {
    let mut f = set();
    f.set_fallbacks(P, &[Q]);
    let size = 20.0f32;
    let sp = size / 1000.0;
    let plain = layout_in(&f, &TextStyle::new(P, size), "AB", f32::INFINITY).unwrap();
    let mixed = layout_in(&f, &TextStyle::new(P, size), "ABC", f32::INFINITY).unwrap();
    assert_eq!(plain.ascent, 800.0 * sp);
    assert_eq!(plain.line_height, (800.0 + 200.0 + 100.0) * sp);
    assert_eq!((mixed.ascent, mixed.line_height, mixed.lines[0].baseline), (plain.ascent, plain.line_height, plain.lines[0].baseline));
    // Q's ascent at this em would be 19 against P's 16.
    assert!(1900.0 * (size / 2000.0) > mixed.ascent);
}

#[test]
fn a_character_no_font_has_is_the_text_fonts_missing_glyph() {
    let mut f = set();
    f.set_fallbacks(P, &[Q]);
    let l = layout_in(&f, &TextStyle::new(P, 20.0), "AZ", f32::INFINITY).unwrap();
    assert_eq!((l.glyphs[1].font, l.glyphs[1].glyph), (P, GlyphId(0)));
    assert_eq!(l.glyphs[1].x_advance, 500.0 * (20.0 / 1000.0), "P's notdef is half its em");
}

#[test]
fn control_characters_do_not_split_a_stretch() {
    let mut f = set();
    f.set_fallbacks(P, &[Q]);
    let a = layout_in(&f, &TextStyle::new(P, 20.0), "AB", f32::INFINITY).unwrap();
    let b = layout_in(&f, &TextStyle::new(P, 20.0), "A\tB", f32::INFINITY).unwrap();
    assert_eq!(a.glyphs.iter().map(|g| (g.glyph, g.font, g.x_advance)).collect::<Vec<_>>(), b.glyphs.iter().map(|g| (g.glyph, g.font, g.x_advance)).collect::<Vec<_>>());
    assert_eq!(b.glyphs[1].cluster, 2, "the cluster is still the byte offset in the text");
}

#[test]
fn words_wrap_at_spaces_across_fonts_and_a_hard_break_starts_a_line() {
    let mut f = set();
    f.set_fallbacks(P, &[Q]);
    let style = TextStyle::new(P, 20.0);
    let size = 20.0f32;
    // "AB CC AB": words of P, Q, P. Widths at this size: AB 9.0 + ... computed from the layout itself below.
    let one = layout_in(&f, &style, "AB CC AB", f32::INFINITY).unwrap();
    assert_eq!(one.lines.len(), 1);
    let (sp, sq) = (size / 1000.0, size / 2000.0);
    let ab = (500.0 + 400.0) * sp;
    let cc = 2.0 * 1600.0 * sq;
    let space = 300.0 * sp;
    assert_eq!(one.lines[0].width, ((ab + space) + cc + space) + ab);
    // A width of the first two words and the space fits "AB CC" and wraps the last word.
    let two = layout_in(&f, &style, "AB CC AB", ab + space + cc).unwrap();
    assert_eq!(two.lines.len(), 2);
    assert_eq!(two.height, 2.0 * two.line_height);
    // A width below the widest word is the widest word.
    let narrow = layout_in(&f, &style, "AB CC AB", 1.0).unwrap();
    assert_eq!(narrow.lines.len(), 3);
    // A hard break.
    let hard = layout_in(&f, &style, "AB\nCC", f32::INFINITY).unwrap();
    assert_eq!(hard.lines.len(), 2);
    assert_eq!(hard.glyphs[2].cluster, 3, "the byte after the newline");
}

#[test]
fn the_measure_follows_the_chain() {
    let mut f = set();
    f.set_fallbacks(P, &[Q]);
    let style = TextStyle::new(P, 20.0);
    let direct = layout_in(&f, &style, "ABC", f32::INFINITY).unwrap();
    assert_eq!(f.line_width("ABC", &style), direct.lines[0].width);
    assert_eq!(f.wrapped_height("ABC", &style, f32::INFINITY), direct.height);
    let (first, last) = f.baselines("ABC\nAB", &style, f32::INFINITY);
    assert_eq!((first, last), (direct.lines[0].baseline, direct.lines[0].baseline + direct.line_height));
    // The widest word of "AB CC" is CC, which is in Q.
    assert_eq!(f.min_content_width("AB CC", &style), 2.0 * 1600.0 * (20.0 / 2000.0));
    // Without the fallback C is P's missing glyph and the width is different.
    let mut bare = set();
    bare.set_fallbacks(P, &[]);
    assert_ne!(bare.line_width("ABC", &style), f.line_width("ABC", &style));
    // A longer text is never narrower, across fonts too.
    let mut prev = 0.0f32;
    for text in ["", "A", "AB", "ABC", "ABCA", "ABCAB", "ABCAB ", "ABCAB C"] {
        let w = f.line_width(text, &style);
        assert!(w >= prev, "{text:?}: {w} against {prev}");
        prev = w;
    }
}

#[test]
fn a_text_font_that_is_not_in_the_set_has_no_layout_and_the_old_estimate() {
    let f = set();
    assert!(layout_in(&f, &TextStyle::new(FontId(30), 20.0), "AB", f32::INFINITY).is_none());
    assert_eq!(f.line_width("abc", &TextStyle::new(FontId(30), 10.0)), 15.0);
}

// ── With no fallback it is the old layout, bit for bit ────────────────────────

#[test]
fn with_no_use_for_a_fallback_the_layout_is_the_single_font_layout_bit_for_bit() {
    let dejavu = Font::parse(DEJAVU.to_vec()).unwrap();
    let mut fonts = Fonts::new();
    let id = fonts.add(Font::parse(DEJAVU.to_vec()).unwrap());
    let other = fonts.add(q());
    fonts.set_fallbacks(id, &[other]);
    fonts.set_general_fallbacks(&[other]);
    let mut seed = 0x1234_5678_9ABC_DEF1u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // Characters DejaVu has, so that no fallback is ever needed, plus a hard break and a control character.
    let alphabet: Vec<char> = "AVWTLYo.,: iljfrt1é@\u{3b1}\u{436}\n\t".chars().collect();
    for _ in 0..600 {
        let n = (next() % 40) as usize;
        let text: String = (0..n).map(|_| alphabet[(next() % alphabet.len() as u64) as usize]).collect();
        let size = [8.0f32, 12.0, 16.5, 24.0][(next() % 4) as usize];
        let width = [f32::INFINITY, 40.0, 120.0, 300.0, 0.0, f32::NAN][(next() % 6) as usize];
        let style = TextStyle::new(id, size);
        assert_eq!(layout_in(&fonts, &style, &text, width).unwrap(), layout(&dejavu, &style, &text, width), "{text:?} at {size}, width {width}");
    }
}

#[test]
fn a_character_dejavu_lacks_is_drawn_from_the_fallback_and_the_rest_is_unchanged() {
    // U+4E00 is not in DejaVu Sans. A one-character font that has it is the fallback.
    let dejavu = Font::parse(DEJAVU.to_vec()).unwrap();
    assert_eq!(dejavu.map(0x4E00), None, "the premise");
    let cjk = font(1000, 800, -200, 0, &[('\u{4E00}', 1000)], &[]);
    let mut fonts = Fonts::new();
    let main = fonts.add(Font::parse(DEJAVU.to_vec()).unwrap());
    let extra = fonts.add(cjk);
    fonts.set_fallbacks(main, &[extra]);
    let style = TextStyle::new(main, 16.0);
    let l = layout_in(&fonts, &style, "ab\u{4E00}cd", f32::INFINITY).unwrap();
    assert_eq!(l.glyphs.iter().map(|g| g.font).collect::<Vec<_>>(), vec![main, main, extra, main, main]);
    // The Latin glyphs are what the single-font layout gives for the same letters, kerning inside each stretch.
    let ab = layout(&dejavu, &style, "ab", f32::INFINITY);
    assert_eq!(l.glyphs[0].x_advance, ab.glyphs[0].x_advance);
    let cd = layout(&dejavu, &style, "cd", f32::INFINITY);
    assert_eq!(l.glyphs[3].x_advance, cd.glyphs[0].x_advance);
    assert_eq!(l.glyphs[2].x_advance, 1000.0 * scale_for(fonts.get(extra).unwrap(), 16.0), "the fallback's own advance at the same em");
}

// ── Nothing a list holds can hang or panic ────────────────────────────────────

#[test]
fn random_fallback_graphs_end_and_only_name_fonts_that_have_the_character() {
    let mut seed = 0x0F1E_2D3C_4B5A_6978u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let texts = ["ABC", "AB CD", "DEF A", "ZZ", "A\nB", "", "CAB DEF"];
    for _ in 0..300 {
        let mut f = set();
        for font in 0..6u32 {
            let k = (next() % 5) as usize;
            let list: Vec<FontId> = (0..k).map(|_| FontId((next() % 9) as u32)).collect();
            f.set_fallbacks(FontId(font), &list);
        }
        let g = (next() % 4) as usize;
        let general: Vec<FontId> = (0..g).map(|_| FontId((next() % 9) as u32)).collect();
        f.set_general_fallbacks(&general);
        for root in 0..6u32 {
            for text in texts {
                for c in text.chars() {
                    if let Some((font, glyph)) = f.resolve(FontId(root), c) {
                        assert_eq!(f.get(font).and_then(|x| x.map(c as u32)), Some(glyph.0), "{c:?} in {font:?}");
                    }
                }
                let l = layout_in(&f, &TextStyle::new(FontId(root), 16.0), text, 30.0).unwrap();
                for glyph in &l.glyphs {
                    assert!(f.get(glyph.font).is_some(), "a glyph names a font that is in the set");
                }
            }
        }
    }
}

#[test]
fn the_glyphs_of_the_single_font_layout_name_the_style_font() {
    let font = p();
    let l = layout(&font, &TextStyle::new(FontId(7), 20.0), "AB", f32::INFINITY);
    assert!(l.glyphs.iter().all(|g| g.font == FontId(7)));
}
