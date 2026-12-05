// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "measure.rs"
// ============================================================================
//! The measure: exact answers on a monospace font whose every character is one pixel wide, and the contract's rules as properties over
//! DejaVu Sans with random text, sizes and widths.

mod synth;

use mid_text::{layout, shape_line, sum_advances, Font, FontId, Fonts, TextMeasure, TextStyle};
use synth::*;

const DEJAVU: &[u8] = include_bytes!("../../../apps/editor-android/assets/fonts/DejaVuSans.ttf");

/// A font where every character from 'a' to 'z', the space and every other character that is mapped has an advance of 100 units.
/// At size 10 (1000 units per em) that is one pixel a character; the ascent is 8 px and a line is 11 px.
fn mono() -> (Fonts, TextStyle) {
    let glyphs = vec![glyph(100, 0, Vec::new()), glyph(100, 0, Vec::new()), glyph(100, 0, simple_glyph(&[vec![(0, 0, true), (50, 0, true), (50, 50, true)]]))];
    let mut map = vec![(0x20u32, 1u16)];
    map.extend((b'a'..=b'z').map(|c| (c as u32, 2u16)));
    let mut fonts = Fonts::new();
    let id = fonts.add(Font::parse(Spec::new(glyphs, map).build()).unwrap());
    (fonts, TextStyle::new(id, 10.0))
}

fn dejavu() -> (Fonts, TextStyle) {
    let mut fonts = Fonts::new();
    let id = fonts.add(Font::parse(DEJAVU.to_vec()).unwrap());
    (fonts, TextStyle::new(id, 16.0))
}

fn lines_of(fonts: &Fonts, style: &TextStyle, text: &str, w: f32) -> Vec<String> {
    let font = fonts.get(style.font).unwrap();
    let l = layout(font, style, text, w);
    l.lines
        .iter()
        .map(|ln| l.glyphs[ln.glyphs.clone()].iter().map(|g| if g.glyph.0 == 1 { ' ' } else { 'x' }).collect())
        .collect()
}

#[test]
fn widths_and_heights_on_a_font_where_a_character_is_a_pixel() {
    let (f, s) = mono();
    assert_eq!(f.vertical_metrics(&s), Some((8.0, 11.0)));
    assert_eq!(f.line_width("", &s), 0.0);
    assert_eq!(f.line_width("abc", &s), 3.0);
    assert_eq!(f.line_width("ab\ncdef", &s), 4.0, "the widest hard line");
    assert_eq!(f.line_width("ab  ", &s), 4.0, "trailing spaces are drawn glyphs and count");
    assert_eq!(f.line_width("a\tb\r", &s), 2.0, "control characters have no glyph and no advance");
    assert_eq!(f.min_content_width("aaa bbbbb c", &s), 5.0);
    assert_eq!(f.min_content_width("", &s), 0.0);
    assert_eq!(f.min_content_width("   ", &s), 0.0);
    assert_eq!(f.wrapped_height("", &s, f32::INFINITY), 11.0, "an empty text is one line");
    assert_eq!(f.baselines("", &s, f32::INFINITY), (8.0, 8.0));
    assert_eq!(f.wrapped_height("a\n", &s, f32::INFINITY), 22.0, "a final line break starts an empty line");
    assert_eq!(f.baselines("a\nb\nc", &s, f32::INFINITY), (8.0, 8.0 + 22.0));
}

#[test]
fn wrapping_breaks_at_spaces_and_keeps_a_word_whole() {
    let (f, s) = mono();
    assert_eq!(lines_of(&f, &s, "aaa bbb ccc", 11.0), ["xxx xxx xxx"]);
    assert_eq!(lines_of(&f, &s, "aaa bbb ccc", 7.0), ["xxx xxx", "xxx"], "exactly as wide as the width fits");
    assert_eq!(lines_of(&f, &s, "aaa bbb ccc", 6.9), ["xxx", "xxx", "xxx"], "a hair narrower does not");
    assert_eq!(lines_of(&f, &s, "abcdefghij kl", 4.0), ["xxxxxxxxxx", "xx"], "a word wider than the width overflows alone");
    assert_eq!(f.wrapped_height("aaa bbb ccc", &s, 7.0), 22.0);
    assert_eq!(f.baselines("aaa bbb ccc", &s, 6.9), (8.0, 8.0 + 22.0));
}

#[test]
fn spaces_at_a_soft_break_are_dropped_and_the_others_stay() {
    let (f, s) = mono();
    assert_eq!(lines_of(&f, &s, "aa   bb", 4.0), ["xx", "xx"], "the spaces at the break are dropped");
    assert_eq!(lines_of(&f, &s, "  ab", 10.0), ["  xx"], "leading spaces stay");
    assert_eq!(lines_of(&f, &s, "  ab cd", 4.0), ["  xx", "xx"]);
    assert_eq!(lines_of(&f, &s, "ab  ", 10.0), ["xx  "], "trailing spaces at the end of the text stay and are drawn");
    assert_eq!(lines_of(&f, &s, "   ", 1.0), ["   "], "a line of nothing but spaces is one line");
    assert_eq!(lines_of(&f, &s, "ab\n  \ncd", 10.0), ["xx", "  ", "xx"], "hard breaks keep what is on either side");
}

#[test]
fn a_width_below_the_widest_word_is_the_widest_word() {
    let (f, s) = mono();
    // "aa bb cccccc": at 15 the short words would each take a line if the width were taken literally; at the widest word (6) they share.
    let at_min = f.wrapped_height("aa bb cccccc", &s, 6.0);
    for w in [0.0, 1.0, 5.9, f32::NEG_INFINITY, -4.0] {
        assert_eq!(f.wrapped_height("aa bb cccccc", &s, w), at_min, "width {w}");
        assert_eq!(f.baselines("aa bb cccccc", &s, w), f.baselines("aa bb cccccc", &s, 6.0), "width {w}");
    }
    assert_eq!(lines_of(&f, &s, "aa bb cccccc", 1.0), ["xx xx", "xxxxxx"]);
    assert_eq!(f.wrapped_height("aa bb cccccc", &s, f32::NAN), 11.0, "no number of pixels is no limit");
}

#[test]
fn a_style_for_a_font_that_is_not_there_is_measured_by_a_stated_estimate() {
    let (f, _) = mono();
    let ghost = TextStyle::new(FontId(9), 10.0);
    assert_eq!(f.line_width("abcd", &ghost), 20.0, "half an em a character");
    assert_eq!(f.wrapped_height("ab\ncd", &ghost, 100.0), 24.0, "1.2 em a line");
    assert_eq!(f.min_content_width("ab cde", &ghost), 15.0);
}

// ---- the contract's rules over a real font ---------------------------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Characters that mix words, spaces, line breaks, accents, kerned pairs, other scripts, characters the font lacks and controls.
const ALPHABET: &[char] = &[
    'a', 'e', 'i', 'o', 'u', 'T', 'o', 'V', 'A', 'W', 'y', 'l', 'm', 'w', '.', ',', '-', '0', '7', ' ', ' ', ' ', ' ', '\n', 'é', 'ü', 'ß', 'Å', 'λ', 'Ж',
    '日', '😀', '\t', '\r', '\u{7}', '\u{a0}',
];

fn random_text(rng: &mut Rng, max: usize) -> String {
    (0..rng.below(max + 1)).map(|_| ALPHABET[rng.below(ALPHABET.len())]).collect()
}

const SIZES: &[f32] = &[0.0, -3.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.01, 9.0, 13.5, 16.0, 48.0, 1000.0];
const WIDTHS: &[f32] = &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -5.0, 0.0, 1.0, 37.5, 120.0, 400.0, 1.0e9];

#[test]
fn every_result_is_finite_and_not_negative_for_any_size_and_width() {
    let (f, s) = dejavu();
    let mut rng = Rng(0xA11C_E0FF_1CE5_0001);
    for _ in 0..600 {
        let text = random_text(&mut rng, 60);
        for &size in SIZES {
            let st = TextStyle::new(s.font, size);
            let ok = |v: f32, what: &str| assert!(v.is_finite() && v >= 0.0, "{what} = {v} for size {size}, text {text:?}");
            ok(f.line_width(&text, &st), "line_width");
            ok(f.min_content_width(&text, &st), "min_content_width");
            for &w in WIDTHS {
                ok(f.wrapped_height(&text, &st, w), "wrapped_height");
                let (a, b) = f.baselines(&text, &st, w);
                ok(a, "first baseline");
                ok(b, "last baseline");
            }
        }
    }
}

#[test]
fn a_longer_string_is_never_narrower() {
    let (f, s) = dejavu();
    let mut rng = Rng(0x104E_3E57_2026_0001);
    for _ in 0..4000 {
        let mut text = random_text(&mut rng, 30);
        text.retain(|c| c != '\n');
        let c = ALPHABET[rng.below(ALPHABET.len())];
        if c == '\n' {
            continue;
        }
        let longer = format!("{text}{c}");
        assert!(f.line_width(&longer, &s) >= f.line_width(&text, &s), "{text:?} + {c:?}");
    }
}

#[test]
fn a_wider_box_is_never_taller_and_the_baselines_are_in_order() {
    let (f, s) = dejavu();
    let mut rng = Rng(0x0B00_B1E5_2026_0001);
    let widths = [0.0f32, 10.0, 25.0, 40.0, 60.0, 80.0, 110.0, 150.0, 220.0, 400.0, 5000.0];
    for _ in 0..800 {
        let text = random_text(&mut rng, 80);
        let mut last = f32::INFINITY;
        for &w in &widths {
            let h = f.wrapped_height(&text, &s, w);
            assert!(h <= last, "{text:?}: {h} at width {w} after {last}");
            last = h;
            let (first, last_baseline) = f.baselines(&text, &s, w);
            assert!(first <= last_baseline && last_baseline <= h, "{text:?} at {w}: baselines {first}, {last_baseline}, height {h}");
        }
        assert!(f.min_content_width(&text, &s) <= f.line_width(&text, &s), "{text:?}");
    }
}

#[test]
fn a_single_line_is_exactly_the_sum_of_the_advances_that_are_drawn() {
    let (f, s) = dejavu();
    let font = f.get(s.font).unwrap();
    let mut rng = Rng(0x0ADF_ACE5_2026_0001);
    for round in 0..3000 {
        let mut text = random_text(&mut rng, 50);
        text.retain(|c| c != '\n');
        let size = [9.0f32, 12.0, 13.37, 16.0, 24.0, 47.5][round % 6];
        let st = TextStyle::new(s.font, size);
        let (run, glyphs) = shape_line(font, &st, &text);
        let drawn = sum_advances(&glyphs);
        assert_eq!(f.line_width(&text, &st).to_bits(), drawn.to_bits(), "{text:?} at {size}");
        assert_eq!(run.width.to_bits(), drawn.to_bits());
        let lay = layout(font, &st, &text, f32::INFINITY);
        assert_eq!(lay.lines.len(), 1);
        assert_eq!(lay.lines[0].width.to_bits(), drawn.to_bits(), "the layout's line is the same sum");
        assert_eq!(lay.glyphs, glyphs, "the layout draws the glyphs the shaper made");
    }
}

#[test]
fn measuring_twice_gives_the_same_bits_and_clusters_point_into_the_text() {
    let (f, s) = dejavu();
    let font = f.get(s.font).unwrap();
    let mut rng = Rng(0xC1_u64 << 40 | 0xE5);
    for _ in 0..300 {
        let text = random_text(&mut rng, 70);
        assert_eq!(f.wrapped_height(&text, &s, 90.0).to_bits(), f.wrapped_height(&text, &s, 90.0).to_bits());
        let l = layout(font, &s, &text, 90.0);
        for g in &l.glyphs {
            assert!((g.cluster as usize) < text.len().max(1) && text.is_char_boundary(g.cluster as usize), "{text:?}: cluster {}", g.cluster);
        }
    }
}

#[test]
fn real_text_has_the_widths_the_font_gives_it() {
    let (f, s) = dejavu();
    // Hand check with the font's own numbers: "AV" at 2048 px/em is the advances of A and V in font units plus the kern of the pair.
    let font = f.get(s.font).unwrap();
    let st = TextStyle::new(s.font, 2048.0);
    let (a, v) = (font.glyph_id('A'), font.glyph_id('V'));
    let want = font.advance_units(a) as i32 + font.kern_units(a, v) as i32 + font.advance_units(v) as i32;
    assert!(font.kern_units(a, v) < 0, "the pair is kerned");
    assert_eq!(f.line_width("AV", &st), want as f32);
}
