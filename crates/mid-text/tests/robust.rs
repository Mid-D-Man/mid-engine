// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "font.rs"
// ============================================================================
//! A damaged or hostile font file must never panic or hang the reader: bytes of a real font are flipped, cut and replaced, and whatever
//! still parses is asked everything the rest of the crate asks.

use std::panic::{catch_unwind, AssertUnwindSafe};

use mid_text::{layout, shape_line, Font, Fonts, GlyphId, TextMeasure, TextStyle};

const DEJAVU: &[u8] = include_bytes!("../../../apps/editor-android/assets/fonts/DejaVuSans.ttf");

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

/// The byte ranges of the tables the reader uses, from the real directory, so the damage lands where the code reads.
fn table_ranges() -> Vec<(usize, usize)> {
    let n = u16::from_be_bytes([DEJAVU[4], DEJAVU[5]]) as usize;
    let mut v = vec![(0usize, 12 + 16 * n)];
    for i in 0..n {
        let r = 12 + 16 * i;
        let tag = &DEJAVU[r..r + 4];
        if [&b"head"[..], b"hhea", b"maxp", b"hmtx", b"loca", b"cmap", b"kern", b"glyf"].contains(&tag) {
            let off = u32::from_be_bytes(DEJAVU[r + 8..r + 12].try_into().unwrap()) as usize;
            let len = u32::from_be_bytes(DEJAVU[r + 12..r + 16].try_into().unwrap()) as usize;
            v.push((off, len));
        }
    }
    v
}

/// Everything the rest of the crate does with a font that parsed.
fn exercise(font: Font, rng: &mut Rng) {
    for _ in 0..200 {
        let c = char::from_u32((rng.next() % 0x11_0000) as u32).unwrap_or('a');
        let g = font.glyph_id(c);
        let _ = font.advance_units(g);
        let _ = font.kern_units(g, font.glyph_id('A'));
    }
    let n = font.num_glyphs();
    for i in 0..150u32 {
        let g = if i < 100 { (rng.next() as u32) % (n + 50) } else { i };
        let mut sink: Vec<mid_text::PathCmd> = Vec::new();
        let _ = font.outline(GlyphId(g), &mut sink);
    }
    let mut fonts = Fonts::new();
    let id = fonts.add(font);
    let style = TextStyle::new(id, 16.0);
    let text = "Hello, World. AVATAR To é日 \n wrapped text goes here";
    let _ = fonts.line_width(text, &style);
    let _ = fonts.wrapped_height(text, &style, 60.0);
    let _ = fonts.baselines(text, &style, 60.0);
    let _ = fonts.min_content_width(text, &style);
    if let Some(f) = fonts.get(id) {
        let _ = shape_line(f, &style, text);
        let _ = layout(f, &style, text, 40.0);
    }
}

#[test]
fn flipped_bytes_in_the_tables_the_reader_uses_never_panic() {
    let ranges = table_ranges();
    let mut rng = Rng(0x0DAA_A6ED_F017_0001);
    let (mut parsed, mut refused) = (0u32, 0u32);
    for round in 0..1500 {
        let mut data = DEJAVU.to_vec();
        for _ in 0..1 + rng.below(12) {
            let (off, len) = ranges[rng.below(ranges.len())];
            let at = off + rng.below(len.max(1));
            if at < data.len() {
                data[at] = match rng.below(4) {
                    0 => 0x00,
                    1 => 0xFF,
                    2 => data[at] ^ (1 << rng.below(8)),
                    _ => rng.next() as u8,
                };
            }
        }
        let r = catch_unwind(AssertUnwindSafe(|| match Font::parse(data) {
            Ok(font) => {
                exercise(font, &mut Rng(round as u64 + 1));
                true
            }
            Err(_) => false,
        }));
        match r {
            Ok(true) => parsed += 1,
            Ok(false) => refused += 1,
            Err(_) => panic!("round {round}: the reader panicked on a damaged font"),
        }
    }
    assert!(parsed > 300 && refused > 50, "{parsed} still parsed and {refused} were refused: the damage reached both outcomes");
}

#[test]
fn a_font_cut_short_anywhere_is_read_or_refused() {
    let mut rng = Rng(0x0007_1215_C075_0001);
    let mut lens: Vec<usize> = (0..400).collect();
    lens.extend((0..300).map(|_| rng.below(DEJAVU.len())));
    for len in lens {
        let r = catch_unwind(AssertUnwindSafe(|| {
            if let Ok(font) = Font::parse(DEJAVU[..len].to_vec()) {
                exercise(font, &mut Rng(len as u64 + 1));
            }
        }));
        assert!(r.is_ok(), "a font cut at {len} bytes panicked");
    }
}

#[test]
fn random_bytes_behind_a_valid_header_never_panic() {
    let mut rng = Rng(0x0006_A4BA_6E00_0001);
    for round in 0..300 {
        let mut data = DEJAVU[..12 + 16 * 19].to_vec(); // the real directory
        data.extend((0..2000 + rng.below(4000)).map(|_| rng.next() as u8));
        let r = catch_unwind(AssertUnwindSafe(|| {
            if let Ok(font) = Font::parse(data) {
                exercise(font, &mut Rng(round as u64 + 1));
            }
        }));
        assert!(r.is_ok(), "round {round}");
    }
}
