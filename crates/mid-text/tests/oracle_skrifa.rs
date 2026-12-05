// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "font.rs"
// ============================================================================
//! The font reader against Skrifa, which reads the same bytes: the character map for every code point, the advance of every glyph, the
//! vertical metrics and the outline of every glyph.

use mid_text::{Font, GlyphId, PathCmd};
use skrifa::instance::{LocationRef, Size};
use skrifa::outline::{DrawSettings, OutlinePen};
use skrifa::{FontRef, MetadataProvider};

const DEJAVU: &[u8] = include_bytes!("../../../apps/editor-android/assets/fonts/DejaVuSans.ttf");

fn ours() -> Font {
    Font::parse(DEJAVU.to_vec()).expect("DejaVu parses")
}

struct Pen(Vec<PathCmd>);

impl OutlinePen for Pen {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.push(PathCmd::Move(x, y));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.0.push(PathCmd::Line(x, y));
    }
    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        self.0.push(PathCmd::Quad(cx0, cy0, x, y));
    }
    fn curve_to(&mut self, _: f32, _: f32, _: f32, _: f32, _: f32, _: f32) {
        panic!("a TrueType glyph has no cubic curve");
    }
    fn close(&mut self) {
        self.0.push(PathCmd::Close);
    }
}

#[test]
fn the_font_reads_the_numbers_skrifa_reads() {
    let (f, s) = (ours(), FontRef::new(DEJAVU).unwrap());
    assert_eq!(f.units_per_em(), 2048);
    assert_eq!(f.num_glyphs(), 6253);
    let m = s.metrics(Size::unscaled(), LocationRef::default());
    assert_eq!(m.units_per_em, f.units_per_em());
    assert_eq!(m.ascent, f.ascent() as f32, "ascent");
    assert_eq!(m.descent, f.descent() as f32, "descent");
    assert_eq!(m.leading, f.line_gap() as f32, "line gap");
}

#[test]
fn the_character_map_agrees_for_every_code_point() {
    let (f, s) = (ours(), FontRef::new(DEJAVU).unwrap());
    let cm = s.charmap();
    let mut mapped = 0u32;
    for c in 0..=0x10FFFFu32 {
        let want = char::from_u32(c).and_then(|ch| cm.map(ch)).map(|g| g.to_u32());
        let want = want.filter(|&g| g != 0);
        assert_eq!(f.map(c), want, "U+{c:04X}");
        if want.is_some() {
            mapped += 1;
        }
    }
    assert!(mapped > 5000, "{mapped} code points are mapped: the whole map was compared, not an empty one");
}

#[test]
fn every_advance_agrees() {
    let (f, s) = (ours(), FontRef::new(DEJAVU).unwrap());
    let gm = s.glyph_metrics(Size::unscaled(), LocationRef::default());
    for g in 0..f.num_glyphs() {
        let want = gm.advance_width(skrifa::GlyphId::new(g)).expect("advance");
        assert_eq!(f.advance_units(GlyphId(g)) as f32, want, "glyph {g}");
    }
}

#[test]
fn every_outline_agrees_command_for_command() {
    let (f, s) = (ours(), FontRef::new(DEJAVU).unwrap());
    let outlines = s.outline_glyphs();
    let (mut compared, mut empty, mut differ) = (0u32, 0u32, Vec::new());
    for g in 0..f.num_glyphs() {
        let mut want = Pen(Vec::new());
        if let Some(o) = outlines.get(skrifa::GlyphId::new(g)) {
            o.draw(DrawSettings::unhinted(Size::unscaled(), LocationRef::default()), &mut want).expect("skrifa draws");
        }
        let mut got: Vec<PathCmd> = Vec::new();
        assert!(f.outline(GlyphId(g), &mut got), "glyph {g} is read");
        if want.0.is_empty() && got.is_empty() {
            empty += 1;
            continue;
        }
        compared += 1;
        if got != want.0 {
            differ.push(g);
        }
    }
    assert!(compared > 5500 && empty > 10, "{compared} outlines and {empty} empty ones compared");
    assert!(differ.is_empty(), "{} of {compared} outlines differ, the first few: {:?}", differ.len(), &differ[..differ.len().min(8)]);
}
