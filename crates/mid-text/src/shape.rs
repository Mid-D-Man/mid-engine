// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "shape.rs"
// ============================================================================
//! Tier T1 shaping: Latin text to glyphs, one glyph per character, with pair kerning from the font's `kern` table.
//!
//! This is the one place advances are decided. The measure and the renderer both take them from here (contract rule 6), so a line's
//! measured width is exactly the sum of the advances of the glyphs that get drawn.

use crate::font::Font;
use crate::measure::Fonts;
use crate::types::{Direction, FontId, GlyphId, Run, Script, ShapedGlyph, ShapedRun, TextStyle};

/// Whether a character is left out of shaping: a control character has no glyph and no advance. A tab is one of them in tier T1.
pub fn is_ignored(c: char) -> bool {
    c.is_control()
}

/// Pixels per font unit for an em size. A size that is not finite or not positive gives 0, so every width is 0.
pub fn scale_for(font: &Font, size: f32) -> f32 {
    if size.is_finite() && size > 0.0 {
        size / font.units_per_em() as f32
    } else {
        0.0
    }
}

/// The advance of a glyph followed by another one, in pixels: the glyph's advance plus the kerning of the pair (limited as below), in font
/// units added as integers and scaled once, so the result is the same on every target. Never negative.
pub fn advance_px(font: &Font, scale: f32, glyph: GlyphId, next: Option<GlyphId>) -> f32 {
    let mut units = font.advance_units(glyph) as i32;
    if let Some(n) = next {
        // Kerning may pull the next glyph closer, never by more than its own advance: appending a character then never makes a line
        // narrower, which the measure's contract promises. No pair of the bundled font reaches the limit.
        units += (font.kern_units(glyph, n) as i32).max(-(font.advance_units(n) as i32));
    }
    units.max(0) as f32 * scale
}

/// Shapes one stretch of text that holds no line break. `base` is the byte offset of `text` in the whole string, added to every cluster.
/// Also returns, per glyph, whether the character was a space (U+0020), which the line breaker needs.
// One character of a segment on its way to a glyph: the glyph, its byte offset in the text, whether it is a space.
type Item = (GlyphId, u32, bool);

// Appends the glyphs of a stretch of one font. Pair kerning applies inside the stretch only: the last glyph has no next glyph.
fn push_stretch(font: &Font, id: FontId, scale: f32, items: &[Item], glyphs: &mut Vec<ShapedGlyph>, spaces: &mut Vec<bool>) {
    for (k, &(g, cluster, space)) in items.iter().enumerate() {
        let next = items.get(k + 1).map(|n| n.0);
        glyphs.push(ShapedGlyph { glyph: g, font: id, cluster, x_advance: advance_px(font, scale, g, next), y_advance: 0.0, x_offset: 0.0, y_offset: 0.0 });
        spaces.push(space);
    }
}

pub(crate) fn shape_segment(font: &Font, id: FontId, scale: f32, text: &str, base: u32) -> (Vec<ShapedGlyph>, Vec<bool>) {
    let mut items: Vec<Item> = Vec::with_capacity(text.len());
    for (i, c) in text.char_indices() {
        if is_ignored(c) {
            continue;
        }
        items.push((font.glyph_id(c), base + i as u32, c == ' '));
    }
    let mut glyphs = Vec::with_capacity(items.len());
    let mut spaces = Vec::with_capacity(items.len());
    push_stretch(font, id, scale, &items, &mut glyphs, &mut spaces);
    (glyphs, spaces)
}

/// Like `shape_segment`, but each character takes the first font of the chain of `root` that has it (`Fonts::resolve`); a character no
/// font has takes the root font's missing glyph. Neighbors that resolve to one font form a stretch, shaped in that font at the same em
/// size, so kerning applies inside a stretch and never across a change of font. The root font must be in `fonts`.
pub(crate) fn shape_segment_chain(fonts: &Fonts, root: FontId, size: f32, text: &str, base: u32) -> (Vec<ShapedGlyph>, Vec<bool>) {
    let mut glyphs = Vec::with_capacity(text.len());
    let mut spaces = Vec::with_capacity(text.len());
    let mut stretch: Vec<Item> = Vec::new();
    let mut current = root;
    let flush = |current: FontId, stretch: &mut Vec<Item>, glyphs: &mut Vec<ShapedGlyph>, spaces: &mut Vec<bool>| {
        if let Some(font) = fonts.get(current) {
            push_stretch(font, current, scale_for(font, size), stretch, glyphs, spaces);
        }
        stretch.clear();
    };
    for (i, c) in text.char_indices() {
        if is_ignored(c) {
            continue;
        }
        let (id, glyph) = fonts.resolve(root, c).unwrap_or((root, GlyphId(0)));
        if id != current {
            flush(current, &mut stretch, &mut glyphs, &mut spaces);
            current = id;
        }
        stretch.push((glyph, base + i as u32, c == ' '));
    }
    flush(current, &mut stretch, &mut glyphs, &mut spaces);
    (glyphs, spaces)
}

/// Sums advances left to right, the one way widths are accumulated everywhere.
pub fn sum_advances(glyphs: &[ShapedGlyph]) -> f32 {
    let mut w = 0.0f32;
    for g in glyphs {
        w += g.x_advance;
    }
    w
}

/// Shapes a line of text in one font: the whole string is one run, Latin, left to right. Control characters, line breaks included, are
/// left out; split a text at its line breaks first.
pub fn shape_line(font: &Font, style: &TextStyle, text: &str) -> (ShapedRun, Vec<ShapedGlyph>) {
    let (glyphs, _) = shape_segment(font, style.font, scale_for(font, style.size), text, 0);
    let run = Run {
        start: 0,
        end: text.len() as u32,
        script: Script::LATN,
        direction: Direction::Ltr,
        level: 0,
        font: style.font,
    };
    let width = sum_advances(&glyphs);
    (ShapedRun { run, glyphs: 0..glyphs.len(), width }, glyphs)
}

