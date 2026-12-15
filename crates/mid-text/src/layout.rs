// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "layout.rs"
// ============================================================================
//! Lines: hard breaks at U+000A and greedy wrapping at spaces, with the vertical metrics the measure and the renderer share.

use core::ops::Range;

use crate::font::Font;
use crate::measure::Fonts;
use crate::shape::{scale_for, shape_segment, shape_segment_chain, sum_advances};
use crate::types::{ShapedGlyph, TextStyle};

/// One line of a laid out text.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    /// The line's glyphs, as indices into [`Layout::glyphs`].
    pub glyphs: Range<usize>,
    /// The sum of the line's advances, left to right. A line that ends in a soft break holds no trailing spaces; a line that ends in a hard
    /// break or the end of the text holds all of its glyphs.
    pub width: f32,
    /// The distance from the top of the layout down to this line's baseline.
    pub baseline: f32,
}

/// A text broken into lines.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    /// The glyphs of all lines, in reading order.
    pub glyphs: Vec<ShapedGlyph>,
    /// The lines, top to bottom. There is at least one, even for the empty string.
    pub lines: Vec<Line>,
    /// The distance from the top of a line to its baseline.
    pub ascent: f32,
    /// The distance from one baseline to the next.
    pub line_height: f32,
    /// The height of all the lines.
    pub height: f32,
}

/// The vertical metrics of a font at a size, in pixels: the ascent, and the line height (ascent, descent and line gap added in font units
/// and scaled once).
pub(crate) fn vertical(font: &Font, scale: f32) -> (f32, f32) {
    let ascent = font.ascent() as f32 * scale;
    let units = font.ascent() as i32 - font.descent() as i32 + font.line_gap() as i32;
    (ascent, units.max(0) as f32 * scale)
}

/// Lays a text out in a width. Words are never split: a word wider than the width stands alone on its line and overflows. A width below
/// the widest word is treated as the widest word, which is what the measure's contract says and keeps a narrower box from wrapping a
/// short word differently from the minimum; a width that is NaN is treated as no limit.
pub fn layout(font: &Font, style: &TextStyle, text: &str, max_width: f32) -> Layout {
    let scale = scale_for(font, style.size);
    let (ascent, line_height) = vertical(font, scale);
    let mut base = 0u32;
    let mut hard_lines: Vec<(Vec<ShapedGlyph>, Vec<bool>)> = Vec::new();
    for hard in text.split('\n') {
        hard_lines.push(shape_segment(font, style.font, scale, hard, base));
        base += hard.len() as u32 + 1;
    }
    layout_lines(hard_lines, ascent, line_height, max_width)
}

/// Like [`layout`], but each character takes the first font of the chain of `style.font` that has it (see `Fonts::resolve`), so a text can
/// use several fonts; every glyph says which in `ShapedGlyph::font`. All fonts are scaled to the same em size, kerning applies inside a
/// stretch of one font and never across a change of font, and the line's ascent and height are those of `style.font` alone, so a fallback
/// font with larger metrics does not make a line jump. With no fallbacks the result is the one `layout` gives, bit for bit. `None` when
/// `style.font` is not in `fonts`.
pub fn layout_in(fonts: &Fonts, style: &TextStyle, text: &str, max_width: f32) -> Option<Layout> {
    let font = fonts.get(style.font)?;
    let (ascent, line_height) = vertical(font, scale_for(font, style.size));
    let mut base = 0u32;
    let mut hard_lines: Vec<(Vec<ShapedGlyph>, Vec<bool>)> = Vec::new();
    for hard in text.split('\n') {
        hard_lines.push(shape_segment_chain(fonts, style.font, style.size, hard, base));
        base += hard.len() as u32 + 1;
    }
    Some(layout_lines(hard_lines, ascent, line_height, max_width))
}

// The wrapping and the line boxes, from text already shaped at its hard breaks.
fn layout_lines(hard_lines: Vec<(Vec<ShapedGlyph>, Vec<bool>)>, ascent: f32, line_height: f32, max_width: f32) -> Layout {
    let widest = hard_lines.iter().fold(0.0f32, |w, (g, sp)| w.max(widest_word(g, sp)));
    let max_width = if max_width.is_nan() { f32::INFINITY } else { max_width.max(widest) };

    let mut glyphs: Vec<ShapedGlyph> = Vec::new();
    let mut lines: Vec<Line> = Vec::new();
    for (shaped, spaces) in &hard_lines {
        for (a, b) in wrap(shaped, spaces, max_width) {
            let start = glyphs.len();
            glyphs.extend_from_slice(&shaped[a..b]);
            let width = sum_advances(&glyphs[start..]);
            let k = lines.len() as f32;
            lines.push(Line { glyphs: start..glyphs.len(), width, baseline: ascent + k * line_height });
        }
    }
    let height = lines.len() as f32 * line_height;
    Layout { glyphs, lines, ascent, line_height, height }
}

/// The widest word of one shaped hard line, a word being a stretch of glyphs that are not spaces, summed left to right.
pub(crate) fn widest_word(glyphs: &[ShapedGlyph], spaces: &[bool]) -> f32 {
    let mut widest = 0.0f32;
    let mut i = 0;
    while i < glyphs.len() {
        if spaces[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < glyphs.len() && !spaces[i] {
            i += 1;
        }
        widest = widest.max(sum_advances(&glyphs[start..i]));
    }
    widest
}

/// The widest word of a text over the font chain of `style.font`, in the advances the glyphs are drawn with; `None` when the font is not in `fonts`.
pub(crate) fn min_content_width_in(fonts: &Fonts, style: &TextStyle, text: &str) -> Option<f32> {
    fonts.get(style.font)?;
    Some(text.split('\n').fold(0.0f32, |w, hard| {
        let (shaped, spaces) = shape_segment_chain(fonts, style.font, style.size, hard, 0);
        w.max(widest_word(&shaped, &spaces))
    }))
}

// How far a line may run over the width without breaking, so that f32 rounding does not decide. A host that adds padding to a measured
// width and later takes it off again gets back the width within an ulp or two, and a text that was measured to fit its own width must
// still fit it. An absolute part for small widths and one of a few epsilons of the width for large ones.
const WRAP_SLACK_ABS: f32 = 1.0 / 1024.0;
const WRAP_SLACK_REL: f32 = 4.0 * f32::EPSILON;

/// Greedy first-fit breaking of one hard line into `(start, end)` glyph ranges. Spaces between words stay on the line; the spaces at a soft
/// break are dropped; the spaces at the start of the hard line stay; a word that does not fit alone still takes a line to itself. A line
/// may be over `max_width` by rounding slack (a thousandth of a pixel and a few epsilons of the width) and not break.
pub(crate) fn wrap(glyphs: &[ShapedGlyph], spaces: &[bool], max_width: f32) -> Vec<(usize, usize)> {
    let limit = max_width + WRAP_SLACK_ABS + max_width.abs() * WRAP_SLACK_REL;
    let n = glyphs.len();
    let mut out = Vec::new();
    let adv = |a: usize, b: usize| -> f32 {
        let mut w = 0.0f32;
        for g in &glyphs[a..b] {
            w += g.x_advance;
        }
        w
    };
    let mut line_start = 0usize;
    let mut committed_end = 0usize;
    let mut has_word = false;
    let mut width = 0.0f32;
    let mut i = 0usize;
    while i < n {
        let sp_start = i;
        while i < n && spaces[i] {
            i += 1;
        }
        let sp_end = i;
        if i == n {
            break;
        }
        let w_start = i;
        while i < n && !spaces[i] {
            i += 1;
        }
        let pending = adv(sp_start, sp_end);
        let word = adv(w_start, i);
        if has_word && width + pending + word > limit {
            out.push((line_start, committed_end));
            line_start = w_start;
            width = word;
        } else {
            width += pending + word;
        }
        committed_end = i;
        has_word = true;
    }
    // The last line keeps whatever follows its last word, trailing spaces included.
    out.push((line_start, n));
    out
}
