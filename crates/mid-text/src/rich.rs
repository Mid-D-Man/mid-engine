// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "rich.rs"
// ============================================================================
//! The layout of a rich text: spans of different fonts and sizes shaped, broken into lines and stacked, with the line boxes they make.
//!
//! Each span is shaped on its own at its own em size (over the font chain of its font, as `layout_in` does), so kerning never applies
//! across the edge of two spans, as it never applies across a change of font. The glyphs of a hard line, from every span on it, are then
//! broken at spaces by the same rule as a plain text, so a word may run through several spans. A line box is as high as its spans make it:
//! its ascent is the largest ascent of the spans that have a glyph on it, and the space below the baseline is the largest of their line
//! heights less their ascents.

use core::ops::Range;

use crate::layout::{vertical, widest_word, wrap};
use crate::measure::Fonts;
use crate::shape::{scale_for, shape_segment_chain, sum_advances};
use crate::styles::Span;
use crate::types::ShapedGlyph;

/// One line of a laid out rich text.
#[derive(Clone, Debug, PartialEq)]
pub struct SpanLine {
    /// The line's glyphs, as indices into [`RichLayout::glyphs`].
    pub glyphs: Range<usize>,
    /// The sum of the line's advances, left to right. A line that ends in a soft break holds no trailing spaces.
    pub width: f32,
    /// The distance from the top of the layout down to the top of this line's box.
    pub top: f32,
    /// The distance from the top of the layout down to this line's baseline.
    pub baseline: f32,
    /// The height of the line's box.
    pub height: f32,
}

/// A rich text broken into lines.
#[derive(Clone, Debug, PartialEq)]
pub struct RichLayout {
    /// The glyphs of all lines, in reading order.
    pub glyphs: Vec<ShapedGlyph>,
    /// For each glyph, the index of the span it came from.
    pub owners: Vec<u32>,
    /// The lines, top to bottom. There is at least one, even for no text.
    pub lines: Vec<SpanLine>,
    /// The height of all the lines.
    pub height: f32,
}

impl RichLayout {
    /// The width of the widest line.
    pub fn width(&self) -> f32 {
        self.lines.iter().fold(0.0f32, |w, l| w.max(l.width))
    }
}

// The line box of a span's own text style: the ascent, and the space below the baseline.
fn metrics(fonts: &Fonts, span: &Span) -> (f32, f32) {
    match fonts.get(span.style.font) {
        Some(font) => {
            let (ascent, line_height) = vertical(font, scale_for(font, span.style.size));
            (ascent, line_height - ascent)
        }
        None => (0.0, 0.0),
    }
}

// One hard line, shaped, with the span of every glyph and the span that its line break sits in.
struct Hard {
    glyphs: Vec<ShapedGlyph>,
    spaces: Vec<bool>,
    owners: Vec<u32>,
    break_owner: u32,
}

/// Lays spans out in a width. Words are never split, and a word wider than the width stands alone on its line and overflows, as in
/// [`crate::layout`]; a width below the widest word is treated as the widest word, and a NaN width as no limit. A line feed in a span
/// is a hard break. A line with no glyph on it (an empty line) takes its box from the span that holds its line break, or from the last
/// span at the end of the text. `None` when a span's font is not in `fonts`. With no spans the layout is one line of no height.
pub fn layout_spans(fonts: &Fonts, spans: &[Span], max_width: f32) -> Option<RichLayout> {
    for s in spans {
        fonts.get(s.style.font)?;
    }
    let last = spans.len().saturating_sub(1) as u32;
    let mut hards: Vec<Hard> = Vec::new();
    let mut cur = Hard { glyphs: Vec::new(), spaces: Vec::new(), owners: Vec::new(), break_owner: last };
    let mut offset = 0u32;
    for (i, span) in spans.iter().enumerate() {
        let mut base = offset;
        let mut pieces = span.text.split('\n').peekable();
        while let Some(piece) = pieces.next() {
            let (glyphs, spaces) = shape_segment_chain(fonts, span.style.font, span.style.size, piece, base);
            cur.owners.resize(cur.owners.len() + glyphs.len(), i as u32);
            cur.glyphs.extend(glyphs);
            cur.spaces.extend(spaces);
            base += piece.len() as u32;
            if pieces.peek().is_some() {
                base += 1;
                cur.break_owner = i as u32;
                let done = std::mem::replace(&mut cur, Hard { glyphs: Vec::new(), spaces: Vec::new(), owners: Vec::new(), break_owner: last });
                hards.push(done);
            }
        }
        offset += span.text.len() as u32;
    }
    hards.push(cur);

    let widest = hards.iter().fold(0.0f32, |w, h| w.max(widest_word(&h.glyphs, &h.spaces)));
    let max_width = if max_width.is_nan() { f32::INFINITY } else { max_width.max(widest) };

    let mut out = RichLayout { glyphs: Vec::new(), owners: Vec::new(), lines: Vec::new(), height: 0.0 };
    let mut top = 0.0f32;
    for h in &hards {
        for (a, b) in wrap(&h.glyphs, &h.spaces, max_width) {
            let start = out.glyphs.len();
            out.glyphs.extend_from_slice(&h.glyphs[a..b]);
            out.owners.extend_from_slice(&h.owners[a..b]);
            let (mut ascent, mut below) = (0.0f32, 0.0f32);
            if a == b {
                if let Some(s) = spans.get(h.break_owner as usize) {
                    (ascent, below) = metrics(fonts, s);
                }
            } else {
                let mut seen: Vec<u32> = Vec::new();
                for &o in &h.owners[a..b] {
                    if !seen.contains(&o) {
                        seen.push(o);
                        let (asc, bel) = metrics(fonts, &spans[o as usize]);
                        ascent = ascent.max(asc);
                        below = below.max(bel);
                    }
                }
            }
            let height = ascent + below;
            let width = sum_advances(&out.glyphs[start..]);
            out.lines.push(SpanLine { glyphs: start..out.glyphs.len(), width, top, baseline: top + ascent, height });
            top += height;
        }
    }
    out.height = top;
    Some(out)
}
