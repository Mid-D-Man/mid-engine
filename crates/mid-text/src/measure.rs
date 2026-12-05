// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "measure.rs"
// ============================================================================
//! The four-method text measure of `docs/mid-ui-contracts.md`, section 3.4, over a set of fonts.

use crate::font::Font;
use crate::layout::{layout, min_content_width, vertical};
use crate::shape::scale_for;
use crate::types::{FontId, TextStyle};

/// How much room text takes. Every method is a pure function of its arguments: the same text, style and width give the same answer, on
/// every target, so a layout can be cached and repeated.
///
/// The rules of the contract hold for any implementation: every result is finite and not negative; a longer string is not narrower; a
/// wider box is not taller; the first baseline is not below the last, and the last is not below the height; `min_content_width` is not more
/// than `line_width`; and `line_width` of a text with no line break is exactly what the renderer's glyph advances add up to.
pub trait TextMeasure {
    /// The width of the widest line when only hard breaks (U+000A) apply.
    fn line_width(&self, text: &str, style: &TextStyle) -> f32;
    /// The height of the text wrapped to `max_width`. A width below `min_content_width` is treated as `min_content_width`.
    fn wrapped_height(&self, text: &str, style: &TextStyle, max_width: f32) -> f32;
    /// The distances from the top of the text down to its first and to its last baseline when wrapped to `max_width`.
    fn baselines(&self, text: &str, style: &TextStyle, max_width: f32) -> (f32, f32);
    /// The width of the widest unbreakable piece of the text.
    fn min_content_width(&self, text: &str, style: &TextStyle) -> f32;
}

/// A set of fonts, and the measure over them.
#[derive(Clone, Debug, Default)]
pub struct Fonts {
    fonts: Vec<Font>,
}

/// What a style that names a font not in the set measures as: half an em a character and 1.2 em a line, so a layout stays sane. It is not a
/// width a caller can rely on; it is the answer to a mistake.
const MISSING_ADVANCE_EM: f32 = 0.5;
const MISSING_LINE_EM: f32 = 1.2;

impl Fonts {
    /// An empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a font and returns its id.
    pub fn add(&mut self, font: Font) -> FontId {
        self.fonts.push(font);
        FontId(self.fonts.len() as u32 - 1)
    }

    /// A font by id.
    pub fn get(&self, id: FontId) -> Option<&Font> {
        self.fonts.get(id.0 as usize)
    }

    fn size_of(style: &TextStyle) -> f32 {
        if style.size.is_finite() && style.size > 0.0 {
            style.size
        } else {
            0.0
        }
    }

    fn missing_lines(text: &str) -> impl Iterator<Item = usize> + '_ {
        text.split('\n').map(|l| l.chars().filter(|c| !c.is_control()).count())
    }
}

impl TextMeasure for Fonts {
    fn line_width(&self, text: &str, style: &TextStyle) -> f32 {
        let Some(font) = self.get(style.font) else {
            let longest = Self::missing_lines(text).max().unwrap_or(0);
            return longest as f32 * MISSING_ADVANCE_EM * Self::size_of(style);
        };
        layout(font, style, text, f32::INFINITY).lines.iter().fold(0.0f32, |w, l| w.max(l.width))
    }

    fn wrapped_height(&self, text: &str, style: &TextStyle, max_width: f32) -> f32 {
        let Some(font) = self.get(style.font) else {
            return text.split('\n').count() as f32 * MISSING_LINE_EM * Self::size_of(style);
        };
        layout(font, style, text, max_width).height
    }

    fn baselines(&self, text: &str, style: &TextStyle, max_width: f32) -> (f32, f32) {
        let Some(font) = self.get(style.font) else {
            let h = MISSING_LINE_EM * Self::size_of(style);
            let n = text.split('\n').count() as f32;
            return (h, h * n);
        };
        let l = layout(font, style, text, max_width);
        (l.lines.first().map_or(0.0, |x| x.baseline), l.lines.last().map_or(0.0, |x| x.baseline))
    }

    fn min_content_width(&self, text: &str, style: &TextStyle) -> f32 {
        let Some(font) = self.get(style.font) else {
            let widest = text
                .split([' ', '\n'])
                .map(|w| w.chars().filter(|c| !c.is_control()).count())
                .max()
                .unwrap_or(0);
            return widest as f32 * MISSING_ADVANCE_EM * Self::size_of(style);
        };
        min_content_width(font, style, text)
    }
}

impl Fonts {
    /// The vertical metrics of a style: the ascent and the distance between baselines, in pixels. `None` when the font is not in the set.
    pub fn vertical_metrics(&self, style: &TextStyle) -> Option<(f32, f32)> {
        let font = self.get(style.font)?;
        Some(vertical(font, scale_for(font, style.size)))
    }
}
