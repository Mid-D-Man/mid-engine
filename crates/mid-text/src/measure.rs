// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "measure.rs"
// ============================================================================
//! The four-method text measure of `docs/mid-ui-contracts.md`, section 3.4, over a set of fonts.

use crate::font::Font;
use crate::layout::{layout_in, min_content_width_in, vertical};
use crate::shape::scale_for;
use crate::types::{FontId, GlyphId, TextStyle};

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

/// A set of fonts, the fallback lists that say which font to try when a character is missing from another, and the measure over them.
///
/// A font's fallback list and the general fallback list work as in TextMesh Pro's font assets and settings: when a character is not in a
/// text's font, the font's own fallbacks are tried in order, each with its own fallbacks first (depth first), then the general list in the
/// same way; each font is tried once. See [`Fonts::resolve`].
#[derive(Clone, Debug, Default)]
pub struct Fonts {
    fonts: Vec<Font>,
    fallbacks: Vec<Vec<FontId>>,
    general: Vec<FontId>,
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

    /// Adds a font, with no fallbacks, and returns its id.
    pub fn add(&mut self, font: Font) -> FontId {
        self.fonts.push(font);
        self.fallbacks.push(Vec::new());
        FontId(self.fonts.len() as u32 - 1)
    }

    /// How many fonts the set holds.
    pub fn len(&self) -> usize {
        self.fonts.len()
    }

    /// True when the set holds no font.
    pub fn is_empty(&self) -> bool {
        self.fonts.is_empty()
    }

    /// Sets the fonts to try, in order, when a character is not in `font`. Returns `false` and changes nothing when `font` is not in the set.
    /// The list may name fonts not added yet, itself, or a font that lists this one: the search tries each font once and ends. An id that is
    /// never added is skipped.
    pub fn set_fallbacks(&mut self, font: FontId, list: &[FontId]) -> bool {
        match self.fallbacks.get_mut(font.0 as usize) {
            Some(slot) => {
                slot.clear();
                slot.extend_from_slice(list);
                true
            }
            None => false,
        }
    }

    /// The fallbacks of a font, empty for a font that is not in the set.
    pub fn fallbacks(&self, font: FontId) -> &[FontId] {
        self.fallbacks.get(font.0 as usize).map_or(&[], |v| v.as_slice())
    }

    /// Sets the general fallbacks: fonts tried, after the text's font and its own fallbacks, for any character still missing.
    pub fn set_general_fallbacks(&mut self, list: &[FontId]) {
        self.general.clear();
        self.general.extend_from_slice(list);
    }

    /// The general fallbacks.
    pub fn general_fallbacks(&self) -> &[FontId] {
        &self.general
    }

    /// The font that draws `c` for text in `root`, and the character's glyph in it: the first font that has a glyph for it in this order:
    /// `root`; `root`'s fallbacks, each followed by its own fallbacks before the next (depth first); then each general fallback the same
    /// way. A font is tried once, however many lists name it, which is also what ends a cycle. `None` when no font in the chain has the
    /// character, or when `root` is not in the set.
    pub fn resolve(&self, root: FontId, c: char) -> Option<(FontId, GlyphId)> {
        self.get(root)?;
        let n = self.fonts.len();
        let mut tried = vec![false; n];
        // A stack of fonts still to try. The next font to try is on top, so the lists are pushed last first.
        let mut stack: Vec<FontId> = Vec::new();
        stack.extend(self.general.iter().rev().copied());
        stack.push(root);
        while let Some(id) = stack.pop() {
            let i = id.0 as usize;
            if i >= n || tried[i] {
                continue;
            }
            tried[i] = true;
            if let Some(g) = self.fonts[i].map(c as u32) {
                return Some((id, GlyphId(g)));
            }
            stack.extend(self.fallbacks[i].iter().rev().copied());
        }
        None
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
        let Some(l) = layout_in(self, style, text, f32::INFINITY) else {
            let longest = Self::missing_lines(text).max().unwrap_or(0);
            return longest as f32 * MISSING_ADVANCE_EM * Self::size_of(style);
        };
        l.lines.iter().fold(0.0f32, |w, l| w.max(l.width))
    }

    fn wrapped_height(&self, text: &str, style: &TextStyle, max_width: f32) -> f32 {
        let Some(l) = layout_in(self, style, text, max_width) else {
            return text.split('\n').count() as f32 * MISSING_LINE_EM * Self::size_of(style);
        };
        l.height
    }

    fn baselines(&self, text: &str, style: &TextStyle, max_width: f32) -> (f32, f32) {
        let Some(l) = layout_in(self, style, text, max_width) else {
            let h = MISSING_LINE_EM * Self::size_of(style);
            let n = text.split('\n').count() as f32;
            return (h, h * n);
        };
        (l.lines.first().map_or(0.0, |x| x.baseline), l.lines.last().map_or(0.0, |x| x.baseline))
    }

    fn min_content_width(&self, text: &str, style: &TextStyle) -> f32 {
        let Some(w) = min_content_width_in(self, style, text) else {
            let widest = text
                .split([' ', '\n'])
                .map(|w| w.chars().filter(|c| !c.is_control()).count())
                .max()
                .unwrap_or(0);
            return widest as f32 * MISSING_ADVANCE_EM * Self::size_of(style);
        };
        w
    }
}

impl Fonts {
    /// The vertical metrics of a style: the ascent and the distance between baselines, in pixels. `None` when the font is not in the set.
    pub fn vertical_metrics(&self, style: &TextStyle) -> Option<(f32, f32)> {
        let font = self.get(style.font)?;
        Some(vertical(font, scale_for(font, style.size)))
    }
}
