// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui-text.md, section "book.rs"
// ============================================================================
//! The table behind the solver's content keys, and the measure that reads it.
//!
//! The solver never sees a font (`mid_ui::Measure`): a leaf carries a [`ContentKey`] and the host answers three questions about it. Here
//! the key is a place in a [`TextBook`], which holds the styled spans of each leaf and the fonts they are set in. All three answers come
//! from `mid_text::layout_spans`, the same function the paint uses, so what the solver was told and what is drawn cannot disagree.

use mid_text::{layout_spans, Align, FontLibrary, Fonts, Look, RichLayout, Span, TextStyle};
use mid_ui::{ContentKey, Measure, Real};

/// The spans of every leaf with text, and the fonts they are set in.
#[derive(Debug)]
pub struct TextBook {
    lib: FontLibrary,
    entries: Vec<(Vec<Span>, Align)>,
}

impl TextBook {
    /// An empty book over loaded fonts.
    pub fn new(lib: FontLibrary) -> Self {
        Self { lib, entries: Vec::new() }
    }

    /// The fonts the spans are set in, with their names.
    pub fn library(&self) -> &FontLibrary {
        &self.lib
    }

    /// The font set the layout and the paint use.
    pub fn fonts(&self) -> &Fonts {
        self.lib.fonts()
    }

    /// Adds the spans of one leaf, left and top aligned, and returns the key to give the node (`Tree::set_content`).
    pub fn add(&mut self, spans: Vec<Span>) -> ContentKey {
        self.add_aligned(spans, Align::START)
    }

    /// Adds the spans of one leaf, to be drawn at `align` in the node's content box, and returns its key. Alignment moves where the lines are
    /// drawn and nothing else: the measure does not change with it.
    pub fn add_aligned(&mut self, spans: Vec<Span>, align: Align) -> ContentKey {
        self.entries.push((spans, align));
        ContentKey(self.entries.len() as u64 - 1)
    }

    /// Adds a plain text in one style and look, left and top aligned.
    pub fn plain(&mut self, text: &str, style: TextStyle, look: Look) -> ContentKey {
        self.add(vec![Span::new(text, style, look)])
    }

    /// Adds a plain text in one style and look, drawn at `align`.
    pub fn plain_aligned(&mut self, text: &str, style: TextStyle, look: Look, align: Align) -> ContentKey {
        self.add_aligned(vec![Span::new(text, style, look)], align)
    }

    fn entry(&self, key: ContentKey) -> Option<&(Vec<Span>, Align)> {
        usize::try_from(key.0).ok().and_then(|i| self.entries.get(i))
    }

    /// The spans behind a key, or `None` for a key this book did not give.
    pub fn spans(&self, key: ContentKey) -> Option<&[Span]> {
        self.entry(key).map(|(spans, _)| spans.as_slice())
    }

    /// Where the content behind a key is drawn in its box, or `None` for a key this book did not give.
    pub fn align(&self, key: ContentKey) -> Option<Align> {
        self.entry(key).map(|(_, align)| *align)
    }

    /// The number of leaves in the book.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when no leaf has been added.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    // The layout of a key's spans in a width; none for an unknown key or a font that is not loaded.
    fn laid(&self, key: ContentKey, width: f32) -> Option<RichLayout> {
        layout_spans(self.fonts(), self.spans(key)?, width)
    }
}

impl<R: Real> Measure<R> for TextBook {
    /// The width of the widest line when only hard breaks apply. A key the book does not have has no width.
    fn line_width(&self, key: ContentKey) -> R {
        R::from_f32(self.laid(key, f32::INFINITY).map_or(0.0, |l| l.width()))
    }

    /// The widest piece that cannot be broken: the layout in no width at all breaks at every space, and a width below the widest word is
    /// the widest word.
    fn min_content_width(&self, key: ContentKey) -> R {
        R::from_f32(self.laid(key, 0.0).map_or(0.0, |l| l.width()))
    }

    /// The height of the layout in `max_width`.
    fn wrapped_height(&self, key: ContentKey, max_width: R) -> R {
        R::from_f32(self.laid(key, max_width.to_f64() as f32).map_or(0.0, |l| l.height))
    }
}
