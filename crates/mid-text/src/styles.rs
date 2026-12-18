// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "styles.rs"
// ============================================================================
//! Styled spans as plain data: a style sheet of named styles, and a text as a list of spans that name them.
//!
//! A rich text is a list of [`SpanDef`]s, each a piece of text and the name of a style, never a string with markup in it, so nothing is
//! parsed at run time and a plain string is never misread. A [`StyleSheet`] holds the named styles (what a `styles::` list in a `.mdix`
//! file says) and [`StyleSheet::resolve`] turns the spans into [`Span`]s, each with a text style and a look, for the layout
//! ([`crate::layout_spans`]) and the renderer. Like `defs.rs`, this is data and a resolver and has no reader; the reader is in
//! `mid-text-mdix`.

use core::fmt;

use crate::defs::FontLibrary;
use crate::types::{FontId, TextStyle};

/// How a span is painted. The layout does not read it; it goes to the renderer with the glyphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Look {
    /// The color of the glyphs and of the line drawn under or through them, `0xRRGGBBAA`.
    pub color: u32,
    /// A line under the span.
    pub underline: bool,
    /// A line through the span.
    pub strike: bool,
    /// A rectangle behind the span in this color, `0xRRGGBBAA`.
    pub highlight: Option<u32>,
}

impl Look {
    /// A look with a color and nothing else.
    pub const fn new(color: u32) -> Self {
        Self { color, underline: false, strike: false, highlight: None }
    }
}

/// Where text sits in the room it has, as fractions of the room left over: 0 at the start (left, top), 0.5 centered, 1 at the end (right,
/// bottom). Used by the lowering, not by the layout: the layout does not change with it, only where the lines are drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Align {
    /// Horizontal: each line is moved right by this fraction of the width not used by that line.
    pub h: f32,
    /// Vertical: the lines together are moved down by this fraction of the height not used by them.
    pub v: f32,
}

impl Align {
    /// Left and top, which is where text starts.
    pub const START: Align = Align { h: 0.0, v: 0.0 };
    /// Centered on both axes.
    pub const CENTER: Align = Align { h: 0.5, v: 0.5 };

    /// An alignment from its two fractions.
    pub const fn new(h: f32, v: f32) -> Self {
        Self { h, v }
    }

    /// Each fraction held to `0.0..=1.0`, and a NaN taken as 0.
    pub fn clamped(self) -> Self {
        let f = |x: f32| if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) };
        Self { h: f(self.h), v: f(self.v) }
    }
}

impl Default for Align {
    fn default() -> Self {
        Align::START
    }
}

/// A piece of a rich text with everything resolved: the text, how it is shaped and measured, and how it is painted.
#[derive(Clone, Debug, PartialEq)]
pub struct Span {
    /// The text of the span. A line feed in it is a hard break.
    pub text: String,
    /// The font and em size the span is shaped in.
    pub style: TextStyle,
    /// How the span is painted.
    pub look: Look,
}

impl Span {
    /// A span of `text` in `style`, painted as `look`.
    pub fn new(text: impl Into<String>, style: TextStyle, look: Look) -> Self {
        Self { text: text.into(), style, look }
    }
}

/// A piece of a rich text and the name of its style, before the style is looked up. This is what a list in a `.mdix` file holds, and
/// what code builds with [`SpanDef::new`] and [`SpanDef::style`], so a string made with `format!` is styled without being parsed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanDef {
    /// The text. A line feed in it is a hard break.
    pub text: String,
    /// The name of a style in the sheet, or none for the text's own style.
    pub style: Option<String>,
}

impl SpanDef {
    /// A span of plain text, in the text's own style.
    pub fn new(text: &str) -> Self {
        Self { text: text.to_string(), style: None }
    }

    /// Names the style of the span.
    pub fn style(mut self, name: &str) -> Self {
        self.style = Some(name.to_string());
        self
    }
}

/// One named style, as a `styles::` list says it. Every field but the id is optional: a field left out keeps what the text has.
#[derive(Clone, Debug, PartialEq)]
pub struct StyleDef {
    /// The name that spans use.
    pub id: String,
    /// The id of a font in the library; none keeps the text's font.
    pub font: Option<String>,
    /// An em size in pixels. Overrides `scale`.
    pub size: Option<f32>,
    /// A multiple of the text's em size.
    pub scale: Option<f32>,
    /// The color, `0xRRGGBBAA`.
    pub color: Option<u32>,
    /// Draw in the font's bold partner (`FontLibrary::bold_of`).
    pub bold: bool,
    /// Draw in the font's italic partner (`FontLibrary::italic_of`).
    pub italic: bool,
    /// A line under the span.
    pub underline: bool,
    /// A line through the span.
    pub strike: bool,
    /// A rectangle behind the span, `0xRRGGBBAA`.
    pub highlight: Option<u32>,
}

impl StyleDef {
    /// A style with an id and nothing else, which changes nothing.
    pub fn new(id: &str) -> Self {
        Self { id: id.to_string(), font: None, size: None, scale: None, color: None, bold: false, italic: false, underline: false, strike: false, highlight: None }
    }
}

/// Something a style sheet left out or could not do, which did not stop anything.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StyleEvent {
    /// Two styles have one id. The first is kept.
    DuplicateStyle {
        /// The id.
        id: String,
    },
    /// A style names a font that is not in the library. The style keeps the text's font.
    UnknownFont {
        /// The style.
        style: String,
        /// The font id that was not found.
        font: String,
    },
    /// A `size` or `scale` that is not finite and positive. It is ignored.
    BadSize {
        /// The style.
        style: String,
        /// `size` or `scale`.
        field: &'static str,
    },
    /// A style gives both `size` and `scale`. The size is used.
    SizeAndScale {
        /// The style.
        style: String,
    },
    /// A span names a style that the sheet does not have. The span takes the text's own style.
    UnknownStyle {
        /// The name.
        name: String,
    },
    /// A style asks for bold or italic and the font has no such partner. The span keeps its font.
    NoPartner {
        /// The style.
        style: String,
        /// `bold` or `italic`.
        wanted: &'static str,
    },
}

impl fmt::Display for StyleEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StyleEvent::DuplicateStyle { id } => write!(f, "style '{id}' is defined twice; the first is kept"),
            StyleEvent::UnknownFont { style, font } => write!(f, "style '{style}': font '{font}' is not loaded; the text's font is kept"),
            StyleEvent::BadSize { style, field } => write!(f, "style '{style}': '{field}' is not a positive number; ignored"),
            StyleEvent::SizeAndScale { style } => write!(f, "style '{style}': both 'size' and 'scale' are given; 'size' is used"),
            StyleEvent::UnknownStyle { name } => write!(f, "no style named '{name}'; the text's own style is used"),
            StyleEvent::NoPartner { style, wanted } => write!(f, "style '{style}': the font has no {wanted} partner; the font is kept"),
        }
    }
}

#[derive(Clone, Debug)]
struct Entry {
    id: String,
    font: Option<FontId>,
    size: Option<f32>,
    scale: Option<f32>,
    color: Option<u32>,
    bold: bool,
    italic: bool,
    underline: bool,
    strike: bool,
    highlight: Option<u32>,
}

/// The named styles of a text, with their fonts looked up.
#[derive(Clone, Debug, Default)]
pub struct StyleSheet {
    entries: Vec<Entry>,
}

fn positive(v: f32) -> bool {
    v.is_finite() && v > 0.0
}

impl StyleSheet {
    /// Builds a sheet from definitions, looking each style's font up in `lib`. A style that cannot be used as written is kept with what
    /// can be, and says so in an event; a second style with an id already taken is left out.
    pub fn build(defs: &[StyleDef], lib: &FontLibrary) -> (StyleSheet, Vec<StyleEvent>) {
        let mut sheet = StyleSheet::default();
        let mut events = Vec::new();
        for d in defs {
            if sheet.entries.iter().any(|e| e.id == d.id) {
                events.push(StyleEvent::DuplicateStyle { id: d.id.clone() });
                continue;
            }
            let font = d.font.as_ref().and_then(|name| {
                let id = lib.id(name);
                if id.is_none() {
                    events.push(StyleEvent::UnknownFont { style: d.id.clone(), font: name.clone() });
                }
                id
            });
            let mut size = d.size;
            let mut scale = d.scale;
            if size.is_some_and(|v| !positive(v)) {
                events.push(StyleEvent::BadSize { style: d.id.clone(), field: "size" });
                size = None;
            }
            if scale.is_some_and(|v| !positive(v)) {
                events.push(StyleEvent::BadSize { style: d.id.clone(), field: "scale" });
                scale = None;
            }
            if size.is_some() && scale.is_some() {
                events.push(StyleEvent::SizeAndScale { style: d.id.clone() });
                scale = None;
            }
            sheet.entries.push(Entry {
                id: d.id.clone(),
                font,
                size,
                scale,
                color: d.color,
                bold: d.bold,
                italic: d.italic,
                underline: d.underline,
                strike: d.strike,
                highlight: d.highlight,
            });
        }
        (sheet, events)
    }

    /// The number of styles.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when the sheet has no styles.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// True when a style has this id.
    pub fn contains(&self, id: &str) -> bool {
        self.entries.iter().any(|e| e.id == id)
    }

    /// Turns spans that name styles into spans that carry them, on top of the text's own style and look.
    ///
    /// A style changes only what it says: its font, its size (`size` in pixels, or `scale` times the text's size), its color, the
    /// highlight, and it adds the underline and the strike when it asks for them, on top of the text's own. `bold` and `italic` take the
    /// partner of the span's font, in that order, so both together take the italic partner of the bold one. A span with no style, and a
    /// span whose style is not in the sheet, takes the text's own. Each unknown style and each missing partner is reported once for the
    /// call, however many spans use it. The text of a span is not touched.
    pub fn resolve(&self, lib: &FontLibrary, base: TextStyle, base_look: Look, spans: &[SpanDef]) -> (Vec<Span>, Vec<StyleEvent>) {
        let mut out = Vec::with_capacity(spans.len());
        let mut events: Vec<StyleEvent> = Vec::new();
        let report = |e: StyleEvent, events: &mut Vec<StyleEvent>| {
            if !events.contains(&e) {
                events.push(e);
            }
        };
        for def in spans {
            let entry = match &def.style {
                None => None,
                Some(name) => {
                    let found = self.entries.iter().find(|e| &e.id == name);
                    if found.is_none() {
                        report(StyleEvent::UnknownStyle { name: name.clone() }, &mut events);
                    }
                    found
                }
            };
            let mut style = base;
            let mut look = base_look;
            if let Some(e) = entry {
                if let Some(f) = e.font {
                    style.font = f;
                }
                if let Some(s) = e.size {
                    style.size = s;
                } else if let Some(k) = e.scale {
                    style.size = base.size * k;
                }
                if e.bold {
                    match lib.bold_of(style.font) {
                        Some(f) => style.font = f,
                        None => report(StyleEvent::NoPartner { style: e.id.clone(), wanted: "bold" }, &mut events),
                    }
                }
                if e.italic {
                    match lib.italic_of(style.font) {
                        Some(f) => style.font = f,
                        None => report(StyleEvent::NoPartner { style: e.id.clone(), wanted: "italic" }, &mut events),
                    }
                }
                if let Some(c) = e.color {
                    look.color = c;
                }
                look.underline |= e.underline;
                look.strike |= e.strike;
                if e.highlight.is_some() {
                    look.highlight = e.highlight;
                }
            }
            out.push(Span { text: def.text.clone(), style, look });
        }
        (out, events)
    }
}
