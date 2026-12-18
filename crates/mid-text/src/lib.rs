// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "lib.rs"
// ============================================================================
//! Own text stack for Mid Engine, tier T1: Latin text from a TrueType font to glyphs, advances and outlines, and the measure the layout asks.
//!
//! - [`Font`] reads a TrueType file: character map, advances, kerning, vertical metrics and glyph outlines.
//! - [`shape_line`] turns a string into positioned-by-advance glyphs; [`layout`] breaks them into lines.
//! - [`TextMeasure`], implemented by [`Fonts`], answers the four questions of the layout contract over the same advances the renderer uses.
//!
//! The crate has no dependencies. The tests compare it with Skrifa and fontdue, which are test-only.

#![deny(missing_docs)]

mod defs;
mod font;
mod glyf;
mod layout;
mod measure;
mod outline;
mod reader;
mod rich;
mod shape;
mod styles;
mod types;

pub use defs::{FontDef, FontLibrary, FontSource, LoadEvent};
pub use font::{Font, FontError};
pub use layout::{layout, layout_in, Layout, Line};
pub use measure::{Fonts, TextMeasure};
pub use outline::{OutlineSink, PathCmd, Scaled};
pub use rich::{layout_spans, RichLayout, SpanLine};
pub use shape::{advance_px, is_ignored, scale_for, shape_line, sum_advances};
pub use styles::{Align, Look, Span, SpanDef, StyleDef, StyleEvent, StyleSheet};
pub use types::{Direction, FontId, GlyphId, Hinting, Run, Script, ShapedGlyph, ShapedRun, TextStyle};
