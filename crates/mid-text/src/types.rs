// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "types.rs"
// ============================================================================
//! The text types of `docs/mid-ui-contracts.md`, section 3.2.
//!
//! They carry glyph ids, clusters as byte offsets, a script and a direction on every run, with no assumption of ASCII or of one glyph
//! per character, so the later tiers (ligatures, marks, right-to-left, Indic and CJK) are added behind the same interfaces.

use core::ops::Range;

/// An index into the font set. It is also the `c` field of a glyph item of the paint list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FontId(pub u32);

/// A glyph index within one font. Room for formats with more than 65,535 glyphs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GlyphId(pub u32);

/// An ISO 15924 script code, four ASCII bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Script(pub [u8; 4]);

impl Script {
    /// Latin, the only script tier T1 shapes.
    pub const LATN: Script = Script(*b"Latn");
}

/// The direction of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Direction {
    /// Left to right.
    Ltr,
    /// Right to left. Reserved: tier T1 never produces it.
    Rtl,
}

/// How glyphs are fitted to the pixel grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Hinting {
    /// Outlines and advances as the font gives them, scaled. The light vertical-only step (D5) is added after this.
    Off,
}

/// Everything that decides how a string is measured and drawn. The same value goes to the measure and to the renderer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextStyle {
    /// The font in the set.
    pub font: FontId,
    /// The em size in pixels. A size that is not finite or not positive gives zero widths and heights.
    pub size: f32,
    /// How glyphs are fitted to the grid.
    pub hinting: Hinting,
}

impl TextStyle {
    /// A style with no hinting.
    pub const fn new(font: FontId, size: f32) -> Self {
        Self { font, size, hinting: Hinting::Off }
    }
}

/// A stretch of text of one font, one script and one direction, as byte offsets into the UTF-8 text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    /// First byte of the run, on a `char` boundary.
    pub start: u32,
    /// One past the last byte, on a `char` boundary.
    pub end: u32,
    /// The script of every character in the run.
    pub script: Script,
    /// The direction of the run.
    pub direction: Direction,
    /// The bidirectional embedding level.
    pub level: u8,
    /// The font of the run.
    pub font: FontId,
}

/// One glyph after shaping. Advances and offsets are in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapedGlyph {
    /// The glyph in `font`.
    pub glyph: GlyphId,
    /// The font the glyph is in: the text's own font, or the fallback that had the character (see `Fonts::resolve`).
    pub font: FontId,
    /// The byte offset in the text where the glyph's cluster starts.
    pub cluster: u32,
    /// How far the pen moves right after the glyph.
    pub x_advance: f32,
    /// How far the pen moves down after the glyph.
    pub y_advance: f32,
    /// The glyph's shift right from the pen.
    pub x_offset: f32,
    /// The glyph's shift down from the pen.
    pub y_offset: f32,
}

/// The output of shaping one run.
#[derive(Clone, Debug, PartialEq)]
pub struct ShapedRun {
    /// The run that was shaped.
    pub run: Run,
    /// The run's glyphs, as indices into the glyph vector that goes with it.
    pub glyphs: Range<usize>,
    /// The sum of the glyphs' advances, accumulated left to right.
    pub width: f32,
}
