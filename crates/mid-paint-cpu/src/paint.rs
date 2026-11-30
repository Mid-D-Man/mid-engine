// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu.md, section "paint.rs"
// ============================================================================
//! The paint list vocabulary the backend reads.
//!
//! The layout is the one `mid-editor` writes and a C host reads, fixed by
//! `docs/mid-ui-contracts.md` section 2: nine 4-byte fields, 36 bytes, kinds 0
//! to 4 as the editor emits them and kinds 5 and 6 added by the contract.

/// A filled rectangle, with rounded corners when `extra` is above zero.
pub const KIND_RECT: u32 = 0;
/// Start clipping to a rectangle.
pub const KIND_PUSH_CLIP: u32 = 1;
/// End the most recent clip.
pub const KIND_POP_CLIP: u32 = 2;
/// A line from `(a, b)` to `(c, d)`, `extra` pixels wide.
pub const KIND_LINE: u32 = 3;
/// A run of text drawn by the host with its own font. The backend never reads
/// it; it is skipped and counted.
pub const KIND_TEXT: u32 = 4;
/// A run of positioned glyphs: `a, b` the baseline origin, `extra` the size,
/// `c` the font index as an integer, `text_start..text_start + text_len` a range
/// in the glyph pool. Needs a glyph rasterizer, so it is skipped and counted
/// until the text slice (A4) provides one.
pub const KIND_GLYPHS: u32 = 5;
/// A rectangle the host fills itself, such as the 3D viewport: `a, b, c, d` the
/// rectangle and `text_start` the slot id. The backend draws nothing there and
/// reports the rectangle.
pub const KIND_CUSTOM: u32 = 6;

/// One shape. `repr(C)`, 36 bytes, colors `0xRRGGBBAA`.
///
/// | kind | `a`, `b` | `c`, `d` | `extra` | `text_start`, `text_len` |
/// |---|---|---|---|---|
/// | rect | x, y | width, height | corner radius | none |
/// | push clip | x, y | width, height | zero | none |
/// | pop clip | unused | unused | unused | none |
/// | line | start x, y | end x, y | width | none |
/// | text | x, y | unused | size | bytes of the text pool |
/// | glyphs | baseline origin | `c` font, `d` zero | size | range of the glyph pool |
/// | custom | x, y | width, height | zero | `text_start` slot id |
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct PaintItem {
    /// One of the `KIND_*` constants.
    pub kind: u32,
    /// `0xRRGGBBAA`.
    pub color: u32,
    /// First coordinate, see the table.
    pub a: f32,
    /// Second coordinate.
    pub b: f32,
    /// Third coordinate.
    pub c: f32,
    /// Fourth coordinate.
    pub d: f32,
    /// Radius, width or size, by kind.
    pub extra: f32,
    /// Start of a range or a slot id, by kind.
    pub text_start: u32,
    /// Length of a range, by kind.
    pub text_len: u32,
}

/// One glyph of a run, as an offset from the run's origin in pixels.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct GlyphPos {
    /// Glyph index in the run's font.
    pub glyph: u32,
    /// Horizontal offset from the run origin.
    pub x: f32,
    /// Vertical offset from the run origin.
    pub y: f32,
}

/// What the backend reads: the items and the glyph pool they refer to.
#[derive(Clone, Copy, Debug, Default)]
pub struct PaintView<'a> {
    /// The shapes in paint order.
    pub items: &'a [PaintItem],
    /// The glyph pool for kind 5 items.
    pub glyphs: &'a [GlyphPos],
}
