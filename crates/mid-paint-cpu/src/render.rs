// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu.md, section "render.rs"
// ============================================================================
//! Drawing a paint list.

use mid_math::Color32;
use mid_raster::{Canvas, IRect, Stats};

use crate::paint::{
    PaintView, KIND_CUSTOM, KIND_GLYPHS, KIND_LINE, KIND_POP_CLIP, KIND_PUSH_CLIP, KIND_RECT, KIND_TEXT,
};

/// A rectangle the host fills itself, reported by a custom item.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slot {
    /// The slot id the item carried.
    pub id: u32,
    /// Left edge as given.
    pub x: f32,
    /// Top edge as given.
    pub y: f32,
    /// Width as given.
    pub w: f32,
    /// Height as given.
    pub h: f32,
    /// The clip in force when the item came, in whole pixels. The host fills
    /// the rectangle only inside it.
    pub clip: IRect,
}

/// What one render did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// Items drawn: rectangles, lines and clip pushes and pops.
    pub drawn: u32,
    /// Text items skipped; the host or the text crate draws those.
    pub skipped_text: u32,
    /// Glyph items skipped until a glyph rasterizer exists.
    pub skipped_glyphs: u32,
    /// Items of a kind this backend does not know.
    pub skipped_unknown: u32,
    /// The custom rectangles the host has to fill.
    pub slots: Vec<Slot>,
    /// What the canvas ignored or repaired: bad pops, clips left open, shapes
    /// that made no shape.
    pub canvas: Stats,
}

/// Draws `view` onto `canvas`, in order.
///
/// A kind the backend does not know is skipped and counted, never an error, so
/// a newer producer can talk to an older backend. Clips still open at the end
/// are closed and counted. The result says everything that was left out.
pub fn render(canvas: &mut Canvas<'_>, view: &PaintView<'_>) -> Report {
    let mut r = Report::default();
    for it in view.items {
        let color = Color32::from_u32_rgba(it.color);
        match it.kind {
            KIND_RECT => {
                canvas.fill_rounded_rect(it.a, it.b, it.c, it.d, it.extra, color);
                r.drawn += 1;
            }
            KIND_PUSH_CLIP => {
                canvas.push_clip(it.a, it.b, it.c, it.d);
                r.drawn += 1;
            }
            KIND_POP_CLIP => {
                canvas.pop_clip();
                r.drawn += 1;
            }
            KIND_LINE => {
                canvas.stroke_line(it.a, it.b, it.c, it.d, it.extra, color);
                r.drawn += 1;
            }
            KIND_TEXT => r.skipped_text += 1,
            KIND_GLYPHS => r.skipped_glyphs += 1,
            KIND_CUSTOM => r.slots.push(Slot {
                id: it.text_start,
                x: it.a,
                y: it.b,
                w: it.c,
                h: it.d,
                clip: canvas.clip(),
            }),
            _ => r.skipped_unknown += 1,
        }
    }
    r.canvas = canvas.finish();
    r
}
