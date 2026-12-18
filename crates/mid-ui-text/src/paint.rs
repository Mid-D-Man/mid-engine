// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui-text.md, section "paint.rs"
// ============================================================================
//! From the draw list of a laid out tree to the paint list the CPU backend draws, with the text lowered in place.
//!
//! The three shapes `DrawCmd` and `PaintItem` share convert as `docs/mid-ui-contracts.md` (section 2.2) says; a [`DrawCmd::Content`] becomes
//! the items `mid_paint_cpu::lower_spans_in` makes of the spans behind its key, wrapped in the width of the content box and placed in the box
//! as the content's alignment says (left and top unless the book was told otherwise), so the text stands where the node's own fill and clip
//! put it in paint order.

use mid_paint_cpu::paint::{GlyphPos, PaintItem, KIND_POP_CLIP, KIND_PUSH_CLIP, KIND_RECT};
use mid_paint_cpu::text::lower_spans_in;
use mid_ui::{DrawCmd, Real};

use crate::book::TextBook;

/// A paint list made from a draw list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PaintOut {
    /// The items in paint order.
    pub items: Vec<PaintItem>,
    /// The glyph pool the glyph items point into.
    pub glyphs: Vec<GlyphPos>,
    /// Content left out: a key the book does not have, or spans `lower_spans` dropped (see its doc).
    pub dropped: u32,
    /// Commands of a kind this crate does not know, left out.
    pub skipped: u32,
}

impl TextBook {
    /// Builds the paint list of a draw list, in the same order. Coordinates are narrowed to `f32` by rounding to nearest, as the contract
    /// says.
    pub fn paint<R: Real>(&self, cmds: &[DrawCmd<R>]) -> PaintOut {
        let f = |v: R| v.to_f64() as f32;
        let mut out = PaintOut::default();
        for cmd in cmds {
            match cmd {
                DrawCmd::FillRect { rect, color, radius } => out.items.push(PaintItem {
                    kind: KIND_RECT,
                    color: color.to_u32_rgba(),
                    a: f(rect.x),
                    b: f(rect.y),
                    c: f(rect.w),
                    d: f(rect.h),
                    extra: f(*radius),
                    ..PaintItem::default()
                }),
                DrawCmd::PushClip(rect) => out.items.push(PaintItem { kind: KIND_PUSH_CLIP, a: f(rect.x), b: f(rect.y), c: f(rect.w), d: f(rect.h), ..PaintItem::default() }),
                DrawCmd::PopClip => out.items.push(PaintItem { kind: KIND_POP_CLIP, ..PaintItem::default() }),
                DrawCmd::Content { key, rect } => match self.spans(*key) {
                    Some(spans) => {
                        let align = self.align(*key).unwrap_or_default();
                        let low = lower_spans_in(f(rect.x), f(rect.y), f(rect.w), f(rect.h), align, spans, self.fonts(), out.glyphs.len());
                        out.items.extend(low.items);
                        out.glyphs.extend(low.glyphs);
                        out.dropped += low.dropped;
                    }
                    None => out.dropped += 1,
                },
                _ => out.skipped += 1,
            }
        }
        out
    }
}
