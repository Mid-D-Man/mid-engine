// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu.md, section "lib.rs"
// ============================================================================
//! CPU backend for the paint list of Mid Engine.
//!
//! Reads the flat list of shapes that `mid-editor` (and later the UI crates)
//! produce and draws it into an `RGBA8` framebuffer with `mid-raster`. Safe code
//! only; the C ABI is `mid-paint-cpu-ffi`. The rules it follows are in
//! `docs/mid-ui-contracts.md`, section 2.
//!
//! ```
//! use mid_math::Color32;
//! use mid_paint_cpu::{render, PaintItem, PaintView, KIND_RECT};
//! use mid_raster::{Canvas, Surface};
//!
//! let items = [PaintItem { kind: KIND_RECT, color: 0xFF0000FF, a: 1.0, b: 1.0, c: 2.0, d: 2.0, ..Default::default() }];
//! let mut surface = Surface::new(4, 4);
//! let report = render(&mut Canvas::new(surface.as_mut()), &PaintView { items: &items, glyphs: &[] });
//! assert_eq!(report.drawn, 1);
//! assert_eq!(surface.pixel(1, 1), Color32::new(255, 0, 0, 255));
//! ```

pub mod paint;
pub mod render;
pub mod text;

pub use paint::{
    GlyphPos, PaintItem, PaintView, KIND_CUSTOM, KIND_GLYPHS, KIND_LINE, KIND_POP_CLIP, KIND_PUSH_CLIP,
    KIND_RECT, KIND_TEXT,
};
pub use render::{render, render_with_text, Report, Slot};
pub use text::{em_for_height, lower_spans, lower_spans_in, lower_text, CacheStats, GlyphCache, Lowered, TextContext};
