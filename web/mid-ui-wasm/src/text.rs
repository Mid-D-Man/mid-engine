// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui-wasm.md, section "text.rs"
// ============================================================================
//! The playground's text: the fonts a file asks for, the book of spans built from the file and the fonts a page fetched, and the picture
//! the CPU backend draws, as straight RGBA bytes for an `ImageData`. No wasm-bindgen types, so it is tested natively.

use mid_paint_cpu::paint::PaintView;
use mid_paint_cpu::render_with_text;
use mid_paint_cpu::text::TextContext;
use mid_raster::{Canvas, Surface};
use mid_ui::{draw, Color32, Tree};
use mid_ui_text::TextBook;

use crate::logic::json_string;

/// The largest width or height a picture is drawn at, as the page's viewport fields allow.
pub const MAX_SIDE: u32 = 4096;

/// A font a file asks for, and the name the page is to fetch it by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FontNeed {
    /// The font's id in the file.
    pub id: String,
    /// The path of a `source_ref`, or the block id of a `source_raw`: what the host answers to.
    pub name: String,
}

/// The fonts a file asks for, as a JSON array of `{"id","name"}`.
pub fn font_needs_json(needs: &[FontNeed]) -> String {
    let mut out = String::from("[");
    for (i, n) in needs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":");
        json_string(&mut out, &n.id);
        out.push_str(",\"name\":");
        json_string(&mut out, &n.name);
        out.push('}');
    }
    out.push(']');
    out
}

/// Lines of text as a JSON array of strings.
pub fn lines_json(lines: &[String]) -> String {
    let mut out = String::from("[");
    for (i, l) in lines.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json_string(&mut out, l);
    }
    out.push(']');
    out
}

/// What the last picture cost: glyphs drawn, glyphs left out, content the paint dropped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderInfo {
    /// Glyphs the backend drew.
    pub glyphs: u32,
    /// Glyphs it could not draw (a glyph no font in the set has an outline for).
    pub left_out_glyphs: u32,
    /// Content the paint list left out (an unknown key, a span with a bad size).
    pub dropped: u32,
}

/// The book, the backend's glyph cache, what building them reported, and what the last picture cost.
pub struct TextState {
    /// The spans behind the content keys, and the fonts.
    pub book: TextBook,
    /// The CPU backend's fonts and glyph cache.
    pub ctx: TextContext,
    /// What reading the file and loading the fonts reported, as lines of text.
    pub events: Vec<String>,
    /// The last picture's numbers.
    pub last: RenderInfo,
}

impl TextState {
    /// A state over a built book.
    pub fn new(book: TextBook, events: Vec<String>) -> Self {
        let ctx = TextContext::new(book.fonts().clone());
        Self { book, ctx, events, last: RenderInfo::default() }
    }
}

/// Turns premultiplied RGBA8 into the straight RGBA8 that `ImageData` holds. A pixel of no alpha stays as it is; one of full alpha
/// is unchanged; each channel of the rest is divided by its alpha, rounded to nearest and capped at 255.
pub fn unpremultiply(rgba: &mut [u8]) {
    for px in rgba.chunks_exact_mut(4) {
        let a = u32::from(px[3]);
        if a == 0 || a == 255 {
            continue;
        }
        for c in &mut px[..3] {
            *c = ((u32::from(*c) * 255 + a / 2) / a).min(255) as u8;
        }
    }
}

/// Draws the tree as the CPU backend would, text included, in a `width` by `height` picture over `background` (`0xRRGGBBAA`; `0` leaves
/// it transparent), and returns straight RGBA bytes, rows tightly packed. `None` when a side is 0 or above [`MAX_SIDE`].
pub fn render_rgba(tree: &Tree<f32>, state: &mut TextState, width: u32, height: u32, background: u32) -> Option<Vec<u8>> {
    if width == 0 || height == 0 || width > MAX_SIDE || height > MAX_SIDE {
        return None;
    }
    let mut cmds = Vec::new();
    draw::build_draw_list(tree, &mut cmds);
    let out = state.book.paint(&cmds);
    let mut surface = Surface::new(width, height);
    surface.as_mut().clear(Color32::from_u32_rgba(background));
    let report = {
        let mut canvas = Canvas::new(surface.as_mut());
        render_with_text(&mut canvas, &PaintView { items: &out.items, glyphs: &out.glyphs }, &mut state.ctx)
    };
    state.last = RenderInfo { glyphs: report.glyphs, left_out_glyphs: report.left_out_glyphs, dropped: out.dropped };
    let mut bytes = surface.bytes().to_vec();
    unpremultiply(&mut bytes);
    Some(bytes)
}

#[cfg(feature = "dixscript")]
pub use build::{build_text, font_needs};

#[cfg(feature = "dixscript")]
mod build {
    use std::collections::HashMap;

    use mid_text::{FontId, FontSource};
    use mid_text_mdix::fonts_from_str;
    use mid_ui_mxui::Loaded;
    use mid_ui_text::{attach, Base};

    use super::{FontNeed, TextState};

    // What the host is asked for: the path as written, or the block id.
    fn name_of(source: &FontSource) -> &str {
        match source {
            FontSource::Path(p) => p,
            FontSource::Embedded(b) => b,
        }
    }

    /// The fonts a file asks for, in file order, with the names to answer to. An error is what DixScript refused the source with.
    pub fn font_needs(source: &str) -> Result<Vec<FontNeed>, String> {
        let file = fonts_from_str(source).map_err(|e| e.to_string())?;
        Ok(file.defs().iter().map(|d| FontNeed { id: d.id.clone(), name: name_of(&d.source).to_string() }).collect())
    }

    /// Loads the fonts of `source` with the bytes the page fetched (by the names of [`font_needs`]), reads its styles and spans, and gives
    /// every text node of `loaded` its content. The first font that loads is the base font; text is `size` pixels and the color
    /// `0xRRGGBBAA` until a style says otherwise. An error when no font loaded, since nothing can be measured or drawn then; every
    /// other problem is a line in the state's events.
    pub fn build_text(loaded: &mut Loaded<f32>, source: &str, provided: &HashMap<String, Vec<u8>>, size: f32, color: u32) -> Result<TextState, String> {
        let file = fonts_from_str(source).map_err(|e| e.to_string())?;
        let load = file.load_with(|s| provided.get(name_of(s)).cloned());
        let mut events = load.messages();
        if load.library.is_empty() {
            let why = if events.is_empty() { "the file lists no fonts".to_string() } else { events.join("; ") };
            return Err(format!("no font could be loaded: {why}"));
        }
        let (book, more) = attach(loaded, source, load.library, Base { font: FontId(0), size, color }).map_err(|e| e.to_string())?;
        events.extend(more);
        Ok(TextState::new(book, events))
    }
}
