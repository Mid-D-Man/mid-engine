// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui-wasm.md, section "lib.rs"
// ============================================================================
//! WASM bindings for the mid-ui playground. The page (`web/ui/index.html`)
//! loads a `.mxui` source into a [`Playground`], asks it for a layout at a
//! viewport size, and paints the JSON draw list on a canvas.

pub mod logic;
pub mod text;

use std::collections::HashMap;

use wasm_bindgen::prelude::*;

use logic::Core;

/// Installs a panic hook that prints Rust panics to the browser console.
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

/// What the parser returned for `source`, as readable text, whether or not the
/// file then loads. The page shows it under a load error so a mismatch between
/// what the file says and what the loader expects can be read directly.
#[cfg(feature = "dixscript")]
#[wasm_bindgen]
pub fn debug_value(source: &str) -> String {
    match mid_ui_mxui::parse_str(source) {
        Ok((value, tables)) => format!("{value:#?}\n\n{tables:#?}"),
        Err(e) => format!("(the parser itself failed: {e})"),
    }
}

/// A loaded `.mxui` file.
#[wasm_bindgen]
pub struct Playground {
    core: Core,
    /// The source text, kept so the fonts, styles and spans in it can be read when the page asks for text.
    source: String,
    /// Font bytes the page fetched, by the name the file asked for.
    fonts: HashMap<String, Vec<u8>>,
}

#[wasm_bindgen]
impl Playground {
    /// Parses `.mxui` source and builds its tree. Throws a message naming the
    /// path of the problem on failure.
    #[cfg(feature = "dixscript")]
    #[wasm_bindgen(constructor)]
    pub fn new(source: &str) -> Result<Playground, JsError> {
        let loaded = mid_ui_mxui::load_str::<f32>(source).map_err(|e| JsError::new(&e.to_string()))?;
        Ok(Playground { core: Core::new(loaded), source: source.to_string(), fonts: HashMap::new() })
    }

    /// The fonts the file asks for, as a JSON array of `{"id","name"}`: the names the page is to fetch and hand to [`Playground::set_font`].
    /// An empty array when the file lists none, or when its fonts cannot be read.
    #[cfg(feature = "dixscript")]
    pub fn font_needs_json(&self) -> String {
        match text::font_needs(&self.source) {
            Ok(needs) => text::font_needs_json(&needs),
            Err(_) => "[]".to_string(),
        }
    }

    /// Gives the bytes of a font under the name the file asked for. A later call with the same name replaces the earlier.
    pub fn set_font(&mut self, name: &str, bytes: &[u8]) {
        self.fonts.insert(name.to_string(), bytes.to_vec());
    }

    /// Builds the text of the file from the fonts given: loads them, reads the styles and spans in the file, and gives every text node its
    /// content, so the next `layout` sizes text by its real size. `size` is the em size in pixels of text with no style. Returns what
    /// building reported as a JSON array of lines; throws when no font could be loaded.
    #[cfg(feature = "dixscript")]
    pub fn build_text(&mut self, size: f32) -> Result<String, JsError> {
        match self.core.build_text(&self.source, &self.fonts, size, 0xE6ED_F3FF) {
            Ok(events) => Ok(text::lines_json(&events)),
            Err(message) => Err(JsError::new(&message)),
        }
    }

    /// Whether text was built.
    pub fn has_text(&self) -> bool {
        self.core.has_text()
    }

    /// The picture the CPU backend draws of the last layout, text included, as straight RGBA bytes for an `ImageData` (`width * height * 4`).
    /// `undefined` when no text was built or a side is 0 or above 4096.
    pub fn render_rgba(&mut self, width: u32, height: u32) -> Option<Vec<u8>> {
        self.core.render_rgba(width, height, 0)
    }

    /// What the last picture cost, as `{"glyphs","left_out","dropped"}`.
    pub fn render_info_json(&self) -> String {
        self.core.render_info_json()
    }

    /// Computes rectangles for a viewport of `width` x `height`.
    pub fn layout(&mut self, width: f32, height: f32) {
        self.core.layout(width, height);
    }

    /// The draw list for the last layout, as a JSON array.
    pub fn draw_list_json(&self) -> String {
        self.core.draw_list_json()
    }

    /// Every node with its metadata and rectangle, as a JSON array.
    pub fn describe_json(&self) -> String {
        self.core.describe_json()
    }

    /// Name of the topmost interactive node at a point, if any.
    pub fn hit_name(&self, x: f32, y: f32) -> Option<String> {
        self.core.hit_name(x, y)
    }

    /// Whether the UI claims the pointer at a point.
    pub fn claims_pointer(&self, x: f32, y: f32) -> bool {
        self.core.claims_pointer(x, y)
    }

    /// Number of nodes in the tree.
    pub fn node_count(&self) -> usize {
        self.core.node_count()
    }
}
