// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui-wasm.md, section "text.rs"
// ============================================================================
//! The playground's text with a real file and a real font: what a file asks for, building the text from the bytes a page fetched, the
//! solver told how big the text is, and the picture the CPU backend draws, checked where it was worked out.
#![cfg(feature = "dixscript")]

use std::collections::HashMap;

use mid_ui_wasm::logic::Core;
use mid_ui_wasm::text::{font_needs, font_needs_json, FontNeed, MAX_SIDE};
use serde_json::{json, Value};

const DEJAVU: &[u8] = include_bytes!("../../../apps/editor-android/assets/fonts/DejaVuSans.ttf");

// One panel with two Fit leaves: a plain text and one that names the spans `hint`. The font is a raw block the page supplies.
const FILE: &str = r##"@CONFIG( version -> "1.0.0" features -> "quickfuncs,enums,data" )
@ENUMS(
  UiAnchor { TopLeft, Top, TopRight, Left, Center, Right, BottomLeft, Bottom, BottomRight }
  UiFlow   { Stack, Row, Column }
)
@QUICKFUNCS(
  ~box<object>(_id<string>, _anchor<enum>, _flow<enum>, _width, _height, _bg, _children<array>) {
    return { id = _id, anchor = _anchor, flow = _flow, width = _width, height = _height, background = _bg, children = _children }
  }
  ~leaf<object>(_id<string>, _text<string>) { return { id = _id, text = _text, width = "fit", height = "fit" } }
  ~note<object>(_id<string>, _spans<string>) { return { id = _id, spans = _spans, width = "fit", height = "fit" } }
  ~plain<object>(t<string>) { return { text = t } }
  ~key<object>(t<string>) { return { text = t, style = "key" } }
)
@DATA(
  fonts::
    { id = "ui", source_raw = "DejaVuSans" }
  styles::
    { id = "key", color = #ffc040, underline = true }
  root::
    box("panel", UiAnchor.TopLeft, UiFlow.Column, 300, 120, #204060, [
      leaf("title", "Hello"),
      note("hint", "hint")
    ])
  hint:: plain("Press "), key("Esc"), plain(" to pause")
)
"##;

fn core(src: &str) -> Core {
    Core::new(mid_ui_mxui::load_str::<f32>(src).expect("the file loads"))
}

fn fonts() -> HashMap<String, Vec<u8>> {
    HashMap::from([("DejaVuSans".to_string(), DEJAVU.to_vec())])
}

fn node(core: &Core, id: &str) -> Value {
    let all: Value = serde_json::from_str(&core.describe_json()).unwrap();
    all.as_array().unwrap().iter().find(|n| n["id"] == id).cloned().unwrap_or_else(|| panic!("no node {id}"))
}

fn px(rgba: &[u8], w: u32, x: u32, y: u32) -> u32 {
    let i = ((y * w + x) * 4) as usize;
    u32::from_be_bytes([rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]])
}

fn count(rgba: &[u8], color: u32) -> usize {
    rgba.chunks_exact(4).filter(|p| u32::from_be_bytes([p[0], p[1], p[2], p[3]]) == color).count()
}

#[test]
fn a_file_says_which_fonts_it_wants_and_by_what_name() {
    assert_eq!(font_needs(FILE).unwrap(), vec![FontNeed { id: "ui".to_string(), name: "DejaVuSans".to_string() }]);
    // A font by path is asked for by the path as written.
    let by_path = FILE.replace("source_raw = \"DejaVuSans\"", "source_ref = \"fonts/DejaVuSans.ttf\"");
    assert_eq!(font_needs(&by_path).unwrap()[0].name, "fonts/DejaVuSans.ttf");
    let json: Value = serde_json::from_str(&font_needs_json(&font_needs(FILE).unwrap())).unwrap();
    assert_eq!(json, json!([{ "id": "ui", "name": "DejaVuSans" }]));
    assert_eq!(font_needs_json(&[]), "[]");
    let two = [FontNeed { id: "a".to_string(), name: "x.ttf".to_string() }, FontNeed { id: "b".to_string(), name: "y".to_string() }];
    assert_eq!(font_needs_json(&two), r#"[{"id":"a","name":"x.ttf"},{"id":"b","name":"y"}]"#);
    assert!(font_needs("hello").is_err());
    assert_eq!(font_needs("@CONFIG( version -> \"1.0.0\" )\n@DATA(\n  a = 1\n)\n").unwrap(), vec![]);
}

#[test]
fn without_text_the_solver_is_told_text_has_no_size_and_with_it_the_real_size() {
    let mut c = core(FILE);
    c.layout(400.0, 200.0);
    let before = node(&c, "title");
    assert_eq!(before["w"], 0.0, "no measure: a Fit leaf is as big as nothing");

    let events = c.build_text(FILE, &fonts(), 24.0, 0xE6EDF3FF).expect("the font loads");
    assert!(events.is_empty(), "{events:?}");
    assert!(c.has_text());
    c.layout(400.0, 200.0);
    let title = node(&c, "title");
    let hint = node(&c, "hint");
    let (w, h) = (title["w"].as_f64().unwrap(), title["h"].as_f64().unwrap());
    // "Hello" at 24 pixels is about 50 pixels wide and 28 high in DejaVu; only the neighborhood is pinned here, the exact numbers are
    // the font's.
    assert!((40.0..70.0).contains(&w), "{w}");
    assert!((24.0..34.0).contains(&h), "{h}");
    // The hint is under the title in the column, and as high as one line of its tallest span (all 24 pixels here).
    assert_eq!(hint["y"].as_f64().unwrap(), title["y"].as_f64().unwrap() + h);
    assert!((hint["w"].as_f64().unwrap() - 0.0) > 100.0, "{hint}");
}

#[test]
fn the_picture_has_the_panel_the_text_and_the_styles_where_they_belong() {
    let mut c = core(FILE);
    c.build_text(FILE, &fonts(), 24.0, 0xE6EDF3FF).unwrap();
    c.layout(400.0, 200.0);
    let (w, h) = (400u32, 200u32);
    let rgba = c.render_rgba(w, h, 0).expect("a picture");
    assert_eq!(rgba.len(), (w * h * 4) as usize);
    // The panel is 300 by 120 at the corner; outside it the picture is transparent, and its own corner is the panel's color.
    assert_eq!(px(&rgba, w, 350, 150) >> 24 & 0xFF, 0, "outside the panel nothing is drawn");
    assert_eq!(px(&rgba, w, 299, 119), 0x204060FF);
    assert_eq!(px(&rgba, w, 10, 110), 0x204060FF, "below the text the panel shows");
    // Text in the base color, and the key span in its own color; the panel's blue is still the most common color.
    assert!(count(&rgba, 0xE6EDF3FF) > 10, "white text pixels: {}", count(&rgba, 0xE6EDF3FF));
    assert!(count(&rgba, 0xFFC040FF) > 3, "orange pixels of the styled span: {}", count(&rgba, 0xFFC040FF));
    assert!(count(&rgba, 0x204060FF) > 10_000);
    let info: Value = serde_json::from_str(&c.render_info_json()).unwrap();
    // "Hello" is five glyphs and "Press Esc to pause" eighteen, spaces included.
    assert_eq!(info, json!({ "glyphs": 23, "left_out": 0, "dropped": 0 }));
}

#[test]
fn a_picture_is_drawn_again_after_the_viewport_changes() {
    let mut c = core(FILE);
    c.build_text(FILE, &fonts(), 24.0, 0xE6EDF3FF).unwrap();
    c.layout(400.0, 200.0);
    let a = c.render_rgba(400, 200, 0).unwrap();
    c.layout(400.0, 200.0);
    let b = c.render_rgba(400, 200, 0).unwrap();
    assert_eq!(a, b, "the same layout draws the same picture");
    c.layout(320.0, 160.0);
    let small = c.render_rgba(320, 160, 0).unwrap();
    assert_eq!(small.len(), 320 * 160 * 4);
}

#[test]
fn a_background_color_is_opaque_under_everything() {
    let mut c = core(FILE);
    c.build_text(FILE, &fonts(), 24.0, 0xE6EDF3FF).unwrap();
    c.layout(400.0, 200.0);
    let rgba = c.render_rgba(400, 200, 0x102030FF).unwrap();
    assert_eq!(px(&rgba, 400, 350, 150), 0x102030FF);
}

#[test]
fn sides_out_of_range_draw_nothing() {
    let mut c = core(FILE);
    c.build_text(FILE, &fonts(), 24.0, 0xE6EDF3FF).unwrap();
    c.layout(400.0, 200.0);
    for (w, h) in [(0, 10), (10, 0), (MAX_SIDE + 1, 10), (10, MAX_SIDE + 1)] {
        assert_eq!(c.render_rgba(w, h, 0), None, "{w} {h}");
    }
    assert_eq!(c.render_rgba(1, 1, 0).unwrap().len(), 4);
    // The largest side is allowed.
    assert_eq!(c.render_rgba(MAX_SIDE, 1, 0).unwrap().len(), (MAX_SIDE * 4) as usize);
    assert_eq!(c.render_rgba(1, MAX_SIDE, 0).unwrap().len(), (MAX_SIDE * 4) as usize);
}

#[test]
fn translucent_pixels_come_out_as_straight_alpha_for_image_data() {
    // The surface is premultiplied, so a half transparent red is (128, 0, 0, 128) in it; ImageData wants (255, 0, 0, 128).
    let src = FILE.replace("#204060", "#ff000080");
    let mut c = core(&src);
    c.build_text(&src, &fonts(), 24.0, 0xE6EDF3FF).unwrap();
    c.layout(400.0, 200.0);
    let rgba = c.render_rgba(400, 200, 0).unwrap();
    assert_eq!(px(&rgba, 400, 299, 119), 0xFF000080);
    assert_eq!(px(&rgba, 400, 350, 150), 0, "outside the panel still nothing");
}

#[test]
fn a_font_the_page_did_not_fetch_is_an_error_naming_the_problem_and_leaves_the_core_without_text() {
    let mut c = core(FILE);
    let err = c.build_text(FILE, &HashMap::new(), 24.0, 0xFFFFFFFF).unwrap_err();
    assert!(err.starts_with("no font could be loaded"), "{err}");
    assert!(err.contains("ui"), "names the font: {err}");
    assert!(!c.has_text());
    // Bytes that are not a font are the same.
    let junk = HashMap::from([("DejaVuSans".to_string(), b"not a font".to_vec())]);
    assert!(c.build_text(FILE, &junk, 24.0, 0xFFFFFFFF).unwrap_err().starts_with("no font could be loaded"));
    assert!(!c.has_text());
}

#[test]
fn a_file_with_no_fonts_cannot_have_text_built() {
    // No `fonts` list at all: the reader's own line says so.
    let none = FILE.replace("  fonts::\n    { id = \"ui\", source_raw = \"DejaVuSans\" }\n", "");
    let mut c = core(&none);
    let err = c.build_text(&none, &fonts(), 24.0, 0xFFFFFFFF).unwrap_err();
    assert!(err.starts_with("no font could be loaded: no 'fonts' list was found"), "{err}");
    assert!(!c.has_text());
    // An empty list is a list: nothing to report but that there is nothing.
    let empty = FILE.replace("  fonts::\n    { id = \"ui\", source_raw = \"DejaVuSans\" }\n", "  fonts = []\n");
    let mut c = core(&empty);
    assert_eq!(c.build_text(&empty, &fonts(), 24.0, 0xFFFFFFFF).unwrap_err(), "no font could be loaded: the file lists no fonts");
}

#[test]
fn problems_in_the_file_come_back_as_lines_and_the_text_is_still_built() {
    let src = FILE.replace("note(\"hint\", \"hint\")", "note(\"hint\", \"nope\")");
    let mut c = core(&src);
    let events = c.build_text(&src, &fonts(), 24.0, 0xFFFFFFFF).unwrap();
    assert!(events.iter().any(|e| e.contains("no list of spans under 'nope'")), "{events:?}");
    assert!(c.has_text());
    c.layout(400.0, 200.0);
    assert_eq!(node(&c, "hint")["w"], 0.0, "a node without content has no text size");
}

#[test]
fn a_font_by_path_is_found_by_the_path_as_written() {
    let src = FILE.replace("source_raw = \"DejaVuSans\"", "source_ref = \"fonts/DejaVuSans.ttf\"");
    let mut c = core(&src);
    let by_path = HashMap::from([("fonts/DejaVuSans.ttf".to_string(), DEJAVU.to_vec())]);
    let events = c.build_text(&src, &by_path, 24.0, 0xE6EDF3FF).unwrap();
    assert!(events.is_empty(), "{events:?}");
    c.layout(400.0, 200.0);
    assert!(node(&c, "title")["w"].as_f64().unwrap() > 40.0);
}

// The example the playground offers (`text.mxui`), held to what it says: it loads, builds with the real font and no problems, wraps its
// paragraph, and every style it defines can be seen in the picture.
const EXAMPLE: &str = include_str!("../../../crates/mid-ui-mxui/examples/text.mxui");

#[test]
fn the_shipped_example_builds_wraps_and_shows_every_style() {
    let mut c = core(EXAMPLE);
    assert_eq!(font_needs(EXAMPLE).unwrap(), vec![FontNeed { id: "ui".to_string(), name: "DejaVuSans".to_string() }]);
    let events = c.build_text(EXAMPLE, &fonts(), 14.0, 0xE6EDF3FF).expect("the example builds");
    assert!(events.is_empty(), "{events:?}");
    c.layout(420.0, 240.0);

    // The paragraph is 380 wide and wraps: several lines, so it is much taller than one.
    let body = node(&c, "body");
    assert_eq!(body["w"], 380.0);
    let h = body["h"].as_f64().unwrap();
    assert!(h > 50.0, "a wrapped paragraph is more than one line high: {h}");
    // A leaf that sizes itself to its text is one line high. (The first real run of the module drew "Engine text" and the footer on two
    // lines: padding added to the measured width and taken off again came back a hair narrower and the last word wrapped.)
    let (heading_h, footer_h) = (node(&c, "heading")["h"].as_f64().unwrap(), node(&c, "footer")["h"].as_f64().unwrap());
    assert!((30.0..45.0).contains(&heading_h), "heading is one line of 22.4 pixels plus padding: {heading_h}");
    assert!((18.0..28.0).contains(&footer_h), "footer is one line of 11.9 pixels plus padding: {footer_h}");
    // Everything is inside the panel, in the order of the column.
    let (heading, hint, footer) = (node(&c, "heading"), node(&c, "hint"), node(&c, "footer"));
    assert!(heading["y"].as_f64().unwrap() < hint["y"].as_f64().unwrap());
    assert!(hint["y"].as_f64().unwrap() < body["y"].as_f64().unwrap());
    assert!(body["y"].as_f64().unwrap() < footer["y"].as_f64().unwrap());
    let bottom = footer["y"].as_f64().unwrap() + footer["h"].as_f64().unwrap();
    assert!(bottom <= 240.0 - 12.0, "the footer fits inside the panel's padding: {bottom}");

    let (w, hh) = (420u32, 240u32);
    let rgba = c.render_rgba(w, hh, 0).unwrap();
    let info: Value = serde_json::from_str(&c.render_info_json()).unwrap();
    assert_eq!(info["left_out"], 0);
    assert_eq!(info["dropped"], 0);
    assert!(info["glyphs"].as_u64().unwrap() > 150, "{info}");
    // The panel, the base text color, and a pixel of each style's own color (the highlight is behind `several`).
    assert!(count(&rgba, 0x161B22FF) > 20_000, "panel: {}", count(&rgba, 0x161B22FF));
    for (name, color) in [("base", 0xE6EDF3FF), ("key", 0xFFC040FF), ("bad", 0xFF7B72FF), ("big", 0xFFFFFFFF), ("dim and gone", 0x8B949EFF)] {
        assert!(count(&rgba, color) > 3, "{name} {color:08X}: {}", count(&rgba, color));
    }
    // The highlight (a translucent red over the panel) is a color of its own, and there is some of it.
    let highlighted = rgba.chunks_exact(4).filter(|p| p[0] > 0x22 && p[0] < 0x70 && p[1] < 0x30 && p[2] < 0x30 && p[3] == 255).count();
    assert!(highlighted > 100, "highlight pixels: {highlighted}");
    // Outside the panel (420 by 240 is the panel) there is nothing to see: the last pixel is the panel's.
    assert_eq!(px(&rgba, w, w - 1, hh - 1), 0x161B22FF);
}

#[test]
fn text_with_a_size_that_cannot_be_drawn_is_counted_as_dropped_and_draws_no_glyphs() {
    // A base size of nothing is no size, and every span of the file has it. A leaf that sizes itself to such text has no room and so no
    // content in the draw list (nothing to drop or draw); a leaf with a size of its own has room, its span is left out of the picture and
    // counted, and the page can say so.
    let src = FILE.replacen("text = _text, width = \"fit\", height = \"fit\"", "text = _text, width = 100, height = 30", 1);
    let mut c = core(&src);
    c.build_text(&src, &fonts(), 0.0, 0xE6EDF3FF).expect("the fonts load, the size is only used for drawing");
    c.layout(400.0, 200.0);
    let rgba = c.render_rgba(400, 200, 0).unwrap();
    let info: Value = serde_json::from_str(&c.render_info_json()).unwrap();
    assert_eq!(info, json!({ "glyphs": 0, "left_out": 0, "dropped": 1 }), "the fixed leaf's one span; the Fit leaves have no room");
    assert_eq!(px(&rgba, 400, 299, 119), 0x204060FF, "the panel is still drawn");
}
