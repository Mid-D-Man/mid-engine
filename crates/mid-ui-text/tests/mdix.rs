// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui-text.md, section "mdix.rs"
// ============================================================================
//! One real `.mdix` file, through the published `dixscript` 1.0.0 crate, into a book: the tree, the fonts, the styles and the spans of one
//! text, solved with the book as the measure and drawn to pixels, and every way the file can be wrong.
#![cfg(feature = "mdix")]

mod common;

use common::*;
use mid_math::Color32;
use mid_paint_cpu::paint::PaintView;
use mid_paint_cpu::render_with_text;
use mid_paint_cpu::text::TextContext;
use mid_raster::{Canvas, Surface};
use mid_text::FontId;
use mid_text_mdix::fonts_from_str;
use mid_ui::{draw, layout, Size};
use mid_ui_mxui::{load_str, Loaded};
use mid_ui_text::{attach, Base, TextBook};

// A panel with two Fit leaves: a plain text, and one that names the spans `hint`. Plain keys come first and every group array after them.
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
    { id = "box", source_raw = "box" }
  styles::
    { id = "key", color = #00ff00, scale = 2 }
  root::
    box("panel", UiAnchor.TopLeft, UiFlow.Column, 120, 80, #0000ff, [
      leaf("title", "ab"),
      note("hint", "hint")
    ])
  hint:: plain("a"), key("b")
)
"##;

fn base() -> Base {
    Base { font: FontId(0), size: 10.0, color: 0xFFFF_FFFF }
}

// Fonts of boxes ten pixels wide for the letters, supplied by the host as the file's raw block `box`.
fn setup(src: &str) -> (Loaded<f32>, TextBook, Vec<String>) {
    let load = fonts_from_str(src).unwrap().with_raw("box", box_font("abcdefghijklmnopqrstuvwxyz", 1000)).load();
    assert!(load.messages().is_empty(), "{:?}", load.messages());
    let mut loaded: Loaded<f32> = load_str(src).expect("the tree loads");
    let (book, events) = attach(&mut loaded, src, load.library, base()).expect("the text data reads");
    (loaded, book, events)
}

fn pixel(bytes: &[u8], w: u32, x: u32, y: u32) -> u32 {
    let i = ((y * w + x) * 4) as usize;
    u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]])
}

#[test]
fn a_file_gives_every_text_node_its_content_and_no_problems() {
    let (loaded, book, events) = setup(FILE);
    assert!(events.is_empty(), "{events:?}");
    assert_eq!(book.len(), 2);
    let title = loaded.names["title"];
    let hint = loaded.names["hint"];
    let (kt, kh) = (loaded.tree.content(title).unwrap(), loaded.tree.content(hint).unwrap());
    assert_eq!((kt, kh), (mid_ui::ContentKey(0), mid_ui::ContentKey(1)), "keys are given in paint order");
    assert_eq!(loaded.tree.content(loaded.names["panel"]), None, "a container has none");
    // The plain text is one span in the base style; the list is two spans, the second styled.
    let plain = book.spans(kt).unwrap();
    assert_eq!((plain.len(), plain[0].text.as_str(), plain[0].style.size, plain[0].look.color), (1, "ab", 10.0, 0xFFFF_FFFF));
    let spans = book.spans(kh).unwrap();
    assert_eq!(spans.len(), 2);
    assert_eq!((spans[0].text.as_str(), spans[0].style.size, spans[0].look.color), ("a", 10.0, 0xFFFF_FFFF));
    assert_eq!((spans[1].text.as_str(), spans[1].style.size, spans[1].look.color), ("b", 20.0, 0x00FF_00FF));
}

#[test]
fn the_file_is_solved_with_the_book_as_the_measure_and_drawn_where_the_numbers_say() {
    let (mut loaded, book, events) = setup(FILE);
    assert!(events.is_empty());
    layout::compute_with(&mut loaded.tree, Size::new(120.0, 80.0), &book);
    let rect = |name: &str| {
        let r = loaded.tree.rect(loaded.names[name]).unwrap();
        (r.x, r.y, r.w, r.h)
    };
    // "ab" is two letters of ten pixels on a line of 11. The list is a letter of 10 and one of 20 pixels, in a line 16 above the baseline
    // and 6 below, one under the other down the column.
    assert_eq!(rect("title"), (0.0, 0.0, 20.0, 11.0));
    assert_eq!(rect("hint"), (0.0, 11.0, 30.0, 22.0));

    let mut cmds = Vec::new();
    draw::build_draw_list(&loaded.tree, &mut cmds);
    let out = book.paint(&cmds);
    assert_eq!((out.dropped, out.skipped), (0, 0));

    let (w, h) = (120u32, 80u32);
    let mut s = Surface::new(w, h);
    s.as_mut().clear(Color32::from_u32_rgba(0));
    let mut ctx = TextContext::new(book.fonts().clone());
    let report = {
        let mut c = Canvas::new(s.as_mut());
        render_with_text(&mut c, &PaintView { items: &out.items, glyphs: &out.glyphs }, &mut ctx)
    };
    assert_eq!(report.glyphs, 4);
    let px = s.bytes();
    let (white, green, blue) = (0xFFFF_FFFF, 0x00FF_00FF, 0x0000_FFFF);
    // The title: the baseline is 8 down, so its boxes cover rows 1 to 7, 'a' in columns 0 to 9 and 'b' in 10 to 19.
    assert_eq!(pixel(px, w, 5, 4), white);
    assert_eq!(pixel(px, w, 15, 4), white);
    assert_eq!(pixel(px, w, 25, 4), blue, "past the text the panel shows");
    // The list begins at row 11 and its baseline is 16 below that, 27. 'a' (10 pixels) covers rows 20 to 26 and 'b' (20 pixels, in green)
    // columns 10 to 29 and rows 13 to 26.
    assert_eq!(pixel(px, w, 5, 23), white);
    assert_eq!(pixel(px, w, 5, 14), blue, "above the small letter the panel shows");
    assert_eq!(pixel(px, w, 20, 20), green);
    assert_eq!(pixel(px, w, 20, 14), green);
    assert_eq!(pixel(px, w, 35, 20), blue);
}

#[test]
fn nodes_that_name_one_list_share_it() {
    let src = FILE.replace("leaf(\"title\", \"ab\")", "note(\"title\", \"hint\")");
    let (loaded, book, events) = setup(&src);
    assert!(events.is_empty(), "{events:?}");
    assert_eq!(book.len(), 1, "one list, one entry");
    assert_eq!(loaded.tree.content(loaded.names["title"]), loaded.tree.content(loaded.names["hint"]));
}

#[test]
fn a_node_that_names_a_list_the_file_does_not_have_keeps_no_content_and_is_reported() {
    let src = FILE.replace("note(\"hint\", \"hint\")", "note(\"hint\", \"nope\")");
    let (loaded, book, events) = setup(&src);
    assert_eq!(loaded.tree.content(loaded.names["hint"]), None);
    assert!(loaded.tree.content(loaded.names["title"]).is_some(), "the others are untouched");
    assert_eq!(book.len(), 1);
    assert_eq!(
        events,
        vec!["no list of spans under 'nope'".to_string(), "node 'hint': no list of spans under 'nope'; the node has no content".to_string()]
    );
}

#[test]
fn a_node_with_no_id_is_called_unnamed_in_what_is_reported() {
    let anon = "~anon<object>(_spans<string>) { return { spans = _spans, width = \"fit\", height = \"fit\" } }\n  ~plain<object>";
    let src = FILE.replace("~plain<object>", anon).replace("note(\"hint\", \"hint\")", "anon(\"nope\")");
    let (_, _, events) = setup(&src);
    assert!(events.contains(&"node '(unnamed)': no list of spans under 'nope'; the node has no content".to_string()), "{events:?}");
}

#[test]
fn a_key_that_is_not_a_list_is_reported_and_its_node_keeps_no_content() {
    let src = FILE.replace("  hint:: plain(\"a\"), key(\"b\")\n", "").replace("@DATA(\n", "@DATA(\n  hint = 5\n");
    let (loaded, _, events) = setup(&src);
    assert_eq!(loaded.tree.content(loaded.names["hint"]), None);
    assert!(events.iter().any(|e| e.contains("'hint' is a int")), "{events:?}");
    assert!(events.iter().any(|e| e.starts_with("node 'hint'")), "{events:?}");
}

#[test]
fn problems_in_the_styles_list_are_returned_too() {
    let dup = FILE.replace("    { id = \"key\", color = #00ff00, scale = 2 }", "    { id = \"key\", color = #00ff00, scale = 2 },\n    { id = \"key\", color = #ff0000 }");
    let (_, _, events) = setup(&dup);
    assert_eq!(events, vec!["style 'key' is defined twice; the first is kept".to_string()]);
    let typo = FILE.replace("scale = 2 }", "scale = 2, colour = #ffffff }");
    let (_, _, events) = setup(&typo);
    assert_eq!(events, vec!["style 'key': unknown field 'colour'".to_string()]);
}

#[test]
fn a_style_the_file_does_not_have_is_reported_and_the_span_takes_the_base_style() {
    let src = FILE.replace("~key<object>(t<string>) { return { text = t, style = \"key\" } }", "~key<object>(t<string>) { return { text = t, style = \"nokey\" } }");
    let (loaded, book, events) = setup(&src);
    assert!(events.iter().any(|e| e.contains("'nokey'")), "{events:?}");
    let spans = book.spans(loaded.tree.content(loaded.names["hint"]).unwrap()).unwrap();
    assert_eq!((spans[1].style.size, spans[1].look.color), (10.0, 0xFFFF_FFFF));
}

#[test]
fn a_node_with_no_text_and_no_spans_has_no_content_and_an_empty_text_is_content_of_no_size() {
    let src = FILE.replace("leaf(\"title\", \"ab\")", "leaf(\"title\", \"\")");
    let (mut loaded, book, events) = setup(&src);
    assert!(events.is_empty());
    layout::compute_with(&mut loaded.tree, Size::new(120.0, 80.0), &book);
    let r = loaded.tree.rect(loaded.names["title"]).unwrap();
    assert_eq!((r.w, r.h), (0.0, 11.0), "no letters, but a line is a line");
    assert_eq!(loaded.tree.content(loaded.names["panel"]), None);
}

#[test]
fn a_file_with_no_text_data_at_all_attaches_without_error() {
    let src = "@CONFIG( version -> \"1.0.0\" features -> \"quickfuncs,data\" )\n@QUICKFUNCS(\n  ~box<object>(_id<string>) { return { id = _id, width = 10, height = 10 } }\n)\n@DATA(\n  root:: box(\"only\")\n)\n";
    let mut loaded: Loaded<f32> = load_str(src).unwrap();
    let (book, events) = attach(&mut loaded, src, library(100), base()).unwrap();
    assert!(book.is_empty() && events.is_empty());
}

#[test]
fn source_dixscript_refuses_is_an_error() {
    let mut loaded: Loaded<f32> = load_str(FILE).unwrap();
    assert!(attach(&mut loaded, "hello", library(100), base()).is_err());
}

// ---- alignment: a button is centered unless the file says otherwise ----

// A column of buttons and labels. Each node is 100 by 31 and holds a plain text "a" (a box ten pixels wide) in the base style. `UiKind`
// and `UiAnchor` values go in as parameters, since an enum value is not visible inside a QuickFunc body.
const ALIGNED: &str = r##"@CONFIG( version -> "1.0.0" features -> "quickfuncs,enums,data" )
@ENUMS(
  UiKind   { Label, Button }
  UiAnchor { TopLeft, Top, TopRight, Left, Center, Right, BottomLeft, Bottom, BottomRight }
  UiFlow   { Stack, Row, Column }
)
@QUICKFUNCS(
  ~box<object>(_id<string>, _anchor<enum>, _flow<enum>, _width, _height, _children<array>) {
    return { id = _id, anchor = _anchor, flow = _flow, width = _width, height = _height, children = _children }
  }
  ~node<object>(_id<string>, _kind<enum>, _text<string>) { return { id = _id, kind = _kind, text = _text, width = 100, height = 31 } }
  ~placed<object>(_id<string>, _kind<enum>, _align<enum>, _text<string>) { return { id = _id, kind = _kind, align = _align, text = _text, width = 100, height = 31 } }
  ~bare<object>(_id<string>, _text<string>) { return { id = _id, text = _text, width = 100, height = 31 } }
  ~spans_of<object>(_id<string>, _align<enum>, _spans<string>) { return { id = _id, align = _align, spans = _spans, width = 100, height = 31 } }
  ~plain<object>(t<string>) { return { text = t } }
)
@DATA(
  fonts::
    { id = "box", source_raw = "box" }
  root::
    box("column", UiAnchor.TopLeft, UiFlow.Column, 100, 200, [
      node("button", UiKind.Button, "a"),
      node("label", UiKind.Label, "a"),
      bare("bare", "a"),
      placed("right_button", UiKind.Button, UiAnchor.Right, "a"),
      placed("centered_label", UiKind.Label, UiAnchor.Center, "a"),
      placed("corner_label", UiKind.Label, UiAnchor.BottomRight, "a"),
      spans_of("near", UiAnchor.TopLeft, "same"),
      spans_of("far", UiAnchor.BottomRight, "same"),
      spans_of("far_too", UiAnchor.BottomRight, "same")
    ])
  same:: plain("a")
)
"##;

fn align_of_node(src: &str, name: &str) -> Option<mid_text::Align> {
    let (loaded, book, events) = setup(src);
    assert!(events.is_empty(), "{events:?}");
    let key = loaded.tree.content(loaded.names[name])?;
    book.align(key)
}

#[test]
fn a_button_is_centered_and_everything_else_starts_at_the_top_left_unless_the_file_says_otherwise() {
    use mid_text::Align;
    assert_eq!(align_of_node(ALIGNED, "button"), Some(Align::CENTER), "a Button kind centers its text");
    assert_eq!(align_of_node(ALIGNED, "label"), Some(Align::START), "a Label kind does not");
    assert_eq!(align_of_node(ALIGNED, "bare"), Some(Align::START), "a node with no kind does not");
    // What the node says beats the default of its kind, in either direction.
    assert_eq!(align_of_node(ALIGNED, "right_button"), Some(Align::new(1.0, 0.5)));
    assert_eq!(align_of_node(ALIGNED, "centered_label"), Some(Align::CENTER));
    assert_eq!(align_of_node(ALIGNED, "corner_label"), Some(Align::new(1.0, 1.0)));
}

#[test]
fn every_anchor_is_an_alignment_and_the_corners_are_the_ends() {
    use mid_text::Align;
    use mid_ui::Anchor;
    let table = [
        (Anchor::TopLeft, (0.0, 0.0)),
        (Anchor::Top, (0.5, 0.0)),
        (Anchor::TopRight, (1.0, 0.0)),
        (Anchor::Left, (0.0, 0.5)),
        (Anchor::Center, (0.5, 0.5)),
        (Anchor::Right, (1.0, 0.5)),
        (Anchor::BottomLeft, (0.0, 1.0)),
        (Anchor::Bottom, (0.5, 1.0)),
        (Anchor::BottomRight, (1.0, 1.0)),
    ];
    for (anchor, (h, v)) in table {
        assert_eq!(mid_ui_text::align_of(anchor), Align::new(h, v), "{anchor:?}");
    }
}

#[test]
fn nodes_share_a_span_list_only_when_they_align_it_the_same_way() {
    let (loaded, book, events) = setup(ALIGNED);
    assert!(events.is_empty(), "{events:?}");
    let key = |n: &str| loaded.tree.content(loaded.names[n]).unwrap();
    assert_ne!(key("near"), key("far"), "one list, two alignments: two entries");
    assert_eq!(key("far"), key("far_too"), "one list, one alignment: shared");
    assert_eq!(book.spans(key("near")).unwrap()[0].text, "a");
    assert_eq!(book.align(key("far")), Some(mid_text::Align::new(1.0, 1.0)));
    // Six plain texts and two entries for the list.
    assert_eq!(book.len(), 6 + 2);
}

#[test]
fn a_file_with_a_button_is_drawn_with_its_text_in_the_middle_and_the_label_at_the_corner() {
    let (mut loaded, book, events) = setup(ALIGNED);
    assert!(events.is_empty(), "{events:?}");
    layout::compute_with(&mut loaded.tree, Size::new(100.0, 400.0), &book);
    let rect = |n: &str| {
        let r = loaded.tree.rect(loaded.names[n]).unwrap();
        (r.x, r.y, r.w, r.h)
    };
    // Nodes are 100 by 31 in a column: the button is the first, the label the second.
    assert_eq!(rect("button"), (0.0, 0.0, 100.0, 31.0));
    assert_eq!(rect("label"), (0.0, 31.0, 100.0, 31.0));

    let mut cmds = Vec::new();
    draw::build_draw_list(&loaded.tree, &mut cmds);
    let out = book.paint(&cmds);
    assert_eq!((out.dropped, out.skipped), (0, 0));
    let (w, h) = (100u32, 200u32);
    let mut s = Surface::new(w, h);
    s.as_mut().clear(Color32::from_u32_rgba(0));
    let mut ctx = TextContext::new(book.fonts().clone());
    {
        let mut c = Canvas::new(s.as_mut());
        render_with_text(&mut c, &PaintView { items: &out.items, glyphs: &out.glyphs }, &mut ctx);
    }
    let px = s.bytes();
    let white = 0xFFFF_FFFF;
    // The button: a letter ten wide and seven high on a line 11 high, in 100 by 31. Centered: columns 45 to 54, 10 down so rows 11 to 17.
    assert_eq!(pixel(px, w, 50, 14), white);
    assert_eq!((pixel(px, w, 44, 14), pixel(px, w, 55, 14), pixel(px, w, 50, 10), pixel(px, w, 50, 18)), (0, 0, 0, 0));
    // The label starts at the corner of its box (31 down): columns 0 to 9, rows 32 to 38 (the baseline is 8 below the top).
    assert_eq!(pixel(px, w, 5, 35), white);
    assert_eq!((pixel(px, w, 10, 35), pixel(px, w, 5, 40), pixel(px, w, 5, 31)), (0, 0, 0));
    // The button on the right: right aligned, so columns 90 to 99, and vertically centered like the button above (box starts at 93).
    assert_eq!(pixel(px, w, 95, 93 + 14), white);
    assert_eq!((pixel(px, w, 89, 93 + 14), pixel(px, w, 50, 93 + 14)), (0, 0));
    // The label in the corner: bottom right of its box, which starts at 155. The line is 11 high in 31, so it moves down 20, the baseline is
    // 155 + 20 + 8 and the letter covers rows 176 to 182, in columns 90 to 99.
    assert_eq!(pixel(px, w, 95, 155 + 20 + 4), white);
    assert_eq!((pixel(px, w, 89, 155 + 20 + 4), pixel(px, w, 95, 155 + 10)), (0, 0));
}
