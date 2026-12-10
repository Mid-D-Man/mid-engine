// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text-mdix.md, section "dix.rs"
// ============================================================================
//! End to end for styled text: real `.mdix` text with QuickFuncs, through the published `dixscript` 1.0.0 crate, to resolved spans and a
//! laid out line.
#![cfg(feature = "dixscript")]

use mid_text::{layout_spans, FontId, Look, SpanDef, StyleSheet, TextStyle};
use mid_text_mdix::{fonts_from_str, rich_from_file, rich_from_str, DixError, SpanReadEvent, StyleReadEvent};

#[path = "../../mid-text/tests/synth/mod.rs"]
mod synth;
use synth::{glyph, simple_glyph, Spec};

// A font of boxes for the given characters, `advance` units wide at 1000 to the em.
fn bytes_of(chars: &str, advance: u16) -> Vec<u8> {
    let sq = vec![(50i16, 0i16, true), (50, 700, true), (550, 700, true), (550, 0, true)];
    let mut glyphs = vec![glyph(500, 0, Vec::new())];
    let mut cmap = Vec::new();
    for (i, c) in chars.chars().enumerate() {
        glyphs.push(glyph(advance, 50, simple_glyph(std::slice::from_ref(&sq))));
        cmap.push((c as u32, i as u16 + 1));
    }
    Spec::new(glyphs, cmap).build()
}

// Plain keys first, then the group arrays, and the QuickFuncs that make each style's spans.
const FILE: &str = r##"@CONFIG( version -> "1.0.0" )
@QUICKFUNCS(
  ~plain<object>(t<string>) { return { text = t } }
  ~key<object>(t<string>) { return { text = t, style = "key" } }
  ~bad<object>(t<string>) { return { text = t, style = "bad" } }
)
@DATA(
  fonts::
    { id = "body", source_ref = "body.ttf", bold = "body_bold" },
    { id = "body_bold", source_ref = "body_bold.ttf" }
  styles::
    { id = "key", color = #ffc040, bold = true, underline = true },
    { id = "bad", color = #ff4040cc, highlight = #00000080, scale = 1.5 }
  hint:: plain("Press "), key("Play"), plain(", then fix the "), bad("red"), plain(" warnings")
)
"##;

#[test]
fn a_real_file_reads_into_styles_and_spans() {
    let r = rich_from_str(FILE, &["hint"]).expect("the source compiles");
    assert!(r.styles.events.is_empty(), "{:?}", r.styles.events);
    let ids: Vec<&str> = r.styles.defs.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(ids, ["key", "bad"]);
    assert_eq!(r.styles.defs[0].color, Some(0xFFC0_40FF));
    assert!(r.styles.defs[0].bold && r.styles.defs[0].underline);
    assert_eq!((r.styles.defs[1].color, r.styles.defs[1].highlight, r.styles.defs[1].scale), (Some(0xFF40_40CC), Some(0x0000_0080), Some(1.5)));
    assert_eq!(r.spans.len(), 1);
    let (key, spans) = &r.spans[0];
    assert_eq!(key, "hint");
    assert!(spans.events.is_empty());
    let texts: Vec<(&str, Option<&str>)> = spans.spans.iter().map(|s| (s.text.as_str(), s.style.as_deref())).collect();
    assert_eq!(texts, [("Press ", None), ("Play", Some("key")), (", then fix the ", None), ("red", Some("bad")), (" warnings", None)]);
}

#[test]
fn a_key_that_the_file_does_not_have_is_an_event_for_that_key_only() {
    let r = rich_from_str(FILE, &["hint", "nope"]).unwrap();
    assert!(r.spans[0].1.events.is_empty());
    assert_eq!(r.spans[1].1.events, vec![SpanReadEvent::NoSpansList { key: "nope".to_string() }]);
}

#[test]
fn a_file_with_no_styles_list_has_an_empty_sheet() {
    let src = "@CONFIG( version -> \"1.0.0\" )\n@DATA(\n  fonts::\n    { id = \"a\", source_ref = \"a.ttf\" }\n)\n";
    let r = rich_from_str(src, &[]).unwrap();
    assert!(r.styles.defs.is_empty() && r.styles.events.is_empty() && r.spans.is_empty());
}

#[test]
fn a_style_with_a_bad_color_in_a_real_file_is_reported_and_kept() {
    let src = "@CONFIG( version -> \"1.0.0\" )\n@DATA(\n  styles::\n    { id = \"k\", color = \"red\", bold = true }\n)\n";
    let r = rich_from_str(src, &[]).unwrap();
    assert_eq!(r.styles.defs.len(), 1);
    assert!(r.styles.defs[0].bold);
    assert_eq!(r.styles.defs[0].color, None);
    assert!(matches!(&r.styles.events[..], [StyleReadEvent::BadField { field: "color", .. }]), "{:?}", r.styles.events);
}

#[test]
fn source_that_dixscript_refuses_is_an_error_and_a_missing_file_is_an_io_error() {
    assert!(matches!(rich_from_str("hello", &[]), Err(DixError::Source(_))));
    let err = rich_from_file(&std::env::temp_dir().join("mid-text-mdix-no-such-rich.mdix"), &[]).unwrap_err();
    assert!(matches!(err, DixError::Io { .. }), "{err:?}");
}

#[test]
fn a_file_reads_from_disk() {
    let dir = std::env::temp_dir().join(format!("mid-text-mdix-rich-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("text.mdix");
    std::fs::write(&path, FILE).unwrap();
    let r = rich_from_file(&path, &["hint"]).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(r.spans[0].1.spans.len(), 5);
}

// The whole path: fonts, styles and spans from one real file, resolved against the loaded fonts and laid out.
#[test]
fn fonts_styles_and_spans_of_one_file_resolve_and_lay_out() {
    let dir = std::env::temp_dir().join(format!("mid-text-mdix-rich-whole-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let chars = "Press Play,thenfixredwarnings ";
    std::fs::write(dir.join("body.ttf"), bytes_of(chars, 500)).unwrap();
    std::fs::write(dir.join("body_bold.ttf"), bytes_of(chars, 700)).unwrap();

    let load = fonts_from_str(FILE).unwrap().with_base_dir(&dir).load();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(load.messages().iter().all(|m| !m.contains("font file")), "{:?}", load.messages());
    let lib = &load.library;
    let rich = rich_from_str(FILE, &["hint"]).unwrap();
    let (sheet, events) = StyleSheet::build(&rich.styles.defs, lib);
    assert!(events.is_empty(), "{events:?}");

    let base = TextStyle::new(lib.id("body").unwrap(), 10.0);
    let (spans, events) = sheet.resolve(lib, base, Look::new(0xFFFF_FFFF), &rich.spans[0].1.spans);
    assert!(events.is_empty(), "{events:?}");
    assert_eq!(spans.len(), 5);
    // "Play" is bold: the body_bold font, orange, underlined. "red" is 1.5 times larger in the text's font, with a highlight.
    assert_eq!(spans[1].style.font, lib.id("body_bold").unwrap());
    assert_eq!((spans[1].look.color, spans[1].look.underline), (0xFFC0_40FF, true));
    assert_eq!((spans[3].style.font, spans[3].style.size), (FontId(0), 15.0));
    assert_eq!((spans[3].look.color, spans[3].look.highlight), (0xFF40_40CC, Some(0x0000_0080)));
    assert_eq!(spans[0].look, Look::new(0xFFFF_FFFF));

    let layout = layout_spans(lib.fonts(), &spans, f32::INFINITY).expect("every font is loaded");
    assert_eq!(layout.lines.len(), 1);
    // Advances: 500 units at size 10 is 5 px, 700 units is 7 px, and "red" is at size 15 (7.5 px).
    let adv: Vec<f32> = layout.glyphs.iter().map(|g| g.x_advance).collect();
    let mut expect = vec![5.0f32; 6];
    expect.extend([7.0f32; 4]);
    expect.extend(vec![5.0f32; 15]);
    assert_eq!(adv.len(), 6 + 4 + 15 + 3 + 9);
    assert_eq!(&adv[..expect.len()], &expect[..]);
    assert_eq!(&adv[25..28], &[7.5, 7.5, 7.5]);
    // The "red" span is the tallest on the line, so the box is its box: the fonts' ascent is 800 units and the line 1100, at size 15.
    assert_eq!((layout.lines[0].baseline, layout.lines[0].height), (12.0, 16.5));
}

#[test]
fn a_span_made_by_code_and_a_span_read_from_a_file_resolve_the_same() {
    let rich = rich_from_str(FILE, &["hint"]).unwrap();
    assert_eq!(rich.spans[0].1.spans[1], SpanDef::new("Play").style("key"));
}
