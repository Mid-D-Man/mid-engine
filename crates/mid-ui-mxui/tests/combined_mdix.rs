// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui-mxui.md, section "dix.rs"
// ============================================================================
//! One `.mdix` file, two readers: the UI tree of the real fixture and the fonts, styles and spans of `mid-text-mdix`, in the same text.
//!
//! The maintainer's rule (2026-12-10) is one format: the UI tree, the fonts, the styles and the styled text are all `.mdix`, and a file
//! may hold any of them. This pins what that needs of DixScript 1.0.0: each reader takes its own keys and ignores the others, the span
//! QuickFuncs share the fixture's `@QUICKFUNCS` section, and the text groups can stand before or after `root::`.
#![cfg(feature = "dixscript")]

use mid_text::{FontSource, SpanDef};
use mid_text_mdix::{fonts_from_str, rich_from_str};
use mid_ui_mxui::{load_str, Loaded};

const REAL: &str = include_str!("fixtures/real.mxui");

// The QuickFuncs that make the spans: one for each style, and `plain` for the pieces without one (a group array holds one type).
const SPAN_QUICKFUNCS: &str = "  ~plain<object>(t<string>) { return { text = t } }\n  ~key<object>(t<string>) { return { text = t, style = \"key\" } }\n";

// The text groups. The fixture's `hint` node says "Press Esc to pause"; the span list says the same words in three pieces.
const TEXT_GROUPS: &str = "  fonts::\n    { id = \"body\", source_ref = \"fonts/DejaVuSans.ttf\" }\n  styles::\n    { id = \"key\", color = #ffc040, bold = true }\n  hint:: plain(\"Press \"), key(\"Esc\"), plain(\" to pause\")\n";

// The fixture with the text added. Panics when the fixture no longer has the shape this relies on, so a change to it is seen here.
fn combined(text_before_root: bool) -> String {
    let end_of_quickfuncs = ")\n\n@DATA(";
    assert_eq!(REAL.matches(end_of_quickfuncs).count(), 1, "the fixture's @QUICKFUNCS section no longer ends where this test expects");
    let with_funcs = REAL.replacen(end_of_quickfuncs, &format!("\n{SPAN_QUICKFUNCS}{end_of_quickfuncs}"), 1);
    if text_before_root {
        assert_eq!(with_funcs.matches("  root::").count(), 1, "the fixture's root list moved");
        with_funcs.replacen("  root::", &format!("{TEXT_GROUPS}\n  root::"), 1)
    } else {
        let close = with_funcs.rfind(')').expect("the fixture's @DATA section is closed");
        format!("{}{}{}", &with_funcs[..close], TEXT_GROUPS, &with_funcs[close..])
    }
}

fn check(src: &str, label: &str) {
    let plain: Loaded<f32> = load_str(REAL).expect("the fixture loads on its own");
    let both: Loaded<f32> = load_str(src).unwrap_or_else(|e| panic!("{label}: the UI tree no longer loads with the text data beside it: {e}"));
    assert_eq!(both.tree.len(), plain.tree.len(), "{label}");
    assert_eq!(both.names.len(), plain.names.len(), "{label}");

    let fonts = fonts_from_str(src).unwrap_or_else(|e| panic!("{label}: {e}"));
    assert!(fonts.read_events().is_empty(), "{label}: {:?}", fonts.read_events());
    assert_eq!(fonts.defs().len(), 1, "{label}");
    assert_eq!(fonts.defs()[0].id, "body");
    assert_eq!(fonts.defs()[0].source, FontSource::Path("fonts/DejaVuSans.ttf".to_string()));

    let rich = rich_from_str(src, &["hint"]).unwrap_or_else(|e| panic!("{label}: {e}"));
    assert!(rich.styles.events.is_empty(), "{label}: {:?}", rich.styles.events);
    assert_eq!(rich.styles.defs.len(), 1, "{label}");
    assert_eq!((rich.styles.defs[0].color, rich.styles.defs[0].bold), (Some(0xFFC0_40FF), true));
    let (key, spans) = &rich.spans[0];
    assert_eq!(key, "hint");
    assert!(spans.events.is_empty(), "{label}: {:?}", spans.events);
    assert_eq!(spans.spans, vec![SpanDef::new("Press "), SpanDef::new("Esc").style("key"), SpanDef::new(" to pause")], "{label}");

    // The same words from both readers: the node's own text is what the spans spell.
    let id = both.names["hint"];
    let node_text = both.meta[&id].text.as_deref().expect("the hint node has text");
    let spelled: String = spans.spans.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(spelled, node_text, "{label}");
}

#[test]
fn text_groups_after_the_ui_tree_are_read_by_both_readers() {
    check(&combined(false), "text after root");
}

#[test]
fn text_groups_before_the_ui_tree_are_read_by_both_readers() {
    check(&combined(true), "text before root");
}

#[test]
fn the_tree_is_the_same_with_and_without_the_text_data() {
    let plain: Loaded<f32> = load_str(REAL).unwrap();
    for src in [combined(false), combined(true)] {
        let both: Loaded<f32> = load_str(&src).unwrap();
        let mut a: Vec<&String> = plain.names.keys().collect();
        let mut b: Vec<&String> = both.names.keys().collect();
        a.sort();
        b.sort();
        assert_eq!(a, b);
        for (name, id) in &plain.names {
            let (m1, m2) = (plain.meta.get(id), both.meta.get(&both.names[name]));
            assert_eq!(m1.map(|m| (&m.name, &m.text)), m2.map(|m| (&m.name, &m.text)), "{name}");
        }
    }
}

#[test]
fn the_fixture_alone_has_no_text_data_and_the_text_readers_say_so_without_failing() {
    let rich = rich_from_str(REAL, &["hint"]).expect("a UI file is a valid source for the text readers");
    assert!(rich.styles.defs.is_empty() && rich.styles.events.is_empty());
    assert_eq!(rich.spans[0].1.spans.len(), 0);
    assert_eq!(rich.spans[0].1.events.len(), 1, "the missing span list is reported");
    let fonts = fonts_from_str(REAL).expect("a UI file is a valid source for the fonts reader");
    assert!(fonts.defs().is_empty());
    assert_eq!(fonts.read_events().len(), 1, "the missing fonts list is reported");
}

// A node that names its spans by key, in a real file: the key in the node finds the list in the same file.
const NODE_WITH_SPANS: &str = r##"@CONFIG( version -> "1.0.0" features -> "quickfuncs,data" )
@QUICKFUNCS(
  ~note<object>(_id<string>, _spans<string>) { return { id = _id, spans = _spans, width = 200, height = 20 } }
  ~plain<object>(t<string>) { return { text = t } }
  ~key<object>(t<string>) { return { text = t, style = "key" } }
)
@DATA(
  styles::
    { id = "key", color = #ffc040, bold = true }
  root:: note("note", "hint")
  hint:: plain("Press "), key("Esc"), plain(" to pause")
)
"##;

#[test]
fn a_node_names_its_spans_by_key_and_the_key_finds_the_list_in_the_same_file() {
    let l: Loaded<f32> = load_str(NODE_WITH_SPANS).expect("the node with a spans key loads");
    let meta = &l.meta[&l.names["note"]];
    assert_eq!((meta.spans.as_deref(), meta.text.as_deref()), (Some("hint"), None));
    let key = meta.spans.as_deref().unwrap();
    let rich = rich_from_str(NODE_WITH_SPANS, &[key]).unwrap();
    assert!(rich.styles.events.is_empty() && rich.spans[0].1.events.is_empty());
    assert_eq!(rich.spans[0].0, "hint");
    assert_eq!(rich.spans[0].1.spans, vec![SpanDef::new("Press "), SpanDef::new("Esc").style("key"), SpanDef::new(" to pause")]);
}

#[test]
fn a_key_a_node_names_that_the_file_does_not_have_is_an_event_for_that_key() {
    let src = NODE_WITH_SPANS.replace("note(\"note\", \"hint\")", "note(\"note\", \"missing\")");
    let l: Loaded<f32> = load_str(&src).unwrap();
    let key = l.meta[&l.names["note"]].spans.clone().unwrap();
    assert_eq!(key, "missing");
    let rich = rich_from_str(&src, &[&key]).unwrap();
    assert!(rich.spans[0].1.spans.is_empty());
    assert_eq!(rich.spans[0].1.events.len(), 1, "{:?}", rich.spans[0].1.events);
}
