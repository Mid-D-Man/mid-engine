// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text-mdix.md, section "file.rs"
// ============================================================================
//! Loading the fonts of a read file: paths beside or below it, embedded blocks, and every way a source can fail to give bytes.

use std::path::{Path, PathBuf};

use mid_text::{FontId, FontSource, LoadEvent};
use mid_text_mdix::{FontFile, ReadEvent, SourceEvent, Value};

#[path = "../../mid-text/tests/synth/mod.rs"]
mod synth;
use synth::{glyph, simple_glyph, Spec};

// A font of boxes with the given characters, 1000 units to the em, each 600 wide.
fn bytes_of(chars: &str) -> Vec<u8> {
    let sq = vec![(50i16, 0i16, true), (50, 700, true), (550, 700, true), (550, 0, true)];
    let mut glyphs = vec![glyph(500, 0, Vec::new())];
    let mut cmap = Vec::new();
    for (i, c) in chars.chars().enumerate() {
        glyphs.push(glyph(600, 50, simple_glyph(std::slice::from_ref(&sq))));
        cmap.push((c as u32, i as u16 + 1));
    }
    Spec::new(glyphs, cmap).build()
}

// A directory of its own that goes away with the value.
struct Tmp(PathBuf);

impl Tmp {
    fn new(name: &str) -> Tmp {
        let dir = std::env::temp_dir().join(format!("mid-text-mdix-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Tmp(dir)
    }

    fn put(&self, rel: &str, bytes: &[u8]) -> PathBuf {
        let p = self.0.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, bytes).unwrap();
        p
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn def(id: &str, source: (&str, &str)) -> Value {
    Value::object(vec![("id", Value::str(id)), (source.0, Value::str(source.1))])
}

fn root(defs: Vec<Value>) -> Value {
    Value::object(vec![("fonts", Value::Array(defs))])
}

#[test]
fn fonts_load_from_paths_beside_and_below_the_file_in_list_order() {
    let tmp = Tmp::new("paths");
    tmp.put("body.ttf", &bytes_of("ab"));
    tmp.put("fonts/symbols.ttf", &bytes_of("xy"));
    tmp.put("fonts/sub/kana.ttf", &bytes_of("k"));
    let v = root(vec![def("body", ("source_ref", "body.ttf")), def("symbols", ("source_ref", "fonts/symbols.ttf")), def("kana", ("source_ref", "./fonts/sub/kana.ttf"))]);
    let load = FontFile::from_value(&v).with_base_dir(&tmp.0).load();
    assert!(load.messages().is_empty(), "{:?}", load.messages());
    let lib = &load.library;
    assert_eq!((lib.id("body"), lib.id("symbols"), lib.id("kana")), (Some(FontId(0)), Some(FontId(1)), Some(FontId(2))));
    assert_eq!(lib.fonts().get(FontId(0)).unwrap().glyph_id('a').0, 1);
    assert_eq!(lib.fonts().get(FontId(1)).unwrap().glyph_id('y').0, 2);
    assert_eq!(lib.fonts().get(FontId(2)).unwrap().glyph_id('k').0, 1);
}

#[test]
fn fallbacks_partners_and_the_general_list_are_set_by_name() {
    let tmp = Tmp::new("names");
    tmp.put("a.ttf", &bytes_of("a"));
    tmp.put("b.ttf", &bytes_of("b"));
    tmp.put("c.ttf", &bytes_of("c"));
    let v = Value::object(vec![
        ("general_fallbacks", Value::strs(&["c"])),
        (
            "fonts",
            Value::Array(vec![
                Value::object(vec![
                    ("id", Value::str("a")),
                    ("source_ref", Value::str("a.ttf")),
                    ("fallbacks", Value::strs(&["b"])),
                    ("bold", Value::str("b")),
                    ("italic", Value::str("c")),
                ]),
                def("b", ("source_ref", "b.ttf")),
                def("c", ("source_ref", "c.ttf")),
            ]),
        ),
    ]);
    let load = FontFile::from_value(&v).with_base_dir(&tmp.0).load();
    assert!(load.messages().is_empty(), "{:?}", load.messages());
    let lib = &load.library;
    assert_eq!(lib.fonts().fallbacks(FontId(0)), [FontId(1)]);
    assert_eq!(lib.fonts().general_fallbacks(), [FontId(2)]);
    assert_eq!((lib.bold_of(FontId(0)), lib.italic_of(FontId(0))), (Some(FontId(1)), Some(FontId(2))));
}

#[test]
fn embedded_blocks_take_their_bytes_from_the_host() {
    let v = root(vec![def("kana", ("source_raw", "kana_ttf")), def("sym", ("source_raw", "sym_ttf"))]);
    let load = FontFile::from_value(&v).with_raw("kana_ttf", bytes_of("k")).with_raw("sym_ttf", bytes_of("s")).with_raw("unused", vec![1, 2, 3]).load();
    assert!(load.messages().is_empty(), "{:?}", load.messages());
    assert_eq!(load.library.len(), 2);
    assert_eq!(load.library.fonts().get(FontId(1)).unwrap().glyph_id('s').0, 1);
}

#[test]
fn a_block_the_host_did_not_give_leaves_that_font_out_and_says_why() {
    let v = root(vec![def("a", ("source_raw", "missing")), def("b", ("source_raw", "there"))]);
    let load = FontFile::from_value(&v).with_raw("there", bytes_of("b")).load();
    assert_eq!(load.source_events, vec![SourceEvent::RawMissing { block: "missing".to_string() }]);
    assert_eq!(load.load_events, vec![LoadEvent::SourceMissing { id: "a".to_string() }]);
    assert_eq!((load.library.id("a"), load.library.id("b")), (None, Some(FontId(0))));
}

#[test]
fn a_missing_file_leaves_that_font_out_and_the_others_load() {
    let tmp = Tmp::new("missing");
    tmp.put("b.ttf", &bytes_of("b"));
    let v = root(vec![def("a", ("source_ref", "nope.ttf")), def("b", ("source_ref", "b.ttf"))]);
    let load = FontFile::from_value(&v).with_base_dir(&tmp.0).load();
    assert_eq!(load.source_events.len(), 1);
    assert!(matches!(&load.source_events[0], SourceEvent::FileUnreadable { path, message } if path == "nope.ttf" && !message.is_empty()), "{:?}", load.source_events);
    assert_eq!(load.load_events, vec![LoadEvent::SourceMissing { id: "a".to_string() }]);
    assert_eq!((load.library.id("a"), load.library.id("b")), (None, Some(FontId(0))));
}

#[test]
fn a_path_to_a_directory_is_an_unreadable_file() {
    let tmp = Tmp::new("dir");
    std::fs::create_dir_all(tmp.0.join("fonts")).unwrap();
    let load = FontFile::from_value(&root(vec![def("a", ("source_ref", "fonts"))])).with_base_dir(&tmp.0).load();
    assert!(matches!(&load.source_events[..], [SourceEvent::FileUnreadable { .. }]), "{:?}", load.source_events);
    assert!(load.library.is_empty());
}

#[test]
fn paths_that_leave_the_directory_are_not_read() {
    let outer = Tmp::new("outer");
    outer.put("secret.ttf", &bytes_of("s"));
    let inner = outer.0.join("inner");
    std::fs::create_dir_all(&inner).unwrap();
    let absolute = outer.0.join("secret.ttf").to_string_lossy().to_string();
    for bad in ["../secret.ttf", "fonts/../../secret.ttf", "..", absolute.as_str(), ".", "./"] {
        let load = FontFile::from_value(&root(vec![def("a", ("source_ref", bad))])).with_base_dir(&inner).load();
        assert_eq!(load.source_events, vec![SourceEvent::PathNotAllowed { path: bad.to_string() }], "{bad}");
        assert!(load.library.is_empty(), "{bad} was read");
    }
}

#[test]
fn a_path_with_no_base_directory_says_so() {
    let load = FontFile::from_value(&root(vec![def("a", ("source_ref", "a.ttf"))])).load();
    assert_eq!(load.source_events, vec![SourceEvent::NoBaseDir { path: "a.ttf".to_string() }]);
    assert_eq!(load.load_events, vec![LoadEvent::SourceMissing { id: "a".to_string() }]);
}

#[test]
fn bytes_that_are_not_a_font_are_reported_by_the_library() {
    let tmp = Tmp::new("bad");
    tmp.put("a.ttf", b"this is not a font at all");
    tmp.put("b.ttf", &bytes_of("b"));
    let load = FontFile::from_value(&root(vec![def("a", ("source_ref", "a.ttf")), def("b", ("source_ref", "b.ttf"))])).with_base_dir(&tmp.0).load();
    assert!(load.source_events.is_empty());
    assert!(matches!(&load.load_events[..], [LoadEvent::BadFont { id, .. }] if id == "a"), "{:?}", load.load_events);
    assert_eq!((load.library.id("a"), load.library.id("b")), (None, Some(FontId(0))));
}

#[test]
fn a_fallback_that_is_not_loaded_is_reported_by_the_library_and_left_out() {
    let tmp = Tmp::new("fallback");
    tmp.put("a.ttf", &bytes_of("a"));
    let v = root(vec![Value::object(vec![("id", Value::str("a")), ("source_ref", Value::str("a.ttf")), ("fallbacks", Value::strs(&["ghost"]))])]);
    let load = FontFile::from_value(&v).with_base_dir(&tmp.0).load();
    assert_eq!(load.load_events, vec![LoadEvent::UnknownFallback { font: "a".to_string(), fallback: "ghost".to_string() }]);
    assert!(load.library.fonts().fallbacks(FontId(0)).is_empty());
}

#[test]
fn two_definitions_with_one_id_keep_the_first() {
    let tmp = Tmp::new("dup");
    tmp.put("a.ttf", &bytes_of("a"));
    tmp.put("a2.ttf", &bytes_of("z"));
    let v = root(vec![def("a", ("source_ref", "a.ttf")), def("a", ("source_ref", "a2.ttf"))]);
    let load = FontFile::from_value(&v).with_base_dir(&tmp.0).load();
    assert_eq!(load.load_events, vec![LoadEvent::DuplicateId { id: "a".to_string() }]);
    assert_eq!(load.library.len(), 1);
    assert_eq!(load.library.fonts().get(FontId(0)).unwrap().glyph_id('a').0, 1);
}

#[test]
fn messages_list_the_read_events_then_the_source_events_then_the_library_events() {
    let v = Value::object(vec![
        ("general_fallbacks", Value::Int(1)),
        ("fonts", Value::Array(vec![Value::str("junk"), def("a", ("source_raw", "gone"))])),
    ]);
    let load = FontFile::from_value(&v).load();
    let messages = load.messages();
    assert_eq!(messages.len(), 4, "{messages:?}");
    assert!(messages[0].contains("fonts[0]"), "{messages:?}");
    assert!(messages[1].contains("general_fallbacks"), "{messages:?}");
    assert!(messages[2].contains("raw block 'gone'"), "{messages:?}");
    assert!(messages[3].contains("font 'a'"), "{messages:?}");
}

#[test]
fn a_file_keeps_what_it_read_until_it_loads() {
    let v = Value::object(vec![("general_fallbacks", Value::strs(&["x"])), ("fonts", Value::Array(vec![Value::Int(1), def("a", ("source_ref", "a.ttf"))]))]);
    let file = FontFile::from_value(&v);
    assert_eq!(file.defs().len(), 1);
    assert_eq!(file.defs()[0].id, "a");
    assert_eq!(file.general(), ["x".to_string()]);
    assert_eq!(file.read_events(), [ReadEvent::NotARecord { index: 0, found: "int" }]);
}

#[test]
fn every_source_event_says_the_path_or_block() {
    let all = [
        (SourceEvent::NoBaseDir { path: "a.ttf".to_string() }, vec!["'a.ttf'", "directory"]),
        (SourceEvent::PathNotAllowed { path: "../a.ttf".to_string() }, vec!["'../a.ttf'", "beside or below"]),
        (SourceEvent::FileUnreadable { path: "a.ttf".to_string(), message: "boom".to_string() }, vec!["'a.ttf'", "boom"]),
        (SourceEvent::RawMissing { block: "blk".to_string() }, vec!["'blk'", "no bytes"]),
    ];
    for (event, words) in all {
        let text = event.to_string();
        for w in words {
            assert!(text.contains(w), "'{text}' lacks '{w}'");
        }
    }
    let _: &Path = Path::new("unused");
}

#[test]
fn load_with_asks_the_host_for_the_bytes_of_every_kind_of_source_in_file_order() {
    let v = root(vec![def("a", ("source_ref", "fonts/a.ttf")), def("b", ("source_raw", "blk")), def("c", ("source_ref", "c.ttf"))]);
    let mut asked: Vec<FontSource> = Vec::new();
    let load = FontFile::from_value(&v).load_with(|s| {
        asked.push(s.clone());
        Some(bytes_of(match s {
            FontSource::Path(p) if p == "fonts/a.ttf" => "a",
            FontSource::Embedded(_) => "b",
            _ => "c",
        }))
    });
    assert_eq!(asked, vec![FontSource::Path("fonts/a.ttf".to_string()), FontSource::Embedded("blk".to_string()), FontSource::Path("c.ttf".to_string())]);
    assert!(load.messages().is_empty(), "{:?}", load.messages());
    assert_eq!(load.library.len(), 3);
    assert_eq!(load.library.fonts().get(FontId(1)).unwrap().glyph_id('b').0, 1);
}

#[test]
fn load_with_ignores_the_directory_and_the_raw_bytes_given_to_the_file() {
    let tmp = Tmp::new("load-with");
    tmp.put("a.ttf", &bytes_of("a"));
    let v = root(vec![def("a", ("source_ref", "a.ttf")), def("b", ("source_raw", "blk"))]);
    // The directory has a.ttf and the file was given the bytes of blk, but the host answers nothing: neither is used.
    let load = FontFile::from_value(&v).with_base_dir(&tmp.0).with_raw("blk", bytes_of("b")).load_with(|_| None);
    assert!(load.library.is_empty());
    assert!(load.source_events.is_empty(), "the host says why, not this crate");
    assert_eq!(load.load_events, vec![LoadEvent::SourceMissing { id: "a".to_string() }, LoadEvent::SourceMissing { id: "b".to_string() }]);
}

#[test]
fn load_with_leaves_out_only_the_fonts_the_host_has_no_bytes_for() {
    let v = root(vec![def("a", ("source_ref", "a.ttf")), def("b", ("source_ref", "b.ttf")), def("c", ("source_ref", "c.ttf"))]);
    let load = FontFile::from_value(&v).load_with(|s| match s {
        FontSource::Path(p) if p == "b.ttf" => None,
        _ => Some(bytes_of("x")),
    });
    assert_eq!(load.load_events, vec![LoadEvent::SourceMissing { id: "b".to_string() }]);
    assert_eq!((load.library.id("a"), load.library.id("b"), load.library.id("c")), (Some(FontId(0)), None, Some(FontId(1))));
}

#[test]
fn load_with_does_not_ask_for_a_repeated_id_and_keeps_the_read_events_and_the_names() {
    let v = Value::object(vec![
        ("general_fallbacks", Value::strs(&["b"])),
        ("fonts", Value::Array(vec![Value::Int(5), Value::object(vec![("id", Value::str("a")), ("source_ref", Value::str("a.ttf")), ("fallbacks", Value::strs(&["b"]))]), def("b", ("source_ref", "b.ttf")), def("a", ("source_ref", "again.ttf"))])),
    ]);
    let mut asked = Vec::new();
    let load = FontFile::from_value(&v).load_with(|s| {
        asked.push(s.clone());
        Some(bytes_of("q"))
    });
    assert_eq!(asked, vec![FontSource::Path("a.ttf".to_string()), FontSource::Path("b.ttf".to_string())], "the second 'a' is not asked for");
    assert_eq!(load.read_events, vec![ReadEvent::NotARecord { index: 0, found: "int" }]);
    assert_eq!(load.load_events, vec![LoadEvent::DuplicateId { id: "a".to_string() }]);
    assert_eq!(load.library.fonts().fallbacks(FontId(0)), [FontId(1)]);
    assert_eq!(load.library.fonts().general_fallbacks(), [FontId(1)]);
}
