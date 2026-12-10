// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text-mdix.md, section "dix.rs"
// ============================================================================
//! End to end: real `.mdix` text through the published `dixscript` 1.0.0 crate into loaded fonts.
#![cfg(feature = "dixscript")]

use std::path::PathBuf;

use mid_text::FontId;
use dixscript::Runtime::DixValue;
use mid_text_mdix::{fonts_from_file, fonts_from_str, from_dix, load_fonts_file, root_value, DixError, ReadEvent, Value};

#[path = "../../mid-text/tests/synth/mod.rs"]
mod synth;
use synth::{glyph, simple_glyph, Spec};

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

struct Tmp(PathBuf);

impl Tmp {
    fn new(name: &str) -> Tmp {
        let dir = std::env::temp_dir().join(format!("mid-text-mdix-e2e-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Tmp(dir)
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// Plain keys first, then the group array: a plain key after a group array makes DixScript 1.0.0 return an empty data set, with no error.
const FILE: &str = r#"@CONFIG( version -> "1.0.0" )
@DATA(
  general_fallbacks = ["symbols"]
  fonts::
    { id = "body", source_ref = "fonts/body.ttf", fallbacks = ["symbols"], bold = "body_bold", face = 0 },
    { id = "body_bold", source_ref = "fonts/body_bold.ttf" },
    { id = "symbols", source_ref = "symbols.ttf" }
)
"#;

#[test]
fn a_real_file_reads_into_definitions() {
    let file = fonts_from_str(FILE).expect("the source compiles");
    let ids: Vec<&str> = file.defs().iter().map(|d| d.id.as_str()).collect();
    assert_eq!(ids, ["body", "body_bold", "symbols"]);
    assert_eq!(file.defs()[0].fallbacks, ["symbols".to_string()]);
    assert_eq!(file.defs()[0].bold.as_deref(), Some("body_bold"));
    assert_eq!(file.general(), ["symbols".to_string()]);
    // `face` is in the design and nothing reads it yet.
    assert_eq!(file.read_events(), [ReadEvent::UnusedField { font: "body".to_string(), field: "face".to_string() }]);
}

#[test]
fn the_root_the_adapter_builds_has_the_two_entries_and_sorts_record_fields_by_name() {
    let data = dixscript::Runtime::DixLoader::new_silent().load_from_str(FILE, &dixscript::Runtime::DixLoadOptions::new()).unwrap();
    let root = root_value(&data);
    assert_eq!(root.get("general_fallbacks"), Some(&Value::strs(&["symbols"])));
    let Some(Value::Array(fonts)) = root.get("fonts") else { panic!("{root:?}") };
    assert_eq!(fonts.len(), 3);
    let Value::Object(fields) = &fonts[2] else { panic!("{:?}", fonts[2]) };
    let keys: Vec<&str> = fields.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(keys, ["id", "source_ref"]);
    let Value::Object(first) = &fonts[0] else { panic!() };
    let keys: Vec<&str> = first.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(keys, ["bold", "face", "fallbacks", "id", "source_ref"]);
    assert_eq!(first[1].1, Value::Int(0));
}

#[test]
fn a_plain_key_after_the_fonts_list_empties_the_data_and_the_reader_says_no_fonts_list() {
    let src = "@CONFIG( version -> \"1.0.0\" )\n@DATA(\n  fonts::\n    { id = \"a\", source_ref = \"a.ttf\" }\n  general_fallbacks = [\"a\"]\n)\n";
    let file = fonts_from_str(src).expect("the source compiles");
    assert!(file.defs().is_empty());
    assert_eq!(file.read_events(), [ReadEvent::NoFontsList]);
}

#[test]
fn a_file_without_general_fallbacks_reads_with_an_empty_general_list() {
    let src = "@CONFIG( version -> \"1.0.0\" )\n@DATA(\n  fonts::\n    { id = \"a\", source_ref = \"a.ttf\" }\n)\n";
    let file = fonts_from_str(src).unwrap();
    assert_eq!(file.defs().len(), 1);
    assert!(file.general().is_empty());
    assert!(file.read_events().is_empty());
}

#[test]
fn source_that_dixscript_refuses_is_an_error_with_its_message() {
    let cases = [
        ("", "empty"),
        ("hello", "section keyword"),
        ("@CONFIG( version -> \"9.9.9\" )\n@DATA(\n  a = 1\n)\n", "Unsupported version"),
        ("@CONFIG( version -> \"1.0.0\" )\n@DATA(\n  fonts:: \"a\", { id = \"b\" }\n)\n", "mixed types"),
        ("@CONFIG( version -> \"1.0.0\" )\n@DATA(\n  fonts:: { id = \"a\", source_ref = \"x\" }\n  fonts:: { id = \"b\", source_ref = \"y\" }\n)\n", "multiple times"),
    ];
    for (src, word) in cases {
        let err = fonts_from_str(src).unwrap_err();
        assert!(matches!(&err, DixError::Source(m) if m.contains(word)), "{src:?}: {err:?}");
        assert!(err.to_string().starts_with("DixScript refused the source"), "{err}");
    }
}

// DixScript 1.0.0 does not refuse every broken file: an unterminated data section or string gives an empty data set and no error.
// The reader's NoFontsList is what catches it. If this test starts to fail, DixScript has begun to refuse such files, which is better.
#[test]
fn a_file_that_dixscript_1_0_0_reads_as_empty_ends_as_no_fonts_list() {
    for src in ["@CONFIG( version -> \"1.0.0\" )\n@DATA(\n  a = 1\n", "@CONFIG( version -> \"1.0.0\" )\n@DATA(\n  a = \"abc\n)\n"] {
        let file = fonts_from_str(src).expect("1.0.0 returns empty data");
        assert!(file.defs().is_empty());
        assert_eq!(file.read_events(), [ReadEvent::NoFontsList], "{src:?}");
    }
}

// The published 1.0.0 has no @RAW section, so a file with an embedded font cannot be read by it at all. This pins that boundary: when a
// DixScript with the raw section is published and the dependency moves to it, this test is replaced by one that reads the bytes.
#[test]
fn an_embedded_raw_block_is_refused_by_dixscript_1_0_0() {
    let src = "@CONFIG( version -> \"1.0.0\" features -> \"raw\" )\n@DATA(\n  fonts:: { id = \"k\", source_raw = \"k_ttf\" }\n)\n@RAW(\n  meta_data -> { id = \"k_ttf\", format = \"ttf\" }\n  content -> {\n---f1\nabc\n---f1\n  }\n)\n";
    let err = fonts_from_str(src).unwrap_err();
    assert!(matches!(&err, DixError::Source(m) if m.contains("section keyword")), "{err:?}");
}

#[test]
fn a_source_raw_that_dixscript_does_read_takes_its_bytes_from_the_host() {
    let src = "@CONFIG( version -> \"1.0.0\" )\n@DATA(\n  fonts::\n    { id = \"k\", source_raw = \"k_ttf\" }\n)\n";
    let load = fonts_from_str(src).unwrap().with_raw("k_ttf", bytes_of("k")).load();
    assert!(load.messages().is_empty(), "{:?}", load.messages());
    assert_eq!(load.library.fonts().get(FontId(0)).unwrap().glyph_id('k').0, 1);
}

#[test]
fn a_file_loads_its_fonts_from_beside_and_below_itself() {
    let tmp = Tmp::new("file");
    std::fs::create_dir_all(tmp.0.join("fonts")).unwrap();
    std::fs::write(tmp.0.join("fonts/body.ttf"), bytes_of("ab")).unwrap();
    std::fs::write(tmp.0.join("fonts/body_bold.ttf"), bytes_of("AB")).unwrap();
    std::fs::write(tmp.0.join("symbols.ttf"), bytes_of("xy")).unwrap();
    let path = tmp.0.join("fonts.mdix");
    std::fs::write(&path, FILE).unwrap();
    let load = load_fonts_file(&path).expect("the file loads");
    assert_eq!(load.messages().len(), 1, "{:?}", load.messages());
    let lib = &load.library;
    assert_eq!((lib.id("body"), lib.id("body_bold"), lib.id("symbols")), (Some(FontId(0)), Some(FontId(1)), Some(FontId(2))));
    assert_eq!(lib.fonts().fallbacks(FontId(0)), [FontId(2)]);
    assert_eq!(lib.fonts().general_fallbacks(), [FontId(2)]);
    assert_eq!(lib.bold_of(FontId(0)), Some(FontId(1)));
    assert_eq!(lib.fonts().get(FontId(2)).unwrap().glyph_id('y').0, 2);
}

#[test]
fn reading_a_file_that_is_not_there_is_an_io_error_naming_it() {
    let err = fonts_from_file(&std::env::temp_dir().join("mid-text-mdix-no-such-file.mdix")).unwrap_err();
    assert!(matches!(&err, DixError::Io { path, .. } if path.contains("mid-text-mdix-no-such-file")), "{err:?}");
    assert!(err.to_string().contains("cannot read"), "{err}");
}

#[test]
fn the_real_dejavu_font_of_the_editor_loads_through_a_file() {
    let assets = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../apps/editor-android/assets/fonts");
    let src = "@CONFIG( version -> \"1.0.0\" )\n@DATA(\n  fonts::\n    { id = \"ui\", source_ref = \"DejaVuSans.ttf\" }\n)\n";
    let load = fonts_from_str(src).unwrap().with_base_dir(&assets).load();
    assert!(load.messages().is_empty(), "{:?}", load.messages());
    let font = load.library.fonts().get(FontId(0)).expect("DejaVu loaded");
    assert_ne!(font.glyph_id('A').0, 0);
    assert_ne!(font.glyph_id('z').0, 0);
}

#[test]
fn from_dix_converts_every_kind_of_value() {
    let text = |s: &str| s.to_string();
    assert_eq!(from_dix(&DixValue::Null), Value::Null);
    assert_eq!(from_dix(&DixValue::Bool(true)), Value::Bool(true));
    assert_eq!(from_dix(&DixValue::Int(-7)), Value::Int(-7));
    assert_eq!(from_dix(&DixValue::Long(9_000_000_000)), Value::Int(9_000_000_000));
    assert_eq!(from_dix(&DixValue::Float(1.5)), Value::Float(1.5));
    assert_eq!(from_dix(&DixValue::Double(2.25)), Value::Float(2.25));
    for v in [DixValue::String(text("s")), DixValue::Date(text("s")), DixValue::Timestamp(text("s")), DixValue::Blob(text("s")), DixValue::Regex(text("s")), DixValue::HexColor(text("s"))] {
        assert_eq!(from_dix(&v), Value::str("s"), "{v:?}");
    }
    assert_eq!(from_dix(&DixValue::Enum { enum_name: text("Style"), field_name: text("Bold"), value: 1 }), Value::str("Bold"));
    let items = vec![DixValue::Int(1), DixValue::String(text("x"))];
    let expected = Value::Array(vec![Value::Int(1), Value::str("x")]);
    assert_eq!(from_dix(&DixValue::Array(items.clone())), expected);
    assert_eq!(from_dix(&DixValue::Tuple(items)), expected);
    let map = [("z", DixValue::Int(1)), ("a", DixValue::Int(2)), ("m", DixValue::Int(3))].into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    assert_eq!(from_dix(&DixValue::Object(map)), Value::object(vec![("a", Value::Int(2)), ("m", Value::Int(3)), ("z", Value::Int(1))]));
}
