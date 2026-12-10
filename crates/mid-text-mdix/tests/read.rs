// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text-mdix.md, section "read.rs"
// ============================================================================
//! The schema reader on hand-built value trees: what each field gives, and what every mistake is reported as.

use mid_text::{FontDef, FontSource};
use mid_text_mdix::{read_fonts, ReadEvent, Value};

fn rec(fields: Vec<(&str, Value)>) -> Value {
    Value::object(fields)
}

fn root(fonts: Value) -> Value {
    Value::object(vec![("fonts", fonts)])
}

fn one(fields: Vec<(&str, Value)>) -> Value {
    root(Value::Array(vec![rec(fields)]))
}

fn s(x: &str) -> Value {
    Value::str(x)
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|x| x.to_string()).collect()
}

#[test]
fn a_record_with_an_id_and_a_path_is_a_definition_with_nothing_else() {
    let r = read_fonts(&one(vec![("id", s("body")), ("source_ref", s("fonts/body.ttf"))]));
    assert_eq!(r.defs, vec![FontDef::new("body", FontSource::Path("fonts/body.ttf".to_string()))]);
    assert!(r.general.is_empty());
    assert!(r.events.is_empty(), "{:?}", r.events);
}

#[test]
fn every_field_is_read() {
    let v = Value::object(vec![
        ("general_fallbacks", Value::strs(&["symbols", "kana"])),
        (
            "fonts",
            Value::Array(vec![
                rec(vec![
                    ("id", s("body")),
                    ("source_ref", s("fonts/body.ttf")),
                    ("fallbacks", Value::strs(&["symbols", "kana"])),
                    ("bold", s("body_bold")),
                    ("italic", s("body_italic")),
                ]),
                rec(vec![("id", s("symbols")), ("source_raw", s("symbols_ttf"))]),
            ]),
        ),
    ]);
    let r = read_fonts(&v);
    assert!(r.events.is_empty(), "{:?}", r.events);
    assert_eq!(
        r.defs,
        vec![
            FontDef {
                id: "body".to_string(),
                source: FontSource::Path("fonts/body.ttf".to_string()),
                fallbacks: names(&["symbols", "kana"]),
                bold: Some("body_bold".to_string()),
                italic: Some("body_italic".to_string()),
            },
            FontDef::new("symbols", FontSource::Embedded("symbols_ttf".to_string())),
        ]
    );
    assert_eq!(r.general, names(&["symbols", "kana"]));
}

#[test]
fn definitions_keep_the_order_of_the_list_and_two_with_one_id_are_both_kept() {
    let v = root(Value::Array(vec![
        rec(vec![("id", s("b")), ("source_ref", s("b.ttf"))]),
        rec(vec![("id", s("a")), ("source_ref", s("a.ttf"))]),
        rec(vec![("id", s("b")), ("source_ref", s("b2.ttf"))]),
    ]));
    let r = read_fonts(&v);
    let ids: Vec<&str> = r.defs.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(ids, ["b", "a", "b"]);
    assert!(r.events.is_empty());
}

#[test]
fn a_value_with_no_fonts_list_says_so_and_gives_nothing() {
    for v in [Value::object(Vec::<(&str, Value)>::new()), Value::Null, s("x"), root(Value::Null)] {
        let r = read_fonts(&v);
        assert_eq!(r.events, vec![ReadEvent::NoFontsList], "{v:?}");
        assert!(r.defs.is_empty());
    }
}

#[test]
fn an_empty_list_is_not_an_event() {
    let r = read_fonts(&root(Value::Array(Vec::new())));
    assert!(r.events.is_empty());
    assert!(r.defs.is_empty());
}

#[test]
fn fonts_that_is_not_a_list_is_reported_with_its_type() {
    for (v, found) in [(s("x"), "string"), (Value::Int(3), "int"), (rec(vec![]), "record"), (Value::Bool(true), "bool"), (Value::Float(1.5), "float")] {
        let r = read_fonts(&root(v));
        assert_eq!(r.events, vec![ReadEvent::FontsNotAList { found }]);
    }
}

#[test]
fn an_item_that_is_not_a_record_is_left_out_and_the_others_are_read() {
    let v = root(Value::Array(vec![
        rec(vec![("id", s("a")), ("source_ref", s("a.ttf"))]),
        s("oops"),
        Value::Array(vec![]),
        rec(vec![("id", s("c")), ("source_ref", s("c.ttf"))]),
    ]));
    let r = read_fonts(&v);
    assert_eq!(r.events, vec![ReadEvent::NotARecord { index: 1, found: "string" }, ReadEvent::NotARecord { index: 2, found: "list" }]);
    let ids: Vec<&str> = r.defs.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(ids, ["a", "c"]);
}

#[test]
fn a_record_without_a_usable_id_is_left_out() {
    let v = root(Value::Array(vec![
        rec(vec![("source_ref", s("a.ttf"))]),
        rec(vec![("id", Value::Null), ("source_ref", s("b.ttf"))]),
        rec(vec![("id", s("")), ("source_ref", s("c.ttf"))]),
        rec(vec![("id", Value::Int(7)), ("source_ref", s("d.ttf"))]),
    ]));
    let r = read_fonts(&v);
    assert_eq!(
        r.events,
        vec![
            ReadEvent::MissingId { index: 0 },
            ReadEvent::MissingId { index: 1 },
            ReadEvent::MissingId { index: 2 },
            ReadEvent::BadField { font: "#3".to_string(), field: "id".to_string(), expected: "non-empty string", found: "int" },
        ]
    );
    assert!(r.defs.is_empty());
}

#[test]
fn a_record_with_no_source_is_left_out_and_so_is_one_with_two() {
    let v = root(Value::Array(vec![
        rec(vec![("id", s("none"))]),
        rec(vec![("id", s("both")), ("source_ref", s("a.ttf")), ("source_raw", s("blk"))]),
        rec(vec![("id", s("nulls")), ("source_ref", Value::Null), ("source_raw", Value::Null)]),
    ]));
    let r = read_fonts(&v);
    assert_eq!(
        r.events,
        vec![
            ReadEvent::NoSource { font: "none".to_string() },
            ReadEvent::TwoSources { font: "both".to_string() },
            ReadEvent::NoSource { font: "nulls".to_string() },
        ]
    );
    assert!(r.defs.is_empty());
}

#[test]
fn a_bad_source_field_leaves_the_record_out_with_one_event() {
    let v = root(Value::Array(vec![
        rec(vec![("id", s("int")), ("source_ref", Value::Int(1))]),
        rec(vec![("id", s("empty")), ("source_ref", s(""))]),
        rec(vec![("id", s("raw")), ("source_raw", Value::Bool(true))]),
        // The other source is fine, and still the record is not trusted to mean it.
        rec(vec![("id", s("mixed")), ("source_ref", s("a.ttf")), ("source_raw", Value::Int(2))]),
    ]));
    let r = read_fonts(&v);
    let bad = |font: &str, field: &str, found: &'static str| ReadEvent::BadField { font: font.to_string(), field: field.to_string(), expected: "non-empty string", found };
    assert_eq!(r.events, vec![bad("int", "source_ref", "int"), bad("empty", "source_ref", "empty string"), bad("raw", "source_raw", "bool"), bad("mixed", "source_raw", "int")]);
    assert!(r.defs.is_empty());
}

#[test]
fn fallbacks_that_are_not_a_list_are_reported_and_the_definition_stays() {
    let r = read_fonts(&one(vec![("id", s("a")), ("source_ref", s("a.ttf")), ("fallbacks", s("symbols"))]));
    assert_eq!(r.events, vec![ReadEvent::BadField { font: "a".to_string(), field: "fallbacks".to_string(), expected: "list of strings", found: "string" }]);
    assert_eq!(r.defs.len(), 1);
    assert!(r.defs[0].fallbacks.is_empty());
}

#[test]
fn a_bad_fallback_entry_is_left_out_by_place_and_the_others_stay() {
    let r = read_fonts(&one(vec![
        ("id", s("a")),
        ("source_ref", s("a.ttf")),
        ("fallbacks", Value::Array(vec![s("x"), s(""), Value::Int(2), s(""), s("y")])),
    ]));
    let bad = |field: &str, found: &'static str| ReadEvent::BadField { font: "a".to_string(), field: field.to_string(), expected: "non-empty string", found };
    assert_eq!(r.events, vec![bad("fallbacks[1]", "empty string"), bad("fallbacks[2]", "int"), bad("fallbacks[3]", "empty string")]);
    assert_eq!(r.defs[0].fallbacks, names(&["x", "y"]));
}

#[test]
fn a_bad_partner_is_left_out_and_the_definition_stays() {
    let r = read_fonts(&one(vec![("id", s("a")), ("source_ref", s("a.ttf")), ("bold", Value::Int(1)), ("italic", s(""))]));
    let bad = |field: &str, found: &'static str| ReadEvent::BadField { font: "a".to_string(), field: field.to_string(), expected: "non-empty string", found };
    assert_eq!(r.events, vec![bad("bold", "int"), bad("italic", "empty string")]);
    assert_eq!((r.defs[0].bold.clone(), r.defs[0].italic.clone()), (None, None));
}

#[test]
fn null_fields_count_as_not_given_and_say_nothing() {
    let r = read_fonts(&one(vec![("id", s("a")), ("source_ref", s("a.ttf")), ("fallbacks", Value::Null), ("bold", Value::Null), ("italic", Value::Null)]));
    assert!(r.events.is_empty(), "{:?}", r.events);
    assert_eq!(r.defs, vec![FontDef::new("a", FontSource::Path("a.ttf".to_string()))]);
}

#[test]
fn fields_the_design_names_are_unused_and_other_names_are_unknown() {
    let r = read_fonts(&one(vec![
        ("id", s("a")),
        ("source_ref", s("a.ttf")),
        ("face", Value::Int(0)),
        ("widht", Value::Int(1)),
        ("metrics", rec(vec![("ascent", Value::Int(1901))])),
        ("missing_glyph", Value::Int(0)),
    ]));
    assert_eq!(
        r.events,
        vec![
            ReadEvent::UnusedField { font: "a".to_string(), field: "face".to_string() },
            ReadEvent::UnknownField { font: "a".to_string(), field: "widht".to_string() },
            ReadEvent::UnusedField { font: "a".to_string(), field: "metrics".to_string() },
            ReadEvent::UnusedField { font: "a".to_string(), field: "missing_glyph".to_string() },
        ]
    );
    assert_eq!(r.defs.len(), 1);
}

#[test]
fn the_general_list_is_read_and_its_mistakes_are_reported_by_place() {
    let v = Value::object(vec![("fonts", Value::Array(vec![])), ("general_fallbacks", Value::Array(vec![s("a"), Value::Int(1), s(""), s("b")]))]);
    let r = read_fonts(&v);
    assert_eq!(r.general, names(&["a", "b"]));
    assert_eq!(r.events, vec![ReadEvent::BadGeneralEntry { index: 1, found: "int" }, ReadEvent::BadGeneralEntry { index: 2, found: "empty string" }]);

    let v = Value::object(vec![("fonts", Value::Array(vec![])), ("general_fallbacks", s("a"))]);
    let r = read_fonts(&v);
    assert!(r.general.is_empty());
    assert_eq!(r.events, vec![ReadEvent::BadGeneralList { found: "string" }]);

    let v = Value::object(vec![("fonts", Value::Array(vec![])), ("general_fallbacks", Value::Null)]);
    let r = read_fonts(&v);
    assert!(r.general.is_empty() && r.events.is_empty());
}

#[test]
fn events_come_from_the_fonts_list_first_in_list_order_then_from_the_general_list() {
    let v = Value::object(vec![
        ("general_fallbacks", Value::Int(1)),
        ("fonts", Value::Array(vec![s("x"), rec(vec![("id", s("a"))])])),
    ]);
    let r = read_fonts(&v);
    assert_eq!(
        r.events,
        vec![ReadEvent::NotARecord { index: 0, found: "string" }, ReadEvent::NoSource { font: "a".to_string() }, ReadEvent::BadGeneralList { found: "int" }]
    );
}

#[test]
fn bad_general_entries_come_after_the_events_of_the_fonts_list_in_order() {
    let v = Value::object(vec![
        ("fonts", Value::Array(vec![s("x"), rec(vec![("id", s("a"))])])),
        ("general_fallbacks", Value::Array(vec![Value::Int(1), s(""), Value::Bool(false)])),
    ]);
    let r = read_fonts(&v);
    assert_eq!(
        r.events,
        vec![
            ReadEvent::NotARecord { index: 0, found: "string" },
            ReadEvent::NoSource { font: "a".to_string() },
            ReadEvent::BadGeneralEntry { index: 0, found: "int" },
            ReadEvent::BadGeneralEntry { index: 1, found: "empty string" },
            ReadEvent::BadGeneralEntry { index: 2, found: "bool" },
        ]
    );
}

#[test]
fn every_event_says_the_font_and_the_field_in_words() {
    let all = [
        (ReadEvent::NoFontsList, vec!["'fonts'", "group array"]),
        (ReadEvent::FontsNotAList { found: "int" }, vec!["'fonts'", "int", "list"]),
        (ReadEvent::NotARecord { index: 4, found: "string" }, vec!["fonts[4]", "string", "record"]),
        (ReadEvent::MissingId { index: 2 }, vec!["fonts[2]", "no id"]),
        (ReadEvent::BadField { font: "f".to_string(), field: "bold".to_string(), expected: "non-empty string", found: "int" }, vec!["'f'", "'bold'", "non-empty string", "int"]),
        (ReadEvent::NoSource { font: "f".to_string() }, vec!["'f'", "source_ref", "source_raw"]),
        (ReadEvent::TwoSources { font: "f".to_string() }, vec!["'f'", "both"]),
        (ReadEvent::UnusedField { font: "f".to_string(), field: "face".to_string() }, vec!["'f'", "'face'", "not used"]),
        (ReadEvent::UnknownField { font: "f".to_string(), field: "widht".to_string() }, vec!["'f'", "'widht'", "unknown"]),
        (ReadEvent::BadGeneralList { found: "int" }, vec!["general_fallbacks", "int"]),
        (ReadEvent::BadGeneralEntry { index: 3, found: "int" }, vec!["general_fallbacks[3]", "int"]),
    ];
    for (event, words) in all {
        let text = event.to_string();
        for w in words {
            assert!(text.contains(w), "'{text}' lacks '{w}'");
        }
    }
}

#[test]
fn value_helpers() {
    let v = rec(vec![("a", Value::Int(1)), ("a", Value::Int(2)), ("b", Value::Null)]);
    assert_eq!(v.get("a"), Some(&Value::Int(1)));
    assert_eq!(v.get("b"), Some(&Value::Null));
    assert_eq!(v.get("c"), None);
    assert_eq!(Value::Int(1).get("a"), None);
    assert_eq!(Value::strs(&["x", "y"]), Value::Array(vec![Value::Str("x".to_string()), Value::Str("y".to_string())]));
    let types = [
        (Value::Null, "null"),
        (Value::Bool(true), "bool"),
        (Value::Int(1), "int"),
        (Value::Float(1.0), "float"),
        (s("x"), "string"),
        (Value::Array(vec![]), "list"),
        (rec(vec![]), "record"),
    ];
    for (v, name) in types {
        assert_eq!(v.type_name(), name);
    }
}
