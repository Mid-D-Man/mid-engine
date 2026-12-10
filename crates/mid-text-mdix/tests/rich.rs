// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text-mdix.md, section "rich.rs"
// ============================================================================
//! The styles and spans reader on hand-built value trees: what each field gives, and what every mistake is reported as.

use mid_text::{SpanDef, StyleDef};
use mid_text_mdix::{parse_color, read_spans, read_styles, SpanReadEvent, StyleReadEvent, Value};

fn rec(fields: Vec<(&str, Value)>) -> Value {
    Value::object(fields)
}

fn s(x: &str) -> Value {
    Value::str(x)
}

fn styles(items: Vec<Value>) -> Value {
    Value::object(vec![("styles", Value::Array(items))])
}

fn one(fields: Vec<(&str, Value)>) -> Value {
    styles(vec![rec(fields)])
}

fn bad(style: &str, field: &'static str, expected: &'static str, found: &'static str) -> StyleReadEvent {
    StyleReadEvent::BadField { style: style.to_string(), field, expected, found }
}

#[test]
fn colors_are_rrggbb_or_rrggbbaa_in_either_case() {
    assert_eq!(parse_color("#ffc040"), Some(0xFFC0_40FF));
    assert_eq!(parse_color("#FFC040"), Some(0xFFC0_40FF));
    assert_eq!(parse_color("#ffc04080"), Some(0xFFC0_4080));
    assert_eq!(parse_color("#000000"), Some(0x0000_00FF));
    assert_eq!(parse_color("#00000000"), Some(0));
    for bad in ["", "#", "ffc040", "#ffc04", "#ffc0400", "#ffc040800", "#ggc040", "#ffc04 ", "#+fc040", "0xffc040", " #ffc040"] {
        assert_eq!(parse_color(bad), None, "{bad:?}");
    }
}

#[test]
fn a_style_with_only_an_id_changes_nothing() {
    let r = read_styles(&one(vec![("id", s("plain"))]));
    assert_eq!(r.defs, vec![StyleDef::new("plain")]);
    assert!(r.events.is_empty());
}

#[test]
fn every_field_of_a_style_is_read() {
    let r = read_styles(&one(vec![
        ("id", s("all")),
        ("font", s("body_bold")),
        ("size", Value::Int(18)),
        ("scale", Value::Float(1.25)),
        ("color", s("#ffc040")),
        ("bold", Value::Bool(true)),
        ("italic", Value::Bool(true)),
        ("underline", Value::Bool(true)),
        ("strike", Value::Bool(true)),
        ("highlight", s("#00000080")),
    ]));
    assert!(r.events.is_empty(), "{:?}", r.events);
    assert_eq!(
        r.defs,
        vec![StyleDef {
            id: "all".to_string(),
            font: Some("body_bold".to_string()),
            size: Some(18.0),
            scale: Some(1.25),
            color: Some(0xFFC0_40FF),
            bold: true,
            italic: true,
            underline: true,
            strike: true,
            highlight: Some(0x0000_0080),
        }]
    );
}

#[test]
fn a_false_flag_and_a_null_field_are_the_same_as_leaving_it_out() {
    let r = read_styles(&one(vec![("id", s("a")), ("bold", Value::Bool(false)), ("font", Value::Null), ("size", Value::Null), ("color", Value::Null), ("underline", Value::Null)]));
    assert_eq!(r.defs, vec![StyleDef::new("a")]);
    assert!(r.events.is_empty());
}

#[test]
fn definitions_keep_the_order_of_the_list() {
    let r = read_styles(&styles(vec![rec(vec![("id", s("b"))]), rec(vec![("id", s("a"))]), rec(vec![("id", s("b"))])]));
    let ids: Vec<&str> = r.defs.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(ids, ["b", "a", "b"]);
}

#[test]
fn no_styles_list_is_an_empty_sheet_without_an_event() {
    for v in [Value::object(Vec::<(&str, Value)>::new()), Value::Null, s("x"), Value::object(vec![("styles", Value::Null)]), styles(vec![])] {
        let r = read_styles(&v);
        assert!(r.defs.is_empty() && r.events.is_empty(), "{v:?}");
    }
}

#[test]
fn styles_that_is_not_a_list_is_reported_with_its_type() {
    for (v, found) in [(s("x"), "string"), (Value::Int(1), "int"), (rec(vec![]), "record"), (Value::Bool(true), "bool")] {
        let r = read_styles(&Value::object(vec![("styles", v)]));
        assert_eq!(r.events, vec![StyleReadEvent::StylesNotAList { found }]);
    }
}

#[test]
fn an_item_that_is_not_a_record_and_a_record_without_a_usable_id_are_left_out() {
    let r = read_styles(&styles(vec![
        s("oops"),
        rec(vec![("color", s("#ffffff"))]),
        rec(vec![("id", Value::Null)]),
        rec(vec![("id", s(""))]),
        rec(vec![("id", Value::Int(3))]),
        rec(vec![("id", s("ok"))]),
    ]));
    assert_eq!(
        r.events,
        vec![
            StyleReadEvent::NotARecord { index: 0, found: "string" },
            StyleReadEvent::MissingId { index: 1 },
            StyleReadEvent::MissingId { index: 2 },
            StyleReadEvent::MissingId { index: 3 },
            bad("#4", "id", "non-empty string", "int"),
        ]
    );
    assert_eq!(r.defs.len(), 1);
}

#[test]
fn a_bad_field_leaves_out_that_value_and_keeps_the_style() {
    let r = read_styles(&one(vec![
        ("id", s("a")),
        ("font", Value::Int(1)),
        ("size", s("big")),
        ("scale", Value::Bool(true)),
        ("bold", s("yes")),
        ("italic", Value::Int(1)),
        ("underline", Value::Float(1.0)),
        ("strike", s("")),
        ("color", Value::Int(5)),
        ("highlight", s("red")),
    ]));
    assert_eq!(
        r.events,
        vec![
            bad("a", "font", "non-empty string", "int"),
            bad("a", "size", "number", "string"),
            bad("a", "scale", "number", "bool"),
            bad("a", "color", "color (#RRGGBB or #RRGGBBAA)", "int"),
            bad("a", "bold", "bool", "string"),
            bad("a", "italic", "bool", "int"),
            bad("a", "underline", "bool", "float"),
            bad("a", "strike", "bool", "string"),
            bad("a", "highlight", "color (#RRGGBB or #RRGGBBAA)", "unreadable color"),
        ]
    );
    assert_eq!(r.defs, vec![StyleDef::new("a")]);
}

#[test]
fn an_empty_font_and_an_unreadable_color_say_what_they_are() {
    let r = read_styles(&one(vec![("id", s("a")), ("font", s("")), ("color", s("#12"))]));
    assert_eq!(r.events, vec![bad("a", "font", "non-empty string", "empty string"), bad("a", "color", "color (#RRGGBB or #RRGGBBAA)", "unreadable color")]);
}

#[test]
fn a_name_that_is_not_in_the_schema_is_reported_and_has_no_effect() {
    let r = read_styles(&one(vec![("id", s("a")), ("colour", s("#ffffff")), ("bold", Value::Bool(true)), ("weight", Value::Int(700))]));
    assert_eq!(
        r.events,
        vec![StyleReadEvent::UnknownField { style: "a".to_string(), field: "colour".to_string() }, StyleReadEvent::UnknownField { style: "a".to_string(), field: "weight".to_string() }]
    );
    assert_eq!(r.defs.len(), 1);
    assert!(r.defs[0].bold);
    assert_eq!(r.defs[0].color, None);
}

#[test]
fn spans_are_read_in_order_with_their_styles() {
    let v = Value::object(vec![(
        "hint",
        Value::Array(vec![rec(vec![("text", s("Press "))]), rec(vec![("text", s("Play")), ("style", s("key"))]), rec(vec![("text", s("")), ("style", Value::Null)])]),
    )]);
    let r = read_spans(&v, "hint");
    assert!(r.events.is_empty(), "{:?}", r.events);
    assert_eq!(r.spans, vec![SpanDef::new("Press "), SpanDef::new("Play").style("key"), SpanDef::new("")]);
}

#[test]
fn a_missing_or_wrong_spans_list_is_reported_with_its_key() {
    let v = Value::object(vec![("a", s("x")), ("n", Value::Null)]);
    assert_eq!(read_spans(&v, "b").events, vec![SpanReadEvent::NoSpansList { key: "b".to_string() }]);
    assert_eq!(read_spans(&v, "n").events, vec![SpanReadEvent::NoSpansList { key: "n".to_string() }]);
    assert_eq!(read_spans(&v, "a").events, vec![SpanReadEvent::SpansNotAList { key: "a".to_string(), found: "string" }]);
    assert!(read_spans(&Value::Null, "a").spans.is_empty());
}

#[test]
fn bad_span_records_are_left_out_by_place() {
    let v = Value::object(vec![(
        "t",
        Value::Array(vec![
            s("x"),
            rec(vec![("style", s("k"))]),
            rec(vec![("text", Value::Int(1))]),
            rec(vec![("text", Value::Null)]),
            rec(vec![("text", s("ok"))]),
        ]),
    )]);
    let r = read_spans(&v, "t");
    assert_eq!(
        r.events,
        vec![
            SpanReadEvent::NotARecord { index: 0, found: "string" },
            SpanReadEvent::BadText { index: 1, found: "missing" },
            SpanReadEvent::BadText { index: 2, found: "int" },
            SpanReadEvent::BadText { index: 3, found: "missing" },
        ]
    );
    assert_eq!(r.spans, vec![SpanDef::new("ok")]);
}

#[test]
fn a_bad_style_name_keeps_the_text_and_an_unknown_field_is_reported() {
    let v = Value::object(vec![(
        "t",
        Value::Array(vec![rec(vec![("text", s("a")), ("style", Value::Int(1))]), rec(vec![("text", s("b")), ("style", s(""))]), rec(vec![("text", s("c")), ("colour", s("#fff"))])]),
    )]);
    let r = read_spans(&v, "t");
    assert_eq!(
        r.events,
        vec![
            SpanReadEvent::BadStyle { index: 0, found: "int" },
            SpanReadEvent::BadStyle { index: 1, found: "empty string" },
            SpanReadEvent::UnknownField { index: 2, field: "colour".to_string() },
        ]
    );
    assert_eq!(r.spans, vec![SpanDef::new("a"), SpanDef::new("b"), SpanDef::new("c")]);
}

#[test]
fn every_event_says_where_and_what_in_words() {
    let style = [
        (StyleReadEvent::StylesNotAList { found: "int" }, vec!["'styles'", "int", "list"]),
        (StyleReadEvent::NotARecord { index: 3, found: "string" }, vec!["styles[3]", "string", "record"]),
        (StyleReadEvent::MissingId { index: 2 }, vec!["styles[2]", "no id"]),
        (bad("k", "color", "color", "int"), vec!["'k'", "'color'", "color", "int"]),
        (StyleReadEvent::UnknownField { style: "k".to_string(), field: "colour".to_string() }, vec!["'k'", "'colour'", "unknown"]),
    ];
    for (event, words) in style {
        let text = event.to_string();
        for w in words {
            assert!(text.contains(w), "'{text}' lacks '{w}'");
        }
    }
    let span = [
        (SpanReadEvent::NoSpansList { key: "hint".to_string() }, vec!["'hint'", "no list"]),
        (SpanReadEvent::SpansNotAList { key: "hint".to_string(), found: "int" }, vec!["'hint'", "int"]),
        (SpanReadEvent::NotARecord { index: 4, found: "string" }, vec!["span 4", "string", "record"]),
        (SpanReadEvent::BadText { index: 5, found: "missing" }, vec!["span 5", "'text'", "missing"]),
        (SpanReadEvent::BadStyle { index: 6, found: "int" }, vec!["span 6", "'style'", "int"]),
        (SpanReadEvent::UnknownField { index: 7, field: "colour".to_string() }, vec!["span 7", "'colour'", "unknown"]),
    ];
    for (event, words) in span {
        let text = event.to_string();
        for w in words {
            assert!(text.contains(w), "'{text}' lacks '{w}'");
        }
    }
}
