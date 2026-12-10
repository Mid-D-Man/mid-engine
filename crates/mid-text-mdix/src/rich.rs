// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text-mdix.md, section "rich.rs"
// ============================================================================
//! The schema reader for styled spans: a `styles::` list becomes [`StyleDef`]s and a list of `{ text, style }` records becomes
//! [`SpanDef`]s.
//!
//! The same rules as [`crate::read_fonts`]: nothing fails as a whole, a record that cannot be used is left out and says why in an event,
//! in order. Nothing here looks a style or a font up; [`mid_text::StyleSheet::build`] and [`mid_text::StyleSheet::resolve`] do, and
//! report what is not there.

use std::fmt;

use mid_text::{SpanDef, StyleDef};

use crate::value::Value;

/// The key of the list of style records.
pub const STYLES_KEY: &str = "styles";

// Fields of a style record.
const STYLE_FIELDS: [&str; 10] = ["id", "font", "size", "scale", "color", "bold", "italic", "underline", "strike", "highlight"];
// Fields of a span record.
const SPAN_FIELDS: [&str; 2] = ["text", "style"];

/// A color as `0xRRGGBBAA`, from `#RRGGBB` (opaque) or `#RRGGBBAA`, in either case. `None` for anything else.
pub fn parse_color(text: &str) -> Option<u32> {
    let digits = text.strip_prefix('#')?;
    if !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    match digits.len() {
        6 => u32::from_str_radix(digits, 16).ok().map(|rgb| (rgb << 8) | 0xFF),
        8 => u32::from_str_radix(digits, 16).ok(),
        _ => None,
    }
}

/// Something the reader left out of the styles list or did not use, which did not stop the reading.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StyleReadEvent {
    /// `styles` is not a list. The sheet is empty.
    StylesNotAList {
        /// The type that was found.
        found: &'static str,
    },
    /// An item of the list is not a record. It was left out.
    NotARecord {
        /// Its place in the list, from 0.
        index: usize,
        /// The type that was found.
        found: &'static str,
    },
    /// A record has no `id`, or an empty one. It was left out.
    MissingId {
        /// Its place in the list, from 0.
        index: usize,
    },
    /// A field has the wrong type or is empty, or a color is not written as `#RRGGBB` or `#RRGGBBAA`. A bad `id` leaves the record out;
    /// any other bad field leaves out only that value.
    BadField {
        /// The style id, or `#` and the place in the list when the id is the bad field.
        style: String,
        /// The field.
        field: &'static str,
        /// What was expected.
        expected: &'static str,
        /// The type that was found, or `empty string`, or `unreadable color`.
        found: &'static str,
    },
    /// A field with a name that is not in the schema, most likely a mistake in the name. It has no effect.
    UnknownField {
        /// The style id.
        style: String,
        /// The field.
        field: String,
    },
}

impl fmt::Display for StyleReadEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StyleReadEvent::StylesNotAList { found } => write!(f, "'styles' is a {found}, not a list"),
            StyleReadEvent::NotARecord { index, found } => write!(f, "styles[{index}] is a {found}, not a record; left out"),
            StyleReadEvent::MissingId { index } => write!(f, "styles[{index}] has no id; left out"),
            StyleReadEvent::BadField { style, field, expected, found } => write!(f, "style '{style}': '{field}' should be a {expected}, found {found}"),
            StyleReadEvent::UnknownField { style, field } => write!(f, "style '{style}': unknown field '{field}'"),
        }
    }
}

/// What [`read_styles`] found.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StylesRead {
    /// The definitions that could be read, in the order of the list.
    pub defs: Vec<StyleDef>,
    /// What was left out or not used, record by record, in order.
    pub events: Vec<StyleReadEvent>,
}

// What one field gave.
enum Got<T> {
    Absent,
    Bad,
    Is(T),
}

fn string(style: &str, field: &'static str, value: Option<&Value>, events: &mut Vec<StyleReadEvent>) -> Got<String> {
    let found = match value {
        None | Some(Value::Null) => return Got::Absent,
        Some(Value::Str(s)) if !s.is_empty() => return Got::Is(s.clone()),
        Some(Value::Str(_)) => "empty string",
        Some(other) => other.type_name(),
    };
    events.push(StyleReadEvent::BadField { style: style.to_string(), field, expected: "non-empty string", found });
    Got::Bad
}

fn number(style: &str, field: &'static str, value: Option<&Value>, events: &mut Vec<StyleReadEvent>) -> Got<f32> {
    match value {
        None | Some(Value::Null) => Got::Absent,
        Some(Value::Int(i)) => Got::Is(*i as f32),
        Some(Value::Float(x)) => Got::Is(*x as f32),
        Some(other) => {
            events.push(StyleReadEvent::BadField { style: style.to_string(), field, expected: "number", found: other.type_name() });
            Got::Bad
        }
    }
}

fn flag(style: &str, field: &'static str, value: Option<&Value>, events: &mut Vec<StyleReadEvent>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(other) => {
            events.push(StyleReadEvent::BadField { style: style.to_string(), field, expected: "bool", found: other.type_name() });
            false
        }
    }
}

fn color(style: &str, field: &'static str, value: Option<&Value>, events: &mut Vec<StyleReadEvent>) -> Option<u32> {
    match value {
        None | Some(Value::Null) => None,
        Some(Value::Str(s)) => {
            let parsed = parse_color(s);
            if parsed.is_none() {
                events.push(StyleReadEvent::BadField { style: style.to_string(), field, expected: "color (#RRGGBB or #RRGGBBAA)", found: "unreadable color" });
            }
            parsed
        }
        Some(other) => {
            events.push(StyleReadEvent::BadField { style: style.to_string(), field, expected: "color (#RRGGBB or #RRGGBBAA)", found: other.type_name() });
            None
        }
    }
}

/// Reads the `styles` list of `root`, an object. A missing `styles` entry is an empty list and not an event, since a text may use no
/// styles; `fonts` is the entry that tells a file that DixScript emptied.
pub fn read_styles(root: &Value) -> StylesRead {
    let mut out = StylesRead::default();
    match root.get(STYLES_KEY) {
        None | Some(Value::Null) => {}
        Some(Value::Array(items)) => {
            for (index, item) in items.iter().enumerate() {
                read_style(index, item, &mut out);
            }
        }
        Some(other) => out.events.push(StyleReadEvent::StylesNotAList { found: other.type_name() }),
    }
    out
}

fn read_style(index: usize, item: &Value, out: &mut StylesRead) {
    let Value::Object(entries) = item else {
        out.events.push(StyleReadEvent::NotARecord { index, found: item.type_name() });
        return;
    };
    let id = match item.get("id") {
        None | Some(Value::Null) => {
            out.events.push(StyleReadEvent::MissingId { index });
            return;
        }
        Some(Value::Str(s)) if s.is_empty() => {
            out.events.push(StyleReadEvent::MissingId { index });
            return;
        }
        Some(Value::Str(s)) => s.clone(),
        Some(other) => {
            out.events.push(StyleReadEvent::BadField { style: format!("#{index}"), field: "id", expected: "non-empty string", found: other.type_name() });
            return;
        }
    };
    let ev = &mut out.events;
    let mut def = StyleDef::new(&id);
    if let Got::Is(f) = string(&id, "font", item.get("font"), ev) {
        def.font = Some(f);
    }
    if let Got::Is(v) = number(&id, "size", item.get("size"), ev) {
        def.size = Some(v);
    }
    if let Got::Is(v) = number(&id, "scale", item.get("scale"), ev) {
        def.scale = Some(v);
    }
    def.color = color(&id, "color", item.get("color"), ev);
    def.bold = flag(&id, "bold", item.get("bold"), ev);
    def.italic = flag(&id, "italic", item.get("italic"), ev);
    def.underline = flag(&id, "underline", item.get("underline"), ev);
    def.strike = flag(&id, "strike", item.get("strike"), ev);
    def.highlight = color(&id, "highlight", item.get("highlight"), ev);
    for (key, _) in entries {
        if !STYLE_FIELDS.contains(&key.as_str()) {
            ev.push(StyleReadEvent::UnknownField { style: id.clone(), field: key.clone() });
        }
    }
    out.defs.push(def);
}

/// Something the reader left out of a list of spans or did not use, which did not stop the reading.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpanReadEvent {
    /// The value has no entry under the key that was asked for.
    NoSpansList {
        /// The key.
        key: String,
    },
    /// The entry is not a list.
    SpansNotAList {
        /// The key.
        key: String,
        /// The type that was found.
        found: &'static str,
    },
    /// An item of the list is not a record. It was left out.
    NotARecord {
        /// Its place in the list, from 0.
        index: usize,
        /// The type that was found.
        found: &'static str,
    },
    /// A record has no `text`, or a `text` that is not a string. It was left out.
    BadText {
        /// Its place in the list, from 0.
        index: usize,
        /// The type that was found, or `missing`.
        found: &'static str,
    },
    /// A `style` that is not a non-empty string. The span is kept, with the text's own style.
    BadStyle {
        /// Its place in the list, from 0.
        index: usize,
        /// The type that was found, or `empty string`.
        found: &'static str,
    },
    /// A field with a name that is not in the schema. It has no effect.
    UnknownField {
        /// Its place in the list, from 0.
        index: usize,
        /// The field.
        field: String,
    },
}

impl fmt::Display for SpanReadEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SpanReadEvent::NoSpansList { key } => write!(f, "no list of spans under '{key}'"),
            SpanReadEvent::SpansNotAList { key, found } => write!(f, "'{key}' is a {found}, not a list of spans"),
            SpanReadEvent::NotARecord { index, found } => write!(f, "span {index} is a {found}, not a record; left out"),
            SpanReadEvent::BadText { index, found } => write!(f, "span {index}: 'text' should be a string, found {found}; left out"),
            SpanReadEvent::BadStyle { index, found } => write!(f, "span {index}: 'style' should be a non-empty string, found {found}; the text's own style is used"),
            SpanReadEvent::UnknownField { index, field } => write!(f, "span {index}: unknown field '{field}'"),
        }
    }
}

/// What [`read_spans`] found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpansRead {
    /// The spans that could be read, in order.
    pub spans: Vec<SpanDef>,
    /// What was left out or not used, in order.
    pub events: Vec<SpanReadEvent>,
}

/// Reads the list of `{ text, style }` records under `key` in `root`, an object. An empty `text` is a span and is kept.
pub fn read_spans(root: &Value, key: &str) -> SpansRead {
    let mut out = SpansRead::default();
    let items = match root.get(key) {
        None | Some(Value::Null) => {
            out.events.push(SpanReadEvent::NoSpansList { key: key.to_string() });
            return out;
        }
        Some(Value::Array(items)) => items,
        Some(other) => {
            out.events.push(SpanReadEvent::SpansNotAList { key: key.to_string(), found: other.type_name() });
            return out;
        }
    };
    for (index, item) in items.iter().enumerate() {
        let Value::Object(entries) = item else {
            out.events.push(SpanReadEvent::NotARecord { index, found: item.type_name() });
            continue;
        };
        let text = match item.get("text") {
            Some(Value::Str(s)) => s.clone(),
            None | Some(Value::Null) => {
                out.events.push(SpanReadEvent::BadText { index, found: "missing" });
                continue;
            }
            Some(other) => {
                out.events.push(SpanReadEvent::BadText { index, found: other.type_name() });
                continue;
            }
        };
        let mut span = SpanDef::new(&text);
        match item.get("style") {
            None | Some(Value::Null) => {}
            Some(Value::Str(s)) if !s.is_empty() => span.style = Some(s.clone()),
            Some(Value::Str(_)) => out.events.push(SpanReadEvent::BadStyle { index, found: "empty string" }),
            Some(other) => out.events.push(SpanReadEvent::BadStyle { index, found: other.type_name() }),
        }
        for (k, _) in entries {
            if !SPAN_FIELDS.contains(&k.as_str()) {
                out.events.push(SpanReadEvent::UnknownField { index, field: k.clone() });
            }
        }
        out.spans.push(span);
    }
    out
}
