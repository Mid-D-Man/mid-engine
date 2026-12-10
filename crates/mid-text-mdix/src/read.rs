// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text-mdix.md, section "read.rs"
// ============================================================================
//! The schema reader: a value tree with a `fonts` list in it becomes [`FontDef`]s and a general fallback list.
//!
//! The reader never fails as a whole. A record it cannot use is left out and says why in an event, in order, so a file with one bad font
//! still gives the others (the way `msx` treats a shader it cannot load). Nothing here touches a file or the font bytes; see
//! [`crate::FontFile`] for that.

use std::fmt;

use mid_text::{FontDef, FontSource};

use crate::value::Value;

/// The key of the list of font records.
pub const FONTS_KEY: &str = "fonts";
/// The key of the general fallback list: fonts tried after a font's own fallbacks, for every text.
pub const GENERAL_KEY: &str = "general_fallbacks";

// Fields a record may carry and this crate uses.
const KNOWN: [&str; 6] = ["id", "source_ref", "source_raw", "fallbacks", "bold", "italic"];
// Fields the design names and nothing reads yet: reported as unused, not as a mistake in the name.
const UNUSED: [&str; 3] = ["face", "metrics", "missing_glyph"];

/// Something the reader left out or did not use, which did not stop the reading.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadEvent {
    /// The value has no `fonts` entry. DixScript drops the whole data section, without an error, when a plain `key = value` follows a
    /// group array, so a file with the fonts list first and a plain key after it ends here.
    NoFontsList,
    /// `fonts` is not a list.
    FontsNotAList {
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
    /// A field has the wrong type or is empty. A bad `id`, `source_ref` or `source_raw` leaves the record out; a bad `fallbacks`
    /// entry, `bold` or `italic` leaves out only that value.
    BadField {
        /// The font id, or `#` and the place in the list when the id is the bad field.
        font: String,
        /// The field, with the place in the list for an entry of a list (`fallbacks[1]`).
        field: String,
        /// What was expected.
        expected: &'static str,
        /// The type that was found, or `empty string`.
        found: &'static str,
    },
    /// A record has neither `source_ref` nor `source_raw`. It was left out.
    NoSource {
        /// The font id.
        font: String,
    },
    /// A record has both `source_ref` and `source_raw`. It was left out, since it is not clear which one is meant.
    TwoSources {
        /// The font id.
        font: String,
    },
    /// A field that the design names and nothing reads yet (`face`, `metrics`, `missing_glyph`). It has no effect.
    UnusedField {
        /// The font id.
        font: String,
        /// The field.
        field: String,
    },
    /// A field with a name that is not in the schema, most likely a mistake in the name. It has no effect.
    UnknownField {
        /// The font id.
        font: String,
        /// The field.
        field: String,
    },
    /// `general_fallbacks` is not a list. The general list is empty.
    BadGeneralList {
        /// The type that was found.
        found: &'static str,
    },
    /// An entry of `general_fallbacks` is not a non-empty string. It was left out.
    BadGeneralEntry {
        /// Its place in the list, from 0.
        index: usize,
        /// The type that was found, or `empty string`.
        found: &'static str,
    },
}

impl fmt::Display for ReadEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReadEvent::NoFontsList => write!(f, "no 'fonts' list was found (a plain key after a group array makes DixScript drop the whole data section)"),
            ReadEvent::FontsNotAList { found } => write!(f, "'fonts' is a {found}, not a list"),
            ReadEvent::NotARecord { index, found } => write!(f, "fonts[{index}] is a {found}, not a record; left out"),
            ReadEvent::MissingId { index } => write!(f, "fonts[{index}] has no id; left out"),
            ReadEvent::BadField { font, field, expected, found } => write!(f, "font '{font}': '{field}' should be a {expected}, found {found}"),
            ReadEvent::NoSource { font } => write!(f, "font '{font}': neither 'source_ref' nor 'source_raw' is given; left out"),
            ReadEvent::TwoSources { font } => write!(f, "font '{font}': both 'source_ref' and 'source_raw' are given; left out"),
            ReadEvent::UnusedField { font, field } => write!(f, "font '{font}': '{field}' is not used yet"),
            ReadEvent::UnknownField { font, field } => write!(f, "font '{font}': unknown field '{field}'"),
            ReadEvent::BadGeneralList { found } => write!(f, "'general_fallbacks' is a {found}, not a list"),
            ReadEvent::BadGeneralEntry { index, found } => write!(f, "general_fallbacks[{index}] is {found}, not a font id; left out"),
        }
    }
}

/// What [`read_fonts`] found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FontsRead {
    /// The definitions that could be read, in the order of the list.
    pub defs: Vec<FontDef>,
    /// The general fallback ids, in order.
    pub general: Vec<String>,
    /// What was left out or not used: first the events of the `fonts` list, record by record, then those of the general list.
    pub events: Vec<ReadEvent>,
}

// What one field gave.
enum Field {
    Absent,
    Bad,
    Text(String),
}

// A non-empty string, or why not. A null or a missing field is absent and says nothing.
fn text(font: &str, field: &str, value: Option<&Value>, events: &mut Vec<ReadEvent>) -> Field {
    let found = match value {
        None | Some(Value::Null) => return Field::Absent,
        Some(Value::Str(s)) if !s.is_empty() => return Field::Text(s.clone()),
        Some(Value::Str(_)) => "empty string",
        Some(other) => other.type_name(),
    };
    events.push(ReadEvent::BadField { font: font.to_string(), field: field.to_string(), expected: "non-empty string", found });
    Field::Bad
}

/// Reads the `fonts` list and the `general_fallbacks` list of `root`, an object.
///
/// Nothing is checked against the other definitions here: whether a fallback names a font that exists is decided when the fonts load
/// (`mid_text::FontLibrary::build`), which knows which ones loaded.
pub fn read_fonts(root: &Value) -> FontsRead {
    let mut out = FontsRead::default();
    match root.get(FONTS_KEY) {
        None | Some(Value::Null) => out.events.push(ReadEvent::NoFontsList),
        Some(Value::Array(items)) => {
            for (index, item) in items.iter().enumerate() {
                read_def(index, item, &mut out);
            }
        }
        Some(other) => out.events.push(ReadEvent::FontsNotAList { found: other.type_name() }),
    }
    match root.get(GENERAL_KEY) {
        None | Some(Value::Null) => {}
        Some(Value::Array(items)) => {
            for (index, item) in items.iter().enumerate() {
                match item {
                    Value::Str(s) if !s.is_empty() => out.general.push(s.clone()),
                    Value::Str(_) => out.events.push(ReadEvent::BadGeneralEntry { index, found: "empty string" }),
                    other => out.events.push(ReadEvent::BadGeneralEntry { index, found: other.type_name() }),
                }
            }
        }
        Some(other) => out.events.push(ReadEvent::BadGeneralList { found: other.type_name() }),
    }
    out
}

fn read_def(index: usize, item: &Value, out: &mut FontsRead) {
    let Value::Object(entries) = item else {
        out.events.push(ReadEvent::NotARecord { index, found: item.type_name() });
        return;
    };
    let id = match item.get("id") {
        None | Some(Value::Null) => {
            out.events.push(ReadEvent::MissingId { index });
            return;
        }
        Some(Value::Str(s)) if s.is_empty() => {
            out.events.push(ReadEvent::MissingId { index });
            return;
        }
        Some(Value::Str(s)) => s.clone(),
        Some(other) => {
            out.events.push(ReadEvent::BadField { font: format!("#{index}"), field: "id".to_string(), expected: "non-empty string", found: other.type_name() });
            return;
        }
    };
    let events = &mut out.events;
    let source_ref = text(&id, "source_ref", item.get("source_ref"), events);
    let source_raw = text(&id, "source_raw", item.get("source_raw"), events);
    let mut fallbacks = Vec::new();
    match item.get("fallbacks") {
        None | Some(Value::Null) => {}
        Some(Value::Array(list)) => {
            for (i, entry) in list.iter().enumerate() {
                match entry {
                    Value::Str(s) if !s.is_empty() => fallbacks.push(s.clone()),
                    Value::Str(_) => events.push(ReadEvent::BadField { font: id.clone(), field: format!("fallbacks[{i}]"), expected: "non-empty string", found: "empty string" }),
                    other => events.push(ReadEvent::BadField { font: id.clone(), field: format!("fallbacks[{i}]"), expected: "non-empty string", found: other.type_name() }),
                }
            }
        }
        Some(other) => events.push(ReadEvent::BadField { font: id.clone(), field: "fallbacks".to_string(), expected: "list of strings", found: other.type_name() }),
    }
    let bold = text(&id, "bold", item.get("bold"), events);
    let italic = text(&id, "italic", item.get("italic"), events);
    for (key, _) in entries {
        if KNOWN.contains(&key.as_str()) {
            continue;
        }
        if UNUSED.contains(&key.as_str()) {
            events.push(ReadEvent::UnusedField { font: id.clone(), field: key.clone() });
        } else {
            events.push(ReadEvent::UnknownField { font: id.clone(), field: key.clone() });
        }
    }
    let source = match (source_ref, source_raw) {
        // A source field that was given and was bad has said so already, and the record cannot be trusted to mean the other one.
        (Field::Bad, _) | (_, Field::Bad) => return,
        (Field::Text(_), Field::Text(_)) => {
            events.push(ReadEvent::TwoSources { font: id });
            return;
        }
        (Field::Text(path), _) => FontSource::Path(path),
        (_, Field::Text(block)) => FontSource::Embedded(block),
        (Field::Absent, Field::Absent) => {
            events.push(ReadEvent::NoSource { font: id });
            return;
        }
    };
    let partner = |f: Field| match f {
        Field::Text(s) => Some(s),
        _ => None,
    };
    out.defs.push(FontDef { id, source, fallbacks, bold: partner(bold), italic: partner(italic) });
}
