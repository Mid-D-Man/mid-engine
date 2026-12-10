// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text-mdix.md, section "dix.rs"
// ============================================================================
//! The DixScript v1.0.0 adapter (feature `dixscript`).
//!
//! The published 1.0.0 crate has no `@RAW` section, so a file read here can name fonts by `source_ref` only; a `source_raw` reads fine
//! and its bytes come from the host ([`FontFile::with_raw`]) until a DixScript with the raw section is published.

use std::fmt;
use std::path::Path;

use dixscript::Runtime::{DixData, DixLoadOptions, DixLoader, DixValue};

use crate::file::{FontFile, FontLoad};
use crate::read::{FONTS_KEY, GENERAL_KEY};
use crate::rich::{read_spans, read_styles, SpansRead, StylesRead, STYLES_KEY};
use crate::value::Value;

/// Why a fonts file could not be read at all. A file that reads but has bad records is not an error; the records say so in events.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DixError {
    /// The file could not be read.
    Io {
        /// The path.
        path: String,
        /// What the operating system said.
        message: String,
    },
    /// DixScript refused the source.
    Source(String),
}

impl fmt::Display for DixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DixError::Io { path, message } => write!(f, "cannot read '{path}': {message}"),
            DixError::Source(message) => write!(f, "DixScript refused the source: {message}"),
        }
    }
}

impl std::error::Error for DixError {}

/// Converts a loaded DixScript value into the source-neutral tree. Object fields come out of a hash map in arbitrary order, so they are
/// sorted by name to keep events deterministic. Dates, timestamps, blobs, regexes and colors become strings, and an enum value becomes
/// the name of its variant; the schema has no use for them, so they fail as a type error where a field is used.
pub fn from_dix(value: &DixValue) -> Value {
    match value {
        DixValue::Null => Value::Null,
        DixValue::Bool(b) => Value::Bool(*b),
        DixValue::Int(i) => Value::Int(i64::from(*i)),
        DixValue::Long(l) => Value::Int(*l),
        DixValue::Float(f) => Value::Float(f64::from(*f)),
        DixValue::Double(d) => Value::Float(*d),
        DixValue::String(s) | DixValue::Date(s) | DixValue::Timestamp(s) | DixValue::Blob(s) | DixValue::Regex(s) | DixValue::HexColor(s) => {
            Value::Str(s.clone())
        }
        DixValue::Enum { field_name, .. } => Value::Str(field_name.clone()),
        DixValue::Array(items) | DixValue::Tuple(items) => Value::Array(items.iter().map(from_dix).collect()),
        DixValue::Object(map) => {
            let mut entries: Vec<(String, Value)> = map.iter().map(|(k, v)| (k.clone(), from_dix(v))).collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            Value::Object(entries)
        }
    }
}

/// The root a schema reader takes, made of the entries of a loaded file under `keys`. An entry the file lacks is left out, and the
/// reader says so where it matters.
pub fn root_value_of(data: &DixData, keys: &[&str]) -> Value {
    let mut entries = Vec::new();
    for key in keys {
        if let Some(value) = data.get_value(key) {
            entries.push((key.to_string(), from_dix(value)));
        }
    }
    Value::Object(entries)
}

/// The root the fonts reader takes: the `fonts` and `general_fallbacks` entries.
pub fn root_value(data: &DixData) -> Value {
    root_value_of(data, &[FONTS_KEY, GENERAL_KEY])
}

fn load(source: &str) -> Result<DixData, DixError> {
    DixLoader::new_silent().load_from_str(source, &DixLoadOptions::new()).map_err(DixError::Source)
}

/// The styles and the span lists of a `.mdix` file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RichRead {
    /// The `styles` list.
    pub styles: StylesRead,
    /// One result for each key that was asked for, in the order asked.
    pub spans: Vec<(String, SpansRead)>,
}

/// Reads the `styles` list of `.mdix` source text and the lists of spans under `span_keys`. The source is loaded once.
pub fn rich_from_str(source: &str, span_keys: &[&str]) -> Result<RichRead, DixError> {
    let data = load(source)?;
    let mut keys = vec![STYLES_KEY];
    keys.extend_from_slice(span_keys);
    let root = root_value_of(&data, &keys);
    Ok(RichRead { styles: read_styles(&root), spans: span_keys.iter().map(|k| (k.to_string(), read_spans(&root, k))).collect() })
}

/// Reads a `.mdix` file as [`rich_from_str`] does.
pub fn rich_from_file(path: &Path, span_keys: &[&str]) -> Result<RichRead, DixError> {
    let source = std::fs::read_to_string(path).map_err(|e| DixError::Io { path: path.display().to_string(), message: e.to_string() })?;
    rich_from_str(&source, span_keys)
}

/// Reads `.mdix` source text. `source_ref` paths need a base directory, which [`FontFile::with_base_dir`] sets.
pub fn fonts_from_str(source: &str) -> Result<FontFile, DixError> {
    Ok(FontFile::from_value(&root_value(&load(source)?)))
}

/// Reads a `.mdix` file. Its directory is the base of every `source_ref`.
pub fn fonts_from_file(path: &Path) -> Result<FontFile, DixError> {
    let source = std::fs::read_to_string(path).map_err(|e| DixError::Io { path: path.display().to_string(), message: e.to_string() })?;
    let file = fonts_from_str(&source)?;
    Ok(match path.parent() {
        Some(dir) => file.with_base_dir(dir),
        None => file,
    })
}

/// Reads a `.mdix` file and loads its fonts: [`fonts_from_file`] and [`FontFile::load`].
pub fn load_fonts_file(path: &Path) -> Result<FontLoad, DixError> {
    fonts_from_file(path).map(FontFile::load)
}
