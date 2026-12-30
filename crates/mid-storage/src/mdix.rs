// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-storage.md, section "mdix.rs"
// ============================================================================
//! The two halves of an engine `.mdix` file: writing its text and reading it safely.

#[cfg(feature = "dixscript")]
use std::collections::BTreeMap;

#[cfg(feature = "dixscript")]
use dixscript::{
    Compiler::Core::Config::OperationalSettings,
    Compiler::Core::Tokenizer::{TokenType, Tokenizer},
    ErrorManager::ErrorManager,
    Runtime::{DixData, DixLoadOptions, DixLoader},
};

#[cfg(feature = "dixscript")]
pub use dixscript::Runtime::DixValue;

#[cfg(feature = "dixscript")]
use crate::error::StorageError;

/// The first lines of a file the engine writes. `@DATA(` follows.
pub const HEADER: &str = "// Brought to u by MidManStudio\n\
@CONFIG(\n  version -> \"1.0.0\"\n  features -> \"data\"\n)\n\n";

/// Appends `text` to `out` as a `.mdix` string. A raw newline must not appear in one: DixScript
/// drops the whole property without an error.
pub fn quote(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
}

/// The `@DATA` of `source`, by key. The only way the engine should read a `.mdix` file it did not
/// just write: `@IMPORTS`, `@DLM` and `@SECURITY` are refused before DixScript runs anything.
///
/// DixScript answers most syntax errors in `@DATA` with no data and no error, and every engine file
/// has data, so none at all is an error too.
///
/// # Errors
/// [`StorageError::Refused`] for one of those sections, [`StorageError::Source`] if DixScript
/// refuses the text or gets no data out of it.
#[cfg(feature = "dixscript")]
pub fn read(source: &str) -> Result<BTreeMap<String, DixValue>, StorageError> {
    if let Some(section) = refused_section(source) {
        return Err(StorageError::Refused(section));
    }
    let data = DixLoader::new_silent()
        .load_from_str(source, &DixLoadOptions::new())
        .map_err(StorageError::Source)?;
    let data = top_level(&data)?;
    if data.is_empty() {
        return Err(StorageError::Source(
            "nothing could be read from @DATA: look for a syntax error".into(),
        ));
    }
    Ok(data)
}

/// The same keys and values as `DixData::to_structural_hashmap`, which compares every flattened key
/// with every other and takes most of a minute for a level of a few thousand things. They are the
/// root entries of the data's own index.
#[cfg(feature = "dixscript")]
fn top_level(data: &DixData) -> Result<BTreeMap<String, DixValue>, StorageError> {
    let mut top = BTreeMap::new();
    for key in data.get_keys("") {
        // `nodes[0]` is a part of `nodes`, not a key of its own.
        if key.contains('[') {
            continue;
        }
        let value = data.get_value(&key).ok_or_else(|| {
            StorageError::Source(format!("`{key}.` starts no key that an engine file has"))
        })?;
        top.insert(key, value.clone());
    }
    Ok(top)
}

/// Asks DixScript's own tokenizer, so that the word in a string or a comment does not count.
#[cfg(feature = "dixscript")]
fn refused_section(source: &str) -> Option<&'static str> {
    let settings = OperationalSettings::default();
    Tokenizer::new_with_error_manager(source, &settings, ErrorManager::new_isolated_silent())
        .tokenize()
        .tokens
        .iter()
        .find_map(|token| match token.token_type {
            TokenType::SectionImports => Some("@IMPORTS"),
            TokenType::SectionDLM => Some("@DLM"),
            TokenType::SectionSecurity => Some("@SECURITY"),
            _ => None,
        })
}

#[cfg(all(test, feature = "dixscript"))]
mod tests {
    use super::*;

    #[test]
    fn the_top_keys_are_the_ones_dixscript_calls_structural() {
        for body in [
            "  a = 1\n  b = \"x.y[0]\"",
            "  a = { b = { c = 1, d = [1, 2] } }",
            "  a = [ { b = 1 }, { b = [ { c = 2 } ] } ]\n  e = []",
            "  nodes::\n    { id = \"a\", list = [1] }\n    { id = \"b\", o = { p = 1 } }",
            "  server: host = \"x\", port = 1",
            "  database.server: port = 1\n  other = 2",
        ] {
            let source = format!("{HEADER}@DATA(\n{body}\n)\n");
            let structural: BTreeMap<String, DixValue> = DixLoader::new_silent()
                .load_from_str(&source, &DixLoadOptions::new())
                .unwrap_or_else(|e| panic!("{e}\n{source}"))
                .to_structural_hashmap()
                .into_iter()
                .collect();
            assert!(!structural.is_empty(), "{source}");
            assert_eq!(read(&source).unwrap(), structural, "{source}");
        }
    }
}
