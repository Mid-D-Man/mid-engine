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
    Runtime::{DixLoadOptions, DixLoader},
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
/// # Errors
/// [`StorageError::Refused`] for one of those sections, [`StorageError::Source`] if DixScript
/// refuses the text.
#[cfg(feature = "dixscript")]
pub fn read(source: &str) -> Result<BTreeMap<String, DixValue>, StorageError> {
    if let Some(section) = refused_section(source) {
        return Err(StorageError::Refused(section));
    }
    let data = DixLoader::new_silent()
        .load_from_str(source, &DixLoadOptions::new())
        .map_err(StorageError::Source)?;
    Ok(data.to_structural_hashmap().into_iter().collect())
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
