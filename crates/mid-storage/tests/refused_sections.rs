// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-storage.md, section "mdix.rs"
// ============================================================================
//! `mdix::read` against files that try to reach outside their own text.
#![cfg(feature = "dixscript")]

use mid_storage::{mdix, StorageError};

fn refused(source: &str) -> Option<&'static str> {
    match mdix::read(source) {
        Err(StorageError::Refused(section)) => Some(section),
        _ => None,
    }
}

#[test]
fn sections_that_reach_outside_are_refused() {
    let data = "@DATA(\n  a = 1\n)\n";
    for (section, name) in [
        ("@IMPORTS(\n  other from \"./other.mdix\"\n)\n", "@IMPORTS"),
        // DixScript takes the keyword in any case.
        ("@imports(\n  other from \"./other.mdix\"\n)\n", "@IMPORTS"),
        ("@DLM(\n)\n", "@DLM"),
        ("@SECURITY(\n)\n", "@SECURITY"),
    ] {
        let source = format!("{}{section}{data}", mdix::HEADER);
        assert_eq!(refused(&source), Some(name), "{source}");
        // Without a header, and after the data.
        assert_eq!(refused(&format!("{data}{section}")), Some(name));
    }
}

#[test]
fn the_words_in_a_string_or_a_comment_are_not_sections() {
    let source = format!(
        "{}// @IMPORTS( other from \"x\" )\n@DATA(\n  a = \"@IMPORTS( @DLM( @SECURITY(\"\n)\n",
        mdix::HEADER
    );
    let data = mdix::read(&source).unwrap_or_else(|e| panic!("{e}\n{source}"));
    assert!(data.contains_key("a"));
}
