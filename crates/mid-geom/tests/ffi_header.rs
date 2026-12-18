// crates/mid-geom/tests/ffi_header.rs
// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "tests/ffi_header.rs"
// ============================================================================
//! The hand-written C header must agree with the Rust source it describes.
//!
//! `ffi-smoke-test/mid_geom.h` is written by hand (no cbindgen), so nothing stops a function
//! from being added to `src/ffi.rs` or `src/ffi_mesh.rs` and forgotten there, or from changing
//! an argument list on one side only. This test reads all three files as text and compares:
//!
//! * the set of `mid_*` function names (both directions),
//! * the number of arguments of each,
//! * the `MID_GEOM_*` status numbers against [`MidGeomStatus`].
//!
//! It cannot see argument *types*; the C smoke test, compiled against the header and run against
//! the real library, is what catches a wrong type or layout.

use std::collections::BTreeMap;

use mid_geom::ffi_mesh::MidGeomStatus;

const HEADER: &str = include_str!("../ffi-smoke-test/mid_geom.h");
const SHAPES: &str = include_str!("../src/ffi.rs");
const MESH: &str = include_str!("../src/ffi_mesh.rs");

/// Number of comma-separated entries in an argument list; `void` or blank is zero.
fn arg_count(args: &str) -> usize {
    let args = args.trim();
    if args.is_empty() || args == "void" {
        return 0;
    }
    args.split(',').filter(|a| !a.trim().is_empty()).count()
}

/// `name(args)` pairs found by scanning `text` for `needle` followed by a `mid_` name.
fn functions_after(text: &str, needle: &str) -> BTreeMap<String, usize> {
    let mut found = BTreeMap::new();
    let mut rest = text;
    while let Some(at) = rest.find(needle) {
        rest = &rest[at + needle.len()..];
        let name_len = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        let name = &rest[..name_len];
        if !name.starts_with("mid_") || !rest[name_len..].starts_with('(') {
            continue;
        }
        let close = rest.find(')').expect("unterminated argument list");
        let args = &rest[name_len + 1..close];
        assert!(
            found.insert(name.to_string(), arg_count(args)).is_none(),
            "{name} is defined twice"
        );
    }
    found
}

/// The exported functions of a Rust source file, above its test module.
fn rust_exports(src: &str) -> BTreeMap<String, usize> {
    let non_test = src.split("#[cfg(test)]").next().unwrap();
    functions_after(non_test, "extern \"C\" fn ")
}

/// The functions the header declares: comments removed, statements split on `;`.
fn header_functions() -> BTreeMap<String, usize> {
    let code: String = HEADER
        .lines()
        .map(|l| l.split("//").next().unwrap())
        .collect::<Vec<_>>()
        .join("\n");
    let mut found = BTreeMap::new();
    for stmt in code.split(';') {
        // A declaration is `<type> mid_name(<args>)`; the name is the word before the `(`.
        let Some(open) = stmt.find('(') else { continue };
        let before = stmt[..open].trim_end();
        let name = before
            .rsplit(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .next()
            .unwrap();
        if !name.starts_with("mid_") {
            continue;
        }
        let close = stmt.rfind(')').expect("unterminated argument list");
        assert!(
            found
                .insert(name.to_string(), arg_count(&stmt[open + 1..close]))
                .is_none(),
            "{name} is declared twice in the header"
        );
    }
    found
}

#[test]
fn the_header_declares_exactly_the_exported_functions() {
    let mut rust = rust_exports(SHAPES);
    for (name, n) in rust_exports(MESH) {
        assert!(rust.insert(name.clone(), n).is_none(), "{name} is exported by both files");
    }
    let header = header_functions();

    let missing: Vec<_> = rust.keys().filter(|k| !header.contains_key(*k)).collect();
    let extra: Vec<_> = header.keys().filter(|k| !rust.contains_key(*k)).collect();
    assert!(missing.is_empty(), "exported by Rust but not in the header: {missing:?}");
    assert!(extra.is_empty(), "declared in the header but not exported: {extra:?}");

    // Sanity: the scan found real numbers of functions, not two empty sets.
    assert!(rust.len() >= 90, "only {} exports found", rust.len());
}

#[test]
fn every_function_has_the_same_argument_count_on_both_sides() {
    let mut rust = rust_exports(SHAPES);
    rust.extend(rust_exports(MESH));
    let header = header_functions();
    for (name, want) in &rust {
        assert_eq!(header.get(name), Some(want), "argument count of {name}");
    }
}

#[test]
fn the_header_status_numbers_match_the_enum() {
    let table = [
        ("MID_GEOM_OK", MidGeomStatus::Ok as i32),
        ("MID_GEOM_NULL_POINTER", MidGeomStatus::NullPointer as i32),
        ("MID_GEOM_INVALID_ARGUMENT", MidGeomStatus::InvalidArgument as i32),
        ("MID_GEOM_INTERNAL_PANIC", MidGeomStatus::InternalPanic as i32),
        ("MID_GEOM_INVALID_MESH", MidGeomStatus::InvalidMesh as i32),
        ("MID_GEOM_BUFFER_TOO_SMALL", MidGeomStatus::BufferTooSmall as i32),
        ("MID_GEOM_OUT_OF_RANGE", MidGeomStatus::OutOfRange as i32),
    ];
    for (name, want) in table {
        let line = HEADER
            .lines()
            .find(|l| l.starts_with("#define ") && l.split_whitespace().nth(1) == Some(name))
            .unwrap_or_else(|| panic!("{name} is not defined in the header"));
        let value: i32 = line
            .split_whitespace()
            .nth(2)
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| panic!("{name} has no number: {line}"));
        assert_eq!(value, want, "{name}");
    }
    // And the header defines no status the enum lacks.
    let defined = HEADER
        .lines()
        .filter(|l| l.starts_with("#define MID_GEOM_") && !l.contains("MID_GEOM_H"))
        .count();
    assert_eq!(defined, table.len());
}

#[test]
fn the_scan_notices_a_missing_declaration() {
    // The scanner itself: given a source with one function the header text lacks, it must see it.
    let probe = "pub unsafe extern \"C\" fn mid_probe_only(a: u32, b: *const u8) -> i32 { 0 }";
    let found = rust_exports(probe);
    assert_eq!(found.get("mid_probe_only"), Some(&2));
    assert!(!header_functions().contains_key("mid_probe_only"));
    // A multi-line argument list with a trailing comma counts its arguments, not its commas.
    let multi = "pub extern \"C\" fn mid_multi(\n    a: u32,\n    b: u32,\n) -> i32 { 0 }";
    assert_eq!(rust_exports(multi).get("mid_multi"), Some(&2));
    assert_eq!(rust_exports("pub extern \"C\" fn mid_none() -> i32 { 0 }").get("mid_none"), Some(&0));
}
