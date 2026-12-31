// crates/mid-parry/tests/ffi_header.rs
// Added by Mid Engine (Apache-2.0): verifies ffi-smoke-test/mid_parry.h matches src/ffi/*.rs (FFI Step 2).
//! Ensures the hand-written C header matches every exported `mid_parry_*` symbol,
//! argument count, and `MID_PARRY_*` status constant in `src/ffi/`.

use std::collections::BTreeMap;

use mid_parry::ffi::{MidParryCastStatus, MidParryStatus};

const HEADER: &str = include_str!("../ffi-smoke-test/mid_parry.h");
const SOURCES: &[(&str, &str)] = &[
    ("mod.rs", include_str!("../src/ffi/mod.rs")),
    ("shapes.rs", include_str!("../src/ffi/shapes.rs")),
    ("ray.rs", include_str!("../src/ffi/ray.rs")),
    ("queries.rs", include_str!("../src/ffi/queries.rs")),
    ("point.rs", include_str!("../src/ffi/point.rs")),
    ("sweep.rs", include_str!("../src/ffi/sweep.rs")),
];

fn arg_count(args: &str) -> usize {
    let args = args.trim();
    if args.is_empty() || args == "void" {
        return 0;
    }
    args.split(',').filter(|a| !a.trim().is_empty()).count()
}

fn rust_exports(src: &str) -> BTreeMap<String, usize> {
    let non_test = src.split("#[cfg(test)]").next().unwrap();
    let needle = "extern \"C\" fn ";
    let mut found = BTreeMap::new();
    let mut rest = non_test;
    while let Some(at) = rest.find(needle) {
        rest = &rest[at + needle.len()..];
        let name_len = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        let name = &rest[..name_len];
        if !name.starts_with("mid_parry_") || !rest[name_len..].starts_with('(') {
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

fn all_rust_exports() -> BTreeMap<String, usize> {
    let mut all = BTreeMap::new();
    for (file, src) in SOURCES {
        for (name, count) in rust_exports(src) {
            assert!(
                all.insert(name.clone(), count).is_none(),
                "{name} exported in multiple files (seen again in {file})"
            );
        }
    }
    all
}

fn header_functions() -> BTreeMap<String, usize> {
    let code: String = HEADER
        .lines()
        .map(|l| l.split("//").next().unwrap())
        .collect::<Vec<_>>()
        .join("\n");
    let mut found = BTreeMap::new();
    for stmt in code.split(';') {
        let Some(open) = stmt.find('(') else { continue };
        let before = stmt[..open].trim_end();
        let name = before
            .rsplit(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .next()
            .unwrap();
        if !name.starts_with("mid_parry_") {
            continue;
        }
        let close = stmt.rfind(')').expect("unterminated argument list");
        assert!(
            found
                .insert(name.to_string(), arg_count(&stmt[open + 1..close]))
                .is_none(),
            "{name} is declared twice in mid_parry.h"
        );
    }
    found
}

#[test]
fn header_declares_exact_exported_functions() {
    let rust = all_rust_exports();
    let header = header_functions();
    let missing: Vec<_> = rust.keys().filter(|k| !header.contains_key(*k)).collect();
    let extra: Vec<_> = header.keys().filter(|k| !rust.contains_key(*k)).collect();
    assert!(missing.is_empty(), "exported by Rust but missing in mid_parry.h: {missing:?}");
    assert!(extra.is_empty(), "declared in mid_parry.h but not exported by Rust: {extra:?}");
    assert_eq!(rust.len(), 31, "expected 31 Step 2 FFI exports, found {}", rust.len());
}

#[test]
fn argument_counts_match() {
    let rust = all_rust_exports();
    let header = header_functions();
    for (name, want) in &rust {
        assert_eq!(header.get(name), Some(want), "argument count mismatch for {name}");
    }
}

#[test]
fn status_codes_match_enum() {
    let table = [
        ("MID_PARRY_OK", MidParryStatus::Ok as i32),
        ("MID_PARRY_NULL_POINTER", MidParryStatus::NullPointer as i32),
        ("MID_PARRY_INVALID_ARGUMENT", MidParryStatus::InvalidArgument as i32),
        ("MID_PARRY_INTERNAL_PANIC", MidParryStatus::InternalPanic as i32),
        ("MID_PARRY_UNSUPPORTED", MidParryStatus::Unsupported as i32),
    ];
    for (name, want) in table {
        let line = HEADER
            .lines()
            .find(|l| l.starts_with("#define ") && l.split_whitespace().nth(1) == Some(name))
            .unwrap_or_else(|| panic!("{name} is not defined in mid_parry.h"));
        let value: i32 = line
            .split_whitespace()
            .nth(2)
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| panic!("{name} has no numeric value: {line}"));
        assert_eq!(value, want, "{name}");
    }
    let defined = HEADER
        .lines()
        .filter(|l| {
            l.starts_with("#define MID_PARRY_")
                && !l.contains("MID_PARRY_H")
                && !l.starts_with("#define MID_PARRY_CAST_")
        })
        .count();
    assert_eq!(defined, table.len());
}

#[test]
fn cast_status_codes_match_enum() {
    let table = [
        ("MID_PARRY_CAST_OUT_OF_ITERATIONS", MidParryCastStatus::OutOfIterations as i32),
        ("MID_PARRY_CAST_CONVERGED", MidParryCastStatus::Converged as i32),
        ("MID_PARRY_CAST_FAILED", MidParryCastStatus::Failed as i32),
        (
            "MID_PARRY_CAST_PENETRATING_OR_WITHIN_TARGET",
            MidParryCastStatus::PenetratingOrWithinTargetDist as i32,
        ),
    ];
    for (name, want) in table {
        let line = HEADER
            .lines()
            .find(|l| l.starts_with("#define ") && l.split_whitespace().nth(1) == Some(name))
            .unwrap_or_else(|| panic!("{name} is not defined in mid_parry.h"));
        let value: i32 = line
            .split_whitespace()
            .nth(2)
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| panic!("{name} has no numeric value: {line}"));
        assert_eq!(value, want, "{name}");
    }
    let defined = HEADER
        .lines()
        .filter(|l| l.starts_with("#define MID_PARRY_CAST_"))
        .count();
    assert_eq!(defined, table.len());
}
