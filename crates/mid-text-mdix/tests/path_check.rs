// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text-mdix.md, section "file.rs"
// ============================================================================
//! `source_path_stays_beside`: the rule `FontFile::load` applies to a `source_ref`, for a host that answers `load_with` from its own files.

use mid_text_mdix::source_path_stays_beside as ok;

#[test]
fn plain_names_beside_and_below_are_allowed() {
    for p in ["a.ttf", "fonts/a.ttf", "./a.ttf", "a/./b/c.ttf", "a b.ttf", "..a.ttf", "a..b"] {
        assert!(ok(p), "{p:?} stays beside");
    }
}

#[test]
fn a_path_that_leaves_the_directory_or_names_nothing_is_not() {
    for p in ["", ".", "./", "..", "../a.ttf", "a/../b.ttf", "a/..", "/a.ttf", "/", "//a.ttf"] {
        assert!(!ok(p), "{p:?} must not be allowed");
    }
}

#[cfg(windows)]
#[test]
fn a_drive_prefix_is_not_allowed() {
    assert!(!ok("C:\\a.ttf") && !ok("C:a.ttf"));
}
