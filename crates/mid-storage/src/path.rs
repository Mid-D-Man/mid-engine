// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-storage.md, section "path.rs"
// ============================================================================
//! [`ProjectPath`].

use std::fmt;
use std::path::{Path, PathBuf};

use crate::error::StorageError;

/// A file inside a project, as `.mdix` files name it: relative to the project folder, with `/`
/// between the parts, never leading outside it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProjectPath(String);

impl ProjectPath {
    /// # Errors
    /// [`StorageError::Invalid`] if `text` is empty, absolute, holds `\`, `:` or a control
    /// character, or has an empty, `.` or `..` part.
    pub fn new(text: impl Into<String>) -> Result<Self, StorageError> {
        let text = text.into();
        let why = if text.is_empty() {
            "it is empty"
        } else if text.contains('\\') {
            "use `/` between parts"
        } else if text.contains(':') {
            "`:` would name a drive or a stream"
        } else if text.chars().any(char::is_control) {
            "it has a control character"
        } else if text.split('/').any(|p| matches!(p, "" | "." | "..")) {
            "it may not start or end with `/`, double it, or have a `.` or `..` part"
        } else {
            return Ok(Self(text));
        };
        Err(StorageError::invalid(format!(
            "`{}` is not a project path: {why}",
            text.escape_debug()
        )))
    }

    /// The path as written in files.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Where the file is, for a project in `dir`.
    #[must_use]
    pub fn under(&self, dir: &Path) -> PathBuf {
        let mut path = dir.to_path_buf();
        path.extend(self.0.split('/'));
        path
    }
}

impl fmt::Display for ProjectPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_paths_are_accepted() {
        for text in [
            "a",
            "scenes/main.scene.mdix",
            "assets/a b/é.png",
            ".mid/x",
            "..a/b..",
        ] {
            assert_eq!(ProjectPath::new(text).unwrap().as_str(), text);
        }
    }

    #[test]
    fn paths_that_could_leave_the_project_are_refused() {
        for text in [
            "",
            "/",
            "/etc/passwd",
            "a/",
            "a//b",
            ".",
            "..",
            "../a",
            "a/../b",
            "a/./b",
            "a\\b",
            "..\\a",
            "C:/a",
            "c:a",
            "a\nb",
            "a\0b",
        ] {
            assert!(ProjectPath::new(text).is_err(), "{text:?}");
        }
    }

    #[test]
    fn under_joins_part_by_part() {
        let path = ProjectPath::new("a/b.mdix").unwrap();
        assert_eq!(
            path.under(Path::new("game")),
            Path::new("game").join("a").join("b.mdix")
        );
    }
}
