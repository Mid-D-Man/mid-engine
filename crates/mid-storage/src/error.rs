// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-storage.md, section "error.rs"
// ============================================================================
//! [`StorageError`].

use std::fmt;
use std::io;
use std::path::PathBuf;

/// Why something could not be read or written.
#[derive(Debug)]
pub enum StorageError {
    /// The file system refused.
    Io {
        /// What was being read or written.
        path: PathBuf,
        /// What the system said.
        error: io::Error,
    },
    /// DixScript refused the text.
    Source(String),
    /// The text has a section that an engine file may not have.
    Refused(&'static str),
    /// Not what it should be, whether read from a file or about to be written.
    Invalid(String),
    /// Written by a newer engine. Holds the file's `format_version`.
    Newer(i64),
    /// There is already a project in this folder.
    Exists(PathBuf),
}

impl StorageError {
    pub(crate) fn io(path: impl Into<PathBuf>, error: io::Error) -> Self {
        Self::Io {
            path: path.into(),
            error,
        }
    }

    pub(crate) fn invalid(why: impl Into<String>) -> Self {
        Self::Invalid(why.into())
    }
}

impl fmt::Display for StorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, error } => write!(f, "{}: {error}", path.display()),
            Self::Source(why) => write!(f, "cannot read the file: {why}"),
            Self::Refused(section) => write!(f, "an engine file may not have an {section} section"),
            Self::Invalid(why) => f.write_str(why),
            Self::Newer(version) => write!(
                f,
                "format_version {version} is from a newer engine than this one"
            ),
            Self::Exists(path) => write!(f, "{} is already a project", path.display()),
        }
    }
}

impl std::error::Error for StorageError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { error, .. } => Some(error),
            _ => None,
        }
    }
}
