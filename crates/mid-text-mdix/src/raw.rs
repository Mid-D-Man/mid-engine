// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text-mdix.md, section "raw.rs"
// ============================================================================
//! The bytes of an embedded font, cut out of what a DixScript `@RAW` block hands over.
//!
//! DixScript (the `master` branch, where the raw section is) gives the payload of a block as a range of the source file: every byte
//! from the line after the opening `---tag` to the closing `---tag`, which includes the line break that stands before the closing tag.
//! `meta_data.size` is checked for its type and for nothing else. So the exact bytes are the range less that line break, or the first
//! `size` bytes when the block says its size. This is the rule, kept in one place and tested, for the adapter that the raw section
//! will need and for a host that slices a file itself. Nothing here reads a file.

use std::fmt;

/// Why a range does not fit the size its block declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PayloadError {
    /// The range has fewer bytes than the declared size.
    TooShort {
        /// The declared size.
        declared: u64,
        /// The length of the range.
        found: usize,
    },
    /// The range has more than the declared size and a line break; something else follows the payload.
    TooLong {
        /// The declared size.
        declared: u64,
        /// The length of the range.
        found: usize,
    },
}

impl fmt::Display for PayloadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PayloadError::TooShort { declared, found } => write!(f, "raw block declares {declared} bytes but holds {found}"),
            PayloadError::TooLong { declared, found } => write!(f, "raw block declares {declared} bytes but holds {found}, more than a line break over"),
        }
    }
}

impl std::error::Error for PayloadError {}

/// The bytes of a payload, from the range of the source that DixScript gives for a block and the `size` the block declares, if it does.
///
/// With a size, the payload is the first `size` bytes, and what follows must be nothing, `\n` or `\r\n`. Without one, a single closing
/// `\r\n` or `\n` is taken off the range. A payload that really ends in a line break needs a declared size to come out whole.
pub fn raw_payload(range: &[u8], declared_size: Option<u64>) -> Result<&[u8], PayloadError> {
    match declared_size {
        None => {
            let cut = if range.ends_with(b"\r\n") {
                2
            } else if range.ends_with(b"\n") {
                1
            } else {
                0
            };
            Ok(&range[..range.len() - cut])
        }
        Some(declared) => {
            let Ok(size) = usize::try_from(declared) else {
                return Err(PayloadError::TooShort { declared, found: range.len() });
            };
            if size > range.len() {
                return Err(PayloadError::TooShort { declared, found: range.len() });
            }
            let (payload, rest) = range.split_at(size);
            if rest.is_empty() || rest == b"\n" || rest == b"\r\n" {
                Ok(payload)
            } else {
                Err(PayloadError::TooLong { declared, found: range.len() })
            }
        }
    }
}
