// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-name.md, section "path.rs"
// ============================================================================
//! [`EntityPath`]: a list of names that leads from a root entity, or from a
//! given entity, down through its children.

use std::fmt;
use std::str::FromStr;

/// Why a path was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathError {
    /// There are no segments: the text is empty, or the list is.
    Empty,
    /// The segment at this position (counting from 0) is empty. In the text
    /// form that is a leading `/`, a trailing `/`, or two in a row. No
    /// [`Name`](crate::Name) is empty, so such a segment could never match.
    EmptySegment(usize),
}

impl fmt::Display for PathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PathError::Empty => write!(f, "a path needs at least one segment"),
            PathError::EmptySegment(at) => write!(f, "segment {at} is empty"),
        }
    }
}

impl std::error::Error for PathError {}

/// A path of names: `Player/Arm/Hand` is the entity named `Hand`, a child of
/// one named `Arm`, a child of a root entity named `Player`.
///
/// Two forms read the same path:
///
/// - the text form, segments joined by `/`: [`EntityPath::parse`];
/// - the list form, one string per segment: [`EntityPath::from_segments`].
///
/// A name that contains `/` can only be written in the list form. The text
/// form is strict: it has no leading or trailing `/`, no empty segment, and
/// no way to escape a `/`.
///
/// ```
/// use mid_name::EntityPath;
///
/// let path = EntityPath::parse("Player/Arm").unwrap();
/// assert_eq!(path.segments(), ["Player", "Arm"]);
/// assert_eq!(path, EntityPath::from_segments(["Player", "Arm"]).unwrap());
/// assert!(EntityPath::parse("/Player").is_err());
/// assert!(EntityPath::parse("Player//Arm").is_err());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct EntityPath {
    segments: Vec<String>,
}

impl EntityPath {
    /// Reads the text form.
    ///
    /// # Errors
    /// [`PathError::Empty`] for the empty text, [`PathError::EmptySegment`]
    /// for a leading, trailing or doubled `/`.
    pub fn parse(text: &str) -> Result<Self, PathError> {
        if text.is_empty() {
            return Err(PathError::Empty);
        }
        Self::from_segments(text.split('/'))
    }

    /// Reads the list form.
    ///
    /// # Errors
    /// [`PathError::Empty`] for no segments, [`PathError::EmptySegment`] for
    /// the first empty one.
    pub fn from_segments<I, S>(segments: I) -> Result<Self, PathError>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let segments: Vec<String> = segments.into_iter().map(Into::into).collect();
        if segments.is_empty() {
            return Err(PathError::Empty);
        }
        if let Some(at) = segments.iter().position(String::is_empty) {
            return Err(PathError::EmptySegment(at));
        }
        Ok(Self { segments })
    }

    /// The names from the top down. Never empty, and no name in it is.
    #[inline]
    pub fn segments(&self) -> &[String] {
        &self.segments
    }

    /// Whether the text form can say this path: no segment contains `/`.
    /// [`Display`](fmt::Display) writes a path that fails this in a form that
    /// [`Self::parse`] reads as a different path.
    pub fn has_text_form(&self) -> bool {
        self.segments.iter().all(|s| !s.contains('/'))
    }
}

impl fmt::Display for EntityPath {
    /// The segments joined by `/`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, segment) in self.segments.iter().enumerate() {
            if i > 0 {
                f.write_str("/")?;
            }
            f.write_str(segment)?;
        }
        Ok(())
    }
}

impl FromStr for EntityPath {
    type Err = PathError;

    fn from_str(text: &str) -> Result<Self, PathError> {
        Self::parse(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_text_form_splits_on_slash() {
        let path = EntityPath::parse("Player/Arm/Hand").unwrap();
        assert_eq!(path.segments(), ["Player", "Arm", "Hand"]);
        assert_eq!(EntityPath::parse("Player").unwrap().segments(), ["Player"]);
    }

    #[test]
    fn the_text_form_is_strict() {
        assert_eq!(EntityPath::parse(""), Err(PathError::Empty));
        assert_eq!(EntityPath::parse("/"), Err(PathError::EmptySegment(0)));
        assert_eq!(EntityPath::parse("/a"), Err(PathError::EmptySegment(0)));
        assert_eq!(EntityPath::parse("a/"), Err(PathError::EmptySegment(1)));
        assert_eq!(EntityPath::parse("a//b"), Err(PathError::EmptySegment(1)));
        assert_eq!(EntityPath::parse("a/b//"), Err(PathError::EmptySegment(2)));
    }

    #[test]
    fn spaces_and_dots_are_ordinary_characters() {
        let path = EntityPath::parse(" a /./..").unwrap();
        assert_eq!(path.segments(), [" a ", ".", ".."]);
    }

    #[test]
    fn the_list_form_keeps_a_slash_inside_a_segment() {
        let path = EntityPath::from_segments(["a/b", "c"]).unwrap();
        assert_eq!(path.segments(), ["a/b", "c"]);
        assert!(!path.has_text_form());
        assert_ne!(path, EntityPath::parse("a/b/c").unwrap());
    }

    #[test]
    fn the_list_form_refuses_no_segments_and_empty_ones() {
        assert_eq!(
            EntityPath::from_segments(Vec::<String>::new()),
            Err(PathError::Empty)
        );
        assert_eq!(
            EntityPath::from_segments(["a", "", "b", ""]),
            Err(PathError::EmptySegment(1))
        );
        assert_eq!(
            EntityPath::from_segments([""]),
            Err(PathError::EmptySegment(0))
        );
    }

    #[test]
    fn both_forms_of_a_plain_path_are_equal() {
        assert_eq!(
            EntityPath::parse("a/b").unwrap(),
            EntityPath::from_segments(["a", "b"]).unwrap()
        );
        assert!(EntityPath::parse("a/b").unwrap().has_text_form());
    }

    #[test]
    fn display_joins_with_slash_and_round_trips_a_path_with_a_text_form() {
        for text in ["a", "a/b", "Player/Arm/Hand", " x /y"] {
            let path = EntityPath::parse(text).unwrap();
            assert_eq!(path.to_string(), text);
            assert_eq!(text.parse::<EntityPath>().unwrap(), path);
        }
    }

    #[test]
    fn display_of_a_path_with_a_slash_in_a_name_reads_back_as_another_path() {
        let path = EntityPath::from_segments(["a/b"]).unwrap();
        assert_eq!(path.to_string(), "a/b");
        assert_ne!(EntityPath::parse(&path.to_string()).unwrap(), path);
    }

    #[test]
    fn errors_read_as_sentences() {
        assert_eq!(
            PathError::Empty.to_string(),
            "a path needs at least one segment"
        );
        assert_eq!(PathError::EmptySegment(3).to_string(), "segment 3 is empty");
    }
}
