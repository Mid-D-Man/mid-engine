// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-name.md, section "name.rs"
// ============================================================================
//! The [`Name`] component and the error its constructors return.

use std::fmt;
use std::hash::{Hash, Hasher};

/// Why a name could not be set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NameError {
    /// The name is the empty string. An entity is unnamed by having no
    /// [`Name`], never by having an empty one.
    Empty,
    /// The entity is not alive.
    NotAlive,
}

impl fmt::Display for NameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NameError::Empty => write!(f, "a name cannot be empty"),
            NameError::NotAlive => write!(f, "the entity is not alive"),
        }
    }
}

impl std::error::Error for NameError {}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a over the bytes of `text`. Fixed by definition, so a hash is the same
/// on every platform and in every release.
fn fnv1a(text: &str) -> u64 {
    let mut hash = FNV_OFFSET;
    for &byte in text.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// The name of an entity: a non-empty string, with its hash kept beside it so
/// that a lookup compares one number before it compares text.
///
/// A `Name` is a Sparse Shell component: set it with [`World::insert`] or
/// through [`WorldNames`](crate::WorldNames), and naming or renaming an entity
/// never moves it to another archetype. It is not part of archetype queries;
/// read it with [`World::get`] and iterate it with [`World::query`].
///
/// Equal names are allowed on different entities, and on siblings: a path
/// lookup takes the first match.
///
/// [`World::insert`]: mid_ecs::World::insert
/// [`World::get`]: mid_ecs::World::get
/// [`World::query`]: mid_ecs::World::query
///
/// ```
/// use mid_name::Name;
///
/// let name = Name::new("Arm").unwrap();
/// assert_eq!(name.as_str(), "Arm");
/// assert!(Name::new("").is_err());
/// ```
#[derive(Debug, Clone)]
pub struct Name {
    name: String,
    hash: u64,
}

impl Name {
    /// A name.
    ///
    /// # Errors
    /// [`NameError::Empty`] for the empty string.
    pub fn new(name: impl Into<String>) -> Result<Self, NameError> {
        let name = name.into();
        if name.is_empty() {
            return Err(NameError::Empty);
        }
        let hash = fnv1a(&name);
        Ok(Self { name, hash })
    }

    /// The name as text.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.name
    }

    /// The cached hash of the name (FNV-1a, 64 bit). Equal names have equal
    /// hashes; it is not written into any saved or sent form.
    #[inline]
    pub fn hash_value(&self) -> u64 {
        self.hash
    }

    /// The hash [`Self::hash_value`] would hold for `text`. Compute it once to
    /// compare many names against one piece of text.
    #[inline]
    pub fn hash_of(text: &str) -> u64 {
        fnv1a(text)
    }

    /// Replaces the name. Unchanged on error.
    ///
    /// # Errors
    /// [`NameError::Empty`] for the empty string.
    pub fn set(&mut self, name: impl Into<String>) -> Result<(), NameError> {
        *self = Self::new(name)?;
        Ok(())
    }

    /// Whether the name is `text`, whose hash is `hash` (from
    /// [`Self::hash_of`]). Not checking that `hash` belongs to `text` is the
    /// point: the caller computed it once.
    #[inline]
    pub(crate) fn matches_hashed(&self, text: &str, hash: u64) -> bool {
        self.hash == hash && self.name == text
    }
}

impl PartialEq for Name {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.name == other.name
    }
}

impl Eq for Name {}

impl PartialEq<str> for Name {
    fn eq(&self, other: &str) -> bool {
        self.name == other
    }
}

impl Hash for Name {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

impl fmt::Display for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name)
    }
}

impl AsRef<str> for Name {
    fn as_ref(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::hash_map::DefaultHasher;

    #[test]
    fn the_empty_name_is_refused_and_everything_else_is_kept_as_written() {
        assert_eq!(Name::new("").unwrap_err(), NameError::Empty);
        for text in ["a", " ", "Player/Arm", "  padded  ", "名前", "a\0b", "."] {
            assert_eq!(Name::new(text).unwrap().as_str(), text);
        }
    }

    #[test]
    fn fnv1a_matches_the_published_test_vectors() {
        // From the FNV reference: hash of "" is the offset basis, then the
        // 64-bit FNV-1a of "a" and "foobar".
        assert_eq!(fnv1a(""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a("a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a("foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn the_cached_hash_is_the_hash_of_the_text() {
        let name = Name::new("Arm").unwrap();
        assert_eq!(name.hash_value(), Name::hash_of("Arm"));
        assert_ne!(name.hash_value(), Name::hash_of("Leg"));
    }

    #[test]
    fn set_replaces_the_text_and_the_hash_together() {
        let mut name = Name::new("Arm").unwrap();
        name.set("Leg").unwrap();
        assert_eq!(name.as_str(), "Leg");
        assert_eq!(name.hash_value(), Name::hash_of("Leg"));
        assert_eq!(name, Name::new("Leg").unwrap());
    }

    #[test]
    fn a_refused_set_leaves_the_name_as_it_was() {
        let mut name = Name::new("Arm").unwrap();
        assert_eq!(name.set(""), Err(NameError::Empty));
        assert_eq!(name.as_str(), "Arm");
        assert_eq!(name.hash_value(), Name::hash_of("Arm"));
    }

    #[test]
    fn equality_needs_the_same_text() {
        let arm = Name::new("Arm").unwrap();
        assert_eq!(arm, Name::new("Arm").unwrap());
        assert_ne!(arm, Name::new("arm").unwrap());
        assert!(arm == *"Arm");
        assert!(arm != *"Leg");
    }

    #[test]
    fn matches_hashed_needs_both_the_hash_and_the_text() {
        let arm = Name::new("Arm").unwrap();
        let hash = Name::hash_of("Arm");
        assert!(arm.matches_hashed("Arm", hash));
        assert!(!arm.matches_hashed("Leg", hash), "same hash, other text");
        assert!(
            !arm.matches_hashed("Arm", hash ^ 1),
            "same text, other hash"
        );
    }

    #[test]
    fn equality_compares_the_text_even_when_the_hashes_are_equal() {
        // Two different texts can have one FNV-1a hash; none is known to be
        // short, so one is forged here from inside the module.
        let arm = Name::new("Arm").unwrap();
        let forged = Name {
            name: "Leg".to_string(),
            hash: arm.hash_value(),
        };
        assert_eq!(arm.hash_value(), forged.hash_value());
        assert_ne!(arm, forged);
        assert!(!arm.matches_hashed("Leg", arm.hash_value()));
    }

    #[test]
    fn equal_names_hash_equally_under_std_hash() {
        fn digest(name: &Name) -> u64 {
            let mut hasher = DefaultHasher::new();
            name.hash(&mut hasher);
            hasher.finish()
        }
        assert_eq!(
            digest(&Name::new("Arm").unwrap()),
            digest(&Name::new("Arm").unwrap())
        );
    }

    #[test]
    fn display_and_as_ref_give_the_text() {
        let name = Name::new("Arm").unwrap();
        assert_eq!(name.to_string(), "Arm");
        let text: &str = name.as_ref();
        assert_eq!(text, "Arm");
    }

    #[test]
    fn errors_read_as_sentences() {
        assert_eq!(NameError::Empty.to_string(), "a name cannot be empty");
        assert_eq!(NameError::NotAlive.to_string(), "the entity is not alive");
    }
}
