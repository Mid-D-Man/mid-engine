// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "defs.rs"
// ============================================================================
//! Font definitions: fonts named by id, with where their bytes come from and which fonts to fall back to, and the library that loads
//! them.
//!
//! A definition is plain data. It is what a `fonts::` list in a `.mdix` file says, or what a host writes by hand: an id, a source, fallback
//! ids and the ids of a bold and an italic partner. Reading a `.mdix` file into definitions is not done here, so that this crate keeps
//! no dependency; the library takes the definitions and a function that gives the bytes of a source, so a host decides how a path is read
//! and where an embedded block is kept.
//!
//! Loading follows what `msx` does with a shader: a definition that cannot be loaded does not stop the others. It is left out, and what
//! went wrong is reported as an event, in order, for the caller to log or count.

use std::collections::HashMap;
use std::fmt;

use crate::font::{Font, FontError};
use crate::measure::Fonts;
use crate::types::FontId;

/// Where the bytes of a font come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FontSource {
    /// A path to a TrueType file, relative to the file that defines the font. The host reads it.
    Path(String),
    /// The id of a block of bytes kept in the same file as the definition (a DixScript raw block of format `ttf`).
    Embedded(String),
}

/// One font, by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FontDef {
    /// The name the font is known by. Unique in a library: of two definitions with one id, the first is used.
    pub id: String,
    /// Where the bytes are.
    pub source: FontSource,
    /// The ids of the fonts to try, in order, for a character this font lacks.
    pub fallbacks: Vec<String>,
    /// The id of the font that draws this one's bold text, if there is one.
    pub bold: Option<String>,
    /// The id of the font that draws this one's italic text, if there is one.
    pub italic: Option<String>,
}

impl FontDef {
    /// A definition with no fallbacks and no partners.
    pub fn new(id: &str, source: FontSource) -> Self {
        Self { id: id.to_string(), source, fallbacks: Vec::new(), bold: None, italic: None }
    }
}

/// Something that went wrong while loading, which did not stop the loading.
#[derive(Clone, Debug, PartialEq)]
pub enum LoadEvent {
    /// Two definitions have this id; the first one was used.
    DuplicateId {
        /// The id.
        id: String,
    },
    /// The function that gives bytes had none for the source of this definition. The font is not in the library.
    SourceMissing {
        /// The id of the definition.
        id: String,
    },
    /// The bytes are not a font this crate reads. The font is not in the library.
    BadFont {
        /// The id of the definition.
        id: String,
        /// Why.
        error: FontError,
    },
    /// A fallback names a font that is not in the library (never defined, or one of the two cases above). It was left out.
    UnknownFallback {
        /// The id of the definition with the fallback list.
        font: String,
        /// The name that was not found.
        fallback: String,
    },
    /// A bold or italic partner names a font that is not in the library. It was left out.
    UnknownPartner {
        /// The id of the definition.
        font: String,
        /// The name that was not found.
        partner: String,
    },
    /// A general fallback names a font that is not in the library. It was left out.
    UnknownGeneralFallback {
        /// The name that was not found.
        name: String,
    },
}

impl fmt::Display for LoadEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadEvent::DuplicateId { id } => write!(f, "font '{id}' is defined twice; the first definition is used"),
            LoadEvent::SourceMissing { id } => write!(f, "font '{id}': its bytes were not found"),
            LoadEvent::BadFont { id, error } => write!(f, "font '{id}': {error}"),
            LoadEvent::UnknownFallback { font, fallback } => write!(f, "font '{font}': fallback '{fallback}' is not a loaded font"),
            LoadEvent::UnknownPartner { font, partner } => write!(f, "font '{font}': bold or italic partner '{partner}' is not a loaded font"),
            LoadEvent::UnknownGeneralFallback { name } => write!(f, "general fallback '{name}' is not a loaded font"),
        }
    }
}

/// Fonts loaded from definitions: a [`Fonts`] with its fallback lists set, and the names that lead to its ids.
#[derive(Clone, Debug, Default)]
pub struct FontLibrary {
    fonts: Fonts,
    names: HashMap<String, FontId>,
    bold: HashMap<FontId, FontId>,
    italic: HashMap<FontId, FontId>,
}

impl FontLibrary {
    /// Loads definitions. `bytes` gives the bytes of a source, or `None` if it has none; it is asked once for each definition, in order,
    /// except a definition whose id is already taken. Fonts get ids in the order of the definitions that load, so the first loaded font is
    /// `FontId(0)`.
    ///
    /// Fallbacks, bold and italic partners and the `general` list are given by name and resolved after every definition has been tried, so a
    /// name may refer to a definition later in the list, and two fonts may name each other. A name that is not a loaded font is left out
    /// and reported. The events come in this order: those of loading, definition by definition; those of the fallbacks and partners,
    /// definition by definition; those of the general list.
    pub fn build(defs: &[FontDef], general: &[String], mut bytes: impl FnMut(&FontSource) -> Option<Vec<u8>>) -> (FontLibrary, Vec<LoadEvent>) {
        let mut lib = FontLibrary::default();
        let mut events = Vec::new();
        let mut loaded: Vec<(&FontDef, FontId)> = Vec::new();
        for def in defs {
            if lib.names.contains_key(&def.id) {
                events.push(LoadEvent::DuplicateId { id: def.id.clone() });
                continue;
            }
            let Some(data) = bytes(&def.source) else {
                events.push(LoadEvent::SourceMissing { id: def.id.clone() });
                continue;
            };
            match Font::parse(data) {
                Ok(font) => {
                    let id = lib.fonts.add(font);
                    lib.names.insert(def.id.clone(), id);
                    loaded.push((def, id));
                }
                Err(error) => events.push(LoadEvent::BadFont { id: def.id.clone(), error }),
            }
        }
        for &(def, id) in &loaded {
            let mut list = Vec::with_capacity(def.fallbacks.len());
            for name in &def.fallbacks {
                match lib.names.get(name) {
                    Some(&f) => list.push(f),
                    None => events.push(LoadEvent::UnknownFallback { font: def.id.clone(), fallback: name.clone() }),
                }
            }
            lib.fonts.set_fallbacks(id, &list);
            for (name, map) in [(&def.bold, 0), (&def.italic, 1)] {
                let Some(name) = name else {
                    continue;
                };
                match lib.names.get(name).copied() {
                    Some(partner) if map == 0 => {
                        lib.bold.insert(id, partner);
                    }
                    Some(partner) => {
                        lib.italic.insert(id, partner);
                    }
                    None => events.push(LoadEvent::UnknownPartner { font: def.id.clone(), partner: name.clone() }),
                }
            }
        }
        let mut list = Vec::with_capacity(general.len());
        for name in general {
            match lib.names.get(name) {
                Some(&f) => list.push(f),
                None => events.push(LoadEvent::UnknownGeneralFallback { name: name.clone() }),
            }
        }
        lib.fonts.set_general_fallbacks(&list);
        (lib, events)
    }

    /// The id of a font by its name.
    pub fn id(&self, name: &str) -> Option<FontId> {
        self.names.get(name).copied()
    }

    /// The font set, with the fallback lists the definitions gave.
    pub fn fonts(&self) -> &Fonts {
        &self.fonts
    }

    /// The font set, giving up the names.
    pub fn into_fonts(self) -> Fonts {
        self.fonts
    }

    /// The font that draws the bold text of `font`, if its definition named one that loaded.
    pub fn bold_of(&self, font: FontId) -> Option<FontId> {
        self.bold.get(&font).copied()
    }

    /// The font that draws the italic text of `font`, if its definition named one that loaded.
    pub fn italic_of(&self, font: FontId) -> Option<FontId> {
        self.italic.get(&font).copied()
    }

    /// How many fonts loaded.
    pub fn len(&self) -> usize {
        self.fonts.len()
    }

    /// True when no font loaded.
    pub fn is_empty(&self) -> bool {
        self.fonts.is_empty()
    }
}
