// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text-mdix.md, section "file.rs"
// ============================================================================
//! A read fonts file, and the loading of its fonts: where the bytes of each definition come from, and what to say when they are not there.
//!
//! A `source_ref` is a path beside or below the file that defines the font; the host says which directory that is
//! ([`FontFile::with_base_dir`]). A `source_raw` is the id of an embedded block, whose bytes the host gives ([`FontFile::with_raw`]).
//! Why a source gave no bytes is an event of its own, and the font is then left out by `mid_text::FontLibrary::build`, which reports it
//! as `LoadEvent::SourceMissing`, so nothing stops the other fonts.

use std::collections::HashMap;
use std::fmt;
use std::path::{Component, Path, PathBuf};

use mid_text::{FontDef, FontLibrary, FontSource, LoadEvent};

use crate::read::{read_fonts, ReadEvent};
use crate::value::Value;

/// Why a source gave no bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceEvent {
    /// A `source_ref` was given and the file has no base directory.
    NoBaseDir {
        /// The path as written.
        path: String,
    },
    /// A `source_ref` is not beside or below the file: it is absolute, has a prefix or goes up with `..`. It was not read.
    PathNotAllowed {
        /// The path as written.
        path: String,
    },
    /// The file could not be read.
    FileUnreadable {
        /// The path as written.
        path: String,
        /// What the operating system said.
        message: String,
    },
    /// A `source_raw` names a block whose bytes the host did not give.
    RawMissing {
        /// The block id.
        block: String,
    },
}

impl fmt::Display for SourceEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SourceEvent::NoBaseDir { path } => write!(f, "font file '{path}': the fonts file has no directory to look in"),
            SourceEvent::PathNotAllowed { path } => write!(f, "font file '{path}': a path must be beside or below the fonts file"),
            SourceEvent::FileUnreadable { path, message } => write!(f, "font file '{path}': {message}"),
            SourceEvent::RawMissing { block } => write!(f, "raw block '{block}': no bytes were given for it"),
        }
    }
}

/// What [`FontFile::load`] made.
#[derive(Debug)]
pub struct FontLoad {
    /// The fonts that loaded, with their fallbacks, partners and general list set.
    pub library: FontLibrary,
    /// What the reader left out of the file.
    pub read_events: Vec<ReadEvent>,
    /// Why sources gave no bytes.
    pub source_events: Vec<SourceEvent>,
    /// What the library could not load or resolve.
    pub load_events: Vec<LoadEvent>,
}

impl FontLoad {
    /// Every event as a line of text, for a log: the reader's first, then the sources', then the library's.
    pub fn messages(&self) -> Vec<String> {
        let read = self.read_events.iter().map(ToString::to_string);
        let source = self.source_events.iter().map(ToString::to_string);
        let load = self.load_events.iter().map(ToString::to_string);
        read.chain(source).chain(load).collect()
    }
}

/// The definitions of a fonts file, and what is needed to find their bytes.
#[derive(Clone, Debug, Default)]
pub struct FontFile {
    defs: Vec<FontDef>,
    general: Vec<String>,
    read_events: Vec<ReadEvent>,
    raw: HashMap<String, Vec<u8>>,
    base_dir: Option<PathBuf>,
}

impl FontFile {
    /// Reads the `fonts` and `general_fallbacks` entries of `root`, an object. See [`read_fonts`].
    pub fn from_value(root: &Value) -> Self {
        let read = read_fonts(root);
        Self { defs: read.defs, general: read.general, read_events: read.events, raw: HashMap::new(), base_dir: None }
    }

    /// The definitions that were read.
    pub fn defs(&self) -> &[FontDef] {
        &self.defs
    }

    /// The general fallback ids that were read.
    pub fn general(&self) -> &[String] {
        &self.general
    }

    /// What the reader left out.
    pub fn read_events(&self) -> &[ReadEvent] {
        &self.read_events
    }

    /// Sets the directory that every `source_ref` is relative to: the one the fonts file is in.
    pub fn with_base_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.base_dir = Some(dir.into());
        self
    }

    /// Gives the bytes of the embedded block `block`, as the exact bytes of the font (see [`crate::raw_payload`]).
    pub fn with_raw(mut self, block: &str, bytes: Vec<u8>) -> Self {
        self.raw.insert(block.to_string(), bytes);
        self
    }

    /// Loads every definition. A definition whose bytes are not there, or are not a font, is left out and reported; the others load.
    pub fn load(self) -> FontLoad {
        let FontFile { defs, general, read_events, raw, base_dir } = self;
        let mut source_events = Vec::new();
        let (library, load_events) = FontLibrary::build(&defs, &general, |source| match source {
            FontSource::Path(rel) => read_path(base_dir.as_deref(), rel, &mut source_events),
            FontSource::Embedded(block) => match raw.get(block) {
                Some(bytes) => Some(bytes.clone()),
                None => {
                    source_events.push(SourceEvent::RawMissing { block: block.clone() });
                    None
                }
            },
        });
        FontLoad { library, read_events, source_events, load_events }
    }

    /// Loads every definition with the bytes of each source supplied by the host, for any kind of source: a `Path` as written in the
    /// file and an `Embedded` block id alike. Nothing is read from a directory or from what [`FontFile::with_raw`] was given, and no
    /// [`SourceEvent`] is made: why a source has no bytes is the host's to say (a page that fetched a font and failed knows why). A
    /// source the host answers `None` for leaves its font out as `LoadEvent::SourceMissing`, and the others load. The host is asked
    /// once for each definition, in the order of the file, except a definition whose id is already taken.
    pub fn load_with(self, bytes: impl FnMut(&FontSource) -> Option<Vec<u8>>) -> FontLoad {
        let FontFile { defs, general, read_events, .. } = self;
        let (library, load_events) = FontLibrary::build(&defs, &general, bytes);
        FontLoad { library, read_events, source_events: Vec::new(), load_events }
    }
}

/// Whether a `source_ref` stays beside or below the file that names it: plain names and `.` only, with at least one name. An absolute path,
/// a prefix or a `..` is not allowed. [`FontFile::load`] applies this rule; a host that answers [`FontFile::load_with`] from its own files
/// applies it too, since `load_with` hands over the path as written.
pub fn source_path_stays_beside(rel: &str) -> bool {
    beside_or_below(rel)
}

// A path that stays beside or below its base: only plain names, and `.`, with at least one name.
fn beside_or_below(rel: &str) -> bool {
    let mut named = false;
    for component in Path::new(rel).components() {
        match component {
            Component::Normal(_) => named = true,
            Component::CurDir => {}
            _ => return false,
        }
    }
    named
}

fn read_path(base: Option<&Path>, rel: &str, events: &mut Vec<SourceEvent>) -> Option<Vec<u8>> {
    let Some(base) = base else {
        events.push(SourceEvent::NoBaseDir { path: rel.to_string() });
        return None;
    };
    if !beside_or_below(rel) {
        events.push(SourceEvent::PathNotAllowed { path: rel.to_string() });
        return None;
    }
    match std::fs::read(base.join(rel)) {
        Ok(bytes) => Some(bytes),
        Err(e) => {
            events.push(SourceEvent::FileUnreadable { path: rel.to_string(), message: e.to_string() });
            None
        }
    }
}
