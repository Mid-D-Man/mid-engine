// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text-mdix.md, section "lib.rs"
// ============================================================================
//! Reads the `fonts::` list of a `.mdix` file into `mid-text` font definitions, and loads the fonts.
//!
//! Two layers, as in `mid-ui-mxui`. The schema reader ([`read_fonts`], [`FontFile`]) works on a source-neutral [`Value`] tree and
//! needs only `mid-text`; the DixScript adapter (module `dix`, feature `dixscript`, on by default) fills that tree from a `.mdix` file.
//! A definition that cannot be read or loaded is left out and reported, and never stops the others.

mod file;
mod raw;
mod read;
mod rich;
mod value;

#[cfg(feature = "dixscript")]
mod dix;

pub use file::{source_path_stays_beside, FontFile, FontLoad, SourceEvent};
pub use raw::{raw_payload, PayloadError};
pub use read::{read_fonts, FontsRead, ReadEvent, FONTS_KEY, GENERAL_KEY};
pub use rich::{parse_color, read_spans, read_styles, SpanReadEvent, SpansRead, StyleReadEvent, StylesRead, STYLES_KEY};
pub use value::Value;

#[cfg(feature = "dixscript")]
pub use dix::{fonts_from_file, fonts_from_str, from_dix, load_fonts_file, rich_from_file, rich_from_str, root_value, root_value_of, DixError, RichRead};
