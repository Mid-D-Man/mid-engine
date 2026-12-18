// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui-text.md, section "lib.rs"
// ============================================================================
//! Text for `mid-ui`: styled spans behind the solver's content keys, measured by `mid-text` and drawn through the CPU backend's paint list.
//!
//! [`TextBook`] holds the spans of each leaf. As a `mid_ui::Measure` it tells the solver how big each leaf's text is, and
//! [`TextBook::paint`] turns the draw list of the laid out tree into the paint list `mid-paint-cpu` draws, text included. With the `mdix`
//! feature (on by default), [`attach`] fills a book from a loaded `.mdix` file: the nodes' `text` and `spans` keys, and the styles and span
//! lists in the same file (`mid-text-mdix`).

mod book;
mod paint;

#[cfg(feature = "mdix")]
mod mdix;

pub use book::TextBook;
pub use paint::PaintOut;

#[cfg(feature = "mdix")]
pub use mdix::{align_of, attach, Base};
