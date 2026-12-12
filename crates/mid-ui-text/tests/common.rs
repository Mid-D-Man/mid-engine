// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui-text.md, section "book.rs"
// ============================================================================
//! Fonts written for the tests, and a book over them.
#![allow(dead_code)]

use mid_text::{FontDef, FontLibrary, FontSource, Look, TextStyle};
use mid_ui_text::TextBook;

#[path = "../../mid-text/tests/synth/mod.rs"]
mod synth;
use synth::{glyph, simple_glyph, Spec};

/// The bytes of a font of the given characters (and space), each `advance` units wide at 1000 to the em and drawn as a box as wide and
/// 700 high. An ascent of 800, a descent of 200 and a gap of 100: at an em of 10, 8 pixels above the baseline and 11 of line.
pub fn box_font(chars: &str, advance: u16) -> Vec<u8> {
    let sq = vec![(0i16, 0i16, true), (0, 700, true), (advance as i16, 700, true), (advance as i16, 0, true)];
    let mut glyphs = vec![glyph(advance, 0, Vec::new()), glyph(advance, 0, Vec::new())];
    let mut cmap = vec![(0x20u32, 1u16)];
    for c in chars.chars() {
        glyphs.push(glyph(advance, 0, simple_glyph(std::slice::from_ref(&sq))));
        cmap.push((c as u32, glyphs.len() as u16 - 1));
    }
    let mut spec = Spec::new(glyphs, cmap);
    spec.ascent = 800;
    spec.descent = -200;
    spec.gap = 100;
    spec.build()
}

/// A library of one font named `box`, with letters `a` to `z` and `advance` units to a letter.
pub fn library(advance: u16) -> FontLibrary {
    let defs = [FontDef::new("box", FontSource::Embedded("box".to_string()))];
    let (lib, events) = FontLibrary::build(&defs, &[], |_| Some(box_font("abcdefghijklmnopqrstuvwxyz", advance)));
    assert!(events.is_empty(), "{events:?}");
    lib
}

/// A book over a font of 100 units a letter: a pixel a letter at an em of 10.
pub fn pixel_book() -> TextBook {
    TextBook::new(library(100))
}

/// A text style in font 0 at an em size.
pub fn style(em: f32) -> TextStyle {
    TextStyle::new(mid_text::FontId(0), em)
}

/// White, opaque, and nothing else.
pub fn white() -> Look {
    Look::new(0xFFFF_FFFF)
}
