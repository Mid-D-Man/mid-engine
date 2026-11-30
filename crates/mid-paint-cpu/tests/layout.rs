// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu.md, section "paint.rs"
// ============================================================================
//! The `PaintItem` of this crate and the one `mid-editor` writes have the same
//! layout, so a host can hand the editor's list to the backend directly.

use std::mem::{align_of, offset_of, size_of};

use mid_paint_cpu as ours;

#[test]
fn the_two_paint_items_have_the_same_size_alignment_and_field_offsets() {
    assert_eq!(size_of::<ours::PaintItem>(), 36);
    assert_eq!(size_of::<ours::PaintItem>(), size_of::<mid_editor::PaintItem>());
    assert_eq!(align_of::<ours::PaintItem>(), align_of::<mid_editor::PaintItem>());
    macro_rules! same_offset {
        ($($f:ident),*) => {$(
            assert_eq!(
                offset_of!(ours::PaintItem, $f),
                offset_of!(mid_editor::PaintItem, $f),
                concat!("field ", stringify!($f))
            );
        )*};
    }
    same_offset!(kind, color, a, b, c, d, extra, text_start, text_len);
}

#[test]
fn the_kind_numbers_agree_where_the_editor_defines_them() {
    use mid_editor::paint as theirs;
    assert_eq!(ours::KIND_RECT, theirs::KIND_RECT);
    assert_eq!(ours::KIND_PUSH_CLIP, theirs::KIND_PUSH_CLIP);
    assert_eq!(ours::KIND_POP_CLIP, theirs::KIND_POP_CLIP);
    assert_eq!(ours::KIND_LINE, theirs::KIND_LINE);
    assert_eq!(ours::KIND_TEXT, theirs::KIND_TEXT);
}

#[test]
fn the_added_kinds_follow_the_contract_numbers() {
    assert_eq!(ours::KIND_GLYPHS, 5);
    assert_eq!(ours::KIND_CUSTOM, 6);
}

#[test]
fn a_glyph_position_is_twelve_bytes() {
    assert_eq!(size_of::<ours::GlyphPos>(), 12);
    assert_eq!(align_of::<ours::GlyphPos>(), 4);
}
