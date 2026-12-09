// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu-ffi.md, section "lib.rs"
// ============================================================================
//! The text half of the C ABI (version 2) as a C host calls it: a handle, font
//! bytes, a text pool, codes and a report.

use std::ptr::{null, null_mut};

use mid_paint_cpu::{GlyphPos, PaintItem, KIND_CUSTOM, KIND_GLYPHS, KIND_RECT, KIND_TEXT};
use mid_paint_cpu_ffi::*;

const DEJAVU: &[u8] = include_bytes!("../../../apps/editor-android/assets/fonts/DejaVuSans.ttf");

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3))
}

fn handle() -> *mut MidCpuText {
    let t = mid_cpu_text_new(0);
    assert!(!t.is_null());
    let mut id = 99;
    assert_eq!(unsafe { mid_cpu_text_add_font(t, DEJAVU.as_ptr(), DEJAVU.len(), &mut id) }, MID_CPU_OK);
    assert_eq!(id, 0, "the first font is id 0");
    t
}

fn text_item(x: f32, y: f32, size: f32, color: u32, start: u32, len: u32) -> PaintItem {
    PaintItem { kind: KIND_TEXT, color, a: x, b: y, extra: size, text_start: start, text_len: len, ..Default::default() }
}

#[allow(clippy::too_many_arguments)]
fn render_text(
    t: *mut MidCpuText,
    items: &[PaintItem],
    pool: &[u8],
    font: u32,
    glyphs: &[GlyphPos],
    w: u32,
    h: u32,
    px: &mut [u8],
    slots: &mut [MidCpuSlot],
) -> (i32, MidCpuTextReport) {
    let mut report = MidCpuTextReport::default();
    let code = unsafe {
        mid_cpu_render_text(
            t,
            items.as_ptr(),
            items.len(),
            if pool.is_empty() { null() } else { pool.as_ptr() },
            pool.len(),
            font,
            if glyphs.is_empty() { null() } else { glyphs.as_ptr() },
            glyphs.len(),
            px.as_mut_ptr(),
            px.len(),
            w,
            h,
            w as usize * 4,
            SELFTEST_TEXT_CLEAR,
            0,
            if slots.is_empty() { null_mut() } else { slots.as_mut_ptr() },
            slots.len(),
            &mut report,
        )
    };
    (code, report)
}

fn selftest() -> (Vec<PaintItem>, Vec<u8>) {
    let mut items = vec![PaintItem::default(); 3];
    assert_eq!(unsafe { mid_cpu_selftest_text_items(items.as_mut_ptr(), 3) }, 3);
    let mut pool = vec![0u8; 39];
    assert_eq!(unsafe { mid_cpu_selftest_text_pool(pool.as_mut_ptr(), 39) }, 39);
    (items, pool)
}

#[test]
fn a_handle_is_made_and_freed_and_null_is_fine_to_free() {
    let a = mid_cpu_text_new(0);
    let b = mid_cpu_text_new(4096);
    assert!(!a.is_null() && !b.is_null() && a != b);
    unsafe {
        mid_cpu_text_free(a);
        mid_cpu_text_free(b);
        mid_cpu_text_free(null_mut());
    }
}

#[test]
fn fonts_get_ids_in_order_and_a_bad_font_is_refused_with_its_own_code() {
    let t = mid_cpu_text_new(0);
    let mut id = 77u32;
    unsafe {
        assert_eq!(mid_cpu_text_add_font(t, DEJAVU.as_ptr(), DEJAVU.len(), &mut id), MID_CPU_OK);
        assert_eq!(id, 0);
        assert_eq!(mid_cpu_text_add_font(t, DEJAVU.as_ptr(), DEJAVU.len(), &mut id), MID_CPU_OK);
        assert_eq!(id, 1, "the same bytes again are another font");
        assert_eq!(mid_cpu_text_add_font(t, DEJAVU.as_ptr(), DEJAVU.len(), null_mut()), MID_CPU_OK, "NULL out_id is fine");
        id = 77;
        for bad in [&b"not a font at all"[..], &b""[..], &b"OTTO\0\0\0\0\0\0\0\0\0\0\0\0"[..], &DEJAVU[..40]] {
            assert_eq!(mid_cpu_text_add_font(t, bad.as_ptr(), bad.len(), &mut id), MID_CPU_BAD_FONT, "{} bytes", bad.len());
        }
        assert_eq!(id, 77, "a refused font writes no id");
        assert_eq!(mid_cpu_text_add_font(t, null(), 10, &mut id), MID_CPU_BAD_ARGUMENT);
        assert_eq!(mid_cpu_text_add_font(null_mut(), DEJAVU.as_ptr(), DEJAVU.len(), &mut id), MID_CPU_BAD_ARGUMENT);
        assert_eq!(mid_cpu_text_add_font(t, DEJAVU.as_ptr(), usize::MAX, &mut id), MID_CPU_BAD_ARGUMENT);
        mid_cpu_text_free(t);
    }
}

#[test]
fn the_text_selftest_scene_draws_to_its_pinned_hash_through_the_c_calls() {
    let t = handle();
    let (items, pool) = selftest();
    let mut px = vec![0u8; (SELFTEST_TEXT_WIDTH * SELFTEST_TEXT_HEIGHT * 4) as usize];
    let (code, r) = render_text(t, &items, &pool, 0, &[], SELFTEST_TEXT_WIDTH, SELFTEST_TEXT_HEIGHT, &mut px, &mut []);
    assert_eq!(code, MID_CPU_OK);
    assert_eq!(fnv1a(&px), SELFTEST_TEXT_HASH, "got {:#018x}", fnv1a(&px));
    assert_eq!(SELFTEST_TEXT_HASH, 0x8a00c6cb0efa4c91, "the same constant the Rust API test of mid-paint-cpu pins");
    assert_eq!((r.drawn, r.glyphs, r.left_out_glyphs, r.dropped_text), (3, 38, 0, 0), "{r:?}");
    assert_eq!((r.skipped_text, r.skipped_glyphs, r.skipped_unknown), (0, 0, 0));
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn a_second_render_with_the_same_handle_gives_the_same_pixels() {
    let t = handle();
    let (items, pool) = selftest();
    let (w, h) = (SELFTEST_TEXT_WIDTH, SELFTEST_TEXT_HEIGHT);
    let mut a = vec![0u8; (w * h * 4) as usize];
    let mut b = a.clone();
    render_text(t, &items, &pool, 0, &[], w, h, &mut a, &mut []);
    render_text(t, &items, &pool, 0, &[], w, h, &mut b, &mut []);
    assert_eq!(a, b);
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn the_version_one_call_still_skips_text_and_counts_it() {
    let (items, _) = selftest();
    let (w, h) = (SELFTEST_TEXT_WIDTH, SELFTEST_TEXT_HEIGHT);
    let mut px = vec![0u8; (w * h * 4) as usize];
    let mut r = MidCpuReport::default();
    let code = unsafe {
        mid_cpu_render(items.as_ptr(), 3, null(), 0, px.as_mut_ptr(), px.len(), w, h, w as usize * 4, SELFTEST_TEXT_CLEAR, 0, null_mut(), 0, &mut r)
    };
    assert_eq!(code, MID_CPU_OK);
    assert_eq!((r.drawn, r.skipped_text), (1, 2), "{r:?}");
    assert_ne!(fnv1a(&px), SELFTEST_TEXT_HASH);
    assert_eq!(std::mem::size_of::<MidCpuReport>(), 32, "the version 1 report keeps its size");
}

#[test]
fn text_that_cannot_be_drawn_is_dropped_and_counted_and_the_rest_still_draws() {
    let t = handle();
    let pool = b"ok\xFF\xFEbad";
    let items = [
        PaintItem { kind: KIND_RECT, color: 0xFF0000FF, a: 1.0, b: 1.0, c: 5.0, d: 5.0, ..Default::default() },
        text_item(2.0, 2.0, 12.0, 0xFFFFFFFF, 0, 2),   // "ok": drawn
        text_item(2.0, 2.0, 12.0, 0xFFFFFFFF, 2, 2),   // not UTF-8: dropped
        text_item(2.0, 2.0, 12.0, 0xFFFFFFFF, 4, 40),  // past the pool: dropped
        text_item(2.0, 2.0, 0.0, 0xFFFFFFFF, 0, 2),    // size zero: dropped
        text_item(f32::NAN, 2.0, 12.0, 0xFFFFFFFF, 0, 2), // NaN origin: dropped
    ];
    let mut px = vec![0u8; 40 * 20 * 4];
    let (code, r) = render_text(t, &items, pool, 0, &[], 40, 20, &mut px, &mut []);
    assert_eq!(code, MID_CPU_OK);
    assert_eq!((r.drawn, r.dropped_text, r.glyphs), (2, 4, 2), "{r:?}");
    // The same list with a font the handle does not have drops every text item.
    let (_, r) = render_text(t, &items, pool, 9, &[], 40, 20, &mut px, &mut []);
    assert_eq!((r.drawn, r.dropped_text, r.glyphs), (1, 5, 0), "{r:?}");
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn bad_arguments_are_refused_with_a_code() {
    let t = handle();
    let (items, pool) = selftest();
    let mut px = vec![0u8; 16];
    let mut r = MidCpuTextReport::default();
    let call = |t: *mut MidCpuText, pool: *const u8, pool_len: usize, pixels: *mut u8, len: usize, w: u32, stride: usize, r: &mut MidCpuTextReport| unsafe {
        mid_cpu_render_text(t, items.as_ptr(), 3, pool, pool_len, 0, null(), 0, pixels, len, w, 1, stride, 0, 0, null_mut(), 0, r)
    };
    assert_eq!(call(null_mut(), pool.as_ptr(), 39, px.as_mut_ptr(), 16, 4, 16, &mut r), MID_CPU_BAD_ARGUMENT, "NULL handle");
    assert_eq!(call(t, null(), 39, px.as_mut_ptr(), 16, 4, 16, &mut r), MID_CPU_BAD_ARGUMENT, "NULL pool with a length");
    assert_eq!(call(t, pool.as_ptr(), usize::MAX, px.as_mut_ptr(), 16, 4, 16, &mut r), MID_CPU_BAD_ARGUMENT, "absurd pool length");
    assert_eq!(call(t, pool.as_ptr(), 39, null_mut(), 16, 4, 16, &mut r), MID_CPU_BAD_ARGUMENT, "NULL pixels");
    assert_eq!(call(t, pool.as_ptr(), 39, px.as_mut_ptr(), 16, 5, 20, &mut r), MID_CPU_BAD_SURFACE, "buffer too short for the surface");
    assert_eq!(call(t, null(), 0, px.as_mut_ptr(), 16, 4, 16, &mut r), MID_CPU_OK, "a NULL pool of length zero is fine");
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn the_cache_counts_misses_then_hits_and_clearing_empties_it() {
    let t = handle();
    let (items, pool) = selftest();
    let (w, h) = (SELFTEST_TEXT_WIDTH, SELFTEST_TEXT_HEIGHT);
    let mut px = vec![0u8; (w * h * 4) as usize];
    let stats = |t: *mut MidCpuText| {
        let mut s = MidCpuTextStats::default();
        assert_eq!(unsafe { mid_cpu_text_stats(t, &mut s) }, MID_CPU_OK);
        s
    };
    assert_eq!(stats(t), MidCpuTextStats::default());
    render_text(t, &items, &pool, 0, &[], w, h, &mut px, &mut []);
    let first = stats(t);
    assert!(first.misses > 20 && first.hits > 0 && first.cache_entries == first.misses && first.cache_bytes > 0, "{first:?}");
    render_text(t, &items, &pool, 0, &[], w, h, &mut px, &mut []);
    let second = stats(t);
    assert_eq!(second.misses, first.misses, "nothing was made again");
    assert_eq!(second.hits, first.hits + 38);
    assert_eq!(unsafe { mid_cpu_text_clear_cache(t) }, MID_CPU_OK);
    let cleared = stats(t);
    assert_eq!((cleared.cache_entries, cleared.cache_bytes), (0, 0));
    assert_eq!((cleared.hits, cleared.misses), (second.hits, second.misses), "the counters stay");
    assert_eq!(unsafe { mid_cpu_text_stats(null(), &mut MidCpuTextStats::default()) }, MID_CPU_BAD_ARGUMENT);
    assert_eq!(unsafe { mid_cpu_text_stats(t, null_mut()) }, MID_CPU_BAD_ARGUMENT);
    assert_eq!(unsafe { mid_cpu_text_clear_cache(null_mut()) }, MID_CPU_BAD_ARGUMENT);
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn a_tiny_cache_budget_changes_the_counters_and_not_the_picture() {
    let (items, pool) = selftest();
    let (w, h) = (SELFTEST_TEXT_WIDTH, SELFTEST_TEXT_HEIGHT);
    let mut big = vec![0u8; (w * h * 4) as usize];
    let mut small = big.clone();
    let t = handle();
    render_text(t, &items, &pool, 0, &[], w, h, &mut big, &mut []);
    let s = mid_cpu_text_new(1500);
    unsafe { mid_cpu_text_add_font(s, DEJAVU.as_ptr(), DEJAVU.len(), null_mut()) };
    render_text(s, &items, &pool, 0, &[], w, h, &mut small, &mut []);
    assert_eq!(small, big);
    let mut st = MidCpuTextStats::default();
    unsafe { mid_cpu_text_stats(s, &mut st) };
    assert!(st.clears > 0 && st.cache_bytes <= 1500, "{st:?}");
    unsafe {
        mid_cpu_text_free(t);
        mid_cpu_text_free(s);
    }
}

#[test]
fn glyph_items_of_the_host_and_text_items_draw_together() {
    // The host's own glyph pool is kept and the lowered entries follow it: an 'H' (glyph 43 in DejaVu) as a host glyph run on
    // the left, the text "i" on the right.
    let t = handle();
    let h_glyph = [GlyphPos { glyph: 43, x: 0.0, y: 0.0 }];
    let host_run = PaintItem { kind: KIND_GLYPHS, color: 0xFFFFFFFF, a: 4.0, b: 20.0, c: 0.0, extra: 16.0, text_start: 0, text_len: 1, ..Default::default() };
    let text = text_item(40.0, 4.0, 16.0, 0xFFFFFFFF, 0, 1);
    let (w, h) = (60u32, 28u32);
    let mut both = vec![0u8; (w * h * 4) as usize];
    let mut only_glyph = both.clone();
    let mut only_text = both.clone();
    let (code, r) = render_text(t, &[host_run, text], b"i", 0, &h_glyph, w, h, &mut both, &mut []);
    assert_eq!((code, r.drawn, r.glyphs, r.dropped_text), (MID_CPU_OK, 2, 2, 0), "{r:?}");
    render_text(t, &[host_run], b"", 0, &h_glyph, w, h, &mut only_glyph, &mut []);
    render_text(t, &[text], b"i", 0, &[], w, h, &mut only_text, &mut []);
    let row = (w * 4) as usize;
    for y in 0..h as usize {
        assert_eq!(&both[y * row..y * row + 32 * 4], &only_glyph[y * row..y * row + 32 * 4], "left part, row {y}");
        assert_eq!(&both[y * row + 32 * 4..(y + 1) * row], &only_text[y * row + 32 * 4..(y + 1) * row], "right part, row {y}");
    }
    assert_ne!(only_glyph, vec![0u8; only_glyph.len()]);
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn custom_slots_are_written_by_the_text_call_too() {
    let t = handle();
    let items = [PaintItem { kind: KIND_CUSTOM, a: 3.0, b: 4.0, c: 5.0, d: 6.0, text_start: 9, ..Default::default() }];
    let mut px = vec![0u8; 16 * 16 * 4];
    let mut slots = [MidCpuSlot::default(); 2];
    let (code, r) = render_text(t, &items, b"", 0, &[], 16, 16, &mut px, &mut slots);
    assert_eq!((code, r.slot_count), (MID_CPU_OK, 1));
    assert_eq!((slots[0].id, slots[0].x, slots[0].h, slots[0].clip_x1), (9, 3.0, 6.0, 16));
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn entries_of_a_glyph_run_that_cannot_be_drawn_are_counted_as_left_out() {
    let t = handle();
    let pool = [GlyphPos { glyph: 43, x: 0.0, y: 0.0 }, GlyphPos { glyph: 43, x: f32::NAN, y: 0.0 }, GlyphPos { glyph: 43, x: 1.0e9, y: 0.0 }];
    let run = PaintItem { kind: KIND_GLYPHS, color: 0xFFFFFFFF, a: 4.0, b: 20.0, c: 0.0, extra: 16.0, text_start: 0, text_len: 3, ..Default::default() };
    let mut px = vec![0u8; 30 * 28 * 4];
    let (code, r) = render_text(t, &[run], b"", 0, &pool, 30, 28, &mut px, &mut []);
    assert_eq!((code, r.drawn, r.glyphs, r.left_out_glyphs), (MID_CPU_OK, 1, 1, 2), "{r:?}");
    unsafe { mid_cpu_text_free(t) };
}

// ── The measure ───────────────────────────────────────────────────────────────

fn measure(t: *const MidCpuText, text: &str, size: f32, font: u32) -> (i32, f32) {
    let mut w = -1.0f32;
    let code = unsafe { mid_cpu_text_measure(t, text.as_ptr(), text.len(), size, font, &mut w) };
    (code, w)
}

#[test]
fn the_measure_is_the_width_the_text_is_drawn_at_to_the_last_bit() {
    // Contract rule 6, through the C calls: lay a line out with mid_cpu_text_measure and the last glyph of what
    // mid_cpu_render_text draws ends exactly there. The drawn end is read from the lowered glyph list.
    use mid_text::{advance_px, scale_for, Font, FontId, Fonts, GlyphId};
    let t = handle();
    let font = Font::parse(DEJAVU.to_vec()).unwrap();
    let mut fonts = Fonts::new();
    fonts.add(Font::parse(DEJAVU.to_vec()).unwrap());
    for text in ["Hello, world", "AV To Wa", "iiiiiiii", "WWWWWWWW", "fi fl ffi", "Ünïcödé é\u{3b1}\u{436}", "a", ""] {
        for size in [9.0f32, 12.0, 14.0, 16.5, 24.0, 40.0] {
            let (code, w) = measure(t, text, size, 0);
            assert_eq!(code, MID_CPU_OK);
            let lowered = mid_paint_cpu::lower_text(
                &[text_item(0.0, 0.0, size, 0xFFFFFFFF, 0, text.len() as u32)],
                text.as_bytes(),
                &fonts,
                FontId(0),
                0,
            );
            let em = mid_paint_cpu::em_for_height(&font, size);
            let end = lowered.glyphs.last().map_or(0.0, |g| g.x + advance_px(&font, scale_for(&font, em), GlyphId(g.glyph), None));
            assert_eq!(w.to_bits(), end.to_bits(), "{text:?} at {size}");
        }
    }
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn kerning_is_in_the_measure_and_the_edge_cases_are_what_the_header_says() {
    let t = handle();
    let (_, av) = measure(t, "AV", 20.0, 0);
    let (_, a) = measure(t, "A", 20.0, 0);
    let (_, v) = measure(t, "V", 20.0, 0);
    assert!(av < a + v, "AV is kerned: {av} against {}", a + v);
    assert_eq!(measure(t, "", 20.0, 0), (MID_CPU_OK, 0.0));
    for bad_size in [0.0f32, -4.0, f32::NAN, f32::INFINITY] {
        assert_eq!(measure(t, "Hello", bad_size, 0), (MID_CPU_OK, 0.0), "size {bad_size}");
    }
    assert_eq!(measure(t, "abc", 10.0, 7), (MID_CPU_OK, 15.0), "a font the handle lacks: half an em a character");
    let (_, two_lines) = measure(t, "AV\nAVAV", 20.0, 0);
    let (_, long) = measure(t, "AVAV", 20.0, 0);
    assert_eq!(two_lines, long, "the widest line");
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn the_measure_refuses_bad_arguments_and_leaves_the_output_alone() {
    let t = handle();
    let mut w = 123.0f32;
    unsafe {
        assert_eq!(mid_cpu_text_measure(t, b"\xFF\xFE".as_ptr(), 2, 16.0, 0, &mut w), MID_CPU_BAD_ARGUMENT, "not UTF-8");
        assert_eq!(mid_cpu_text_measure(null(), b"a".as_ptr(), 1, 16.0, 0, &mut w), MID_CPU_BAD_ARGUMENT);
        assert_eq!(mid_cpu_text_measure(t, b"a".as_ptr(), 1, 16.0, 0, null_mut()), MID_CPU_BAD_ARGUMENT);
        assert_eq!(mid_cpu_text_measure(t, null(), 3, 16.0, 0, &mut w), MID_CPU_BAD_ARGUMENT);
        assert_eq!(mid_cpu_text_measure(t, b"a".as_ptr(), usize::MAX, 16.0, 0, &mut w), MID_CPU_BAD_ARGUMENT);
        assert_eq!(w, 123.0);
        assert_eq!(mid_cpu_text_measure(t, null(), 0, 16.0, 0, &mut w), MID_CPU_OK, "NULL with a length of zero is the empty text");
        assert_eq!(w, 0.0);
        mid_cpu_text_free(t);
    }
}

// ── Fallback fonts ────────────────────────────────────────────────────────────

#[path = "../../mid-text/tests/synth/mod.rs"]
mod synth;

// A font with one or two kanji, 1,000 units to the em, each 1,000 wide.
fn kanji_bytes(chars: &[u32]) -> Vec<u8> {
    let sq = vec![(50i16, -100i16, true), (50, 800, true), (950, 800, true), (950, -100, true)];
    let mut glyphs = vec![synth::glyph(500, 0, Vec::new())];
    let mut cmap = Vec::new();
    for (i, &c) in chars.iter().enumerate() {
        glyphs.push(synth::glyph(1000, 50, synth::simple_glyph(std::slice::from_ref(&sq))));
        cmap.push((c, i as u16 + 1));
    }
    synth::Spec::new(glyphs, cmap).build()
}

fn add(t: *mut MidCpuText, bytes: &[u8]) -> u32 {
    let mut id = 99u32;
    assert_eq!(unsafe { mid_cpu_text_add_font(t, bytes.as_ptr(), bytes.len(), &mut id) }, MID_CPU_OK);
    id
}

fn draw_text(t: *mut MidCpuText, text: &str, size: f32) -> (Vec<u8>, MidCpuTextReport) {
    let items = [text_item(4.0, 3.0, size, 0xFFFFFFFF, 0, text.len() as u32)];
    let mut px = vec![0u8; 60 * 30 * 4];
    let (code, r) = render_text(t, &items, text.as_bytes(), 0, &[], 60, 30, &mut px, &mut []);
    assert_eq!(code, MID_CPU_OK);
    (px, r)
}

#[test]
fn a_fallback_set_through_the_c_calls_changes_what_is_drawn_and_measured() {
    let t = handle();
    let kanji = add(t, &kanji_bytes(&[0x4E00]));
    assert_eq!(kanji, 1);
    let one = "\u{4E00}";
    let (before_px, before) = draw_text(t, one, 16.0);
    let (_, w_before) = measure(t, one, 16.0, 0);
    assert_eq!(before.glyphs, 1, "DejaVu has no such character: its missing glyph");
    assert_eq!(unsafe { mid_cpu_text_set_fallbacks(t, 0, &kanji, 1) }, MID_CPU_OK);
    let (after_px, after) = draw_text(t, one, 16.0);
    let (_, w_after) = measure(t, one, 16.0, 0);
    assert_eq!(after.glyphs, 1);
    assert_ne!(before_px, after_px, "the kanji's box is drawn in place of DejaVu's missing glyph");
    // The kanji is 1,000 units of a 1,000 unit em: as wide as the em that 16 pixels tall comes to in DejaVu.
    let em = mid_paint_cpu::em_for_height(&mid_text::Font::parse(DEJAVU.to_vec()).unwrap(), 16.0);
    assert_eq!(w_after, em);
    assert_ne!(w_before, w_after);
    // A third character that is in no font is still the missing glyph and measures as before.
    let (px_a, _) = draw_text(t, "\u{4E8C}", 16.0);
    let (px_b, _) = draw_text(t, "\u{4E8C}", 16.0);
    assert_eq!(px_a, px_b);
    // Clearing the list brings the old picture back, from the same cache.
    assert_eq!(unsafe { mid_cpu_text_set_fallbacks(t, 0, null(), 0) }, MID_CPU_OK);
    let (back_px, _) = draw_text(t, one, 16.0);
    assert_eq!(back_px, before_px);
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn the_picture_with_a_fallback_equals_a_fresh_handle_set_up_the_same_way() {
    // The cache is shared between fonts by key, so a handle that drew before the fallback was set must agree with one that never did.
    let used = handle();
    let fresh = handle();
    for t in [used, fresh] {
        add(t, &kanji_bytes(&[0x4E00, 0x4E8C]));
    }
    let text = "ab\u{4E00}\u{4E8C}cd";
    let _ = draw_text(used, text, 14.0);
    let _ = draw_text(used, "ab", 14.0);
    let one = 1u32;
    for t in [used, fresh] {
        assert_eq!(unsafe { mid_cpu_text_set_fallbacks(t, 0, &one, 1) }, MID_CPU_OK);
    }
    let (a, ra) = draw_text(used, text, 14.0);
    let (b, rb) = draw_text(fresh, text, 14.0);
    assert_eq!(a, b);
    assert_eq!((ra.glyphs, ra.drawn), (6, 3), "three runs: main, kanji, main");
    assert_eq!((rb.glyphs, rb.drawn), (6, 3));
    unsafe {
        mid_cpu_text_free(used);
        mid_cpu_text_free(fresh);
    }
}

#[test]
fn general_fallbacks_serve_a_font_with_no_list_of_its_own() {
    let t = handle();
    let k = add(t, &kanji_bytes(&[0x4E8C]));
    let (before, w0) = (draw_text(t, "\u{4E8C}", 16.0).0, measure(t, "\u{4E8C}", 16.0, 0).1);
    assert_eq!(unsafe { mid_cpu_text_set_general_fallbacks(t, &k, 1) }, MID_CPU_OK);
    let (after, w1) = (draw_text(t, "\u{4E8C}", 16.0).0, measure(t, "\u{4E8C}", 16.0, 0).1);
    assert_ne!(before, after);
    assert_ne!(w0, w1);
    assert_eq!(unsafe { mid_cpu_text_set_general_fallbacks(t, null(), 0) }, MID_CPU_OK);
    assert_eq!(draw_text(t, "\u{4E8C}", 16.0).0, before);
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn the_fallback_calls_refuse_bad_arguments_and_a_font_the_handle_lacks() {
    let t = handle();
    let id = 0u32;
    unsafe {
        assert_eq!(mid_cpu_text_set_fallbacks(null_mut(), 0, &id, 1), MID_CPU_BAD_ARGUMENT);
        assert_eq!(mid_cpu_text_set_fallbacks(t, 0, null(), 3), MID_CPU_BAD_ARGUMENT, "NULL ids with a count");
        assert_eq!(mid_cpu_text_set_fallbacks(t, 0, &id, usize::MAX), MID_CPU_BAD_ARGUMENT, "an absurd count");
        assert_eq!(mid_cpu_text_set_fallbacks(t, 7, &id, 1), MID_CPU_BAD_ARGUMENT, "font 7 is not one of the handle's");
        assert_eq!(mid_cpu_text_set_fallbacks(t, 0, &id, 1), MID_CPU_OK, "a font may list itself");
        assert_eq!(mid_cpu_text_set_fallbacks(t, 0, &9999u32, 1), MID_CPU_OK, "an id of no font is skipped when met");
        assert_eq!(mid_cpu_text_set_general_fallbacks(null_mut(), &id, 1), MID_CPU_BAD_ARGUMENT);
        assert_eq!(mid_cpu_text_set_general_fallbacks(t, null(), 2), MID_CPU_BAD_ARGUMENT);
        assert_eq!(mid_cpu_text_set_general_fallbacks(t, &id, usize::MAX), MID_CPU_BAD_ARGUMENT);
        mid_cpu_text_free(t);
    }
    // A cycle through the C calls ends.
    let t = handle();
    let b = add(t, &kanji_bytes(&[0x4E00]));
    unsafe {
        assert_eq!(mid_cpu_text_set_fallbacks(t, 0, &b, 1), MID_CPU_OK);
        let zero = 0u32;
        assert_eq!(mid_cpu_text_set_fallbacks(t, b, &zero, 1), MID_CPU_OK);
    }
    let (_, r) = draw_text(t, "\u{4E8C}z", 16.0);
    assert_eq!(r.glyphs, 2);
    unsafe { mid_cpu_text_free(t) };
}
