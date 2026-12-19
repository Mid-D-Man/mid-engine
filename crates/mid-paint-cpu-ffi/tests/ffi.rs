// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu-ffi.md, section "lib.rs"
// ============================================================================
//! The C ABI as a C host calls it: raw pointers, counts, codes.

use std::ptr::{null, null_mut};

use mid_paint_cpu::{GlyphPos, PaintItem, KIND_CUSTOM, KIND_RECT};
use mid_paint_cpu_ffi::*;

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn rect(color: u32, a: f32, b: f32, c: f32, d: f32) -> PaintItem {
    PaintItem { kind: KIND_RECT, color, a, b, c, d, ..Default::default() }
}

/// Calls `mid_cpu_render` with the plain arguments of a typical host.
fn render(items: &[PaintItem], w: u32, h: u32, clear: u32, flags: u32, pixels: &mut [u8]) -> (i32, MidCpuReport) {
    let mut report = MidCpuReport::default();
    let code = unsafe {
        mid_cpu_render(
            items.as_ptr(),
            items.len(),
            null(),
            0,
            pixels.as_mut_ptr(),
            pixels.len(),
            w,
            h,
            w as usize * 4,
            clear,
            flags,
            null_mut(),
            0,
            &mut report,
        )
    };
    (code, report)
}

#[test]
fn the_version_is_three() {
    assert_eq!(mid_cpu_abi_version(), 3);
    assert_eq!(ABI_VERSION, 3);
}

#[test]
fn a_render_clears_draws_and_reports() {
    let mut px = vec![9u8; 8 * 8 * 4];
    let (code, r) = render(&[rect(0xFF0000FF, 1.0, 1.0, 2.0, 2.0)], 8, 8, 0x102030FF, 0, &mut px);
    assert_eq!(code, MID_CPU_OK);
    assert_eq!(r.drawn, 1);
    assert_eq!(&px[0..4], &[0x10, 0x20, 0x30, 0xFF], "cleared");
    let i = (8 + 1) * 4;
    assert_eq!(&px[i..i + 4], &[255, 0, 0, 255], "drawn");
}

#[test]
fn the_no_clear_flag_draws_over_what_is_there() {
    let mut px = vec![0u8; 4 * 4 * 4];
    for p in px.chunks_exact_mut(4) {
        p.copy_from_slice(&[1, 2, 3, 255]);
    }
    let (code, _) = render(&[rect(0xFF0000FF, 0.0, 0.0, 1.0, 1.0)], 4, 4, 0xFFFFFFFF, MID_CPU_FLAG_NO_CLEAR, &mut px);
    assert_eq!(code, MID_CPU_OK);
    assert_eq!(&px[0..4], &[255, 0, 0, 255]);
    assert_eq!(&px[4..8], &[1, 2, 3, 255], "the rest was left alone");
}

#[test]
fn the_linear_flag_blends_in_linear_light() {
    let item = rect(0xFFFFFF80, 0.0, 0.0, 2.0, 2.0);
    let mut a = vec![0u8; 2 * 2 * 4];
    let mut b = vec![0u8; 2 * 2 * 4];
    render(&[item], 2, 2, 0x000000FF, 0, &mut a);
    render(&[item], 2, 2, 0x000000FF, MID_CPU_FLAG_LINEAR, &mut b);
    assert_eq!(a[0], 128);
    assert_eq!(b[0], 188);
}

#[test]
fn a_stride_larger_than_a_row_leaves_the_padding_alone() {
    let mut px = vec![7u8; 20 * 3];
    let item = rect(0xFF0000FF, 0.0, 0.0, 4.0, 3.0);
    let code = unsafe {
        mid_cpu_render(&item, 1, null(), 0, px.as_mut_ptr(), px.len(), 4, 3, 20, 0x000000FF, 0, null_mut(), 0, null_mut())
    };
    assert_eq!(code, MID_CPU_OK);
    assert_eq!(&px[0..4], &[255, 0, 0, 255]);
    assert_eq!(&px[16..20], &[7, 7, 7, 7], "padding untouched");
}

#[test]
fn custom_rectangles_are_written_to_the_slots_and_counted_in_full() {
    let items = [
        PaintItem { kind: KIND_CUSTOM, a: 1.0, b: 2.0, c: 3.0, d: 4.0, text_start: 5, ..Default::default() },
        PaintItem { kind: KIND_CUSTOM, a: 6.0, b: 7.0, c: 8.0, d: 9.0, text_start: 10, ..Default::default() },
        PaintItem { kind: KIND_CUSTOM, a: 0.0, b: 0.0, c: 1.0, d: 1.0, text_start: 11, ..Default::default() },
    ];
    let mut px = vec![0u8; 16 * 16 * 4];
    let mut slots = [MidCpuSlot::default(); 2];
    let mut r = MidCpuReport::default();
    let code = unsafe {
        mid_cpu_render(
            items.as_ptr(), 3, null(), 0, px.as_mut_ptr(), px.len(), 16, 16, 64, 0, 0, slots.as_mut_ptr(), 2, &mut r,
        )
    };
    assert_eq!(code, MID_CPU_OK);
    assert_eq!(r.slot_count, 3, "the total, even though there was room for two");
    assert_eq!((slots[0].id, slots[0].x, slots[0].w), (5, 1.0, 3.0));
    assert_eq!((slots[1].id, slots[1].y, slots[1].h), (10, 7.0, 9.0));
    assert_eq!((slots[0].clip_x1, slots[0].clip_y1), (16, 16));
}

#[test]
fn skipped_items_are_counted_in_the_report() {
    let items = [
        PaintItem { kind: 4, ..Default::default() },
        PaintItem { kind: 5, ..Default::default() },
        PaintItem { kind: 77, ..Default::default() },
        PaintItem { kind: 2, ..Default::default() },
    ];
    let glyphs = [GlyphPos::default()];
    let mut px = vec![0u8; 4 * 4 * 4];
    let mut r = MidCpuReport::default();
    let code = unsafe {
        mid_cpu_render(items.as_ptr(), 4, glyphs.as_ptr(), 1, px.as_mut_ptr(), px.len(), 4, 4, 16, 0, 0, null_mut(), 0, &mut r)
    };
    assert_eq!(code, MID_CPU_OK);
    assert_eq!((r.skipped_text, r.skipped_glyphs, r.skipped_unknown, r.ignored_pops, r.drawn), (1, 1, 1, 1, 1));
}

#[test]
fn a_null_report_and_null_slots_are_fine() {
    let mut px = vec![0u8; 2 * 2 * 4];
    let item = rect(0xFF0000FF, 0.0, 0.0, 1.0, 1.0);
    let code = unsafe { mid_cpu_render(&item, 1, null(), 0, px.as_mut_ptr(), px.len(), 2, 2, 8, 0, 0, null_mut(), 0, null_mut()) };
    assert_eq!(code, MID_CPU_OK);
}

#[test]
fn an_empty_list_with_null_pointers_is_fine() {
    let mut px = vec![0u8; 2 * 2 * 4];
    let code = unsafe { mid_cpu_render(null(), 0, null(), 0, px.as_mut_ptr(), px.len(), 2, 2, 8, 0x11223344, 0, null_mut(), 0, null_mut()) };
    assert_eq!(code, MID_CPU_OK);
    assert_eq!(&px[0..4], &[0x11, 0x22, 0x33, 0x44], "it still clears");
}

#[test]
fn a_zero_sized_surface_needs_no_buffer() {
    let code = unsafe { mid_cpu_render(null(), 0, null(), 0, null_mut(), 0, 0, 0, 0, 0, 0, null_mut(), 0, null_mut()) };
    assert_eq!(code, MID_CPU_OK);
}

#[test]
fn bad_arguments_are_refused_with_a_code() {
    let item = rect(0xFF0000FF, 0.0, 0.0, 1.0, 1.0);
    let mut px = vec![0u8; 4 * 4 * 4];
    let call = |items: *const PaintItem, n: usize, glyphs: *const GlyphPos, gn: usize, p: *mut u8, plen: usize, w, h, stride| unsafe {
        mid_cpu_render(items, n, glyphs, gn, p, plen, w, h, stride, 0, 0, null_mut(), 0, null_mut())
    };
    assert_eq!(call(null(), 1, null(), 0, px.as_mut_ptr(), 64, 4, 4, 16), MID_CPU_BAD_ARGUMENT, "items null");
    assert_eq!(call(&item, 1, null(), 3, px.as_mut_ptr(), 64, 4, 4, 16), MID_CPU_BAD_ARGUMENT, "glyphs null");
    assert_eq!(call(&item, 1, null(), 0, null_mut(), 64, 4, 4, 16), MID_CPU_BAD_ARGUMENT, "pixels null");
    assert_eq!(call(&item, usize::MAX / 8, null(), 0, px.as_mut_ptr(), 64, 4, 4, 16), MID_CPU_BAD_ARGUMENT, "count too big");
    assert_eq!(call(&item, 1, null(), 0, px.as_mut_ptr(), usize::MAX, 4, 4, 16), MID_CPU_BAD_ARGUMENT, "length too big");
}

#[test]
fn a_buffer_that_does_not_fit_the_surface_is_refused_with_a_code() {
    let item = rect(0xFF0000FF, 0.0, 0.0, 1.0, 1.0);
    let mut px = vec![0u8; 4 * 4 * 4];
    let mut call = |plen: usize, w, h, stride| unsafe {
        mid_cpu_render(&item, 1, null(), 0, px.as_mut_ptr(), plen, w, h, stride, 0, 0, null_mut(), 0, null_mut())
    };
    assert_eq!(call(63, 4, 4, 16), MID_CPU_BAD_SURFACE, "one byte short");
    assert_eq!(call(64, 4, 4, 15), MID_CPU_BAD_SURFACE, "stride below a row");
    assert_eq!(call(64, 5, 4, 16), MID_CPU_BAD_SURFACE, "row wider than the stride");
    assert_eq!(call(64, 4, 5, 16), MID_CPU_BAD_SURFACE, "one row too many");
    assert_eq!(call(64, 4, 4, 16), MID_CPU_OK);
}

#[test]
fn memory_from_alloc_is_zeroed_writable_and_freed() {
    assert!(mid_cpu_alloc(0).is_null());
    let p = mid_cpu_alloc(100);
    assert!(!p.is_null());
    unsafe {
        assert!(std::slice::from_raw_parts(p, 100).iter().all(|&b| b == 0));
        p.add(99).write(7);
        assert_eq!(p.add(99).read(), 7);
        mid_cpu_free(p, 100);
        mid_cpu_free(null_mut(), 100);
        mid_cpu_free(null_mut(), 0);
    }
}

#[test]
fn the_selftest_list_has_eleven_items_and_a_short_buffer_gets_a_prefix() {
    assert_eq!(unsafe { mid_cpu_selftest_items(null_mut(), 0) }, 11);
    let mut few = [PaintItem::default(); 3];
    assert_eq!(unsafe { mid_cpu_selftest_items(few.as_mut_ptr(), 3) }, 11);
    assert_eq!(few[0], selftest_items()[0]);
    assert_eq!(few[2], selftest_items()[2]);
}

#[test]
fn the_selftest_scene_renders_to_its_pinned_hash_and_reports_what_it_holds() {
    let items = selftest_items();
    let mut px = vec![0u8; SELFTEST_WIDTH as usize * SELFTEST_HEIGHT as usize * 4];
    let (code, r) = render(&items, SELFTEST_WIDTH, SELFTEST_HEIGHT, SELFTEST_CLEAR, 0, &mut px);
    assert_eq!(code, MID_CPU_OK);
    eprintln!("selftest hash {:#018x}", fnv1a(&px));
    assert_eq!((r.skipped_text, r.skipped_glyphs, r.skipped_unknown, r.slot_count), (1, 1, 1, 1));
    assert_eq!(r.drawn, 7);
    assert_eq!(r.closed_clips, 0);
    assert_eq!(fnv1a(&px), SELFTEST_HASH);
}
