//! The editor's paint list through the CPU backend, the way a C host does it: the pointer the editor hands out goes straight to
//! `mid_cpu_render`. Only built with the `paint-cpu` feature.
#![cfg(feature = "paint-cpu")]

use std::ffi::{c_char, c_void};

use mid_editor::paint::KIND_TEXT;
use mid_editor::PaintItem;
use mid_editor_ffi::mid_paint_cpu_ffi::{mid_cpu_abi_version, mid_cpu_render, MidCpuReport, MID_CPU_OK};
use mid_editor_ffi::*;

unsafe extern "C" fn measure(_user: *mut c_void, _text: *const c_char, len: usize, size: f32) -> f32 {
    len as f32 * size * 0.5
}

const CLEAR: u32 = 0x1B1B_1FFF;

/// Builds an editor of `w` by `h`, runs one frame and renders its list into a fresh buffer of the same size.
fn render_frame(w: u32, h: u32) -> (Vec<u8>, MidCpuReport, usize, usize) {
    // SAFETY: `measure` is valid; the handle is freed below.
    let ed = unsafe { mid_editor_new(w as f32, h as f32, Some(measure), std::ptr::null_mut()) };
    assert!(!ed.is_null());
    let (mut n, mut text) = (0usize, 0usize);
    // SAFETY: `ed` is live, and the pointers returned stay valid until the next frame call or the free.
    let items = unsafe {
        mid_editor_frame(ed, 0.016);
        mid_editor_paint_items(ed, &mut n)
    };
    // SAFETY: the library promises `n` items at `items`.
    for it in unsafe { std::slice::from_raw_parts(items, n) } {
        text += usize::from(it.kind == KIND_TEXT);
    }
    let mut pixels = vec![0u8; (w * h * 4) as usize];
    let mut report = MidCpuReport::default();
    // SAFETY: the buffer is `pixels.len()` bytes with a stride of 4 * w. The cast is the one a C host makes: the editor's item and the
    // backend's item are the same 36 bytes.
    let code = unsafe {
        mid_cpu_render(
            items.cast::<PaintItem>().cast(),
            n,
            std::ptr::null(),
            0,
            pixels.as_mut_ptr(),
            pixels.len(),
            w,
            h,
            (w * 4) as usize,
            CLEAR,
            0,
            std::ptr::null_mut(),
            0,
            &mut report,
        )
    };
    assert_eq!(code, MID_CPU_OK);
    // SAFETY: `ed` is live and freed once.
    assert_eq!(unsafe { mid_editor_panic_count(ed) }, 0);
    unsafe { mid_editor_free(ed) };
    (pixels, report, n, text)
}

#[test]
fn the_backend_is_in_the_library_and_speaks_abi_three() {
    assert_eq!(mid_cpu_abi_version(), 3);
}

#[test]
fn the_editors_list_draws_through_the_backend_with_nothing_unknown_and_all_text_left_to_the_host() {
    let (pixels, report, items, text) = render_frame(411, 891);
    assert!(items > 50 && text > 5, "{items} items, {text} of them text");
    assert_eq!(report.skipped_text as usize, text, "every text item is the host's to draw");
    assert_eq!(report.skipped_unknown, 0);
    assert_eq!(report.skipped_shapes, 0);
    assert_eq!(report.skipped_glyphs, 0);
    assert_eq!(report.slot_count, 0);
    assert!(report.drawn > 20, "{} drawn", report.drawn);
    let clear = CLEAR.to_be_bytes();
    let drawn_over = pixels.chunks_exact(4).filter(|p| *p != clear).count();
    assert!(drawn_over > 411 * 891 / 4, "{drawn_over} pixels differ from the clear color");
}

#[test]
fn a_frame_is_the_same_bytes_every_time() {
    let a = render_frame(300, 600).0;
    let b = render_frame(300, 600).0;
    assert_eq!(a, b);
}
