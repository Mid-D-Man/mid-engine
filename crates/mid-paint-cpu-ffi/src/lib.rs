// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu-ffi.md, section "lib.rs"
// ============================================================================
//! C ABI over [`mid_paint_cpu`].
//!
//! One call draws a whole paint list into a pixel buffer the host owns. Every
//! exported function runs its body inside `catch_unwind`, so a panic never
//! unwinds into C; it comes back as [`MID_CPU_PANIC`]. The header is
//! `include/mid_paint_cpu.h`. The same functions are the wasm export: compiled
//! for `wasm32-unknown-unknown` they work on the module's linear memory, and
//! [`mid_cpu_alloc`] and [`mid_cpu_free`] let a JavaScript host make room in it.

use std::panic::{catch_unwind, AssertUnwindSafe};

use mid_math::Color32;
use mid_paint_cpu::{
    render, GlyphPos, PaintItem, PaintView, KIND_CUSTOM, KIND_GLYPHS, KIND_LINE, KIND_POP_CLIP, KIND_PUSH_CLIP,
    KIND_RECT, KIND_TEXT,
};
use mid_raster::{BlendSpace, Canvas, SurfaceMut};

/// The version of this C interface. It changes when a function or a struct does.
pub const ABI_VERSION: u32 = 1;

/// The call succeeded.
pub const MID_CPU_OK: i32 = 0;
/// A pointer was null where it must not be, or a count was impossible.
pub const MID_CPU_BAD_ARGUMENT: i32 = 1;
/// The pixel buffer does not fit `width`, `height` and `stride`.
pub const MID_CPU_BAD_SURFACE: i32 = 2;
/// A panic was caught inside the call.
pub const MID_CPU_PANIC: i32 = 3;

/// Blend in linear light instead of sRGB.
pub const MID_CPU_FLAG_LINEAR: u32 = 1;
/// Draw over what the buffer holds instead of clearing it first.
pub const MID_CPU_FLAG_NO_CLEAR: u32 = 2;

/// Width of the self-test scene.
pub const SELFTEST_WIDTH: u32 = 64;
/// Height of the self-test scene.
pub const SELFTEST_HEIGHT: u32 = 48;
/// The clear color the self-test hash was taken with.
pub const SELFTEST_CLEAR: u32 = 0x1018_30FF;
/// FNV-1a 64 of the pixels of the self-test scene rendered in sRGB, identical
/// on every target (checked natively in the tests and under wasm32 in node).
pub const SELFTEST_HASH: u64 = 0xa4f2_d86c_3ef1_0871;

/// What one render did, as plain numbers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MidCpuReport {
    /// Items drawn.
    pub drawn: u32,
    /// Text items skipped.
    pub skipped_text: u32,
    /// Glyph items skipped.
    pub skipped_glyphs: u32,
    /// Items of an unknown kind skipped.
    pub skipped_unknown: u32,
    /// Pops with no clip open.
    pub ignored_pops: u32,
    /// Clips closed at the end.
    pub closed_clips: u32,
    /// Shapes that drew nothing because a value was bad.
    pub skipped_shapes: u32,
    /// How many custom rectangles the list held, which can exceed the room given.
    pub slot_count: u32,
}

/// A rectangle the host fills itself.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MidCpuSlot {
    /// The slot id of the custom item.
    pub id: u32,
    /// Left edge as given.
    pub x: f32,
    /// Top edge as given.
    pub y: f32,
    /// Width as given.
    pub w: f32,
    /// Height as given.
    pub h: f32,
    /// Left edge of the clip in force, in pixels.
    pub clip_x0: i32,
    /// Top edge of the clip in force.
    pub clip_y0: i32,
    /// Right edge of the clip in force, exclusive.
    pub clip_x1: i32,
    /// Bottom edge of the clip in force, exclusive.
    pub clip_y1: i32,
}

/// Whether `count` elements of `size` bytes cannot be one slice.
fn too_big(count: usize, size: usize) -> bool {
    match count.checked_mul(size) {
        Some(bytes) => bytes > isize::MAX as usize,
        None => true,
    }
}

/// The version of this interface.
#[no_mangle]
pub extern "C" fn mid_cpu_abi_version() -> u32 {
    ABI_VERSION
}

/// Draws a paint list into a pixel buffer.
///
/// The buffer is `RGBA8`, bytes in the order R, G, B, A, rows `stride` bytes
/// apart, `pixels_len` bytes long. Unless `MID_CPU_FLAG_NO_CLEAR` is set it is
/// cleared to `clear_rgba` (`0xRRGGBBAA`) first. Custom rectangles are written
/// to `slots`, at most `slot_cap` of them; `report.slot_count` says how many
/// there were. `glyphs`, `slots` and `report` may be NULL when unused.
///
/// # Safety
/// `items` must point to `item_count` readable `PaintItem`s (or be NULL when the
/// count is zero), `glyphs` likewise for `glyph_count` `GlyphPos`, `pixels` to
/// `pixels_len` writable bytes, `slots` to `slot_cap` writable `MidCpuSlot`s and
/// `report` to one writable `MidCpuReport`. None of the regions may overlap.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mid_cpu_render(
    items: *const PaintItem,
    item_count: usize,
    glyphs: *const GlyphPos,
    glyph_count: usize,
    pixels: *mut u8,
    pixels_len: usize,
    width: u32,
    height: u32,
    stride: usize,
    clear_rgba: u32,
    flags: u32,
    slots: *mut MidCpuSlot,
    slot_cap: usize,
    report: *mut MidCpuReport,
) -> i32 {
    let run = || -> i32 {
        let empty = width == 0 || height == 0;
        if (pixels.is_null() && !empty && pixels_len > 0)
            || (items.is_null() && item_count > 0)
            || (glyphs.is_null() && glyph_count > 0)
            || too_big(item_count, std::mem::size_of::<PaintItem>())
            || too_big(glyph_count, std::mem::size_of::<GlyphPos>())
            || pixels_len > isize::MAX as usize
        {
            return MID_CPU_BAD_ARGUMENT;
        }
        // SAFETY: the caller promised each region is readable or writable for
        // its length and that they do not overlap; null with a zero length is
        // turned into an empty slice below.
        let items: &[PaintItem] =
            if item_count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(items, item_count) } };
        let glyphs: &[GlyphPos] =
            if glyph_count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(glyphs, glyph_count) } };
        let buf: &mut [u8] =
            if pixels_len == 0 { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(pixels, pixels_len) } };

        let Some(mut surface) = SurfaceMut::new(buf, width, height, stride) else {
            return MID_CPU_BAD_SURFACE;
        };
        if flags & MID_CPU_FLAG_NO_CLEAR == 0 {
            surface.clear(Color32::from_u32_rgba(clear_rgba));
        }
        let space = if flags & MID_CPU_FLAG_LINEAR != 0 { BlendSpace::Linear } else { BlendSpace::Srgb };
        let mut canvas = Canvas::new(surface).with_blend_space(space);
        let r = render(&mut canvas, &PaintView { items, glyphs });

        if !slots.is_null() {
            for (i, s) in r.slots.iter().take(slot_cap).enumerate() {
                let out = MidCpuSlot {
                    id: s.id,
                    x: s.x,
                    y: s.y,
                    w: s.w,
                    h: s.h,
                    clip_x0: s.clip.x0,
                    clip_y0: s.clip.y0,
                    clip_x1: s.clip.x1,
                    clip_y1: s.clip.y1,
                };
                // SAFETY: `i < slot_cap`, and `slots` is writable for `slot_cap` entries.
                unsafe { slots.add(i).write(out) };
            }
        }
        if !report.is_null() {
            let out = MidCpuReport {
                drawn: r.drawn,
                skipped_text: r.skipped_text,
                skipped_glyphs: r.skipped_glyphs,
                skipped_unknown: r.skipped_unknown,
                ignored_pops: r.canvas.ignored_pops,
                closed_clips: r.canvas.closed_clips,
                skipped_shapes: r.canvas.skipped_shapes,
                slot_count: r.slots.len() as u32,
            };
            // SAFETY: `report` is writable for one `MidCpuReport`.
            unsafe { report.write(out) };
        }
        MID_CPU_OK
    };
    catch_unwind(AssertUnwindSafe(run)).unwrap_or(MID_CPU_PANIC)
}

/// Makes `size` zeroed bytes the host can write into, for a host that has no
/// allocator of its own, such as JavaScript filling a wasm module's memory.
/// Returns NULL for a size of zero. Free it with [`mid_cpu_free`] and the same size.
#[no_mangle]
pub extern "C" fn mid_cpu_alloc(size: usize) -> *mut u8 {
    if size == 0 {
        return std::ptr::null_mut();
    }
    Box::into_raw(vec![0u8; size].into_boxed_slice()) as *mut u8
}

/// Frees memory from [`mid_cpu_alloc`].
///
/// # Safety
/// `ptr` must be NULL or a pointer returned by `mid_cpu_alloc(size)` with the same
/// `size`, not freed before.
#[no_mangle]
pub unsafe extern "C" fn mid_cpu_free(ptr: *mut u8, size: usize) {
    if ptr.is_null() || size == 0 {
        return;
    }
    // SAFETY: by the contract above this is the boxed slice `mid_cpu_alloc` leaked.
    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, size)) });
}

/// Fills `out` with the self-test paint list and returns how many items there
/// are (the list is 11 items long), writing at most `cap` of them. Render it
/// into a `SELFTEST_WIDTH` by `SELFTEST_HEIGHT` buffer cleared to
/// `SELFTEST_CLEAR`; the pixels hash to `SELFTEST_HASH`.
///
/// # Safety
/// `out` must be NULL or writable for `cap` `PaintItem`s.
#[no_mangle]
pub unsafe extern "C" fn mid_cpu_selftest_items(out: *mut PaintItem, cap: usize) -> usize {
    let list = selftest_items();
    if !out.is_null() {
        for (i, it) in list.iter().take(cap).enumerate() {
            // SAFETY: `i < cap` and `out` is writable for `cap` items.
            unsafe { out.add(i).write(*it) };
        }
    }
    list.len()
}

/// The self-test scene: every kind once, an unknown kind, a clip, a translucent
/// rounded rectangle, a line and a custom slot.
pub fn selftest_items() -> Vec<PaintItem> {
    let it = |kind, color, a, b, c, d, extra, ts, tl| PaintItem {
        kind,
        color,
        a,
        b,
        c,
        d,
        extra,
        text_start: ts,
        text_len: tl,
    };
    vec![
        it(KIND_RECT, 0x2850A0FF, 4.0, 4.0, 30.0, 20.0, 0.0, 0, 0),
        it(KIND_RECT, 0xF0C040C0, 20.5, 12.25, 36.0, 26.0, 7.0, 0, 0),
        it(KIND_LINE, 0xFFFFFFE0, 2.0, 44.0, 62.0, 30.0, 3.0, 0, 0),
        it(KIND_PUSH_CLIP, 0, 36.0, 2.0, 24.0, 14.0, 0.0, 0, 0),
        it(KIND_RECT, 0x60E080FF, 30.0, 0.0, 40.0, 40.0, 0.0, 0, 0),
        it(KIND_POP_CLIP, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0),
        it(KIND_TEXT, 0xFFFFFFFF, 4.0, 30.0, 0.0, 0.0, 10.0, 0, 3),
        it(KIND_GLYPHS, 0xFFFFFFFF, 4.0, 40.0, 0.0, 0.0, 10.0, 0, 0),
        it(KIND_CUSTOM, 0, 40.0, 24.0, 16.0, 16.0, 0.0, 7, 0),
        it(99, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0),
        it(KIND_RECT, 0xFF000080, 0.0, 0.0, 6.0, 6.0, 0.0, 0, 0),
    ]
}
