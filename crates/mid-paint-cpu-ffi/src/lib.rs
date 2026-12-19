// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu-ffi.md, section "lib.rs"
// ============================================================================
//! C ABI over [`mid_paint_cpu`].
//!
//! One call draws a whole paint list into a pixel buffer the host owns. Every
//! exported function runs its body inside `catch_unwind`, so a panic never
//! unwinds into C; it comes back as [`MID_CPU_PANIC`]. Version 2 adds a text
//! handle that holds fonts and the glyph cache, and a render call that draws
//! text items with it. Version 3 adds the load of a `.mdix` fonts file into a
//! text handle (feature `mdix`, module [`mdix`]); the earlier functions and structs are unchanged. The header is
//! `include/mid_paint_cpu.h`. The same functions are the wasm export: compiled
//! for `wasm32-unknown-unknown` they work on the module's linear memory, and
//! [`mid_cpu_alloc`] and [`mid_cpu_free`] let a JavaScript host make room in it.

#[cfg(feature = "mdix-core")]
pub mod mdix;
#[cfg(feature = "mdix-core")]
pub use mdix::{load_font_file, Adopted, MidCpuFontsReport};
#[cfg(feature = "mdix")]
pub use mdix::{mid_cpu_text_load_fonts, MidCpuFontBytes};

use std::panic::{catch_unwind, AssertUnwindSafe};

use mid_math::Color32;
use mid_paint_cpu::{
    lower_text, render, render_with_text, GlyphPos, PaintItem, PaintView, Report, TextContext,
    KIND_CUSTOM, KIND_GLYPHS, KIND_LINE, KIND_POP_CLIP, KIND_PUSH_CLIP, KIND_RECT, KIND_TEXT,
};
use mid_raster::{BlendSpace, Canvas, SurfaceMut};
use mid_paint_cpu::text::{em_for_height, DEFAULT_CACHE_BYTES};
use mid_text::{Font, FontId, TextMeasure, TextStyle};

/// The version of this C interface. It changes when a function or a struct does.
pub const ABI_VERSION: u32 = 3;

/// The call succeeded.
pub const MID_CPU_OK: i32 = 0;
/// A pointer was null where it must not be, or a count was impossible.
pub const MID_CPU_BAD_ARGUMENT: i32 = 1;
/// The pixel buffer does not fit `width`, `height` and `stride`.
pub const MID_CPU_BAD_SURFACE: i32 = 2;
/// A panic was caught inside the call.
pub const MID_CPU_PANIC: i32 = 3;
/// A font could not be read: the bytes are not a font `mid-text` accepts.
pub const MID_CPU_BAD_FONT: i32 = 4;
/// A fonts file was refused: the text is not UTF-8, or DixScript would not read it. See `mdix.rs`.
pub const MID_CPU_BAD_FONTS_SOURCE: i32 = 5;
/// A fonts file gave no font: nothing in its list could be loaded, and the handle is as it was. See `mdix.rs`.
pub const MID_CPU_NO_FONTS: i32 = 6;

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

/// What the two render calls share. `text` is the handle's context, the host's
/// text pool and the font text items are shaped in, or `None` for version 1
/// behavior (text and glyph items skipped and counted).
///
/// # Safety
/// As [`mid_cpu_render`] for every pointer argument.
#[allow(clippy::too_many_arguments)]
unsafe fn render_common(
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
    text: Option<(&mut TextContext, &[u8], FontId)>,
) -> Result<(Report, u32), i32> {
    let empty = width == 0 || height == 0;
    if (pixels.is_null() && !empty && pixels_len > 0)
        || (items.is_null() && item_count > 0)
        || (glyphs.is_null() && glyph_count > 0)
        || too_big(item_count, std::mem::size_of::<PaintItem>())
        || too_big(glyph_count, std::mem::size_of::<GlyphPos>())
        || pixels_len > isize::MAX as usize
    {
        return Err(MID_CPU_BAD_ARGUMENT);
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
        return Err(MID_CPU_BAD_SURFACE);
    };
    if flags & MID_CPU_FLAG_NO_CLEAR == 0 {
        surface.clear(Color32::from_u32_rgba(clear_rgba));
    }
    let space = if flags & MID_CPU_FLAG_LINEAR != 0 { BlendSpace::Linear } else { BlendSpace::Srgb };
    let mut canvas = Canvas::new(surface).with_blend_space(space);
    let (r, dropped) = match text {
        None => (render(&mut canvas, &PaintView { items, glyphs }), 0),
        Some((ctx, pool, font)) => {
            // Text items become glyph items whose entries are appended after the host's own glyph pool.
            let lowered = lower_text(items, pool, ctx.fonts(), font, glyphs.len());
            let mut all = Vec::with_capacity(glyphs.len() + lowered.glyphs.len());
            all.extend_from_slice(glyphs);
            all.extend_from_slice(&lowered.glyphs);
            (render_with_text(&mut canvas, &PaintView { items: &lowered.items, glyphs: &all }, ctx), lowered.dropped)
        }
    };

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
    Ok((r, dropped))
}

/// Draws a paint list into a pixel buffer.
///
/// The buffer is `RGBA8`, bytes in the order R, G, B, A, rows `stride` bytes
/// apart, `pixels_len` bytes long. Unless `MID_CPU_FLAG_NO_CLEAR` is set it is
/// cleared to `clear_rgba` (`0xRRGGBBAA`) first. Custom rectangles are written
/// to `slots`, at most `slot_cap` of them; `report.slot_count` says how many
/// there were. `glyphs`, `slots` and `report` may be NULL when unused. Text and
/// glyph items are skipped and counted: this call has no fonts. See
/// [`mid_cpu_render_text`] for the call that draws them.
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
        // SAFETY: forwarded under the contract of this function.
        let done = unsafe {
            render_common(
                items, item_count, glyphs, glyph_count, pixels, pixels_len, width, height, stride, clear_rgba, flags,
                slots, slot_cap, None,
            )
        };
        let (r, _) = match done {
            Ok(x) => x,
            Err(code) => return code,
        };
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

/// What a render with text did: the fields of [`MidCpuReport`] in the same
/// order, then the text fields. A separate struct, so a host built for version 1
/// that calls `mid_cpu_render` still passes the size it was built with.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MidCpuTextReport {
    /// Items drawn (a text item that became a glyph item counts once).
    pub drawn: u32,
    /// Text items skipped; zero here, as text items are lowered first.
    pub skipped_text: u32,
    /// Glyph items skipped: the font, size, origin or glyph range could not be read.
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
    /// Glyphs blended, or found to have nothing to blend (a space).
    pub glyphs: u32,
    /// Glyphs of drawn runs left out: a position that is not finite or lies beyond 100,000 pixels, or a mask too big.
    pub left_out_glyphs: u32,
    /// Text items dropped before drawing: not UTF-8, a range outside the pool, a size or origin that is not finite
    /// and positive, or a default font the handle does not have.
    pub dropped_text: u32,
}

/// Fonts and the glyph cache, for drawing text. Opaque to C: made by
/// [`mid_cpu_text_new`], freed by [`mid_cpu_text_free`]. One thread at a time.
#[derive(Debug)]
pub struct MidCpuText {
    ctx: TextContext,
}

/// What the cache of a handle has done, and holds.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MidCpuTextStats {
    /// Masks found.
    pub hits: u64,
    /// Masks made.
    pub misses: u64,
    /// Times the cache was emptied because the next mask did not fit.
    pub clears: u64,
    /// Masks made and used once because they were too big to keep.
    pub uncached: u64,
    /// Bytes charged for the masks held.
    pub cache_bytes: u64,
    /// Masks held.
    pub cache_entries: u64,
}

/// Makes a text handle whose glyph cache holds about `cache_bytes` bytes (0 for
/// the default, 4 MiB). Returns NULL only if a panic was caught.
#[no_mangle]
pub extern "C" fn mid_cpu_text_new(cache_bytes: usize) -> *mut MidCpuText {
    catch_unwind(|| {
        let limit = if cache_bytes == 0 { DEFAULT_CACHE_BYTES } else { cache_bytes };
        let ctx = TextContext::with_cache_limit(mid_text::Fonts::new(), limit);
        Box::into_raw(Box::new(MidCpuText { ctx }))
    })
    .unwrap_or(std::ptr::null_mut())
}

/// Frees a handle from [`mid_cpu_text_new`]. NULL is allowed.
///
/// # Safety
/// `text` must be NULL or a handle from `mid_cpu_text_new`, not freed before and
/// not in use by another thread.
#[no_mangle]
pub unsafe extern "C" fn mid_cpu_text_free(text: *mut MidCpuText) {
    if text.is_null() {
        return;
    }
    // SAFETY: by the contract above this is the box `mid_cpu_text_new` leaked.
    let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(text) })));
}

/// Adds a TrueType font to the handle and writes its id to `out_id` (NULL
/// allowed). The bytes are copied; the caller keeps its buffer. Ids are 0, 1, 2
/// and so on in the order added. A collection gives its first font. Returns
/// `MID_CPU_BAD_FONT` if the bytes are not a font `mid-text` accepts (OpenType
/// with CFF outlines is not).
///
/// # Safety
/// `text` must be a live handle, `bytes` readable for `len` bytes (or NULL with a
/// length of zero, which is a bad font), `out_id` NULL or writable for one `u32`.
#[no_mangle]
pub unsafe extern "C" fn mid_cpu_text_add_font(text: *mut MidCpuText, bytes: *const u8, len: usize, out_id: *mut u32) -> i32 {
    let run = || -> i32 {
        if text.is_null() || (bytes.is_null() && len > 0) || too_big(len, 1) {
            return MID_CPU_BAD_ARGUMENT;
        }
        // SAFETY: `bytes` is readable for `len` bytes by the contract; a zero length gives an empty slice.
        let data: Vec<u8> = if len == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(bytes, len) }.to_vec() };
        let Ok(font) = Font::parse(data) else {
            return MID_CPU_BAD_FONT;
        };
        // SAFETY: `text` is a live handle by the contract.
        let id = unsafe { &mut *text }.ctx.add_font(font);
        if !out_id.is_null() {
            // SAFETY: `out_id` is writable for one `u32`.
            unsafe { out_id.write(id.0) };
        }
        MID_CPU_OK
    };
    catch_unwind(AssertUnwindSafe(run)).unwrap_or(MID_CPU_PANIC)
}

/// Sets the fonts to try, in order, for a character that `font` lacks: `count` ids of fonts added with `mid_cpu_text_add_font` (a count of
/// zero clears the list). A font's own fallbacks are tried before the next one in the list, each font once, so a list may name the font
/// itself or a font that names this one. An id of no font is skipped when the search meets it, so a fallback may be named before it is added.
/// Returns `MID_CPU_BAD_ARGUMENT` if `font` is not a font of the handle (the list is then unchanged). The glyph cache stays valid: a
/// mask is made for the font a character resolves to.
///
/// # Safety
/// `text` must be a live handle and `ids` readable for `count` `u32` (or NULL with a count of zero).
#[no_mangle]
pub unsafe extern "C" fn mid_cpu_text_set_fallbacks(text: *mut MidCpuText, font: u32, ids: *const u32, count: usize) -> i32 {
    let run = || -> i32 {
        if text.is_null() || (ids.is_null() && count > 0) || too_big(count, std::mem::size_of::<u32>()) {
            return MID_CPU_BAD_ARGUMENT;
        }
        // SAFETY: `ids` is readable for `count` values by the contract; a zero count gives an empty slice.
        let list: Vec<FontId> = if count == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(ids, count) }.iter().map(|&i| FontId(i)).collect() };
        // SAFETY: `text` is a live handle by the contract.
        let ok = unsafe { &mut *text }.ctx.set_fallbacks(FontId(font), &list);
        if ok {
            MID_CPU_OK
        } else {
            MID_CPU_BAD_ARGUMENT
        }
    };
    catch_unwind(AssertUnwindSafe(run)).unwrap_or(MID_CPU_PANIC)
}

/// Sets the general fallbacks: `count` font ids tried, after a text's font and its own fallbacks, for any character still missing (a count
/// of zero clears them).
///
/// # Safety
/// `text` must be a live handle and `ids` readable for `count` `u32` (or NULL with a count of zero).
#[no_mangle]
pub unsafe extern "C" fn mid_cpu_text_set_general_fallbacks(text: *mut MidCpuText, ids: *const u32, count: usize) -> i32 {
    let run = || -> i32 {
        if text.is_null() || (ids.is_null() && count > 0) || too_big(count, std::mem::size_of::<u32>()) {
            return MID_CPU_BAD_ARGUMENT;
        }
        // SAFETY: `ids` is readable for `count` values by the contract; a zero count gives an empty slice.
        let list: Vec<FontId> = if count == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(ids, count) }.iter().map(|&i| FontId(i)).collect() };
        // SAFETY: `text` is a live handle by the contract.
        unsafe { &mut *text }.ctx.set_general_fallbacks(&list);
        MID_CPU_OK
    };
    catch_unwind(AssertUnwindSafe(run)).unwrap_or(MID_CPU_PANIC)
}

/// Empties the glyph cache. The counters in [`MidCpuTextStats`] stay.
///
/// # Safety
/// `text` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn mid_cpu_text_clear_cache(text: *mut MidCpuText) -> i32 {
    if text.is_null() {
        return MID_CPU_BAD_ARGUMENT;
    }
    // SAFETY: `text` is a live handle by the contract.
    catch_unwind(AssertUnwindSafe(|| unsafe { &mut *text }.ctx.clear_cache())).map_or(MID_CPU_PANIC, |_| MID_CPU_OK)
}

/// Writes what the cache has done and holds to `out`.
///
/// # Safety
/// `text` must be a live handle and `out` writable for one `MidCpuTextStats`.
#[no_mangle]
pub unsafe extern "C" fn mid_cpu_text_stats(text: *const MidCpuText, out: *mut MidCpuTextStats) -> i32 {
    if text.is_null() || out.is_null() {
        return MID_CPU_BAD_ARGUMENT;
    }
    // SAFETY: `text` is a live handle by the contract.
    let cache = unsafe { &*text }.ctx.cache();
    let st = cache.stats();
    let v = MidCpuTextStats {
        hits: st.hits,
        misses: st.misses,
        clears: st.clears,
        uncached: st.uncached,
        cache_bytes: cache.bytes() as u64,
        cache_entries: cache.len() as u64,
    };
    // SAFETY: `out` is writable for one `MidCpuTextStats`.
    unsafe { out.write(v) };
    MID_CPU_OK
}

/// Writes to `out_width` the width in pixels of `len` bytes of UTF-8 text as a
/// text item `size` pixels tall (the height of a text item, see `mid_cpu_render_text`)
/// in font `font`: the width of its widest line, with only a newline
/// breaking lines. It is the width `mid_cpu_render_text` draws a text item of the
/// same bytes, size and font at, to the last bit, so a host that lays text out
/// with this call and draws it with that one has no mismatch. A font the handle
/// does not have measures as half an em a character, as `mid-text` does; a size
/// that is not finite and positive measures 0. Bytes that are not UTF-8 give
/// `MID_CPU_BAD_ARGUMENT` and leave `out_width` alone.
///
/// # Safety
/// `text` must be a live handle, `bytes` readable for `len` bytes (or NULL with a
/// length of zero) and `out_width` writable for one `f32`.
#[no_mangle]
pub unsafe extern "C" fn mid_cpu_text_measure(text: *const MidCpuText, bytes: *const u8, len: usize, size: f32, font: u32, out_width: *mut f32) -> i32 {
    let run = || -> i32 {
        if text.is_null() || out_width.is_null() || (bytes.is_null() && len > 0) || too_big(len, 1) {
            return MID_CPU_BAD_ARGUMENT;
        }
        // SAFETY: `bytes` is readable for `len` bytes by the contract; a zero length gives an empty slice.
        let raw: &[u8] = if len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(bytes, len) } };
        let Ok(s) = std::str::from_utf8(raw) else {
            return MID_CPU_BAD_ARGUMENT;
        };
        // SAFETY: `text` is a live handle by the contract.
        let fonts = unsafe { &*text }.ctx.fonts();
        // `size` is the height of a text item, as in a render call; a font the handle lacks takes it as the em.
        let em = fonts.get(FontId(font)).map_or(size, |f| em_for_height(f, size));
        let w = fonts.line_width(s, &TextStyle::new(FontId(font), em));
        // SAFETY: `out_width` is writable for one `f32`.
        unsafe { out_width.write(w) };
        MID_CPU_OK
    };
    catch_unwind(AssertUnwindSafe(run)).unwrap_or(MID_CPU_PANIC)
}

/// Draws a paint list into a pixel buffer like [`mid_cpu_render`], and draws its
/// text. Each text item (kind 4) is shaped in the font `default_font` (an id
/// from `mid_cpu_text_add_font`) with its top left at `(a, b)` and `extra` pixels
/// tall from the top of the font's ascent to the bottom of its descent (the
/// meaning of a font size in raylib), and drawn from the handle's glyph cache; its bytes are
/// `text_len` bytes of UTF-8 at `text_start` in `text_pool`. Glyph items (kind 5)
/// read their entries from `glyphs` and the font index in `c`. A text item that
/// cannot be drawn is dropped and counted in `report->dropped_text`.
///
/// # Safety
/// As [`mid_cpu_render`], and `text` must be a live handle not in use by another
/// thread, `text_pool` readable for `text_pool_len` bytes (or NULL with a length
/// of zero) and `report` writable for one `MidCpuTextReport`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mid_cpu_render_text(
    text: *mut MidCpuText,
    items: *const PaintItem,
    item_count: usize,
    text_pool: *const u8,
    text_pool_len: usize,
    default_font: u32,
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
    report: *mut MidCpuTextReport,
) -> i32 {
    let run = || -> i32 {
        if text.is_null() || (text_pool.is_null() && text_pool_len > 0) || too_big(text_pool_len, 1) {
            return MID_CPU_BAD_ARGUMENT;
        }
        // SAFETY: `text_pool` is readable for its length by the contract; a zero length gives an empty slice.
        let pool: &[u8] = if text_pool_len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(text_pool, text_pool_len) } };
        // SAFETY: `text` is a live handle, not shared across threads, by the contract.
        let ctx = unsafe { &mut (*text).ctx };
        // SAFETY: forwarded under the contract of this function.
        let done = unsafe {
            render_common(
                items, item_count, glyphs, glyph_count, pixels, pixels_len, width, height, stride, clear_rgba, flags,
                slots, slot_cap, Some((ctx, pool, FontId(default_font))),
            )
        };
        let (r, dropped) = match done {
            Ok(x) => x,
            Err(code) => return code,
        };
        if !report.is_null() {
            let out = MidCpuTextReport {
                drawn: r.drawn,
                skipped_text: r.skipped_text,
                skipped_glyphs: r.skipped_glyphs,
                skipped_unknown: r.skipped_unknown,
                ignored_pops: r.canvas.ignored_pops,
                closed_clips: r.canvas.closed_clips,
                skipped_shapes: r.canvas.skipped_shapes,
                slot_count: r.slots.len() as u32,
                glyphs: r.glyphs,
                left_out_glyphs: r.left_out_glyphs,
                dropped_text: dropped,
            };
            // SAFETY: `report` is writable for one `MidCpuTextReport`.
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

/// Width of the text self-test scene.
pub const SELFTEST_TEXT_WIDTH: u32 = 200;
/// Height of the text self-test scene.
pub const SELFTEST_TEXT_HEIGHT: u32 = 80;
/// The color the text self-test scene is cleared to.
pub const SELFTEST_TEXT_CLEAR: u32 = 0x1018_30FF;
/// The FNV-1a 64 hash of the text self-test scene's pixels, drawn with the
/// bundled `DejaVuSans.ttf` as font 0 and cleared to [`SELFTEST_TEXT_CLEAR`].
/// Pinned on x86_64 Linux; the phone and wasm compare against it.
pub const SELFTEST_TEXT_HASH: u64 = 0x8a00_c6cb_0efa_4c91;

/// The bytes of the text self-test scene's text pool: two lines, the first 19 bytes, a newline, the second 19.
pub const SELFTEST_TEXT_POOL: &[u8] = b"The quick brown fox\nAV To Wa jumps 0123";

/// The text self-test scene: a rounded panel and two text items, to be drawn
/// with [`mid_cpu_render_text`] with font 0 the bundled DejaVu Sans, into a
/// `SELFTEST_TEXT_WIDTH` by `SELFTEST_TEXT_HEIGHT` buffer cleared to
/// `SELFTEST_TEXT_CLEAR`, with `SELFTEST_TEXT_POOL` as the text pool.
pub fn selftest_text_items() -> Vec<PaintItem> {
    let it = |kind, color, a, b, c, d, extra, ts, tl| PaintItem { kind, color, a, b, c, d, extra, text_start: ts, text_len: tl };
    vec![
        it(KIND_RECT, 0x203060FF, 2.0, 2.0, 196.0, 76.0, 6.0, 0, 0),
        it(KIND_TEXT, 0xF0F0F0FF, 8.0, 6.0, 0.0, 0.0, 14.0, 0, 19),
        it(KIND_TEXT, 0xFFC040FF, 8.5, 40.0, 0.0, 0.0, 12.0, 20, 19),
    ]
}

/// Fills `out` with the text self-test items and returns how many there are (3),
/// writing at most `cap` of them.
///
/// # Safety
/// `out` must be NULL or writable for `cap` `PaintItem`s.
#[no_mangle]
pub unsafe extern "C" fn mid_cpu_selftest_text_items(out: *mut PaintItem, cap: usize) -> usize {
    let list = selftest_text_items();
    if !out.is_null() {
        for (i, it) in list.iter().take(cap).enumerate() {
            // SAFETY: `i < cap` and `out` is writable for `cap` items.
            unsafe { out.add(i).write(*it) };
        }
    }
    list.len()
}

/// Copies the text self-test scene's text pool to `out` (at most `cap` bytes)
/// and returns its length (39).
///
/// # Safety
/// `out` must be NULL or writable for `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn mid_cpu_selftest_text_pool(out: *mut u8, cap: usize) -> usize {
    if !out.is_null() {
        for (i, b) in SELFTEST_TEXT_POOL.iter().take(cap).enumerate() {
            // SAFETY: `i < cap` and `out` is writable for `cap` bytes.
            unsafe { out.add(i).write(*b) };
        }
    }
    SELFTEST_TEXT_POOL.len()
}
