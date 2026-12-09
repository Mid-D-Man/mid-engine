# mid-paint-cpu-ffi

## Overview

The C ABI over `mid-paint-cpu`, the CPU backend of `docs/mid-paint-cpu.md`. One call draws a whole paint list into a
pixel buffer the host owns. It is kept apart from the core so the core stays free of `unsafe`, the way
`mid-editor-ffi` is kept apart from `mid-editor`, and it has no `[lints]` table for the same reason. The crate
builds as `lib`, `staticlib` and `cdylib`; built for `wasm32-unknown-unknown` the same functions are the wasm
export. The header is `crates/mid-paint-cpu-ffi/include/mid_paint_cpu.h`.

The Android editor host uses it through `mid-editor-ffi`, which carries it in its own static library under
the `paint-cpu` feature (`docs/mid-editor-ffi.md`), because a host links one Rust static library. The
header and `mid_editor.h` coexist: each skips the item type and the five shared kinds when the other has
been included. How the host draws with it, and what it logs, is in `docs/mid-editor.md`, section
`apps/editor-android/main.c`.

## Decisions

- **A stateless call for shapes.** `mid_cpu_render` has no handle and no lifetime to manage: the host passes the list, a
  glyph pool and a pixel buffer with its length and stride, a clear color and flags, and optionally room for slots and a
  report. The buffer length is a parameter so the call can check it; a C API that could not would have to trust the host.
- **A handle for text (version 2, 2026-12-06).** Drawing text needs fonts and a cache of glyph masks that live between
  frames, so text has a handle: `mid_cpu_text_new`, `mid_cpu_text_add_font` (the bytes are copied; ids 0, 1, 2 in
  order), `mid_cpu_text_free`, `mid_cpu_text_clear_cache`, `mid_cpu_text_stats`, and `mid_cpu_render_text`, which is
  `mid_cpu_render` plus the handle, a text pool and a default font. The handle is not safe to share between threads; it
  is one owner at a time, as the render call writes to its cache. A panic caught inside a call leaves the handle in an
  unknown state, and the host should free it.
- **Version 2 only adds.** The version 1 functions and the 32-byte `MidCpuReport` are unchanged, so a host built for
  version 1 keeps working against a version 2 library, and the new call has its own larger `MidCpuTextReport` (the same
  eight fields first, then `glyphs`, `left_out_glyphs`, `dropped_text`). A new return code, `MID_CPU_BAD_FONT` (4), says
  the bytes of a font could not be read.
- **Fallback fonts through the handle (2026-12-07).** `mid_cpu_text_set_fallbacks(text, font, ids, count)` sets the fonts to
  try, in order, for a character `font` lacks, and `mid_cpu_text_set_general_fallbacks(text, ids, count)` sets the general list;
  a count of zero clears. The search is the one of `docs/mid-text.md` (own list depth first, then the general list, each font
  once), so a list may name the font itself or a cycle and an id of no font is skipped. `MID_CPU_BAD_ARGUMENT` for a font the
  handle lacks (the list is unchanged), a NULL handle, NULL ids with a count, or an absurd count. A text drawn after the call is
  laid out over the chain, and `mid_cpu_text_measure` follows the same chain, so the measure and the drawing still agree. The
  cache is not cleared: a mask is made for the font a character resolves to and keyed by it. A text over several fonts counts
  as several items in `drawn` (one per run) and its glyphs in `glyphs`. All fonts of a text are drawn at one em size.
- **A measure beside the drawing (2026-12-06).** `mid_cpu_text_measure(text, bytes, len, size, font, &width)` gives the
  width of the widest line of the bytes in a font as a text item `size` pixels tall (the same height the render call
  reads, converted to an em the same way), from the same `Fonts::line_width` whose result equals,
  bit for bit, where `mid_cpu_render_text` ends the last glyph of a one-line text. A host lays text out with it and the
  drawing agrees with the layout. It follows the measure's rules: a font the handle lacks is half an em a character, a
  size not finite and positive is 0, a newline breaks lines and the widest counts; bytes that are not UTF-8 are refused
  and the output stays as it was.
- **Text items are lowered inside the call.** The host hands over its list as it is, text items included, with the UTF-8
  pool they point into. The call lowers them with the default font (`mid_text` shapes, `lower_text` makes glyph items),
  appends the new glyph entries after the host's own glyph pool, and draws. A host that already makes glyph items keeps
  doing so; both kinds can be in one list.
- **Return codes say what was wrong:** `MID_CPU_OK`, `MID_CPU_BAD_ARGUMENT`, `MID_CPU_BAD_SURFACE`,
  `MID_CPU_PANIC`. Every call runs inside `catch_unwind`, so a panic never unwinds into C.
- **Flags, not modes:** `MID_CPU_FLAG_LINEAR` selects the linear-light blend of the contract and
  `MID_CPU_FLAG_NO_CLEAR` draws over the buffer's content.
- **`mid_cpu_alloc` and `mid_cpu_free`** let a host with no allocator of its own, JavaScript filling a wasm
  module's memory, make room for the list and the pixels.
- **A self-test scene in the C API.** `mid_cpu_selftest_items` fills a list of 11 items that covers every kind, an
  unknown kind, a clip, a translucent rounded rectangle, a line and a custom slot. Its 64 by 48 render has a
  pinned hash, so a host can check the whole path, header to pixels, with one call.
- **A text self-test scene.** `mid_cpu_selftest_text_items` and `mid_cpu_selftest_text_pool` give a panel and two text
  items (200 by 80), which with the bundled DejaVu Sans as font 0 draw to the hash `0x8a00c6cb0efa4c91`. It depends on the
  font bytes, so a host that loads another font must not compare against it.
- **The interface version** is `MID_CPU_ABI_VERSION`, 2; it changes when a function or a struct does.

## Modules

### `lib.rs`

**What it does:** `mid_cpu_render`, `mid_cpu_abi_version`, `mid_cpu_alloc`, `mid_cpu_free`,
`mid_cpu_selftest_items`, the report and slot structs, the return codes and flags, and `selftest_items`; since
version 2 the text handle (`MidCpuText`, `mid_cpu_text_new`, `_free`, `_add_font`, `_clear_cache`, `_stats`),
`mid_cpu_text_measure`, `mid_cpu_render_text` with `MidCpuTextReport` and `MidCpuTextStats`, and the text self-test (`selftest_text_items`,
`mid_cpu_selftest_text_items`, `mid_cpu_selftest_text_pool`). The two render calls share one function,
`render_common`, so the checks, the surface, the clip and the slots behave the same in both. The C declarations are in
`include/mid_paint_cpu.h`.

**Decisions:**
- Arguments are checked before any slice is made: a null pointer with a nonzero count, a count whose byte size
  overflows or exceeds `isize::MAX`, and a buffer length above `isize::MAX` are `MID_CPU_BAD_ARGUMENT`; a buffer
  that does not fit width, height and stride is `MID_CPU_BAD_SURFACE`. A zero-sized surface needs no buffer.
- Custom rectangles go to the caller's `slots` up to `slot_cap`, and `report.slot_count` is the full number, so a
  host can see it was given too little room.
- Every `unsafe` block has a `SAFETY` comment naming what the caller promised.

**Tests:** `tests/text.rs` (19 tests, since 2026-12-06; the last four are the fallbacks: a fallback set through the C calls changing what is drawn and measured and clearing it bringing the old picture back from the same cache, a used handle agreeing with a fresh one set up the same way, the general list serving a font with no list of its own, and the refusals and a cycle; and before them the last three are the measure: drawn end and measured width equal to the last bit for 8 texts at 6 sizes through the C calls, kerning in the measure with the edge cases of the header, and bad arguments leaving the output alone): a handle made and freed with NULL allowed; font ids in order
and four kinds of bad font (not a font, empty, OpenType with CFF outlines, a truncated file) refused with
`MID_CPU_BAD_FONT` and no id written, and the bad-argument codes; the text self-test scene drawn through the C calls to
the pinned hash, with its report (3 drawn, 38 glyphs); a second render with the same handle giving the same pixels; the
version 1 call still skipping and counting text, and its report staying 32 bytes; text that cannot be drawn dropped and
counted while the rest of the list draws, and a missing default font dropping every text item; bad arguments (NULL
handle, NULL pool with a length, an absurd length, NULL pixels, a buffer too short); the cache's misses, hits and
clearing, with the counters kept; a 1,500-byte cache giving the same picture with clears; the host's own glyph items and
text items drawn together; custom slots written by the text call; entries left out and counted.
`tests/ffi.rs` (15 tests: version, clear and draw, no-clear, linear, a stride with padding, slots and
truncation, skipped counts, null report and slots, an empty list with null pointers, a zero-sized surface, bad
arguments, buffers that do not fit, alloc and free, the self-test list, the self-test render and its hash).
`tools/check.mjs` drives the wasm build the way a browser host would: it makes room with `mid_cpu_alloc`, fills
the self-test list, renders, wraps the pixels as a `Uint8ClampedArray` over the module's memory (what
`new ImageData(pixels, w, h)` takes) and compares the hash with the native one; since 2026-12-06 it then reads the bundled
font, makes a text handle, adds the font, draws the text self-test scene and compares that hash too.

The panic path (`MID_CPU_PANIC`) has no test: nothing in the render can be made to panic from the outside, so
the `catch_unwind` is a guard that has not been exercised.


## Not built yet

The host using the text calls (the Android host still draws its own text over the CPU texture), a way to add a font
that is not TrueType, a font count and per-font information in the stats, and an interface for a font file read from a
path. The panic path has no test (below).

## Verification status

Sandbox only, rustc 1.97.1: 34 tests pass in this crate (15 of version 1, 19 of text) [run]; `cargo check -p mid-paint-cpu-ffi --target
wasm32-unknown-unknown` and clippy with `--all-targets --no-deps` report nothing. Seven of the 18 mutants of
`docs/mid-paint-cpu.md` target this crate (the no-clear flag inverted, the linear flag ignored, one slot too few
written, the slot count capped by the room, a huge buffer length accepted, memory not zeroed, a wrong error code)
and all were caught. The wasm build, driven by `tools/check.mjs` under node (V8), renders the self-test scene to
`0xa4f2d86c3ef10871`, the native hash.

A C host has used it since 2026-11-30 (`apps/editor-android/main.c`, desktop self-test, x86_64, sandbox): the
header compiled under `gnu99`, `c99` and `c11` with `-pedantic`, the host rendered the self-test scene through
`mid_cpu_abi_version`, `mid_cpu_selftest_items` and `mid_cpu_render` and got `0xa4f2d86c3ef10871`, and it drew
the editor's paint list for 97 frames of a scripted session with no error, no unknown kind and no bad shape.

32-bit ARM has run it: the Android host draws the self-test scene at start-up and the phone's console showed
`cpu selftest: hash ok (a4f2d86c3ef10871)` on 2026-12-02 [phone], so the 32-bit ARM build gives the pinned bytes, as
x86_64 and wasm32 do.

Text, 2026-12-06 [run]: 15 hand-made mutants of the new code (the glyph base of the lowering, the host's glyph pool kept,
each of the three new report fields, the font id written, the default cache budget, the stats fields, the bad-font
code, the NULL-handle and NULL-pool checks, the self-test pool length and hash, the cache clear, the slots) gave 14
caught on the first run and one survivor, the `left_out_glyphs` field, which had no test and now has one and is caught.
The wasm build under node 22 (V8, 32-bit) draws the text self-test scene to `0x8a00c6cb0efa4c91`, the hash x86_64 gives
through the C calls and through the Rust API, so the text path matches across a 32-bit target. clippy reports nothing.

Not run: the browser, the panic path, the text calls from the C host, 32-bit ARM or the phone for text.

## CI and Workflows

Covered by `.github/workflows/mid-paint-cpu-test.yml`; see `docs/mid-paint-cpu.md`.

## Fixes and Problems

### The panic path is not tested

`MID_CPU_PANIC` comes from a `catch_unwind` around the call body. Nothing in the render can be made to panic from the
outside, so the guard has not been exercised.

### The header was not compiled, and then it did not compile with the editor's

`mid_paint_cpu.h` was written by hand and checked by reading it against the Rust structs; no C compiler was run on
it. The layouts it describes are checked from the Rust side (`tests/layout.rs` of `mid-paint-cpu` and the ABI tests).
The first host that included it next to `mid_editor.h` failed: both declare `MidPaintItem` and `MID_PAINT_RECT` and
the others, and C does not allow a struct to be defined twice (`redefinition of 'struct MidPaintItem'`); the
kinds were an `enum` in one and `#define`s in the other. Fixed by a guard in each header (`docs/mid-editor-ffi.md`,
section `include/mid_editor.h`). The header compiles alone and with the editor's, in both orders, under three C
standards; the check is a compile of a small C file here, not a test in the repository.
