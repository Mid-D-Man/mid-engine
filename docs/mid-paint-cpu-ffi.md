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

- **A stateless call.** There is no handle and no lifetime to manage: the host passes the list, a glyph pool and a
  pixel buffer with its length and stride, a clear color and flags, and optionally room for slots and a report.
  The buffer length is a parameter so the call can check it; a C API that could not would have to trust the host.
- **Return codes say what was wrong:** `MID_CPU_OK`, `MID_CPU_BAD_ARGUMENT`, `MID_CPU_BAD_SURFACE`,
  `MID_CPU_PANIC`. Every call runs inside `catch_unwind`, so a panic never unwinds into C.
- **Flags, not modes:** `MID_CPU_FLAG_LINEAR` selects the linear-light blend of the contract and
  `MID_CPU_FLAG_NO_CLEAR` draws over the buffer's content.
- **`mid_cpu_alloc` and `mid_cpu_free`** let a host with no allocator of its own, JavaScript filling a wasm
  module's memory, make room for the list and the pixels.
- **A self-test scene in the C API.** `mid_cpu_selftest_items` fills a list of 11 items that covers every kind, an
  unknown kind, a clip, a translucent rounded rectangle, a line and a custom slot. Its 64 by 48 render has a
  pinned hash, so a host can check the whole path, header to pixels, with one call.
- **The interface version** is `MID_CPU_ABI_VERSION`, 1; it changes when a function or a struct does.

## Modules

### `lib.rs`

**What it does:** `mid_cpu_render`, `mid_cpu_abi_version`, `mid_cpu_alloc`, `mid_cpu_free`,
`mid_cpu_selftest_items`, the report and slot structs, the return codes and flags, and `selftest_items`. The C
declarations are in `include/mid_paint_cpu.h`.

**Decisions:**
- Arguments are checked before any slice is made: a null pointer with a nonzero count, a count whose byte size
  overflows or exceeds `isize::MAX`, and a buffer length above `isize::MAX` are `MID_CPU_BAD_ARGUMENT`; a buffer
  that does not fit width, height and stride is `MID_CPU_BAD_SURFACE`. A zero-sized surface needs no buffer.
- Custom rectangles go to the caller's `slots` up to `slot_cap`, and `report.slot_count` is the full number, so a
  host can see it was given too little room.
- Every `unsafe` block has a `SAFETY` comment naming what the caller promised.

**Tests:** `tests/ffi.rs` (15 tests: version, clear and draw, no-clear, linear, a stride with padding, slots and
truncation, skipped counts, null report and slots, an empty list with null pointers, a zero-sized surface, bad
arguments, buffers that do not fit, alloc and free, the self-test list, the self-test render and its hash).
`tools/check.mjs` drives the wasm build the way a browser host would: it makes room with `mid_cpu_alloc`, fills
the self-test list, renders, wraps the pixels as a `Uint8ClampedArray` over the module's memory (what
`new ImageData(pixels, w, h)` takes) and compares the hash with the native one.

The panic path (`MID_CPU_PANIC`) has no test: nothing in the render can be made to panic from the outside, so
the `catch_unwind` is a guard that has not been exercised.


## Not built yet

A handle-based interface for a host that wants to keep state between frames; nothing needs it yet. The panic path
has no test (below).

## Verification status

Sandbox only, rustc 1.97.1: 15 tests pass in this crate; `cargo check -p mid-paint-cpu-ffi --target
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

Not run: the browser, the panic path.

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
