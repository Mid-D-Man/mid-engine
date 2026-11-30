# mid-paint-cpu

## Overview

The CPU backend for the paint list, the first slice of A3 of `docs/mid-ui-roadmap.md`. It reads the flat list of
shapes the editor produces and draws it into an `RGBA8` framebuffer with `mid-raster`. Two crates:

- **`mid-paint-cpu`** is safe code only. It holds the paint list vocabulary (`PaintItem`, `GlyphPos`,
  `PaintView`) and `render`, which draws a list onto a `mid_raster::Canvas` and returns a `Report` of what it
  did and what it left out.
- **`mid-paint-cpu-ffi`** (`docs/mid-paint-cpu-ffi.md`) is the C ABI over it, kept apart so the core stays free of
  `unsafe`, the way `mid-editor-ffi` is kept apart from `mid-editor`. One call draws a whole list into a pixel buffer the host
  owns. Built for `wasm32-unknown-unknown` the same functions are the wasm export.

Both crate names are provisional (D7 of the roadmap leaves names open).

What this slice is, against the A3 text of the roadmap:

- **Built:** the backend; the C ABI with a header (`crates/mid-paint-cpu-ffi/include/mid_paint_cpu.h`); a wasm
  build of the C ABI that a JavaScript host drives, which hands back the pixels as the array an `ImageData`
  takes; golden hashes of the editor's real scenes; a timing example for the 1,000 and 5,000 cube scenes; the
  contract's rules for kinds 5 and 6, unknown kinds and bad lists.
- **Not built yet:** text, because the text crate does not exist (A4), so every image here is drawn without
  text; glyph runs (kind 5 is skipped and counted); the browser step of putting the pixels into an
  `ImageData` (the node check stops at the typed array); wiring the backend into the editor's hosts; a run on
  the phone, which is the number the roadmap asks for.

## Decisions

- **Two crates, as the editor does.** The unsafe part is as small as it can be and is the only part that touches
  raw pointers. The core is a plain function from a list and a canvas to a report.
- **The backend owns a copy of `PaintItem`.** It does not depend on `mid-editor`, which would bring in the ECS.
  The layout is fixed by the contract, and a test compares the two types' size, alignment and every field
  offset, and the kind numbers, with `mid-editor`'s (a dev-dependency used only for that and for the scenes).
- **Unknown kinds are skipped and counted, never an error.** A newer producer can talk to an older backend
  (`docs/mid-ui-contracts.md`, section 2.4). Text and glyph items are skipped and counted separately. Custom
  items are reported as slots with the clip in force and draw nothing.
- **A stateless C call.** There is no handle and no lifetime to manage: the host passes the list, a glyph pool
  and a pixel buffer with its length and stride, a clear color and flags, and optionally room for slots and a
  report. Return codes say what was wrong (`MID_CPU_BAD_ARGUMENT`, `MID_CPU_BAD_SURFACE`) and every call runs
  inside `catch_unwind`, so a panic comes back as `MID_CPU_PANIC` and never unwinds into C. The buffer length is
  a parameter so the call can check it; a C API that could not would have to trust the host.
- **Flags, not modes.** `MID_CPU_FLAG_LINEAR` selects the linear-light blend of the contract and
  `MID_CPU_FLAG_NO_CLEAR` draws over the buffer's content.
- **`mid_cpu_alloc` and `mid_cpu_free`** let a host with no allocator of its own, JavaScript filling a wasm
  module's memory, make room for the list and the pixels.
- **A self-test scene in the C API.** `mid_cpu_selftest_items` fills a list of 11 items that covers every kind,
  an unknown kind, a clip, a translucent rounded rectangle, a line and a custom slot. Its 64 by 48 render has a
  pinned hash, so a host can check the whole path, header to pixels, with one call.

## Modules

### `lib.rs`

**What it does:** crate docs, the module list, re-exports, one doctest.

### `paint.rs`

**What it does:** `PaintItem` (`repr(C)`, nine 4-byte fields, 36 bytes), `GlyphPos` (12 bytes), `PaintView`
(the items and the glyph pool), and the `KIND_*` constants: rect 0, push clip 1, pop clip 2, line 3, text 4,
glyphs 5, custom 6.

**Decisions:**
- Kinds 0 to 4 are the editor's; 5 and 6 are the contract's (`docs/mid-ui-contracts.md`, section 2.4).
- Colors are `0xRRGGBBAA`, unpacked with `Color32::from_u32_rgba`.

**Tests:** `tests/layout.rs` (4 tests: size, alignment and offsets against `mid-editor`'s type, kind numbers,
glyph position size).

### `render.rs`

**What it does:** `render(canvas, view) -> Report`. A rectangle draws through `fill_rounded_rect` (radius zero
is the plain rectangle), a line through `stroke_line`, clips through the canvas's clip stack. Text and glyph
items, unknown kinds and slots are counted. At the end the canvas closes any clip still open and counts them.

`Report` holds `drawn`, `skipped_text`, `skipped_glyphs`, `skipped_unknown`, the `slots` (id, rectangle and
clip) and the canvas's own `Stats` (pops with nothing open, clips closed at the end, shapes that drew nothing).

**Tests:** `tests/render.rs` (12 tests: each kind, the color unpacking, rounding, clips, skipped items, slots with
their clip, unknown kinds, bad lists, an empty list, the blend space, 5,000 items of random bit patterns) and
`tests/golden.rs` with `tests/golden/scenes.rs`.

**The golden scenes.** `scenes.rs` builds seven editor scenes at 411 by 891 pixels, the editor's default screen,
with the editor's own taps and frames: the default scene, play mode after 30 frames, a selected cube with the
inspector open, the 2D view, and 200, 1,000 and 5,000 cubes through the Console buttons. Each is rendered,
hashed with FNV-1a 64 and compared with a pinned value. The images contain no text.

### The C ABI

The C ABI, its header, its tests and the node check are in `docs/mid-paint-cpu-ffi.md`.

## Not built yet

See the list in the overview. Also open: the phone, and what is left of the 3D scenes' time after the sparse
accumulator (blending, below).

## Verification status

Sandbox only, rustc 1.97.1:

- **Tests:** `mid-paint-cpu` 22 (5 golden, 4 layout, 12 render, 1 doctest), `mid-paint-cpu-ffi` 15, and `mid-raster`'s 69 still pass: 106 together. clippy with
  `--all-targets --no-deps` reports nothing in the three crates. `cargo check` for `wasm32-unknown-unknown`
  passes for both new crates.
- **Mutants:** 18 hand-made, all caught: the render arms (width and height swapped, a push that pops, text
  counted as drawn, a slot without its clip, unknown counted as text, open clips not closed, alpha forced
  opaque), the C ABI (the no-clear flag inverted, the linear flag ignored, one slot too few written, the slot
  count capped by the room, a huge buffer length accepted, memory not zeroed, a wrong error code), and the
  new fast path in `mid-raster` (a span a pixel early, a pixel late, nearly opaque written without blending,
  three bytes per pixel).
- **The C ABI under wasm32, in node (V8):** `tools/check.mjs` renders the self-test scene and gets
  `0xa4f2d86c3ef10871`, the native hash, with the report `drawn 7, text 1, glyphs 1, unknown 1, slots 1`.
- **The editor scenes under wasm32:** a module built from `tools/wasm-hash` runs the editor, its taps and the
  backend in wasm. The 2D scene is byte-identical to the native one (`0xa0463f0dda6708da`). The six 3D scenes
  are not, and that is not the backend. Measured by dumping each scene's paint list from the wasm module and
  from the native build:

  | Scene | Items | Items with a different float | Largest difference | Pixels differing when the wasm list is drawn natively | Largest channel difference |
  |---|---|---|---|---|---|
  | default | 220 | 182 | 0.000977 px | 64 of 366,201 | 1 |
  | play | 220 | 182 | 0.000977 px | 52 | 1 |
  | selected | 232 | 182 | 0.000977 px | 64 | 1 |
  | 2D | 120 | 0 | 0 | 0 | 0 |
  | 200 cubes | 1,165 | 1,097 | 0.000977 px | 128 | 1 |
  | 1,000 cubes | 3,169 | 3,081 | 0.000977 px | 269 | 2 |
  | 5,000 cubes | 11,677 | 11,443 | 0.000977 px | 247 | 2 |

  Kinds, colors, counts and text fields are identical in all of them. The coordinates of the 3D items differ by
  at most 1/1024 pixel, a few units in the last place of a number in the hundreds, because the editor projects
  its cubes with `mid-math` float code (trigonometry and a perspective divide) that does not round the same way
  on x86_64 and on wasm32. That moves a few hundred pixels by one or two levels. The rasterizer is exact for a
  given list, which the 2D scene, the self-test scene and `mid-raster`'s hashes show.
  So the golden rule is split. A scene whose list is the same everywhere (`EXACT` in `scenes.rs`, the 2D scene)
  must hash exactly on every target. The 3D scenes must hash exactly where the hashes were taken, x86_64 Linux,
  and elsewhere must have a signature (the count of bright pixels and the sum of each color channel) within
  tolerance of the pinned one: half a percent for the count, 100 parts per million for the sums, against a
  measured difference of about 5 parts per million. The wasm check applies the same rule.
- **Speed,** `cargo run --release -p mid-paint-cpu --example time_scenes`, this sandbox (one core of an Intel Xeon
  at 2.3 GHz), 30 renders of each scene into one 411 by 891 surface, including clearing it, in milliseconds
  (the editor's own frame time is not included):

  | Scene | Items | Min | Median | Max |
  |---|---|---|---|---|
  | default | 220 | 5.29 | 5.66 | 8.68 |
  | play | 220 | 5.33 | 6.54 | 8.77 |
  | selected | 232 | 5.52 | 5.56 | 7.48 |
  | 2D | 120 | 0.45 | 0.47 | 0.51 |
  | 200 cubes | 1,165 | 6.35 | 6.40 | 6.76 |
  | 1,000 cubes | 3,169 | 7.23 | 7.36 | 7.58 |
  | 5,000 cubes | 11,677 | 9.91 | 9.98 | 10.73 |

  The first version took 11.26 ms for the default scene and 16.33 ms for 5,000 cubes; filling the interior of a
  rectangle in spans (`mid-raster`, `canvas.rs` and `pixel.rs`) halved the first and cut the second by 39
  percent with identical output, which the pinned hashes confirm. The table is from a faster sandbox session than
  the one below and is the state before the sparse accumulator. This sandbox is not the phone: the number the roadmap wants, the
  same scenes through the Console on the Galaxy A13 against the raylib host's 8.9 frames per second at 5,000
  cubes, has not been taken.
- **Where the 3D time went, and the sparse accumulator (2026-11-30).** Timing only the lines of each scene (clip
  items kept) against the whole scene, on the dense accumulator: lines took 7.4 of 7.5 ms in the default scene,
  7.3 of 7.5 in play, 7.3 of 7.8 in selected, 8.6 of 9.0 in 200 cubes and 13.7 of 14.0 in 5,000 cubes, while
  all rectangles and rounded rectangles together took under 0.7 ms [run]; the 1,000 cube profile was too noisy to
  give a share. The default scene has 186 lines of 182 pixels on average and a summed bounding box of 9.4 million
  pixels, which is the dense cost the diagnosis expected. The change in `mid-raster` (`cover.rs`, `canvas.rs`,
  `docs/mid-raster.md`) records the cells each row touched and resolves only those. Same machine, old and new
  build run alternately 12 times, minimum of each, in milliseconds:

  | Scene | Dense | Sparse | Ratio |
  |---|---|---|---|
  | default | 7.49 | 1.55 | 4.8x |
  | play | 7.45 | 1.32 | 5.6x |
  | selected | 7.75 | 1.41 | 5.5x |
  | 2D | 0.62 | 0.70 | 0.89x |
  | 200 cubes | 8.85 | 2.54 | 3.5x |
  | 1,000 cubes | 10.19 | 4.05 | 2.5x |
  | 5,000 cubes | 13.86 | 8.23 | 1.7x |

  This machine runs the dense build slower than the table above, so only the ratios compare. The output is
  identical: the pinned golden hashes pass on x86_64 and under wasm32, the C ABI self-test hash is unchanged
  (`0xa4f2d86c3ef10871`), and the dense accumulator survives in `mid-raster`'s tests as a byte-for-byte reference.
  Two costs remain. The 2D scene got 13 percent slower (0.06 ms): its 74 grid lines are one pixel wide and 470
  rows tall, one cell per row, and the row bookkeeping costs about 2 ns a row that the dense walk did not pay.
  Merging the two extent arrays into one gained 3 percent on the 3D scenes. Forcing `fill_span` to inline, and
  clearing short stretches with plain stores, were each tried and changed nothing beyond noise, so both were left
  out. In the 5,000 cube scene building and flattening the paths is about 1.4 ms of the 8 ms, so most of what is
  left is the blend of each partly covered pixel (a read, `over` and a write), which the SIMD item addresses.
  This is a sandbox number, not the phone's.
- **Not run:** the phone, 32-bit ARM, rustc 1.75, rustfmt, real CI, the browser (`ImageData` itself).

## CI and Workflows

`.github/workflows/mid-paint-cpu-test.yml` (`workflow_dispatch` only) runs clippy, the tests of the three crates and
the timing example in one job, and in a second builds the C ABI and `tools/wasm-hash` for `wasm32-unknown-unknown`
and runs both node checks. It has not run on CI yet.

## Fixes and Problems

### The editor's 3D scenes are not bit-identical across targets

Found by running the editor inside the wasm module (see the table above). It is a property of the editor's
projection code and `mid-math`'s float functions, not of the backend, and it is the reason the goldens of the 3D
scenes are exact only on the reference platform. A fix would be in `mid-math` or the editor: trigonometry from
one implementation on every target, and operations in the same order. Not attempted here.

### The wasm editor module needs a clock from its host

The module built from `tools/wasm-hash` imports `env.mid_time_now_ms` (the editor's `mid-time` reads the clock
through the host on wasm). The node check supplies a constant, which is enough because the clock only feeds a
timing label that this backend does not draw.
