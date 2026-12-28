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
  contract's rules for kinds 5 and 6, unknown kinds and bad lists. Since 2026-12-05 (the second slice of A4): glyph
  masks made from `mid-text` outlines through `mid-raster`, a byte-bounded cache of them, glyph runs (kind 5) drawn
  from the cache, and a lowering pass from text items to glyph items, all in the new module `text.rs`.
  Since 2026-12-06 the C ABI carries it (`docs/mid-paint-cpu-ffi.md`, interface version 2): a text handle with fonts and
  the cache, and `mid_cpu_render_text`.
- **Not built yet:** the Android host using that call (it still draws its own text over the CPU texture); the editor emitting glyph items and
  measuring with `mid-text`; text in any image of this document (the golden scenes of the editor still have none); the
  browser step of putting the pixels into an `ImageData` (the node check stops at the typed array); a run of the
  glyph path on the phone, and its speed, which is parked by the owner (2026-12-03).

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

- **Glyphs are drawn from masks, and a mask is made for a quarter pixel of x and a whole row of y (2026-12-05).** A
  mask depends on the font, the glyph, the size and which quarter pixel the pen falls on; the whole-pixel part of the
  position is applied when the mask is blended, so one mask serves every place the glyph is drawn at that size. x
  snaps to the nearest quarter (halfway goes right) and the baseline snaps to the nearest row (halfway goes down the
  screen). The advances stay unrounded in the measure and in the glyph positions, so a line's width is not changed
  by drawing; only where each glyph's ink lands is. The choice is provisional (the owner has not been asked) and a
  hinting step (H1) would replace the y snap. Quarter steps are the common default of software rasterizers: they cost
  four masks a glyph at most, and the error of a quarter step is at most an eighth of a pixel [reasoned].
- **The cache is bounded and emptied whole.** 4 MiB by default; a mask is charged its bytes plus 64; when the next one
  does not fit the cache is cleared and the mask kept; a mask over an eighth of the budget is used once and not kept.
  It cannot change a picture, only the time a picture takes, and a test draws the same scene with a 2 KiB cache and
  with the default one. A smarter policy replaces `with_mask` without touching a caller.
- **A text item is `extra` pixels tall, and its origin is the top of that height (changed 2026-12-06).** A text item
  (kind 4) has its top left corner at `(a, b)` and is `extra` pixels tall from the top of the font's ascent to the bottom
  of its descent (`hhea`): the meaning a font size has in raylib (stb_truetype's `ScaleForPixelHeight`) and Dear ImGui,
  and the one the editor's layout was made around, as its paint list documents ("`extra` pixels tall"). The em size is
  `em_for_height`: the height times units per em over ascent minus descent, so for DejaVu Sans (1,901, minus 483, over
  2,048) 16 pixels tall is an em of 13.75. Lowering puts the first baseline at `b` plus the ascent at that em, and a
  hard break puts the next line one line height below. A glyph item (kind 5) keeps an em size in `extra`, as
  `TextStyle::size` does. The first version of this module read a text item's size as an em and drew text 1.16 times
  too large against raylib's; the first run of the real host showed it [run].
- **Lowering lives here, not in the editor.** The contract says a lowering pass is a pure function from list to list. It
  needs the paint vocabulary (which this crate owns a copy of) and the fonts, and `mid-text` cannot depend on the
  editor's list, so the function sits beside the backend that reads its output. Provisional: a different home is a move
  of one function.
- **A glyph item that cannot be read is skipped and counted, an entry that cannot be drawn is left out and counted.**
  Skipped (`skipped_glyphs`): no fonts were given, the font index is not an integer in range or not in the set, the
  size is not finite and positive, the origin is not finite, the range lies outside the pool. Left out
  (`left_out_glyphs`): a position that is not finite or lies beyond 100,000 pixels, and a glyph whose mask would pass 4
  million pixels or whose em size passes 65,536. A glyph with no outline (a space) is drawn as nothing and counted in
  `glyphs`.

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

`render_with_text(canvas, view, &mut TextContext)` is the same walk with glyph items (kind 5) drawn from the context's
fonts and cache; `render` is it with no context, which skips and counts them as before. A drawn glyph item adds one
to `drawn`.

`Report` holds `drawn`, `skipped_text`, `skipped_glyphs`, `glyphs` and `left_out_glyphs` (since 2026-12-05),
`skipped_unknown`, the `slots` (id, rectangle and clip) and the canvas's own `Stats` (pops with nothing open, clips
closed at the end, shapes that drew nothing).

**Tests:** `tests/render.rs` (12 tests: each kind, the color unpacking, rounding, clips, skipped items, slots with
their clip, unknown kinds, bad lists, an empty list, the blend space, 5,000 items of random bit patterns) and
`tests/golden.rs` with `tests/golden/scenes.rs`.

**The golden scenes.** `scenes.rs` builds seven editor scenes at 411 by 891 pixels, the editor's default screen,
with the editor's own taps and frames: the default scene, play mode after 30 frames, a selected cube with the
inspector open, the 2D view, and 200, 1,000 and 5,000 cubes through the Console buttons. Each is rendered,
hashed with FNV-1a 64 and compared with a pinned value. The images contain no text.

`examples/time_phone.rs` is the same timing at the phone's screen size, 1080 by 2338 (see "On the phone"). It prints, for 12,
1,000 and 5,000 cubes, the best time of the whole list and of its parts.

### `text.rs`

**What it does:** everything between a font and glyph pixels, over `mid-text` and `mid-raster`.
`snap(x, y)` puts a pen position on the grid of masks. `glyph_mask(font, glyph, size, step)` builds the outline into a
`mid-raster` path (y flipped, shifted by the quarter step), flattens it and rasterizes it with the non-zero rule into
a `Mask` whose region is relative to the pen origin on the baseline. `GlyphCache` holds masks by font, glyph, size and
step within a byte budget and counts hits, misses, clears and masks used once (`CacheStats`). `TextContext` owns the
`Fonts` and a cache, and draws one glyph item. `replace_fonts(fonts)` (2026-12-19) swaps the whole set and empties the cache, for a host that loads
a fonts file (`docs/mid-paint-cpu-ffi.md`, `mdix.rs`); `tests/replace_fonts.rs`, 3 tests: a mask made for the old font under an id is not found for the
new font under the same id (the cache clear removed, the test fails), the counters and the budget stay, and the new set's fallback lists come with it. `lower_text(items, pool, fonts, font, glyph_base)` turns text items
into glyph items with their glyph entries.

**Decisions:** as in the list above. Beyond those:
- **`em_for_height(font, height)`** converts a text item's height to the em size glyph items carry; the C measure uses the
  same function, so layout and drawing cannot disagree on a size. 7 hand-made mutants of it and of the measure were caught.
- **A text over several fonts is several glyph items (2026-12-07).** `lower_text` lays a text out over the fallback chain of
  its font (`mid_text::layout_in`) and emits one glyph item for each run of neighbors drawn from the same font: the same
  origin, the same color and em, the font index of the run in `c`, and the entries of each run carrying their positions
  from that origin, so the runs stand side by side on the baseline and the pen is one sum across them. A text from one font
  is one item as before. This needs no change to the paint list or the backend: a glyph item always had one font. The report
  counts each run as an item drawn. The line box and baseline are the text font's alone (`docs/mid-text.md`, `layout.rs`).
  Tests: one item per run on one origin with `c` of 0, 1, 0 and contiguous ranges; all-fallback and all-main texts as one
  item; the glyph base carried through two text items; a text over two fonts drawn equal to the mask of each glyph from its
  own font's outline; and 800 random strings over DejaVu and a kanji font whose last glyph ends exactly at the measure's
  width, bit for bit. 9 hand-made mutants of the run splitting and of the setters were caught.
- **Glyph positions are sums in the measure's order.** The pen starts at 0 on each line and adds each glyph's advance
  (the kerned `advance_px` the shaper stores) left to right in `f32`, the sum `mid-text` takes for a line's width, so
  the last glyph's position plus its own advance is `Fonts::line_width` of the text bit for bit (contract rule 6; tested
  on 1,500 strings in six sizes).
- **The glyph item carries the font as an integer in `c`,** as the contract says, and the lowering takes one font for
  the whole list (text items have no font field; `c` of a text item is unused). A list that needs several fonts needs
  a text item with a font, which is a contract change not made here.
- **Styled spans are lowered by `lower_spans` (2026-12-10).** `lower_spans(x, y, spans, fonts, max_width, glyph_base)` lays
  `mid_text::Span`s out (`docs/mid-text.md`, `rich.rs`) and returns the same `Lowered` as `lower_text`, in paint order: a
  rectangle behind each stretch of a span that has a `highlight` (the line's box, as wide as the span's glyphs on that line),
  then the glyph items, then the underline and strike rectangles. A glyph item is one run of neighbors from one span and one
  font: the span's color and em size, the origin `x` and the first baseline, and entries carrying the pen position along their
  own line and the distance of that line's baseline below the first. So a span that wraps stays one item, runs of different
  sizes share a baseline, and the pen runs on through the spans of a line as one sum. No change to the paint list, the
  backend or the C ABI: the output is rectangles and glyph items that already exist. A span whose em is not finite and
  positive is left out and counted, a non-finite origin or a missing font drops every span.
- **`lower_spans_in` places spans in a box (2026-12-18).** `lower_spans_in(x, y, width, height, align, spans, fonts, glyph_base)` wraps the
  spans in `width` and stands them in the box as `align` says: each line moves right by `align.h` of the width that line leaves unused (a line
  that fills or overflows the width does not move, and never moves left), and the lines together move down by `align.v` of the height they
  leave unused (taller than the box starts at the top). An infinite or NaN width or height leaves nothing to share out on that axis.
  Highlights, glyphs, underlines and strikes move with their line. `lower_spans` is `lower_spans_in` with an unlimited height and
  `Align::START`, so every earlier result is unchanged. Centering a line uses the width of its glyphs without the spaces at a soft break.
- **Underline and strike geometry is provisional.** A decoration is a rectangle in the span's color, a sixteenth of an em
  thick and at least a pixel, the underline's top a tenth of an em below the baseline and the strike's middle three tenths of
  an em above it. The font's own underline position and thickness (the `post` table) are not read. Decorations are drawn
  after the glyphs and a highlight before them; no link rectangles yet.
- **No unsafe code, no new dependency beyond `mid-text`.** The crate stays free of `unsafe`.

**Tests:** `tests/spans.rs`, 20 tests (the last eight are for alignment: START equal to the plain lowering, a line moving by its share of
the unused width at 0, .25, .5 and 1, each wrapped line aligned on its own, a line that does not fit not moving left, the text moving down
by its share of the height with several lines as one block, highlights and decorations moving with their line, fractions clamped and NaN as
zero, an unlimited width, and a centered letter drawn to pixels) on fonts written for the test (an ascent of 800 and a line of 1100 at 1000 to the em),
positions worked out by hand: one span against `lower_text` over DejaVu (items and entries equal, on four texts); two colors
and sizes sharing the baseline and the pen; a fallback font splitting a span into runs; a highlight behind its span only;
underline and strike numbers (an em of 20 gives 1.25 thick, the underline 2 below the baseline and the strike 6.625 above);
the one pixel minimum; a wrapped span as one item with a highlight and an underline on each line; the glyph base; nothing to
draw; bad origins, a missing font and bad sizes counted; a span of zero-advance glyphs making no rectangle; and the list
rendered: red, green over a blue highlight and an underline, checked pixel by pixel where they were worked out [run].

`tests/text.rs`, 35 tests. Snapping by hand: halves, negative positions, the limits, non-finite input. The
mask: it lies above the baseline and a space has none; four quarter steps move the ink a quarter pixel each (on a 120
px stem, within 0.03) and keep its amount (within 1 percent); unusable and oversize inputs give none. Drawing: a run
equals the mask blended at five hand-snapped positions in five sizes; glyph offsets add to the origin before snapping;
a run agrees with filling the outline as a path to within two levels (the allowance is for the float shift of that
route, see `tests/mask_blit.rs` in `mid-raster` for the exact one); ink sits on the baseline and nowhere below it;
glyph items obey clips and paint order. The cache: a second draw makes no mask and gives the same bytes; size, step,
glyph and font each make a different mask (checked warm against cold, with a font whose glyph 2 differs from DejaVu's);
a 2 KiB cache stays inside its budget and gives the same picture; a mask too big to keep is used once. Bad input: 14
kinds of unreadable item are skipped and counted, bad entries in a good run are left out and counted, an oversize glyph
is left out, no fonts means skipped, and 400 lists of random bit patterns do not panic. Lowering: kinds pass through
in order, a text item is as tall as its size from the top of the ascent to the bottom of the descent (the em it comes to checked on seven heights against DejaVu's numbers by hand), the first baseline is the top plus the ascent, kerning is in the positions, hard breaks, the glyph base,
bad text dropped and counted, a font other than the first, the measure agreement, lowered then drawn equals drawn by
hand, and a pinned hash (`0x8a00c6cb0efa4c91`) of a 200 by 80 scene of lowered text over a rounded panel, looked at
and found to be kerned, baseline-aligned text [run].

### The C ABI

The C ABI, its header, its tests and the node check are in `docs/mid-paint-cpu-ffi.md`.

## Not built yet

See the list in the overview. Spans: the C ABI for spans (the lowering is Rust only), link rectangles, the font's own underline
metrics, and drawing spans through the host or the playground. For text: the host leaving its own text draw on the CPU path (the C ABI is built, since 2026-12-06),
the editor on `mid-text`'s measure, the probe on the phone. A cache that keeps the most used masks instead of clearing, one lowering per frame cached by text, and a
rasterizer for masks that skips the path (all speed, parked). The phone was measured on 2026-12-01 and the backend is 3 to 3.5 times slower there than
raylib's own drawing; what to do about that is open (section "On the phone"). The speed-ups that give the same bytes
are in; the ones that do not are not built.

## Verification status

Sandbox only, rustc 1.97.1:

- **Since 2026-12-18 (alignment):** the eight new tests pass, clippy clean [run]. Mutants of the alignment code were NOT run in this slice
  (the maintainer asked for speed); the lists are prepared (14 for `lower_spans_in`).
- **Since 2026-12-10 (styled spans):** `lower_spans` has 12 tests in `tests/spans.rs`, all pass, clippy clean [run]. 37 hand-made
  mutants of it (the origin and size checks and the counts, the base baseline, the pen, the segments, each term of the
  highlight and of an entry's position, the run splitting by span and by font, each field of an item, the decoration skip,
  thickness and offsets) gave 34 caught on the first run; the three that survived were one gap, closed by the zero-advance
  test (a rectangle of no width), and two equivalent mutants, the glyph `x_offset` and `y_offset` terms, which the shaper
  always sets to zero today (they are kept for mark positioning) [run].

- **Since 2026-12-05 (text, A4 second slice):** `mid-paint-cpu` has 35 more tests in `tests/text.rs` (31 before the font chain and 4 for it) and `mid-raster` 9
  more in `tests/mask_blit.rs`; with them 57 in `mid-paint-cpu` and 92 in `mid-raster`, and `mid-paint-cpu-ffi`'s 15
  unchanged, all pass on x86_64 with rustc 1.97.1 [run]. 37 hand-made mutants of `text.rs` and `render.rs` (the
  snapping, the mask's flip and shift and limits, the cache's budget and each part of its key, each term of a glyph's
  position, the font index checks, the lowering's baseline, pen, line offset, glyph base and counts, the report
  counters) gave 34 caught on the first run; the three that survived were one equivalent (a NaN already fails the
  `abs` comparison, so the explicit finite test is redundant) and two test gaps, an oversize glyph inside a run and
  lowering with a font other than the first, which got tests and are now caught. clippy with `--all-targets --no-deps`
  reports nothing in either crate; `cargo check` for `wasm32-unknown-unknown` passes. Not run: the new tests on
  wasm32, 32-bit ARM or the phone (the pinned hash of the text scene is therefore an x86_64 hash, to be compared on
  the others; the wasm32 build has since drawn it to the same hash, 2026-12-06, see `docs/mid-paint-cpu-ffi.md`); rustc 1.75;
  real CI; the speed of any of it.
- **Tests before that:** `mid-paint-cpu` 22 (5 golden, 4 layout, 12 render, 1 doctest), `mid-paint-cpu-ffi` 15, and `mid-raster`'s 69 still pass: 106 together. clippy with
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
  backend in wasm. The 2D scene was byte-identical to the native one for the editor's earlier look (`0xa0463f0dda6708da`); the look of 2026-12-20 changed every scene, the native pins were re-set, and again on 2026-12-24 for the editor's scrolling list and number boxes (and on 2026-12-25 for the hierarchy's marks and add button: the 2D one then `0x94407f22bd49532b`, and on 2026-12-28 for the axis gizmo it became `0x0457528f856f61ea`, identical under wasm32 in node). The six 3D scenes
  are not, and that is not the backend. Measured by dumping each scene's paint list from the wasm module and
  from the native build:

  | Scene | Items | Items with a different float | Largest difference | Pixels differing when the wasm list is drawn natively | Largest channel difference |
  |---|---|---|---|---|---|
  | default | 220 | 182 | 0.000977 px | 64 of 366,201 | 1 |
  | play | 220 | 182 | 0.000977 px | 52 | 1 |
  | selected | 234 | 182 | 0.000977 px | 64 | 1 |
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
  must hash exactly on every target. The 3D scenes must have a signature (the count of bright pixels and the
  sum of each color channel) within tolerance of the pinned one, on every platform, x86_64 Linux included:
  half a percent for the count, 100 parts per million for the sums, against a measured difference of about 5
  parts per million. Their pinned hashes stay in `HASHES` as a reference only. (Until 2026-12-10 the 3D scenes
  were also held to their hash on x86_64 Linux. A CI run on rustc 1.100.1, with the hashes taken on 1.97, failed
  the "default" scene's hash there, so that part of the rule was dropped, by the owner's decision.) The wasm check applies the same rule.
- **Speed,** `cargo run --release -p mid-paint-cpu --example time_scenes`, this sandbox (one core of an Intel Xeon
  at 2.3 GHz), 30 renders of each scene into one 411 by 891 surface, including clearing it, in milliseconds
  (the editor's own frame time is not included):

  | Scene | Items | Min | Median | Max |
  |---|---|---|---|---|
  | default | 220 | 5.29 | 5.66 | 8.68 |
  | play | 220 | 5.33 | 6.54 | 8.77 |
  | selected | 234 | 5.52 | 5.56 | 7.48 |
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
- **Not run:** 32-bit ARM beyond the screenshots of the next section, rustc 1.75, rustfmt, real CI, the browser
  (`ImageData` itself).

## On the phone (2026-12-01)

**What was measured.** The Editor Android APK of the 2026-12-01 delivery ran on the owner's phone (a 32-bit ARM
Samsung Galaxy A13, the editor reports a 1080 by 2338 screen and unit 2.63) and five screenshots of its Console came
back [phone]. The host prints one timing line per four seconds, newest first. Steady windows:

| Scene | raylib's own drawing | The CPU backend |
|---|---|---|
| 12 cubes, 233 items | 16.7 ms, 59.8 fps (the 60 fps cap) | render 49.1 ms (worst 66.4), upload 4.5, text 2.8: 17.0 fps |
| 1,000 cubes, about 12,000 items | 22.4 ms, 44.7 fps | no window finished |
| 5,000 cubes, about 59,700 items | 112 to 120 ms, 8.4 to 8.9 fps; the editor's own core 7.3 to 7.5 ms | render 400.8 ms (worst 406.5), upload 9.9, text 5.2: 2.3 fps |

The first CPU window after the switch at 12 cubes read 60.4 ms with a worst frame of 449.4 ms, which is start-up.
Three-finger switching worked on this phone (the log shows three switches). **Not seen in them:** the line of the
backend's own scene at start-up (it is on none of the screenshots; the console shows newest first, so it is the oldest
line and may sit below the navigation bar), and the backend's picture, since no screenshot was taken while the CPU path was showing. So whether
the 32-bit ARM build draws the pinned bytes, and what the picture looks like, were still open after the first run;
the second run closed both (below).

**Reading of the numbers.** The backend works on the phone and is slower than the GPU path by about 3 times at 12
cubes and 3.5 times at 5,000 [phone]. Its frame at 12 cubes is 49 ms before the text and upload: a plain editor screen
is not interactive on this path. The GPU path is also slow at 5,000 cubes, and for a different reason: it spends 1.9
microseconds a shape on the host's own drawing calls, with the core's 7.5 ms a small part [phone].

**Reproducing the frame here.** `cargo run --release -p mid-paint-cpu --example time_phone` drives the editor at
1080 by 2338 with the same taps and a two-finger pinch. At 12 cubes the list is 228 items against the phone's 233 and
at 1,000 cubes 12,013 against 12,089, so those two scenes are the phone's [run]. The pinch cannot zoom out far enough
for 5,000 cubes to reach the phone's 59,700 items and stops near 37,000, so that scene is smaller than the phone's.
Before the speed-ups this sandbox (one x86_64 core) rendered the 12 cube frame in 6.3 ms against the phone's 49.1: the
phone is about 7.7 times slower on the same list [run, phone]. At 5,000 cubes 37,000 items took 20.4 ms here, which
scales by item count to about 33 ms for 59,700 and puts the phone near 12 times slower [reasoned: linear in items].
A factor of 8 to 12 is what a small in-order 32-bit core costs against a PC core, so the numbers do not say that
32-bit ARM has a cliff of its own; they say the work per frame is large.

**Where the time goes** (x86_64, one core, minimum of 15, clean build). The line path is 70 to 98 percent of the frame
in these scenes: 12 cubes 4.6 of 6.4 ms, 1,000 cubes 11.4 of 13.1, 5,000 cubes 19.2 of 20.4, while all the
rectangles together are about 1 to 1.5 ms. Split inside the lines (unclipped, so a little more than in the frame):

| Scene | Build and flatten | Accumulate and resolve | Blend |
|---|---|---|---|
| 12 cubes (186 long grid lines) | 0 % | 21 % | 79 % |
| 1,000 cubes (11,970 lines) | 14 % | 56 % | 29 % |
| 5,000 cubes (37,170 lines) | 22 % | 51 % | 26 % |

That is the reason for the three speed-ups of 2026-12-01 in `docs/mid-raster.md`: one segment list per line without a
path, a blend in place over a row slice, and a 32-bit division. Together they are 1.08 to 1.17 times faster here with
identical bytes and 10 to 22 percent fewer instructions [run], and the phone should gain more from the division than
this machine does [reasoned]. That is a gain worth having and it is far from the 3.5 times that parity with the GPU
path needs.

**What was tried and not built.**
- **A tiled render.** Items binned into tiles of 512 down to 32 pixels, each tile rendered under a clip, give
  byte-identical output on every scene [run], which confirms that coverage does not depend on the region. They are no
  faster: 1.0x at 1,000 and 5,000 cubes, 0.76 to 1.0x with small tiles, and 1.5x at 12 cubes with tiles of 256 or 512,
  where the long lines make a cache difference. The guess that the 10 MB framebuffer's cache misses dominate is not
  supported on this machine; the phone's caches are smaller, and that cannot be tested from here.
- **Threads.** The phone has eight cores and the frame splits into bands of rows with no shared state. A prototype
  that shifted each band's items up in `f32` was not byte-identical (the shift can move a value by one fixed-point unit
  in rare cases), and shifting after the fixed-point conversion needs an origin in the canvas, which does not exist
  yet. This sandbox has one core, so no speed-up of threads can be measured here; it is the one change with a large
  expected gain and no evidence yet. It also needs threads in the backend, which the wasm build does not have.
- **A rasterizer for thin lines** that walks the line and does not build a polygon would remove most of the 70 percent
  that is building, accumulating and resolving. Its coverage would not be the polygon's, so it changes the pinned
  hashes and the oracle comparison, which is a decision about the output and not only about speed.

**A profile that was wrong.** A first run counted operations with atomic counters inside `div_round`, the span and the
run callback. Atomics cost about 20 cycles each, so every timing taken with them in was inflated by about 30 percent,
including a claim that blending cost 80 ns a run. The counts were valid and the timings were not; all the timings above
were retaken on a build without them, and the counters were removed.

### The second run (v0.1.4, 2026-12-02)

Four screenshots of the build with the three speed-ups and the split line came back [phone].

**Closed by it.** The Console shows `cpu selftest: hash ok (a4f2d86c3ef10871)`: the 32-bit ARM build of the backend
drew the 11-item self-test scene (rectangles, a rounded rectangle, lines, a path under even-odd, clips, translucent
colors) to the pinned bytes, the same as x86_64 and wasm32 [phone]. A screenshot taken while the CPU path was showing
has the same scene as one from the raylib path, with anti-aliased lines where raylib's are hard [phone]: the picture is
right.

**The views were different.** The camera was zoomed in, so the lists are 2,873 items for 1,000 cubes and 9,773 for
5,000 (and 3,377 at another moment) against 12,000 and 59,700 in the first run. The numbers do not compare with the
first run's, and no window at the 12 cube default view was taken, which is the one comparison that would separate the
speed-ups' effect on the phone (49.1 ms before). That effect is not known.

| View | Items | raylib's drawing | The CPU backend | CPU over raylib |
|---|---|---|---|---|
| 12 cubes | 232 | 16.9 ms, 59.1 fps (the cap) | not in these screenshots | |
| 1,000 cubes, zoomed in | 2,873 | 17.3 ms, 57.7 fps (the cap) | 100.9 ms (worst 104.9), 8.6 fps; upload 4.5, text 2.8 | at least 5.8 |
| 5,000 cubes, zoomed in | 9,773 | 19.4 and 24.7 ms (51.6 and 40.4 fps) | 132.6 ms (worst 206.2), 6.9 fps; upload 4.5, text 3.1 | 5.4 to 6.8 |

The backend also read 122.4 ms (worst 169.7) at 3,377 items, with no raylib window at that view.

**The phone's own split** at the 1,000 cube view: `clear 3.4 rect 12.2 rrect 10.6 line 89.8` ms, each with the clear and
the clips [phone]. Without the clear: plain rectangles 8.8, rounded rectangles 7.2, lines 86.4, which is 86 percent of
the 101 ms frame. Everything that is not a line is about 19 ms with the clear, and the text and the upload add 7.3, so a
screen with no 3D lines would take about 27 ms, 37 fps, redrawn in full every frame [reasoned from the parts].

**Why the gap is wider than in the first run.** raylib's drawing costs per item, about 1.9 microseconds each, and the
backend costs per pixel of line: the 1,000 cube view has 2,802 lines and 799,000 pixels of line in all, about 108 ns a
pixel of line on the phone [run, phone]. The first run's views were 60,000 tiny lines, these are a few thousand long
ones, which is what a person editing sees. So the backend is 3 times slower than raylib at 12 cubes, 3.5 times in the
zoomed-out extreme and 5 to 7 times in the zoomed-in views.

**The sandbox predicts the phone.** Both views were reproduced by item count in `time_phone` (2,845 against 2,873 and
9,769 against 9,773 items). Minimum of five runs, the speed-ups in on both sides, phone over sandbox at 1,000 cubes
zoomed in: whole frame 9.6 times, clear 8.3, plain rectangles 9.1, rounded rectangles 9.5, lines 10.1; the whole frame at
5,000 cubes 8.9 [run, phone]. Every part is 8 to 10 times slower and none stands out. **A reading I made first and
withdraw:** that lines are disproportionately slow on 32-bit ARM. It came from one sandbox sample that was off by almost
2 times; this sandbox's timings move by about 25 percent between runs, so a ratio needs the minimum of several. The
phone costs about 9 times this sandbox's time for the same list, single-threaded, and the sandbox can be used to
predict it.

**What that says** [reasoned]. A frame in 16.7 ms on the phone is about 1.9 ms here, and the 1,000 cube zoomed-in view
takes 10.5 ms here, so it needs about 5.5 times less work single-threaded. Threads over the phone's eight cores (two
fast, six slow) might give 3 to 4 times and a thin-line rasterizer perhaps 2 times on the line part, and the lines need
both; neither is built or measured. The part that is not lines needs much less: 27 ms with text and upload is near the
budget, and not redrawing what did not change would remove most of it for a screen that holds still.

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
