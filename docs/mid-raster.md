# mid-raster

## Overview

Integer-exact CPU coverage rasterizer for Mid Engine, the first slice of A2 of `docs/mid-ui-roadmap.md`. It
draws rectangles, rounded rectangles, thick lines and filled paths (lines, quadratic and cubic curves) into a
premultiplied `RGBA8` surface, through an axis-aligned clip stack, blending in sRGB or in linear light.
Anti-aliasing is exact area coverage computed in 24.8 fixed point, so the same input gives the same bytes on
every target. It follows `docs/mid-ui-contracts.md` (sections 1 and 2.5). It depends on `mid-math` only, has no
`unsafe` code, and the crate name is provisional (D7 of the roadmap leaves crate names open).

What this slice is, against the A2 text of the roadmap:

- **Built:** the path coverage rasterizer with both fill rules; a closed-form rectangle; rounded rectangles and
  thick lines (as paths through the same rasterizer, which gives exact area on their flattened outlines instead
  of a separate closed form); an axis-aligned clip stack; blending into `RGBA8` with the sRGB and the linear
  option; scalar code; the `tiny-skia` oracle in dev-dependencies; byte equality of golden scenes on x86_64
  and wasm32.
- **Not built yet:** a closed-form rounded rectangle and thick line as separate analytic functions; round caps,
  joins and dashes; gradients, images, shadows; text (A4 feeds glyph outlines to the path rasterizer); a
  translucent destination (A12); SIMD; scratch memory that outlives a canvas; a smaller footprint for shapes much
  larger than the surface. The backend that reads a `PaintItem` list is `mid-paint-cpu` (A3).

## Decisions

- **Signed-area cells, not supersampling.** Each line segment adds signed area to a grid of cells, and the
  running sum along a row is the winding area at a pixel. It is exact for axis-aligned rectangles and conserves
  every segment's contribution exactly, so nothing leaks whatever the rounding does. It is weakest where
  contours cross inside one pixel, where a sum cannot tell which part of the pixel is inside (section
  `cover.rs`).
- **All pixel work is integer.** A coordinate enters as `f32`, becomes 24.8 fixed point once (`round(v * 256)`,
  ties away from zero, held inside 2^20 pixels, non-finite means "draw nothing"), and nothing after that is
  floating point. Before that conversion only add, subtract, multiply, divide and square root are used, which
  IEEE 754 defines the same on every target.
- **One rounding function.** The blend uses `Color32::div255_round` and the `_rounded` helpers of `mid-math`, so
  there is one reference for the division by 255 in the workspace.
- **Coverage scales alpha, then the over.** `a' = div255(a * k)`, then the over of the contract onto an opaque
  destination (`docs/mid-ui-contracts.md`, section 1.2).
- **Clips snap to pixels.** A clip edge goes to the nearest pixel edge, ties up, so a clip never makes partial
  coverage. A clip with a non-finite value is an empty clip, which keeps pushes and pops paired.
- **The blend space is a canvas setting,** sRGB by default and linear light on request (the maintainer's answer
  to question 1 of B1).
- **Memory and time.** The cells are still one dense grid, `(width + 1) * height` `i32` for the region a shape
  touches inside the clip, so memory is bounded by the clip and not by the shape. Since 2026-11-30 the grid lives
  in a `Scratch` that a canvas keeps from one shape to the next, each row records the cells a segment reached,
  and only those stretches are resolved and cleared. A long thin shape therefore costs its touched cells in time,
  not its bounding box. The grid is not given back before the canvas drops, and a canvas is made per render today,
  so each render pays one allocation for the largest region it draws.

## Modules

### `lib.rs`

**What it does:** crate docs, the module list, flat re-exports (`Canvas`, `Stats`, `ClipStack`, `IRect`,
`FillRule`, `Mask`, `Path`, `BlendSpace`, `Surface`, `SurfaceMut`) and one doctest.

### `fixed.rs`

**What it does:** the 24.8 fixed-point helpers: `from_f32`, `floor_div`, `div_round`, and the constants `SHIFT`,
`ONE` and `LIMIT`.

**Decisions:**
- `from_f32` is `round(v * 256)` with `f32::round` (ties away from zero), saturating at `LIMIT = 2^28`
  (2^20 pixels), so every product the rasterizer forms stays inside an `i64`. NaN and infinities give `None`.
- `div_round` is round-half-up for a positive divisor, `floor((2a + b) / 2b)`, and `floor_div` is Euclidean
  division, so negative coordinates round the same way as positive ones.
- Since 2026-12-01 `div_round` divides in 32 bits when the numerator and the denominator both fit an `i32`, which
  nearly all do (a row's height times a coordinate difference), and in 64 bits otherwise. The result is the same
  quotient. The reason is the phone: a 32-bit ARM core has no 64-bit divide, so each one is a library call, and the
  rasterizer does one per pixel row and cell a segment crosses (about 130,000 per frame of the editor's 12 cube scene
  and 470,000 at 37,000 lines, counted [run]). On x86_64 it is one instruction either way, so the gain there is small
  and the gain on the phone is an expectation, not a measurement.

**Tests:** `tests/coverage.rs` (ties, saturation, non-finite, the helpers); `tests/fast_paths.rs` holds the 32-bit path to the
64-bit formula on 400,000 random pairs and on numerators and denominators on each side of 2^31, ties and negatives
included.

### `clip.rs`

**What it does:** `IRect` (half-open integer pixel rectangle) and `ClipStack`. The bottom entry is the surface
and is never popped. `push` intersects with the clip below and snaps the edges; `pop` reports whether anything
was open; `close_all` closes what is left and says how many.

**Tests:** `tests/canvas.rs` (nesting, snapping with ties up, a clip off the surface, a non-finite clip, the
bottom entry).

### `pixel.rs`

**What it does:** `SurfaceMut` (a borrowed buffer with an explicit stride, validated at construction), `Surface`
(an owned, tightly packed buffer), `BlendSpace` and `over(dst, src, space)`. `SurfaceMut::fill_span` writes one
color over part of a row with no blending, and `clear` uses it. `SurfaceMut::span_mut` (2026-12-01) lends the bytes
of a span of one row, so the canvas can blend a whole run in place instead of reading and writing every pixel through
an index with its bounds checks (`pixel` and `set` were not inlined in the release build [run: callgrind]).

**Decisions:**
- The stride is never assumed to be `width * 4`. `SurfaceMut::new` returns `None` when the stride is below a
  row or the slice is too short; the last row needs no padding.
- Pixels are stored in the order R, G, B, A. The window surface is opaque in practice, so a destination counts
  as opaque and the color channels of `over` ignore its alpha, as `Color32::blend_over_rounded` does.

**Tests:** `tests/blend.rs`.

### `linear.rs`

**What it does:** the linear-light option of `docs/mid-ui-contracts.md`, section 1.3: `decode`, `encode`,
`over_channel` and `over`. Both colors are decoded to 16-bit linear light, mixed as
`(L(s) * a + L(d) * (255 - a) + 127) / 255` and encoded back by a binary search over 255 thresholds (nearest
level in the linear domain, ties to the lower). Alpha accumulates as `a + div255(dst.a * (255 - a))`.

**Decisions:**
- Opaque destinations only, as in the contract; translucent layers wait for A12.
- A source with alpha 255 or 0 returns early, so the endpoints are exact.

**Tests:** `tests/blend.rs` (known points, `E(L(v)) = v`, equality with a brute-force nearest search over all
65,536 inputs, 188 against 128 for half white over black, monotonicity, endpoints).

### `tables.rs`

**What it does:** generated constants `DECODE` (256 `u16`), `THRESHOLDS` (255 `u16`) and the FNV-1a checksum of
each. `tools/gen_linear_tables.py` writes the file in exact decimal arithmetic (the `decimal` module, no
floating point) and asserts that the decode table is strictly increasing and that encoding round-trips; its
header records the SHA-256 of both tables.

**Decisions:**
- The SHA-256 values in the header are the ones pinned in `docs/mid-ui-contracts.md`, section 1.3, and the
  generator reproduced them: `fdb7af3c01815a2118db8e50aac3c2304205ccc3f381f8976c588642c1aa60b6` for the decode
  table and `c094f907c4217d7ab90eb3ad0cc86caf2a04077855a5cce354562b3d7acce9c3` for the thresholds [run].
- The Rust side checks the FNV-1a of each table in a test, so a hand edit is caught without a hash dependency.

**Tests:** `tests/blend.rs`.

### `path.rs`

**What it does:** `Path` (move, line, quad, cubic, close; `f32` points) and `flatten`, which converts to fixed
point and cuts curves into line segments with integer arithmetic only.

**Decisions:**
- A curve is cut into `n` equal parameter steps. `n` is the smallest value in `1..=128` for which the
  deviation bound `|p0 - 2 p1 + p2| / (4 n^2)` (quadratic) or `3 m / (4 n^2)` with `m` the larger second
  difference (cubic) is within `FLATNESS`, 16 units or 1/16 pixel. The L1 norm stands in for the length, which
  is never smaller than the true one, so the bound holds. Points are evaluated exactly from the control points
  and rounded once.
- The chords lie inside the arcs, so a flattened curve is slightly smaller than the true one. On a rounded
  rectangle of side 20 and radius 6 the raster has 368.13 square pixels of coverage against 369.10 for the true
  shape, under one square pixel.
- Every contour closes implicitly, at a `move_to`, at a `close` and at the end. A segment with no current point
  starts a contour at its end point. A path with a non-finite coordinate flattens to `None`, so it draws
  nothing instead of part of itself.

**Tests:** `tests/coverage.rs` (deviation against the true curve in `f64`, exact end points, the step cap,
implicit closing, non-finite input).

### `cover.rs`

**What it does:** `rasterize_runs(segments, region, rule, scratch, emit)` reports the covered pixels as runs of one
nonzero coverage, in row order; `rasterize(segments, region, rule)` returns the same coverage as a dense `Mask` of
8-bit values; `Scratch` is the memory the first one reuses; `bounds` gives the pixels a segment list touches;
`FillRule` is `NonZero` or `EvenOdd`. The canvas uses the runs. The mask stays for tests and for callers that want
a buffer.

**How it works:** each segment is cut at the rows of the region, and within a row at the cell boundaries. Each
piece adds `d * (256 - f)` to the cell it lies in and `d * f` to the next, where `d` is its height and `f` the
mean x inside the cell, so the pair always sums to `d * 256`. The running sum of a row, in 1/65536 pixel, is the
winding area: non-zero clamps its magnitude to one pixel, even-odd folds it modulo two. Coverage is
`(area * 255 + 32768) >> 16`, which maps a full pixel to 255.

**The sparse resolve (2026-11-30):** each row keeps the leftmost and the rightmost cell any piece touched. Left of
that stretch the sum is zero, so nothing is read there. Inside it the running sum is walked cell by cell and cells
with equal coverage are joined into one run. Right of it the sum does not change, so if the last coverage is
nonzero the final run reaches the region's right edge. That happens for a shape cut by the right edge of the
region, whose part beyond it is dropped; a shape that closes inside the region ends with coverage zero and emits
nothing there. After a row is resolved its touched stretch is set back to zero, which is why the grid can be
reused without clearing it whole. A canvas blends each run with one precomputed source, the same step the
rectangle spans use.

**Decisions:**
- Positions inside a segment come from one rounding formula applied to the original end points (`x_at`,
  `y_at`), and every piece is the difference of two such values, so the pieces add up to the segment exactly.
- A region is just a window. The part of a segment left of it counts as a vertical edge at its left side, the
  part right of it is dropped, and rows above and below are not visited, so the pixels inside are the same
  whatever region is asked for. A test rasterizes 200 random curved polygons twice, in full and in a window, and
  compares every pixel.
- Cells accumulate with wrapping adds. Intermediate cells can leave the `i32` range while the running sum stays
  inside it, and modular arithmetic gives the right sum anyway.
- The dense accumulator of the first slice is kept verbatim in `tests/sparse.rs` as the reference. The sparse
  path has to give its bytes, not bytes within a tolerance.
- A `Scratch` has a dirty flag set while a call runs. If the callback unwinds, the next call finds the flag set
  and clears the whole grid before use, so a caught panic (the C API catches them) cannot leave stale cells that
  show up as coverage in a later shape.
- A guard at the top of `add` skips a segment wholly above or below the region. It is redundant (the row range
  is empty then) and is kept as a cheap early exit; one mutant that removes it survives for that reason.

**Known limit:** where contours cross inside one pixel, or a self-intersecting contour overlaps itself there, the
sum is approximate. The oracle numbers below show it: the worst differences are at the crossings of a star and of
random self-crossing polygons.

**Tests:** `tests/coverage.rs` (26 tests: exact rectangles by closed form against the path rasterizer on 300
random rectangles, areas, both fill rules, opposite windings, the window property, flattening, shapes) and
`tests/oracle.rs`; `tests/sparse.rs` (9 tests: 1,500 random paths with lines, quadratics and cubics against
random regions, down to one pixel wide, inside, straddling and missing the shape, under both fill rules, equal to
the dense reference byte for byte and checked for ordered, disjoint, nonzero runs inside the region; a shape cut by
the right edge; a shape left of the region; empty regions; a used scratch against a fresh one over 400 shapes; a
scratch after a callback that panicked; a 1,500 pixel diagonal that must emit a number of runs in proportion to
its length and not to its 2.25 million pixel box; the canvas against a pixel-at-a-time blend of the dense mask in
both blend spaces with clips and translucent colors; and one canvas reusing its scratch over five shapes against a
fresh canvas for each).

### `shapes.rs`

**What it does:** `rounded_rect` and `line` as paths, `line_segments`, `KAPPA`, and the closed-form rectangle:
`rect_coverage` (one pixel), `rect_bounds` and `rect_mask`.

**Decisions:**
- A rounded rectangle is four lines and four cubic quarter circles with the control offset `KAPPA * r`. The
  radius is held between zero and half of the shorter side; a radius that is not finite counts as zero.
- A line is a rectangle with butt caps, centered on the segment. The normal needs one `sqrt` and two divisions,
  which IEEE defines exactly. A line with no length, no width or a non-finite value is `None`.
- `line_segments` (2026-12-01) gives the edges `line` flattens to without building the path or its vector: the same
  four points, the same fixed-point conversion, the same order, and the closing edge left out when it is a point. It
  is `None` exactly when `line` is `None` or the path would not flatten. A line was one `Path`, one `Vec` of
  commands and one `Vec` of segments before it reached the rasterizer; building and flattening was 20 percent of the
  line time in the 5,000 cube scene [run].
- The closed-form rectangle is the exact overlap area of the rectangle with the pixel, mapped with the same
  rounding as the rasterizer, so the two agree on every pixel (tested on random rectangles).

**Tests:** `tests/coverage.rs`, `tests/oracle.rs`; `tests/fast_paths.rs` holds `line_segments` to
`line(..).flatten()` on 60,000 random lines (short, long, axis-aligned, a hair wide) and on 16 awkward ones (no
length, no width, every argument NaN, infinite, beyond the fixed-point limit, a length that overflows).

### `canvas.rs`

**What it does:** `Canvas` ties a surface, a clip stack and a blend space together: `fill_rect`,
`fill_rounded_rect`, `stroke_line`, `fill_path`, `draw_mask`, `push_clip`, `pop_clip`, `finish`, and `Stats`, which counts
what had to be ignored or repaired (pops with nothing open, clips closed at the end, shapes that drew nothing)
as `docs/mid-ui-contracts.md` section 2.5 asks.

**Decisions:**
- A rectangle takes the closed-form path. Since the A3 work a row of it is two short edges and one span: the
  pixels whose whole width the rectangle covers have the same coverage, so the span is written in one go
  (`SurfaceMut::fill_span`) when the color is opaque and blended with one precomputed source when it is not.
  The output is identical to asking `rect_coverage` for every pixel, which the 69 tests and the golden hashes
  confirm, and a full-screen clear or fill is about twice as fast. Every other shape is rasterized for the part of
  its bounds that lies inside the clip into runs, with a scratch the canvas keeps, and each run is blended in
  one step by the same function that writes the rectangle spans (the output is the pixel-at-a-time blend of the
  mask, which `tests/sparse.rs` checks in both blend spaces).
- **Three exact speed-ups (2026-12-01).** `stroke_line` takes the edges from `line_segments` and goes to
  `fill_segments`, the part of `fill_path` after flattening. A run that is not opaque is blended in place over
  `span_mut`, four bytes at a time, with the same `over` per pixel as before. `div_round` divides in 32 bits when it
  can (see `fixed.rs`). Each gives the bytes it gave: the 115 older tests, golden hashes in both blend spaces included,
  pass unchanged, and `tests/fast_paths.rs` compares each with what it replaced. Measured on this sandbox at the
  phone's screen size, old and new build alternating 8 times, minimum of each: 12 cubes 6.27 to 5.83 ms (1.08x),
  1,000 cubes 13.24 to 11.92 (1.11x), 37,000 lines 21.80 to 18.67 (1.17x) [run]. Counted by callgrind, the render takes
  10, 21 and 22 percent fewer instructions in those three [run].
- **`draw_mask` (2026-12-05, A4).** A stored coverage `Mask` is blended in one color with the mask's pixel `(x, y)`
  landing on the canvas pixel `(x + dx, y + dy)`, inside the clip in force. It exists for the glyph cache of
  `mid-paint-cpu`: a mask is made once from a path and blended wherever the glyph is drawn. The blend of each pixel
  is the one `fill_path` ends in, so a mask blended at a whole-pixel offset gives the bytes that filling the same path
  at that offset gives (a translation by whole pixels is exact on the 24.8 grid). Offsets are added in 64 bits, so
  any `dx` and `dy`, `i32::MIN` and `i32::MAX` included, is safe and draws nothing where nothing is visible. A mask
  whose data is shorter than its region is refused and counted in `Stats::skipped_shapes`; an empty mask and a
  transparent color draw nothing and are not errors. It blends pixel by pixel; runs of equal coverage are not
  grouped, because speed is parked (2026-12-03).
- Random garbage (3,000 shapes and clips built from random `f32` bit patterns, including NaN, infinities and
  huge values) neither panics nor hangs; that is tested.

**Tests:** `tests/canvas.rs` (19 tests); `tests/mask_blit.rs` (9 tests: a mask blended at five offsets, in linear light, under four clips and off every edge equals `fill_path` of the same path byte for byte; the pixels checked by hand against `over` at coverage 255, 128, 0 and 64 in both blend spaces; transparent color, empty mask, short data, offsets at the ends of the integer range, a region away from the origin); `tests/fast_paths.rs` paints 40 sessions of 120 random lines through `stroke_line`
and through `fill_path` of the line, clips and translucent colors in both blend spaces, and compares bytes and
skipped-shape counts; and `tests/golden.rs` with `tests/golden/scenes.rs`: a scene of rectangles,
a rounded rectangle, a thick line, a star under even-odd, a ring, nested clips and translucent colors, drawn in
both blend spaces, plus 300 random curved paths under both fill rules, each hashed with FNV-1a 64 and compared
with a pinned value. `tools/wasm-hash` builds the same file into a wasm32 module and `check.mjs` compares the
hashes it computes with the pinned ones.

## Not built yet

See the list in the overview. The sparse accumulator is built (2026-11-30). What it did to the editor's scenes is in
`docs/mid-paint-cpu.md`: lines were 93 to 98 percent of the render time in five of the seven scenes [run], the 3D
scenes are 1.7 to 5.6 times faster with identical output [run], and the 2D scene is 13 percent slower, 0.62 to
0.70 ms [run]. Still open:
the tolerance against `tiny-skia` is a measurement on a fixed set, not a bound; a scratch that outlives the canvas
would save the allocation each render makes. The phone was measured on 2026-12-01 and is slow (`docs/mid-paint-cpu.md`,
section "On the phone"). Two ways to make the rasterizer much faster are not built, and the reasons are there: a
render in bands or tiles across the phone's cores, which gives the same bytes (a tiled render matched the whole one
byte for byte on every scene tried [run]) but cannot be timed on this one-core sandbox, and a rasterizer for thin
lines that does not build a polygon, which would change coverage values and so the pinned hashes.

## Verification status

Sandbox only, rustc 1.97.1:

- **92 tests pass:** 15 blend, 19 canvas, 26 coverage, 5 fast paths, 9 mask blit, 9 sparse, 3 golden, 5 oracle, 1 doctest [run]. The 69
  older ones, golden hashes included, passed unchanged on the sparse accumulator, and the 78 of them on the three
  speed-ups of 2026-12-01.
- **Mutants on the speed-ups:** 7, all caught: the closing-edge test inverted, an edge reversed, `stroke_line` dropping
  its fourth edge, the division truncating instead of flooring, the denominator cast to `i32` without the range check,
  the blend writing a wrong channel, and a span one pixel too long.
- **Mutants on `draw_mask`:** 12 hand-made breakages (the x offset sign, the y offset dropped, the short-data test off by
  one, each of the four clip edges removed, the row stride using the height, a row off by one, the skip not counted, the
  width taken from a sum) and 11 are caught. The twelfth loosens the test for an empty region from `<=` to `<`; a region
  of zero width then reaches the clip test, which returns, so the output cannot differ and the mutant is equivalent [run].
- **The oracle, `tiny-skia` 0.11.4,** on a 32 by 32 surface, white on transparent, anti-aliasing on, the same
  control points. The table is the largest and the mean difference over the pixels either side touches, on the
  0 to 255 scale, and the ceiling the test holds:

  | Shape | Max | Mean | Ceiling max, mean |
  |---|---|---|---|
  | rectangle, integer edges | 0 | 0.00 | 0, 0 |
  | rectangle, fractional edges | 26 | 8.30 | 32, 10 |
  | rectangle, thin (0.9 of a row) | 26 | 25.52 | 32, 28 |
  | rounded rectangle | 26 | 2.58 | 32, 3.5 |
  | circle (radius 11.5) | 22 | 1.36 | 28, 2 |
  | circle (radius 3) | 24 | 4.51 | 30, 5.5 |
  | ring, non-zero and even-odd | 17 | 2.09 | 24, 3 |
  | triangle | 20 | 1.45 | 26, 2 |
  | quadratic petal | 30 | 2.11 | 36, 3 |
  | star, non-zero | 35 | 2.85 | 44, 3.5 |
  | star, even-odd | 83 | 4.96 | 96, 6 |
  | line 1 px diagonal | 12 | 5.01 | 16, 6 |
  | line 3 px shallow | 19 | 3.96 | 24, 5 |
  | line 2 px steep | 20 | 4.99 | 26, 6 |
  | 40 random polygons, both rules | 147 | 4.43 (mean of means) | 160, 5.5 |

  `tiny-skia` is a port of Skia and quantizes coverage by supersampling, four rows to a pixel, so a pixel that
  is 0.9 covered can come back as 0.8, a difference of 26; the thin rectangle shows it on every pixel. This
  rasterizer computes the exact area, so on those pixels the difference is `tiny-skia`'s, not an error here. The
  large values are at crossings of contours (the star, the random polygons), where the signed-area sum is the
  weaker method.
- **Mutants:** 25 hand-made mutants, 24 caught by a failing test and 1 equivalent (the redundant guard in
  `cover.rs`, see above). They cover truncating instead of rounding, both fill-rule folds, the cell split, the
  mean x, the winding left of a region, the right-edge clamp, bounds rounding, flatness, cubic point rounding,
  closing of contours (two mutants, one of which survived until the test for a `move_to` closing the contour
  before it was added), snapping ties in the clip, clip intersection, `from_f32` flooring, rectangle rounding,
  the circle constant, the line half width, the clip size, pop counting, the encode tie rule, the linear
  rounding offset and the surface length check.
- **Mutants on the sparse code:** 16 more, 15 caught and 1 survived. They cover the row extents (min and max
  swapped, one cell short on either side), sweeping into the extra column, the last run not reaching the edge, runs
  that break only upward, the grid not cleared, the dirty cells not cleared, a grid one column too small, a row
  index shifted, a run start shifted, untouched rows not skipped, the canvas dropping the last pixel of a run, the
  mask writer off by one and the tail dropped. The survivor changes the even-odd modulus in the unchanged
  `coverage` from 131072 to 131073: it moves a sum by one 65,536th of a pixel and only where the winding is two or
  more, which no input in the suite turns into a different 8-bit value. Treated as near-equivalent, not covered.
- **clippy** with `--all-targets --no-deps`: no diagnostics in `mid-raster`.
- **wasm32:** `cargo check -p mid-raster --target wasm32-unknown-unknown` passes. A wasm32 module built from
  `tools/wasm-hash` and run in node (V8) computes the same three hashes as the x86_64 test: the golden scene in
  sRGB (`0x2a105a8f37715748`) and in linear light (`0xcbc2246818347507`), and the 300 random curved paths under
  both fill rules (`0xf856c062fb265d6f`) [run]. That is integer exactness between x86_64 and wasm32, on this
  scene and this path set.
- **32-bit ARM, on the phone (2026-12-02):** the backend's own scene, drawn through this crate, gave the pinned hash
  `0xa4f2d86c3ef10871` on the Samsung Galaxy A13 [phone]. That is the scene's 11 items only: the golden scenes, the
  random paths and the tests have not run on ARM.
- **Not run:** the tests on aarch64 or 32-bit ARM, rustc 1.75, rustfmt, real CI. The hashes above were taken again
  after the sparse change and are the same [run]. Speed on the phone is in `docs/mid-paint-cpu.md`.

## CI and Workflows

`.github/workflows/mid-raster-test.yml` (`workflow_dispatch` only, like the others) runs clippy, the tests and
the wasm32 check, and a third job builds `tools/wasm-hash` for `wasm32-unknown-unknown` and runs
`node crates/mid-raster/tools/wasm-hash/check.mjs` on it. It has not run on CI yet.

## Fixes and Problems

### The test runner for wasm32-wasip1 does not work in the sandbox

`cargo test --target wasm32-wasip1` failed to link here. The first failure was the linker call itself (the
distribution's `rust-lld` rejects the `-flavor wasm` arguments rustc passes); with a small wrapper that drops
them, the link failed again on `pthread_join` and `pthread_detach`, which the distribution's `std` for that
target needs from a wasi libc that is not installed. The cross-target check therefore uses a
`wasm32-unknown-unknown` module and node, which needs neither.

### A flattened curve is a little smaller than the true one

Found while testing a rounded rectangle: 368.13 against 369.10 square pixels. It follows from the chord
tolerance of 1/16 pixel and is documented under `path.rs`; a finer `FLATNESS` costs more segments.
