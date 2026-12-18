# mid-text

## Overview

Own text stack for Mid Engine, tier T1, the first slice of A4 of `docs/mid-ui-roadmap.md`. It reads a TrueType font,
turns Latin text into glyphs with pair kerning, breaks it into lines, draws glyph outlines into any path sink, and
answers the four questions of the text measure of `docs/mid-ui-contracts.md` (section 3.4) over the same advances a
renderer will draw with. It follows Decisions 15 and 16 of the roadmap: an own stack, Latin first, types that carry
glyph ids, clusters, a script and a direction from the start, and oracle crates in tests only. It has no
dependencies at all (D7 says "depending on `mid-math` only", and the crate needs nothing from it), no `unsafe`
code, and the crate name is provisional (D7 leaves names open).

What this slice is, against the A4 text of the roadmap:

- **Built:** a font reader for `head`, `hhea`, `maxp`, `hmtx`, `loca`, `glyf` (simple glyphs and composites),
  `cmap` (formats 4 and 12) and `kern` (format 0); outlines as lines and quadratic curves into a sink; the text
  types of the contract; T1 shaping (one glyph per character, kerning); greedy line breaking at spaces with hard
  breaks; the four-method measure; and the oracles in tests: Skrifa for the character map, advances, metrics and
  outlines, fontdue and zeno for coverage, fontdue for kerning.
- **Added 2026-12-07:** font fallback. A font set holds a fallback list for each font and a general list; a text in
  one font is shaped over the chain, every glyph says which font it is in (`ShapedGlyph::font`), and the layout and
  the measure follow; and `defs.rs` holds font definitions by id (a path or an embedded raw block, fallbacks by name,
  bold and italic partners) and a library that loads them, reporting what cannot load. Both are still without a
  dependency.
- **Not built yet:** the editor's use of this measure, hinting (A10 and D5), ligatures, GPOS kerning, marks,
  right-to-left, Indic and CJK shaping, UAX 14 line breaking and system fonts. See "Not built yet". Since 2026-12-09 the
  reader from a `.mdix` `fonts::` list to definitions is the crate `mid-text-mdix` (`docs/mid-text-mdix.md`).

## Decisions

- **Zero dependencies.** The reader, the shaper and the layout are written here; Skrifa, fontdue, zeno and
  `mid-raster` are dev-dependencies only (Decision 15), so no oracle is in a core build.
- **TrueType outlines only.** An `OTTO` font (CFF) is refused with `FontError::Unsupported`; the bundled DejaVu Sans is
  TrueType. A collection yields its first font.
- **One advance function.** `advance_px` is the only place an advance is decided, and the measure, the layout and
  the shaper all use it (contract rule 6). A glyph's advance plus the kerning of its pair are added as integers in font
  units and scaled once, so the result does not depend on the target. A line's width is the sum of its advances
  accumulated left to right, in `f32`, and a test holds `line_width` equal to that sum bit for bit.
- **Kerning cannot narrow a line.** A kern value may take away at most the next glyph's own advance, and an advance is
  never negative. Without that, "AB" could be narrower than "A" for a wide A, a narrow B and a large kern, which the
  contract forbids. No pair of DejaVu Sans reaches the limit [run], so the clamp is exercised only by a font written for
  the test.
- **Control characters are not drawn and have no advance.** That includes the tab, which tier T1 does not expand,
  and the carriage return. U+000A is a hard break. Every other character without a glyph draws glyph 0 and keeps its
  advance, as the contract says.
- **A line break is a space.** Only U+0020 is a break opportunity; U+00A0 is not. Hyphens, zero-width spaces and the
  rest of UAX 14 are tier T2.
- **Greedy first fit, words whole.** A line takes words while they fit (a word that fits exactly stays); the spaces
  between words stay on the line, the spaces at a soft break are dropped, the spaces at the start of a hard line
  stay, and the spaces at the end of the text stay and are drawn. A word wider than the width stands alone and
  overflows. An empty text is one line, and a text that ends in U+000A has an empty last line.
- **A width below the widest word is the widest word, and a NaN width is no limit.** The clamp lives in `layout` so
  that the measure and the renderer break identically. Without it, a narrower box could wrap short words differently
  from the minimum, which the contract's rule 3 does not allow.
- **Vertical metrics come from `hhea`.** The ascent is the distance from the top of a line to its baseline; a
  line is ascent minus descent plus line gap, added in font units and scaled once; the first baseline is the ascent.
  The `OS/2` typographic metrics and the `USE_TYPO_METRICS` flag are not read.
- **A style for a font that is not in the set is measured by a stated estimate:** half an em a character and 1.2 em a
  line. It is the answer to a mistake and not a width to rely on.
- **Hinting is off.** `Hinting` has one value. Outlines and advances are unrounded and scaled.

## Modules

### `lib.rs`

**What it does:** the crate root: the module list, the re-exports and the crate documentation. `examples/probe.rs`
is the Latin glyph probe (below) and points here.

**Tests:** none of its own; `cargo run --release -p mid-text --example probe` runs the probe.

### `types.rs`

**What it does:** the types of section 3.2 of the contract: `FontId`, `GlyphId`, `Script`, `Direction`, `Hinting`,
`TextStyle`, `Run`, `ShapedGlyph` and `ShapedRun`. Clusters are byte offsets into the UTF-8 text, a run has a script
and a direction and a bidirectional level, and a glyph has an advance and an offset on both axes, so ligatures,
marks and right-to-left slot in behind the same types. Tier T1 only ever makes Latin, left-to-right runs.

**Tests:** used by every test file.

### `reader.rs`

**What it does:** big-endian reads from a byte slice that return `None` outside the slice and never panic.

**Tests:** through `robust.rs`.

### `font.rs`

**What it does:** `Font::parse` reads the table directory and the tables above into a `Font` that owns the file's bytes;
`glyph_id` and `map` for the character map, `advance_units` and `lsb_units` for `hmtx`, `kern_units` for the pair
kerning, and the vertical metrics. Every read is bounds-checked, so a damaged or hostile file is an error or a missing
answer and never a panic.

**Decisions:**
- The character map is the best Unicode subtable the reader can use: format 12 on platform 3 encoding 10 or platform
  0, then format 4. A glyph id past the font's glyph count maps to nothing.
- `kern` is read from the first horizontal, format 0, not cross-stream, not minimum subtable of the version 0 table,
  which is the table DejaVu carries (one subtable, 2,727 pairs [run]). Apple's version 1 table, other formats and
  further subtables are not read, and GPOS kerning is not read (tier T2).
- A glyph past the end of the font has the advance of glyph 0, and a glyph past `numberOfHMetrics` has the last
  advance, as the format says.

**Tests:** `tests/oracle_skrifa.rs` compares with Skrifa on the same file: units per em, glyph count, ascent, descent
and line gap; the character map for every code point from 0 to 0x10FFFF (1,114,112 lookups, more than 5,000 of them
mapped); and the advance of every one of the 6,253 glyphs. `tests/synthetic.rs` builds fonts with the writer in
`tests/synth/mod.rs` and checks the three character map forms (format 4 by delta and through a glyph array, and
format 12), short and long `loca`, kerning, and files that are damaged or foreign. `tests/robust.rs` flips, zeroes and
replaces bytes in the tables the reader uses (1,500 rounds, from 1 to 12 bytes each; more than 300 still parsed and
more than 50 were refused), cuts the font at 700 lengths, and puts random bytes behind a real directory, and asks every
survivor everything the crate asks, under `catch_unwind`: no panic.

### `glyf.rs`

**What it does:** `Font::outline` draws a glyph into an `OutlineSink` in font units, y up: simple glyphs (contour ends,
flags with repeats, short and long coordinate deltas) and composites (offsets, a uniform scale, separate x and y
scales or a two by two matrix, nesting). Points are `f32` and exact: an integer, a halfway point implied between two
off-curve points, or a component's point moved by its transform.

**Decisions:**
- **Contour order is FreeType's, and the path is closed by `close()` alone.** A contour starts at its first point if that
  is on the curve, else at its last point if that is, else halfway between the two; there is no `line_to` back to the
  start. This is also what Skrifa emits, which is why the oracle comparison is exact.
- A contour of one point is a `move_to` and a `close`. It has no area; fonts use it as an anchor, and Skrifa emits it.
- **The glyph origin follows the left side bearing.** The outline is shifted by the bearing from `hmtx` minus the
  glyph's own `xMin`. It is zero for almost every glyph and one unit for six of DejaVu's, which the oracle found (see
  "Fixes and Problems").
- A component offset is scaled by the component's transform only when the font sets the scaled-offset flag.
- A component placed by matching points is skipped and the rest of the glyph is kept. The bundled font has none.
- **Work is bounded.** A glyph may visit 4,096 components in all, nest 8 deep and hold 131,072 points, so a hostile
  composite graph cannot take exponential time or memory; `outline` then returns `false` and draws nothing.

**Tests:** `tests/oracle_skrifa.rs` compares the outline of every glyph of DejaVu (6,190 with an outline, and more than
ten without) with Skrifa's, command for command and number for number. `tests/synthetic.rs` pins the contour rules by
hand: a square, a contour of off-curve points (implied points, start in the middle), one that starts off the curve and
ends on it, one and two point contours, composites with offset and scale, scaled and unscaled offsets, a composite
that contains itself, two wide and deep graphs (one stopped by the component budget, one by the point limit), matching
points, and the bearing shift.

### `outline.rs`

**What it does:** the `OutlineSink` trait (`move_to`, `line_to`, `quad_to`, `close`), `PathCmd` and an implementation
for `Vec<PathCmd>`, and `Scaled`, an adapter that maps points by a scale and a shift: font units to pixels, with a
negative y scale to turn the font's upward axis into the screen's downward one, and the pen position as the shift.

**Decisions:** `close()` draws the line back to the start when the last point is not already there, which is also how
`mid-raster`'s `Path::close` behaves, so a sink that forwards to it needs no extra segment.

**Tests:** used by the oracle and synthetic tests.

### `shape.rs`

**What it does:** `shape_line` shapes a string into one `Latin`, left-to-right run of glyphs with advances; `advance_px`,
`scale_for` and `sum_advances` are the shared arithmetic; `is_ignored` says which characters are left out. Since
2026-12-07 the crate-private `shape_segment_chain` does the same over a font chain: each character takes the first font
that has it (`Fonts::resolve`), neighbors that take one font form a stretch, and each stretch is shaped in its font at the
same em size, so pair kerning applies inside a stretch and never across a change of font (the last glyph of a stretch
has no next glyph). A character no font has is the text font's missing glyph. Control characters do not split a stretch.

**Tests:** `tests/oracle_fontdue.rs` compares the pair kerning with fontdue's for every pair of the 380 or so
printable characters of U+0020 to U+017E (more than 40,000 pairs, more than 300 of them kerned), and compares glyph
coverage: the mask `mid-raster` makes of each of the 94 printable ASCII glyphs at 10, 12, 16, 24 and 48 px with the mask
fontdue and zeno make of the same glyph at the same size. Measured worst pixel: 13 of 255 against fontdue and 16
against zeno; mean over all compared pixels 0.2 to 0.6; the assertions allow 20 and 0.8. Both are anti-aliased area
coverage, so the gap is mostly the curve flattening of `mid-raster` (1/16 px) against theirs [reasoned]. `tests/synthetic.rs`
holds the kerning clamp: a pair that is not clamped, one that is cut to the next glyph's width, and one that goes below
zero, and that appending a character never narrows a line.

### `layout.rs`

**What it does:** `layout_in(fonts, style, text, width)` (since 2026-12-07) is `layout` over the fallback chain of
`style.font`: the same wrapping, with the glyphs shaped by the chain, and `None` when the text's font is not in the
set. The ascent and the line height are those of the text's own font alone, so a line does not change height when a
fallback glyph with larger metrics appears in it (CSS adds the fallback's inline box; this keeps lines steady, and is
provisional). With no fallback, or with text the first font covers, it is `layout` bit for bit. `layout` shapes each hard line, finds the widest word, clamps the width, and wraps greedily into
`Line`s with a width and a baseline; `Layout` also holds the glyphs, the ascent, the line height and the total height.
Line widths are sums taken left to right over the line's own glyphs, so a line that is the whole text has exactly the
width of the shaper's sum.

- **Wrapping has a sliver of rounding slack (2026-12-11).** A line may be over the width by a thousandth of a pixel plus
  four epsilons of the width (about 0.002 px on a 4000 px line) and not break (`WRAP_SLACK_ABS` and `WRAP_SLACK_REL` in
  `layout.rs`, used by `wrap`, so by `layout_in`, `layout_spans` and everything built on them). A host that adds padding to a
  measured width and takes it off again, in f32 both ways, gets the width back within an ulp or two, and a text that was
  measured to fit its own width must still fit it. Without the slack, a Fit leaf with fractional padding wrapped its last
  word onto a second line: found on the first run of the playground's wasm module, where "Engine text" drew on two lines
  [run]. Anything over the width by more than the slack breaks as before.

**Tests:** `tests/measure.rs` on a monospace font written for the test (every character one pixel at size 10, the
ascent 8, a line 11): widths, heights and baselines by hand; breaking at the exact width and 0.1 px under (more than the slack described above); a word that
overflows; spaces at a soft break, at the start, at the end and on a line of their own; hard breaks; the clamp for widths
below the widest word and for NaN.

`tests/rich.rs` also pins the slack at its edges, for the plain and the span layout: 10 pixels of text at a width of 10 minus
0.0005 and 0.0009 stays on one line, 10 minus 0.01 and 0.5 breaks; and on a 4001 pixel line a width 0.002 under stays on one
line (the relative part) and 0.02 under breaks. Hand-made mutants of the two constants, their sign, their size and the limit
itself were all caught [run].

### `measure.rs`

**What it does:** the `TextMeasure` trait with `line_width`, `wrapped_height`, `baselines` and `min_content_width`, and
`Fonts`, a set of fonts that implements it, plus `vertical_metrics`. Since 2026-12-07 `Fonts` also holds fallbacks:
`set_fallbacks(font, list)`, `fallbacks(font)`, `set_general_fallbacks(list)`, `general_fallbacks()`, `len` and
`is_empty`, and `resolve(root, c)`, which returns the font and glyph that draw a character for text in `root`. The
search order is the one of TextMesh Pro's fallback chain (`docs/research-ui-text-assets.md`): the text's font, its
fallbacks each with their own first (depth first), then the general list in the same way, each font tried once; the
once-only rule is also what ends a cycle. A list may name the font itself, a font that lists this one, or a font not
added yet; an id that is never added is skipped. The four measure methods run over the chain through `layout_in`, so
the width they give is the width of the glyphs a renderer draws from the same chain.

**Tests:** `tests/measure.rs` also holds the contract's rules as properties over DejaVu Sans with random text from an
alphabet that mixes words, spaces, line breaks, accents, kerned pairs, Greek and Cyrillic, characters the font lacks
and controls: every result is finite and not negative for sizes 0, negative, NaN, infinite, tiny and huge and for widths
NaN, infinite, negative, zero and huge; a longer string is never narrower (4,000 pairs); a wider box is never taller
and the baselines are in order (800 texts, 11 widths each); `min_content_width` is not more than `line_width`; a single
line is exactly the sum of the advances that are drawn (3,000 strings at six sizes, bit for bit, and the layout draws
the shaper's glyphs); and measuring twice gives the same bits and every cluster is a character boundary.

### `defs.rs`

**What it does:** `FontDef` (an id, a `FontSource`, fallbacks by id, optional bold and italic partner ids), `FontSource`
(`Path` to a file, or `Embedded` for the id of a raw block in the same file), `LoadEvent`, and `FontLibrary`.
`FontLibrary::build(defs, general, bytes)` asks the `bytes` function for the bytes of each definition's source once, in
order, parses them, and gives fonts ids in the order that load (the first is `FontId(0)`); then it resolves fallbacks,
partners and the general list by name, so a name may refer to a later definition and two fonts may name each other.
`id(name)`, `fonts()`, `into_fonts()`, `bold_of`, `italic_of`, `len` and `is_empty` read the result.

**Decisions:**
- **Plain data, no reader.** The crate keeps no dependency, so it does not read `.mdix`. A definition is what a `fonts::`
  list in a `.mdix` file says (`docs/research-ui-text-assets.md`, "Loading"); since 2026-12-09 the crate `mid-text-mdix`
  (`docs/mid-text-mdix.md`) produces the definitions and loads them, and the host decides how a path is read and where a
  raw block is kept, through `bytes`.
- **A definition that cannot load is left out and reported, as `msx` does for a shader.** The events are `DuplicateId`
  (the first definition wins), `SourceMissing`, `BadFont` (with the `FontError`), `UnknownFallback`, `UnknownPartner` and
  `UnknownGeneralFallback`, in the order loading, then fallbacks and partners definition by definition, then the general
  list. Nothing fails the build: the rest load, and a name that did not load is simply not in any list.
- **Partners are data now.** `bold_of` and `italic_of` say which font would draw bold or italic text. Nothing uses them
  yet: there is no weight or style in `TextStyle`.
- **Not built:** line-metric overrides, a face index (a collection still yields its first font), a character set, any
  generation setting (they belong to baked forms and the GPU backend).

**Tests:** `tests/defs.rs`, 11 tests on fonts written for the test: loading in order with ids by name; the `bytes` function
asked once per definition with the source as written and not asked for a duplicate id; fallbacks by name, forward
references and the measure following them; two fonts naming each other; a missing source, a file that is not a font, a
truncated file, an `OTTO` font and empty bytes, each reported with its reason while the rest load; duplicates; bold and
italic partners, separately, with unknown names reported; the general list and its place in the order of events; an empty
library; and every event reading as a sentence that names what it is about. 10 hand-made mutants (duplicate check, the
missing-source and unknown-name events, the lost reason, fallbacks and the general list not set, bold and italic swapped,
the id not recorded) are all caught.

**Fallback tests:** `tests/fallback.rs`, 19 tests, on six fonts written for the test with different units per em and
different vertical metrics: the search order by hand (first font that has the character, depth before breadth, the general
list after the chain, general and own lists in the order given, cycles, ids not yet added or never added, a root not in the
set); glyphs naming their font and scaling to one em (advances of 1,000 and 2,000 unit fonts worked out by hand); kerning
inside a font and never across a change of font, and none against a stand-in glyph at the end of a stretch; the line box
being the text font's alone when a fallback is taller; a character no font has; controls not splitting a stretch; words
wrapping across fonts, hard breaks and clusters; the measure following the chain and a longer text never being narrower;
a text font that is not in the set; **with no use for a fallback, `layout_in` equals `layout` bit for bit on 600 random
strings** over DejaVu with a second font in its lists; a character DejaVu lacks drawn from the fallback with the Latin
advances unchanged; and 300 random fallback graphs (cycles, self references, ids out of range) that end and only name
fonts that have the character. 17 hand-made mutants of the search, the stretches and the layout: 16 caught on the first run
(one of them a hang, caught by the time limit), and one survivor, the kerning of the last glyph of a stretch, which got a
test and is caught.

### `styles.rs`

**What it does:** styled spans as plain data (written 2026-12-10, after the maintainer's yes to option A of
`docs/research-ui-text-assets.md`). A `SpanDef` is a piece of text and the name of a style (`SpanDef::new("Play").style("key")`
builds one, so a string made with `format!` is styled without being parsed). A `StyleDef` is one named style: font id,
`size` in pixels or `scale` of the text's size, color, `bold`, `italic`, `underline`, `strike` and a `highlight` color, every
field optional. `StyleSheet::build(defs, lib)` looks fonts up in a `FontLibrary`; `StyleSheet::resolve(lib, base, base_look,
spans)` turns spans into `Span`s, each a text, a `TextStyle` and a `Look` (color, underline, strike, highlight; the layout
does not read it).

**Alignment (2026-12-18):** `Align { h, v }` is where text sits in the room it has, as fractions of the room left over: 0 at the start,
0.5 centered, 1 at the end (`Align::START`, `Align::CENTER`, `clamped`: each held to 0 to 1 and a NaN taken as 0). The layout does not read it;
the lowering does (`docs/mid-paint-cpu.md`, `text.rs`). Tests: two in `tests/styles.rs` (constants and default, clamping at both ends, each
axis, NaN and infinities).

**Decisions:**
- **No markup and no parser.** A rich text is a list of records, never a string with tags, so a plain string (an entity name,
  a path, a console line) is never misread, and no tag names are borrowed from TextMeshPro, as the maintainer asked
  (2026-12-06, 2026-12-07). Like `defs.rs` the file is data and a resolver, and the reader is in `mid-text-mdix`.
- **A style changes only what it says.** A field left out keeps what the text has. `size` (pixels) beats `scale` (a multiple of
  the text's size), and `build` drops `scale` when both are given and says so. `underline` and `strike` are added to the
  text's own and never taken away; a `highlight` replaces the text's. Provisional: that choice, and that a color is one `u32`
  `0xRRGGBBAA` that this crate carries and never reads.
- **Bold and italic are the font's partners.** `bold` takes `FontLibrary::bold_of` of the span's font and `italic` takes
  `italic_of` of the result, so both together take the italic partner of the bold font. A font with no partner keeps itself
  and says so; no weight is faked yet. Provisional.
- **Events are reported once for a call.** Each unknown style name and each missing partner appears once however many spans use
  it. `StyleEvent` is `DuplicateStyle` (first wins), `UnknownFont`, `BadSize`, `SizeAndScale`, `UnknownStyle` and `NoPartner`.
  Nothing fails: a bad style is kept with what can be used.

**Tests:** `tests/styles.rs`, 14 tests on fonts written for the test: a span with no style and a style that changes nothing;
each field changing only itself; underline and strike added to the text's and never removed; size over scale and scale times
the base; bold, italic and both in order, with the missing partner of the bold font; a style that gives a font and a
partner; unknown styles and missing partners reported once however many spans use them; text and order kept; duplicates;
an unknown font; sizes that are zero, negative, NaN or infinite; and every event reading as a sentence.

### `rich.rs`

**What it does:** `layout_spans(fonts, spans, max_width) -> Option<RichLayout>`. Each span is shaped on its own at its own
size over the font chain of its font (`shape_segment_chain`, as `layout_in` does); the glyphs of a hard line from all spans
are broken at spaces by the plain layout's own `wrap` and `widest_word` (now `pub(crate)` in `layout.rs`), so a word may run
through several spans. `RichLayout` holds the glyphs, the span index of every glyph (`owners`) and the lines, each with its
width, its `top`, its `baseline` and its box `height`.

**Decisions:**
- **A line box is as high as its spans make it.** Its ascent is the largest ascent of the spans that have a glyph on it, the
  space below the baseline is the largest of their line heights less their ascents, and the box is the two added. Two fonts
  with ascents 8 and 4 and 3 and 6 below (at size 10) make a line that is 8 above and 6 below, not the 11 of either. Each
  wrapped line takes only the spans that are on it. Provisional; it is what a line of mixed sizes needs, and TextMeshPro's
  rule was not read.
- **An empty line takes its box from the span that holds its line break**, and the empty last line from the last span. With no
  spans the layout is one line of no height; an empty span still gives its font's box.
- **Kerning never crosses the edge of two spans**, as it never crosses a change of font. "AV" in two spans is as wide as "A"
  plus "V" and wider than "AV" in one.
- **One span is the plain layout.** The glyphs, line breaks and line widths equal `layout_in`'s, and the baselines and the
  height equal them within 0.001 px (the tops are a running sum and not `k * line_height`).
- **Left aligned, no measure yet.** `RichLayout::width()` is the widest line. A `TextMeasure` for spans (min-content, wrapped
  height) is not built.

**Tests:** `tests/rich.rs`, 15 tests: one span equal to the plain layout over six texts and five widths on DejaVu; two spans of
one style cut at five places laying out like one text; kerning not crossing a span edge; a word through spans wrapping as
one word with the right owners; the line box of two fonts worked out by hand; each wrapped line taking its own spans; two
sizes; empty lines from the span that holds the break (including a break that is not in the last span) and the empty last
line; no spans and empty spans; a font not in the set; the width rules (NaN, a width under the widest word); hard breaks and
clusters counted across spans; and fallback fonts.

## Not built yet

- **Rich text beyond layout.** A `TextMeasure` for spans, links, inline sprites, fake italic and bold, and kerning across
  the edge of two spans. The lowering of spans to paint items is built (`lower_spans` in `mid-paint-cpu`, 2026-12-10).
- **The rest of A4.** Built since 2026-12-05, in `mid-paint-cpu` and not here (`docs/mid-paint-cpu.md`, section
  `text.rs`): glyph masks drawn through `mid-raster` and cached, the glyph-run paint kind (kind 5) with the glyph pool, and
  the lowering pass from text items, since 2026-12-06 the C interface reading them, and the host drawing and measuring its
  text through it. Still open: the editor and `mid-ui` using this measure directly (the host's callback follows the CPU
  backend meanwhile); the Latin glyph probe on the phone.
- **Hinting.** Off only. D5 and A10 say a vertical-only light step comes first.
- **Shaping beyond Latin:** GSUB and GPOS (ligatures, contextual kerning, marks), bidirectional text, Indic and
  Southeast Asian shaping, CJK, emoji (tiers T2 to T5 of `docs/research-ui-text.md`).
- **Line breaking beyond spaces** (UAX 14), and a tab that expands.
- **Fonts:** CFF outlines, TrueType collections beyond the first font, Apple's `kern` table, `OS/2` metrics, variable
  fonts, system fonts, bold and italic selection (the partners are in `defs.rs`, nothing reads them), line-metric
  overrides. Reading definitions from a `.mdix` file is built in `mid-text-mdix` (`docs/mid-text-mdix.md`), without
  `face`, `metrics` and `missing_glyph`.
- **A cache for shaping and layout.** Both are pure functions, so one can be added without a change of interface.

## Verification status

- **67 tests pass** (sandbox, x86_64, rustc 1.97.1): 4 against Skrifa, 3 against fontdue and zeno, 16 on hand-built
  fonts, 11 on the measure and 3 on damaged files, as at the first slice [run]; since 2026-12-07 also 19 on the fallback
  chain and 11 on font definitions [run]; since 2026-12-10 also 14 on style sheets and 15 on span layout, 96 in all [run].
- **Mutants of `styles.rs` and `rich.rs`:** 37 hand-made, 36 caught and one equivalent (the order in which `resolve` tries
  `size` and `scale`, which cannot matter because `build` never leaves both). One test was added before the run (a line
  break held by a span that is not the last) so the break-owner rule could be told from the last-span rule [run].
- **Oracles:** everything described in the sections `font.rs` and `glyf.rs` matches Skrifa exactly: units per em, glyph
  count and vertical metrics; the character map for all 1,114,112 code points; all 6,253 advances; all 6,190 outlines.
  Kerning matches fontdue for every Latin pair. Coverage is within 13 of 255 of fontdue and 16 of zeno at any pixel [run].
- **Mutants:** 18 hand-made breakages of the source, all caught. Two survived at first and were test gaps, not
  equivalent mutants: the component budget (the point limit stopped the test's graph first) and the kerning clamp (the
  test's case gave the same answer without it). Both tests were rewritten and the mutants are now caught.
- **clippy** with `--all-targets --no-deps`: no diagnostics in `mid-text`. The crate builds for `wasm32-unknown-unknown`.
- **The probe, sandbox numbers** (one x86_64 core; the phone is the authority, and a 9 times factor, measured for the
  CPU paint backend and only guessed for this, would put these about 9 times slower there):

  | What | Sandbox |
  |---|---|
  | Parse DejaVu Sans (directory, header tables, character map choice) | 0.02 ms |
  | Shape 104 characters with kerning | 5.5 us (19 million characters a second) |
  | Shape and wrap the same text | 6.1 us |
  | Read one outline | 0.34 us (2.9 million glyphs a second) |
  | A glyph mask miss at 12, 16, 24 px (outline to coverage through `mid-raster`) | 2.3, 2.8, 3.4 us (430,000, 360,000, 300,000 a second) |
  | Bytes of one mask at 12, 16, 24 px (mean over ASCII) | 57, 96, 205 |

  Source size: about 1,270 lines of `src` and about 1,300 more of tests, the example and the test font writer.
  There is no cache yet, so no hit cost.
- **Not run:** the tests on 32-bit x86, 32-bit ARM or the phone (the next slice puts the reader on the phone's console),
  rustc 1.75 (the oracle crates need a newer compiler than that, so only the library could be tried), rustfmt (not installed
  in the sandbox), and real CI.

## CI and Workflows

`.github/workflows/mid-text-test.yml` (`workflow_dispatch` only, like the others) runs clippy, the tests and the probe,
a wasm32 check, and an informational 32-bit x86 test job (`continue-on-error`, until one run of it has been seen to
pass). The workspace's root `Cargo.toml` lists the crate. None of it has run on CI yet.

## Fixes and Problems

### Outlines closed with a redundant line

The first outline code ended a contour that was not closed by a curve with a `line_to` back to the start and then a
`close`, as FreeType's decomposition does. Skrifa omits that line, because closing already draws it, and 5,150 of 6,190
outlines differed from it in command order while their geometry was identical. Fixed by dropping the line and
documenting that `close()` draws it, which also gives `mid-raster` no zero-length segment.

### Contours of one point

Skrifa emits a move and a close for a contour of a single point (DejaVu uses them as anchors in letters such as `u`
and the accented vowels); the first code skipped them. They draw nothing, and matching the oracle exactly was cheaper
than allowing a tolerance.

### The left side bearing

Six glyphs still differed after that, by exactly one unit in x. Three of them are simple glyphs, so it was not the
composites. The cause is the format's definition of a glyph's origin: the outline is placed so that its leftmost point
is at the left side bearing from `hmtx`, which FreeType and Skrifa both do, and for those six glyphs the font's bearing
differs from the glyph's own `xMin` by one. Implemented. It is a thousandth of an em and invisible on screen; it matters
because an outline that does not agree with the reference on where a glyph starts is a bug in waiting.

### A width below the widest word

The first layout used the width as given. The contract says a width below `min_content_width` is treated as it, and
without that "aa bb cccccc" wraps into three lines at a width of 15 and into two at the widest word, a box that is
narrower and shorter at once. Found while writing the measure tests, before they ran; fixed in `layout` so the renderer
breaks the same way.

### Two tests that could not fail

Mutants showed that the test of the component budget and the test of the kerning clamp passed with the code removed:
another limit stopped the first, and the last `max(0)` gave the same answer as the clamp in the second. Both now build
the case that only the code under test can handle (a graph whose leaf has no points; a wide left glyph, a narrow right
one and a kern between the two widths).
