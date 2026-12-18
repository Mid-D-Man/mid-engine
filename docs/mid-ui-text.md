# mid-ui-text

## Overview

Text for `mid-ui`: the glue between the UI tree, `mid-text` and the CPU backend. A `TextBook` holds the styled spans of each
leaf behind the solver's `ContentKey`, answers the solver's three questions about a leaf (`mid_ui::Measure`), and turns the
draw list of a laid out tree into the paint list that `mid-paint-cpu` draws, text included. With the `mdix` feature (on by
default) `attach` fills a book from a loaded `.mdix` file: the nodes' `text` and `spans` keys, and the fonts, styles and span
lists in the same file.

Written 2026-12-11 for the maintainer's plan (2026-12-10): `mid-ui-mxui` makes use of `mid-text`, everything is `.mdix`, and a
node names its styled spans by key. It is the piece the playground needs to show UI text drawn by the engine's own rasterizer
and glyphs; the playground itself is not wired yet (below).

## Decisions

- **A crate of its own, between the UI core and the text stack.** `mid-ui` must stay free of fonts (its `Measure` takes a key
  and gives numbers), `mid-text` has no idea of a tree, and `mid-paint-cpu` has no idea of a UI. The three meet here. The
  core of the crate (`book.rs`, `paint.rs`) depends on `mid-ui`, `mid-text` and `mid-paint-cpu` only; reading a file
  (`mdix.rs`) is the `mdix` feature, with `mid-ui-mxui` and `mid-text-mdix`, so the two layers stay apart as in the other
  readers. [reasoned]
- **The measure is the layout the paint uses.** The solver's three numbers come from `mid_text::layout_spans`: the width with no
  limit, the width in no room at all (which breaks at every space, so the widest word), and the height in the width given. The
  paint lowers the same spans with the same function in the width of the node's content box. What the solver was told and what
  is drawn cannot disagree, which is the property the roadmap asks of the measure. A key the book does not have, or spans in a
  font that is not loaded, measure as nothing. [reasoned]
- **A new draw command carries the text's place.** `mid-ui` has `DrawCmd::Content { key, rect }` since 2026-12-11
  (`docs/mid-ui.md`, section `draw.rs`): after a node's own fill and clip, so a clipping node clips its own text, and before its
  children. `rect` is the node's content box, its rectangle less its padding, which is the width the solver gave `wrapped_height`.
  The command says where and in what order; this crate's table says what. `DrawCmd` is non-exhaustive, and the two earlier
  consumers (the editor, the playground's JSON) already ignore what they do not know. [src]
- **`paint` is the conversion of `docs/mid-ui-contracts.md`, section 2.2, first written down in code.** The three shared shapes
  convert as the table there says (kind 0 with the radius in `extra`, kinds 1 and 2), narrowed from `f64` by rounding to
  nearest, and `Content` becomes the items of `mid_paint_cpu::lower_spans`. Commands this crate does not know are counted in
  `skipped` and left out; content with an unknown key is counted in `dropped`. Nothing fails. [doc]
- **Text is left aligned and starts at the top of its box.** Centered buttons and any vertical alignment belong to the widgets
  that are not built; the playground's `fillText` centers button text today, and the CPU path will not until they are. This is a
  difference to expect when the two are compared. Provisional.
- **Alignment, and a button is centered (2026-12-18).** `TextBook` keeps an `Align` with each content (`add_aligned`, `plain_aligned`,
  `align`; `add` and `plain` are left and top), and `paint` hands the content box and the alignment to `lower_spans_in`. The measure does
  not change with it. `attach` chooses a node's alignment: its `align` (a `UiAnchor` position through `align_of`: `TopLeft` is the start,
  `Center` centers on both axes, `Right` is right and vertically centered, and so on), else centered for a node whose `kind` variant is
  named `Button`, else left and top. Nodes share one list only when they name one key and align it the same way. Provisional: the
  default for a button, and that "a button" means a kind variant named `Button`.
- **Plain text is one span.** A node with `text` gets a one-span text in the base style (`Base`: a font, an em size, a color);
  a node with `spans = "key"` gets the list under that key with its styles resolved (`StyleSheet::resolve`). Nodes that name
  one key share one entry. A node with neither has no content. Provisional: the base style is passed in and is not read from
  the file.
- **Every problem is a line of text and no node loses more than its content.** A key that the file does not have, or that is
  not a list, leaves its node without content and is reported twice (the reader's line and the node's); a style that is not
  there falls back to the base style and is reported once; style-sheet and reader problems are passed on as they are.
- **`mid-ui-mxui` gained `width = "fit"` for this (2026-12-11).** A text leaf has to size to its text, and the schema could say
  only a number or `{ fill = weight }`. `"fit"` (and no other string) is `Sizing::Fit` on either axis. Provisional: the
  spelling is not the maintainer's, who has not been asked, and an enum or an object would do as well.

## Modules

### `lib.rs`

**What it does:** declares the modules and the public names (`TextBook`, `PaintOut`, and with the feature `attach` and `Base`).

### `book.rs`

**What it does:** `TextBook` (a `FontLibrary` and one span list for each key): `add`, `plain`, `spans`, `len`, `is_empty`,
`library`, `fonts`, and `impl Measure<R>` for `f32` and `f64`. Keys count up from zero in the order spans are added.

**Tests:** `tests/book.rs`, 12 tests (two for alignment: kept with the content and defaulting to the start, and not changing what the solver
is told) on a font written for the test (a pixel a letter at an em of 10, a line 11 high): the
three numbers of "ab cd efg" worked out by hand over ten widths (infinite, 9, 8, 5, 4, 0, negative, NaN); hard breaks and
an empty line; spans of two sizes; keys the book does not have; a span in a font that is not loaded; the order of keys; the `f64`
measure; and the solver on a real tree: a Fit leaf as big as its text, a fixed-width leaf wrapping to two lines, and padding
coming off the width the text wraps in, and a Fit leaf with fractional padding (four fonts of odd advances, eight paddings) staying on
one line [run].

### `paint.rs`

**What it does:** `TextBook::paint(&[DrawCmd<R>]) -> PaintOut` (items, glyph pool, `dropped`, `skipped`), as in the decision above.

**Tests:** `tests/paint.rs`, 11 tests (three more since 2026-12-18: content placed in its box by its alignment, unknown keys, and a centered
label in a fixed box drawn to pixels) and the earlier eight: the three shared commands field by field; `f64` narrowed by rounding (including a value
`f32` cannot hold exactly); content lowered at the corner of its box, wrapped in its width and standing between the fills
around it; the glyph pool taking each content's place; an unknown key counted and everything else still converted; spans the
lowering drops counted in the total; an empty list; and **a solved tree drawn to pixels** (a blue panel with a Fit leaf of
two red letters, sized by the book, checked where the letters and the panel are) [run].

### `mdix.rs` (feature `mdix`)

**What it does:** `attach(&mut Loaded<R>, source, FontLibrary, Base) -> Result<(TextBook, Vec<String>), DixError>`: walks the
tree in paint order, reads the styles and the span lists that nodes name (`mid-text-mdix`), makes the spans, gives each text
node its key (`Tree::set_content`) and returns the book with every problem as a line of text. `Base` is the font, em size and
color that text has when a style does not say.

**Tests:** `tests/mdix.rs`, 15 tests (four more since 2026-12-18: a button centered and everything else at the start unless the file says
otherwise, all nine anchors as alignments, lists shared only with equal alignment, and a real file with a button, a right-aligned button and
a corner label solved and drawn to pixels) and the earlier eleven, on one real `.mdix` file through the published `dixscript` 1.0.0 (QuickFuncs, enums, a
`fonts::` list whose font is a raw block the host supplies, a `styles::` list, a span list and a tree of a panel with two
`"fit"` leaves): every text node gets its content in paint order with no problems; **the file solved with the book as the measure
and drawn, the rectangles and the pixels worked out by hand** (`"ab"` is 20 by 11, the list of a 10 and a 20 pixel letter is
30 by 22 under it, white, green and the panel's blue where they should be); nodes that name one list sharing it; a missing
list with the exact two lines reported; a key that is not a list; a node with no id called unnamed; styles that are missing,
repeated or misspelled; no text node at all; and source DixScript refuses [run].

## Not built yet

- **The playground drawing through this.** `web/mid-ui-wasm` still lays out with no measure and draws node text with the
  browser's `fillText` (`docs/mid-ui-wasm.md`); wiring it (the wasm module building the tree, the book and the paint list, the
  CPU backend drawing it to an `ImageData`) is the next slice. Loading a font in a page needs the host to supply its bytes (a
  raw block, `mid-text-mdix`).
- **Alignment and widgets**: centered buttons, vertical alignment, a text color per widget state.
- **A `Base` read from the file, text selection and links, per-node padding of text that differs from the node's.**
- **The C ABI for this**, so the Android host can use it; the lowering and the paint are Rust only.
- **One parse shared by the readers of one file** (`mid-ui-mxui` and `mid-text-mdix` each load the source).

## Verification status

- **Tests:** 28 pass on x86_64, rustc 1.97.1 (9 book, 8 paint, 11 file-driven); `mid-ui`'s draw list has 5 new tests for `Content`
  (21 in `hit_draw.rs`) and `mid-ui-mxui` has 2 changed or new for `"fit"`. [run]
- **Clippy:** clean with `--all-targets --no-deps -- -D warnings` on `mid-ui`, `mid-ui-mxui` and `mid-ui-text`. [run]
- **Alignment (2026-12-18):** not mutation tested in this slice (24 mutants are prepared for this crate); tests and clippy only.
- **Mutants:** 48 hand-made (the content box and each side of its padding, content before or after the clip, the key of a
  content command, `"fit"` and the other strings in `mid-ui-mxui`; in this crate each of the three measured numbers and each
  default for an unknown key, the order of keys, every field of a converted fill and clip, the origin, width and glyph base of
  content, the counts, paint order of nodes, sharing, text, the three kinds of problem passed on, the base style and the label of
  a node with no id). 47 were caught on the first run; the one that survived (the label of a node with no id) was a test gap,
  closed by `a_node_with_no_id_is_called_unnamed_in_what_is_reported`. [run]
- **Not run:** the new workflow on CI, wasm32 for this crate, 32-bit ARM or the phone, anything on the playground, and rustc 1.75
  (the `mdix` feature needs the published `dixscript`, which needs 1.85).

## CI and Workflows

- `.github/workflows/mid-ui-text-test.yml`: `workflow_dispatch` only, like the other crates. Builds, runs clippy and the tests on
  stable, and the tests without the `mdix` feature.

## Fixes and Problems

### `paint.rs`

- The first version of `DrawCmd::Content` carried the node's whole rectangle. It carries the content box (the rectangle less
  padding) instead, which is the width the solver gave `wrapped_height`, so a padded node's text wraps where its height was
  measured. Found by reading `solve.rs` before this crate was written, and pinned by a test with padding on each side [src].

### `book.rs`

- **A Fit leaf with fractional padding wrapped onto two lines (found 2026-12-11, fixed in `mid-text`).** The first run of the
  playground's wasm module drew "Engine text" and a footer on two lines. The solver adds the padding to the measured width and
  takes it off again to find the width the text wraps in; in f32 that comes back an ulp narrower for some values, and the last word
  no longer fit. The tests of this crate used pixel-exact fonts, where the sums are exact, so none saw it. A test with fractional
  advances and paddings (`a_fit_leaf_with_fractional_padding_stays_on_one_line`) failed first (a 137 unit font, 0.3 px of
  padding, a height of 22.6 for one line of 11), then `wrap` got its rounding slack (`docs/mid-text.md`, section `layout.rs`) and
  it passes. The measure and the paint were never at fault: both use the same layout, and it was the width they were given.

### `mdix.rs`

- A first test of "a list the file does not have" matched either of the two lines it produces, so a mutant that dropped one of
  them would have survived; the test now states both lines exactly.
