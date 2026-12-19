# mid-text-mdix

## Overview

Reads the `fonts::` list of a `.mdix` file into the font definitions of `mid-text` (`FontDef`, `docs/mid-text.md`, section
`defs.rs`) and loads the fonts. It is the reader that `defs.rs` leaves out so that `mid-text` keeps no dependency. A
definition that cannot be read, or whose bytes cannot be found or are not a font, is left out and reported as an event;
it never stops the others, as `msx` treats a shader it cannot load.

Since 2026-12-10 it also reads the `styles::` list and lists of `{ text, style }` records into the styled-span data of
`mid-text` (`SpanDef`, `StyleDef`; `docs/mid-text.md`, sections `styles.rs` and `rich.rs`), which is option A of the markup
question in `docs/research-ui-text-assets.md`: styled text is data, with nothing parsed at run time.

Written 2026-12-09 as the first step after the font fallback chain. It answers the maintainer's wish of 2026-12-06 that
fonts are plain `.ttf` files described in DixScript and loaded the way `msx` loads shaders (`docs/research-ui-text-assets.md`).

## Decisions

- **A crate of its own.** Not in `mid-text`, which has no dependencies and must stay that way, and not in `mid-ui-mxui`,
  which depends on the whole UI core (`mid-ui`) when the editor's paint path draws text with no UI tree at all. The crate
  depends on `mid-text` and, behind a default feature, on `dixscript`. [reasoned]
- **Two layers, as in `mid-ui-mxui`.** The schema reader (`read.rs`, `file.rs`) works on a source-neutral `Value` tree and
  needs only `mid-text`. The DixScript adapter (`dix.rs`) is the `dixscript` feature, on by default. The reader is tested
  without DixScript, and a host can build the tree by hand. `Value` repeats `MxValue` of `mid-ui-mxui` on purpose (about 70
  lines): sharing it would make one reader depend on the other's crate. If a third reader needs the tree, both move to a
  small crate of their own. [reasoned]
- **The published `dixscript = "1.0.0"`, `default-features = false`.** The same line as `mid-ui-mxui`. It needs rustc 1.85
  (the crates.io index says so [src]); the crate without the feature builds on `mid-text` alone.
- **Published 1.0.0 has no `@RAW` section, so an embedded `.ttf` cannot be read from a file yet.** The 1.0.0 source holds
  no raw module [src, `dixscript-1.0.0.crate`], and its loader refuses a file with an `@RAW` section with "Expected section
  keyword, found: Symbol(@)" [run]. A record may still say `source_raw`, and the host gives the bytes of that block
  (`FontFile::with_raw`), so the schema is ready for the day the section is published. Until then fonts come from
  `source_ref` paths.
- **What the raw section of DixScript `master` does, measured, and the rule kept for it (`raw.rs`).** Probed on 2026-12-09
  against `master` (the crate there still says 1.0.0) with a file that embeds the 759,720 bytes of the bundled
  `DejaVuSans.ttf` between `---f1` lines [run]. `DixLoader::compile_to_resolved_ast(path)` returns the block with its `id`,
  `format` and the byte range of the payload in the file, and the range holds the binary font whole. The range is 759,721
  bytes: it includes the line break before the closing tag. `meta_data.size` is checked for its type and not enforced.
  `load_text` and `DixData` carry no raw blocks, and the string entry (`compile_to_resolved_ast_from_str`) takes `&str`, so
  a payload that is not UTF-8 reaches the compiler through a file path only; the byte-source entry
  (`compile_document_from_bytes`) is private [src]. So the exact bytes are the range less one closing line break, or the first
  `size` bytes when the block declares a size. `raw_payload` is that rule, tested, for the adapter to come and for a host that
  slices a file itself. The adapter is not written: the v2.0.0 that is published may differ from `master`, and a public byte
  entry in DixScript would let the adapter read a font from memory as well as from a path (a wasm page has no file).
- **DixScript 1.0.0 drops a whole data section without an error in two cases, and the reader is the net.** A plain
  `key = value` after a group array (`fonts::`) gives an empty data set, and so do an unterminated data section and an
  unterminated string [run, published 1.0.0 and `master`]. `NoFontsList` is the event for it, and its message names the
  first cause. The file format therefore puts plain keys (`general_fallbacks`) before the `fonts::` list. DixScript does
  refuse an empty source, text outside a section, an unsupported version, a repeated group array and a group array of mixed
  types, and those arrive as `DixError::Source`.
- **A file with a mistake still gives what is right in it.** Every problem is an event and not an error: a record that is not
  a record, with no id, with a bad source, with no source or two, a bad fallback entry or partner, a field not in the
  schema. A record that cannot name its bytes is left out; a bad fallback entry or partner leaves out only that value. One
  exception by design: a record with both sources, or with any bad source field, is left out whole, since it cannot be told
  which source was meant. [reasoned]
- **Fields the design names and nothing reads yet are `UnusedField`, other names are `UnknownField`.** `face`, `metrics` and
  `missing_glyph` come from the research sketch and have no field in `FontDef` yet; a file written from the sketch loads and
  says they have no effect, and a typo (`widht`) is told apart from them. Both are events and neither stops anything.
- **A `source_ref` is beside or below the file.** Plain names and `.` only: an absolute path, a prefix or a `..` is
  `PathNotAllowed` and is not read, so a `.mdix` from elsewhere cannot make the loader open a file outside its own
  directory. A link inside the directory that points outside is not checked. [reasoned]
- **Three kinds of event, in order.** Reader events (`ReadEvent`), source events (`SourceEvent`: why a source gave no bytes)
  and the library's own (`LoadEvent`, from `FontLibrary::build`). A source that gave no bytes appears twice, once with its
  reason and once as `SourceMissing` for the font it belonged to. `FontLoad::messages` lists them all as lines for a log. A
  source is read once for each definition that names it, as `FontLibrary::build` asks; there is no cache.
- **Fallback, partner and general names are not checked here.** Whether a name is a loaded font is known only after loading,
  so `FontLibrary::build` decides and reports it (`UnknownFallback`, `UnknownPartner`, `UnknownGeneralFallback`).

- **Styled spans are read here too (2026-12-10).** The `styles::` list and a list of `{ text, style }` records (option A of
  `docs/research-ui-text-assets.md`, confirmed by the maintainer) become `mid_text::StyleDef` and `SpanDef`, with the same
  rules as the fonts: nothing fails as a whole, a record that cannot be used is left out and says why in an event. The
  spans of `.mdix` are written with one QuickFunc for each style, `~key<object>(t<string>) { return { text = t, style = "key" } }`,
  and a `plain(...)` wrapper for the unstyled pieces, because a DixScript group array holds one type. Checked on the
  published 1.0.0, which has `@QUICKFUNCS` [run]. A `#rrggbb` or `#rrggbbaa` literal arrives as a hex color string and is read as
  `0xRRGGBBAA` (`parse_color`). A color may also be written as a string.
- **A missing `styles` list is not an event, a missing spans list is.** A text may use no styles, so an empty sheet is a normal
  file (`fonts` is what tells a file that DixScript emptied). The caller names the key of a span list, and a key that is not
  there is `NoSpansList` for that key.
- **A bad span `style` keeps the text.** A span whose `style` has the wrong type is kept with the text's own style and reported,
  so text is never lost for a styling mistake; a span with no `text` string is left out.

- **One format: `.mdix`, one file (maintainer, 2026-12-10).** The fonts, styles and spans are not a format of their own and
  are not in a file of their own: the same `.mdix` file may hold the UI tree that `mid-ui-mxui` reads, and each reader takes its
  own keys. Tested on the real `.mxui` fixture with the text groups before and after `root::`
  (`crates/mid-ui-mxui/tests/combined_mdix.rs`) [run]. The tree of `mid-ui-mxui` and this crate's `Value` are two source-neutral
  value trees for one language; a shared one is not built.

## The fonts schema

```
@CONFIG( version -> "1.0.0" )
@DATA(
  general_fallbacks = ["symbols"]
  fonts::
    { id = "body", source_ref = "fonts/DejaVuSans.ttf", fallbacks = ["symbols"], bold = "body_bold" },
    { id = "body_bold", source_ref = "fonts/DejaVuSans-Bold.ttf" },
    { id = "symbols", source_ref = "fonts/symbols.ttf" }
)
```

Plain keys come first. Both keys are read from the top of the data section.

| Field | Meaning |
|---|---|
| `id` | required, non-empty string; the name text and other fonts use |
| `source_ref` | a path to a `.ttf` beside or below the `.mdix` file |
| `source_raw` | the id of an embedded block whose bytes the host gives; exactly one of the two sources is required |
| `fallbacks` | list of font ids tried in order for a character this font lacks |
| `bold`, `italic` | the id of the font that draws this one's bold or italic text (data only; nothing selects by weight yet) |
| `face`, `metrics`, `missing_glyph` | in the design, not read yet (`UnusedField`) |

`general_fallbacks` is a list of font ids tried after a font's own fallbacks, for every text.

## The styles and spans schema

```
@CONFIG( version -> "1.0.0" )
@QUICKFUNCS(
  ~plain<object>(t<string>) { return { text = t } }
  ~key<object>(t<string>) { return { text = t, style = "key" } }
  ~bad<object>(t<string>) { return { text = t, style = "bad" } }
)
@DATA(
  styles::
    { id = "key", color = #ffc040, bold = true, underline = true },
    { id = "bad", color = #ff4040cc, highlight = #00000080, scale = 1.5 }
  hint:: plain("Press "), key("Play"), plain(", then fix the "), bad("red"), plain(" warnings")
)
```

| Style field | Meaning |
|---|---|
| `id` | required, non-empty string; the name spans use |
| `font` | the id of a font; left out keeps the text's font |
| `size` | an em size in pixels; beats `scale` |
| `scale` | a multiple of the text's size |
| `color`, `highlight` | `#rrggbb` or `#rrggbbaa` |
| `bold`, `italic` | the font's bold or italic partner (a `bold` and an `italic` in the fonts list) |
| `underline`, `strike` | a line under or through the span |

A span record has `text` (a string, which may be empty) and `style` (a style id, optional). The key of a span list is the
caller's (`hint` above).

## Modules

### `lib.rs`

**What it does:** declares the modules and the public names. `dix.rs` and its names exist only with the `dixscript` feature.

### `value.rs`

**What it does:** `Value`, the source-neutral tree (null, bool, int, float, string, list, record) with `get`, `type_name`
and small builders.

**Decisions:** see "Two layers" above. A record keeps its fields in source order; of two fields with one name `get` returns
the first.

**Tests:** `tests/read.rs`, `value_helpers`.

### `read.rs`

**What it does:** `read_fonts(&Value) -> FontsRead` turns the `fonts` list and the `general_fallbacks` list into `FontDef`s,
the general list and `ReadEvent`s. Events come first from the `fonts` list record by record (in the order id, source,
fallbacks, partners, unused and unknown fields, then the source check), then from the general list.

**Decisions:** a null field counts as not given and says nothing. An id that is not a string is a `BadField` labelled `#` and
its place, since it has no name to give. Events hold `&'static str` type names, so they are comparable and cheap.

**Tests:** `tests/read.rs`, 20 tests on hand-built trees: every field, the order of definitions, two definitions with one
id (both kept; the library keeps the first), each mistake and its event, the order of events including bad general entries
after the events of the fonts list, and every event reading as a sentence that names its font and field.

### `raw.rs`

**What it does:** `raw_payload(range, declared_size)`, the rule of the decision above, and `PayloadError` (`TooShort`,
`TooLong`).

**Decisions:** with a size the payload is exactly that long and the rest of the range must be nothing, `\n` or `\r\n`; without
one a single closing `\r\n` or `\n` is taken off. A payload that really ends in a line break needs a declared size to come out
whole.

**Tests:** `tests/payload.rs`, 5 tests: both line endings, one break only, a payload that ends in a break kept whole by its
size, ranges too short and too long, and the messages.

### `file.rs`

**What it does:** `FontFile` (definitions, general list, read events, raw bytes by block, base directory), `FontFile::load`
making a `FontLoad` (the `FontLibrary` and the three event lists), `SourceEvent`, and the path check, public since 2026-12-19 as
`source_path_stays_beside(&str) -> bool`.

**Decisions:** see "A `source_ref` is beside or below the file" and "Three kinds of event" above.

- **`load_with` lets the host supply the bytes of any source (2026-12-11).** A page has no file system, so `load` cannot answer
  for a `source_ref` there. `FontFile::load_with(|source| -> Option<Vec<u8>>)` asks the host for each definition's bytes, a
  `Path` as written or an `Embedded` block id alike, in the order of the file and not for a definition whose id is already
  taken; the directory and `with_raw` are not used. It makes no `SourceEvent`: why a source has no bytes is the host's to say
  (a page that fetched a font and failed knows why). A `None` is `LoadEvent::SourceMissing`, and the other fonts load. The
  playground uses it (`docs/mid-ui-wasm.md`) and, since 2026-12-19, the Android host through `mid_cpu_text_load_fonts`
  (`docs/mid-paint-cpu-ffi.md`). `load_with` applies no rule to a `Path`, so a host that answers from its own files applies
  `source_path_stays_beside` first; the C call does. A path that is a directory
is an unreadable file, not a separate case.

**Tests:** `tests/load.rs`, 18 tests (the last four are for `load_with`: every kind of source asked for in file order, the
directory and the raw bytes given to the file ignored, only the fonts without bytes left out, a repeated id not asked for
with read events and names kept) on fonts built for the test (the writer of `mid-text`'s `tests/synth`, included by path as
`mid-paint-cpu` does) and a directory of its own per test: paths beside and below, `./`, fallbacks and partners by name,
embedded blocks, a block not given, a missing file, a directory, six paths that leave the directory (`..`, a path that goes
up from below, a bare `..`, an absolute path, `.` and `./`), no base directory, bytes that are not a font, an unknown
fallback, a repeated id, the order of `messages`, and every source event as a sentence. `tests/path_check.rs`, 2 tests (3 on Windows): the
public check allows plain names, `./` and names with dots in them, and refuses `..` anywhere, an absolute path, and a path that names nothing.

### `rich.rs`

**What it does:** `read_styles(&Value) -> StylesRead` (the `styles` list into `StyleDef`s), `read_spans(&Value, key) ->
SpansRead` (a list of `{ text, style }` records into `SpanDef`s), `parse_color`, and the events `StyleReadEvent` and
`SpanReadEvent`. The key constant is `STYLES_KEY`.

**Decisions:** see "Styled spans are read here too" above. Numbers may be integers or floats (`size = 18`, `scale = 1.25`). A
null field is not given. A name that is not in the schema is an event and has no effect; there is no list of fields that
are "not used yet" for styles, since every field of the schema is used.

**Tests:** `tests/rich.rs`, 16 tests on hand-built trees: colors in both lengths and both cases and eleven strings that are
not colors; a style with only an id and one with every field; false flags and nulls; the order of the list; no `styles` list
as an empty sheet; a `styles` that is not a list; items that are not records and records with no usable id; every bad field
with its type; an empty font and an unreadable color; names not in the schema; spans in order with their styles; a missing
or wrong span list by key; bad span records by place; a bad style name keeping the text; and every event as a sentence.

### `dix.rs` (feature `dixscript`)

**What it does:** `from_dix` (a `DixValue` to a `Value`; fields of a record sorted by name because DixScript gives a hash map; a
date, timestamp, blob, regex or color becomes a string and an enum value the name of its variant), `root_value` (the two
entries the reader takes, when the file has them), `fonts_from_str`, `fonts_from_file` (the file's directory becomes the base
of every `source_ref`) and `load_fonts_file`. Since 2026-12-10 also `root_value_of(data, keys)` (the fixed two keys of `root_value` made general),
`rich_from_str(source, span_keys)` and `rich_from_file(path, span_keys)`, which load the source once and give a `RichRead`
(the `styles` list and one `SpansRead` for each key asked). `DixError` is `Io` or `Source`.

**Decisions:** a file is read to a string and passed to `load_from_str`, the entry `mid-ui-mxui` uses; there is no `@IMPORTS`
here.

**Tests:** `tests/dixscript_rich_e2e.rs`, 8 tests through the published crate with real QuickFuncs: a file read into styles and
spans (colors, flags, `scale`, five spans in order); a span key the file lacks as an event for that key only; a file with
no styles list; a bad color reported and the style kept; source DixScript refuses and a file that is not there; a file read
from disk; **fonts, styles and spans of one file loaded, resolved against the loaded fonts and laid out** (the bold span in
the partner font, orange and underlined, the 1.5 times span at 15 pixels with its highlight, the advances of all 37 glyphs
and the line box worked out by hand); and a span read from a file equal to one built in code.

`tests/dixscript_e2e.rs`, 12 tests through the published crate: a real file read into definitions (the `face`
field reported as unused), the root the adapter builds and its sorted fields, the empty data set that a plain key after the
list produces, a file with no general list, five sources that DixScript refuses with their messages, the two sources that it
reads as empty data, the `@RAW` section that 1.0.0 refuses (pinned: the test is replaced when the dependency moves), a
`source_raw` with host bytes, a file loaded from beside and below itself, a file that is not there, every kind of `DixValue`
through `from_dix`, and the bundled DejaVu loading through a `source_ref`.

## Not built yet

- **The raw adapter**: reading `@RAW` blocks of format `ttf` from a `.mdix` file into `FontFile::with_raw`, which waits for a
  published DixScript that has the section and, ideally, a public entry that takes bytes.
- **`face`, `metrics`, `missing_glyph`**: no field in `FontDef` yet (`docs/mid-text.md`, section `defs.rs`, "Not built").
- **Spans on screen.** The lowering of resolved spans to paint items is the next slice (`docs/mid-text.md`, "Not built yet").
- **The editor using more than one font.** Since 2026-12-19 the Android host reads `assets/fonts/fonts.mdix` and loads the three DejaVu
  fonts through `mid_cpu_text_load_fonts` (`docs/mid-paint-cpu-ffi.md`), but the editor's own text still draws in font 0, so the bold and
  italic partners are loaded and not yet used there; the spans path (`mid-ui-text`) is what uses them. The APK carries the file and the
  fonts because the build script copies the whole `assets` folder.
- **The import command** (`mid font import`, reading a `.ttf` and writing its `.mdix` definition) and the per-asset `.mdix`
  file of the asset-meta decision.
- **A 32-bit run** of this crate (the CI job exists and has not run).

## Verification status

- **Tests (2026-12-11, `load_with`):** `tests/load.rs` has 18 tests, all pass. [run]
- **Tests:** 75 pass on x86_64, rustc 1.97.1 (12 and 8 end to end, 14 load, 5 payload, 20 read of fonts, 16 read of styles and
  spans); the crate also builds and tests with `--no-default-features` (the end-to-end files are compiled out). [run]
- **Clippy:** clean with `--all-targets --no-deps -- -D warnings`. [run]
- **Mutants:** 39 hand-made mutants (the empty, null and type checks; both sources; the order of events and of fallbacks;
  every path rule; each line-break and size rule of `raw_payload`; the base directory; sorted fields; the general key), run by
  editing the source and running the whole suite, with the sources restored and compared byte for byte after. Three survived on
  their first run, all about the order of the events of bad list entries (two bad `fallbacks` entries of different kinds, and
  bad `general_fallbacks` entries after events of the fonts list); the tests `bad_general_entries_come_after_the_events_of_the_fonts_list_in_order`
  and `a_bad_fallback_entry_is_left_out_by_place_and_the_others_stay` now pin them, and all 39 are caught. Three edits of the first
  batch were not mutants (one changed nothing, two did not compile because an array length is part of its type) and were redone
  correctly. [run]
- **Mutants of the styles and spans reader:** 16 hand-made (the color parser's alpha, length and digit check; numbers read as
  zero; an empty id; unknown fields of both kinds; the field lists; flags; bad colors; the style and span keys the adapter
  loads), all caught on the first run. [run]
- **wasm32:** `cargo check --target wasm32-unknown-unknown` passes with and without the `dixscript` feature. Checked, not run;
  a page has no file system, so `source_ref` fonts can only come through `with_raw` there. [run]
- **Not run:** the new workflow on CI, a 32-bit build or the phone, rustc 1.75 (the published `dixscript` needs 1.85), and any use
  of the crate by the host.

## CI and Workflows

- `.github/workflows/mid-text-mdix-test.yml`: `workflow_dispatch` only, like the other crates. Job `run-tests` builds, runs
  clippy and the tests on stable, then the tests with `--no-default-features`. Job `tests-32-bit` is informational (i686,
  `continue-on-error`). Job `wasm32-check` checks the wasm32 build with and without the `dixscript` feature.

## Fixes and Problems

### `dix.rs`

- The first end-to-end test of "a source DixScript refuses" used an unterminated data section, which DixScript 1.0.0 does not
  refuse: it returns an empty data set. Found by the first run on 2026-12-09. The test was replaced by five sources the
  compiler really refuses, and the silent cases became their own test and the `NoFontsList` message.

### `read.rs`

- A plain key after the `fonts::` list gives no error and no data (`general_fallbacks` first was the working order in the
  research sketch's own file). Found while probing the real compiler on 2026-12-09; the file format puts plain keys first, and
  the reader reports `NoFontsList` for a file that comes out empty.
- Test gaps found by mutants: the order of the events of bad general entries after those of the fonts list, and of two bad
  `fallbacks` entries of different kinds, were not pinned.
