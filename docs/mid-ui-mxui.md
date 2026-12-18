# mid-ui-mxui

## Overview

Loads `.mxui` files, which are DixScript v1.0.0 documents whose `root` entry
describes a widget tree, into a `mid_ui::Tree`. Generic over `f32` and `f64`.
Besides the tree it returns the node names, and the `kind`, `text` and binding
declarations each node carried, for later layers (text, widgets, data binding)
to use.

## Decisions

- **Two layers.** The schema reader (`load.rs`) works on a source-neutral
  `MxValue` tree and depends only on `mid-ui`. The DixScript adapter (`dix.rs`)
  is behind the `dixscript` feature, on by default. Reasons: the reader is fully
  testable without running DixScript, moving to DixScript 2.0 touches one
  module, and a host can build `MxValue` trees by hand.
- **`dixscript = "1.0.0"` with `default-features = false`.** That drops
  cloud-import (reqwest, tokio), rayon, toml and the DLM/encryption modules,
  none of which a UI loader uses. `load_from_str` is not feature-gated.
- **No `@IMPORTS` for shared enums.** In 1.0.0 imports resolve through
  `std::fs` (relative to the importing file) or cloud URLs, there is no
  `res://` scheme, and a browser has no file system. So every `.mxui` file
  declares its own enums. The reader requires the names `UiAnchor` and `UiFlow`
  for those two fields and accepts any enum for `kind`. Repeating the enum
  block per file is the cost; an import provider (DixScript 2.0 or an upstream
  hook) would remove it.
- **Enums arrive as integers, and are decoded through the file's own enums.**
  DixScript resolves an enum value that is passed as a QuickFunc argument to a
  plain integer (its loader says so in `Runtime/loader.rs`: only a bare
  `Enum.FIELD` at a data position stays an enum value). A file written with
  QuickFuncs therefore gives the reader `anchor = 4`, not `UiAnchor.Center`.
  `DixData.enums` carries every declared enum with its values, so the adapter
  passes those as `EnumTables` and `build_with` turns an integer back into a
  variant name. The reader accepts both forms in the same file. An integer
  needs its enum declared in the file (`UiAnchor`, `UiFlow`, `UiKind`);
  otherwise the error is `EnumNotDeclared`.
- **Strict fields.** An unknown field on a node is an error at its own path,
  so `widht` is caught instead of silently ignored.
- **`align` is a node's text position, as an anchor (2026-12-18).** It takes the same `UiAnchor` enum as `anchor` (nine places), kept in
  `NodeMeta::align` and read by the host; `anchor` places a node's children, `align` places its own text, and neither changes the other.
  The loader decides nothing about what `kind` means; `mid-ui-text` centers a `Button` that has no `align`. Tested in `tests/build.rs`
  (all nine anchors, separate from `anchor`, wrong enum, unknown variant, not an enum).
- **`width = "fit"` (2026-12-11).** A text leaf has to size to its text, and a size could be only a number or `{ fill = weight }`.
  `"fit"` is `Sizing::Fit` on either axis; any other string is `BadSizing`, and a value of another type is a wrong type that
  names all three forms. Provisional: the spelling was chosen here, not by the maintainer. Tested in `tests/build.rs`.
- **A node names its styled spans by key (maintainer, 2026-12-10).** `spans = "hint"` keeps the string `hint` in `NodeMeta::spans`
  and the loader reads nothing else: the list `hint::` of `{ text, style }` records is in the same file, read by `mid-text-mdix`
  (`docs/mid-text-mdix.md`), and a key the file does not have is an event of that crate for that key, not an error here. The
  key, not an inline list, so several nodes can share one list and a node stays one line. A node with both `text` and `spans` is
  an error at its `spans` path (`MxErrorKind::TextAndSpans`, a new variant of a `non_exhaustive` enum): which one to draw would
  be a guess. Tested on hand-built trees (`tests/build.rs`) and on a real file (`tests/combined_mdix.rs`) [run].
- **`kind`, `text`, `spans`, `bind` are metadata only.** The core draws no text and has
  no widget behavior yet; the loader keeps what the file says.
- **Binding keys are FNV-1a 32 hashes** of the name (`BindKey::of`, usable in
  `const`), computed at load. Two different names that hash alike are rejected
  at load rather than silently merged; the same name on many nodes is fine.
- **Object fields are sorted by name** in the adapter because DixScript hands
  objects back as a hash map. Order that matters (children) lives in arrays,
  which keep file order.
- **Numbers.** Ints and floats of any width become `i64`/`f64` and then the
  target scalar. A `1.5f` literal is a DixScript `f32` and widens exactly to
  `f64`; f64 users should write plain decimals, which DixScript reads as
  `f64`.
- **`build` is iterative.** Nesting depth in a file never grows the call stack
  (tested at 50,000 levels on a 128 KiB stack), and error paths are rebuilt
  from parent links only when an error happens, so a deep file is not
  quadratic. `from_dix`, the adapter's value conversion, is recursive, and
  its depth is bounded by what the DixScript parser accepts.

- **One format: `.mdix` (maintainer, 2026-12-10).** The UI tree, the fonts, the styles and the styled text are all `.mdix`;
  there is no second file format, and a file may hold any of them (`mid-text-mdix` reads the `fonts::` and `styles::` lists and
  span lists, this crate reads `root::`, `docs/mid-text-mdix.md`). `.mxui` is the name this crate's fixtures and examples
  still carry, and what to do with the name and the extension is not settled. Each reader takes its own keys and ignores the
  others, and the span QuickFuncs go in the same `@QUICKFUNCS` section as the node ones. Checked on the published DixScript
  1.0.0 with the real fixture and the text groups before and after `root::` (`tests/combined_mdix.rs`, below) [run]. The same
  rule as for fonts holds: a plain `key = value` after a group array makes DixScript drop the whole data section without an
  error, so plain keys come first. Each reader loads the source on its own, so a file read by both is parsed twice;
  one parse shared by the readers is not built. The node's `text` is still a plain string: `mxui` does not read spans or
  styles itself: a node names its spans by key (below), and measuring and drawing them is not built.

## The `.mxui` schema

`root` is one node: either a group array (`root::`) with exactly one item, or a
table. A node is an object; every field is optional.

| Field | Value |
|---|---|
| `id` | string; unique in the file |
| `kind` | an enum value of any type, or an integer decoded as `UiKind` (metadata) |
| `text` | string (metadata): plain text |
| `align` | `UiAnchor` value (metadata): where the node's text sits in its content box (2026-12-18); left out, the host decides by `kind` |
| `spans` | string (metadata): the key of a list of styled spans in the same file; a node has `text` or `spans`, not both |
| `bind` | string binding key (metadata, hashed) |
| `anchor` | `UiAnchor` value, or its integer |
| `flow` | `UiFlow` value (`Stack`, `Row`, `Column`), or its integer |
| `width`, `height` | number (fixed), `"fit"` (as big as the content) or `{ fill = weight }` |
| `margin`, `padding` | number, `[h, v]` or `[left, top, right, bottom]` |
| `gap` | number |
| `visible`, `interactive`, `clip` | bool |
| `background` | hex color: `#RGB`, `#RGBA`, `#RRGGBB`, `#RRGGBBAA` |
| `radius` | number |
| `children` | array of nodes, in paint order |

`tests/fixtures/real.mxui` is the full example (top bar, centered pause menu,
corner hint); `examples/hud.mxui` is the small one, and `examples/text.mxui` (2026-12-11) shows styled text: the font, the styles and the
spans in the same file as the tree, drawn by the engine in the playground (`docs/mid-ui-wasm.md`). Both use three QuickFuncs
(`fill`, `box`, `leaf`) to keep each node to one line. QuickFuncs are only
convenience: a node is just an object, however it was produced.

## Modules

### `lib.rs`
Crate docs and re-exports.

### `value.rs`
`MxValue` (null, bool, int, float, string, color, enum, array, object) with
small constructors and `type_name`/`as_f64`.

### `bind.rs`
`BindKey`, the const FNV-1a 32 hash.
**Tests:** `tests/build.rs` checks the published reference values (`""`,
`"a"`, `"foobar"`) and the const form.

### `error.rs`
`MxError { path, kind }` and `MxErrorKind`, with paths like
`root.children[2].children[1].margin`. `Display` and `std::error::Error`.

### `load.rs`
`build::<R>(&MxValue) -> Result<Loaded<R>, MxError>`, `Loaded` (`tree`,
`names`, `meta`), `NodeMeta`, `Bind`, `EnumRef`, plus `build_with` and
`EnumTables` for decoding integer enums. Reads each field, rejects unknown
ones, checks id uniqueness and bind-key collisions, adds children in file
order.
**Tests:** `tests/build.rs`, 29 tests (8 of them for integer enum decoding): structure and order, every style field,
layout of a loaded tree, f32/f64 agreement, 50,000-deep file on a tiny stack,
metadata, bind keys and collisions, duplicate ids, sizing/insets/color/enum
forms and every error kind with its path.

### `dix.rs` (feature `dixscript`)
`from_dix` (`DixValue` to `MxValue`), `enum_tables` (the file's declared
enums), `parse_str` (source to root value plus enum tables, no tree) and
`load_str::<R>(&str)`, which is `parse_str` followed by `build_with`. Dates,
timestamps, blobs and regexes become strings so they fail as type errors where
used. Imports in the source resolve through the file system, so keep files
self-contained, especially on wasm.
**Tests:** `tests/dixscript_e2e.rs` (11 tests) loads the fixture files below
through the real parser and holds them to the same assertions as their
hand-built twins.
`tests/combined_mdix.rs` (6 tests, dev-dependencies on `mid-text` and `mid-text-mdix`) reads the real fixture with the span
QuickFuncs, `fonts::`, `styles::` and a `hint::` span list added, with the text groups after and before `root::`: the tree
is the same as without them (node count, ids, text of every node), the fonts and styles and spans read with no events, and
the spans spell the words of the fixture's own `hint` node. A fourth test reads the fixture with no text data through the
text readers, which report the missing lists and do not fail. The first two tests were seen to fail when a plain key was
added after the text groups, and pass again without it [run]. Two more read a node with `spans = "hint"` from a real
file with the QuickFuncs of the fixture's kind and find the list by the key in the node, and report a key the file does not have
as an event for that key.

## Test fixtures

Real `.mxui` files live in `tests/fixtures/` (and `examples/hud.mxui`):

| File | What it exercises |
|---|---|
| `real.mxui` | a realistic screen: nested containers, row and column flow, fill weights, padding/margin, backgrounds, radius, clip, kinds, text, bindings, interactivity (laid out at 800x600) |
| `row_weights.mxui` | a fixed child beside fill weights 1:3 (250x100), and a fully transparent `#0000` background |
| `minimal_table.mxui` | `root` as a plain table with an enum property, no QuickFuncs (200x100) |
| `bad_field.mxui` | a typo'd field name, must fail at `root.widht` |
| `wrong_enum.mxui` | a `UiFlow` value given to `anchor`, must fail at `root.anchor` |
| `no_root.mxui` | valid DixScript with no `root`, must fail with `MissingRoot` |

Each loadable fixture has a hand-built `MxValue` twin and one assertion function
in `tests/common/mod.rs`. `tests/expectations.rs` runs the twins through the
schema reader, which checks every expected rectangle, hit result and draw
command without DixScript; `tests/dixscript_e2e.rs` loads the real file and
must meet the same assertions, so the numbers are verified in one place and
the e2e run only has to prove the parse path. `expectations.rs` also checks the
fixture text for the writing guide's most common mistakes (signature comment
first, balanced brackets, `features` listing every gated section, known enum
variants), so a bad file fails without a parser.

The fixtures pass enums into QuickFuncs as `<enum>` typed arguments, which is
the pattern DixScript's own tests show, and root tables set enums with
`name<enum> = Type.Variant`. An enum literal written directly inside a
QuickFunc's returned object is avoided because no test or guide example shows
it. The twins mirror what DixScript really returns: integers for QuickFunc
arguments (`as_int`) and enum values for table properties (`as_enum`), and a
test checks that both forms build the same tree.

The playground page (`docs/mid-ui-wasm.md`) loads these same files.

## Not built yet

Hot reload (the watcher belongs to the host; dixscript ships a native
`HotReloadWatcher`), file loading helpers, a theme/token system, shared enum
files (see Decisions), widget behavior for `kind`, events, text and image
nodes, and a loader for DixScript 2.0. Also: nodes that use `mid-text` (measure the text and draw its spans: the node names them
by key, `spans`, since 2026-12-10, and nothing yet measures or draws them), and a single parse shared by the readers of one
file. The `.mxui` name stays (maintainer, 2026-12-10: the name does not matter as long as the content is `.mdix` with the
right schema).

## Verification status

- One file for both readers: 6 tests in `tests/combined_mdix.rs` pass (rustc 1.97.1 sandbox, published `dixscript` 1.0.0) [run].
- Schema reader: 29 tests plus 9 fixture-expectation tests pass (rustc 1.97.1
  sandbox), and 18 hand-made mutants (12 on the reader, 6 on enum decoding) (child order, field targets, hash variant,
  short-color digits, shared bind names, duplicate ids, inset order, unknown
  fields, path order, fill weight) were each caught.
- DixScript adapter: **type-checked, and exercised once in a browser by the
  playground, but never run by the test suite in the authoring environment**
  (DixScript-Rust is not executed there). What that browser run showed: the
  playground loaded `real.mxui` through DixScript compiled to wasm, so parsing
  and QuickFunc evaluation succeeded, `root` came back as a one-item array of
  objects, and an enum argument came back as an integer (which is how the
  decoding above was found). Still assumed, not observed: a table property with
  an enum (`anchor<enum> = ...`) stays an enum value inside the aggregate
  `root` object; hex literals such as `#0000` survive as arguments; and
  `@DATA(` alone is a source error. `tests/dixscript_e2e.rs` has tests that
  state the enum behavior explicitly, and prints the raw parser output when a
  fixture fails to load.
- wasm: `cargo check -p mid-ui-mxui --target wasm32-unknown-unknown` passes with
  and without the `dixscript` feature. DixScript 1.0.0 itself targets wasm32: its
  manifest enables `getrandom`'s `js` feature on that target and uses `web-time`.
  Sizes of the built module are in `docs/mid-ui-wasm.md`.

## CI and Workflows

- `.github/workflows/mid-ui-mxui-test.yml`: `workflow_dispatch` only. Job
  `reader-tests` runs the reader tests without the DixScript feature (and
  clippy, `continue-on-error`). Job `dixscript-e2e` runs the whole suite with
  the feature on, including the e2e file. Job `wasm32-check` checks both
  feature settings. Cache keys are scoped to this crate and the runner OS and
  `~/.cargo/bin/` is not cached.

## Fixes and Problems

### Path building was quadratic in nesting depth
The first version of `load.rs` formatted a full path string for every node.
For a file nested N levels deep that is O(N squared) in time and copying.
Replaced with parent links and a `render` that runs only when an error needs a
path.

### A wrong claim about wasm randomness
An earlier version of this file said `getrandom` 0.2 had no browser backend
enabled for the dixscript feature. That was wrong: dixscript's own manifest
enables the `js` feature on wasm32, and mdix-wasm does the same. Corrected in
Verification status.

### An unverified DixScript pattern removed from the examples
The first `hud.mxui` wrote `kind = UiKind.Panel` inside a QuickFunc's returned
object. No dixscript test or guide example shows an enum literal there, only
enums passed in as typed arguments, so the examples and fixtures now use the
shown pattern.

### Enum values passed to a QuickFunc arrive as integers
The reader first insisted on real enum values, and the first browser run of
`real.mxui` failed with `root.anchor: expected enum, found int`. I had read
DixScript's tests and `DixValue`, which has an `Enum` variant, but not the
value-resolution stage that turns QuickFunc arguments into integers; the
loader's own comments describe it. Fixed by decoding integers through the
file's declared enums (`EnumTables`, `build_with`, `parse_str`), keeping real
enum values working, adding tests for both forms, and making the e2e and
playground failures print what the parser returned.

### `dixscript_e2e`: `missing_root_and_broken_source_are_distinct_errors` failed (found 2026-11-26, fixed 2026-12-10)

On an untouched clone of `main`, in the sandbox (rustc 1.97.1, the published `dixscript` 1.0.0), the test passed 9 of 10 and
failed here: the assertion at line 121 expected the source `@DATA(` to come back as `MxErrorKind::Source(_)`. Cause, found
2026-12-10 while building `mid-text-mdix` [run]: DixScript 1.0.0 does not refuse an unterminated data section (or an
unterminated string, or a plain key after a group array): it returns an empty data set and no error, so the loader found no
`root` and answered `MissingRoot`. The loader was right; the test's example of a broken source was not. The test now uses
`hello` (text outside a section, which DixScript does refuse with "Expected section keyword"), and a new test,
`an_unterminated_data_section_reads_as_empty_and_is_a_missing_root`, pins the other behavior.

### `tests/common/mod.rs`: clippy `type_complexity` (found and fixed 2026-12-10)

`cargo clippy -p mid-ui-mxui --all-targets -- -D warnings` stopped on the tuple type of `assert_rects`; a `RectTuple` alias fixes it.
