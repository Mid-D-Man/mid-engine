# mid-ui-wasm

## Overview

The browser playground for `mid-ui`: a page where a `.mxui` file is edited,
loaded, laid out and painted, with every step except putting pixels on the page
running in WebAssembly. Since 2026-12-11 there are two ways to paint: the Canvas 2D
path (the page draws the draw list and the browser draws the text) and the
engine's own (the wasm module measures the text with `mid-text`, draws the whole
picture, glyphs included, with the CPU backend, and the page blits the pixels).
Three pieces:

- `web/mid-ui-wasm/`: a thin wasm-bindgen wrapper over `mid-ui`, `mid-ui-mxui`
  and `mid-ui-text`, built the way msx's `web/msx-wasm` is.
- `web/ui/index.html` and `web/ui/render.js`: the page and its two paint paths,
  published at `/ui/` by Deploy Site.
- The example files the page offers are the real fixtures from
  `crates/mid-ui-mxui/` (see `docs/mid-ui-mxui.md`), copied into the site
  at deploy time, so the playground and the tests never drift apart.

## Decisions

- **Standalone crate.** `web/mid-ui-wasm` has its own `[workspace]`, so it
  needs no change to the root `Cargo.toml` and its `cdylib` stays out of the
  engine's workspace-wide builds. Every cargo command for it runs inside that
  directory.
- **Logic is separate from bindings.** All behavior lives in `logic.rs` with no
  wasm-bindgen types, so it is tested natively; `lib.rs` is only the
  `#[wasm_bindgen]` shims. The `dixscript` feature (default on) gates the one
  constructor that parses source, so the logic tests run without DixScript.
- **JSON across the boundary, written by hand.** The draw list and node
  description cross as JSON strings built without serde, so the shipped module
  carries no JSON dependency. serde_json is a dev-dependency used only to check
  that the output parses.
- **The draw list is the only paint input.** `render.js` consumes it exactly
  as a raylib or software backend would. Since 2026-12-11 the draw list carries
  a `Content` command for a leaf's text (its place, not its glyphs). On the
  Canvas 2D path the page still draws each node's `text` itself, on top, as a
  stand-in; do not read that as evidence of the engine's text. The engine path is
  the one that shows it.
- **Two paint paths, the engine's first (maintainer, 2026-12-10).** With the
  checkbox on and fonts available the wasm module returns the finished picture
  and the page only puts it on the canvas. With the checkbox off, or when
  anything about the text fails (no `fonts::` list, a font that did not
  download, bytes that are not a font), the page paints with Canvas 2D and says
  why under "Engine text". The page never fails because of text.
- **The page fetches the fonts; the module never does (maintainer, 2026-12-11:
  "whichever gives the most flexibility").** The file says which fonts it wants
  (`source_ref` paths or `source_raw` block ids; `font_needs_json`), the page
  fetches each name (`fontUrl` in `render.js`: a name with a dot or slash is a
  path under the page, any other is `fonts/<name>.ttf`; a name that goes up a
  directory is refused) and hands the bytes over by that name (`set_font`). So a
  font can change without rebuilding the wasm, any `.ttf` the site serves works,
  and nothing about 750 KB of font sits in the module. The cost is a request per
  font, cached by name for the session. The same file works unchanged with the
  Android host, which supplies the same names from its own files
  (`FontFile::load_with` in `mid-text-mdix`).
- **The picture crosses as straight RGBA bytes.** The CPU backend's surface is
  premultiplied; `ImageData` is straight, so the module un-premultiplies (a pixel
  of no alpha is left alone, full alpha is unchanged). The picture is drawn on a
  transparent background, so the page's checkerboard shows through as it does on
  the Canvas 2D path. The hover outline is drawn by the page over the pixels.
- **Bold and italic are partner fonts, served by the page (2026-12-18).** The `text.mxui` example names three DejaVu fonts (regular, bold,
  oblique) and gives the regular one `bold` and `italic` partners; a style with `bold = true` or `italic = true` draws in the partner. The
  regular font is the Android app's asset and the other two are `web/ui/fonts/`; Deploy Site copies all three, with the license, into
  `dist/ui/fonts/`, and the page fetches each by the name in the file. That is three font downloads of about 2 MB together on first
  load. The bold-italic combination has no font (`DejaVuSans-BoldOblique` is not served) and keeps the bold with a reported event.
- **Text alignment and buttons (2026-12-18).** The example has a centered quote (`align = UiAnchor.Top`, so each line is centered) and a
  `Button` that is centered without saying so. The Canvas 2D path already centered button text; the two now agree on buttons.
- **Layout uses the text once it is built.** After `build_text` the solver is
  given the book as its text measure, whichever way the page paints, so a `"fit"`
  leaf is as big as its engine text even when the browser draws the words. With
  no text built a `"fit"` leaf has no size.
- **Painting is pure.** `render.js` exports functions over a canvas context,
  so they are tested in node against a recording fake.
- **Degrades gracefully.** In Deploy Site the wasm steps are
  `continue-on-error` and the assemble step tolerates a missing package; the
  page then shows a message instead of breaking the site.

## Modules

### `logic.rs`
`Core` (layout, draw list and node description as JSON, `hit_name`,
`claims_pointer`, `node_count`; and since 2026-12-11 `build_text`, `has_text`,
`render_rgba`, `render_info_json`), `json_string`, `draw_list_json`,
`describe_json`.

- Draw list JSON: `{"t":"fill","x","y","w","h","r","c":[r,g,b,a]}`,
  `{"t":"clip","x","y","w","h"}`, `{"t":"pop"}`, `{"t":"content","k","x","y","w","h"}`
  (the key of a leaf's text and its content box); an unknown command becomes
  `{"t":"unknown"}` because `DrawCmd` is `#[non_exhaustive]`.
- Node description JSON: nodes in paint order with `depth`, `id`, `kind`
  (`"Type.Variant"`), `text`, `bind`, rectangle, `visible`, `interactive`;
  undeclared fields are `null`.
- NaN and infinity are written as `0`, so the JSON always parses.
- `hit_name` returns `None` for no hit and `"(unnamed)"` for a hit on a node
  without an `id`.

**Tests:** `tests/logic.rs`, 13 tests, parsing the JSON with serde_json:
escaping, draw list shape, non-finite numbers, empty list, node description
and ordering, nesting depth, hit names, pointer claims, relayout, the content
command's JSON, `unpremultiply` over eight pixels, and no picture without text.

### `text.rs`
The playground's text, with no wasm-bindgen types: `font_needs` (the fonts a file
asks for, with the names to answer to) and `font_needs_json`, `build_text`
(loads the fonts with the bytes the page fetched through `FontFile::load_with`,
reads the styles and spans, and attaches the content to the tree; an error when
no font loaded, and every other problem is a line of text), `TextState` (the
book, the backend's glyph cache, the lines, the last picture's numbers),
`render_rgba` (the draw list, `TextBook::paint`, the CPU backend, then straight
alpha; `None` for a side of 0 or above 4096) and `unpremultiply`. `build_text` and
`font_needs` exist only with the `dixscript` feature; the first font that
loads is the base font, text is 14 pixels and `#e6edf3` until a style says otherwise.

**Tests:** `tests/text.rs`, 15 tests with the real DejaVu fonts (regular, bold, oblique) and real files; since 2026-12-18 the shipped example
test checks the button's label is centered (margins within 2 pixels) and the quote's last line is centered while the paragraph's is not, and
two new tests prove bold is wider with at least 15% more ink and the oblique has the same advances and a different picture, and that a style
asking for bold with no bold font keeps its font and says so. The earlier ones:
what a file asks for by raw block and by path; the solver told text has no size
before and its real size after; the picture checked pixel by pixel (the panel's
color, transparency outside it, base and styled text colors, exactly 23 glyphs
for "Hello" and "Press Esc to pause"); the same layout drawing the same picture;
an opaque background; sides out of range; a font the page did not fetch, bytes
that are not a font, no `fonts` list and an empty one; a node naming a list the
file lacks; and **the shipped `text.mxui` example** (it builds with no problems,
its paragraph wraps in 380 pixels, the column keeps its order inside the panel's
padding, and the color of every style appears in the picture).

### `lib.rs`
`Playground` (constructor from source, `layout`, `draw_list_json`,
`describe_json`, `hit_name`, `claims_pointer`, `node_count`; and for text
`font_needs_json`, `set_font`, `build_text`, `has_text`, `render_rgba`,
`render_info_json`), `debug_value`
(what the parser returned for a source, even when it then fails to load) and
the panic hook. Loading errors are thrown as a message carrying the path of the
problem; the page shows `debug_value` under it. `build_text` throws when no font
loaded; `render_rgba` returns nothing when no text was built or a side is out
of range.

### `render.js`
`paint`, `paintDrawList`, `paintLabels`, `paintOutline`, `roundedRectPath`,
`cssColor`, `toViewport`, and since 2026-12-11 `paintEngine` (puts the engine's
bytes on the canvas through `createImageData` and `putImageData`, then the hover
outline; refuses bytes that are not `width * height * 4` and draws nothing, so the
caller can fall back) and `fontUrl`. Clip pushes and pops stay balanced even for
an unbalanced list. Rounded-rectangle radii are clamped to half the shorter side.

**Tests:** `web/ui/render.test.mjs`, 16 tests with `node --test`.

### `index.html`
Example picker (with `text.mxui` since 2026-12-11), viewport size, the "Engine
text (CPU backend)" checkbox, a source editor that reloads 300 ms after the last
keystroke, the canvas, a pointer readout (hit node, whether the UI claims the
pointer), a node list and an "Engine text" panel with what building the text
reported. A reload that is overtaken by a newer edit while fonts download is
dropped. Not tested in a browser; there is none in the authoring environment.

Two differences to expect between the paths: the engine's text is left aligned at
the top of its box, where the Canvas 2D path centers button text; and a node with
`spans` has no `text`, so the Canvas 2D path draws nothing for it.

## Size

Release build of the wrapper, raw `wasm32-unknown-unknown` output before
wasm-bindgen and wasm-opt (`opt-level = "s"`, `lto = true`):

| Build | Before 2026-12-11 | With the text stack (2026-12-11) |
|---|---|---|
| default (with DixScript) | 3,740,209 bytes raw, 964,789 gzip -9 | 3,959,976 bytes raw, 1,028,041 gzip -9 |
| `--no-default-features` (reader only, no parser) | 103,657 bytes raw | 199,895 bytes raw, 66,735 gzip -9 |

After the wasm-bindgen CLI the default module is 3,383,902 bytes raw. [run]

DixScript is almost all of the size. The text stack (`mid-text`, `mid-ui-text`, the
CPU backend and the rasterizer) adds about 220 KB raw to the default module (6%) and
about 96 KB to the one without a parser. No font is in the module: the page
fetches it, as the first decision says. A game that ships a pre-built tree and
needs no parser at runtime would stay near the second column.

## Not built yet

Alignment and widgets (centered buttons), a base size and color chosen on the
page, bold and italic fonts in the example (only DejaVuSans is served),
image nodes, touch and keyboard input on the page, an in-page error location marker, links to `/ui/` from the other pages'
navigation (only this page lists itself), and an ECS-driven variant.

## Verification status

Sandbox, rustc 1.97.1, node 22 and wasm-bindgen 0.2.130:

- **The wasm module was run for the first time on 2026-12-11**, from Node: the release module built with
  `cargo build --release --target wasm32-unknown-unknown`, wrapped with the wasm-bindgen CLI (`--target nodejs`) and
  called like the page calls it. Fonts went in by name, the text was built from the shipped `text.mxui`, the solver was told
  the text's size, and 233 glyphs were drawn in about 10 ms to a 420 by 240 picture, which was written out as a PNG and
  looked at: the heading, the key span underlined in orange, a highlight behind "several", a struck word, a paragraph
  wrapped in 380 pixels. [run]
- **That run found a bug** the native tests had not: leaves that size themselves to their text wrapped onto two lines
  ("Engine text", the footer), because padding added to the measured width and taken off again came back an ulp narrower.
  Fixed in `mid-text` (`docs/mid-text.md`, section `layout.rs`); the playground tests and the smoke test now pin one-line
  heights. [run]
- **Tests:** 13 Rust logic tests and 13 text tests pass with DixScript, and the 13 logic tests without; 16 node render tests;
  and `web/ui/wasm.smoke.test.mjs`, 6 tests of the real module's exports (now with all three fonts and the 420 by 330 example: 7 nodes, the button in its color) (the only ones that run them), which pass against the
  module built here and skip without `MID_UI_WASM_PKG`. [run]
- **Mutants:** 27 of the playground's text code, `Core` and the exports, and 7 of `mid-text`'s wrap slack. Four of the 27 were
  first missed: the `dropped` count and the comma between two fonts (native tests added), and two exports in `lib.rs` that native
  tests cannot reach (`set_font`'s name and the transparent background); the smoke test catches those two, shown by rebuilding the
  module with each broken. A test with a translucent panel was added before the run, since the opaque test file cannot tell
  premultiplied from straight alpha; one mutant (a missing cap) did not compile and was redone. The smoke test also fails on a
  module built without the wrap slack, which is the original bug. [run]
- `cargo check --target wasm32-unknown-unknown` passes with and without the `dixscript` feature.
- **2026-12-18:** the release module was rebuilt and the new example run from Node (340 glyphs, 16 ms) and the picture looked at: bold
  heading, adjacent bold and italic, centered quote, centered Play button. Not yet seen in a browser; the mutants of the new code were not run.
- **Seen in a browser on 2026-12-15, on the phone** (a screenshot of the deployed `/ui/` in Firefox on the Galaxy A13, after the
  Deploy Site run that carried this change): `text.mxui` is offered and drawn by the engine, the page says "Engine text: on
  (233 glyphs drawn)" and "text by the engine", and the node list holds the same rectangles as the Node run to the decimal
  (`heading` 136.1 by 34.1, `hint` 138.3 by 24.3, `body` 380 by 73.2, `footer` 288.4 by 21.9). So the font fetching, the
  default of the toggle, the generated `--target web` glue, `wasm-pack`, the Deploy Site wiring (the example and the font are
  served) and the `ImageData` blit work in a real browser, and the module computes the same layout and the same glyph count
  there as on x86_64. [phone]
- **Still not seen:** the checkbox off (the Canvas 2D path with this example), the hover outline over the engine's picture, the
  other examples in a browser, a viewport change and an edit reloading the text, and any desktop browser. The picture is drawn
  at one pixel per CSS pixel, so on a high-density screen it is scaled up by the browser; whether that looks soft was not judged
  from a screenshot. `render.js`'s `paintEngine` is tested against a recording fake of the 2D context.

## CI and Workflows

- `.github/workflows/mid-ui-wasm-test.yml`: `workflow_dispatch` only. Job
  `logic-tests` runs the native Rust tests without DixScript, then with it (the text
  path: a real file and the real font), and the node render tests. Job `wasm-build`
  builds the package with wasm-pack, reports its raw and gzip sizes to the step
  summary, builds the same module for Node and runs `wasm.smoke.test.mjs` against
  it, and uploads the package.
- `.github/workflows/deploy-site.yml`: new steps install wasm-pack, build
  `web/mid-ui-wasm`, run the node render tests, and the assemble step copies
  the page, the example files (including `text.mxui` since 2026-12-11) and the
  package into `dist/ui/`, and the font the text example asks for with its license
  (`apps/editor-android/assets/fonts/DejaVuSans.ttf` and `DejaVu-LICENSE.txt` into
  `dist/ui/fonts/`). All three new steps are `continue-on-error`.

## Fixes and Problems

### First browser run failed on enum values
The playground showed `root.anchor: expected enum, found int` for every
example. The cause was in `mid-ui-mxui` (see its "Fixes and Problems"), not in
the wasm wrapper. The wrapper now exports `debug_value` and the page shows it
under a load error so the next mismatch is readable at once.
