# mid-ui: where it stands, and the road to an editor on its own UI

Status: **kept current**. First written 2026-11-25, at the end of the research phase; last updated 2026-12-06 (A4 text, C interface; text assets research). The plan is in
`docs/mid-ui-roadmap.md`; this document says what exists, what does not, and what to do next. Evidence tags
as in the roadmap: **[src]**, **[doc]**, **[gap]**, **[run]**, *reasoned*.

## 0. The short answer

`mid-ui` is a small, tested core (layout, hit testing, a draw list) with a DixScript loader beside it. It has
no text, no events, no widgets and no renderer of its own. The editor does not paint through it: it lays
out four regions with `mid-ui`, converts to its own paint list and has a C host (raylib) draw that. The plan
is to paint through backend crates in this repository, CPU first, with text and input written here, and to
move the editor onto that stack. The research is finished and Decisions 14 to 17 are recorded; no code of
the new stack has been written. The first piece of evidence the plan needs, the world-backed editor on the
phone, has not been collected.

## 1. What exists

| Piece | State |
|---|---|
| `mid-ui` | 1,018 lines in eight files: an arena `Tree`, `layout::compute`, `hit_test`, `build_draw_list`; generic over `f32` and `f64`; no recursion; 62 tests and 12 hand-made mutants caught; `cargo check` for `wasm32` passes; does not build on Rust 1.75 because of `mid-math` [doc] |
| `mid-ui-mxui` | 801 lines: a DixScript loader into a tree with strict fields, error paths and binding keys kept as metadata; 29 reader tests plus 9 fixture tests and 8 end-to-end tests; 18 mutants caught [doc] |
| `mid-ui-text` | built 2026-12-11 (`docs/mid-ui-text.md`): the glue of the UI tree, `mid-text` and the CPU backend: a `TextBook` of spans behind the content keys that measures them for the solver and converts a draw list (with `DrawCmd::Content`) to a paint list with the text lowered in place; `attach` fills it from a loaded `.mdix` file; 28 tests, clippy clean, mutants caught [run]; not wired to the playground, not run on CI, wasm32, ARM or the phone |
| `mid-text-mdix` | built 2026-12-09 (`docs/mid-text-mdix.md`): reads the `fonts::` list of a `.mdix` file into `mid-text` font definitions and loads them, reporting what cannot be read or loaded; a source-neutral reader plus a DixScript 1.0.0 adapter; since 2026-12-10 also the `styles::` list and lists of `{ text, style }` spans (option A, QuickFuncs for the spans); 75 tests, clippy clean, mutants caught, wasm32 `cargo check` passes for the fonts part [run]; embedded `@RAW` fonts wait for a published DixScript with that section; not run on CI, 32-bit ARM or the phone, and no host uses it yet |
| `mid-ui-wasm` and `web/ui` | A browser playground that paints the draw list with Canvas 2D; 10 logic tests and 12 `node --test` tests [doc] |
| `mid-editor` | 4,304 lines on a real `mid-ecs` world: panels, reflection-driven inspector rows, hierarchy paging, play mode with snapshot and restore; 127 tests; its own paint list of five kinds, 36 bytes each [doc] |
| `mid-editor-ffi` | 302 lines, 8 tests: the C API the host calls [doc] |
| The C host | `apps/editor-android/main.c`, raylib 6.0, one font atlas loaded at 64 pixels and scaled at draw time [src] |
| On the phone | Only the earlier flat-scene editor ran on the Galaxy A13 4G (`armeabi-v7a`); at 5,000 cubes zoomed out it ran at 8.9 frames per second, and the host's rectangle submission, not the core, was the limit [doc]. The world-backed editor has not been built into an APK or run there |
| `mid-math` on 32-bit ARM | Scalar. NEON is aarch64 only [src] |
| `Color32` rounding | `div255_round`, `premultiply_rounded`, `blend_over_rounded`, `scale_alpha_rounded` and three C exports, added 2026-11-26 beside the truncating helpers; 9 tests (exhaustive where the input space is small) and 6 hand-made mutants caught [run] |
| The canvas app | A separate paint app on egui and `wgpu` (Vulkan) over `android-activity`, which runs smoothly on the phone by the maintainer's report; adapter and frame time unknown |
| Research | Six documents in `docs/research-ui-*.md` and the addenda in the ECS and UI comparisons |
| Decisions | 14 (backend crates, order of work), 15 (oracles, hinting, fonts, FFI and wasm), 16 (script scope), 17 (prefabs, node-model leaning) in `docs/roadmap.md` |

## 2. What the plan needs that does not exist

| Need | State | Slice |
|---|---|---|
| Written contracts: pixel format, paint list, text types, measure | written and answered 2026-11-26 as `docs/mid-ui-contracts.md`; proposed, with the five open points settled | B1 |
| Intrinsic, minimum and maximum sizes, wrap, lazy rows in the solver | built 2026-11-26 in `mid-ui`: `Fit`, limits, shrinking, aspect, text-driven sizes through a `Measure`, `LazyRows` as a pure function; 111 tests, 21 mutants caught [run]; not run on CI or the phone | A1 |
| A coverage rasterizer and blending | first slice built 2026-11-27 as the crate `mid-raster` (`docs/mid-raster.md`): path rasterizer with both fill rules, closed-form rectangles, rounded rectangles and lines as paths, a clip stack, sRGB and linear blending; 69 tests, 24 of 25 mutants caught (1 equivalent), `tiny-skia` oracle, same golden hashes on x86_64 and wasm32 [run]; not run on CI, ARM or the phone, speed not measured | A2 |
| A CPU backend with a C API and a wasm export | first slice built 2026-11-28 as `mid-paint-cpu` and `mid-paint-cpu-ffi` (`docs/mid-paint-cpu.md`): draws the editor's paint list with `mid-raster`, a one-call C ABI with a header, the same ABI as a wasm export driven from node; 106 tests across it and `mid-raster`, 18 mutants caught [run]; draws glyph runs since 2026-12-05 through the Rust API only (A4); 5.7 ms for the default editor scene and 10 ms for 5,000 cubes on one sandbox core, phone not run | A3 |
| Text: font reader, outlines, glyph masks, cache, measure | first slice built 2026-12-03 as `mid-text` (`docs/mid-text.md`): TrueType reader (cmap 4 and 12, hmtx, glyf with composites, kern), outlines, T1 shaping with kerning, line breaking and the four-method measure, no dependencies; matches Skrifa exactly on cmap, advances and outlines and is within 16 of 255 of fontdue and zeno on coverage; 37 tests, 18 mutants caught [run]; second slice built 2026-12-05 in `mid-paint-cpu` and `mid-raster` (`docs/mid-paint-cpu.md`, section `text.rs`): glyph masks through `mid-raster` (`Canvas::draw_mask`), a 4 MiB cache keyed by font, glyph, size and quarter pixel, glyph runs (kind 5) drawn from it, and the lowering pass from text items; 30 + 9 new tests, 34 of 37 mutants caught first time and the other three dealt with [run]; the C ABI (interface version 2, 2026-12-06) carries a text handle with fonts and the cache and a render call for text, and the wasm32 build draws the text scene to the x86_64 hash [run]; the host still draws its own text, nothing on the phone; the reader from a `.mdix` font list to definitions is built (`mid-text-mdix`, 2026-12-09) | A4 |
| Events, focus, scroll physics, touch inertia | tap, drag and pinch exist in the editor; the rest not started | A5 |
| Widget kit (eight pieces) | not started | A6 |
| `.mxui` v1: prefabs with inheritance, expressions, bindings | the loader exists without them | A7 |
| The ECS connection with change-driven invalidation | reflection rows exist in the editor; the rest not started | A8 |
| Hinting, system fonts, the soft keyboard helper | not started | A10 |
| A GPU backend | not started | A11 |

## 3. From source to a UI the editor owns, today and as it should be

**Today:** editor core, then `mid-ui` for four regions, then the editor's own paint list, then
`mid-editor-ffi`, then the C host, which draws rounded rectangles, lines, clips and text with raylib. Text is
measured by a host callback and drawn from a bitmap atlas.

**As it should be:** editor core and `.mxui` screens, then the solver with text-driven sizes, then one paint
list, then a backend crate (CPU first, GPU after) that rasterizes shapes and glyphs itself, with a C API for
hosts and a wasm export for the browser. The host shrinks to a window, input and a framebuffer.

The distance between the two is Track A of the roadmap: contracts, solver, rasterizer, CPU backend, text,
input, widgets, loader, ECS connection, then the editor's move.

## 4. The roadmap

`docs/mid-ui-roadmap.md`: Track B (contracts and design), Track A (slices A1 to A12), Track P (beside them),
an order-at-a-glance table, six milestones and the decisions needed. The first move is not a design: it is
collecting the phone baseline (P3).

## 5. How far (reasoned)

| Area | Built | Partly | Not started |
|---|---|---|---|
| Layout core | anchors, flow, fill weights, hit test, the size model (`Fit`, limits, shrinking, aspect, measure) | lazy rows (a function, not yet attached to a scroller) | percent sizes, layout priority, grids, baselines |
| Draw and paint | a draw list; a paint list; a host; an own rasterizer (`mid-raster`) with a sparse accumulator since 2026-11-30; an own backend that reads the paint list (`mid-paint-cpu`) | the backend is wired into the Android host, but text is drawn by the host over the texture; the Rust API draws glyph runs | the C interface for text (the rest of A4), SIMD blending, a GPU backend (A11) |
| Text | a measure callback, a bundled font | | everything in tiers T1 to T4 |
| Input | tap, drag, pinch | | focus, scroll, keyboard |
| Widgets | | editor rows and buttons drawn by the editor core | a kit |
| Declarative UI | a loader | | prefabs, expressions, bindings |
| ECS connection | reflection rows, hierarchy paging | | change-driven invalidation, remote protocol |
| Platforms | desktop host, an Android spike, a wasm playground | | an own backend on any of them |

## 6. What is settled and what is open

**Settled.** Backend crates here, using `mid-math`; CPU first in order of work and GPU first in a shipped
build; two draw vocabularies; text read from the candidates and written here; Latin first and built for every
script; hinting wanted; bundled and system fonts; dev-dependency oracles in tests; `.mxui` as the HTML and CSS of
the UI with prefabs and inheritance; FFI and wasm testing for every new UI crate; `mid-math` scalar on 32-bit ARM
for now. Answered 2026-11-26 (B1): blending runs in sRGB by default with linear light as an option; `mid-math`
gets rounding options for its color helpers; a glyph-run and a custom-slot paint kind; a fourth measure method,
the minimum content width; caret, selection and composition live in the widget layer; the Android native
helper is Kotlin, not Java.

**Open.** The node model (leaning ECS, to be settled by a benchmark); the surface format of the pixel contract; which
vocabulary the CPU backend consumes first; where the text code lives; how hinting starts; the expression language and its relation to DixScript 2.0; the six ECS questions. The full table is in
the roadmap, section "Decisions needed from the maintainer".

## 7. Next five actions

1. **A4, the rest of text.** Built: `mid-text` (first slice, `docs/mid-text.md`); in `mid-paint-cpu`, glyph masks with a
   cache, glyph runs (kind 5) and the lowering pass (second slice, 2026-12-05); and the C interface with a text handle that
   holds fonts and the cache (2026-12-06). What is left, in order: the Android host making a handle, adding its font and
   drawing text through `mid_cpu_render_text`, so the CPU path stops drawing text over the texture; the editor and `mid-ui`
   using this measure in place of the host's callback; the Latin glyph probe on the phone, where measure and drawing must
   agree to the pixel. Beside it, from the maintainer's wish for something like TextMesh Pro (`docs/research-ui-text-assets.md`): since
   2026-12-07 the font fallback chain is built in `mid-text` (a text over several fonts, the measure following it), with
   font definitions by id and a loader that reports what cannot load, the lowering of such a text into one glyph item per
   font run, and C calls to set the fallback lists. Built 2026-12-09: the reader from a `.mdix` `fonts::` list to
   definitions (`mid-text-mdix`, `docs/mid-text-mdix.md`). Decided 2026-12-10: one format, `.mdix`, for the UI tree, fonts, styles and styled text, in one file or several, with
   `mid-ui-mxui` to use `mid-text` (`docs/mid-ui-mxui.md`, Decisions; a combined file is read by both readers in
   `crates/mid-ui-mxui/tests/combined_mdix.rs`). Built 2026-12-10: styled spans as `.mdix` data (option A, the
   maintainer's yes): style sheets and span resolution in `mid-text` (`styles.rs`), the layout of spans with mixed fonts and
   sizes (`rich.rs`), and the reader in `mid-text-mdix`; 96 tests in `mid-text`, 75 in `mid-text-mdix`, mutants caught [run]. Built 2026-12-10, second slice:
   the lowering of spans to paint items (`lower_spans` in `mid-paint-cpu`, 12 tests, drawn and checked pixel by pixel) and the
   `spans` key of a node in `mid-ui-mxui` (the maintainer chose a key over an inline list). Built 2026-12-11, third slice: `mid-ui-text`
   (`docs/mid-ui-text.md`): a book of spans behind the solver's content keys that is the solver's text measure, the paint list
   of a laid out tree with its text lowered in place, and the file glue (`attach`), with `DrawCmd::Content` in `mid-ui` and
   `width = "fit"` in `mid-ui-mxui`; 28 tests, 48 mutants caught, a real file solved and drawn to pixels checked by hand [run].
   Built 2026-12-11, fourth slice: the playground
   (`docs/mid-ui-wasm.md`) can draw through the engine: the wasm module builds the book from the file and the fonts the page
   fetched (`FontFile::load_with`), the solver is told the text's size, and the CPU backend draws the whole picture, which
   the page puts on the canvas; the browser-text path stays beside it and takes over when anything about the text fails. The
   wasm module was run for the first time (from Node), which found and fixed a wrapping bug in `mid-text` (rounding slack);
   a Node smoke test of the real exports is in CI. Seen in Firefox on the phone on 2026-12-15 (a screenshot of the deployed `/ui/`: 233 glyphs, the same rectangles as the Node run) [phone]. Built 2026-12-18, fifth slice: text alignment (`align` on a node, nine
   `UiAnchor` places, each line aligned on its own; a `Button` is centered) and bold and italic through partner fonts in the playground
   example (three DejaVu fonts, fetched by the page). Tests, clippy and a run of the release module from Node only; no mutants for this
   slice. Built 2026-12-19, sixth slice: the Android host reads a `.mdix` font file (`assets/fonts/fonts.mdix`, three DejaVu fonts):
   `mid_cpu_text_load_fonts` in `mid-paint-cpu-ffi` (ABI version 3, feature `mdix`) over `FontFile::load_with`, `TextContext::replace_fonts`,
   and the host's `font_bytes_cb`; the Rust core was run on rustc 1.75 with mutants caught, the C call with a stand-in for the DixScript
   reader, the file with the published Python package [run, shim]; the APK and the desktop self-test have not run (CI). Next in that line:
   seeing it in the browser after a deploy, mutants of the fifth slice, the editor drawing bold and italic through the partner fonts.
2. **A3, the speed of the CPU backend: parked by the owner on 2026-12-03.** The backend is wired into the Android host
   and runs on the phone (the 32-bit ARM build draws its self-test scene to the pinned hash, and its picture is right).
   It is 3 to 7 times slower than raylib's drawing there, about 9 times slower than the sandbox on every part, and the
   options (threads, a thin-line rasterizer, fewer shapes, or keeping raylib as the phone's fast path) are in
   `docs/mid-ui-roadmap.md` and `docs/mid-paint-cpu.md`, section "On the phone". It comes back after the interface works.
3. **B2: the node-model benchmark** crate. A1 now gives it the pure solver (`solve.rs`, a flat breadth-first
   list in, rectangles out) to run in the three node shapes.
4. **B3, then A5.** B4 is done as of 2026-12-20: `docs/mid-ui-input.md` and its first slice, `mid-ui`'s `input.rs` (hit order,
   press and activate, drag ownership by axis, capture, release speed, focus, hover; 38 tests, 13 mutants caught, not run on the
   phone). A5's first slice is built too (2026-12-21): `ScrollState` with the fling and the catch of a coasting area
   (`crates/mid-ui/src/scroll.rs`; 34 new tests, 19 mutants run, 18 caught and 1 equivalent; not run on the phone). The keypad and numeric
   field are built too (2026-12-22: `edit.rs`, `keypad.rs`; 41 new tests, 21 mutants caught; not run on the phone). The editor uses
   `UiState`, `ScrollState`, `NumberField` and `Keypad` as of 2026-12-24 (`docs/mid-editor.md`); not run on the phone. Next in that
   line: the phone check of the gesture and fling constants.
   B3 is the `.mxui` v1 vocabulary now that the size model exists.
5. **mid-math: the nine test files that `tests/mod.rs` does not declare** (1,860 lines, found 2026-11-26, see
   `docs/mid-math.md`): declare them and fix what fails. Not UI work, and in no plan before this.

## 8. How this was measured, and what was not

Line counts and test counts come from the repository at `33b549b` and from the test sections of the docs they
cite. The only measurement made during the research is the FreeType hinting experiment in
`docs/research-ui-hinting.md` [run], on x86_64, about geometry and not speed. Nothing about speed of any
candidate was measured, and no candidate was built or run on the phone. Not verified: the world-backed editor on
the phone, the 32-bit ARM link with the ECS, the soft keyboard on Android, `mid-cli` on macOS, Windows and
Android, and file access on the phone's storage.
