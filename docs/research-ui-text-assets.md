# Text assets and settings: what TextMesh Pro does, and what `mid-text` takes from it

## Overview

The maintainer asked on 2026-12-06 for something like Unity's TextMesh Pro in the engine's own text code: several fonts,
per-text settings, and assets that can be imported. This document reads the TextMesh Pro package (TMP) as a reference for
that wish. It answers four questions: what a TMP font asset is and how it is made, how a character finds its font when
the first font lacks it, which settings live where, and what the markup and the styles do. It then says what `mid-text`
and the paint backend could take from each, in what order, and what they should leave.

It is a design reference and not a port. **No code, shader, texture or asset of TMP is copied or meant to be copied.** TMP
carries the Unity Companion License, which its `LICENSE.md` describes as for Unity-dependent projects [src,
`LICENSE.md`]; the license text itself was not read for this document, so nothing here depends on what it allows. What is
taken is the shape of the data and the behavior, which are described in TMP's own manual and are the ordinary vocabulary
of text rendering (atlas, glyph table, fallback list, style). Anything written for `mid-text` from this document is
written fresh, from the behavior and from the font formats, in the way `mid-text` was written against Skrifa and fontdue
(Decision 15).

What the reading found, in one paragraph. TMP is not a font stack. It is an **asset and layout layer** over Unity's native
font engine: 68 calls into `FontEngine` in the font asset class alone read font files, rasterize glyphs and extract
OpenType features [src, `Scripts/Runtime/TMP_FontAsset.cs`]. What TMP adds, and what the maintainer is asking for, is: a
font asset that holds a glyph table, a character table, an atlas and the settings it was made with; a fallback chain
over font assets; a project-wide settings asset; style sheets; inline sprites; a markup language of more than 30 tags;
and a per-character output (`TMP_TextInfo`) that editing and hit testing read. `mid-text` already has the font engine
part (reader, outlines, shaping, line breaking). The asset layer and the markup layer are what is missing, and they sit
above `mid-text`, not inside it.

## Method and evidence levels

Two tags of the same repository were cloned, both from the `needle-mirror` copy of the package:

- `4.0.0-pre.2` (commit `75fef8b`, the default branch). Its own description says that the font asset, sprite asset and
  related types moved into the Unity Editor itself and that their source is no longer in the package [src,
  `package.json`]. Only 88 scripts are left, and `TMP_FontAsset.cs` is not one of them.
- `3.2.0-pre.15` (commit `51da8a4`), the newest 3.x tag. It has the full runtime source (45,047 lines in 80 files; the
  largest are `TMP_Text.cs` 8,408, `TextMeshProUGUI.cs` 5,647, `TextMeshPro.cs` 5,283, `TMP_InputField.cs` 4,821,
  `TMP_FontAsset.cs` 3,836) and 80 pages of manual in `Documentation~`. Everything below that is marked `[src]` or
  `[doc]` is from this tag.

Tags as in the roadmap: **[src]** read in the source with a file name, **[doc]** stated in TMP's manual and not checked in
the source, **[run]** measured by running something, *reasoned* an inference. Nothing here is **[run]**: TMP needs Unity
and was only read.

The scripts were read for structure (fields, enums, the search routines), not line by line. The shaders and the
Editor scripts were not read.

## Summary

| Question | What TMP does | What `mid-text` has | What it could take |
|---|---|---|---|
| What is a font | A **font asset**: source font, atlas texture, material, glyph and character tables, features, weights, fallbacks, line metrics, and the settings it was generated with [src] | `Font` (parsed bytes) and `Fonts` (a numbered set) | A font asset descriptor above `Fonts`: source file or bytes, face, line-metric overrides, weights, fallbacks, features, generation settings |
| Static or dynamic | Static: characters baked in advance. Dynamic: starts empty and adds characters as text uses them, keeping the link to the source font [src, doc] | Masks made on demand and cached by the backend (dynamic in effect) | Keep that; a static baked form only matters for the GPU path and for stripping the source font from a build |
| Missing character | A fallback chain of seven steps, each asset searched once [doc, src] | Glyph 0, no fallback | The same chain, splitting a run at each font change (contract rule 6 already says so) |
| Bold and italic | A weight table (9 weights, regular and italic, each a font asset) with a faked bold and italic when a slot is empty [doc, src] | Nothing | A weight table in the descriptor; fake italic as a shear of the outline, fake bold later |
| Settings | One project-wide asset found by name in a `Resources` folder, plus defaults for new text components [src, doc] | None | A settings value passed in, not a global |
| Styles | Style sheets of named opening and closing tag text, used with `<style="H1">` [doc, src] | None | The same idea in DixScript |
| Markup | 103 entries in the tag enum, 32 manual pages of rich text [src, doc] | None | A parser to styled spans above `mid-text`; the glyph item already allows one color, size and font per item |
| Per-character output | `TMP_TextInfo`: characters, words, lines, links, pages, meshes [src] | Clusters and lines in `Layout` | A text info for caret, selection and hit testing (contract 3.3 puts editing in the widget layer) |
| OpenType features | Extracted at asset-making time into tables (ligatures, pair adjustment, mark to base, mark to mark, multiple substitution) and applied from the tables [src] | Kern format 0 only | A baked feature table is a cheaper tier T2 than a lookup engine, for Latin and marks |
| Rendering | SDF atlas by default, one mesh per material, extra draw calls per fallback font [doc] | Coverage masks per size on the CPU | SDF belongs to the GPU backend (A11), not the CPU one |

## Findings by area

### A font asset is a bundle, not a font

The asset TMP calls a font asset holds [src, `TMP_FontAsset.cs`, serialized fields]:

- the source font reference (`m_SourceFontFile`, a GUID and a path) and the settings the asset was created with
  (`FontAssetCreationSettings`: face index, sampling point size, padding and padding mode, packing mode, atlas size,
  character set selection and its characters, font style and its strength, render mode, whether to include features);
- the **glyph table** (`m_GlyphTable`, glyphs with metrics and an atlas rectangle) and the **character table**
  (`m_CharacterTable`, Unicode value to glyph index and a scale), as two tables so that several characters can share a
  glyph;
- the atlas textures (`m_AtlasTextures`, more than one when multi-atlas is on), the atlas width, height, padding and
  render mode, and, for dynamic assets, the packer's used and free rectangles (`m_UsedGlyphRects`,
  `m_FreeGlyphRects`);
- the **feature table** (`m_FontFeatureTable`);
- the **fallback list** (`m_FallbackFontAssetTable`) and the **weight table** (`m_FontWeightTable`, ten slots, indices 1 to
  9 used);
- the **face info**, which is the line metrics (line height, ascender, cap height, mean line, baseline, descender,
  underline and strikethrough offsets and thickness, subscript and superscript offsets and sizes, tab width) [src,
  `FaceInfo_Legacy` in `TMP_FontAssetCommon.cs`; doc, `FontAssetsProperties.md`], all editable after generation so that a
  font with bad metrics can be tuned [doc, `FontAssetsLineMetrics.md`].

Two population modes matter: **Static** (the characters chosen at creation are baked, the source font can be dropped) and
**Dynamic** (an empty atlas, characters added as text asks for them, the source font kept and shipped) [src,
`AtlasPopulationMode`; doc, `FontAssetsDynamicFonts.md`]. A third value, `DynamicOS`, reads a font from the operating
system [src]. A dynamic asset can be cleared back to nothing, with or without keeping its feature tables, and can be set
to clear itself on build [doc, `FontAssets.md`].

Creation is a tool, the Font Asset Creator: it takes a source font and these choices [doc, `FontAssetsCreator.md`]:
sampling size (automatic or custom), padding, packing (Optimum or Fast), atlas resolution, character set (ASCII, extended
ASCII, upper or lower case only, numbers and symbols, a decimal range such as `32-126,160,8230`, a hex range such as
`20-7E,A0,2026`, a string of characters, a text file, or the characters of an existing asset), font style, render mode
and whether to copy kerning. It can be started from a menu entry or with a script call, and in 3.2 there is an overload
that creates an asset from a file path at run time [src, changelog of `4.0.0-pre.2` in `package.json`].

The render modes are SMOOTH, RASTER and their HINTED forms for bitmaps, and the SDF family (SDF, SDFAA, SDFAA_HINTED,
SDF8, SDF16, SDF32, where the number is the oversampling) [doc, `FontAssetsProperties.md`]. SDF is the recommended
default because the text stays smooth under scaling and supports outline and shadow effects in the shader [doc,
`FontAssets.md`, `FontAssetsSDF.md`]. The default call in the package builds SDFAA with a padding of 9 [src,
`TMP_FontAsset.cs`, near line 493]. There is also a color mode for emoji fonts with a different shader [doc,
`ColorEmojis.md`].

**Reading for `mid`:** `Font` plus `Fonts` is the part below a font asset. The descriptor above it is plain data: it can
be a DixScript file, in the same family as the `.mdix` per-asset metadata of the asset-meta decision, and the importer a
`mid` command. Most of the TMP bundle is the atlas and the material, which exist for a GPU. The CPU path builds masks on
demand and needs no atlas, so a CPU-only first version of the descriptor has no glyph table, no atlas and no material.
The descriptor needs from TMP: the source, the line-metric overrides, the weight table, the fallback list, the feature
switches, the missing-glyph choice, and the generation settings only for the later baked forms.

### The fallback chain

When a character is not in the text's font asset, TMP searches in this order [doc, `FontAssetsFallback.md`]:

1. the text's own font asset;
2. that asset's fallback list, recursively;
3. the text's sprite asset, for a sprite with that Unicode value;
4. the project's general fallback list, recursively;
5. the default sprite asset;
6. the default font asset;
7. the missing-glyph character from the settings (by default code 0, which draws the outline of a square).

The search is guarded against cycles: each asset is searched once, by a set of instance ids that is cleared at the start of
each query [src, `TMP_FontAssetUtilities.cs`, `k_SearchedAssets`, `SearchFallbacksForCharacter`]. A dynamic asset is asked
to add the character before its fallbacks are searched (`TryAddCharacterInternal`) [src]. A style or weight other than
regular first looks for an alternative typeface in the weight table, then falls back in the same way [src]. 3.2 adds a
list of emoji fallbacks that can be searched before the primary font (`emojiFallbackSupport`) [src, `package.json`
changelog; doc, `ColorEmojis.md`]. Fonts from the chain that are used in one text mean more draw calls, one per atlas
[doc, `FontAssetsFallback.md`]; the manual advises splitting large alphabets (CJK) over several assets, with the common
characters in the main one [doc, `FontAssetsCreator.md`].

**Reading for `mid`:** this is the feature the maintainer describes ("different fonts"), and the contract already makes
room for it (rule 6 of section 3.2: "a run has one font; fallback to another font splits the run"). In `mid-text` the
change is in `shape` and `layout`: for each character pick the first font in the chain that has it, group neighbors that
picked the same font into a run, shape each run with its font, and lay the runs out as one line. The measure stays one
function (rule 6 of 4.2) because advances still come from `advance_px` per run. The chain's order, the once-only search and
the last-resort glyph are the pieces to copy; the sprite steps wait for inline sprites. The paint list needs no change: a
glyph item has one font, so a text with two fonts lowers to two items on one baseline.

### Settings: one global asset, and the defaults of a text object

TMP's project-wide settings are a single asset named `TMP Settings`, found at run time by `Resources.Load` under that name
[src, `TMP_Settings.cs`, `instance`]. It holds [doc, `Settings.md`; src, field names in `TMP_Settings.cs`]:

- the default font asset, and the folder font assets are loaded from;
- the general fallback list, and the emoji fallback list;
- whether fallback glyphs take the main font's material settings;
- how to treat missing glyphs: the replacement character code (`m_missingGlyphCharacter`), whether to log, whether to read
  font features at run time;
- the default size of new text containers and whether they size themselves to their text;
- the defaults of a new text component: font size, the minimum and maximum of auto sizing as ratios, word wrapping,
  kerning, extra padding, tinting of sprites, parsing of backslash escapes;
- the default sprite asset and sprite folder, the default style sheet, the folder for color gradient presets;
- **lists of leading and following characters for line breaking in Asian text**.

The text component itself carries the per-object settings [src, `TMP_Text.cs`, properties]: font asset, size, auto sizing
with a minimum, a maximum and a limit on how much a character may be narrowed (`charWidthMaxAdj`), style flags (bold,
italic, underline, lower case, upper case, small caps, strikethrough, superscript, subscript, highlight), weight, an
alignment that is a horizontal and a vertical choice (left, center, right, justified, flush, geometry center; top, middle,
bottom, baseline, midline, capline), character, word, line and paragraph spacing, margins, **seven overflow modes**
(overflow, ellipsis, masking, truncate, scroll rect, page, linked) and **four wrapping modes** (no wrap, normal, preserve
white space, preserve white space and no wrap) [src, `TextOverflowModes`, `TextWrappingModes`], rich text on or off, a
list of font features (kern, liga, mark, mkmk; replaced the single kerning switch in 3.2) [src, changelog], emoji fallback
support, escape-sequence parsing, the sprite asset, a style sheet and color or gradient.

**Reading for `mid`:** two things worth taking and one to avoid. Take the split: a settings value for the project and a
style value for one text. `TextStyle` today is font, size and hinting; the likely next fields are weight, style flags,
spacing and the feature list. Take the line-breaking character lists as data (they are the cheapest first step of UAX 14
for CJK, which is tier T2 to T4 work). Avoid the global: a singleton loaded by name from a special folder does not fit a
library the host drives (`docs/goal-raylib-shape.md`) or a test that runs two settings side by side. A `TextSettings`
value passed to the context (`TextContext::new(fonts, settings)`) does the same job. The default values of TMP are a
useful checklist of what a text object needs, not a list to copy field for field.

### Styles and markup

A **style sheet** holds named styles, each an opening definition and a closing definition (text that is inserted before
and after), so that a heading style can stand for `<font-weight=700><size=2em><color=#FF0000>*` and its closing tags [doc,
`StyleSheets.md`; src, `TMP_Style.cs`, `m_OpeningDefinition`, `m_ClosingDefinition`]. Text uses it as `<style="H1">...
</style>`. One default sheet applies project-wide and a text can have its own [doc].

The markup has 32 manual pages [doc] and a tag enum of 103 entries [src, `TMP_RichTextTagsCommon.cs`, `MarkupTag`] that
mixes tag names with the words and units tags take (color names, `left`, `center`, `px`, `em`, `%`). The tags, grouped:

- **character style:** `b`, `i`, `u`, `s`, `mark` (highlight), `sub`, `sup`, `lowercase`, `uppercase`, `allcaps`,
  `smallcaps`, `font-weight`, `nobr`, `noparse`;
- **color and size:** `color`, `alpha`, `size`, `gradient`, `scale`, `rotate`;
- **font and style choice:** `font` (by asset name, and by family and style name), `style`, `material`;
- **spacing and position:** `cspace`, `mspace` (with a `duospace` attribute for numerals), `space`, `pos`, `voffset`,
  `width`, `indent`, `line-indent`, `margin`, `margin-left`, `margin-right`, `line-height`, `align`, `page`;
- **breaks:** `br`, `cr`, `zwsp`, `zwj`, `nbsp`, `shy`;
- **things that are not glyphs:** `sprite` (by index, name or tint), `link`, `a href`, `action`, `table`, `tr`, `td`,
  `th`, `anim`, `frac`, `liga`.

Values take units: pixels, font units (`em`), percent, and signed forms of each. `noparse` turns the markup off up to its
closing tag, and in 3.2 it also stops inline tags such as `br` and `shy` [src, changelog].

**Reading for `mid`:** a markup parser is a separate small crate or module that turns a string into a list of **spans**,
each a byte range with a style (font, weight, size, color, flags, offsets), plus a list of non-glyph elements (links,
sprites, breaks). The glyph item already carries one font, one size and one color, so one span becomes one glyph item;
underline, strikethrough and highlight become rect items in the lowering; links become a list of rectangles the widget
layer hit tests. This puts nothing in the paint list that the contract does not already have. Using the same names as TMP
for the common subset (`b`, `i`, `u`, `s`, `color`, `size`, `font`, `br`, `style`, `nobr`, `noparse`, `link`, `sprite`)
costs nothing and lets existing TMP text be pasted in; the rest can wait. Tag names are not code, but this is the
maintainer's call (question 3).

### Sprites and emoji

A **sprite asset** is an atlas texture with a sprite table (id, Unicode value, name, atlas rectangle, origin offsets,
advance, scale) and its own fallback list, used by `<sprite>` and as step 3 and 5 of the chain [doc, `Sprites.md`]; the
source texture has to be kept. Color emoji are a font asset made in a color mode with a different shader and put in the
emoji fallback list [doc, `ColorEmojis.md`].

**Reading for `mid`:** inline sprites need an image path in the paint list (a textured quad kind), which does not exist
and is not part of A4. Color glyphs need the same. Both wait for an image kind. Recorded so that the glyph item's design
does not rule them out.

### The per-character output

`TMP_TextInfo` holds arrays of characters, words, links, lines, pages and meshes [src, `TMP_TextInfo.cs`, lines 30 to 35].
A `TMP_CharacterInfo` is a large struct: the character, its index and string length, the text element and font asset and
material it used, the point size, line and page numbers, four vertices and four corner points, and the origin, advance,
ascender, baseline and descender [src, `TMP_CharacterInfo.cs`, lines 163 to 205]. The input field, selection, links and
text effects all read it [src, `TMP_InputField.cs`, `TMP_TextUtilities.cs`].

**Reading for `mid`:** `ShapedGlyph` already has the cluster, advance and offset, and `Layout` has lines with widths and
baselines. What editing and hit testing need on top is the position of each glyph on its line (the pen position that
`lower_text` already computes) and the line's ascent and descent, so that a caret rectangle can be made from a byte
offset. That is an accessor over `Layout`, not a new structure of TMP's size; four vertices per character is a GPU mesh
detail that the CPU path does not need.

### OpenType features, baked into the asset

TMP 3.2 does not run OpenType lookups when it lays text out. At asset-making time it asks the font engine to extract
five kinds of record into the asset's feature table: multiple substitution, ligature substitution, glyph pair adjustment
(kerning, among other things), mark to base and mark to mark positioning [src, `TMP_FontFeatureTable.cs`, lists at lines
19 to 55], keeping them keyed by glyph for lookup (`m_LigatureSubstitutionRecordLookup`) [src]. The text component's
`fontFeatures` list switches kern, liga, mark and mkmk on and off, and a font asset has a "Get Font Features" switch to
skip the extraction [doc, `FontAssets.md`]. The manual says kerning could not always be imported because some fonts keep
pairs in GPOS and the first engine did not read it; 3.2 reads them through the feature extraction [doc,
`FontAssetsCreator.md`; src, changelog].

**Reading for `mid`:** this is a different answer to the T2 question from the one in `docs/research-ui-text.md` (a port of
HarfRust's lookup application, about 11,300 lines). Reading the font's GSUB and GPOS once, at import, and keeping only
pair adjustments, simple ligatures and mark attachments as flat tables, makes the run-time shaper a lookup in a table and
leaves no lookup engine in the shipped code. It covers Latin with ligatures and marks, and with them Cyrillic and Greek,
which is what the maintainer's T2 tier named. It does not cover contextual and chained lookups, which Arabic, Indic and
Southeast Asian scripts need (tiers T3 to T4), and the extraction step still needs a GSUB and GPOS reader in the importer.
This is an option for the T2 decision, not a replacement for it; question 4 asks.

### Where Unity is going

The 4.0 preview moves font assets, sprite assets and settings into the Editor so that TMP and UI Toolkit can share them,
with a one-way migration that cannot be undone and no source for the moved types [src, `package.json`]. For `mid` the
lesson is about the boundary and not the code: one set of text assets used by two UIs (the immediate-mode paint path and a
retained `mid-ui` tree) is a design goal Unity had to break its package to reach. Keeping the assets as plain data that
`mid-text` reads, with no object references to a UI system, avoids that migration later.

## Loading, and where the markup lives: after the maintainer's answers (2026-12-06)

The maintainer answered the first question: plain `.ttf` files are the font source, DixScript v2.0.0 with its raw section is
the container for descriptions, and loading should work the way `msx` loads shaders. Two things were read to see what that
means.

**How `msx` loads a shader** [src, `Mid-D-Man/msx`, `README.md`, section "Def types", and `examples/shader_orb.msx`]. A scene
document has a `defs::` list. A shader def is a record with an `id`, a `source_ref` (a WGSL file path, resolved relative to
the document's own directory), an `entry_point`, a `fallback_color` and a list of typed `uniforms`. Any element then
refers to it by id (`fill = "url(#orb_1)"`). A def that cannot be resolved (a missing file, no adapter) is replaced by its
fallback and never makes the element vanish or panic. The backends differ in what they do with it: only the GPU one
executes the shader, the others paint the fallback. Three properties carry over to fonts: **a def has an id and elements
name it, a reference to a file is a path relative to the document, and every def says what to do when it cannot be
loaded**. The loader code (`render/msx-render-gpu/src/shader.rs`) was not read.

**What a DixScript raw section is** [src, `Mid-D-Man/DixScript-Rust`, `docs/dixscript/compiler.md` and
`Compiler/Core/SectionParsers/raw_section_parser.rs`, at `master`]. An `@RAW( ... )` section holds blocks with three keys:
`meta_data -> { id = "...", format = "...", size = N, checksum = "..." }` (a required `id` and `format`; `size` and
`checksum` are type-checked when present), `using -> { ... }` (open-ended, for a decoder module) and `content -> { ---tag
... ---tag }`, where the bytes between the delimiters are taken whole and never pass through UTF-8 validation, so a block
can hold real binary data or text with any characters in it. Block ids and delimiter tags must be unique across the
file; several `@RAW` sections may appear. **Correction, 2026-12-07:** an earlier version of this paragraph said the remote has
no branch for v2.0.0. The maintainer's v2.0.0 work is on `master`, the default branch: `Compiler/VersionControl/version_manager.rs`
has a `VERSION_2_0` for `@CONFIG( version -> "2.0.0" )` (the same language as 1.0.0 without the bzip2 and lzma DLM codecs), and the
LSP crate's manifest notes that v2.0.0 is in progress and matches on the raw section's token. The crate's own version is still
1.0.0 in `Cargo.toml`. So the raw section and the sketches here are read and compiled against the v2.0.0 work as it stands on `master` [src, run].

**What that gives a font.** A font def can name its bytes in two ways, as `msx` does for a shader and as the raw section
allows: `source_ref`, a path to a `.ttf` beside or below the `.mdix` file, or `source_raw`, the id of an `@RAW` block of
`format = "ttf"` in the same file (a font embedded in the description, which also suits a single-file build or a wasm
page). The same raw section is where text with markup in it can live, with no escaping of braces or quotes. This sketch
was parsed by the real DixScript compiler (`compile_to_resolved_ast_from_str` of `master`, default features off, `raw` on in
`@CONFIG`) and accepted, with one raw block [run]; it is a sketch of the shape, not a settled schema:

```dixscript
@CONFIG( version -> "1.0.0"  features -> "raw" )
@DATA(
  fonts::
    { id = "body", source_ref = "fonts/DejaVuSans.ttf", face = 0,
      fallbacks = ["symbols"], bold = "body_bold", italic = "body_italic",
      metrics = { ascent = 1901, descent = -483 }, missing_glyph = 0 },
    { id = "symbols", source_raw = "symbols_ttf" }
  styles::
    { id = "warn", color = #ffc040, weight = 700 },
    { id = "title", size = 24, font = "body_bold" }
)
@RAW(
  meta_data -> { id = "symbols_ttf", format = "ttf" }
  content -> {
---f1
...the bytes of a .ttf file...
---f1
  }
)
```

What it fixes in the design: a **font is a def with an id**, text and styles name fonts by id; its **fallbacks are ids**, which
is TMP's fallback list with the object references replaced by names; its **bytes come from a path or a raw block**; the
settings that were TMP's global asset become one more def list passed to the context, not a singleton. The per-asset `.mdix`
file of the asset-meta decision fits as the same record next to one font (`DejaVuSans.ttf.mdix`), written by the import
command and merged into the project's defs. A def that cannot be loaded (file missing, bytes refused) falls through to its
fallbacks and at last to the estimate `mid-text` already uses for an unknown font (half an em a character), with a counted
event and not a failure, as `msx`'s `fallback_color` does for a shader.

**Where TMP's markup is not wanted, and what `.mdix` syntax can do instead (2026-12-07).** The maintainer does not like TMP's tag
names and asked whether `.mdix` syntax can carry the markup. What the engine's text looks like in practice constrains the
answer: entity names (`Cube_002`), file paths, console lines, numbers and code arrive as text that must never be read as markup,
so styling must be opt-in and plain strings must stay plain. Three things were tried against the real compiler (`master`,
`version -> "2.0.0"`, default features off) [run]:

1. **A text as a list of spans, each a record, built by QuickFuncs, compiles and resolves.** With one QuickFunc per style,
   `~key<object>(t<string>) { return { text = t, style = "key" } }`, the line
   `hint:: plain("Press "), key("Play"), plain(", then fix the "), bad("red"), plain(" warnings")` resolves to a group array
   of five objects with `text` and `style`. No string is parsed by the engine and nothing needs escaping; the style names are
   the ids of the styles defined in the same file.
2. **A group array must hold one type.** `hint:: "Press ", key("Play"), ...` (plain strings next to objects) is refused with
   "Group array 'hint' contains mixed types: String and Object", which is why the plain pieces above need a `plain(...)`
   wrapper. That is the cost of this form: wordy for long prose, and it is the language's rule, which the maintainer owns.
3. **Smaller facts.** An enum value (`Style.KEY`) written inside a QuickFunc body is not visible there ("Undefined variable
   'Style.PLAIN' in function"), so styles are named by string; passing an enum as an argument was not tried to the end.
   Interpolated strings (`$"Press {key(who)}, then go"`) compile, so a string with computed parts is possible but is not
   markup.

So the options are:

- **A. Spans as `.mdix` data, nothing parsed at run time (recommended now; chosen by the maintainer 2026-12-10, reader and layout built the same day: `docs/mid-text-mdix.md`, `docs/mid-text.md`).** A rich text is a list of `{ text, style, ... }`
  records. In `.mdix` they are written with per-style QuickFuncs; from code they come from a small builder
  (`Span::new("Play").style("key")`), so a string built with `format!` is styled without any parsing. Styles are defs with ids
  in the same file, as `msx` does for shaders and as the font defs above do. It needs no markup parser in the engine, never
  misreads a plain string, and is DixScript all the way through. Wordy for long marked-up prose; long prose can be several
  short lists, or case B below.
- **B. An inline form based on DixScript's own call sigil, later if wanted:** `Press ~key(Play), then fix the ~bad(red) warnings`,
  parsed by the engine from one string and opt-in per text item. It is shorter to type, and it is the one place the engine would
  need a markup parser, because `~` and parentheses do occur in paths and ordinary text. Not recommended until A is felt to be
  too wordy.
- **C. A literal added to the language** (a typed literal in the family of `r:("...")` and `b:("...")` that allows plain pieces
  and calls in one list). That is a change to DixScript v2.0.0, which is the maintainer's to make or not; it would remove the
  `plain(...)` wrapper of A and keep everything as data.

## What to take, in order

1. **A font asset descriptor and the fallback chain** (the part that makes "different fonts" true). **Built 2026-12-07:** the chain
   (`Fonts::resolve`, `layout_in`, `ShapedGlyph::font`, `docs/mid-text.md`), font defs and a loader that reports what cannot load
   (`defs.rs`), the lowering of a text over several fonts into one glyph item per run, and the C calls to set the lists
   (`docs/mid-paint-cpu.md`, `docs/mid-paint-cpu-ffi.md`). **Built 2026-12-09:** the reader that turns a `fonts::` list of a `.mdix` file into
   defs, as the crate `mid-text-mdix` (`docs/mid-text-mdix.md`; the sketch above reads except `face`, `metrics` and `missing_glyph`, which
   are reported as unused). Findings from the real compiler [run]: published DixScript 1.0.0 has no `@RAW` section and refuses a file
   with one; on `master` the raw payload is a byte range of the file that includes the line break before the closing tag, with
   `size` not enforced, and only a file path (not a string) can carry a non-UTF-8 payload; a plain key after a group array, an
   unterminated data section and an unterminated string all give an empty data set without an error, so plain keys go before
   `fonts::`. Not built: the adapter for embedded raw blocks, line-metric overrides, and weight and style selection (the bold and italic partners are carried as data only). Data: a def with an id,
   its `.ttf` by `source_ref` path or `source_raw` block, face, metric overrides, weights, fallbacks by id, missing glyph. Code: a chain search with the once-only rule and a run
   split in `shape` and `layout`. Tests: the chain order as a property (a character found in the first font that has it,
   never in a later one), cycles terminate, the measure and the drawing still agree bit for bit across a font change.
2. **Styled spans as data** (option A above): a `Span` list type with a builder and the `.mdix` QuickFunc form, with no markup parser, spans lowering to several glyph items and
   rect items, one-line text and wrapped text both. This is also where weight and style flags enter `TextStyle`, with a
   shear for fake italic.
3. **Style sheets and the settings value**, as DixScript, with a loader beside `mid-ui-mxui`'s, since the UI side is
   already DixScript-driven.
4. **The import command**: `mid font import` that reads a `.ttf`, writes its `.mdix` def beside it and records the character
   set; the first version bakes nothing.
5. **The feature table** (ligatures, pair adjustment, marks), if the maintainer picks it for T2.
6. **SDF atlases and a baked static form**, with the GPU backend (A11), as TMP's SDF default is a GPU technique that gains
   nothing on the CPU path.
7. **Inline sprites and color glyphs**, with an image kind in the paint list.

## What to leave

- The global settings singleton and the `Resources` folder rule.
- Materials and shaders inside the font asset: the descriptor describes a font, not how a backend draws it.
- Object references and GUIDs in the asset; names and paths, or content hashes, in a `.mdix` file instead.
- A character struct of TMP's size (four vertices, four corners, three object references per character).
- Seven overflow modes and four wrapping modes at once: ellipsis, truncate and no-wrap first, which the editor's panels need;
  the rest on demand.

## Gaps, and what was not checked

1. The shaders, the Editor scripts and the input field were not read; so how SDF effects are parameterized, how a font asset
   is inspected and how the soft keyboard is handled in TMP are open here.
2. How TMP's layout turns characters into lines (it is one pass inside `GenerateTextMesh` in two 5,000-line files) was not
   read in full; only the settings and data it uses are described. The line-breaking and justification rules would be read
   from source when the wrapping step of `mid-text` goes beyond spaces.
3. TMP's behavior was not run. Every statement is from source or manual, and the manual has gaps (several tables in it have
   unfilled cells and one reads "????") [doc, `FontAssetsCreator.md`, `Sprites.md`].
4. `4.0.0-pre.2` was not read for what the new Editor-side types do; its source is not in the package.
5. The license text was not read.
6. DixScript's language reference was read from its README, `docs/dixscript/compiler.md`, the raw section parser and analyzer and
   the version manager; the grammar file `others/midx.ebnf` was not read. The v2.0.0 work is on `master` (see the correction
   above). `msx`'s shader loader code was not read, only its README and examples.

## Questions for the maintainer

Answered on 2026-12-06: **a font is a description next to the `.ttf`** (plain `.ttf` files stay as they are; the description is
a DixScript `.mdix` def loaded like `msx` loads a shader, with the raw section available), and **TMP's tag names are not
wanted**. Answered on 2026-12-07: **the markup should use `.mdix` syntax**, which led to the options above. Open, in plain words,
with the answer assumed if none comes:

1. **Is option A enough for the markup, spans as `.mdix` data with no parser in the engine?** Each style is one short function in
   the `.mdix` file (`key("Play")`), and strings built in code get styled through a small builder. The cost is the `plain(...)`
   wrapper DixScript's one-type lists force; option C would remove it by changing the language. Assumed: A now, the inline form
   (B) and the language literal (C) left for later.
2. **For ligatures and mark positioning, should the font's tables be read once at import and flattened (TMP's way, small and
   fast, Latin-class scripts only), or should the engine one day apply the font's own lookups at run time (HarfRust's way,
   large, all scripts)?** Assumed: flattened first, the other left open for the day Arabic or Indic text is needed.

Settled by the build: a text with several fonts is several paint items on one baseline, with no change to the paint contract.

## Sources

Read for this document, in the clone of `needle-mirror/com.unity.textmeshpro` at `3.2.0-pre.15` (commit `51da8a4`) unless
marked:

- `package.json` (both tags), `LICENSE.md`;
- `Scripts/Runtime/TMP_FontAsset.cs`, `TMP_FontAssetCommon.cs`, `TMP_FontAssetUtilities.cs`, `TMP_FontFeatureTable.cs`,
  `TMP_Character.cs`, `TMP_TextElement.cs`, `TMP_Settings.cs`, `TMP_Style.cs`, `TMP_StyleSheet.cs`,
  `TMP_RichTextTagsCommon.cs`, `TMP_Text.cs` (enums and properties), `TMP_TextInfo.cs`, `TMP_CharacterInfo.cs`;
- `Documentation~/FontAssets.md`, `FontAssetsProperties.md`, `FontAssetsCreator.md`, `FontAssetsDynamicFonts.md`,
  `FontAssetsFallback.md`, `FontAssetsLineMetrics.md`, `FontAssetsSDF.md`, `Settings.md`, `StyleSheets.md`, `Sprites.md`,
  `ColorEmojis.md`, `RichTextSupportedTags.md`;
- the file list of `Scripts/` at `4.0.0-pre.2`.

Added 2026-12-06: `Mid-D-Man/msx` (`README.md`, `examples/shader_orb.msx`) and `Mid-D-Man/DixScript-Rust` at `master`
(`docs/dixscript/compiler.md`, `raw_section_parser.rs`, `raw_section_analyzer.rs`, `tests/raw_section_tests.rs`).

Inside this repository: `docs/mid-ui-contracts.md` (sections 2.4, 3.2, 3.3, 4.2), `docs/mid-text.md`,
`docs/mid-paint-cpu.md` (section `text.rs`), `docs/research-ui-text.md`.
