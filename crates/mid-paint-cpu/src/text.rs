// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu.md, section "text.rs"
// ============================================================================
//! Glyph masks, the cache they live in, drawing glyph runs, and lowering text
//! items into glyph runs.
//!
//! A glyph is drawn by blending a coverage mask made once from its outline.
//! The mask depends on the font, the glyph, the size and the quarter pixel the
//! pen falls on; the whole-pixel part of the position is applied when the mask
//! is blended, so one mask serves every place a glyph is drawn at that size.
//! The shapes of this module follow `docs/mid-ui-contracts.md`, sections 2.4
//! and 3.2.

use std::collections::HashMap;

use mid_math::Color32;
use mid_raster::cover::{self, FillRule, Mask};
use mid_raster::{Canvas, IRect, Path};
use mid_text::{layout_in, layout_spans, scale_for, Align, Font, FontId, Fonts, GlyphId, OutlineSink, Scaled, Span, TextStyle};

use crate::paint::{GlyphPos, PaintItem, KIND_GLYPHS, KIND_RECT, KIND_TEXT};

/// Steps across one pixel in x that a glyph's position is snapped to.
pub const SUBPIXEL_STEPS: u8 = 4;

/// Em sizes beyond this many pixels are not usable: past it a glyph lies beyond
/// the rasterizer's coordinate range (2^20 pixels) and could draw nothing.
pub const MAX_SIZE: f32 = 65_536.0;

/// A glyph whose mask would cover more pixels than this is not drawn and is
/// counted; it stands for a size that is a mistake, not text.
pub const MAX_MASK_PIXELS: i64 = 4_000_000;

/// The cache's default budget in bytes.
pub const DEFAULT_CACHE_BYTES: usize = 4 << 20;

/// Bytes charged for an entry on top of its coverage bytes, so that masks of
/// no area (a space) still count against the budget.
const ENTRY_OVERHEAD: usize = 64;

/// Positions beyond this many pixels in any direction are not drawn.
const COORD_LIMIT: f32 = 1.0e5;

/// A pen position snapped to the grid masks are made on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapped {
    /// The whole pixel the pen is at or just left of.
    pub x: i32,
    /// Quarter pixels right of `x`, 0 to 3.
    pub step: u8,
    /// The baseline row, rounded to the nearest whole pixel (halves go up).
    pub y: i32,
}

/// Snaps a pen position: x to the nearest quarter pixel (halfway goes right),
/// y to the nearest whole pixel (halfway goes down the screen). `None` for a
/// position that is not finite or lies beyond 100,000 pixels.
pub fn snap(x: f32, y: f32) -> Option<Snapped> {
    if !(x.is_finite() && y.is_finite() && x.abs() < COORD_LIMIT && y.abs() < COORD_LIMIT) {
        return None;
    }
    let steps = SUBPIXEL_STEPS as i32;
    let q = (x * SUBPIXEL_STEPS as f32 + 0.5).floor() as i32;
    Some(Snapped { x: q.div_euclid(steps), step: q.rem_euclid(steps) as u8, y: (y + 0.5).floor() as i32 })
}

// An outline sink that builds a mid-raster path.
struct PathSink<'a>(&'a mut Path);

impl OutlineSink for PathSink<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.move_to(x, y);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.0.line_to(x, y);
    }
    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        self.0.quad_to(cx, cy, x, y);
    }
    fn close(&mut self) {
        self.0.close();
    }
}

/// The coverage of one glyph at an em size, with its pen origin `step`
/// quarter pixels right of a pixel corner. The mask's region is relative to
/// the pen origin on the baseline, y down, so a pixel above the baseline has a
/// negative row. A glyph with no outline gives an empty mask. `None` when the
/// size is not usable (not finite, not positive, or above [`MAX_SIZE`]) or the
/// mask would pass [`MAX_MASK_PIXELS`].
pub fn glyph_mask(font: &Font, glyph: GlyphId, size: f32, step: u8) -> Option<Mask> {
    let scale = scale_for(font, size);
    if scale == 0.0 || size > MAX_SIZE {
        return None;
    }
    let mut path = Path::new();
    {
        let mut sink = PathSink(&mut path);
        let mut scaled = Scaled::new(&mut sink, scale, -scale, step as f32 / SUBPIXEL_STEPS as f32, 0.0);
        font.outline(glyph, &mut scaled);
    }
    let empty = || Mask { region: IRect::new(0, 0, 0, 0), data: Vec::new() };
    if path.is_empty() {
        return Some(empty());
    }
    let segs = path.flatten()?;
    let Some(region) = cover::bounds(&segs) else {
        return Some(empty());
    };
    let (w, h) = ((region.x1 as i64 - region.x0 as i64).max(0), (region.y1 as i64 - region.y0 as i64).max(0));
    if w * h > MAX_MASK_PIXELS {
        return None;
    }
    Some(cover::rasterize(&segs, region, FillRule::NonZero))
}

/// What the cache has done since it was made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Masks found.
    pub hits: u64,
    /// Masks made.
    pub misses: u64,
    /// Times the cache was emptied because the next mask did not fit.
    pub clears: u64,
    /// Masks made and used once because they were too big to keep.
    pub uncached: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    font: u32,
    glyph: u32,
    size: u32,
    step: u8,
}

/// Glyph masks kept for reuse, within a byte budget.
///
/// When the next mask does not fit, the whole cache is emptied and the mask is
/// kept in the new one. That is the simplest policy that bounds memory and
/// cannot change a result; a smarter eviction can replace it without a change
/// of interface. A mask larger than an eighth of the budget is used once and
/// not kept.
#[derive(Debug)]
pub struct GlyphCache {
    map: HashMap<Key, Mask>,
    bytes: usize,
    limit: usize,
    stats: CacheStats,
}

impl GlyphCache {
    /// An empty cache that holds at most about `limit` bytes.
    pub fn new(limit: usize) -> Self {
        Self { map: HashMap::new(), bytes: 0, limit, stats: CacheStats::default() }
    }

    /// What the cache has done so far.
    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    /// Masks held.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// True when no mask is held.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Bytes charged for the masks held.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Drops every mask. The counters stay.
    pub fn clear(&mut self) {
        self.map.clear();
        self.bytes = 0;
    }

    // Calls `draw` with the mask for `key`, made by `make` when it is not held. `false` when there is no mask to draw.
    fn with_mask(&mut self, key: Key, make: impl FnOnce() -> Option<Mask>, draw: impl FnOnce(&Mask)) -> bool {
        if let Some(m) = self.map.get(&key) {
            self.stats.hits += 1;
            draw(m);
            return true;
        }
        let Some(mask) = make() else {
            return false;
        };
        self.stats.misses += 1;
        let cost = mask.data.len() + ENTRY_OVERHEAD;
        if cost > self.limit / 8 {
            self.stats.uncached += 1;
            draw(&mask);
            return true;
        }
        if self.bytes + cost > self.limit {
            self.stats.clears += 1;
            self.clear();
        }
        self.bytes += cost;
        draw(self.map.entry(key).or_insert(mask));
        true
    }
}

/// How a glyph run went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RunResult {
    /// The item could not be read: bad font index, size, origin or pool range.
    Skipped,
    /// The run was read; `glyphs` were blended (or had nothing to blend) and
    /// `left_out` entries were not drawn for a bad position or an oversize mask.
    Drawn { glyphs: u32, left_out: u32 },
}

// The font index of a glyph item: an integer carried in an f32, exact up to 2^24.
fn font_index(c: f32) -> Option<FontId> {
    if c.is_finite() && (0.0..=16_777_216.0).contains(&c) && c.fract() == 0.0 {
        Some(FontId(c as u32))
    } else {
        None
    }
}

/// The fonts a backend draws with and the masks it has made from them.
#[derive(Debug)]
pub struct TextContext {
    fonts: Fonts,
    cache: GlyphCache,
}

impl TextContext {
    /// A context over a set of fonts with the default cache budget.
    pub fn new(fonts: Fonts) -> Self {
        Self::with_cache_limit(fonts, DEFAULT_CACHE_BYTES)
    }

    /// A context whose cache holds at most about `limit` bytes.
    pub fn with_cache_limit(fonts: Fonts, limit: usize) -> Self {
        Self { fonts, cache: GlyphCache::new(limit) }
    }

    /// The fonts.
    pub fn fonts(&self) -> &Fonts {
        &self.fonts
    }

    /// Adds a font and returns its id. Masks already made stay valid: ids are
    /// never reused.
    pub fn add_font(&mut self, font: Font) -> FontId {
        self.fonts.add(font)
    }

    /// Sets the fonts to try for a character `font` lacks (`Fonts::set_fallbacks`). `false` when `font` is not in the set.
    pub fn set_fallbacks(&mut self, font: FontId, list: &[FontId]) -> bool {
        self.fonts.set_fallbacks(font, list)
    }

    /// Sets the general fallbacks (`Fonts::set_general_fallbacks`).
    pub fn set_general_fallbacks(&mut self, list: &[FontId]) {
        self.fonts.set_general_fallbacks(list);
    }

    /// Replaces the whole set of fonts, with the fallback lists it carries, and empties the cache: a mask is made for a font id, and the new
    /// set may give an id to another font, so no old mask may be found. The counters of the cache stay.
    pub fn replace_fonts(&mut self, fonts: Fonts) {
        self.fonts = fonts;
        self.cache.clear();
    }

    /// The cache.
    pub fn cache(&self) -> &GlyphCache {
        &self.cache
    }

    /// Empties the cache.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Draws one glyph item (kind 5) of `pool`, blending in `color`.
    pub(crate) fn draw_run(&mut self, canvas: &mut Canvas<'_>, item: &PaintItem, pool: &[GlyphPos], color: Color32) -> RunResult {
        let (Some(id), size) = (font_index(item.c), item.extra) else {
            return RunResult::Skipped;
        };
        let Some(font) = self.fonts.get(id) else {
            return RunResult::Skipped;
        };
        if !(size.is_finite() && size > 0.0 && item.a.is_finite() && item.b.is_finite()) {
            return RunResult::Skipped;
        }
        let start = item.text_start as usize;
        let Some(run) = start.checked_add(item.text_len as usize).and_then(|end| pool.get(start..end)) else {
            return RunResult::Skipped;
        };
        let (mut glyphs, mut left_out) = (0u32, 0u32);
        for g in run {
            let Some(at) = snap(item.a + g.x, item.b + g.y) else {
                left_out += 1;
                continue;
            };
            let key = Key { font: id.0, glyph: g.glyph, size: size.to_bits(), step: at.step };
            let drawn = self.cache.with_mask(
                key,
                || glyph_mask(font, GlyphId(g.glyph), size, at.step),
                |mask| canvas.draw_mask(mask, at.x, at.y, color),
            );
            if drawn {
                glyphs += 1;
            } else {
                left_out += 1;
            }
        }
        RunResult::Drawn { glyphs, left_out }
    }
}

/// The em size at which a text item `height` pixels tall is drawn in `font`.
///
/// The `extra` of a text item (kind 4) is its height from the top of the font's ascent to the bottom of its descent (`hhea`),
/// the meaning a font size has in raylib, stb_truetype's `ScaleForPixelHeight` and Dear ImGui, and the one the editor's layout
/// was made around. That is a smaller em than `height` for a font whose ascent plus descent is more than one em (DejaVu Sans:
/// 1.164 em, so 16 pixels tall is an em of 13.75). The `extra` of a glyph item (kind 5) is an em size, as `TextStyle::size` is.
/// A font with no height (a broken `hhea`) takes `height` as the em.
pub fn em_for_height(font: &Font, height: f32) -> f32 {
    let span = font.ascent() as f32 - font.descent() as f32;
    if span > 0.0 {
        height * font.units_per_em() as f32 / span
    } else {
        height
    }
}

/// A paint list after its text items became glyph runs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lowered {
    /// The items in the original order, each text item replaced by a glyph
    /// item (or by nothing, see [`lower_text`]).
    pub items: Vec<PaintItem>,
    /// The glyphs of the new glyph items, to be placed in the glyph pool at
    /// the `glyph_base` that was given.
    pub glyphs: Vec<GlyphPos>,
    /// Text items left out because their text, size, origin or font was bad.
    pub dropped: u32,
}

fn text_of<'a>(item: &PaintItem, pool: &'a [u8]) -> Option<&'a str> {
    let start = item.text_start as usize;
    let end = start.checked_add(item.text_len as usize)?;
    std::str::from_utf8(pool.get(start..end)?).ok()
}

/// Turns the text items of a paint list into glyph items, a pure function from
/// list to list.
///
/// A text item has its top left corner at `(a, b)` and is `extra` pixels tall,
/// from the top of the font's ascent to the bottom of its descent (see
/// [`em_for_height`]). It is shaped and laid out in `font` and its fallbacks
/// (`Fonts::resolve`) with no width limit, so only hard breaks split it into
/// lines. The glyph item that replaces it has the baseline origin of the first
/// line, the same color, the em size that height comes to in its `extra`, and
/// one glyph entry per drawn glyph; the entries of later lines carry their
/// distance below the first baseline in `y`. A text whose characters come from
/// more than one font is replaced by one glyph item for each run of neighbors
/// that come from the same font, all with the same origin, the entries of a run
/// carrying their positions from that origin, so the runs stand side by side on
/// the baseline. Each item's range starts at
/// `glyph_base` (plus the entries before it), the length of the glyph pool the
/// new entries will be appended to. Empty text, and text with nothing to draw, adds nothing.
/// Items of every other kind pass through unchanged. A text item whose bytes
/// are not UTF-8, whose range is outside the pool, whose size or origin is not
/// finite and positive, or whose font is not in `fonts` is dropped and counted.
pub fn lower_text(items: &[PaintItem], pool: &[u8], fonts: &Fonts, font: FontId, glyph_base: usize) -> Lowered {
    let mut out = Lowered { items: Vec::with_capacity(items.len()), ..Lowered::default() };
    for it in items {
        if it.kind != KIND_TEXT {
            out.items.push(*it);
            continue;
        }
        let Some(text) = text_of(it, pool) else {
            out.dropped += 1;
            continue;
        };
        if text.is_empty() {
            continue;
        }
        let size = it.extra;
        let Some(f) = fonts.get(font) else {
            out.dropped += 1;
            continue;
        };
        if !(size.is_finite() && size > 0.0 && it.a.is_finite() && it.b.is_finite()) {
            out.dropped += 1;
            continue;
        }
        let em = em_for_height(f, size);
        let Some(lay) = layout_in(fonts, &TextStyle::new(font, em), text, f32::INFINITY) else {
            out.dropped += 1;
            continue;
        };
        let first = out.glyphs.len();
        let mut owners: Vec<FontId> = Vec::new();
        let base = lay.lines.first().map_or(0.0, |l| l.baseline);
        for line in &lay.lines {
            // The pen is the sum of the advances so far, left to right, the sum the measure takes.
            let mut pen = 0.0f32;
            for g in &lay.glyphs[line.glyphs.clone()] {
                out.glyphs.push(GlyphPos { glyph: g.glyph.0, x: pen + g.x_offset, y: line.baseline - base + g.y_offset });
                owners.push(g.font);
                pen += g.x_advance;
            }
        }
        let n = out.glyphs.len() - first;
        // One glyph item for each run of glyphs from one font.
        let mut start = 0usize;
        for k in 1..=n {
            if k < n && owners[k] == owners[start] {
                continue;
            }
            out.items.push(PaintItem {
                kind: KIND_GLYPHS,
                color: it.color,
                a: it.a,
                b: it.b + base,
                c: owners[start].0 as f32,
                d: 0.0,
                extra: em,
                text_start: (glyph_base + first + start) as u32,
                text_len: (k - start) as u32,
            });
            start = k;
        }
    }
    out
}

// Thickness of an underline or a strike, as a fraction of the span's em, and never less than a pixel. Provisional: the font's own
// underline position and thickness (the `post` table) are not read yet.
const DECORATION_EM: f32 = 1.0 / 16.0;
// How far below the baseline the top of an underline is, in em. Provisional, as above.
const UNDERLINE_BELOW_EM: f32 = 0.1;
// How far above the baseline the middle of a strike is, in em. Provisional, as above.
const STRIKE_ABOVE_EM: f32 = 0.3;

// The part of one line that one span covers: a run of the line's glyphs from one span, from pen `x0` to pen `x1`.
struct Segment {
    span: usize,
    line: usize,
    x0: f32,
    x1: f32,
}

/// Lays out styled spans and lowers them to paint items, a pure function from spans to items.
///
/// `(x, y)` is the top left corner of the text and `max_width` the width it wraps in (see `mid_text::layout_spans`). The items come in
/// paint order: first a rectangle behind each stretch of a span that has a `highlight`, then the glyph items, then the rectangles of
/// underlines and strikes. A glyph item stands for one run of neighbors that come from one span and one font; its color and em size are
/// the span's, its origin is `x` and the baseline of the first line, and its entries carry the pen position along their own line and
/// the distance of that line's baseline below the first, so a run that wraps stays one item and runs of different sizes share their
/// baseline. The item's range starts at `glyph_base` (plus the entries before it), as in [`lower_text`]. A highlight is the line's
/// box, from the top of the line to its bottom, as wide as the span's glyphs on that line. An underline or strike is a rectangle in the
/// span's color, as wide as the span's glyphs on that line, a sixteenth of an em thick and at least a pixel, the underline just below the
/// baseline and the strike through the middle of the x-height (provisional fractions: the font's own are not read yet).
///
/// A span whose em size is not finite and positive is left out and counted in `dropped`, and the others are laid out without it. A
/// non-finite origin, or a font that is not in `fonts`, drops every span. Empty text, and text with nothing to draw, adds no glyph item.
pub fn lower_spans(x: f32, y: f32, spans: &[Span], fonts: &Fonts, max_width: f32, glyph_base: usize) -> Lowered {
    lower_spans_in(x, y, max_width, f32::INFINITY, Align::START, spans, fonts, glyph_base)
}

/// [`lower_spans`] for a box: the spans wrap in `width` and are placed in the box of `width` by `height` whose top left corner is `(x, y)`
/// as `align` says, so a button's label can be centered. Each line moves right by `align.h` of the width that line leaves unused (a line
/// that is the width, or wider, does not move, and a line never moves left), and the lines together move down by `align.v` of the height
/// they leave unused (text taller than the box starts at the top). An infinite or NaN width or height leaves nothing to share out, so
/// that axis does not move; `Align::START` is `lower_spans`. Highlights, glyphs, underlines and strikes all move with their line.
#[allow(clippy::too_many_arguments)]
pub fn lower_spans_in(x: f32, y: f32, width: f32, height: f32, align: Align, spans: &[Span], fonts: &Fonts, glyph_base: usize) -> Lowered {
    let max_width = width;
    let mut out = Lowered::default();
    if !(x.is_finite() && y.is_finite()) {
        out.dropped = spans.len() as u32;
        return out;
    }
    let bad = |s: &Span| !(s.style.size.is_finite() && s.style.size > 0.0);
    let kept: Vec<Span>;
    let spans = if spans.iter().any(bad) {
        out.dropped = spans.iter().filter(|s| bad(s)).count() as u32;
        kept = spans.iter().filter(|s| !bad(s)).cloned().collect();
        &kept[..]
    } else {
        spans
    };
    let Some(lay) = layout_spans(fonts, spans, max_width) else {
        out.dropped += spans.len() as u32;
        return out;
    };
    let base = lay.lines.first().map_or(0.0, |l| l.baseline);

    // How far each line and the whole text move to stand where `align` says in the box.
    let a = align.clamped();
    let line_dx: Vec<f32> = lay.lines.iter().map(|l| if width.is_finite() && a.h > 0.0 { ((width - l.width) * a.h).max(0.0) } else { 0.0 }).collect();
    let dy = if height.is_finite() && a.v > 0.0 { ((height - lay.height) * a.v).max(0.0) } else { 0.0 };
    let y = y + dy;

    // The pen of every glyph along its line, and the segments of lines that one span covers.
    let mut pens = Vec::with_capacity(lay.glyphs.len());
    let mut line_of = Vec::with_capacity(lay.glyphs.len());
    let mut segments: Vec<Segment> = Vec::new();
    for (li, line) in lay.lines.iter().enumerate() {
        let mut pen = 0.0f32;
        for i in line.glyphs.clone() {
            let owner = lay.owners[i] as usize;
            let end = pen + lay.glyphs[i].x_advance;
            match segments.last_mut() {
                Some(seg) if seg.line == li && seg.span == owner => seg.x1 = end,
                _ => segments.push(Segment { span: owner, line: li, x0: pen, x1: end }),
            }
            pens.push(pen);
            line_of.push(li);
            pen = end;
        }
    }

    let rect = |color: u32, rx: f32, ry: f32, w: f32, h: f32| PaintItem { kind: KIND_RECT, color, a: rx, b: ry, c: w, d: h, ..PaintItem::default() };
    for seg in &segments {
        if let Some(color) = spans[seg.span].look.highlight {
            let (w, line) = (seg.x1 - seg.x0, &lay.lines[seg.line]);
            if w > 0.0 {
                out.items.push(rect(color, x + line_dx[seg.line] + seg.x0, y + line.top, w, line.height));
            }
        }
    }

    for (i, g) in lay.glyphs.iter().enumerate() {
        out.glyphs.push(GlyphPos { glyph: g.glyph.0, x: pens[i] + line_dx[line_of[i]] + g.x_offset, y: lay.lines[line_of[i]].baseline - base + g.y_offset });
    }
    let n = lay.glyphs.len();
    let mut start = 0usize;
    for k in 1..=n {
        let same = k < n && lay.owners[k] == lay.owners[start] && lay.glyphs[k].font == lay.glyphs[start].font;
        if same {
            continue;
        }
        let span = &spans[lay.owners[start] as usize];
        out.items.push(PaintItem {
            kind: KIND_GLYPHS,
            color: span.look.color,
            a: x,
            b: y + base,
            c: lay.glyphs[start].font.0 as f32,
            d: 0.0,
            extra: span.style.size,
            text_start: (glyph_base + start) as u32,
            text_len: (k - start) as u32,
        });
        start = k;
    }

    for seg in &segments {
        let span = &spans[seg.span];
        let w = seg.x1 - seg.x0;
        if w <= 0.0 || !(span.look.underline || span.look.strike) {
            continue;
        }
        let em = span.style.size;
        let thick = (em * DECORATION_EM).max(1.0);
        let baseline = y + lay.lines[seg.line].baseline;
        if span.look.underline {
            out.items.push(rect(span.look.color, x + line_dx[seg.line] + seg.x0, baseline + em * UNDERLINE_BELOW_EM, w, thick));
        }
        if span.look.strike {
            out.items.push(rect(span.look.color, x + line_dx[seg.line] + seg.x0, baseline - em * STRIKE_ABOVE_EM - thick / 2.0, w, thick));
        }
    }
    out
}
