// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "font.rs"
// ============================================================================
//! The font file: the table directory, the tables a Latin tier needs, the character map and the pair kerning.
//!
//! Every read is bounds-checked and a table that does not hold together is an error or a missing answer, never a panic, so a font file
//! that is damaged or hostile cannot take the program down.

use core::fmt;

use crate::reader::{i16_at, u16_at, u32_at};
use crate::types::GlyphId;

/// Why a font could not be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FontError {
    /// The file ends inside something the reader needs.
    Truncated,
    /// The file does not start like a TrueType font or collection.
    NotTrueType,
    /// A kind of font this reader does not handle, such as CFF outlines.
    Unsupported(&'static str),
    /// A table the reader needs is not in the file.
    MissingTable(&'static str),
    /// A table is there and does not make sense.
    BadTable(&'static str),
}

impl fmt::Display for FontError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FontError::Truncated => f.write_str("the font file is truncated"),
            FontError::NotTrueType => f.write_str("not a TrueType font"),
            FontError::Unsupported(what) => write!(f, "unsupported font: {what}"),
            FontError::MissingTable(t) => write!(f, "the font has no '{t}' table"),
            FontError::BadTable(t) => write!(f, "the '{t}' table is malformed"),
        }
    }
}

impl std::error::Error for FontError {}

/// A byte range of the file.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Span {
    pub off: usize,
    pub len: usize,
}

#[derive(Clone, Copy, Debug)]
enum CmapFormat {
    Four,
    Twelve,
}

/// A TrueType font: the file's bytes and what was read from them once.
#[derive(Clone, Debug)]
pub struct Font {
    pub(crate) data: Vec<u8>,
    units_per_em: u16,
    ascent: i16,
    descent: i16,
    line_gap: i16,
    num_glyphs: u16,
    num_h_metrics: u16,
    hmtx: Span,
    pub(crate) loca: Span,
    pub(crate) glyf: Span,
    pub(crate) long_loca: bool,
    cmap: Span,
    cmap_format: CmapFormat,
    /// The pairs of the first horizontal format 0 `kern` subtable: absolute offset of the first pair and how many.
    kern: Option<(usize, usize)>,
}

const SFNT_TRUETYPE: u32 = 0x0001_0000;
const SFNT_TRUE: u32 = 0x7472_7565; // 'true'
const SFNT_OTTO: u32 = 0x4F54_544F; // 'OTTO'
const SFNT_TTCF: u32 = 0x7474_6366; // 'ttcf'

/// Looks a table up by its tag in the directory that starts at `base`.
fn find_table(data: &[u8], base: usize, count: usize, tag: &[u8; 4]) -> Option<Span> {
    for i in 0..count {
        let rec = base.checked_add(12)?.checked_add(i.checked_mul(16)?)?;
        if data.get(rec..rec.checked_add(4)?)? == tag {
            let off = u32_at(data, rec.checked_add(8)?)? as usize;
            let len = u32_at(data, rec.checked_add(12)?)? as usize;
            if off.checked_add(len)? <= data.len() {
                return Some(Span { off, len });
            }
            return None;
        }
    }
    None
}

impl Font {
    /// Reads a font from its file bytes. A collection yields its first font.
    pub fn parse(data: Vec<u8>) -> Result<Font, FontError> {
        let d = &data[..];
        let mut base = 0usize;
        let mut sfnt = u32_at(d, 0).ok_or(FontError::Truncated)?;
        if sfnt == SFNT_TTCF {
            if u32_at(d, 8).ok_or(FontError::Truncated)? == 0 {
                return Err(FontError::BadTable("ttcf"));
            }
            base = u32_at(d, 12).ok_or(FontError::Truncated)? as usize;
            sfnt = u32_at(d, base).ok_or(FontError::Truncated)?;
        }
        match sfnt {
            SFNT_TRUETYPE | SFNT_TRUE => {}
            SFNT_OTTO => return Err(FontError::Unsupported("CFF outlines (OpenType 'OTTO')")),
            _ => return Err(FontError::NotTrueType),
        }
        let count = u16_at(d, base + 4).ok_or(FontError::Truncated)? as usize;
        let table = |tag: &'static [u8; 4], name: &'static str| find_table(d, base, count, tag).ok_or(FontError::MissingTable(name));

        let head = table(b"head", "head")?;
        let hhea = table(b"hhea", "hhea")?;
        let maxp = table(b"maxp", "maxp")?;
        let hmtx = table(b"hmtx", "hmtx")?;
        let loca = table(b"loca", "loca")?;
        let glyf = table(b"glyf", "glyf")?;
        let cmap = table(b"cmap", "cmap")?;

        if head.len < 54 {
            return Err(FontError::BadTable("head"));
        }
        let units_per_em = u16_at(d, head.off + 18).ok_or(FontError::Truncated)?;
        if !(16..=16384).contains(&units_per_em) {
            return Err(FontError::BadTable("head"));
        }
        let long_loca = match i16_at(d, head.off + 50).ok_or(FontError::Truncated)? {
            0 => false,
            1 => true,
            _ => return Err(FontError::BadTable("head")),
        };
        if maxp.len < 6 {
            return Err(FontError::BadTable("maxp"));
        }
        let num_glyphs = u16_at(d, maxp.off + 4).ok_or(FontError::Truncated)?;
        if num_glyphs == 0 {
            return Err(FontError::BadTable("maxp"));
        }
        if hhea.len < 36 {
            return Err(FontError::BadTable("hhea"));
        }
        let ascent = i16_at(d, hhea.off + 4).ok_or(FontError::Truncated)?;
        let descent = i16_at(d, hhea.off + 6).ok_or(FontError::Truncated)?;
        let line_gap = i16_at(d, hhea.off + 8).ok_or(FontError::Truncated)?;
        let num_h_metrics = u16_at(d, hhea.off + 34).ok_or(FontError::Truncated)?;
        if num_h_metrics == 0 || hmtx.len < 4 * num_h_metrics as usize {
            return Err(FontError::BadTable("hmtx"));
        }
        let loca_entries = num_glyphs as usize + 1;
        if loca.len < loca_entries * if long_loca { 4 } else { 2 } {
            return Err(FontError::BadTable("loca"));
        }
        let (cmap_span, cmap_format) = pick_cmap(d, cmap).ok_or(FontError::MissingTable("cmap (a Unicode format 4 or 12 subtable)"))?;
        let kern = find_table(d, base, count, b"kern").and_then(|k| first_kern_pairs(d, k));

        Ok(Font {
            data,
            units_per_em,
            ascent,
            descent,
            line_gap,
            num_glyphs,
            num_h_metrics,
            hmtx,
            loca,
            glyf,
            long_loca,
            cmap: cmap_span,
            cmap_format,
            kern,
        })
    }

    /// Font units in one em.
    pub fn units_per_em(&self) -> u16 {
        self.units_per_em
    }

    /// The typographic ascent from `hhea`, in font units, above the baseline.
    pub fn ascent(&self) -> i16 {
        self.ascent
    }

    /// The typographic descent from `hhea`, in font units; negative below the baseline.
    pub fn descent(&self) -> i16 {
        self.descent
    }

    /// The extra space between lines from `hhea`, in font units.
    pub fn line_gap(&self) -> i16 {
        self.line_gap
    }

    /// The number of glyphs, `.notdef` included.
    pub fn num_glyphs(&self) -> u32 {
        self.num_glyphs as u32
    }

    /// The glyph for a character, or glyph 0 (the font's missing-glyph shape) when the font has none.
    pub fn glyph_id(&self, c: char) -> GlyphId {
        GlyphId(self.map(c as u32).unwrap_or(0))
    }

    /// The glyph for a character, `None` when the font has no glyph for it.
    pub fn map(&self, c: u32) -> Option<u32> {
        let s = self.data.get(self.cmap.off..self.cmap.off.checked_add(self.cmap.len)?)?;
        let g = match self.cmap_format {
            CmapFormat::Four => lookup_format4(s, c)?,
            CmapFormat::Twelve => lookup_format12(s, c)?,
        };
        (g != 0 && g < self.num_glyphs as u32).then_some(g)
    }

    /// A glyph's horizontal advance in font units. A glyph past the end of the font has the advance of glyph 0.
    pub fn advance_units(&self, glyph: GlyphId) -> u16 {
        let g = if glyph.0 < self.num_glyphs as u32 { glyph.0 as usize } else { 0 };
        let i = g.min(self.num_h_metrics as usize - 1);
        u16_at(&self.data, self.hmtx.off + 4 * i).unwrap_or(0)
    }

    /// A glyph's left side bearing from `hmtx`, in font units. `None` for a glyph past the table or a table too short to hold it.
    pub(crate) fn lsb_units(&self, glyph: GlyphId) -> Option<i16> {
        let g = glyph.0 as usize;
        let n = self.num_h_metrics as usize;
        let at = if g < n { self.hmtx.off + 4 * g + 2 } else { self.hmtx.off + 4 * n + 2 * (g - n) };
        if at + 2 > self.hmtx.off + self.hmtx.len {
            return None;
        }
        i16_at(&self.data, at)
    }

    /// The kerning between a left and a right glyph in font units, 0 when there is none or the font has no `kern` table.
    pub fn kern_units(&self, left: GlyphId, right: GlyphId) -> i16 {
        let Some((off, n)) = self.kern else { return 0 };
        if left.0 > 0xFFFF || right.0 > 0xFFFF {
            return 0;
        }
        let key = (left.0 << 16) | right.0;
        let (mut lo, mut hi) = (0usize, n);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let p = off + 6 * mid;
            let (Some(l), Some(r)) = (u16_at(&self.data, p), u16_at(&self.data, p + 2)) else { return 0 };
            let k = ((l as u32) << 16) | r as u32;
            if k == key {
                return i16_at(&self.data, p + 4).unwrap_or(0);
            }
            if k < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        0
    }

    /// Whether the font has pair kerning this reader can use.
    pub fn has_kerning(&self) -> bool {
        self.kern.is_some()
    }
}

/// Chooses the best Unicode subtable the reader can use: format 12 for all of Unicode, then format 4 for the basic plane.
fn pick_cmap(d: &[u8], cmap: Span) -> Option<(Span, CmapFormat)> {
    let n = u16_at(d, cmap.off.checked_add(2)?)? as usize;
    let mut best: Option<(u32, Span, CmapFormat)> = None;
    for i in 0..n {
        let rec = cmap.off.checked_add(4)?.checked_add(i.checked_mul(8)?)?;
        let (Some(platform), Some(encoding), Some(rel)) = (u16_at(d, rec), u16_at(d, rec + 2), u32_at(d, rec + 4)) else { break };
        let off = cmap.off.checked_add(rel as usize)?;
        if off >= cmap.off + cmap.len {
            continue;
        }
        let Some(format) = u16_at(d, off) else { continue };
        let (fmt, declared) = match format {
            4 => (CmapFormat::Four, u16_at(d, off + 2).map(|v| v as usize)),
            12 => (CmapFormat::Twelve, u32_at(d, off + 4).map(|v| v as usize)),
            _ => continue,
        };
        // Unicode only: platform 3 encodings 1 and 10, platform 0 any.
        let score = match (platform, encoding, matches!(fmt, CmapFormat::Twelve)) {
            (3, 10, true) | (0, 4, true) | (0, 6, true) => 4,
            (3, 1, false) | (0, 3, false) => 3,
            (0, _, true) => 3,
            (0, _, false) => 2,
            _ => continue,
        };
        let end = cmap.off + cmap.len;
        let len = declared.unwrap_or(end - off).min(end - off);
        if !matches!(best, Some((s, _, _)) if score <= s) {
            best = Some((score, Span { off, len }, fmt));
        }
    }
    best.map(|(_, s, f)| (s, f))
}

fn lookup_format4(s: &[u8], c: u32) -> Option<u32> {
    if c > 0xFFFF {
        return None;
    }
    let seg_x2 = u16_at(s, 6)? as usize;
    let seg = seg_x2 / 2;
    let (end_off, start_off, delta_off, range_off) = (14usize, 16 + seg_x2, 16 + 2 * seg_x2, 16 + 3 * seg_x2);
    let (mut lo, mut hi) = (0usize, seg);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if (u16_at(s, end_off + 2 * mid)? as u32) < c {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo == seg {
        return None;
    }
    let start = u16_at(s, start_off + 2 * lo)? as u32;
    if c < start {
        return None;
    }
    let delta = u16_at(s, delta_off + 2 * lo)? as u32;
    let ro = u16_at(s, range_off + 2 * lo)? as usize;
    if ro == 0 {
        return Some((c + delta) & 0xFFFF);
    }
    let addr = range_off + 2 * lo + ro + 2 * (c - start) as usize;
    let g = u16_at(s, addr)? as u32;
    if g == 0 {
        return None;
    }
    Some((g + delta) & 0xFFFF)
}

fn lookup_format12(s: &[u8], c: u32) -> Option<u32> {
    let n = (u32_at(s, 12)? as usize).min(s.len().saturating_sub(16) / 12);
    let (mut lo, mut hi) = (0usize, n);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if u32_at(s, 16 + 12 * mid + 4)? < c {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo == n {
        return None;
    }
    let g = 16 + 12 * lo;
    let (start, end, first) = (u32_at(s, g)?, u32_at(s, g + 4)?, u32_at(s, g + 8)?);
    if c < start || c > end {
        return None;
    }
    first.checked_add(c - start)
}

/// The first subtable that is horizontal, format 0, not cross-stream and not a minimum: the case of the OpenType `kern` table of
/// version 0 that fonts like DejaVu carry. Apple's version 1 table and the other formats are not read.
fn first_kern_pairs(d: &[u8], k: Span) -> Option<(usize, usize)> {
    if u16_at(d, k.off)? != 0 {
        return None;
    }
    let tables = u16_at(d, k.off + 2)? as usize;
    let end = k.off + k.len;
    let mut so = k.off + 4;
    for _ in 0..tables {
        let length = u16_at(d, so + 2)? as usize;
        let coverage = u16_at(d, so + 4)?;
        let (format, flags) = (coverage >> 8, coverage & 0xFF);
        if format == 0 && flags & 1 != 0 && flags & 2 == 0 && flags & 4 == 0 {
            let n = u16_at(d, so + 6)? as usize;
            let first = so + 14;
            let n = n.min(end.saturating_sub(first) / 6);
            return Some((first, n));
        }
        if length == 0 {
            return None;
        }
        so += length;
    }
    None
}
