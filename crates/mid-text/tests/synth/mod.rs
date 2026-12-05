// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "font.rs"
// ============================================================================
//! A tiny TrueType writer for tests: it builds fonts whose every byte is known, so a test can state the answer by hand.

#![allow(dead_code)]

pub fn be16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_be_bytes());
}
pub fn be32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_be_bytes());
}

/// A point of a simple glyph: x, y, on the curve.
pub type P = (i16, i16, bool);

/// The bytes of a simple glyph made of contours of points, every coordinate a 16-bit delta.
pub fn simple_glyph(contours: &[Vec<P>]) -> Vec<u8> {
    let pts: Vec<P> = contours.iter().flatten().copied().collect();
    let (x0, x1) = (pts.iter().map(|p| p.0).min().unwrap_or(0), pts.iter().map(|p| p.0).max().unwrap_or(0));
    let (y0, y1) = (pts.iter().map(|p| p.1).min().unwrap_or(0), pts.iter().map(|p| p.1).max().unwrap_or(0));
    let mut v = Vec::new();
    be16(&mut v, contours.len() as u16);
    for b in [x0, y0, x1, y1] {
        be16(&mut v, b as u16);
    }
    let mut end = 0usize;
    for c in contours {
        end += c.len();
        be16(&mut v, (end - 1) as u16);
    }
    be16(&mut v, 0); // no instructions
    for p in &pts {
        v.push(u8::from(p.2));
    }
    let mut prev = 0i16;
    for p in &pts {
        be16(&mut v, p.0.wrapping_sub(prev) as u16);
        prev = p.0;
    }
    prev = 0;
    for p in &pts {
        be16(&mut v, p.1.wrapping_sub(prev) as u16);
        prev = p.1;
    }
    v
}

/// One component of a composite glyph.
pub struct Comp {
    pub glyph: u16,
    pub dx: i16,
    pub dy: i16,
    /// A uniform scale as F2Dot14, if any.
    pub scale: Option<i16>,
    /// Flags added to the usual ones (such as 0x0800, scaled component offset).
    pub extra: u16,
    /// Place by matching points instead of an offset (the xy flag left clear).
    pub by_points: bool,
}

pub fn comp(glyph: u16, dx: i16, dy: i16) -> Comp {
    Comp { glyph, dx, dy, scale: None, extra: 0, by_points: false }
}

/// The bytes of a composite glyph whose box starts at `x_min`.
pub fn composite_glyph(x_min: i16, comps: &[Comp]) -> Vec<u8> {
    let mut v = Vec::new();
    be16(&mut v, 0xFFFF);
    for b in [x_min, 0, x_min, 0] {
        be16(&mut v, b as u16);
    }
    for (i, c) in comps.iter().enumerate() {
        let mut flags = 0x0001 | c.extra; // words
        if !c.by_points {
            flags |= 0x0002;
        }
        if c.scale.is_some() {
            flags |= 0x0008;
        }
        if i + 1 < comps.len() {
            flags |= 0x0020;
        }
        be16(&mut v, flags);
        be16(&mut v, c.glyph);
        be16(&mut v, c.dx as u16);
        be16(&mut v, c.dy as u16);
        if let Some(s) = c.scale {
            be16(&mut v, s as u16);
        }
    }
    v
}

pub struct Glyph {
    pub advance: u16,
    pub lsb: i16,
    pub data: Vec<u8>,
}

pub fn glyph(advance: u16, lsb: i16, data: Vec<u8>) -> Glyph {
    Glyph { advance, lsb, data }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Cmap {
    /// Format 4, one segment per character, glyph found by `idDelta`.
    Four,
    /// Format 4, one segment over a run of characters, glyphs found through `idRangeOffset`.
    FourArray,
    /// Format 12, one group per character.
    Twelve,
}

pub struct Spec {
    pub upem: u16,
    pub ascent: i16,
    pub descent: i16,
    pub gap: i16,
    pub glyphs: Vec<Glyph>,
    pub cmap: Vec<(u32, u16)>,
    pub cmap_style: Cmap,
    pub kern: Option<Vec<(u16, u16, i16)>>,
    pub long_loca: bool,
}

impl Spec {
    pub fn new(glyphs: Vec<Glyph>, cmap: Vec<(u32, u16)>) -> Spec {
        Spec { upem: 1000, ascent: 800, descent: -200, gap: 100, glyphs, cmap, cmap_style: Cmap::Four, kern: None, long_loca: true }
    }

    pub fn build(&self) -> Vec<u8> {
        let n = self.glyphs.len();
        let mut tables: Vec<(&[u8; 4], Vec<u8>)> = Vec::new();

        let mut head = vec![0u8; 54];
        head[18..20].copy_from_slice(&self.upem.to_be_bytes());
        head[50..52].copy_from_slice(&(self.long_loca as i16).to_be_bytes());
        tables.push((b"head", head));

        let mut hhea = vec![0u8; 36];
        hhea[4..6].copy_from_slice(&self.ascent.to_be_bytes());
        hhea[6..8].copy_from_slice(&self.descent.to_be_bytes());
        hhea[8..10].copy_from_slice(&self.gap.to_be_bytes());
        hhea[34..36].copy_from_slice(&(n as u16).to_be_bytes());
        tables.push((b"hhea", hhea));

        let mut maxp = vec![0u8; 32];
        maxp[4..6].copy_from_slice(&(n as u16).to_be_bytes());
        tables.push((b"maxp", maxp));

        let mut hmtx = Vec::new();
        for g in &self.glyphs {
            be16(&mut hmtx, g.advance);
            be16(&mut hmtx, g.lsb as u16);
        }
        tables.push((b"hmtx", hmtx));

        let (mut loca, mut glyf) = (Vec::new(), Vec::new());
        for g in &self.glyphs {
            if self.long_loca {
                be32(&mut loca, glyf.len() as u32);
            } else {
                be16(&mut loca, (glyf.len() / 2) as u16);
            }
            glyf.extend_from_slice(&g.data);
            if glyf.len() % 2 == 1 {
                glyf.push(0);
            }
        }
        if self.long_loca {
            be32(&mut loca, glyf.len() as u32);
        } else {
            be16(&mut loca, (glyf.len() / 2) as u16);
        }
        tables.push((b"loca", loca));
        tables.push((b"glyf", glyf));
        tables.push((b"cmap", self.cmap_table()));
        if let Some(pairs) = &self.kern {
            let mut k = Vec::new();
            be16(&mut k, 0);
            be16(&mut k, 1);
            be16(&mut k, 0);
            be16(&mut k, (14 + 6 * pairs.len()) as u16);
            be16(&mut k, 0x0001);
            be16(&mut k, pairs.len() as u16);
            k.extend_from_slice(&[0; 6]);
            let mut sorted = pairs.clone();
            sorted.sort();
            for (l, r, v) in sorted {
                be16(&mut k, l);
                be16(&mut k, r);
                be16(&mut k, v as u16);
            }
            tables.push((b"kern", k));
        }
        assemble(tables)
    }

    fn cmap_table(&self) -> Vec<u8> {
        let mut map = self.cmap.clone();
        map.sort();
        let mut sub = Vec::new();
        match self.cmap_style {
            Cmap::Four | Cmap::FourArray => {
                let mut segs: Vec<(u16, u16, u16, Vec<u16>)> = Vec::new(); // start, end, delta, glyph array (empty: delta style)
                if self.cmap_style == Cmap::Four {
                    for &(c, g) in &map {
                        segs.push((c as u16, c as u16, g.wrapping_sub(c as u16), Vec::new()));
                    }
                } else if !map.is_empty() {
                    let (a, b) = (map[0].0 as u16, map[map.len() - 1].0 as u16);
                    let arr: Vec<u16> = (a..=b).map(|c| map.iter().find(|m| m.0 == c as u32).map_or(0, |m| m.1)).collect();
                    segs.push((a, b, 0, arr));
                }
                segs.push((0xFFFF, 0xFFFF, 1, Vec::new()));
                let sc = segs.len();
                let array_total: usize = segs.iter().map(|s| s.3.len()).sum();
                let len = 16 + 8 * sc + 2 * array_total;
                be16(&mut sub, 4);
                be16(&mut sub, len as u16);
                be16(&mut sub, 0);
                be16(&mut sub, (sc * 2) as u16);
                sub.extend_from_slice(&[0; 6]);
                for s in &segs {
                    be16(&mut sub, s.1);
                }
                be16(&mut sub, 0);
                for s in &segs {
                    be16(&mut sub, s.0);
                }
                for s in &segs {
                    be16(&mut sub, s.2);
                }
                // idRangeOffset: from its own position to the glyph array entry for the segment's first character
                let mut array_pos = 0usize;
                for (i, s) in segs.iter().enumerate() {
                    if s.3.is_empty() {
                        be16(&mut sub, 0);
                    } else {
                        // relative to this entry's own position; the glyph array starts right after the last entry
                        be16(&mut sub, (2 * (sc - i + array_pos)) as u16);
                        array_pos += s.3.len();
                    }
                }
                for s in &segs {
                    for &g in &s.3 {
                        be16(&mut sub, g);
                    }
                }
            }
            Cmap::Twelve => {
                be16(&mut sub, 12);
                be16(&mut sub, 0);
                be32(&mut sub, (16 + 12 * map.len()) as u32);
                be32(&mut sub, 0);
                be32(&mut sub, map.len() as u32);
                for &(c, g) in &map {
                    be32(&mut sub, c);
                    be32(&mut sub, c);
                    be32(&mut sub, g as u32);
                }
            }
        }
        let mut t = Vec::new();
        be16(&mut t, 0);
        be16(&mut t, 1);
        let (platform, encoding) = if self.cmap_style == Cmap::Twelve { (3, 10) } else { (3, 1) };
        be16(&mut t, platform);
        be16(&mut t, encoding);
        be32(&mut t, 12);
        t.extend_from_slice(&sub);
        t
    }
}

/// Lays tables out behind a directory.
pub fn assemble(mut tables: Vec<(&[u8; 4], Vec<u8>)>) -> Vec<u8> {
    tables.sort_by_key(|t| *t.0);
    let n = tables.len();
    let mut out = Vec::new();
    be32(&mut out, 0x0001_0000);
    be16(&mut out, n as u16);
    be16(&mut out, 0);
    be16(&mut out, 0);
    be16(&mut out, 0);
    let offset = 12 + 16 * n;
    let mut body = Vec::new();
    for (tag, data) in &tables {
        out.extend_from_slice(*tag);
        be32(&mut out, 0);
        be32(&mut out, (offset + body.len()) as u32);
        be32(&mut out, data.len() as u32);
        body.extend_from_slice(data);
        while body.len() % 4 != 0 {
            body.push(0);
        }
    }
    out.extend_from_slice(&body);
    out
}
