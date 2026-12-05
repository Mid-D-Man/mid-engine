// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "glyf.rs"
// ============================================================================
//! Glyph outlines from the `glyf` table: simple glyphs and composites, emitted as lines and quadratic curves.
//!
//! The geometry is exact in `f32`: a point is a font-unit integer, or an implied on-curve point halfway between two integers, or a point
//! of a composite's component moved by its transform. Nothing is rounded, so an outline scales to any size without a change of shape.

use crate::font::Font;
use crate::outline::OutlineSink;
use crate::reader::{i16_at, u16_at, u8_at};
use crate::types::GlyphId;

/// How much work one outline may cost: components visited in all, and how deep composites may nest. A hostile composite graph is
/// otherwise exponential.
const MAX_COMPONENTS: u32 = 4096;
const MAX_DEPTH: u32 = 8;
const MAX_POINTS: usize = 1 << 17;

#[derive(Clone, Copy, Debug)]
struct Pt {
    x: f32,
    y: f32,
    on: bool,
}

/// The points of an outline and where each contour ends (the index of its last point).
#[derive(Default)]
struct Points {
    pts: Vec<Pt>,
    ends: Vec<usize>,
}

impl Font {
    /// The data of a glyph in the `glyf` table, `None` if the glyph is out of range or its entry is broken. An empty slice is a glyph with
    /// no outline, such as the space.
    fn glyph_data(&self, glyph: GlyphId) -> Option<&[u8]> {
        if glyph.0 >= self.num_glyphs() {
            return None;
        }
        let i = glyph.0 as usize;
        let (a, b) = if self.long_loca {
            (crate::reader::u32_at(&self.data, self.loca.off + 4 * i)? as usize, crate::reader::u32_at(&self.data, self.loca.off + 4 * i + 4)? as usize)
        } else {
            (2 * u16_at(&self.data, self.loca.off + 2 * i)? as usize, 2 * u16_at(&self.data, self.loca.off + 2 * i + 2)? as usize)
        };
        if a > b || b > self.glyf.len {
            return None;
        }
        self.data.get(self.glyf.off + a..self.glyf.off + b)
    }

    /// Draws a glyph's outline into `sink` in font units, y up. Returns `false` when the glyph does not exist or its data is broken (nothing
    /// is drawn then) and `true` otherwise, including for a glyph with no outline.
    pub fn outline(&self, glyph: GlyphId, sink: &mut dyn OutlineSink) -> bool {
        let mut p = Points::default();
        let mut budget = MAX_COMPONENTS;
        if self.collect(glyph, 0, &mut budget, &mut p).is_none() {
            return false;
        }
        // The glyph's origin is where its left side bearing says: the outline is shifted so that its leftmost point is at the bearing from
        // `hmtx`. Almost every glyph already is; some are a unit off, and FreeType and Skrifa apply this too.
        if let (Some(d), Some(lsb)) = (self.glyph_data(glyph), self.lsb_units(glyph)) {
            if let Some(x_min) = i16_at(d, 2) {
                let shift = lsb as f32 - x_min as f32;
                if shift != 0.0 {
                    for q in &mut p.pts {
                        q.x += shift;
                    }
                }
            }
        }
        let mut start = 0usize;
        for &end in &p.ends {
            if end < start || end >= p.pts.len() {
                return false;
            }
            emit_contour(&p.pts[start..=end], sink);
            start = end + 1;
        }
        true
    }

    fn collect(&self, glyph: GlyphId, depth: u32, budget: &mut u32, out: &mut Points) -> Option<()> {
        if depth > MAX_DEPTH || *budget == 0 {
            return None;
        }
        *budget -= 1;
        let d = self.glyph_data(glyph)?;
        if d.is_empty() {
            return Some(());
        }
        let n_contours = i16_at(d, 0)?;
        if n_contours >= 0 {
            simple(d, n_contours as usize, out)
        } else {
            self.composite(d, depth, budget, out)
        }
    }

    fn composite(&self, d: &[u8], depth: u32, budget: &mut u32, out: &mut Points) -> Option<()> {
        const ARG_WORDS: u16 = 0x0001;
        const ARGS_ARE_XY: u16 = 0x0002;
        const HAVE_SCALE: u16 = 0x0008;
        const MORE: u16 = 0x0020;
        const HAVE_XY_SCALE: u16 = 0x0040;
        const HAVE_2X2: u16 = 0x0080;
        const SCALED_OFFSET: u16 = 0x0800;
        const UNSCALED_OFFSET: u16 = 0x1000;
        let mut p = 10usize;
        loop {
            let flags = u16_at(d, p)?;
            let child = u16_at(d, p + 2)? as u32;
            p += 4;
            let (a, b) = if flags & ARG_WORDS != 0 {
                let r = (i16_at(d, p)? as i32, i16_at(d, p + 2)? as i32);
                p += 4;
                r
            } else if flags & ARGS_ARE_XY != 0 {
                let r = (u8_at(d, p)? as i8 as i32, u8_at(d, p + 1)? as i8 as i32);
                p += 2;
                r
            } else {
                let r = (u8_at(d, p)? as i32, u8_at(d, p + 1)? as i32);
                p += 2;
                r
            };
            let f2dot14 = |o: usize| i16_at(d, o).map(|v| v as f32 / 16384.0);
            // x' = xx * x + yx * y ; y' = xy * x + yy * y
            let (mut xx, mut xy, mut yx, mut yy) = (1.0f32, 0.0f32, 0.0f32, 1.0f32);
            if flags & HAVE_SCALE != 0 {
                xx = f2dot14(p)?;
                yy = xx;
                p += 2;
            } else if flags & HAVE_XY_SCALE != 0 {
                xx = f2dot14(p)?;
                yy = f2dot14(p + 2)?;
                p += 4;
            } else if flags & HAVE_2X2 != 0 {
                xx = f2dot14(p)?;
                xy = f2dot14(p + 2)?;
                yx = f2dot14(p + 4)?;
                yy = f2dot14(p + 6)?;
                p += 8;
            }
            if flags & ARGS_ARE_XY != 0 {
                let mut child_pts = Points::default();
                self.collect(GlyphId(child), depth + 1, budget, &mut child_pts)?;
                let (mut dx, mut dy) = (a as f32, b as f32);
                if flags & SCALED_OFFSET != 0 && flags & UNSCALED_OFFSET == 0 {
                    let (sx, sy) = (xx * dx + yx * dy, xy * dx + yy * dy);
                    dx = sx;
                    dy = sy;
                }
                let base = out.pts.len();
                if base + child_pts.pts.len() > MAX_POINTS {
                    return None;
                }
                for q in &child_pts.pts {
                    out.pts.push(Pt { x: xx * q.x + yx * q.y + dx, y: xy * q.x + yy * q.y + dy, on: q.on });
                }
                out.ends.extend(child_pts.ends.iter().map(|e| e + base));
            }
            // A component placed by matching points (the flag clear) is skipped: no font of the bundled set uses it.
            if flags & MORE == 0 {
                return Some(());
            }
        }
    }
}

/// Decodes a simple glyph: contour ends, flags, then the x and y coordinates as deltas.
fn simple(d: &[u8], n_contours: usize, out: &mut Points) -> Option<()> {
    let mut p = 10usize;
    let mut ends = Vec::with_capacity(n_contours);
    for i in 0..n_contours {
        ends.push(u16_at(d, p + 2 * i)? as usize);
    }
    p += 2 * n_contours;
    if ends.windows(2).any(|w| w[1] < w[0]) {
        return None;
    }
    let n_points = ends.last().map_or(0, |&e| e + 1);
    let instr = u16_at(d, p)? as usize;
    p = p.checked_add(2 + instr)?;

    let mut flags: Vec<u8> = Vec::with_capacity(n_points);
    while flags.len() < n_points {
        let f = u8_at(d, p)?;
        p += 1;
        flags.push(f);
        if f & 8 != 0 {
            let repeat = u8_at(d, p)? as usize;
            p += 1;
            for _ in 0..repeat {
                if flags.len() < n_points {
                    flags.push(f);
                }
            }
        }
    }
    let mut xs = Vec::with_capacity(n_points);
    let mut x = 0i32;
    for &f in &flags {
        if f & 2 != 0 {
            let v = u8_at(d, p)? as i32;
            p += 1;
            x += if f & 16 != 0 { v } else { -v };
        } else if f & 16 == 0 {
            x += i16_at(d, p)? as i32;
            p += 2;
        }
        xs.push(x);
    }
    let base = out.pts.len();
    if base + n_points > MAX_POINTS {
        return None;
    }
    let mut y = 0i32;
    for (i, &f) in flags.iter().enumerate() {
        if f & 4 != 0 {
            let v = u8_at(d, p)? as i32;
            p += 1;
            y += if f & 32 != 0 { v } else { -v };
        } else if f & 32 == 0 {
            y += i16_at(d, p)? as i32;
            p += 2;
        }
        out.pts.push(Pt { x: xs[i] as f32, y: y as f32, on: f & 1 != 0 });
    }
    out.ends.extend(ends.iter().map(|e| e + base));
    Some(())
}

fn mid(a: Pt, b: Pt) -> (f32, f32) {
    ((a.x + b.x) * 0.5, (a.y + b.y) * 0.5)
}

/// Emits one contour, in the order FreeType's outline decomposition uses: the start is the first point if it is on
/// the curve, else the last point if that is, else the middle of the two; every pair of off-curve points has an implied on-curve point
/// halfway between; the contour is closed with `close()`, which draws the straight line back to the start if the last point is not there.
fn emit_contour(pts: &[Pt], sink: &mut dyn OutlineSink) {
    let n = pts.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        // A contour of one point has no area. Fonts use it as an anchor; it is drawn as a move and a close, as a path library would.
        sink.move_to(pts[0].x, pts[0].y);
        sink.close();
        return;
    }
    let mut limit = n as isize - 1;
    let mut p: isize;
    let start: (f32, f32);
    if pts[0].on {
        start = (pts[0].x, pts[0].y);
        p = 0;
    } else {
        if pts[n - 1].on {
            start = (pts[n - 1].x, pts[n - 1].y);
            limit -= 1;
        } else {
            start = mid(pts[0], pts[n - 1]);
        }
        p = -1;
    }
    sink.move_to(start.0, start.1);
    while p < limit {
        p += 1;
        let pt = pts[p as usize];
        if pt.on {
            sink.line_to(pt.x, pt.y);
            continue;
        }
        let mut ctl = pt;
        loop {
            if p < limit {
                p += 1;
                let v = pts[p as usize];
                if v.on {
                    sink.quad_to(ctl.x, ctl.y, v.x, v.y);
                    break;
                }
                let m = mid(ctl, v);
                sink.quad_to(ctl.x, ctl.y, m.0, m.1);
                ctl = v;
            } else {
                sink.quad_to(ctl.x, ctl.y, start.0, start.1);
                sink.close();
                return;
            }
        }
    }
    sink.close();
}
