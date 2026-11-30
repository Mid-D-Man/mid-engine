// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-raster.md, section "cover.rs"
// ============================================================================
//! The coverage accumulator: line segments in, coverage runs or an 8-bit mask
//! out.
//!
//! Each segment adds signed area to a grid of cells, one cell per pixel. The
//! running sum along a row of cells is the winding area at that pixel, and the
//! fill rule turns it into coverage. All arithmetic is integer, in 1/256 pixel
//! units, so a segment's total contribution is conserved exactly: nothing
//! leaks, whatever the rounding does to where it lands.
//!
//! The accumulator covers one rectangular region. Segments are cut against its
//! top and bottom; the part of a segment left of the region counts as a vertical
//! edge at its left side and the part right of it is dropped, which keeps the
//! winding inside correct without splitting the segment in x first.
//!
//! The cells live in a [`Scratch`] that outlives one shape, and each row
//! remembers the leftmost and rightmost cell a segment touched. Resolving walks
//! only that stretch of the row and hands out runs of equal coverage, so a long
//! thin shape costs its touched cells and not its bounding box.

use crate::clip::IRect;
use crate::fixed::{div_round, floor_div, ONE};
use crate::path::Segment;

/// Which areas count as inside a path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FillRule {
    /// Inside where the winding number is not zero.
    #[default]
    NonZero,
    /// Inside where the winding number is odd.
    EvenOdd,
}

/// Coverage of a region: one byte per pixel, 255 fully covered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mask {
    /// The pixels the mask describes.
    pub region: IRect,
    /// Row-major coverage, `region.width() * region.height()` bytes.
    pub data: Vec<u8>,
}

impl Mask {
    /// Coverage at an absolute pixel, zero outside the region.
    pub fn at(&self, x: i32, y: i32) -> u8 {
        let r = &self.region;
        if x < r.x0 || x >= r.x1 || y < r.y0 || y >= r.y1 {
            return 0;
        }
        self.data[(y - r.y0) as usize * r.width() as usize + (x - r.x0) as usize]
    }
}

/// The pixel region the segments touch, before any clipping, or `None` when
/// there are no segments.
pub fn bounds(segs: &[Segment]) -> Option<IRect> {
    let first = segs.first()?;
    let (mut x0, mut y0, mut x1, mut y1) = (first[0], first[1], first[0], first[1]);
    for s in segs {
        x0 = x0.min(s[0]).min(s[2]);
        x1 = x1.max(s[0]).max(s[2]);
        y0 = y0.min(s[1]).min(s[3]);
        y1 = y1.max(s[1]).max(s[3]);
    }
    Some(IRect::new(
        floor_div(x0, ONE) as i32,
        floor_div(y0, ONE) as i32,
        floor_div(x1 + ONE - 1, ONE) as i32,
        floor_div(y1 + ONE - 1, ONE) as i32,
    ))
}

/// Rasterizes `segs` into a coverage mask of `region`.
///
/// The mask is dense, one byte per pixel of the region. The canvas does not
/// use it: it asks [`rasterize_runs`] for the pixels that are covered.
pub fn rasterize(segs: &[Segment], region: IRect, rule: FillRule) -> Mask {
    if region.is_empty() {
        return Mask { region, data: Vec::new() };
    }
    let w = region.width() as usize;
    let mut data = vec![0u8; w * region.height() as usize];
    let mut scratch = Scratch::default();
    rasterize_runs(segs, region, rule, &mut scratch, &mut |y, x0, x1, c| {
        let row = (y - region.y0) as usize * w;
        data[row + (x0 - region.x0) as usize..row + (x1 - region.x0) as usize].fill(c);
    });
    Mask { region, data }
}

/// Memory the accumulator reuses from one shape to the next.
///
/// Between two calls every cell is zero, because [`rasterize_runs`] clears
/// what it touched. The cells grow to the largest region seen and are not
/// given back, so one scratch per canvas turns the per-shape allocation into a
/// one-time cost.
#[derive(Debug, Default)]
pub struct Scratch {
    cells: Vec<i32>,
    /// Per row: the leftmost cell touched and the rightmost one, inclusive.
    ext: Vec<[u32; 2]>,
    /// Set while a call runs. Still set at the start of the next call means
    /// the last one never finished (the callback unwound), so the cells are
    /// cleared in full before use.
    dirty: bool,
}

impl Scratch {
    /// Empty scratch memory; the first shape sizes it.
    pub fn new() -> Self {
        Self::default()
    }

    /// Cells currently held, for tests and for hosts that want to bound memory.
    pub fn capacity_cells(&self) -> usize {
        self.cells.len()
    }

    fn prepare(&mut self, w: usize, h: usize) {
        let need = (w + 1) * h;
        if self.dirty {
            self.cells.iter_mut().for_each(|c| *c = 0);
        }
        if self.cells.len() < need {
            // Zero by construction; a fresh vector asks the allocator for zeroed pages.
            self.cells = vec![0; need];
        }
        self.ext.clear();
        self.ext.resize(h, [UNTOUCHED, 0]);
        self.dirty = true;
    }
}

const UNTOUCHED: u32 = u32::MAX;

/// Rasterizes `segs` into `region` and reports the covered pixels as runs.
///
/// `emit(y, x0, x1, coverage)` is called for each run of pixels `x0..x1` on
/// row `y` that share one nonzero coverage, in row order and left to right
/// within a row, with absolute pixel coordinates inside `region`. A pixel is
/// in at most one run; pixels with zero coverage are in none. The coverage of
/// every pixel is what [`rasterize`] puts in the mask.
pub fn rasterize_runs(
    segs: &[Segment],
    region: IRect,
    rule: FillRule,
    scratch: &mut Scratch,
    emit: &mut impl FnMut(i32, i32, i32, u8),
) {
    if region.is_empty() {
        return;
    }
    let mut acc = Accum::new(region, scratch);
    for s in segs {
        acc.add(s[0], s[1], s[2], s[3]);
    }
    acc.resolve(rule, emit);
}

struct Accum<'a> {
    w: usize,
    h: usize,
    stride: usize,
    ox: i64,
    oy: i64,
    region: IRect,
    s: &'a mut Scratch,
}

impl<'a> Accum<'a> {
    fn new(region: IRect, s: &'a mut Scratch) -> Self {
        let (w, h) = (region.width() as usize, region.height() as usize);
        // One extra column takes whatever lands right of the region.
        s.prepare(w, h);
        Self { w, h, stride: w + 1, ox: region.x0 as i64 * ONE, oy: region.y0 as i64 * ONE, region, s }
    }

    fn add(&mut self, x0: i64, y0: i64, x1: i64, y1: i64) {
        if y0 == y1 {
            return;
        }
        let (x0, y0, x1, y1) = (x0 - self.ox, y0 - self.oy, x1 - self.ox, y1 - self.oy);
        // Work top to bottom and remember which way the segment really runs.
        let (dir, xa, ya, xb, yb) = if y0 < y1 { (1i64, x0, y0, x1, y1) } else { (-1, x1, y1, x0, y0) };
        let bottom = (self.h as i64) << 8;
        if yb <= 0 || ya >= bottom {
            return;
        }
        let (dx, dy) = (xb - xa, yb - ya);
        let x_at = |y: i64| -> i64 {
            if y == ya {
                xa
            } else if y == yb {
                xb
            } else {
                xa + div_round((y - ya) * dx, dy)
            }
        };
        let (ys, ye) = (ya.max(0), yb.min(bottom));
        let (first, last) = (ys >> 8, (ye - 1) >> 8);
        let (mut py, mut px) = (ys, x_at(ys));
        for row in first..=last {
            let ny = ye.min((row + 1) << 8);
            let nx = x_at(ny);
            self.row(row as usize, dir, px, py, nx, ny);
            px = nx;
            py = ny;
        }
    }

    // A piece of a segment inside one pixel row, from (xp, yp) to (xn, yn)
    // with yn > yp.
    fn row(&mut self, row: usize, dir: i64, xp: i64, yp: i64, xn: i64, yn: i64) {
        let wide = (self.w as i64) << 8;
        let (mut xl, mut yl, mut xr, mut yr) = if xp <= xn { (xp, yp, xn, yn) } else { (xn, yn, xp, yp) };

        if xl == xr {
            // Vertical piece.
            if xl >= wide {
                return;
            }
            let x = xl.max(0);
            self.span(row, dir, floor_div(x, ONE), x, x, yn - yp);
            return;
        }
        if xr <= 0 {
            // Wholly left of the region: it covers every pixel from column 0.
            self.span(row, dir, 0, 0, 0, yn - yp);
            return;
        }
        if xl >= wide {
            return;
        }
        let width = xr - xl;
        let ydiff = yr - yl;
        let (xl0, yl0) = (xl, yl);
        let y_at = move |x: i64| -> i64 { yl0 + div_round((x - xl0) * ydiff, width) };
        if xl < 0 {
            let y0 = y_at(0);
            self.span(row, dir, 0, 0, 0, (y0 - yl).abs());
            xl = 0;
            yl = y0;
        }
        if xr > wide {
            yr = y_at(wide);
            xr = wide;
        }
        let (mut px, mut py) = (xl, yl);
        let mut cell = floor_div(xl, ONE);
        let last = floor_div(xr - 1, ONE);
        while cell < last {
            let bx = (cell + 1) * ONE;
            let by = y_at(bx);
            self.span(row, dir, cell, px, bx, (by - py).abs());
            px = bx;
            py = by;
            cell += 1;
        }
        self.span(row, dir, cell, px, xr, (yr - py).abs());
    }

    // Adds a piece lying inside one cell: `d` rows of height at mean x between
    // `px` and `qx`. The left part of the cell gets `256 - f` and the cell to
    // its right gets `f`, where `f` is the mean x within the cell, so the pair
    // always adds up to `d * 256`. The row remembers the cells it touched.
    fn span(&mut self, row: usize, dir: i64, cell: i64, px: i64, qx: i64, d: i64) {
        if d == 0 {
            return;
        }
        let f = ((px + qx) >> 1) - cell * ONE;
        let s = dir * d;
        let i = row * self.stride + cell as usize;
        let cells = &mut self.s.cells;
        cells[i] = cells[i].wrapping_add((s * (ONE - f)) as i32);
        cells[i + 1] = cells[i + 1].wrapping_add((s * f) as i32);
        let c = cell as u32;
        let e = &mut self.s.ext[row];
        e[0] = e[0].min(c);
        e[1] = e[1].max(c + 1);
    }

    // Turns each row's touched stretch into runs of equal coverage and zeroes
    // it again. Left of the stretch the winding is zero. Right of it the sum
    // is the last one computed, which is zero for a shape that closes inside
    // the region and constant for one that leaves it on the right, so the last
    // run reaches the region's right edge. The extra column holds only what
    // left the region and is never read.
    fn resolve(&mut self, rule: FillRule, emit: &mut impl FnMut(i32, i32, i32, u8)) {
        let (w, x0) = (self.w, self.region.x0);
        for row in 0..self.h {
            let [lo, hi] = self.s.ext[row];
            if lo == UNTOUCHED {
                continue;
            }
            let (lo, hi) = (lo as usize, hi as usize);
            let base = row * self.stride;
            let y = self.region.y0 + row as i32;
            let last = hi.min(w - 1);
            let (mut sum, mut run_from, mut run_cov) = (0i32, lo, 0u8);
            for c in lo..=last {
                sum = sum.wrapping_add(self.s.cells[base + c]);
                let cov = coverage(sum, rule);
                if cov != run_cov {
                    if run_cov != 0 {
                        emit(y, x0 + run_from as i32, x0 + c as i32, run_cov);
                    }
                    run_from = c;
                    run_cov = cov;
                }
            }
            if run_cov != 0 {
                emit(y, x0 + run_from as i32, x0 + w as i32, run_cov);
            }
            self.s.cells[base + lo..=base + hi].fill(0);
        }
        self.s.dirty = false;
    }
}

/// Winding area in 1/65536 pixel to an 8-bit coverage, rounding half up.
fn coverage(sum: i32, rule: FillRule) -> u8 {
    let m = sum.unsigned_abs();
    let m = match rule {
        FillRule::NonZero => m.min(65536),
        FillRule::EvenOdd => {
            let m = m % 131072;
            if m > 65536 { 131072 - m } else { m }
        }
    };
    ((m * 255 + 32768) >> 16) as u8
}
