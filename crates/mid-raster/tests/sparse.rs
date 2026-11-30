// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-raster.md, section "cover.rs"
// ============================================================================
//! The sparse accumulator against the dense one it replaced.
//!
//! The dense accumulator of the first slice is kept here, unchanged, as the
//! reference. Every test asks the same question: does the run-based path give
//! the coverage the dense path gives, byte for byte, whatever the shape, the
//! region, the fill rule and the history of the scratch memory.

use std::panic::{catch_unwind, AssertUnwindSafe};

use mid_math::Color32;
use mid_raster::cover::{bounds, rasterize, rasterize_runs, Scratch};
use mid_raster::fixed::{div_round, floor_div, ONE};
use mid_raster::path::Segment;
use mid_raster::pixel::over;
use mid_raster::{BlendSpace, Canvas, FillRule, IRect, Path, Surface};

// ── The reference: the dense accumulator of the first slice ───────────────────

struct Dense {
    w: usize,
    h: usize,
    ox: i64,
    oy: i64,
    cells: Vec<i32>,
}

impl Dense {
    fn new(region: IRect) -> Self {
        let (w, h) = (region.width() as usize, region.height() as usize);
        Self { w, h, ox: region.x0 as i64 * ONE, oy: region.y0 as i64 * ONE, cells: vec![0; (w + 1) * h] }
    }

    fn add(&mut self, x0: i64, y0: i64, x1: i64, y1: i64) {
        if y0 == y1 {
            return;
        }
        let (x0, y0, x1, y1) = (x0 - self.ox, y0 - self.oy, x1 - self.ox, y1 - self.oy);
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

    fn row(&mut self, row: usize, dir: i64, xp: i64, yp: i64, xn: i64, yn: i64) {
        let base = row * (self.w + 1);
        let wide = (self.w as i64) << 8;
        let (mut xl, mut yl, mut xr, mut yr) = if xp <= xn { (xp, yp, xn, yn) } else { (xn, yn, xp, yp) };
        if xl == xr {
            if xl >= wide {
                return;
            }
            let x = xl.max(0);
            self.span(base, dir, floor_div(x, ONE), x, x, yn - yp);
            return;
        }
        if xr <= 0 {
            self.span(base, dir, 0, 0, 0, yn - yp);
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
            self.span(base, dir, 0, 0, 0, (y0 - yl).abs());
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
            self.span(base, dir, cell, px, bx, (by - py).abs());
            px = bx;
            py = by;
            cell += 1;
        }
        self.span(base, dir, cell, px, xr, (yr - py).abs());
    }

    fn span(&mut self, base: usize, dir: i64, cell: i64, px: i64, qx: i64, d: i64) {
        if d == 0 {
            return;
        }
        let f = ((px + qx) >> 1) - cell * ONE;
        let s = dir * d;
        let i = base + cell as usize;
        self.cells[i] = self.cells[i].wrapping_add((s * (ONE - f)) as i32);
        self.cells[i + 1] = self.cells[i + 1].wrapping_add((s * f) as i32);
    }

    fn resolve(&self, rule: FillRule) -> Vec<u8> {
        let mut out = vec![0u8; self.w * self.h];
        for row in 0..self.h {
            let base = row * (self.w + 1);
            let mut sum = 0i32;
            for c in 0..self.w {
                sum = sum.wrapping_add(self.cells[base + c]);
                out[row * self.w + c] = coverage(sum, rule);
            }
        }
        out
    }
}

fn coverage(sum: i32, rule: FillRule) -> u8 {
    let m = sum.unsigned_abs();
    let m = match rule {
        FillRule::NonZero => m.min(65536),
        FillRule::EvenOdd => {
            let m = m % 131072;
            if m > 65536 {
                131072 - m
            } else {
                m
            }
        }
    };
    ((m * 255 + 32768) >> 16) as u8
}

/// The dense reference mask of `segs` in `region`, row-major.
fn reference(segs: &[Segment], region: IRect, rule: FillRule) -> Vec<u8> {
    if region.is_empty() {
        return Vec::new();
    }
    let mut d = Dense::new(region);
    for s in segs {
        d.add(s[0], s[1], s[2], s[3]);
    }
    d.resolve(rule)
}

// ── Helpers ───────────────────────────────────────────────────────────────────

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
    fn unit(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (self.next() >> 40) as f32 / (1u64 << 24) as f32 * (hi - lo)
    }
}

/// A random closed path of lines, quadratics and cubics inside `lo..hi`.
fn random_path(rng: &mut Rng, lo: f32, hi: f32) -> Path {
    let mut p = Path::new();
    p.move_to(rng.unit(lo, hi), rng.unit(lo, hi));
    for _ in 0..rng.range(2, 7) {
        match rng.next() % 4 {
            0 => {
                p.quad_to(rng.unit(lo, hi), rng.unit(lo, hi), rng.unit(lo, hi), rng.unit(lo, hi));
            }
            1 => {
                p.cubic_to(
                    rng.unit(lo, hi),
                    rng.unit(lo, hi),
                    rng.unit(lo, hi),
                    rng.unit(lo, hi),
                    rng.unit(lo, hi),
                    rng.unit(lo, hi),
                );
            }
            _ => {
                p.line_to(rng.unit(lo, hi), rng.unit(lo, hi));
            }
        }
    }
    p.close();
    p
}

/// The mask as runs would paint it, with every run checked on the way.
fn from_runs(segs: &[Segment], region: IRect, rule: FillRule, scratch: &mut Scratch) -> Vec<u8> {
    let w = region.width() as usize;
    let mut out = vec![0u8; w * region.height() as usize];
    let mut last: Option<(i32, i32)> = None; // (y, x1) of the previous run
    rasterize_runs(segs, region, rule, scratch, &mut |y, x0, x1, c| {
        assert!(c != 0, "a run has coverage");
        assert!(x0 < x1, "a run is not empty: {x0}..{x1}");
        assert!(y >= region.y0 && y < region.y1, "row {y} inside the region");
        assert!(x0 >= region.x0 && x1 <= region.x1, "run {x0}..{x1} inside the region");
        if let Some((py, px1)) = last {
            assert!(y > py || (y == py && x0 >= px1), "runs come in order and do not overlap");
        }
        last = Some((y, x1));
        for x in x0..x1 {
            let i = (y - region.y0) as usize * w + (x - region.x0) as usize;
            assert_eq!(out[i], 0, "pixel {x},{y} is in one run only");
            out[i] = c;
        }
    });
    out
}

fn mismatch(a: &[u8], b: &[u8], region: IRect) -> Option<(i32, i32, u8, u8)> {
    let w = region.width() as usize;
    a.iter().zip(b).enumerate().find(|(_, (x, y))| x != y).map(|(i, (x, y))| {
        (region.x0 + (i % w) as i32, region.y0 + (i / w) as i32, *x, *y)
    })
}

// ── Differential tests ────────────────────────────────────────────────────────

#[test]
fn runs_equal_the_dense_mask_on_random_paths_and_random_regions() {
    let mut rng = Rng(0x5EED_0F5A_57D1_0001);
    let mut scratch = Scratch::default();
    for round in 0..1500 {
        let p = random_path(&mut rng, -12.0, 52.0);
        let segs = p.flatten().expect("finite");
        // Regions that sit inside, straddle, or miss the shape, down to one
        // pixel wide or high.
        let x0 = rng.range(-16, 40) as i32;
        let y0 = rng.range(-16, 40) as i32;
        let region = IRect::new(x0, y0, x0 + rng.range(1, 48) as i32, y0 + rng.range(1, 48) as i32);
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            let want = reference(&segs, region, rule);
            let got = from_runs(&segs, region, rule, &mut scratch);
            assert_eq!(mismatch(&want, &got, region), None, "round {round} {rule:?} {region:?}");
            let mask = rasterize(&segs, region, rule);
            assert_eq!(mask.data, want, "round {round} {rule:?}: the dense mask API");
        }
    }
}

#[test]
fn a_shape_cut_by_the_right_edge_keeps_its_coverage_to_the_edge() {
    // The part right of the region is dropped, so the winding does not return
    // to zero inside it and the last run has to reach the edge.
    let mut p = Path::new();
    p.move_to(1.25, 0.5).line_to(100.0, 0.5).line_to(100.0, 3.75).line_to(1.25, 3.75).close();
    let segs = p.flatten().unwrap();
    let region = IRect::new(0, 0, 6, 5);
    let mut scratch = Scratch::default();
    let mut runs = Vec::new();
    rasterize_runs(&segs, region, FillRule::NonZero, &mut scratch, &mut |y, x0, x1, c| runs.push((y, x0, x1, c)));
    for y in 1..3 {
        assert!(runs.contains(&(y, 2, 6, 255)), "row {y} is solid up to the edge: {runs:?}");
    }
    assert_eq!(from_runs(&segs, region, FillRule::NonZero, &mut scratch), reference(&segs, region, FillRule::NonZero));
}

#[test]
fn a_shape_left_of_the_region_covers_it_from_its_first_column() {
    let mut p = Path::new();
    p.move_to(-30.0, 2.0).line_to(-5.0, 2.0).line_to(-5.0, 6.0).line_to(-30.0, 6.0).close();
    let segs = p.flatten().unwrap();
    let region = IRect::new(0, 0, 5, 8);
    let mut scratch = Scratch::default();
    let mut n = 0;
    rasterize_runs(&segs, region, FillRule::NonZero, &mut scratch, &mut |_, _, _, _| n += 1);
    assert_eq!(n, 0, "a closed shape wholly left of the region leaves it empty");
    assert_eq!(from_runs(&segs, region, FillRule::NonZero, &mut scratch), reference(&segs, region, FillRule::NonZero));
}

#[test]
fn an_empty_region_or_no_segments_emit_nothing() {
    let mut scratch = Scratch::default();
    let mut n = 0;
    let p = {
        let mut p = Path::new();
        p.move_to(0.0, 0.0).line_to(5.0, 0.0).line_to(5.0, 5.0).close();
        p.flatten().unwrap()
    };
    rasterize_runs(&p, IRect::new(2, 2, 2, 9), FillRule::NonZero, &mut scratch, &mut |_, _, _, _| n += 1);
    rasterize_runs(&[], IRect::new(0, 0, 9, 9), FillRule::NonZero, &mut scratch, &mut |_, _, _, _| n += 1);
    assert_eq!(n, 0);
    assert!(rasterize(&[], IRect::new(0, 0, 3, 3), FillRule::NonZero).data.iter().all(|&c| c == 0));
}

// ── Scratch memory ────────────────────────────────────────────────────────────

#[test]
fn a_scratch_used_before_gives_the_same_runs_as_a_fresh_one() {
    let mut rng = Rng(0xA11C_E5C2_A7C4_0003);
    let mut used = Scratch::default();
    // A big shape first, so a later small region reads memory the big one wrote.
    let big = random_path(&mut rng, -40.0, 140.0).flatten().unwrap();
    from_runs(&big, IRect::new(0, 0, 120, 120), FillRule::EvenOdd, &mut used);
    let grown = used.capacity_cells();
    assert!(grown >= 121 * 120);
    for round in 0..400 {
        let p = random_path(&mut rng, -8.0, 30.0).flatten().unwrap();
        let x0 = rng.range(-6, 14) as i32;
        let y0 = rng.range(-6, 14) as i32;
        let region = IRect::new(x0, y0, x0 + rng.range(1, 24) as i32, y0 + rng.range(1, 24) as i32);
        let rule = if round % 2 == 0 { FillRule::NonZero } else { FillRule::EvenOdd };
        let a = from_runs(&p, region, rule, &mut used);
        let b = from_runs(&p, region, rule, &mut Scratch::default());
        assert_eq!(a, b, "round {round}");
    }
    assert_eq!(used.capacity_cells(), grown, "smaller regions do not grow or shrink the scratch");
}

#[test]
fn a_callback_that_unwinds_leaves_a_scratch_that_still_works() {
    let mut rng = Rng(0xDEAD_BEEF_0BAD_F00D);
    let mut scratch = Scratch::default();
    let p = random_path(&mut rng, 0.0, 30.0).flatten().unwrap();
    let region = IRect::new(0, 0, 32, 32);
    let crashed = catch_unwind(AssertUnwindSafe(|| {
        rasterize_runs(&p, region, FillRule::NonZero, &mut scratch, &mut |_, _, _, _| panic!("callback failed"));
    }));
    assert!(crashed.is_err(), "the callback ran and unwound");
    // Cells were left dirty on purpose; the next call must not see them.
    for rule in [FillRule::NonZero, FillRule::EvenOdd] {
        let want = reference(&p, region, rule);
        assert_eq!(from_runs(&p, region, rule, &mut scratch), want, "{rule:?}");
    }
}

// ── The point of the change ───────────────────────────────────────────────────

#[test]
fn a_long_thin_diagonal_emits_runs_in_proportion_to_its_length_not_its_box() {
    // 1,500 pixels long on both axes, 1 pixel thick: a bounding box of 2.25
    // million pixels and about 3,000 pixels of coverage.
    let mut p = Path::new();
    p.move_to(0.0, 0.0).line_to(1500.0, 1500.0).line_to(1500.0, 1501.0).line_to(0.0, 1.0).close();
    let segs = p.flatten().unwrap();
    let region = bounds(&segs).unwrap();
    assert!(region.width() as i64 * region.height() as i64 > 2_000_000);
    let mut scratch = Scratch::default();
    let (mut runs, mut covered) = (0usize, 0usize);
    rasterize_runs(&segs, region, FillRule::NonZero, &mut scratch, &mut |_, x0, x1, _| {
        runs += 1;
        covered += (x1 - x0) as usize;
    });
    assert!(runs <= 3 * 1501, "{runs} runs");
    assert!(covered <= 4 * 1501, "{covered} covered pixels");
    assert!(covered >= 1501, "{covered} covered pixels");
}

// ── The canvas ────────────────────────────────────────────────────────────────

/// Paints `mask` the way the dense canvas did: one pixel at a time.
fn paint_dense(surface: &mut Surface, region: IRect, mask: &[u8], color: Color32, space: BlendSpace) {
    let mut s = surface.as_mut();
    let w = region.width() as usize;
    for y in region.y0..region.y1 {
        for x in region.x0..region.x1 {
            let c = mask[(y - region.y0) as usize * w + (x - region.x0) as usize];
            if c == 0 {
                continue;
            }
            let src = color.scale_alpha_rounded(c);
            if src.a == 0 {
                continue;
            }
            let dst = s.pixel(x as u32, y as u32);
            s.set(x as u32, y as u32, over(dst, src, space));
        }
    }
}

#[test]
fn the_canvas_paints_what_a_pixel_at_a_time_blend_of_the_dense_mask_paints() {
    let mut rng = Rng(0xCA17_A5CA_17A5_0005);
    let colors = [
        Color32::new(255, 40, 10, 255),
        Color32::new(30, 160, 220, 130),
        Color32::new(250, 250, 250, 9),
        Color32::new(0, 0, 0, 0),
    ];
    for round in 0..120 {
        let space = if round % 2 == 0 { BlendSpace::Srgb } else { BlendSpace::Linear };
        let color = colors[round % colors.len()];
        let rule = if round % 3 == 0 { FillRule::EvenOdd } else { FillRule::NonZero };
        let p = random_path(&mut rng, -10.0, 50.0);
        let segs = p.flatten().unwrap();
        let clip = IRect::new(rng.range(0, 10) as i32, rng.range(0, 10) as i32, 40, 36);

        let mut a = Surface::new(40, 40);
        let mut b = Surface::new(40, 40);
        for s in [&mut a, &mut b] {
            s.as_mut().clear(Color32::new(20, 60, 100, 255));
        }
        // Two shapes on top of each other, so the second blends over the first.
        for _ in 0..2 {
            let mut c = Canvas::new(a.as_mut()).with_blend_space(space);
            c.push_clip(clip.x0 as f32, clip.y0 as f32, (clip.x1 - clip.x0) as f32, (clip.y1 - clip.y0) as f32);
            c.fill_path(&p, rule, color);
            c.pop_clip();
            c.finish();

            if let Some(bb) = bounds(&segs) {
                let region = bb.intersect(&clip).intersect(&IRect::new(0, 0, 40, 40));
                if !region.is_empty() {
                    let mask = reference(&segs, region, rule);
                    paint_dense(&mut b, region, &mask, color, space);
                }
            }
        }
        assert_eq!(a.bytes(), b.bytes(), "round {round} {space:?} {rule:?} {color:?}");
    }
}

#[test]
fn drawing_many_shapes_on_one_canvas_reuses_its_scratch_without_leaking_between_them() {
    // A big shape, a tiny one, the big one again, all translucent so that
    // every edge pixel shows what was drawn under it. One canvas reuses its
    // scratch for all three; the reference opens a fresh canvas (so a fresh
    // scratch) for each. Any cell left behind would make them differ.
    let mut big = Path::new();
    big.move_to(2.0, 2.0).line_to(60.0, 9.0).line_to(30.0, 58.0).close();
    let mut tiny = Path::new();
    tiny.move_to(5.0, 5.0).line_to(7.5, 5.5).line_to(6.0, 8.0).close();
    let color = Color32::new(240, 120, 30, 150);
    let order = [&big, &tiny, &big, &tiny, &big];

    let mut reused = Surface::new(64, 64);
    {
        let mut c = Canvas::new(reused.as_mut());
        for p in order {
            c.fill_path(p, FillRule::NonZero, color);
        }
    }
    let mut fresh = Surface::new(64, 64);
    for p in order {
        Canvas::new(fresh.as_mut()).fill_path(p, FillRule::NonZero, color);
    }
    assert_eq!(reused.bytes(), fresh.bytes());
    assert!(reused.bytes().iter().any(|&b| b != 0), "something was drawn");
}
