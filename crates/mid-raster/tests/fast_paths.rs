// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-raster.md, section "shapes.rs"
// ============================================================================
//! The three speed-ups of 2026-12-01 against the code they replaced: each gives the same bytes, so each is checked against the slow
//! form it stands in for, on inputs chosen to sit on the edges of the fast form's condition.

use mid_math::Color32;
use mid_raster::fixed::div_round;
use mid_raster::shapes::{line, line_segments};
use mid_raster::{BlendSpace, Canvas, FillRule, Surface};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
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

// ── line_segments against the path it replaces ────────────────────────────────

fn via_path(x0: f32, y0: f32, x1: f32, y1: f32, w: f32) -> Option<Vec<[i64; 4]>> {
    line(x0, y0, x1, y1, w).and_then(|p| p.flatten())
}

fn direct(x0: f32, y0: f32, x1: f32, y1: f32, w: f32) -> Option<Vec<[i64; 4]>> {
    line_segments(x0, y0, x1, y1, w).map(|(s, n)| s[..n].to_vec())
}

#[test]
fn the_direct_segments_are_the_flattened_path_on_random_lines() {
    let mut rng = Rng(0x011A_E50F_5E65_0001);
    for round in 0..60_000 {
        let (x0, y0) = (rng.unit(-80.0, 520.0), rng.unit(-80.0, 980.0));
        // Short, long, axis-aligned and diagonal lines; widths from a hair to thick.
        let (x1, y1) = match round % 4 {
            0 => (x0 + rng.unit(-12.0, 12.0), y0 + rng.unit(-12.0, 12.0)),
            1 => (rng.unit(-80.0, 520.0), rng.unit(-80.0, 980.0)),
            2 => (x0 + rng.unit(-60.0, 60.0), y0),
            _ => (x0, y0 + rng.unit(-60.0, 60.0)),
        };
        let w = match round % 5 {
            0 => rng.unit(0.0001, 0.003),
            1 => rng.unit(0.5, 1.5),
            2 => rng.unit(1.0, 8.0),
            3 => 1.0,
            _ => rng.unit(0.0, 40.0),
        };
        assert_eq!(direct(x0, y0, x1, y1, w), via_path(x0, y0, x1, y1, w), "round {round}: ({x0},{y0})-({x1},{y1}) w {w}");
    }
}

#[test]
fn the_direct_segments_are_the_flattened_path_on_the_awkward_inputs() {
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    let cases: [(f32, f32, f32, f32, f32); 16] = [
        (0.0, 0.0, 0.0, 0.0, 1.0),     // no length
        (1.0, 1.0, 5.0, 5.0, 0.0),     // no width
        (1.0, 1.0, 5.0, 5.0, -2.0),    // negative width
        (nan, 0.0, 5.0, 5.0, 1.0),     // not finite, each argument
        (0.0, nan, 5.0, 5.0, 1.0),
        (0.0, 0.0, nan, 5.0, 1.0),
        (0.0, 0.0, 5.0, nan, 1.0),
        (0.0, 0.0, 5.0, 5.0, nan),
        (inf, 0.0, 5.0, 5.0, 1.0),
        (0.0, 0.0, 5.0, 5.0, inf),
        (0.0, 0.0, 3.0e8, 3.0e8, 2.0), // past the fixed-point limit, held to it
        (-3.0e8, 0.0, 3.0e8, 1.0, 2.0),
        (0.0, 0.0, 1.0e-4, 0.0, 1.0),  // shorter than a fixed-point unit
        (10.0, 10.0, 10.0, 90.0, 1.0e-5), // a hair wide: both long edges land on one line
        (10.5, 10.5, 90.5, 10.5, 1.0e-5),
        (0.0, 0.0, 1.0e30, 1.0e30, 1.0), // the length overflows
    ];
    for (i, (x0, y0, x1, y1, w)) in cases.iter().enumerate() {
        assert_eq!(direct(*x0, *y0, *x1, *y1, *w), via_path(*x0, *y0, *x1, *y1, *w), "case {i}");
    }
}

#[test]
fn a_hair_wide_line_closes_with_three_edges_as_the_path_does() {
    // The outline's last point lands on its first: the closing edge is a point and is left out.
    let (segs, n) = line_segments(10.0, 10.0, 10.0, 90.0, 1.0e-5).expect("a line");
    assert_eq!(n, 3, "{segs:?}");
    assert_eq!(direct(10.0, 10.0, 10.0, 90.0, 1.0e-5).unwrap().len(), 3);
}

// ── stroke_line against fill_path of the line ─────────────────────────────────

#[test]
fn stroke_line_paints_what_fill_path_of_the_line_paints_and_counts_the_same_skips() {
    let mut rng = Rng(0x570E_119E_2026_0001);
    let colors = [Color32::new(120, 200, 255, 255), Color32::new(255, 90, 20, 140), Color32::new(10, 10, 10, 12), Color32::new(0, 0, 0, 0)];
    for round in 0..40 {
        let space = if round % 2 == 0 { BlendSpace::Srgb } else { BlendSpace::Linear };
        let mut a = Surface::new(96, 80);
        let mut b = Surface::new(96, 80);
        for s in [&mut a, &mut b] {
            s.as_mut().clear(Color32::new(24, 28, 40, 255));
        }
        let (sa, sb) = {
            let mut ca = Canvas::new(a.as_mut()).with_blend_space(space);
            let mut cb = Canvas::new(b.as_mut()).with_blend_space(space);
            let clip = (rng.range(0, 20) as f32, rng.range(0, 20) as f32, rng.range(30, 76) as f32, rng.range(30, 60) as f32);
            ca.push_clip(clip.0, clip.1, clip.2, clip.3);
            cb.push_clip(clip.0, clip.1, clip.2, clip.3);
            for k in 0..120 {
                let (x0, y0) = (rng.unit(-20.0, 116.0), rng.unit(-20.0, 100.0));
                let (x1, y1) = match k % 6 {
                    0 => (x0 + rng.unit(-6.0, 6.0), y0 + rng.unit(-6.0, 6.0)),
                    1 => (x0, y0), // no length: both count a skipped shape
                    _ => (rng.unit(-20.0, 116.0), rng.unit(-20.0, 100.0)),
                };
                let w = if k % 11 == 0 { 0.0 } else { rng.unit(0.3, 4.0) };
                let color = colors[(k + round) % colors.len()];
                ca.stroke_line(x0, y0, x1, y1, w, color);
                match line(x0, y0, x1, y1, w) {
                    Some(p) => cb.fill_path(&p, FillRule::NonZero, color),
                    None => cb.stroke_line(f32::NAN, 0.0, 0.0, 0.0, 1.0, color), // counts one skipped shape, draws nothing
                }
            }
            (ca.stats(), cb.stats())
        };
        assert_eq!(a.bytes(), b.bytes(), "round {round} {space:?}");
        assert_eq!(sa.skipped_shapes, sb.skipped_shapes, "round {round}: skipped shapes");
    }
}

// ── div_round ────────────────────────────────────────────────────────────────

fn slow(a: i64, b: i64) -> i64 {
    (2 * a + b).div_euclid(2 * b)
}

#[test]
fn div_round_is_the_64_bit_formula_across_the_32_bit_boundary() {
    let mut rng = Rng(0xD1D1_0000_0000_0001);
    for _ in 0..400_000 {
        let b = rng.range(1, 1 << 22);
        let a = rng.range(-(1 << 40), 1 << 40);
        assert_eq!(div_round(a, b), slow(a, b), "a {a} b {b}");
    }
    // Numerators and denominators on each side of what an i32 can hold.
    let edges: [i64; 8] = [(1 << 31) - 1, 1 << 31, (1 << 31) + 1, -(1 << 31) - 1, -(1 << 31), -(1 << 31) + 1, 0, 1];
    for b in [1, 2, 255, 256, 257, 65_535, 65_536, (1 << 30) - 1, 1 << 30, (1 << 30) + 1, 1 << 40] {
        for e in edges {
            // choose `a` so that the numerator 2a + b sits at the edge, and also try the edge as `a` itself
            for a in [(e - b) / 2, (e - b) / 2 + 1, e, -e] {
                assert_eq!(div_round(a, b), slow(a, b), "a {a} b {b}");
            }
        }
    }
    // Ties round up, negative values included.
    assert_eq!(div_round(1, 2), 1);
    assert_eq!(div_round(-1, 2), 0);
    assert_eq!(div_round(3, 2), 2);
    assert_eq!(div_round(-3, 2), -1);
}
