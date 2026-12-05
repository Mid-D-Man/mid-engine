// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "shape.rs"
// ============================================================================
//! Kerning and glyph coverage against fontdue. Kerning is compared pair by pair; coverage is the 8-bit mask `mid-raster` makes of a glyph's
//! outline against the mask fontdue makes of the same glyph at the same size, pixel by pixel.

use mid_raster::cover::rasterize;
use mid_raster::{FillRule, IRect, Path};
use mid_text::{scale_for, Font, OutlineSink, Scaled};

const DEJAVU: &[u8] = include_bytes!("../../../apps/editor-android/assets/fonts/DejaVuSans.ttf");

fn ours() -> Font {
    Font::parse(DEJAVU.to_vec()).expect("DejaVu parses")
}

fn theirs() -> fontdue::Font {
    fontdue::Font::from_bytes(DEJAVU, fontdue::FontSettings::default()).expect("fontdue parses")
}

/// An outline sink that builds a `mid-raster` path.
struct PathSink(Path);

impl OutlineSink for PathSink {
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

#[test]
fn kerning_agrees_with_fontdue_for_every_pair_of_latin_characters() {
    let (f, o) = (ours(), theirs());
    let chars: Vec<char> = (0x20u32..0x17F).filter_map(char::from_u32).filter(|c| !c.is_control()).collect();
    let px = 100.0f32;
    let scale = scale_for(&f, px);
    let (mut pairs, mut nonzero) = (0u32, 0u32);
    for &l in &chars {
        for &r in &chars {
            let units = f.kern_units(f.glyph_id(l), f.glyph_id(r));
            let want = o.horizontal_kern(l, r, px).unwrap_or(0.0);
            assert!((units as f32 * scale - want).abs() < 1e-3, "{l:?} {r:?}: ours {} px, fontdue {want}", units as f32 * scale);
            pairs += 1;
            nonzero += u32::from(units != 0);
        }
    }
    assert!(pairs > 40_000 && nonzero > 300, "{pairs} pairs compared, {nonzero} of them kerned: the comparison is not empty");
}

/// Our mask of a glyph at an integer origin, over the pixels of `region`.
fn our_mask(f: &Font, c: char, px: f32, region: IRect) -> Vec<u8> {
    let scale = scale_for(f, px);
    let mut sink = PathSink(Path::new());
    f.outline(f.glyph_id(c), &mut Scaled::new(&mut sink, scale, -scale, 0.0, 0.0));
    let segs = sink.0.flatten().expect("finite");
    rasterize(&segs, region, FillRule::NonZero).data
}

/// Compares one glyph; returns (largest difference, sum of differences, pixels compared).
fn compare(f: &Font, o: &fontdue::Font, c: char, px: f32) -> (u32, u64, u64) {
    let (m, bitmap) = o.rasterize(c, px);
    // fontdue's bitmap: row 0 is the top; its bottom edge is `ymin` above the baseline, its left edge `xmin` right of the origin.
    let (x0, y0) = (m.xmin - 1, -(m.ymin + m.height as i32) - 1);
    let (x1, y1) = (m.xmin + m.width as i32 + 1, -m.ymin + 1);
    let region = IRect::new(x0, y0, x1, y1);
    let mine = our_mask(f, c, px, region);
    let w = (x1 - x0) as usize;
    let (mut worst, mut sum, mut n) = (0u32, 0u64, 0u64);
    for y in y0..y1 {
        for x in x0..x1 {
            let want = if x >= m.xmin && x < m.xmin + m.width as i32 && y >= -(m.ymin + m.height as i32) && y < -m.ymin {
                bitmap[(y + m.ymin + m.height as i32) as usize * m.width + (x - m.xmin) as usize] as i32
            } else {
                0
            };
            let got = mine[(y - y0) as usize * w + (x - x0) as usize] as i32;
            let d = (got - want).unsigned_abs();
            worst = worst.max(d);
            sum += d as u64;
            n += 1;
        }
    }
    (worst, sum, n)
}

/// The share of glyph pixels allowed to differ, and by how much, are set from the measured values above with a margin: the worst pixel of any
/// ASCII glyph at 10 to 48 px was 13 of 255 against fontdue and 16 against zeno, and the mean over all compared pixels 0.2 to 0.6.
const WORST_ALLOWED: u32 = 20;
const MEAN_ALLOWED: f64 = 0.8;

#[test]
fn glyph_coverage_is_within_tolerance_of_fontdue() {
    let (f, o) = (ours(), theirs());
    for px in [10.0f32, 12.0, 16.0, 24.0, 48.0] {
        let (mut worst, mut sum, mut n, mut count) = (0u32, 0u64, 0u64, 0u32);
        for c in (0x21u32..0x7F).filter_map(char::from_u32) {
            let (w, s, k) = compare(&f, &o, c, px);
            assert!(w <= WORST_ALLOWED, "{c:?} at {px} px: a pixel is {w} levels off");
            worst = worst.max(w);
            sum += s;
            n += k;
            count += 1;
        }
        let mean = sum as f64 / n as f64;
        assert!(mean <= MEAN_ALLOWED, "{px} px: mean difference {mean}");
        assert_eq!(count, 94);
        println!("fontdue {px:>4} px: worst {worst:>2}, mean {mean:.3}");
    }
}

/// An SVG path string of a glyph's outline in pixels, y down, for zeno.
struct Svg(String);

impl OutlineSink for Svg {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.push_str(&format!("M{x},{y} "));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.0.push_str(&format!("L{x},{y} "));
    }
    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        self.0.push_str(&format!("Q{cx},{cy} {x},{y} "));
    }
    fn close(&mut self) {
        self.0.push_str("Z ");
    }
}

#[test]
fn glyph_coverage_is_within_tolerance_of_zeno() {
    let f = ours();
    for px in [10.0f32, 12.0, 16.0, 24.0, 48.0] {
        let scale = scale_for(&f, px);
        let (mut worst, mut sum, mut n) = (0u32, 0u64, 0u64);
        for c in (0x21u32..0x7F).filter_map(char::from_u32) {
            let mut svg = Svg(String::new());
            f.outline(f.glyph_id(c), &mut Scaled::new(&mut svg, scale, -scale, 0.0, 0.0));
            if svg.0.is_empty() {
                continue;
            }
            let (data, place) = zeno::Mask::new(svg.0.as_str()).render();
            let (x0, y0) = (place.left - 1, place.top - 1);
            let (x1, y1) = (place.left + place.width as i32 + 1, place.top + place.height as i32 + 1);
            let region = IRect::new(x0, y0, x1, y1);
            let mine = our_mask(&f, c, px, region);
            let w = (x1 - x0) as usize;
            for y in y0..y1 {
                for x in x0..x1 {
                    let inside = x >= place.left && x < place.left + place.width as i32 && y >= place.top && y < place.top + place.height as i32;
                    let want = if inside { data[(y - place.top) as usize * place.width as usize + (x - place.left) as usize] as i32 } else { 0 };
                    let got = mine[(y - y0) as usize * w + (x - x0) as usize] as i32;
                    let d = (got - want).unsigned_abs();
                    worst = worst.max(d);
                    sum += d as u64;
                    n += 1;
                }
            }
        }
        let mean = sum as f64 / n as f64;
        println!("zeno    {px:>4} px: worst {worst:>2}, mean {mean:.3}");
        assert!(worst <= WORST_ALLOWED, "{px} px: a pixel is {worst} levels off zeno");
        assert!(mean <= MEAN_ALLOWED, "{px} px: mean difference {mean} against zeno");
    }
}
