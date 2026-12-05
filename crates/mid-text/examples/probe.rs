// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "lib.rs"
// ============================================================================
//! The Latin glyph probe of `docs/research-ui-text.md`: what tier T1 costs.
//!
//! ```text
//! cargo run --release -p mid-text --example probe
//! ```
//!
//! It times parsing the bundled DejaVu Sans, shaping and wrapping text, reading outlines, and the miss cost of a glyph mask (outline to
//! coverage through `mid-raster`), with the size in bytes of the masks. The mask cache and the drawing are a later slice, so there is no hit
//! cost yet. The number that counts is the phone's; a sandbox number says nothing about a 32-bit phone.

use std::time::Instant;

use mid_raster::cover::{bounds, rasterize};
use mid_raster::{FillRule, IRect, Path};
use mid_text::{layout, scale_for, shape_line, Font, FontId, OutlineSink, PathCmd, Scaled, TextStyle};

const DEJAVU: &[u8] = include_bytes!("../../../apps/editor-android/assets/fonts/DejaVuSans.ttf");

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

/// The best of `rounds` timings of `f`, in seconds.
fn best<F: FnMut()>(rounds: usize, mut f: F) -> f64 {
    let mut m = f64::MAX;
    for _ in 0..rounds {
        let t = Instant::now();
        f();
        m = m.min(t.elapsed().as_secs_f64());
    }
    m
}

fn main() {
    let ascii: Vec<char> = (0x21u32..0x7F).filter_map(char::from_u32).collect();
    println!("Latin glyph probe, tier T1 ({} bytes of font, DejaVu Sans)", DEJAVU.len());

    let parse = best(15, || {
        std::hint::black_box(Font::parse(DEJAVU.to_vec()).unwrap());
    });
    println!("parse the font:            {:8.3} ms", parse * 1e3);
    let font = Font::parse(DEJAVU.to_vec()).unwrap();
    let style = TextStyle::new(FontId(0), 16.0);

    let text = "The quick brown fox jumps over the lazy dog. AVATAR To Wa Yo, and then some more words to wrap in a box.";
    let n = 2000;
    let shape = best(9, || {
        for _ in 0..n {
            std::hint::black_box(shape_line(&font, &style, text));
        }
    }) / n as f64;
    println!("shape {} characters:      {:8.2} us  ({:.1} Mchar/s)", text.len(), shape * 1e6, text.len() as f64 / shape / 1e6);
    let wrap = best(9, || {
        for _ in 0..n {
            std::hint::black_box(layout(&font, &style, text, 180.0));
        }
    }) / n as f64;
    println!("lay out and wrap them:     {:8.2} us", wrap * 1e6);

    let out = best(9, || {
        for _ in 0..50 {
            for &c in &ascii {
                let mut v: Vec<PathCmd> = Vec::new();
                font.outline(font.glyph_id(c), &mut v);
                std::hint::black_box(&v);
            }
        }
    }) / (50 * ascii.len()) as f64;
    println!("read one outline:          {:8.2} us  ({:.2} M glyphs/s)", out * 1e6, 1.0 / out / 1e6);

    println!("\nmask miss cost: outline to an 8-bit coverage mask through mid-raster, per ASCII glyph");
    println!("{:>6} {:>12} {:>14} {:>16}", "size", "us a glyph", "glyphs/s", "mask bytes (mean)");
    for px in [12.0f32, 16.0, 24.0] {
        let scale = scale_for(&font, px);
        let mut bytes = 0usize;
        let t = best(9, || {
            bytes = 0;
            for &c in &ascii {
                let mut sink = PathSink(Path::new());
                font.outline(font.glyph_id(c), &mut Scaled::new(&mut sink, scale, -scale, 0.0, 0.0));
                let segs = sink.0.flatten().unwrap();
                if let Some(b) = bounds(&segs) {
                    let m = rasterize(&segs, IRect::new(b.x0, b.y0, b.x1, b.y1), FillRule::NonZero);
                    bytes += m.data.len();
                }
            }
        }) / ascii.len() as f64;
        println!("{px:>6} {:>12.2} {:>14.0} {:>16.1}", t * 1e6, 1.0 / t, bytes as f64 / ascii.len() as f64);
    }
}
