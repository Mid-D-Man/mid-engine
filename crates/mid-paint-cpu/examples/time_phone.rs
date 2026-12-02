// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu.md, section "render.rs"
// ============================================================================
//! Times the CPU backend on the editor at the size of the phone's screen.
//!
//! ```text
//! cargo run --release -p mid-paint-cpu --example time_phone
//! ```
//!
//! The editor is made 1080 by 2338 pixels, the screen of the Samsung Galaxy A13 (unit 2.63), and driven by the taps a person makes: the
//! Console tab, then a cube count. Five scenes, each a camera the phone's user had:
//!
//! - 12 cubes, the default camera: 228 items (the phone showed 233).
//! - 1000 and 5000 cubes zoomed out by a two-finger pinch until the list is as long as the phone's was in the first run (12,000 and
//!   59,500 items). The editor stops zooming out before 5000 cubes reach 59,500, so that scene ends near 37,000.
//! - 1000 and 5000 cubes zoomed in until the list is as long as the phone's was in the second run (2,873 and 9,773 items): a few
//!   thousand long lines, which is what a person editing sees.
//!
//! For each scene it prints the best of many renders of the whole list and of its parts, in milliseconds, each part with the clear and
//! the clips and without the others, and how long the lines are. The phone's own numbers for the same views are in
//! `docs/mid-paint-cpu.md`, section "On the phone".

use std::time::Instant;

use mid_editor::{Editor, FixedWidth, Phase};
use mid_paint_cpu::{render, PaintItem, PaintView};
use mid_raster::{Canvas, Surface};

const W: u32 = 1080;
const H: u32 = 2338;
const CLEAR: mid_math::Color32 = mid_math::Color32::new(0x1B, 0x1B, 0x1F, 255);

/// The top-left of the text item that reads `s`, a little inside it.
fn find(e: &Editor, s: &str) -> (f32, f32) {
    let p = e.paint();
    for it in &p.items {
        if it.kind == 4 && p.text_of(it) == Some(s) {
            return (it.a + 6.0, it.b + 6.0);
        }
    }
    panic!("no label {s}");
}

fn tap(e: &mut Editor, x: f32, y: f32) {
    e.pointer(Phase::Down, 0, x, y);
    e.frame(0.016);
    e.pointer(Phase::Up, 0, x, y);
    e.frame(0.016);
}

/// Two fingers moving apart in the viewport, which zooms the 3D view in, until the list has no more than `want` items or the editor stops.
fn zoom_in_until(e: &mut Editor, want: usize) {
    let (cx, cy) = (540.0f32, 700.0f32);
    let mut gap = 60.0f32;
    e.pointer(Phase::Down, 0, cx - gap / 2.0, cy);
    e.pointer(Phase::Down, 1, cx + gap / 2.0, cy);
    e.frame(0.016);
    let mut steps = 0;
    while e.paint().items.len() > want && steps < 600 && gap < 1000.0 {
        gap *= 1.02;
        e.pointer(Phase::Move, 0, cx - gap / 2.0, cy);
        e.pointer(Phase::Move, 1, cx + gap / 2.0, cy);
        e.frame(0.016);
        steps += 1;
    }
    e.pointer(Phase::Up, 0, cx - gap / 2.0, cy);
    e.pointer(Phase::Up, 1, cx + gap / 2.0, cy);
    e.frame(0.016);
}

/// Two fingers closing on each other in the viewport, which zooms the 3D view out, until the list has `want` items or the editor stops.
fn pinch_until(e: &mut Editor, want: usize) {
    let (cx, cy) = (540.0f32, 700.0f32);
    let mut gap = 400.0f32;
    e.pointer(Phase::Down, 0, cx - gap / 2.0, cy);
    e.pointer(Phase::Down, 1, cx + gap / 2.0, cy);
    e.frame(0.016);
    let mut steps = 0;
    while e.paint().items.len() < want && steps < 400 && gap > 20.0 {
        gap *= 0.97;
        e.pointer(Phase::Move, 0, cx - gap / 2.0, cy);
        e.pointer(Phase::Move, 1, cx + gap / 2.0, cy);
        e.frame(0.016);
        steps += 1;
    }
    e.pointer(Phase::Up, 0, cx - gap / 2.0, cy);
    e.pointer(Phase::Up, 1, cx + gap / 2.0, cy);
    e.frame(0.016);
}

fn items_of(e: &Editor) -> Vec<PaintItem> {
    e.paint()
        .items
        .iter()
        .map(|i| PaintItem {
            kind: i.kind,
            color: i.color,
            a: i.a,
            b: i.b,
            c: i.c,
            d: i.d,
            extra: i.extra,
            text_start: i.text_start,
            text_len: i.text_len,
        })
        .collect()
}

/// The best of `n` renders of `items`, each into a surface cleared first, in milliseconds.
fn best(items: &[PaintItem], n: usize) -> f64 {
    let mut s = Surface::new(W, H);
    let mut m = f64::MAX;
    for _ in 0..n {
        let t = Instant::now();
        s.as_mut().clear(CLEAR);
        render(&mut Canvas::new(s.as_mut()), &PaintView { items, glyphs: &[] });
        m = m.min(t.elapsed().as_secs_f64() * 1000.0);
    }
    m
}

/// How the camera is moved after the cube count is chosen.
#[derive(Clone, Copy)]
enum View {
    Default,
    /// Zoomed out until the list has this many items.
    Out(usize),
    /// Zoomed in until the list has no more than this many items.
    In(usize),
}

fn main() {
    let scenes = [
        ("12", View::Default),
        ("1000", View::Out(12_000)),
        ("5000", View::Out(59_500)),
        ("1000", View::In(2_873)),
        ("5000", View::In(9_773)),
    ];
    for (label, view) in scenes {
        let mut e = Editor::new(W as f32, H as f32, Box::new(FixedWidth(0.5)));
        e.frame(0.016);
        let (x, y) = find(&e, "Console");
        tap(&mut e, x, y);
        if label != "12" {
            let (x, y) = find(&e, label);
            tap(&mut e, x, y);
            e.frame(0.016);
        }
        match view {
            View::Default => {}
            View::Out(want) => pinch_until(&mut e, want),
            View::In(want) => zoom_in_until(&mut e, want),
        }
        let items = items_of(&e);
        let count = |k: u32| items.iter().filter(|i| i.kind == k).count();
        // Clips stay in every part so the clip stack stays balanced.
        let only = |keep: &dyn Fn(&PaintItem) -> bool| -> Vec<PaintItem> {
            items.iter().filter(|i| i.kind == 1 || i.kind == 2 || keep(i)).cloned().collect()
        };
        let line_px: f64 = items.iter().filter(|i| i.kind == 3).map(|i| (((i.c - i.a).powi(2) + (i.d - i.b).powi(2)) as f64).sqrt()).sum();
        let how = match view {
            View::Default => "default camera",
            View::Out(_) => "zoomed out",
            View::In(_) => "zoomed in",
        };
        println!(
            "== {label} cubes, {how}, at {W}x{H}: {} items ({} rect, {} line of {:.0} px in all, {} text)",
            items.len(),
            count(0),
            count(3),
            line_px,
            count(4)
        );
        println!(
            "   ms: clear only {:.2} | all {:.2} | lines {:.2} | rounded rects {:.2} | plain rects {:.2}",
            best(&[], 20),
            best(&items, 15),
            best(&only(&|i| i.kind == 3), 15),
            best(&only(&|i| i.kind == 0 && i.extra > 0.5), 15),
            best(&only(&|i| i.kind == 0 && i.extra <= 0.5), 15),
        );
    }
}
