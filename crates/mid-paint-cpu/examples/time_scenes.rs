// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu.md, section "render.rs"
// ============================================================================
//! Times the CPU backend on the editor scenes and can dump them as raw pixels.
//!
//! ```text
//! cargo run --release -p mid-paint-cpu --example time_scenes
//! cargo run --release -p mid-paint-cpu --example time_scenes -- --dump out/
//! ```
//!
//! For each scene it renders the paint list 30 times into one surface (cleared
//! each time) and prints the items drawn and the fastest, median and slowest
//! time of one render. The editor's own frame time is not included. It is the
//! number `docs/mid-ui-roadmap.md` slice A3 asks for on the phone, taken here on
//! whatever machine runs it.

#[path = "../tests/golden/scenes.rs"]
mod scenes;

use std::time::Instant;

use mid_paint_cpu::{render, PaintView};
use mid_raster::{Canvas, Surface};

fn main() {
    let dump = std::env::args().skip_while(|a| a != "--dump").nth(1);
    println!("{:<11} {:>7} {:>9} {:>9} {:>9}", "scene", "items", "min ms", "median ms", "max ms");
    for (name, build) in scenes::scenes() {
        let e = build();
        let p = e.paint();
        let items = scenes::as_items(&p.items);
        let mut s = Surface::new(scenes::W, scenes::H);
        let mut times = Vec::new();
        for _ in 0..30 {
            let t = Instant::now();
            s.as_mut().clear(mid_math::Color32::new(0, 0, 0, 255));
            render(&mut Canvas::new(s.as_mut()), &PaintView { items, glyphs: &[] });
            times.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "{:<11} {:>7} {:>9.2} {:>9.2} {:>9.2}",
            name,
            items.len(),
            times[0],
            times[times.len() / 2],
            times[times.len() - 1]
        );
        if let Some(dir) = &dump {
            let file = format!("{dir}/{}.rgba", name.replace(' ', "_"));
            std::fs::write(&file, s.bytes()).expect("write the dump");
        }
    }
}
