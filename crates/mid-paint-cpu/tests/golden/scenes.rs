// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu.md, section "render.rs"
// ============================================================================
//! The editor scenes the golden images are made from, one source for the native
//! test (`tests/golden.rs`), the timing example and the wasm module of
//! `tools/wasm-hash`.
//!
//! Each scene is the real editor at 411 by 891 pixels (its default screen), with
//! a fixed-width text measure, driven by the same taps and frames a host sends.
//! Text items are not drawn by this backend, so the images hold no text; they
//! hold every rectangle, clip and line of the editor.

#![allow(dead_code)]

use mid_editor::paint::KIND_TEXT;
use mid_editor::{Editor, FixedWidth, Phase};
use mid_paint_cpu::{render, PaintView};
use mid_raster::{Canvas, Surface};

pub const W: u32 = 411;
pub const H: u32 = 891;

/// The pinned hashes, in the order of [`scenes`]. Set from a run on x86_64. Only the
/// scenes marked in [`EXACT`] are held to them; for the others they are a reference.
pub const HASHES: [u64; 7] = [
    0x19ce_0f8a_ef59_8ce2, // default
    0xb74f_833d_d2ff_9c71, // play
    0xd5a8_067d_ff82_5ba5, // selected
    0x9440_7f22_bd49_532b, // 2d
    0xf6ea_e42b_6005_d0ac, // 200 cubes
    0x81e4_7322_9bc5_3554, // 1000 cubes
    0x4ab5_c7c3_d5f7_d129, // 5000 cubes
];

/// Whether a scene's paint list is bit-identical on every target. The 3D scenes
/// are not: the editor projects its cubes with `mid-math` float code (trigonometry
/// and a perspective divide) that differs by a few units in the last place between
/// x86_64 and wasm32, at most 1/1024 pixel in a coordinate, which moves a few
/// hundred pixels of 366,201 by one or two levels (measured, `docs/mid-paint-cpu.md`).
/// The backend itself is exact for a given list.
pub const EXACT: [bool; 7] = [false, false, false, true, false, false, false];

/// A coarse description of an image: the number of bright pixels (any channel
/// above 150, which is where the wire lines and highlights are) and the sum of each
/// color channel over all pixels.
pub type Signature = [u64; 4];

/// The pinned signatures, in the order of [`scenes`]. Set from a run on x86_64.
pub const SIGNATURES: [Signature; 7] = [
    [3019, 10331606, 11841201, 13650191],   // default
    [2842, 10295972, 11808922, 13618103],   // play
    [3036, 10528628, 11971856, 13823829],   // selected
    [2286, 10926233, 12401306, 14256556],   // 2d
    [13018, 12250596, 13726681, 15924977],  // 200 cubes
    [21948, 13709527, 15179436, 17491413],  // 1000 cubes
    [32562, 15219113, 16572445, 18976589],  // 5000 cubes
];

/// How far each component of a signature may be from its pinned value, in parts
/// per million, where the exact hash is not required. The color sums differ by
/// about 5 parts per million between x86_64 and wasm32 (measured), so 100 leaves
/// room and still notices a missing cube; the bright-pixel count may move by half
/// a percent, since a few pixels cross the threshold.
pub const TOLERANCE_PPM: [u64; 4] = [5000, 100, 100, 100];

pub fn signature(bytes: &[u8]) -> Signature {
    let mut sig = [0u64; 4];
    for p in bytes.chunks_exact(4) {
        if p[0].max(p[1]).max(p[2]) > 150 {
            sig[0] += 1;
        }
        sig[1] += p[0] as u64;
        sig[2] += p[1] as u64;
        sig[3] += p[2] as u64;
    }
    sig
}

pub fn close(got: &Signature, want: &Signature) -> bool {
    (0..4).all(|k| got[k].abs_diff(want[k]) * 1_000_000 <= want[k].max(1) * TOLERANCE_PPM[k])
}

pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

pub fn editor() -> Editor {
    let mut e = Editor::new(W as f32, H as f32, Box::new(FixedWidth(0.5)));
    e.frame(0.016);
    e
}

pub fn tap(e: &mut Editor, x: f32, y: f32) {
    e.pointer(Phase::Down, 0, x, y);
    e.frame(0.016);
    e.pointer(Phase::Up, 0, x, y);
    e.frame(0.016);
}

/// Taps the first text on screen that reads `label`, near its left end: a tab, a button or a row is found by its name, so a change of
/// layout moves the tap with it.
pub fn tap_label(e: &mut Editor, label: &str) {
    let (x, y) = {
        let p = e.paint();
        let item = p
            .items
            .iter()
            .find(|i| i.kind == KIND_TEXT && p.text_of(i) == Some(label))
            .unwrap_or_else(|| panic!("no text {label:?} on screen"));
        (item.a + 4.0, item.b + item.extra * 0.5)
    };
    tap(e, x, y);
}

fn console_cubes(count_label: &str) -> Editor {
    let mut e = editor();
    tap_label(&mut e, "Console");
    tap_label(&mut e, count_label); // a count button
    e.frame(0.016);
    e
}

pub fn default_scene() -> Editor {
    editor()
}

pub fn play_mode() -> Editor {
    let mut e = editor();
    tap_label(&mut e, "Play");
    for _ in 0..30 {
        e.frame(0.016);
    }
    e
}

pub fn selected_cube() -> Editor {
    let mut e = editor();
    tap_label(&mut e, "Cube.001"); // its row
    tap_label(&mut e, "Inspector"); // the tab
    e
}

pub fn view_2d() -> Editor {
    let mut e = editor();
    tap_label(&mut e, "2D");
    e
}

pub fn cubes_200() -> Editor {
    console_cubes("200")
}

pub fn cubes_1000() -> Editor {
    console_cubes("1000")
}

pub fn cubes_5000() -> Editor {
    console_cubes("5000")
}

/// A function that builds one scene's editor.
pub type SceneBuilder = fn() -> Editor;

/// Every scene, by name.
pub fn scenes() -> Vec<(&'static str, SceneBuilder)> {
    vec![
        ("default", default_scene as fn() -> Editor),
        ("play", play_mode),
        ("selected", selected_cube),
        ("2d", view_2d),
        ("200 cubes", cubes_200),
        ("1000 cubes", cubes_1000),
        ("5000 cubes", cubes_5000),
    ]
}

/// Renders an editor's paint list into a fresh surface cleared to black.
pub fn draw(e: &Editor) -> (Surface, mid_paint_cpu::Report) {
    let mut s = Surface::new(W, H);
    s.as_mut().clear(mid_math::Color32::new(0, 0, 0, 255));
    let p = e.paint();
    let report = render(
        &mut Canvas::new(s.as_mut()),
        &PaintView {
            items: as_items(&p.items),
            glyphs: &[],
        },
    );
    (s, report)
}

/// The editor's own `PaintItem` as this crate's, which have the same layout
/// (`tests/layout.rs` checks it field by field).
pub fn as_items(items: &[mid_editor::PaintItem]) -> &[mid_paint_cpu::PaintItem] {
    assert_eq!(
        std::mem::size_of::<mid_editor::PaintItem>(),
        std::mem::size_of::<mid_paint_cpu::PaintItem>()
    );
    // SAFETY-free conversion: copy instead of transmuting.
    Box::leak(
        items
            .iter()
            .map(|i| mid_paint_cpu::PaintItem {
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
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    )
}
