// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "glyf.rs"
// ============================================================================
//! Hand-built fonts with known answers: the cases the DejaVu comparison cannot pin down.

mod synth;

use mid_text::{advance_px, scale_for, Font, FontError, GlyphId, PathCmd};
use synth::*;

fn square(x0: i16, y0: i16, x1: i16, y1: i16) -> Vec<P> {
    vec![(x0, y0, true), (x1, y0, true), (x1, y1, true), (x0, y1, true)]
}

fn outline(f: &Font, g: u32) -> Vec<PathCmd> {
    let mut v = Vec::new();
    assert!(f.outline(GlyphId(g), &mut v), "glyph {g}");
    v
}

/// .notdef, an empty space, 'A' (a square) and 'B' (a smaller one).
fn basic() -> Spec {
    Spec::new(
        vec![
            glyph(500, 50, simple_glyph(&[square(50, 0, 450, 700)])),
            glyph(300, 0, Vec::new()),
            glyph(600, 100, simple_glyph(&[square(100, 0, 500, 700)])),
            glyph(400, 100, simple_glyph(&[square(100, 0, 300, 500)])),
        ],
        vec![(0x20, 1), (0x41, 2), (0x42, 3)],
    )
}

#[test]
fn a_built_font_reads_back_what_was_put_in() {
    let f = Font::parse(basic().build()).unwrap();
    assert_eq!((f.units_per_em(), f.ascent(), f.descent(), f.line_gap(), f.num_glyphs()), (1000, 800, -200, 100, 4));
    assert_eq!((f.glyph_id('A').0, f.glyph_id('B').0, f.glyph_id(' ').0, f.glyph_id('Z').0), (2, 3, 1, 0), "a missing character is glyph 0");
    assert_eq!((f.map(0x41), f.map(0x5A)), (Some(2), None));
    assert_eq!((f.advance_units(GlyphId(2)), f.advance_units(GlyphId(99))), (600, 500), "a glyph past the end has glyph 0's advance");
    assert!(!f.has_kerning());
}

#[test]
fn a_square_is_four_corners_closed_by_close_alone() {
    let f = Font::parse(basic().build()).unwrap();
    assert_eq!(
        outline(&f, 2),
        vec![PathCmd::Move(100.0, 0.0), PathCmd::Line(500.0, 0.0), PathCmd::Line(500.0, 700.0), PathCmd::Line(100.0, 700.0), PathCmd::Close]
    );
    assert_eq!(outline(&f, 1), vec![], "a space has no outline and is still a glyph that exists");
    let mut sink: Vec<PathCmd> = Vec::new();
    assert!(!f.outline(GlyphId(99), &mut sink), "a glyph that does not exist draws nothing");
    assert!(sink.is_empty());
}

#[test]
fn the_other_two_cmap_forms_find_the_same_glyphs() {
    for style in [Cmap::Four, Cmap::FourArray, Cmap::Twelve] {
        let mut spec = basic();
        spec.cmap = vec![(0x41, 2), (0x42, 3), (0x43, 1)];
        spec.cmap_style = style;
        let f = Font::parse(spec.build()).unwrap();
        let got: Vec<Option<u32>> = [0x40u32, 0x41, 0x42, 0x43, 0x44, 0x1_0000].iter().map(|&c| f.map(c)).collect();
        let name = match style {
            Cmap::Four => "format 4 by delta",
            Cmap::FourArray => "format 4 by glyph array",
            Cmap::Twelve => "format 12",
        };
        let want: Vec<Option<u32>> = vec![None, Some(2), Some(3), Some(1), None, None];
        assert_eq!(got, want, "{name}");
    }
}

#[test]
fn the_left_side_bearing_decides_where_the_outline_sits() {
    // xMin is 100 and the bearing is 130: the outline moves right by 30.
    let mut spec = basic();
    spec.glyphs[2] = glyph(600, 130, simple_glyph(&[square(100, 0, 500, 700)]));
    let f = Font::parse(spec.build()).unwrap();
    assert_eq!(outline(&f, 2)[0], PathCmd::Move(130.0, 0.0));
}

#[test]
fn a_contour_of_off_curve_points_gets_its_implied_points_and_starts_in_the_middle() {
    // Four off-curve points on a diamond: the contour starts halfway between the first and the last and has one curve per point.
    let diamond = vec![(0, -100, false), (100, 0, false), (0, 100, false), (-100, 0, false)];
    let mut spec = basic();
    spec.glyphs[2] = glyph(600, -100, simple_glyph(&[diamond]));
    let f = Font::parse(spec.build()).unwrap();
    assert_eq!(
        outline(&f, 2),
        vec![
            PathCmd::Move(-50.0, -50.0),
            PathCmd::Quad(0.0, -100.0, 50.0, -50.0),
            PathCmd::Quad(100.0, 0.0, 50.0, 50.0),
            PathCmd::Quad(0.0, 100.0, -50.0, 50.0),
            PathCmd::Quad(-100.0, 0.0, -50.0, -50.0),
            PathCmd::Close
        ]
    );
}

#[test]
fn a_contour_that_starts_off_the_curve_and_ends_on_it_starts_at_the_last_point() {
    let c = vec![(0, 0, false), (100, 100, true), (200, 0, true), (100, -100, true)];
    let mut spec = basic();
    spec.glyphs[2] = glyph(600, 0, simple_glyph(&[c]));
    let f = Font::parse(spec.build()).unwrap();
    assert_eq!(
        outline(&f, 2),
        vec![PathCmd::Move(100.0, -100.0), PathCmd::Quad(0.0, 0.0, 100.0, 100.0), PathCmd::Line(200.0, 0.0), PathCmd::Close],
        "the last point is the start, the first (off) point is a control point, and the contour ends on the start"
    );
}

#[test]
fn a_contour_of_one_point_is_a_move_and_a_close_and_two_points_are_a_line() {
    let mut spec = basic();
    spec.glyphs[2] = glyph(600, 7, simple_glyph(&[vec![(7, 9, true)], vec![(0, 0, true), (50, 0, true)]]));
    let f = Font::parse(spec.build()).unwrap();
    assert_eq!(
        outline(&f, 2),
        vec![PathCmd::Move(14.0, 9.0), PathCmd::Close, PathCmd::Move(7.0, 0.0), PathCmd::Line(57.0, 0.0), PathCmd::Close],
        "xMin is 0 (the second contour starts there), the bearing is 7, so every point moves right by 7"
    );
}

#[test]
fn a_composite_places_its_parts_by_offset_and_scale() {
    let mut spec = basic();
    // glyph 4: A moved right 1000 and B at half size, offset 0,300. 0x2000 is 0.5 in F2Dot14.
    spec.glyphs.push(glyph(900, 100, composite_glyph(100, &[comp(2, 1000, 0), Comp { scale: Some(0x2000), ..comp(3, 0, 300) }])));
    let f = Font::parse(spec.build()).unwrap();
    let got = outline(&f, 4);
    // part 1: A's square at x 1100..1500, y 0..700; shifted by the composite's bearing (100 - xMin 100 = 0)
    assert_eq!(got[0], PathCmd::Move(1100.0, 0.0));
    // part 2: B's square 100..300 x 0..500 scaled by 0.5 is 50..150 x 0..250, then moved up 300
    assert_eq!(got[5], PathCmd::Move(50.0, 300.0));
    assert_eq!(got[6], PathCmd::Line(150.0, 300.0));
    assert_eq!(got[7], PathCmd::Line(150.0, 550.0));
}

#[test]
fn a_scaled_component_offset_is_scaled_and_an_unscaled_one_is_not() {
    let mut a = basic();
    a.glyphs.push(glyph(900, 0, composite_glyph(0, &[Comp { scale: Some(0x2000), extra: 0x0800, ..comp(2, 400, 0) }])));
    let mut b = basic();
    b.glyphs.push(glyph(900, 0, composite_glyph(0, &[Comp { scale: Some(0x2000), extra: 0x1000, ..comp(2, 400, 0) }])));
    let (fa, fb) = (Font::parse(a.build()).unwrap(), Font::parse(b.build()).unwrap());
    // A's square starts at x 100; half size is 50; the offset is 400 scaled (200) or not (400).
    assert_eq!(outline(&fa, 4)[0], PathCmd::Move(250.0, 0.0));
    assert_eq!(outline(&fb, 4)[0], PathCmd::Move(450.0, 0.0));
}

#[test]
fn a_composite_that_contains_itself_is_refused_and_does_not_hang() {
    let mut spec = basic();
    spec.glyphs.push(glyph(900, 0, composite_glyph(0, &[comp(4, 0, 0)])));
    let f = Font::parse(spec.build()).unwrap();
    let mut sink: Vec<PathCmd> = Vec::new();
    assert!(!f.outline(GlyphId(4), &mut sink));
    assert!(sink.is_empty());
}

/// Glyph 4 holds 40 copies of glyph 5, which holds 40 copies of glyph 6, and so on down eight levels: 40^8 parts if every one is followed.
/// `leaf` is the glyph at the bottom.
fn deep_wide(leaf: Glyph) -> Font {
    let mut spec = basic();
    for level in 0..8u16 {
        let child = 4 + level + 1;
        let comps: Vec<Comp> = (0..40).map(|_| comp(child, 0, 0)).collect();
        spec.glyphs.push(glyph(900, 0, composite_glyph(0, &comps)));
    }
    spec.glyphs.push(leaf);
    Font::parse(spec.build()).unwrap()
}

#[test]
fn a_wide_and_deep_graph_of_parts_with_no_points_is_stopped_by_the_budget_of_components() {
    // The bottom glyph has no outline, so no point limit is ever reached: only the count of parts visited can stop the walk.
    let f = deep_wide(glyph(100, 0, Vec::new()));
    let mut sink: Vec<PathCmd> = Vec::new();
    let start = std::time::Instant::now();
    assert!(!f.outline(GlyphId(4), &mut sink));
    assert!(start.elapsed().as_secs() < 2, "the walk was cut short");
}

#[test]
fn a_wide_and_deep_graph_of_parts_with_points_is_stopped_by_the_limit_on_points() {
    let f = deep_wide(glyph(900, 100, simple_glyph(&[square(100, 0, 500, 700)])));
    let mut sink: Vec<PathCmd> = Vec::new();
    let start = std::time::Instant::now();
    assert!(!f.outline(GlyphId(4), &mut sink));
    assert!(start.elapsed().as_secs() < 2, "the walk was cut short");
}

#[test]
fn a_component_placed_by_matching_points_is_skipped_and_the_rest_is_kept() {
    let mut spec = basic();
    spec.glyphs.push(glyph(900, 100, composite_glyph(100, &[Comp { by_points: true, ..comp(3, 0, 0) }, comp(2, 0, 0)])));
    let f = Font::parse(spec.build()).unwrap();
    let got = outline(&f, 4);
    assert_eq!(got.len(), 5, "only A's square is drawn");
    assert_eq!(got[0], PathCmd::Move(100.0, 0.0));
}

#[test]
fn short_loca_offsets_are_halved() {
    let mut spec = basic();
    spec.long_loca = false;
    let f = Font::parse(spec.build()).unwrap();
    assert_eq!(outline(&f, 2)[0], PathCmd::Move(100.0, 0.0));
    assert_eq!(outline(&f, 3)[0], PathCmd::Move(100.0, 0.0));
}

#[test]
fn kerning_is_read_and_a_pair_cannot_take_more_than_the_next_glyph_is_wide() {
    let mut spec = basic();
    // B then B: -50, a normal pull. A (600 wide) then B (400 wide): -500, which would leave A 100 wide and "AB" narrower than "A".
    // B then A: -5000, far more than anything.
    spec.kern = Some(vec![(3, 3, -50), (2, 3, -500), (3, 2, -5000)]);
    let f = Font::parse(spec.build()).unwrap();
    assert!(f.has_kerning());
    assert_eq!((f.kern_units(GlyphId(3), GlyphId(3)), f.kern_units(GlyphId(2), GlyphId(3)), f.kern_units(GlyphId(3), GlyphId(2))), (-50, -500, -5000));
    assert_eq!(f.kern_units(GlyphId(2), GlyphId(2)), 0);
    let s = scale_for(&f, 1000.0); // one pixel per unit
    assert_eq!(advance_px(&f, s, GlyphId(3), Some(GlyphId(3))), 350.0, "400 - 50, as the font says");
    assert_eq!(advance_px(&f, s, GlyphId(2), Some(GlyphId(3))), 200.0, "600 - 500 is cut to 600 - 400: B's own width is the most it can take");
    assert_eq!(advance_px(&f, s, GlyphId(3), Some(GlyphId(2))), 0.0, "400 - 600 is below zero, so 0");
    assert_eq!(advance_px(&f, s, GlyphId(3), None), 400.0, "no next glyph, no kerning");

    // The reason: appending a character never makes the line narrower.
    let mut fonts = mid_text::Fonts::new();
    let id = fonts.add(f);
    let style = mid_text::TextStyle::new(id, 1000.0);
    for (shorter, longer) in [("A", "AB"), ("B", "BA"), ("B", "BB"), ("AB", "ABA")] {
        use mid_text::TextMeasure;
        assert!(fonts.line_width(longer, &style) >= fonts.line_width(shorter, &style), "{shorter:?} then {longer:?}");
    }
}

#[test]
fn damaged_and_foreign_files_are_errors_and_never_panics() {
    let good = basic().build();
    assert!(matches!(Font::parse(Vec::new()), Err(FontError::Truncated)));
    assert!(matches!(Font::parse(vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]), Err(FontError::NotTrueType)));
    let mut otto = good.clone();
    otto[..4].copy_from_slice(b"OTTO");
    assert!(matches!(Font::parse(otto), Err(FontError::Unsupported(_))));
    // Every prefix of a good font is either read or refused.
    for len in 0..good.len() {
        let _ = Font::parse(good[..len].to_vec());
    }
    // A table the reader needs, missing: drop the directory entries one at a time by corrupting their tags.
    for i in 0..7 {
        let mut broken = good.clone();
        broken[12 + 16 * i] ^= 0x40;
        assert!(Font::parse(broken).is_err(), "table {i} was renamed");
    }
}
