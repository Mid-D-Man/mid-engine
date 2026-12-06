// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-raster.md, section "canvas.rs"
// ============================================================================
//! Blending a stored coverage mask: the path a glyph cache draws through.
//!
//! A mask made once from a path and blended at an integer offset must give the
//! bytes that filling the same path at that offset gives, under any clip and in
//! either blend space. The pixel arithmetic is also checked by hand against
//! `over`, so the comparison with `fill_path` does not stand alone.

use std::panic::{catch_unwind, AssertUnwindSafe};

use mid_math::Color32;
use mid_raster::cover::{bounds, rasterize};
use mid_raster::pixel::over;
use mid_raster::{BlendSpace, Canvas, FillRule, IRect, Mask, Path, Surface};

// A shape with a curve, a hole and fractional edges, so coverage takes many values.
fn shape(ox: f32, oy: f32) -> Path {
    let mut p = Path::new();
    p.move_to(ox + 1.3, oy + 0.4)
        .line_to(ox + 9.7, oy + 0.9)
        .quad_to(ox + 11.0, oy + 6.2, ox + 5.5, oy + 10.8)
        .line_to(ox + 0.6, oy + 7.7)
        .close();
    p.move_to(ox + 3.0, oy + 3.0)
        .line_to(ox + 3.0, oy + 6.0)
        .line_to(ox + 6.0, oy + 6.0)
        .line_to(ox + 6.0, oy + 3.0)
        .close();
    p
}

fn mask_of(p: &Path) -> Mask {
    let segs = p.flatten().expect("finite path");
    let region = bounds(&segs).expect("segments");
    rasterize(&segs, region, FillRule::NonZero)
}

const BG: Color32 = Color32 { r: 10, g: 20, b: 30, a: 255 };
const INK: Color32 = Color32 { r: 240, g: 120, b: 60, a: 200 };

fn fresh(w: u32, h: u32) -> Surface {
    let mut s = Surface::new(w, h);
    s.as_mut().clear(BG);
    s
}

fn by_path(w: u32, h: u32, dx: i32, dy: i32, clip: Option<(f32, f32, f32, f32)>, space: BlendSpace) -> Vec<u8> {
    let mut s = fresh(w, h);
    {
        let mut c = Canvas::new(s.as_mut()).with_blend_space(space);
        if let Some((x, y, cw, ch)) = clip {
            c.push_clip(x, y, cw, ch);
        }
        c.fill_path(&shape(dx as f32, dy as f32), FillRule::NonZero, INK);
        c.finish();
    }
    s.bytes().to_vec()
}

fn by_mask(w: u32, h: u32, dx: i32, dy: i32, clip: Option<(f32, f32, f32, f32)>, space: BlendSpace) -> Vec<u8> {
    let mask = mask_of(&shape(0.0, 0.0));
    let mut s = fresh(w, h);
    {
        let mut c = Canvas::new(s.as_mut()).with_blend_space(space);
        if let Some((x, y, cw, ch)) = clip {
            c.push_clip(x, y, cw, ch);
        }
        c.draw_mask(&mask, dx, dy, INK);
        c.finish();
    }
    s.bytes().to_vec()
}

#[test]
fn a_mask_blended_at_an_integer_offset_equals_filling_the_path_there() {
    for &(dx, dy) in &[(0, 0), (3, 2), (10, 7), (-4, -3), (20, 17)] {
        assert_eq!(
            by_mask(32, 24, dx, dy, None, BlendSpace::Srgb),
            by_path(32, 24, dx, dy, None, BlendSpace::Srgb),
            "offset ({dx}, {dy})"
        );
    }
}

#[test]
fn it_holds_in_linear_light_too() {
    assert_eq!(
        by_mask(32, 24, 5, 4, None, BlendSpace::Linear),
        by_path(32, 24, 5, 4, None, BlendSpace::Linear)
    );
}

#[test]
fn it_holds_under_a_clip_that_cuts_the_shape() {
    for clip in [(6.0, 5.0, 7.0, 4.0), (0.0, 0.0, 9.0, 9.0), (12.0, 9.0, 40.0, 40.0), (8.0, 8.0, 0.0, 5.0)] {
        assert_eq!(
            by_mask(32, 24, 4, 3, Some(clip), BlendSpace::Srgb),
            by_path(32, 24, 4, 3, Some(clip), BlendSpace::Srgb),
            "clip {clip:?}"
        );
    }
}

#[test]
fn it_holds_where_the_shape_runs_off_every_edge_of_the_surface() {
    for &(dx, dy) in &[(-6, 2), (28, 2), (4, -5), (4, 20), (-20, -20), (60, 60)] {
        assert_eq!(
            by_mask(32, 24, dx, dy, None, BlendSpace::Srgb),
            by_path(32, 24, dx, dy, None, BlendSpace::Srgb),
            "offset ({dx}, {dy})"
        );
    }
}

#[test]
fn the_pixels_are_what_over_gives_for_each_coverage() {
    // A mask built by hand: coverage 255, 128, 0, 64 on a 2 by 2 region at (1, 1).
    let mask = Mask { region: IRect::new(1, 1, 3, 3), data: vec![255, 128, 0, 64] };
    for space in [BlendSpace::Srgb, BlendSpace::Linear] {
        let mut s = fresh(6, 6);
        {
            let mut c = Canvas::new(s.as_mut()).with_blend_space(space);
            c.draw_mask(&mask, 2, 1, INK);
        }
        let want = |cov: u8| over(BG, INK.scale_alpha_rounded(cov), space);
        // Region (1, 1) shifted by (2, 1) lands on x 3..5 and y 2..4.
        assert_eq!(s.pixel(3, 2), want(255), "{space:?}");
        assert_eq!(s.pixel(4, 2), want(128), "{space:?}");
        assert_eq!(s.pixel(3, 3), BG, "zero coverage leaves the pixel alone");
        assert_eq!(s.pixel(4, 3), want(64), "{space:?}");
        // Nothing outside the shifted region changed.
        for (x, y) in [(2, 2), (5, 2), (3, 1), (4, 4), (0, 0), (5, 5)] {
            assert_eq!(s.pixel(x, y), BG, "({x}, {y})");
        }
    }
}

#[test]
fn a_transparent_color_and_an_empty_mask_draw_nothing() {
    let mask = mask_of(&shape(0.0, 0.0));
    let mut s = fresh(16, 16);
    {
        let mut c = Canvas::new(s.as_mut());
        c.draw_mask(&mask, 2, 2, Color32::new(255, 255, 255, 0));
        let empty = Mask { region: IRect::new(0, 0, 0, 0), data: Vec::new() };
        c.draw_mask(&empty, 2, 2, INK);
        assert_eq!(c.finish().skipped_shapes, 0, "an empty mask is not an error");
    }
    assert_eq!(s.bytes(), fresh(16, 16).bytes());
}

#[test]
fn a_mask_whose_data_is_too_short_draws_nothing_and_is_counted() {
    let bad = Mask { region: IRect::new(0, 0, 4, 4), data: vec![255; 15] };
    let mut s = fresh(8, 8);
    let stats = {
        let mut c = Canvas::new(s.as_mut());
        c.draw_mask(&bad, 1, 1, INK);
        c.finish()
    };
    assert_eq!(stats.skipped_shapes, 1);
    assert_eq!(s.bytes(), fresh(8, 8).bytes());
}

#[test]
fn offsets_at_the_ends_of_the_integer_range_do_not_panic_or_draw() {
    let mask = mask_of(&shape(0.0, 0.0));
    let mut s = fresh(8, 8);
    let r = catch_unwind(AssertUnwindSafe(|| {
        let mut c = Canvas::new(s.as_mut());
        for &(dx, dy) in &[(i32::MAX, 0), (0, i32::MAX), (i32::MIN, 0), (0, i32::MIN), (i32::MAX, i32::MAX), (i32::MIN, i32::MIN)] {
            c.draw_mask(&mask, dx, dy, INK);
        }
    }));
    assert!(r.is_ok(), "no panic");
    assert_eq!(s.bytes(), fresh(8, 8).bytes());
}

#[test]
fn a_mask_with_a_region_far_from_the_origin_lands_where_its_region_and_offset_say() {
    // Region at (-3, -2): the offset moves it, the region is not an origin to subtract.
    let mask = Mask { region: IRect::new(-3, -2, -1, 0), data: vec![255; 4] };
    let mut s = fresh(8, 8);
    {
        let mut c = Canvas::new(s.as_mut());
        c.draw_mask(&mask, 5, 4, Color32::new(255, 0, 0, 255));
    }
    let red = Color32::new(255, 0, 0, 255);
    for (x, y, hit) in [(2, 2, true), (3, 2, true), (2, 3, true), (3, 3, true), (4, 3, false), (1, 2, false), (2, 4, false)] {
        assert_eq!(s.pixel(x, y) == red, hit, "({x}, {y})");
    }
}
