// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-raster.md, section "canvas.rs"
// ============================================================================
//! The drawing surface: shapes, a clip stack and a blend space over a pixel
//! buffer.

use mid_math::Color32;

use crate::clip::{ClipStack, IRect};
use crate::cover::{self, FillRule, Mask, Scratch};
use crate::fixed::{floor_div, from_f32, ONE};
use crate::path::{Path, Segment};
use crate::pixel::{over, BlendSpace, SurfaceMut};
use crate::shapes::{self, rect_bounds, rect_coverage};

/// What a canvas had to ignore or repair, as `docs/mid-ui-contracts.md`
/// section 2.5 asks for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    /// Pops with no clip open.
    pub ignored_pops: u32,
    /// Clips still open when [`Canvas::finish`] closed them.
    pub closed_clips: u32,
    /// Shapes that drew nothing because a value was not finite or a size was
    /// not positive.
    pub skipped_shapes: u32,
}

/// Draws into a surface through a clip stack, in one blend space.
#[derive(Debug)]
pub struct Canvas<'a> {
    surface: SurfaceMut<'a>,
    clip: ClipStack,
    space: BlendSpace,
    stats: Stats,
    scratch: Scratch,
}

impl<'a> Canvas<'a> {
    /// A canvas over `surface` that blends in sRGB.
    pub fn new(surface: SurfaceMut<'a>) -> Self {
        let bounds = IRect::new(0, 0, surface.width() as i32, surface.height() as i32);
        Self {
            surface,
            clip: ClipStack::new(bounds),
            space: BlendSpace::Srgb,
            stats: Stats::default(),
            scratch: Scratch::default(),
        }
    }

    /// Chooses the blend space for everything drawn afterwards.
    pub fn with_blend_space(mut self, space: BlendSpace) -> Self {
        self.space = space;
        self
    }

    /// The pixels drawn so far.
    pub fn surface(&self) -> &SurfaceMut<'a> {
        &self.surface
    }

    /// What was ignored or repaired so far.
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// The clip in force.
    pub fn clip(&self) -> IRect {
        self.clip.current()
    }

    /// How many clips are open.
    pub fn clip_depth(&self) -> usize {
        self.clip.depth()
    }

    /// Opens a clip rectangle. Its edges snap to the nearest pixel edges and it
    /// is intersected with the clip below.
    pub fn push_clip(&mut self, x: f32, y: f32, w: f32, h: f32) {
        let edges = (|| Some((from_f32(x)?, from_f32(y)?, from_f32(x + w)?, from_f32(y + h)?)))();
        self.clip.push(edges);
    }

    /// Closes the newest clip; counted and ignored when none is open.
    pub fn pop_clip(&mut self) {
        if !self.clip.pop() {
            self.stats.ignored_pops += 1;
        }
    }

    /// Closes any clips still open, counts them and returns the totals.
    pub fn finish(&mut self) -> Stats {
        self.stats.closed_clips += self.clip.close_all() as u32;
        self.stats
    }

    fn blend_at(&mut self, x: i32, y: i32, color: Color32, coverage: u8) {
        if coverage == 0 {
            return;
        }
        let src = color.scale_alpha_rounded(coverage);
        if src.a == 0 {
            return;
        }
        let (ux, uy) = (x as u32, y as u32);
        let dst = self.surface.pixel(ux, uy);
        self.surface.set(ux, uy, over(dst, src, self.space));
    }

    /// Fills an axis-aligned rectangle with exact coverage on its edges.
    pub fn fill_rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: Color32) {
        let edges = (|| {
            if !(w > 0.0 && h > 0.0) {
                return None;
            }
            Some((from_f32(x)?, from_f32(y)?, from_f32(x + w)?, from_f32(y + h)?))
        })();
        let Some((x0, y0, x1, y1)) = edges else {
            self.stats.skipped_shapes += 1;
            return;
        };
        let region = rect_bounds(x0, y0, x1, y1).intersect(&self.clip.current());
        if region.is_empty() {
            return;
        }
        // The pixels whose whole width the rectangle covers all have the same
        // coverage on one row, so a row is two short edges and one span. The
        // result is the same as asking `rect_coverage` for every pixel.
        let full_from = floor_div(x0 + ONE - 1, ONE) as i32;
        let full_to = floor_div(x1, ONE) as i32;
        let (lo, hi) = (full_from.max(region.x0), full_to.min(region.x1));
        for py in region.y0..region.y1 {
            if lo < hi {
                for px in region.x0..lo {
                    self.blend_at(px, py, color, rect_coverage(x0, y0, x1, y1, px, py));
                }
                self.fill_span(lo, hi, py, color, rect_coverage(x0, y0, x1, y1, lo, py));
                for px in hi..region.x1 {
                    self.blend_at(px, py, color, rect_coverage(x0, y0, x1, y1, px, py));
                }
            } else {
                for px in region.x0..region.x1 {
                    self.blend_at(px, py, color, rect_coverage(x0, y0, x1, y1, px, py));
                }
            }
        }
    }

    // Blends one color of one coverage over the pixels `x0..x1` of row `y`.
    fn fill_span(&mut self, x0: i32, x1: i32, y: i32, color: Color32, coverage: u8) {
        if coverage == 0 {
            return;
        }
        let src = color.scale_alpha_rounded(coverage);
        if src.a == 0 {
            return;
        }
        if src.a == 255 {
            self.surface.fill_span(y as u32, x0 as u32, x1 as u32, src);
            return;
        }
        let space = self.space;
        for px in self.surface.span_mut(y as u32, x0 as u32, x1 as u32).chunks_exact_mut(4) {
            let out = over(Color32 { r: px[0], g: px[1], b: px[2], a: px[3] }, src, space);
            px.copy_from_slice(&[out.r, out.g, out.b, out.a]);
        }
    }

    /// Fills a rounded rectangle. A radius of zero is the plain rectangle; a
    /// larger one is held to half of the shorter side.
    pub fn fill_rounded_rect(&mut self, x: f32, y: f32, w: f32, h: f32, radius: f32, color: Color32) {
        if radius.is_finite() && radius > 0.0 {
            match shapes::rounded_rect(x, y, w, h, radius) {
                Some(p) => self.fill_path(&p, FillRule::NonZero, color),
                None => self.stats.skipped_shapes += 1,
            }
        } else {
            self.fill_rect(x, y, w, h, color);
        }
    }

    /// Draws a line of the given width with butt caps.
    pub fn stroke_line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, width: f32, color: Color32) {
        match shapes::line_segments(x0, y0, x1, y1, width) {
            Some((segs, n)) => self.fill_segments(&segs[..n], FillRule::NonZero, color),
            None => self.stats.skipped_shapes += 1,
        }
    }

    /// Blends a stored coverage mask in `color`, with the mask's own pixel
    /// `(x, y)` landing on the canvas pixel `(x + dx, y + dy)`.
    ///
    /// The result is the one [`Canvas::fill_path`] gives for the path the mask
    /// was made from, moved by the whole-pixel offset, under the same clip. A
    /// mask whose data is shorter than its region draws nothing and counts as a
    /// skipped shape; an empty mask or a transparent color draws nothing and is
    /// not an error. Offsets are added in 64 bits, so any `dx` and `dy` is safe.
    pub fn draw_mask(&mut self, mask: &Mask, dx: i32, dy: i32, color: Color32) {
        let r = mask.region;
        if r.x1 <= r.x0 || r.y1 <= r.y0 {
            return;
        }
        let (w, h) = ((r.x1 as i64 - r.x0 as i64) as usize, (r.y1 as i64 - r.y0 as i64) as usize);
        if !w.checked_mul(h).is_some_and(|n| mask.data.len() >= n) {
            self.stats.skipped_shapes += 1;
            return;
        }
        if color.a == 0 {
            return;
        }
        let clip = self.clip.current();
        let (ox, oy) = (r.x0 as i64 + dx as i64, r.y0 as i64 + dy as i64);
        let x0 = ox.max(clip.x0 as i64);
        let x1 = (ox + w as i64).min(clip.x1 as i64);
        let y0 = oy.max(clip.y0 as i64);
        let y1 = (oy + h as i64).min(clip.y1 as i64);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        for py in y0..y1 {
            let row = (py - oy) as usize * w;
            for px in x0..x1 {
                self.blend_at(px as i32, py as i32, color, mask.data[row + (px - ox) as usize]);
            }
        }
    }

    /// Fills a path under a fill rule.
    pub fn fill_path(&mut self, path: &Path, rule: FillRule, color: Color32) {
        let Some(segs) = path.flatten() else {
            self.stats.skipped_shapes += 1;
            return;
        };
        self.fill_segments(&segs, rule, color);
    }

    // Fills the outline given as fixed-point edges: the part of `fill_path` after the path has been flattened.
    fn fill_segments(&mut self, segs: &[Segment], rule: FillRule, color: Color32) {
        let Some(bounds) = cover::bounds(segs) else {
            return;
        };
        let region = bounds.intersect(&self.clip.current());
        if region.is_empty() {
            return;
        }
        // The scratch is taken out so the callback can borrow the canvas.
        let mut scratch = std::mem::take(&mut self.scratch);
        cover::rasterize_runs(segs, region, rule, &mut scratch, &mut |y, x0, x1, c| {
            self.fill_span(x0, x1, y, color, c);
        });
        self.scratch = scratch;
    }
}
