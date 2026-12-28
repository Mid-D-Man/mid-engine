// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-editor.md, section "viewport.rs"
// ============================================================================
//! The scene viewport: a 3D orbit view and a top-down 2D view, both drawn as
//! lines and rectangles projected on the CPU.

use crate::camera::{axis_view, Area, Basis, Orbit, Ortho, Perspective};
use crate::paint::{rgba, PaintList};
use mid_ecs::Entity;

use crate::scene::EDGES;
use crate::world::{Drawable, Kind};
use mid_geom::{Capsule, Ray3, Sphere, AABB};
use mid_math::Vec3;
use mid_ui::GizmoAxis;

const GRID_HALF: i32 = 10;
const FAR: f32 = 300.0;
const MINOR: u32 = rgba(255, 255, 255, 30);
const AXIS_X: u32 = rgba(229, 115, 115, 200);
const AXIS_Z: u32 = rgba(100, 181, 246, 200);
const AXIS_Y: u32 = rgba(129, 199, 132, 200);
/// The grid line along each axis.
const AXIS_LINE: [u32; 3] = [AXIS_X, AXIS_Y, AXIS_Z];
/// The color of the selection outline.
pub const SELECTED: u32 = rgba(255, 213, 79, 255);

/// True when `value` beats the best candidate so far, or there is none yet.
fn is_better(best: Option<(Entity, f32)>, value: f32) -> bool {
    match best {
        Some((_, b)) => value < b,
        None => true,
    }
}

/// Part of a circle of `radius` about `center` in the plane of `u` and `v`, as
/// `n` straight pieces.
#[allow(clippy::too_many_arguments)]
fn arc(
    segment: &mut impl FnMut(Vec3, Vec3),
    center: Vec3,
    u: Vec3,
    v: Vec3,
    radius: f32,
    from: f32,
    turn: f32,
    n: usize,
) {
    let at = |i: usize| {
        let a = from + turn * i as f32 / n as f32;
        center + u * (radius * a.cos()) + v * (radius * a.sin())
    };
    for i in 0..n {
        segment(at(i), at(i + 1));
    }
}

/// The outline of a round shape, as circles of `sides` pieces and straight
/// lines in the shape's own space. A box has its corners instead.
fn outline(kind: Kind, sides: usize, mut segment: impl FnMut(Vec3, Vec3)) {
    use std::f32::consts::{PI, TAU};
    let (x, y, z) = (
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    );
    let s = &mut segment;
    match kind {
        Kind::Box => {}
        Kind::Sphere { radius } => {
            let origin = Vec3::new(0.0, 0.0, 0.0);
            for (u, v) in [(x, y), (x, z), (z, y)] {
                arc(s, origin, u, v, radius, 0.0, TAU, sides);
            }
        }
        Kind::Capsule {
            radius,
            half_height,
        } => {
            let (top, bottom) = (y * half_height, y * -half_height);
            arc(s, top, x, z, radius, 0.0, TAU, sides);
            arc(s, bottom, x, z, radius, 0.0, TAU, sides);
            for side in [x * radius, x * -radius, z * radius, z * -radius] {
                s(bottom + side, top + side);
            }
            for u in [x, z] {
                arc(s, top, u, y, radius, 0.0, PI, sides / 2);
                arc(s, bottom, u, y, radius, PI, PI, sides / 2);
            }
        }
    }
}

/// Which world axis a unit vector along one of them runs on.
fn axis_of(v: [f32; 3]) -> usize {
    if v[0] != 0.0 {
        0
    } else if v[1] != 0.0 {
        1
    } else {
        2
    }
}

/// Half the width and height on screen of a box of half sizes `ext` seen
/// along an axis.
fn footprint(ext: [f32; 3], right: [f32; 3], up: [f32; 3]) -> (f32, f32) {
    let over = |v: [f32; 3]| ext[0] * v[0].abs() + ext[1] * v[1].abs() + ext[2] * v[2].abs();
    (over(right), over(up))
}

/// The outline of a rectangle of half sizes `r` about `c` with its corners as
/// round as they can be: a circle when the sides are alike, else two round
/// ends and two straight edges.
fn stadium(c: [f32; 2], r: [f32; 2], mut segment: impl FnMut([f32; 2], [f32; 2])) {
    const PIECES: usize = 6;
    let k = r[0].min(r[1]);
    let (dx, dy) = (r[0] - k, r[1] - k);
    let mut points = Vec::with_capacity(4 * (PIECES + 1));
    // A quarter circle at each corner, going round.
    for (n, (sx, sy)) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
        .into_iter()
        .enumerate()
    {
        for i in 0..=PIECES {
            let a = (n as f32 + i as f32 / PIECES as f32) * std::f32::consts::FRAC_PI_2;
            points.push([c[0] + sx * dx + k * a.cos(), c[1] + sy * dy + k * a.sin()]);
        }
    }
    for i in 0..points.len() {
        let (p, q) = (points[i], points[(i + 1) % points.len()]);
        if (p[0] - q[0]).abs() > 0.01 || (p[1] - q[1]).abs() > 0.01 {
            segment(p, q);
        }
    }
}

/// How far from `eye` the ray towards `towards` meets the shape, if it does.
/// The ray is taken into the shape's own space, so a turned or stretched shape
/// is hit exactly.
fn ray_distance(d: &Drawable, eye: Vec3, towards: Vec3) -> Option<f32> {
    let into = d.xf.inverse();
    let origin = into.transform_point(eye);
    let direction = into.transform_point(eye + towards) - origin;
    // `new` makes the direction of length one, which the capsule cast needs.
    let ray = Ray3::new(origin, direction)?;
    let hit = match d.kind {
        Kind::Box => {
            let half = Vec3::new(d.half[0], d.half[1], d.half[2]);
            ray.intersect_aabb(&AABB::from_center_half_extents(
                Vec3::new(0.0, 0.0, 0.0),
                half,
            ))
        }
        Kind::Sphere { radius } => {
            ray.intersect_sphere(&Sphere::new(Vec3::new(0.0, 0.0, 0.0), radius))
        }
        Kind::Capsule {
            radius,
            half_height,
        } => ray.intersect_capsule(&Capsule::new(
            Vec3::new(0.0, -half_height, 0.0),
            Vec3::new(0.0, half_height, 0.0),
            radius,
        )),
    }?;
    let along = d.xf.transform_point(hit.point) - eye;
    let distance = along.dot(towards) / towards.length();
    (distance.is_finite() && distance >= 0.0).then_some(distance)
}

/// The viewport's state: which view, and where each camera is.
#[derive(Clone, Copy, Debug, Default)]
pub struct Viewport {
    /// True for the top-down 2D view.
    pub mode2d: bool,
    /// The 3D camera.
    pub orbit: Orbit,
    /// The 2D camera.
    pub ortho: Ortho,
    /// Whether the ground grid is left out.
    pub hide_grid: bool,
}

impl Viewport {
    /// Which way the screen's right, up and the view itself point now.
    pub fn view_basis(&self) -> Basis {
        if self.mode2d {
            axis_view(self.ortho.from)
        } else {
            self.orbit.basis()
        }
    }

    /// Turns to look from the end `from` of an axis: the 3D camera swings
    /// there, the 2D view changes the plane it shows. Asked for the end it is
    /// looking from already, it goes to the other one.
    pub fn look_from(&mut self, from: GizmoAxis) -> GizmoAxis {
        let (_, _, forward) = self.view_basis();
        let out: [f32; 3] = from.direction();
        let there = forward[0] * out[0] + forward[1] * out[1] + forward[2] * out[2] < -0.999;
        let from = if there { from.opposite() } else { from };
        if self.mode2d {
            self.ortho.from = from;
        } else {
            self.orbit.look_from(from);
        }
        from
    }

    /// One finger moved: turns the 3D camera, or slides the 2D view.
    pub fn drag(&mut self, dx: f32, dy: f32, area_h: f32) {
        if self.mode2d {
            let _ = area_h;
            self.ortho.pan(dx, dy);
        } else {
            self.orbit.orbit(dx, dy);
        }
    }

    /// Two fingers moved: zooms, and slides the view with their midpoint.
    pub fn pinch(&mut self, ratio: f32, dx: f32, dy: f32, area_h: f32) {
        if self.mode2d {
            self.ortho.zoom(ratio);
            self.ortho.pan(dx, dy);
        } else {
            self.orbit.zoom(ratio);
            self.orbit.pan(dx, dy, area_h);
        }
    }

    /// Draws the grid, the scene and the selection into `out`, inside `area`.
    /// `unit` scales line widths with the screen.
    pub fn paint(
        &self,
        drawables: &[Drawable],
        area: Area,
        selected: Option<Entity>,
        unit: f32,
        out: &mut PaintList,
    ) {
        let lw = (unit * 0.5).max(1.0);
        if self.mode2d {
            self.paint_2d(drawables, area, selected, lw, out);
        } else {
            self.paint_3d(drawables, area, selected, lw, out);
        }
    }

    fn paint_3d(
        &self,
        drawables: &[Drawable],
        area: Area,
        selected: Option<Entity>,
        lw: f32,
        out: &mut PaintList,
    ) {
        let cam = Perspective::new(&self.orbit, area);
        let g = GRID_HALF as f32;
        let lines = if self.hide_grid { -1 } else { GRID_HALF };
        for i in -lines..=lines {
            let f = i as f32;
            let (cx, cz) = if i == 0 {
                (AXIS_Z, AXIS_X)
            } else {
                (MINOR, MINOR)
            };
            if let Some((a, b)) = cam.line([f, 0.0, -g], [f, 0.0, g]) {
                out.line(a[0], a[1], b[0], b[1], lw, cx);
            }
            if let Some((a, b)) = cam.line([-g, 0.0, f], [g, 0.0, f]) {
                out.line(a[0], a[1], b[0], b[1], lw, cz);
            }
        }
        for d in drawables {
            if selected == Some(d.entity) {
                continue;
            }
            self.draw_box_3d(&cam, area, d, d.color, lw, out);
        }
        for d in drawables.iter().filter(|d| selected == Some(d.entity)) {
            self.draw_box_3d(&cam, area, d, SELECTED, lw * 2.0, out);
        }
    }

    fn draw_box_3d(
        &self,
        cam: &Perspective,
        area: Area,
        e: &Drawable,
        color: u32,
        lw: f32,
        out: &mut PaintList,
    ) {
        let Some((c, depth)) = cam.project(e.center()) else {
            return;
        };
        if depth > FAR {
            return;
        }
        let r = cam.pixels(e.radius() * 1.8, depth);
        if c[0] + r < area.x
            || c[0] - r > area.x + area.w
            || c[1] + r < area.y
            || c[1] - r > area.y + area.h
        {
            return;
        }
        if r < 3.0 {
            out.rect(c[0] - 1.0, c[1] - 1.0, 2.0, 2.0, color, 0.0);
            return;
        }
        let mut segment = |a: [f32; 3], b: [f32; 3]| {
            if let Some((p, q)) = cam.line(a, b) {
                out.line(p[0], p[1], q[0], q[1], lw, color);
            }
        };
        if e.kind == Kind::Box {
            let corners = e.corners();
            for (a, b) in EDGES {
                segment(corners[a], corners[b]);
            }
        } else {
            // Fewer sides for a shape that is only a few pixels across.
            let sides = if r < 40.0 { 12 } else { 28 };
            outline(e.kind, sides, |a, b| {
                let (a, b) = (e.xf.transform_point(a), e.xf.transform_point(b));
                segment([a.x, a.y, a.z], [b.x, b.y, b.z]);
            });
        }
    }

    fn paint_2d(
        &self,
        drawables: &[Drawable],
        area: Area,
        selected: Option<Entity>,
        lw: f32,
        out: &mut PaintList,
    ) {
        let cam = &self.ortho;
        let step = if cam.scale >= 12.0 { 1.0 } else { 5.0 };
        let (right, up, _) = axis_view(cam.from);
        // The world axes that run across and up the screen.
        let (across, upward) = (axis_of(right), axis_of(up));
        let half = [area.w * 0.5 / cam.scale, area.h * 0.5 / cam.scale];
        for (runs, at, reach) in [(upward, across, half), (across, upward, [half[1], half[0]])] {
            if self.hide_grid {
                break;
            }
            let from = ((cam.center[at] - reach[0]) / step).floor() as i32;
            let to = ((cam.center[at] + reach[0]) / step).ceil() as i32;
            for i in from..=to.min(from.saturating_add(399)) {
                let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
                (a[at], b[at]) = (i as f32 * step, i as f32 * step);
                (a[runs], b[runs]) = (cam.center[runs] - reach[1], cam.center[runs] + reach[1]);
                let (a, b) = (cam.project(area, a), cam.project(area, b));
                // The line through the origin is the axis it runs along.
                let color = if i == 0 { AXIS_LINE[runs] } else { MINOR };
                out.line(a[0], a[1], b[0], b[1], lw, color);
            }
        }
        for e in drawables {
            let c = cam.project(area, e.center());
            let (rx, rz) = footprint(e.ext, right, up);
            let (rx, rz) = (rx * cam.scale, rz * cam.scale);
            if c[0] + rx < area.x
                || c[0] - rx > area.x + area.w
                || c[1] + rz < area.y
                || c[1] - rz > area.y + area.h
            {
                continue;
            }
            let sel = selected == Some(e.entity);
            if rx.max(rz) < 1.5 {
                out.rect(c[0] - 1.0, c[1] - 1.0, 2.0, 2.0, e.color, 0.0);
                continue;
            }
            let fill = (e.color & 0xFFFF_FF00) | 0x50;
            let edge = if sel { SELECTED } else { e.color };
            let w = if sel { lw * 2.0 } else { lw };
            if e.kind != Kind::Box {
                // A circle where the two sides are alike; a capsule seen from
                // the side has straight edges between its two round ends.
                let k = rx.min(rz);
                out.rect(c[0] - rx, c[1] - rz, rx * 2.0, rz * 2.0, fill, k);
                stadium(c, [rx, rz], |p, q| {
                    out.line(p[0], p[1], q[0], q[1], w, edge)
                });
                continue;
            }
            out.rect(c[0] - rx, c[1] - rz, rx * 2.0, rz * 2.0, fill, 0.0);
            let (l, r, t, b) = (c[0] - rx, c[0] + rx, c[1] - rz, c[1] + rz);
            out.line(l, t, r, t, w, edge);
            out.line(r, t, r, b, w, edge);
            out.line(r, b, l, b, w, edge);
            out.line(l, b, l, t, w, edge);
        }
    }

    /// The entity under a touch at `(x, y)`, within `slop` pixels, nearest the
    /// camera when several qualify.
    pub fn pick(
        &self,
        drawables: &[Drawable],
        area: Area,
        x: f32,
        y: f32,
        slop: f32,
    ) -> Option<Entity> {
        let mut best: Option<(Entity, f32)> = None;
        if self.mode2d {
            let (right, up, _) = axis_view(self.ortho.from);
            for e in drawables {
                let c = self.ortho.project(area, e.center());
                let (rx, rz) = footprint(e.ext, right, up);
                let (rx, rz) = (rx * self.ortho.scale + slop, rz * self.ortho.scale + slop);
                if (x - c[0]).abs() <= rx && (y - c[1]).abs() <= rz {
                    let d = (x - c[0]).powi(2) + (y - c[1]).powi(2);
                    if is_better(best, d) {
                        best = Some((e.entity, d));
                    }
                }
            }
        } else {
            let cam = Perspective::new(&self.orbit, area);
            // What is under the finger, by casting a ray at each shape.
            let (eye, towards) = cam.ray(x, y);
            for e in drawables {
                if let Some(d) = ray_distance(e, eye, towards) {
                    if is_better(best, d) {
                        best = Some((e.entity, d));
                    }
                }
            }
            if best.is_some() {
                return best.map(|(e, _)| e);
            }
            // Nothing: what is too small to hit is taken from nearby.
            for e in drawables {
                let Some((c, depth)) = cam.project(e.center()) else {
                    continue;
                };
                if depth > FAR {
                    continue;
                }
                let r = slop;
                if (x - c[0]).powi(2) + (y - c[1]).powi(2) <= r * r && is_better(best, depth) {
                    best = Some((e.entity, depth));
                }
            }
        }
        best.map(|(e, _)| e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paint::{KIND_LINE, KIND_RECT};
    use crate::world::EditorWorld;
    use mid_ecs::World;
    use mid_math::{Affine3, Vec3};

    const AREA: Area = Area {
        x: 0.0,
        y: 0.0,
        w: 400.0,
        h: 400.0,
    };

    fn count(p: &PaintList, kind: u32) -> usize {
        p.items.iter().filter(|i| i.kind == kind).count()
    }

    /// A shape at the origin, stretched by `scale`.
    fn shape(kind: Kind, half: [f32; 3], scale: f32) -> Drawable {
        let mut world = World::new();
        let mut d = boxed(&mut world, [0.0; 3]);
        d.kind = kind;
        d.half = half;
        d.xf = Affine3::from_scale(Vec3::new(scale, scale, scale));
        d
    }

    /// Whether a ray going down the z axis past `(x, y)` meets `d`.
    fn hits(d: &Drawable, x: f32, y: f32) -> Option<f32> {
        ray_distance(d, Vec3::new(x, y, 10.0), Vec3::new(0.0, 0.0, -2.0))
    }

    #[test]
    fn a_ray_meets_each_shape_where_the_shape_is_and_nowhere_else() {
        let ball = shape(Kind::Sphere { radius: 0.5 }, [0.5; 3], 2.0);
        assert!(hits(&ball, 0.99, 0.0).is_some() && hits(&ball, 1.01, 0.0).is_none());
        assert!(hits(&ball, 0.8, 0.8).is_none(), "round, not square");
        let at = hits(&ball, 0.0, 0.0).unwrap();
        assert!(
            (at - 9.0).abs() < 1e-4,
            "a distance, not a ray parameter: {at}"
        );
        let block = shape(Kind::Box, [0.5; 3], 2.0);
        assert!(hits(&block, 0.8, 0.8).is_some() && hits(&block, 1.01, 0.0).is_none());
        let pill = shape(
            Kind::Capsule {
                radius: 0.5,
                half_height: 1.0,
            },
            [0.5, 1.5, 0.5],
            1.0,
        );
        assert!(hits(&pill, 0.0, 1.49).is_some() && hits(&pill, 0.0, 1.51).is_none());
        assert!(hits(&pill, 0.45, 0.0).is_some() && hits(&pill, 0.55, 0.0).is_none());
        assert!(hits(&pill, 0.4, 1.4).is_none(), "the end is a dome");
        assert!(ray_distance(&pill, Vec3::new(0.0, 0.0, 10.0), Vec3::new(0.0, 0.0, 1.0)).is_none());
        let flat = shape(Kind::Sphere { radius: 0.5 }, [0.5; 3], 0.0);
        assert!(hits(&flat, 0.0, 0.0).is_none(), "no size, no hit");
    }

    fn cubes(n: usize) -> Vec<Drawable> {
        EditorWorld::demo(n).drawables().to_vec()
    }

    /// A unit box at `pos` standing for a fresh entity.
    fn boxed(world: &mut World, pos: [f32; 3]) -> Drawable {
        Drawable {
            kind: Kind::Box,
            entity: world.spawn(),
            xf: Affine3::from_translation(Vec3::new(pos[0], pos[1], pos[2])),
            half: [0.5; 3],
            ext: [0.5; 3],
            color: 0xFF00_00FF,
        }
    }

    #[test]
    fn an_empty_3d_scene_still_draws_the_grid() {
        let mut out = PaintList::new();
        Viewport::default().paint(&[], AREA, None, 2.0, &mut out);
        assert_eq!(count(&out, KIND_LINE), 42, "21 lines each way");
    }

    #[test]
    fn each_visible_cube_adds_twelve_edges() {
        let mut out = PaintList::new();
        Viewport::default().paint(&cubes(1), AREA, None, 2.0, &mut out);
        assert_eq!(count(&out, KIND_LINE), 42 + 12);
    }

    #[test]
    fn the_selected_cube_is_drawn_last_in_the_selection_color_and_thicker() {
        let mut out = PaintList::new();
        let boxes = cubes(4);
        Viewport::default().paint(&boxes, AREA, Some(boxes[2].entity), 2.0, &mut out);
        let last = out.items.last().unwrap();
        assert_eq!(last.color, SELECTED);
        let first_cube_line = out
            .items
            .iter()
            .find(|i| {
                i.kind == KIND_LINE && i.color != MINOR && i.color != AXIS_X && i.color != AXIS_Z
            })
            .unwrap();
        assert!(last.extra > first_cube_line.extra);
        assert_eq!(out.items.iter().filter(|i| i.color == SELECTED).count(), 12);
    }

    #[test]
    fn a_selection_that_is_not_among_the_boxes_draws_nothing_extra() {
        // Handles from another world: an index the two demo cubes do not use.
        let mut world = World::new();
        let stranger = (0..5).map(|_| world.spawn()).last().unwrap();
        let mut out = PaintList::new();
        Viewport::default().paint(&cubes(2), AREA, Some(stranger), 2.0, &mut out);
        assert_eq!(out.items.iter().filter(|i| i.color == SELECTED).count(), 0);
    }

    #[test]
    fn tiny_far_cubes_become_dots() {
        let mut out = PaintList::new();
        let v = Viewport {
            hide_grid: false,
            orbit: Orbit {
                dist: 250.0,
                ..Orbit::default()
            },
            ..Viewport::default()
        };
        v.paint(&cubes(1), AREA, None, 2.0, &mut out);
        assert_eq!(count(&out, KIND_RECT), 1);
        assert_eq!(count(&out, KIND_LINE), 42);
    }

    #[test]
    fn cubes_off_screen_and_behind_the_camera_are_skipped() {
        let v = Viewport {
            hide_grid: false,
            orbit: Orbit {
                target: [500.0, 0.0, 500.0],
                dist: 10.0,
                ..Orbit::default()
            },
            ..Viewport::default()
        };
        let mut out = PaintList::new();
        v.paint(&cubes(9), AREA, None, 2.0, &mut out);
        assert!(out.items.iter().all(|i| i.a.is_finite() && i.b.is_finite()));
        assert_eq!(count(&out, KIND_RECT), 0);
        assert!(
            out.items
                .iter()
                .all(|i| i.color == MINOR || i.color == AXIS_X || i.color == AXIS_Z),
            "only grid lines may remain, never a cube"
        );
    }

    #[test]
    fn two_d_draws_a_grid_and_a_rectangle_per_cube() {
        let v = Viewport {
            hide_grid: false,
            mode2d: true,
            ..Viewport::default()
        };
        let mut out = PaintList::new();
        v.paint(&cubes(2), AREA, None, 2.0, &mut out);
        assert!(count(&out, KIND_LINE) > 20 + 8);
        assert_eq!(count(&out, KIND_RECT), 2);
    }

    #[test]
    fn two_d_zoomed_far_out_uses_a_coarser_grid_and_stays_bounded() {
        let v = Viewport {
            hide_grid: false,
            mode2d: true,
            ortho: Ortho {
                scale: 4.0,
                ..Ortho::default()
            },
            ..Viewport::default()
        };
        let mut out = PaintList::new();
        v.paint(&[], AREA, None, 2.0, &mut out);
        assert!(count(&out, KIND_LINE) < 100, "{}", count(&out, KIND_LINE));
    }

    #[test]
    fn looking_from_an_axis_turns_the_camera_or_changes_the_plane() {
        let mut v = Viewport::default();
        assert_eq!(v.look_from(GizmoAxis::PosX), GizmoAxis::PosX);
        assert!(v.view_basis().2[0] < -0.999);
        assert_eq!(
            v.look_from(GizmoAxis::PosX),
            GizmoAxis::NegX,
            "the other end"
        );
        assert!(v.view_basis().2[0] > 0.999);
        assert_eq!(v.ortho, Ortho::default(), "the 2D view is its own");
        v.mode2d = true;
        assert_eq!(v.ortho.from, GizmoAxis::PosY, "it starts from above");
        assert_eq!(v.look_from(GizmoAxis::PosZ), GizmoAxis::PosZ);
        assert_eq!(v.view_basis(), axis_view(GizmoAxis::PosZ));
    }

    #[test]
    fn seen_from_the_front_height_is_up_the_screen_and_is_picked_there() {
        let mut v = Viewport {
            mode2d: true,
            ..Viewport::default()
        };
        v.ortho.from = GizmoAxis::PosZ;
        let mut boxes = cubes(1);
        let low = boxes[0].center();
        let mut high = boxes[0];
        high.xf = Affine3::from_translation(Vec3::new(low[0], low[1] + 3.0, low[2]));
        boxes[0] = high;
        let at = v.ortho.project(AREA, high.center());
        assert!(at[1] < v.ortho.project(AREA, low)[1] - 100.0);
        assert_eq!(v.pick(&boxes, AREA, at[0], at[1], 1.0), Some(high.entity));
    }

    #[test]
    fn dragging_orbits_in_3d_and_pans_in_2d() {
        let mut v = Viewport::default();
        let yaw = v.orbit.yaw;
        v.drag(50.0, 0.0, 400.0);
        assert_ne!(v.orbit.yaw, yaw);
        assert_eq!(v.ortho, Ortho::default());
        v.mode2d = true;
        v.drag(40.0, 0.0, 400.0);
        assert_ne!(v.ortho.center, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn pinching_zooms_the_active_camera() {
        let mut v = Viewport::default();
        let d = v.orbit.dist;
        v.pinch(2.0, 0.0, 0.0, 400.0);
        assert!(v.orbit.dist < d);
        v.mode2d = true;
        let s = v.ortho.scale;
        v.pinch(2.0, 0.0, 0.0, 400.0);
        assert!(v.ortho.scale > s);
    }

    #[test]
    fn picking_finds_the_cube_under_a_touch_and_nothing_elsewhere() {
        let v = Viewport::default();
        let boxes = cubes(1);
        let cam = Perspective::new(&v.orbit, AREA);
        let (c, _) = cam.project(boxes[0].center()).unwrap();
        assert_eq!(
            v.pick(&boxes, AREA, c[0], c[1], 10.0),
            Some(boxes[0].entity)
        );
        assert_eq!(v.pick(&boxes, AREA, 5.0, 5.0, 10.0), None);
    }

    #[test]
    fn picking_prefers_the_nearer_cube_when_two_overlap() {
        let mut world = World::new();
        let far = boxed(&mut world, [0.0, 0.5, 0.0]);
        let near = boxed(&mut world, [0.0, 0.5, 6.0]);
        let v = Viewport {
            hide_grid: false,
            orbit: Orbit {
                yaw: 0.0,
                pitch: 0.0,
                dist: 20.0,
                target: [0.0, 0.5, 0.0],
            },
            ..Viewport::default()
        };
        let cam = Perspective::new(&v.orbit, AREA);
        let (c, _) = cam.project(far.center()).unwrap();
        assert_eq!(
            v.pick(&[far, near], AREA, c[0], c[1], 30.0),
            Some(near.entity),
            "the second box is nearer the camera"
        );
    }

    #[test]
    fn picking_in_2d_uses_the_rectangle() {
        let v = Viewport {
            hide_grid: false,
            mode2d: true,
            ..Viewport::default()
        };
        let boxes = cubes(1);
        let c = v.ortho.project(AREA, boxes[0].center());
        assert_eq!(
            v.pick(&boxes, AREA, c[0] + 10.0, c[1] - 10.0, 0.0),
            Some(boxes[0].entity)
        );
        assert_eq!(v.pick(&boxes, AREA, c[0] + 100.0, c[1], 0.0), None);
    }

    #[test]
    fn a_scaled_box_is_picked_by_its_scaled_extent() {
        let mut world = World::new();
        let mut big = boxed(&mut world, [0.0, 0.5, 0.0]);
        big.ext = [3.0, 0.5, 3.0];
        let v = Viewport {
            hide_grid: false,
            mode2d: true,
            ..Viewport::default()
        };
        let c = v.ortho.project(AREA, big.center());
        let reach = 2.5 * v.ortho.scale;
        assert_eq!(
            v.pick(&[big], AREA, c[0] + reach, c[1], 0.0),
            Some(big.entity)
        );
        let mut small = big;
        small.ext = [0.5, 0.5, 0.5];
        assert_eq!(v.pick(&[small], AREA, c[0] + reach, c[1], 0.0), None);
    }
}
