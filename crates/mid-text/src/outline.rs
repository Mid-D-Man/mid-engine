// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "outline.rs"
// ============================================================================
//! Where an outline goes: a sink that receives the path of a glyph one command at a time.

/// Receives an outline. Coordinates are in the units the caller asked for; quadratic curves are the only curves a TrueType glyph has.
pub trait OutlineSink {
    /// Starts a contour at a point.
    fn move_to(&mut self, x: f32, y: f32);
    /// A straight line to a point.
    fn line_to(&mut self, x: f32, y: f32);
    /// A quadratic curve to `(x, y)` with the control point `(cx, cy)`.
    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32);
    /// Ends the contour. It draws the straight line back to the contour's start point when the last point is not already there, so a
    /// contour whose last point is its first has no closing line of its own.
    fn close(&mut self);
}

/// One recorded path command.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PathCmd {
    /// `move_to(x, y)`.
    Move(f32, f32),
    /// `line_to(x, y)`.
    Line(f32, f32),
    /// `quad_to(cx, cy, x, y)`.
    Quad(f32, f32, f32, f32),
    /// `close()`.
    Close,
}

impl OutlineSink for Vec<PathCmd> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.push(PathCmd::Move(x, y));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.push(PathCmd::Line(x, y));
    }
    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        self.push(PathCmd::Quad(cx, cy, x, y));
    }
    fn close(&mut self) {
        self.push(PathCmd::Close);
    }
}

/// Wraps a sink and maps every point `(x, y)` to `(x * sx + dx, y * sy + dy)`: font units to pixels, with `sy` negative to turn the font's
/// upward y axis into the screen's downward one, and `(dx, dy)` the pen position.
pub struct Scaled<'a, S: OutlineSink + ?Sized> {
    sink: &'a mut S,
    sx: f32,
    sy: f32,
    dx: f32,
    dy: f32,
}

impl<'a, S: OutlineSink + ?Sized> Scaled<'a, S> {
    /// A mapping of `sink`'s input by the given scales and shift.
    pub fn new(sink: &'a mut S, sx: f32, sy: f32, dx: f32, dy: f32) -> Self {
        Self { sink, sx, sy, dx, dy }
    }
}

impl<S: OutlineSink + ?Sized> OutlineSink for Scaled<'_, S> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.sink.move_to(x * self.sx + self.dx, y * self.sy + self.dy);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.sink.line_to(x * self.sx + self.dx, y * self.sy + self.dy);
    }
    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        self.sink.quad_to(cx * self.sx + self.dx, cy * self.sy + self.dy, x * self.sx + self.dx, y * self.sy + self.dy);
    }
    fn close(&mut self) {
        self.sink.close();
    }
}
