// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui.md, section "gizmo.rs"
// ============================================================================
//! The orientation gizmo: a ball for each end of the three world axes, laid
//! out as the camera sees them, so that it shows which way the view faces and
//! a tap on a ball asks to look from that end.

use crate::geom::Point;
use crate::real::Real;

/// One end of one world axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// The positive end of x.
    PosX,
    /// The negative end of x.
    NegX,
    /// The positive end of y.
    PosY,
    /// The negative end of y.
    NegY,
    /// The positive end of z.
    PosZ,
    /// The negative end of z.
    NegZ,
}

impl Axis {
    /// All six.
    pub const ALL: [Axis; 6] = [
        Axis::PosX,
        Axis::NegX,
        Axis::PosY,
        Axis::NegY,
        Axis::PosZ,
        Axis::NegZ,
    ];

    /// Which axis it is an end of: 0 for x, 1 for y, 2 for z.
    pub fn index(self) -> usize {
        match self {
            Axis::PosX | Axis::NegX => 0,
            Axis::PosY | Axis::NegY => 1,
            Axis::PosZ | Axis::NegZ => 2,
        }
    }

    /// Whether it is the positive end.
    pub fn positive(self) -> bool {
        matches!(self, Axis::PosX | Axis::PosY | Axis::PosZ)
    }

    /// The other end of the same axis.
    pub fn opposite(self) -> Axis {
        match self {
            Axis::PosX => Axis::NegX,
            Axis::NegX => Axis::PosX,
            Axis::PosY => Axis::NegY,
            Axis::NegY => Axis::PosY,
            Axis::PosZ => Axis::NegZ,
            Axis::NegZ => Axis::PosZ,
        }
    }

    /// What is written on its ball.
    pub fn label(self) -> &'static str {
        match self {
            Axis::PosX => "X",
            Axis::NegX => "-X",
            Axis::PosY => "Y",
            Axis::NegY => "-Y",
            Axis::PosZ => "Z",
            Axis::NegZ => "-Z",
        }
    }

    /// The unit vector towards it.
    pub fn direction<R: Real>(self) -> [R; 3] {
        let mut out = [R::ZERO; 3];
        out[self.index()] = if self.positive() {
            R::ONE
        } else {
            R::ZERO - R::ONE
        };
        out
    }
}

/// Where one ball of the gizmo is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ball<R: Real> {
    /// The end it stands for.
    pub axis: Axis,
    /// Its centre on the screen.
    pub center: Point<R>,
    /// How far behind the middle of the gizmo it is: positive is away from the
    /// viewer, negative towards.
    pub depth: R,
}

impl<R: Real> Ball<R> {
    /// Whether it is on the viewer's side of the middle.
    pub fn facing(&self) -> bool {
        self.depth < R::ZERO
    }
}

/// The gizmo's place and size on the screen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisGizmo<R: Real> {
    /// Its middle.
    pub center: Point<R>,
    /// From the middle to the centre of a ball seen side on.
    pub reach: R,
    /// The radius of a ball.
    pub ball: R,
}

impl<R: Real> AxisGizmo<R> {
    /// The six balls for a camera whose screen right, screen up and viewing
    /// direction are these unit vectors of the world. They come farthest
    /// first, which is the order to paint them in.
    pub fn balls(&self, right: [R; 3], up: [R; 3], forward: [R; 3]) -> [Ball<R>; 6] {
        let dot = |a: [R; 3], b: [R; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let mut out = Axis::ALL.map(|axis| {
            let d = axis.direction::<R>();
            Ball {
                axis,
                center: Point::new(
                    self.center.x + dot(d, right) * self.reach,
                    self.center.y - dot(d, up) * self.reach,
                ),
                depth: dot(d, forward),
            }
        });
        // Six of them: an insertion sort, which keeps equals in order.
        for i in 1..out.len() {
            let mut j = i;
            while j > 0 && out[j - 1].depth < out[j].depth {
                out.swap(j - 1, j);
                j -= 1;
            }
        }
        out
    }

    /// The ball a tap at `at` is for: of those within a ball and `slop` of it,
    /// the one whose centre is nearest, and the one in front when two centres
    /// are in the same place.
    pub fn hit(&self, balls: &[Ball<R>], at: Point<R>, slop: R) -> Option<Axis> {
        let reach = self.ball + slop;
        let mut best: Option<(Axis, R)> = None;
        // Farthest first, so that a later one of equal distance is in front.
        for b in balls {
            let (dx, dy) = (b.center.x - at.x, b.center.y - at.y);
            let d = dx * dx + dy * dy;
            if d <= reach * reach && best.is_none_or(|(_, nearest)| d <= nearest) {
                best = Some((b.axis, d));
            }
        }
        best.map(|(axis, _)| axis)
    }
}
