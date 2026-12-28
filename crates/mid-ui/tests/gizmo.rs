//! The orientation gizmo: where its balls go, and which one a tap is for.

use mid_ui::{AxisGizmo, GizmoAxis, Point};

const GIZMO: AxisGizmo<f32> = AxisGizmo {
    center: Point { x: 100.0, y: 100.0 },
    reach: 40.0,
    ball: 11.0,
};

/// Looking along -z: x to the right, y up.
const FRONT: ([f32; 3], [f32; 3], [f32; 3]) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]);
/// Looking down: x to the right, -z up.
const TOP: ([f32; 3], [f32; 3], [f32; 3]) = ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]);

fn at(view: ([f32; 3], [f32; 3], [f32; 3]), axis: GizmoAxis) -> (f32, f32, f32) {
    let balls = GIZMO.balls(view.0, view.1, view.2);
    let b = balls.iter().find(|b| b.axis == axis).unwrap();
    (b.center.x, b.center.y, b.depth)
}

#[test]
fn from_the_front_x_is_right_y_is_up_and_z_comes_out() {
    assert_eq!(at(FRONT, GizmoAxis::PosX), (140.0, 100.0, 0.0));
    assert_eq!(at(FRONT, GizmoAxis::PosY), (100.0, 60.0, 0.0));
    assert_eq!(at(FRONT, GizmoAxis::PosZ), (100.0, 100.0, -1.0));
    assert_eq!(at(FRONT, GizmoAxis::NegZ), (100.0, 100.0, 1.0));
}

#[test]
fn from_the_top_z_runs_down_the_screen() {
    assert_eq!(at(TOP, GizmoAxis::PosZ), (100.0, 140.0, 0.0));
    assert_eq!(at(TOP, GizmoAxis::PosY), (100.0, 100.0, -1.0));
}

#[test]
fn balls_come_farthest_first() {
    let balls = GIZMO.balls(FRONT.0, FRONT.1, FRONT.2);
    assert_eq!(balls[0].axis, GizmoAxis::NegZ);
    assert_eq!(balls[5].axis, GizmoAxis::PosZ);
    assert!(balls.windows(2).all(|w| w[0].depth >= w[1].depth));
    assert!(balls[5].facing() && !balls[0].facing());
}

#[test]
fn a_tap_takes_the_nearest_ball_and_the_front_one_of_two_in_one_place() {
    let balls = GIZMO.balls(FRONT.0, FRONT.1, FRONT.2);
    let hit = |x, y| GIZMO.hit(&balls, Point { x, y }, 4.0);
    assert_eq!(hit(100.0, 100.0), Some(GizmoAxis::PosZ));
    assert_eq!(hit(141.0, 99.0), Some(GizmoAxis::PosX));
    assert_eq!(hit(154.0, 100.0), Some(GizmoAxis::PosX), "within the slop");
    assert_eq!(hit(156.0, 100.0), None);
    assert_eq!(hit(120.0, 100.0), None, "between two balls");
}

#[test]
fn each_axis_and_its_opposite() {
    for a in GizmoAxis::ALL {
        assert_eq!(a.opposite().opposite(), a);
        assert_eq!(a.opposite().index(), a.index());
        assert_ne!(a.opposite().positive(), a.positive());
        let d: [f32; 3] = a.direction();
        assert_eq!(d.iter().map(|v| v.abs()).sum::<f32>(), 1.0);
        assert!(a.label().ends_with(['X', 'Y', 'Z']));
    }
}
