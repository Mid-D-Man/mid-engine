// crates/mid-physics/src/character/mod.rs
// Added by Mid Engine (Apache-2.0): kinematic capsule character controller (Step 5).
//! Deterministic, zero-allocation kinematic capsule character controller built
//! on [`PhysicsWorld`] and `mid-parry` linear shape casts.
//!
//! Supports move-and-slide wall collision, slope classification (walkable vs
//! too steep), stair autostep, ground snapping, and self/sensor exclusion.

use mid_math::{Quat, Vec3};
use mid_parry::query::ShapeCastOptions;

use crate::collision::Collider;
use crate::world::{BodyHandle, PhysicsWorld};

/// Tuning parameters for [`KinematicCharacterController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CharacterConfig {
    /// Capsule radius (meters).
    pub radius: f32,
    /// Half-length of the capsule's vertical cylindrical spine (meters).
    /// Total height is `2.0 * (half_height + radius)`.
    pub half_height: f32,
    /// Unit world-up direction used for slope checks, autostep, and ground snap.
    pub up: Vec3,
    /// Separation margin kept between the capsule and contacted surfaces (meters).
    pub skin_width: f32,
    /// Maximum walkable slope angle from `up` (radians). Default is 45°.
    pub max_slope_angle: f32,
    /// Maximum stair/ledge height for automatic step-up (`0.0` disables autostep).
    pub step_height: f32,
    /// Maximum number of cast-and-slide iterations per call.
    pub max_slides: u32,
    /// Maximum downward distance to snap onto walkable ground (`0.0` disables snap).
    pub snap_to_ground: f32,
}

impl Default for CharacterConfig {
    fn default() -> Self {
        Self {
            radius: 0.4,
            half_height: 0.5,
            up: Vec3::Y,
            skin_width: 0.02,
            max_slope_angle: 45.0_f32.to_radians(),
            step_height: 0.35,
            max_slides: 4,
            snap_to_ground: 0.2,
        }
    }
}

/// Output of a single [`KinematicCharacterController::move_character`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CharacterMoveResult {
    /// Effective world-space translation applied (`position - start_pos`).
    pub translation: Vec3,
    /// Final world-space center position of the capsule.
    pub position: Vec3,
    /// `true` when standing on or snapped to a walkable surface.
    pub grounded: bool,
    /// Outward surface normal of the supporting ground (defaults to `up` if airborne).
    pub ground_normal: Vec3,
    /// `true` when contacting a slope steeper than `max_slope_angle`.
    pub sliding_down_slope: bool,
    /// Number of obstacle contacts encountered during move-and-slide.
    pub hit_count: u32,
}

/// Stateless kinematic capsule character controller.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct KinematicCharacterController {
    pub config: CharacterConfig,
}

impl KinematicCharacterController {
    /// Creates a new controller with the provided configuration.
    pub fn new(config: CharacterConfig) -> Self {
        Self { config }
    }

    /// Moves the capsule from `start_pos` by `desired_translation` through `world`,
    /// ignoring sensors and the optional `exclude` body handle.
    pub fn move_character(
        &self,
        world: &PhysicsWorld,
        start_pos: Vec3,
        desired_translation: Vec3,
        exclude: Option<BodyHandle>,
    ) -> CharacterMoveResult {
        let up = self.config.up.normalize_or(Vec3::Y);
        let cos_max_slope = self.config.max_slope_angle.clamp(0.0, core::f32::consts::FRAC_PI_2).cos();
        let skin = self.config.skin_width.max(1.0e-3);
        let capsule = Collider::capsule(self.config.radius, self.config.half_height);
        let max_slides = self.config.max_slides.max(1);

        let mut pos = start_pos;
        let mut remaining = desired_translation;
        let mut grounded = false;
        let mut ground_normal = up;
        let mut sliding_down_slope = false;
        let mut hit_count: u32 = 0;

        for _ in 0..max_slides {
            let rem_sq = remaining.length_sq();
            if !remaining.is_finite() || rem_sq < 1.0e-10 {
                break;
            }
            let rem_len = rem_sq.sqrt();

            let opts = ShapeCastOptions {
                max_time_of_impact: 1.0,
                target_distance: 0.0,
                stop_at_penetration: false,
                compute_impact_geometry_on_penetration: true,
            };

            let Some((_hit_body, hit)) = world.shape_cast_filtered(
                &capsule,
                pos,
                Quat::IDENTITY,
                remaining,
                opts,
                exclude,
                true,
            ) else {
                pos += remaining;
                break;
            };

            let t = hit.time_of_impact.clamp(0.0, 1.0);
            // `hit.normal1` points outward from capsule toward obstacle; negate for surface normal.
            let n = (-hit.normal1).normalize_or(up);
            let slope_dot = n.dot(up);

            // Guard against already-touching separating contacts at t == 0.
            if t == 0.0 && remaining.dot(n) >= 0.0 {
                pos += remaining;
                break;
            }

            hit_count = hit_count.saturating_add(1);
            let dist = t * rem_len;
            let safe_dist = (dist - skin).max(0.0);
            let safe_t = safe_dist / rem_len;

            // Attempt autostep when walking into a vertical/steep obstacle while grounded.
            let horiz = remaining - up * remaining.dot(up);
            if self.config.step_height > 0.0
                && slope_dot < cos_max_slope
                && slope_dot >= -0.1
                && horiz.length_sq() > 1.0e-6
            {
                let on_floor = grounded
                    || self
                        .probe_ground(world, pos, up, skin, cos_max_slope, &capsule, exclude)
                        .is_some();
                if on_floor {
                    if let Some((land_pos, step_n)) = self.try_step_up(
                        world,
                        pos,
                        horiz,
                        dist,
                        up,
                        skin,
                        cos_max_slope,
                        &capsule,
                        exclude,
                    ) {
                        pos = land_pos;
                        grounded = true;
                        ground_normal = step_n;
                        break;
                    }
                }
            }

            pos += remaining * safe_t;
            let rem_after = remaining * (1.0 - t);

            if slope_dot >= cos_max_slope {
                grounded = true;
                ground_normal = n;
            } else if slope_dot > 0.01 {
                sliding_down_slope = true;
            }

            let vn = rem_after.dot(n);
            remaining = if vn < 0.0 {
                rem_after - n * vn
            } else {
                rem_after
            };

            // Prevent climbing up slopes steeper than `max_slope_angle`, while preserving strafe.
            if slope_dot > 0.01 && slope_dot < cos_max_slope {
                let n_horiz = (n - up * slope_dot).normalize_or(Vec3::ZERO);
                let into = remaining.dot(n_horiz);
                if into < 0.0 {
                    remaining -= n_horiz * into;
                }
                let climb = remaining.dot(up);
                if climb > 0.0 {
                    remaining -= up * climb;
                }
            }
        }

        // Ground snap: keep the capsule attached when walking down gentle slopes or small drops.
        if !grounded && self.config.snap_to_ground > 0.0 && desired_translation.dot(up) <= 0.01 {
            let max_snap = self.config.snap_to_ground + skin;
            let down = -up * max_snap;
            let opts = ShapeCastOptions {
                max_time_of_impact: 1.0,
                target_distance: 0.0,
                stop_at_penetration: false,
                compute_impact_geometry_on_penetration: true,
            };
            if let Some((_h, hit)) = world.shape_cast_filtered(
                &capsule,
                pos,
                Quat::IDENTITY,
                down,
                opts,
                exclude,
                true,
            ) {
                let n = (-hit.normal1).normalize_or(up);
                if n.dot(up) >= cos_max_slope {
                    let snap_dist = (hit.time_of_impact * max_snap - skin).max(0.0);
                    pos -= up * snap_dist;
                    grounded = true;
                    ground_normal = n;
                }
            }
        }

        CharacterMoveResult {
            translation: pos - start_pos,
            position: pos,
            grounded,
            ground_normal,
            sliding_down_slope,
            hit_count,
        }
    }

    fn probe_ground(
        &self,
        world: &PhysicsWorld,
        pos: Vec3,
        up: Vec3,
        skin: f32,
        cos_max_slope: f32,
        capsule: &Collider,
        exclude: Option<BodyHandle>,
    ) -> Option<Vec3> {
        let probe_len = self.config.snap_to_ground.max(skin * 3.0) + skin;
        let opts = ShapeCastOptions {
            max_time_of_impact: 1.0,
            target_distance: 0.0,
            stop_at_penetration: false,
            compute_impact_geometry_on_penetration: true,
        };
        let (_h, hit) = world.shape_cast_filtered(
            capsule,
            pos,
            Quat::IDENTITY,
            -up * probe_len,
            opts,
            exclude,
            true,
        )?;
        let n = (-hit.normal1).normalize_or(up);
        if n.dot(up) >= cos_max_slope {
            Some(n)
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_step_up(
        &self,
        world: &PhysicsWorld,
        pos: Vec3,
        horiz: Vec3,
        blocked_dist: f32,
        up: Vec3,
        skin: f32,
        cos_max_slope: f32,
        capsule: &Collider,
        exclude: Option<BodyHandle>,
    ) -> Option<(Vec3, Vec3)> {
        let step_h = self.config.step_height;
        let opts = ShapeCastOptions {
            max_time_of_impact: 1.0,
            target_distance: 0.0,
            stop_at_penetration: false,
            compute_impact_geometry_on_penetration: true,
        };

        // 1. Cast upward by `step_height`.
        let up_gain = if let Some((_h, hit)) = world.shape_cast_filtered(
            capsule,
            pos,
            Quat::IDENTITY,
            up * step_h,
            opts,
            exclude,
            true,
        ) {
            (hit.time_of_impact * step_h - skin).max(0.0)
        } else {
            step_h
        };
        if up_gain < skin * 2.0 {
            return None;
        }
        let up_pos = pos + up * up_gain;

        // 2. Cast horizontally at the elevated height.
        let horiz_len = horiz.length_sq().sqrt();
        let fwd_dist = if let Some((_h, hit)) = world.shape_cast_filtered(
            capsule,
            up_pos,
            Quat::IDENTITY,
            horiz,
            opts,
            exclude,
            true,
        ) {
            (hit.time_of_impact * horiz_len - skin).max(0.0)
        } else {
            horiz_len
        };
        if fwd_dist <= blocked_dist + 1.0e-3 {
            return None;
        }
        let fwd_pos = up_pos + horiz * (fwd_dist / horiz_len);

        // 3. Cast downward to land cleanly on a walkable step tread.
        let down_len = up_gain + skin * 2.0;
        let (_h, down_hit) = world.shape_cast_filtered(
            capsule,
            fwd_pos,
            Quat::IDENTITY,
            -up * down_len,
            opts,
            exclude,
            true,
        )?;
        let step_n = (-down_hit.normal1).normalize_or(up);
        if step_n.dot(up) < cos_max_slope {
            return None;
        }
        let drop_dist = (down_hit.time_of_impact * down_len - skin).max(0.0);
        let land_pos = fwd_pos - up * drop_dist;
        let rise = (land_pos - pos).dot(up);
        if rise < -skin || rise > step_h + skin {
            return None;
        }
        Some((land_pos, step_n))
    }
}
