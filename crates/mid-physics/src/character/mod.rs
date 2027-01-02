// crates/mid-physics/src/character/mod.rs
// Added by Mid Engine (Apache-2.0): kinematic capsule character controller (Step 5, fix v3).
//! Deterministic, zero-allocation kinematic capsule character controller built
//! on [`PhysicsWorld`] and `mid-parry` linear shape casts.
//!
//! Uses `ShapeCastOptions::target_distance = skin_width` so contacts stop at the
//! skin margin without discarding tangential motion along `remaining`, resolves
//! exact geometric outward normals via [`parry_contact`] (avoiding inaccurate
//! raw GJK `ldir` normals at small TOIs >= `1e-4`), skips separating/tangent
//! grazing hits so already-contacted surfaces cannot mask real obstacles or
//! stall movement, and validates stair treads past the riser corner before
//! landing cleanly on top.

use mid_geom::AABB;
use mid_math::{Quat, Vec3};
use mid_parry::query::{ShapeCastHit, ShapeCastOptions};

use crate::collision::{parry_cast_shapes, parry_contact, Collider};
use crate::world::{BodyHandle, PhysicsWorld};

/// Maximum number of grazing/separating bodies skipped in a single sweep pass.
const MAX_IGNORED_GRAZING: usize = 16;

/// Relative dot-product threshold below which motion is considered approaching a surface.
const SEPARATING_DOT_EPS: f32 = -1.0e-5;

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

/// Resolved contact hit returned by [`KinematicCharacterController::sweep_non_separating`].
#[derive(Debug, Clone, Copy)]
struct ResolvedHit {
    toi: f32,
    normal: Vec3,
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
        let cos_max_slope = self
            .config
            .max_slope_angle
            .clamp(0.0, core::f32::consts::FRAC_PI_2)
            .cos();
        let skin = self.config.skin_width.max(1.0e-3);
        let capsule = Collider::capsule(self.config.radius, self.config.half_height);
        let max_slides = self.config.max_slides.max(1);
        let cast_opts = ShapeCastOptions {
            max_time_of_impact: 1.0,
            target_distance: skin,
            stop_at_penetration: false,
            compute_impact_geometry_on_penetration: true,
        };

        let mut pos = start_pos;
        let mut remaining = desired_translation;
        let mut grounded = false;
        let mut ground_normal = up;
        let mut sliding_down_slope = false;
        let mut hit_count: u32 = 0;
        let mut prev_plane: Option<Vec3> = None;

        for _ in 0..max_slides {
            let rem_sq = remaining.length_sq();
            if !remaining.is_finite() || rem_sq < 1.0e-10 {
                break;
            }
            let rem_len = rem_sq.sqrt();

            let Some(hit) = self.sweep_non_separating(
                world,
                &capsule,
                pos,
                remaining,
                rem_len,
                cast_opts,
                up,
                skin,
                exclude,
            ) else {
                pos += remaining;
                break;
            };

            let t = hit.toi;
            let n = hit.normal;
            let slope_dot = n.dot(up);

            hit_count = hit_count.saturating_add(1);
            let dist = t * rem_len;

            // Attempt autostep when walking into a vertical/steep obstacle or stair lip.
            let horiz = remaining - up * remaining.dot(up);
            if self.config.step_height > 0.0
                && slope_dot < cos_max_slope
                && slope_dot >= -0.1
                && horiz.length_sq() > 1.0e-6
            {
                let on_floor = grounded
                    || slope_dot > 0.0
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

            // `target_distance: skin` already stops the shape `skin` meters from the surface,
            // so advance by the full `t` without discarding tangential motion.
            pos += remaining * t;
            let rem_after = remaining * (1.0 - t);

            if slope_dot >= cos_max_slope {
                grounded = true;
                ground_normal = n;
            } else if slope_dot > 0.01 {
                sliding_down_slope = true;
            }

            let vn = rem_after.dot(n);
            let mut slid = if vn < 0.0 {
                rem_after - n * vn
            } else {
                rem_after
            };

            // On non-orthogonal two-plane creases, slide along their intersection edge
            // so the capsule does not bounce between the two planes.
            if let Some(prev_n) = prev_plane {
                if slid.dot(prev_n) < -1.0e-6 {
                    let crease = prev_n.cross(n).normalize_or(Vec3::ZERO);
                    slid = crease * rem_after.dot(crease);
                }
            }
            remaining = slid;
            prev_plane = Some(n);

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
            let max_snap = self.config.snap_to_ground;
            if let Some(hit) = self.sweep_non_separating(
                world,
                &capsule,
                pos,
                -up * max_snap,
                max_snap,
                cast_opts,
                up,
                skin,
                exclude,
            ) {
                if hit.normal.dot(up) >= cos_max_slope {
                    pos -= up * (hit.toi * max_snap);
                    grounded = true;
                    ground_normal = hit.normal;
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

    /// Resolves an exact outward surface normal for `hit_body` at `query_pos` via
    /// [`parry_contact`]. Falls back to `-raw_hit.normal1` only if contact fails.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn resolve_surface_normal(
        world: &PhysicsWorld,
        capsule: &Collider,
        query_pos: Vec3,
        hit_body: BodyHandle,
        raw_hit: &ShapeCastHit,
        up: Vec3,
        skin: f32,
    ) -> Vec3 {
        if let (Some(body), Some(col)) = (world.get_body(hit_body), world.get_collider(hit_body)) {
            let prediction = 1.0_f32.max(skin * 8.0 + 0.5);
            if let Some(contact) = parry_contact(
                capsule,
                query_pos,
                Quat::IDENTITY,
                col,
                body.position,
                body.rotation,
                prediction,
            ) {
                // `contact.normal1` points outward from capsule toward obstacle.
                return (-contact.normal1).normalize_or(up);
            }
        }
        (-raw_hit.normal1).normalize_or(up)
    }

    /// Sweeps `capsule` along `vel` and returns the earliest hit whose exact geometric
    /// surface normal genuinely opposes `vel`, ignoring spurious small-TOI grazing hits
    /// produced by GJK `ldir` when moving tangent to or away from an already-touched surface.
    #[allow(clippy::too_many_arguments)]
    fn sweep_non_separating(
        &self,
        world: &PhysicsWorld,
        capsule: &Collider,
        pos: Vec3,
        vel: Vec3,
        vel_len: f32,
        opts: ShapeCastOptions,
        up: Vec3,
        skin: f32,
        exclude: Option<BodyHandle>,
    ) -> Option<ResolvedHit> {
        let sep_threshold = SEPARATING_DOT_EPS * vel_len;
        let bodies = world.bodies();
        let colliders = world.colliders();
        let skin_pad = skin.max(0.0) + 1.0e-3;
        let touch_tol = skin + 1.0e-4;

        let start = capsule.world_aabb(pos, Quat::IDENTITY);
        let start_padded = AABB::new(
            start.min - Vec3::new(skin_pad, skin_pad, skin_pad),
            start.max + Vec3::new(skin_pad, skin_pad, skin_pad),
        );

        // 1. Exact start-contact check: when the capsule is already within `skin` of a
        //    surface and moving into it, report `toi = 0.0` directly from `parry_contact`.
        //    This bypasses `gjk::minkowski_ray_cast`, which can return a false miss or
        //    noisy `ldir` near `target_distance` on large boxes (where `_eps_rel * max_bound`
        //    reaches centimeters).
        let mut best_start: Option<(f32, Vec3)> = None;
        for i in 0..bodies.len() {
            let Some(handle) = world.handle_for_index(i as u32) else {
                continue;
            };
            if exclude == Some(handle) {
                continue;
            }
            let col = &colliders[i];
            if col.is_sensor {
                continue;
            }
            let body = &bodies[i];
            if !col
                .world_aabb(body.position, body.rotation)
                .intersects_aabb(&start_padded)
            {
                continue;
            }
            if let Some(contact) = parry_contact(
                capsule,
                pos,
                Quat::IDENTITY,
                col,
                body.position,
                body.rotation,
                touch_tol,
            ) {
                if contact.dist <= touch_tol {
                    let n = (-contact.normal1).normalize_or(up);
                    if vel.dot(n) < sep_threshold {
                        let replace = match best_start {
                            None => true,
                            Some((best_d, _)) => contact.dist < best_d,
                        };
                        if replace {
                            best_start = Some((contact.dist, n));
                        }
                    }
                }
            }
        }
        if let Some((_dist, n)) = best_start {
            return Some(ResolvedHit { toi: 0.0, normal: n });
        }

        // 2. Fast path: single world sweep covers non-grazing mid-step hits.
        let end_min = start.min + vel;
        let end_max = start.max + vel;
        let end_padded = AABB::new(
            end_min - Vec3::new(skin_pad, skin_pad, skin_pad),
            end_max + Vec3::new(skin_pad, skin_pad, skin_pad),
        );
        let swept = AABB::new(
            Vec3::new(
                start.min.x.min(end_min.x) - skin_pad,
                start.min.y.min(end_min.y) - skin_pad,
                start.min.z.min(end_min.z) - skin_pad,
            ),
            Vec3::new(
                start.max.x.max(end_max.x) + skin_pad,
                start.max.y.max(end_max.y) + skin_pad,
                start.max.z.max(end_max.z) + skin_pad,
            ),
        );

        if let Some((first_body, first_hit)) =
            world.shape_cast_filtered(capsule, pos, Quat::IDENTITY, vel, opts, exclude, true)
        {
            let first_t = first_hit.time_of_impact.clamp(0.0, 1.0);
            let first_n = Self::resolve_surface_normal(
                world,
                capsule,
                pos + vel * first_t,
                first_body,
                &first_hit,
                up,
                skin,
            );
            if vel.dot(first_n) < sep_threshold {
                return Some(ResolvedHit {
                    toi: first_t,
                    normal: first_n,
                });
            }
            let mut ignored: [Option<BodyHandle>; MAX_IGNORED_GRAZING] =
                [None; MAX_IGNORED_GRAZING];
            ignored[0] = Some(first_body);
            let mut ignored_len = 1usize;

            // Fallback: the earliest raw hit was tangent or separating (common at floor/wall
            // corners when `target_distance == skin`). Skip it and find the earliest real hit.
            while ignored_len <= MAX_IGNORED_GRAZING {
                let mut best_toi = opts.max_time_of_impact;
                let mut best: Option<(BodyHandle, ShapeCastHit)> = None;

                for i in 0..bodies.len() {
                    let Some(handle) = world.handle_for_index(i as u32) else {
                        continue;
                    };
                    if exclude == Some(handle) {
                        continue;
                    }
                    let col = &colliders[i];
                    if col.is_sensor {
                        continue;
                    }
                    let mut skip = false;
                    for item in &ignored[..ignored_len] {
                        if *item == Some(handle) {
                            skip = true;
                            break;
                        }
                    }
                    if skip {
                        continue;
                    }
                    let body = &bodies[i];
                    if !col
                        .world_aabb(body.position, body.rotation)
                        .intersects_aabb(&swept)
                    {
                        continue;
                    }
                    let local_opts = ShapeCastOptions {
                        max_time_of_impact: best_toi,
                        ..opts
                    };
                    if let Some(hit) = parry_cast_shapes(
                        capsule,
                        pos,
                        Quat::IDENTITY,
                        vel,
                        col,
                        body.position,
                        body.rotation,
                        Vec3::ZERO,
                        local_opts,
                    ) {
                        if hit.time_of_impact < best_toi || best.is_none() {
                            best_toi = hit.time_of_impact;
                            best = Some((handle, hit));
                        }
                    }
                }

                let Some((body_handle, hit)) = best else {
                    break;
                };
                let t = hit.time_of_impact.clamp(0.0, 1.0);
                let n = Self::resolve_surface_normal(
                    world,
                    capsule,
                    pos + vel * t,
                    body_handle,
                    &hit,
                    up,
                    skin,
                );
                if vel.dot(n) < sep_threshold {
                    return Some(ResolvedHit { toi: t, normal: n });
                }
                if ignored_len == MAX_IGNORED_GRAZING {
                    break;
                }
                ignored[ignored_len] = Some(body_handle);
                ignored_len += 1;
            }
        }

        // 3. Endpoint safety check: guard against a false `None` from GJK ray-casting when
        //    moving onto a large box surface within `skin`.
        let end_pos = pos + vel;
        let mut best_end: Option<ResolvedHit> = None;
        let est_pred = 1.0_f32.max(vel_len + skin * 8.0 + 0.5);
        for i in 0..bodies.len() {
            let Some(handle) = world.handle_for_index(i as u32) else {
                continue;
            };
            if exclude == Some(handle) {
                continue;
            }
            let col = &colliders[i];
            if col.is_sensor {
                continue;
            }
            let body = &bodies[i];
            if !col
                .world_aabb(body.position, body.rotation)
                .intersects_aabb(&end_padded)
            {
                continue;
            }
            if let Some(end_contact) = parry_contact(
                capsule,
                end_pos,
                Quat::IDENTITY,
                col,
                body.position,
                body.rotation,
                skin_pad,
            ) {
                if end_contact.dist < skin - 1.0e-4 {
                    let n = (-end_contact.normal1).normalize_or(up);
                    if vel.dot(n) < sep_threshold {
                        let toi = if let Some(start_contact) = parry_contact(
                            capsule,
                            pos,
                            Quat::IDENTITY,
                            col,
                            body.position,
                            body.rotation,
                            est_pred,
                        ) {
                            let denom = start_contact.dist - end_contact.dist;
                            if start_contact.dist <= skin {
                                0.0
                            } else if denom > 1.0e-6 {
                                ((start_contact.dist - skin) / denom).clamp(0.0, 1.0)
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        };
                        let replace = match best_end {
                            None => true,
                            Some(prev) => toi < prev.toi,
                        };
                        if replace {
                            best_end = Some(ResolvedHit { toi, normal: n });
                        }
                    }
                }
            }
        }
        best_end
    }

    #[allow(clippy::too_many_arguments)]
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
        let probe_len = self.config.snap_to_ground.max(skin * 3.0);
        let opts = ShapeCastOptions {
            max_time_of_impact: 1.0,
            target_distance: skin,
            stop_at_penetration: false,
            compute_impact_geometry_on_penetration: true,
        };
        let hit = self.sweep_non_separating(
            world,
            capsule,
            pos,
            -up * probe_len,
            probe_len,
            opts,
            up,
            skin,
            exclude,
        )?;
        if hit.normal.dot(up) >= cos_max_slope {
            Some(hit.normal)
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
            target_distance: skin,
            stop_at_penetration: false,
            compute_impact_geometry_on_penetration: true,
        };

        // 1. Cast upward by `step_height`.
        let up_gain = if let Some(hit) = self.sweep_non_separating(
            world,
            capsule,
            pos,
            up * step_h,
            step_h,
            opts,
            up,
            skin,
            exclude,
        ) {
            hit.toi * step_h
        } else {
            step_h
        };
        if up_gain < skin {
            return None;
        }
        let up_pos = pos + up * up_gain;

        // 2. Advance horizontally at the elevated height.
        let horiz_len = horiz.length_sq().sqrt();
        let horiz_dir = horiz * (1.0 / horiz_len);
        let fwd_dist = if let Some(hit) = self.sweep_non_separating(
            world,
            capsule,
            up_pos,
            horiz,
            horiz_len,
            opts,
            up,
            skin,
            exclude,
        ) {
            hit.toi * horiz_len
        } else {
            horiz_len
        };
        if fwd_dist <= blocked_dist + 1.0e-4 {
            return None;
        }
        let fwd_pos = up_pos + horiz_dir * fwd_dist;

        // 3. Probe further onto the step tread to confirm a walkable flat surface
        //    (avoids rejecting the step when the capsule bottom overhangs the sharp lip).
        let probe_len = (self.config.radius * 0.75).max(horiz_len);
        let probe_dist = if let Some(hit) = self.sweep_non_separating(
            world,
            capsule,
            up_pos,
            horiz_dir * probe_len,
            probe_len,
            opts,
            up,
            skin,
            exclude,
        ) {
            hit.toi * probe_len
        } else {
            probe_len
        };
        let probe_pos = up_pos + horiz_dir * probe_dist;

        let down_len = up_gain + skin * 2.0;
        let tread_hit = self.sweep_non_separating(
            world,
            capsule,
            probe_pos,
            -up * down_len,
            down_len,
            opts,
            up,
            skin,
            exclude,
        )?;
        let tread_n = tread_hit.normal;
        if tread_n.dot(up) < cos_max_slope {
            return None;
        }
        let tread_rise = ((probe_pos - up * (tread_hit.toi * down_len)) - pos).dot(up);
        if tread_rise < -skin || tread_rise > step_h + skin {
            return None;
        }

        // 4. Land cleanly at the actual horizontal position `fwd_pos`.
        let land_hit = self.sweep_non_separating(
            world,
            capsule,
            fwd_pos,
            -up * down_len,
            down_len,
            opts,
            up,
            skin,
            exclude,
        )?;
        let land_pos = fwd_pos - up * (land_hit.toi * down_len);
        let rise = (land_pos - pos).dot(up);
        if rise < -skin || rise > step_h + skin {
            return None;
        }
        Some((land_pos, tread_n))
    }
}
