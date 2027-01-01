// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "body/rigid_body.rs"
// ============================================================================
// crates/mid-physics/src/body/rigid_body.rs
//! Compact rigid body state and semi-implicit (symplectic) Euler integration
//! for both linear and angular motion.

use mid_math::{Quat, Vec3};

/// Seconds below sleep thresholds before a dynamic body goes to sleep.
pub const SLEEP_TIME_THRESHOLD: f32 = 0.5;

/// Linear speed squared threshold for sleeping (`(0.05 m/s)^2`).
pub const SLEEP_LINEAR_SPEED_SQ: f32 = 0.05 * 0.05;

/// Angular speed squared threshold for sleeping (`(0.05 rad/s)^2`).
pub const SLEEP_ANGULAR_SPEED_SQ: f32 = 0.05 * 0.05;

/// Material properties stored alongside or indexed by a body.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct PhysicsMaterial {
    /// Coulomb friction coefficient (`0.0` = ice, `0.5` = wood/stone).
    pub friction: f32,
    /// Bounciness (`0.0` = inelastic, `1.0` = elastic).
    pub restitution: f32,
}

impl Default for PhysicsMaterial {
    fn default() -> Self {
        Self {
            friction: 0.45,
            restitution: 0.15,
        }
    }
}

/// A single rigid body: position, orientation, linear/angular velocity, mass,
/// local-space inverse inertia diagonal, and deterministic sleep state.
///
/// `inv_mass == 0.0` marks a static/infinite-mass body (exact sentinel matching
/// Box2D, Bullet, Rapier, and Jolt).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct RigidBody {
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub mass: f32,
    pub inv_mass: f32,
    /// Local-space diagonal inverse inertia tensor (`Vec3::ZERO` for static bodies
    /// or rotation-locked axes).
    pub inv_inertia_local: Vec3,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub sleep_timer: f32,
    pub sleeping: bool,
    /// Enables opt-in swept-shape continuous collision detection (CCD) for fast bodies.
    pub ccd_enabled: bool,
    pub material: PhysicsMaterial,
}

impl RigidBody {
    /// Creates a dynamic body with finite mass and unit-sphere default inertia.
    /// Call [`RigidBody::set_box_inertia`] or [`RigidBody::set_sphere_inertia`]
    /// to match the attached collider shape.
    pub fn new_dynamic(position: Vec3, mass: f32) -> Self {
        assert!(
            mass > 0.0 && mass.is_finite(),
            "RigidBody::new_dynamic requires positive finite mass — use new_static for infinite mass"
        );
        let inv_mass = 1.0 / mass;
        let inv_i = 2.5 * inv_mass; // unit sphere approximation until collider sets exact inertia
        Self {
            position,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            mass,
            inv_mass,
            inv_inertia_local: Vec3::splat(inv_i),
            linear_damping: 0.05,
            angular_damping: 0.08,
            gravity_scale: 1.0,
            sleep_timer: 0.0,
            sleeping: false,
            ccd_enabled: false,
            material: PhysicsMaterial::default(),
        }
    }

    /// Creates an immovable static body (`inv_mass == 0.0`).
    pub fn new_static(position: Vec3) -> Self {
        Self {
            position,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            mass: f32::INFINITY,
            inv_mass: 0.0,
            inv_inertia_local: Vec3::ZERO,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_scale: 0.0,
            sleep_timer: 0.0,
            sleeping: true,
            ccd_enabled: false,
            material: PhysicsMaterial::default(),
        }
    }

    #[inline]
    pub fn is_static(&self) -> bool {
        self.inv_mass == 0.0
    }

    #[inline]
    pub fn wake(&mut self) {
        if !self.is_static() {
            self.sleeping = false;
            self.sleep_timer = 0.0;
        }
    }

    /// Sets local inverse inertia for a solid sphere of `radius`.
    pub fn set_sphere_inertia(&mut self, radius: f32) {
        if self.is_static() || radius <= 0.0 {
            self.inv_inertia_local = Vec3::ZERO;
            return;
        }
        let i = 0.4 * self.mass * radius * radius;
        self.inv_inertia_local = Vec3::splat(if i > 1e-6 { 1.0 / i } else { 0.0 });
    }

    /// Sets local inverse inertia for a solid box with `half_extents`.
    pub fn set_box_inertia(&mut self, half_extents: Vec3) {
        if self.is_static() {
            self.inv_inertia_local = Vec3::ZERO;
            return;
        }
        let sx = half_extents.x * 2.0;
        let sy = half_extents.y * 2.0;
        let sz = half_extents.z * 2.0;
        let k = self.mass / 12.0;
        let ix = k * (sy * sy + sz * sz);
        let iy = k * (sx * sx + sz * sz);
        let iz = k * (sx * sx + sy * sy);
        self.inv_inertia_local = Vec3::new(
            if ix > 1e-6 { 1.0 / ix } else { 0.0 },
            if iy > 1e-6 { 1.0 / iy } else { 0.0 },
            if iz > 1e-6 { 1.0 / iz } else { 0.0 },
        );
    }

    /// Sets local inverse inertia for a vertical capsule (axis along local Y).
    pub fn set_capsule_inertia(&mut self, radius: f32, half_height: f32) {
        let total_half = half_height + radius;
        self.set_box_inertia(Vec3::new(radius, total_half, radius));
    }

    /// Applies world-space inverse inertia tensor `R * diag(inv_I_local) * R^T` to vector `v`.
    #[inline]
    pub fn mul_inv_inertia_world(&self, v: Vec3) -> Vec3 {
        if self.is_static() {
            return Vec3::ZERO;
        }
        let local = self.rotation.conjugate().rotate(v);
        let scaled = local * self.inv_inertia_local;
        self.rotation.rotate(scaled)
    }

    /// Velocity of a body-attached point specified as world offset `r = point - position`.
    #[inline]
    pub fn velocity_at_offset(&self, r: Vec3) -> Vec3 {
        self.linear_velocity + self.angular_velocity.cross(r)
    }

    /// Applies an instantaneous linear + angular impulse at offset `r` from center of mass.
    #[inline]
    pub fn apply_impulse(&mut self, impulse: Vec3, r: Vec3) {
        if self.is_static() {
            return;
        }
        self.wake();
        self.linear_velocity += impulse * self.inv_mass;
        self.angular_velocity += self.mul_inv_inertia_world(r.cross(impulse));
    }

    /// Integrates velocity only (called before constraint solving in TGS/PGS).
    #[inline]
    pub fn integrate_velocity(&mut self, gravity: Vec3, dt: f32) {
        if self.is_static() || self.sleeping {
            return;
        }
        self.linear_velocity += gravity * (self.gravity_scale * dt);
        let ld = (1.0 - self.linear_damping * dt).clamp(0.0, 1.0);
        let ad = (1.0 - self.angular_damping * dt).clamp(0.0, 1.0);
        self.linear_velocity *= ld;
        self.angular_velocity *= ad;
    }

    /// Integrates position and quaternion orientation using the updated velocity
    /// (`q' = q + 0.5 * dt * (ω, 0) * q`, normalized).
    #[inline]
    pub fn integrate_position(&mut self, dt: f32) {
        if self.is_static() || self.sleeping {
            return;
        }
        self.position += self.linear_velocity * dt;

        let w = self.angular_velocity;
        let spin = Quat::new(w.x, w.y, w.z, 0.0).mul_quat(self.rotation);
        let half_dt = 0.5 * dt;
        self.rotation = Quat::new(
            self.rotation.x + spin.x * half_dt,
            self.rotation.y + spin.y * half_dt,
            self.rotation.z + spin.z * half_dt,
            self.rotation.w + spin.w * half_dt,
        )
        .normalize();
    }

    /// Advances sleep timer deterministically when body is calm.
    #[inline]
    pub fn update_sleep(&mut self, dt: f32) {
        if self.is_static() {
            return;
        }
        let lin_sq = self.linear_velocity.length_sq();
        let ang_sq = self.angular_velocity.length_sq();
        if lin_sq < SLEEP_LINEAR_SPEED_SQ && ang_sq < SLEEP_ANGULAR_SPEED_SQ {
            self.sleep_timer += dt;
            if self.sleep_timer >= SLEEP_TIME_THRESHOLD {
                self.linear_velocity = Vec3::ZERO;
                self.angular_velocity = Vec3::ZERO;
                self.sleeping = true;
            }
        } else {
            self.sleep_timer = 0.0;
        }
    }
}

/// Backward-compatible free function matching the original M0 scaffold:
/// advances every dynamic body via semi-implicit Euler.
pub fn integrate(bodies: &mut [RigidBody], gravity: Vec3, dt: f32) {
    for body in bodies.iter_mut() {
        body.integrate_velocity(gravity, dt);
        body.integrate_position(dt);
    }
}
