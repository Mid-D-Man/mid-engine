// crates/mid-math/src/f32/scalar/quat.rs
//! Scalar Quat — fallback for non-SIMD targets and correctness reference.
#![allow(dead_code)]

use core::fmt;
use core::ops::{Mul, MulAssign, Neg, Add, Sub};
use crate::f32::scalar::vec3::Vec3;
use crate::f32::scalar::mat4::Mat4;
use crate::f32::math;
use crate::EPSILON;

/// Quaternion. 16 bytes, 16-byte aligned. Convention: (x, y, z, w).
#[derive(Debug, Clone, Copy)]
#[repr(C, align(16))]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Quat {
    pub const IDENTITY: Self = Self { x:0.0, y:0.0, z:0.0, w:1.0 };
    /// Zero quaternion — not a valid rotation, used for DualQuat dual part.
    pub const ZERO: Self     = Self { x:0.0, y:0.0, z:0.0, w:0.0 };

    /// Returns the identity quaternion.
    #[inline]
    pub const fn identity() -> Self { Self::IDENTITY }

    #[inline(always)]
    pub fn new(x:f32, y:f32, z:f32, w:f32) -> Self { Self{x,y,z,w} }

    #[inline(always)]
    pub fn from_xyzw(x:f32, y:f32, z:f32, w:f32) -> Self { Self::new(x,y,z,w) }

    pub fn from_axis_angle(axis: Vec3, angle_rad: f32) -> Self {
        let (s, c) = math::sin_cos(angle_rad * 0.5);
        let n = axis.normalize();
        Self::new(n.x*s, n.y*s, n.z*s, c)
    }

    pub fn from_euler(roll: f32, pitch: f32, yaw: f32) -> Self {
        let (sx, cx) = math::sin_cos(roll  * 0.5);
        let (sy, cy) = math::sin_cos(pitch * 0.5);
        let (sz, cz) = math::sin_cos(yaw   * 0.5);
        Self::new(
            cz*cy*sx - sz*sy*cx,
            cz*sy*cx + sz*cy*sx,
            sz*cy*cx - cz*sy*sx,
            cz*cy*cx + sz*sy*sx,
        ).normalize()
    }

    pub fn to_euler(self) -> (f32, f32, f32) {
        let sinp  = 2.0 * (self.w*self.y - self.z*self.x);
        let pitch = if sinp.abs() >= 1.0 {
            sinp.signum() * core::f32::consts::FRAC_PI_2
        } else {
            sinp.asin()
        };
        let roll = (2.0*(self.w*self.x + self.y*self.z))
            .atan2(1.0 - 2.0*(self.x*self.x + self.y*self.y));
        let yaw  = (2.0*(self.w*self.z + self.x*self.y))
            .atan2(1.0 - 2.0*(self.y*self.y + self.z*self.z));
        (roll, pitch, yaw)
    }

    #[inline]
    pub fn dot(self, r: Self) -> f32 {
        self.x*r.x + self.y*r.y + self.z*r.z + self.w*r.w
    }

    #[inline] pub fn length_sq(self) -> f32 { self.dot(self) }
    #[inline] pub fn length(self)    -> f32 { self.length_sq().sqrt() }

    /// Normalize. Returns IDENTITY for near-zero-length input.
    #[inline]
    pub fn normalize(self) -> Self {
        let l = self.length();
        if l < EPSILON { Self::IDENTITY }
        else { Self::new(self.x/l, self.y/l, self.z/l, self.w/l) }
    }

    /// Fast normalize — **no** IDENTITY fallback guard.
    ///
    /// Precondition: `self` must not be near-zero length. Always satisfied
    /// when input is a lerped blend of two unit quaternions (nlerp/slerp).
    #[inline(always)]
    pub(crate) fn normalize_fast(self) -> Self {
        let l = self.length();
        Self::new(self.x/l, self.y/l, self.z/l, self.w/l)
    }

    #[inline]
    pub fn conjugate(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, self.w)
    }

    #[inline]
    pub fn inverse(self) -> Self {
        let sq = self.length_sq();
        if sq < EPSILON { return Self::IDENTITY; }
        let r = 1.0 / sq;
        Self::new(-self.x*r, -self.y*r, -self.z*r, self.w*r)
    }

    #[inline]
    pub fn rotate(self, v: Vec3) -> Vec3 {
        let qv = Vec3::new(self.x, self.y, self.z);
        let t  = 2.0 * qv.cross(v);
        v + self.w * t + qv.cross(t)
    }

    #[inline]
    pub fn mul_quat(self, r: Self) -> Self {
        Self::new(
            self.w*r.x + self.x*r.w + self.y*r.z - self.z*r.y,
            self.w*r.y - self.x*r.z + self.y*r.w + self.z*r.x,
            self.w*r.z + self.x*r.y - self.y*r.x + self.z*r.w,
            self.w*r.w - self.x*r.x - self.y*r.y - self.z*r.z,
        )
    }

    /// Normalised linear interpolation.
    ///
    /// Uses `normalize_fast()` — input is always a blend of unit quats,
    /// so the IDENTITY fallback guard is unnecessary work.
    pub fn nlerp(self, rhs: Self, t: f32) -> Self {
        let dot  = self.dot(rhs);
        let sign = if dot < 0.0 { -1.0f32 } else { 1.0f32 };
        Self::new(
            self.x + (rhs.x * sign - self.x) * t,
            self.y + (rhs.y * sign - self.y) * t,
            self.z + (rhs.z * sign - self.z) * t,
            self.w + (rhs.w * sign - self.w) * t,
        ).normalize_fast()
    }

    pub fn slerp(self, mut rhs: Self, t: f32) -> Self {
        let mut cos_theta = self.dot(rhs);
        if cos_theta < 0.0 { rhs = -rhs; cos_theta = -cos_theta; }
        if cos_theta > 1.0 - EPSILON {
            return self.nlerp(rhs, t);
        }
        let angle = math::acos_approx(cos_theta);
        let sin_a = (1.0 - cos_theta*cos_theta).sqrt();
        let s0    = ((1.0-t)*angle).sin() / sin_a;
        let s1    = (t*angle).sin()       / sin_a;
        Self::new(
            self.x*s0 + rhs.x*s1,
            self.y*s0 + rhs.y*s1,
            self.z*s0 + rhs.z*s1,
            self.w*s0 + rhs.w*s1,
        )
    }

    pub fn to_mat4(self) -> Mat4 {
        let q = self.normalize();
        let (x,y,z,w) = (q.x,q.y,q.z,q.w);
        let (x2,y2,z2) = (x+x,y+y,z+z);
        let (xx,yy,zz) = (x*x2,y*y2,z*z2);
        let (xy,xz,yz) = (x*y2,x*z2,y*z2);
        let (wx,wy,wz) = (w*x2,w*y2,w*z2);
        Mat4::from_cols(
            [1.0-yy-zz, xy+wz,     xz-wy,     0.0],
            [xy-wz,     1.0-xx-zz, yz+wx,     0.0],
            [xz+wy,     yz-wx,     1.0-xx-yy, 0.0],
            [0.0,       0.0,       0.0,       1.0],
        )
    }

    /// Construct a rotation quaternion from a 3×3 rotation matrix (Shepperd method).
    #[inline]
    pub fn from_mat3(m: &crate::Mat3) -> Self {
        let q = m.to_quat();
        Self::new(q.x, q.y, q.z, q.w)
    }

    /// Construct a quaternion representing a rotation of `angle` radians around `+Z`.
    #[inline]
    pub fn from_rotation_z(angle: f32) -> Self {
        let (s, c) = math::sin_cos(angle * 0.5);
        Self::new(0.0, 0.0, s, c)
    }

    /// Construct a quaternion from a scaled rotation axis (`axis * angle_rad`).
    #[inline]
    pub fn from_scaled_axis(v: Vec3) -> Self {
        let angle = v.length();
        if angle < EPSILON {
            Self::IDENTITY
        } else {
            Self::from_axis_angle(v / angle, angle)
        }
    }

    /// Minimal-arc rotation quaternion mapping direction `from` onto direction `to`.
    #[inline]
    pub fn from_rotation_arc(from: Vec3, to: Vec3) -> Self {
        let r = (from.length_sq() * to.length_sq()).sqrt();
        if r < EPSILON {
            return Self::IDENTITY;
        }
        let d = from.dot(to);
        if d <= -r * (1.0 - 1e-6) {
            let ortho = if from.x.abs() > 0.1 * from.length() {
                from.cross(Vec3::Y)
            } else {
                from.cross(Vec3::X)
            };
            let n = ortho.normalize_or_zero();
            return Self::new(n.x, n.y, n.z, 0.0);
        }
        if d >= r * (1.0 - 1e-6) {
            return Self::IDENTITY;
        }
        let c = from.cross(to);
        Self::new(c.x, c.y, c.z, r + d).normalize()
    }

    /// Alias for [`Self::rotate`] matching `glam`/`glamx` naming.
    #[inline]
    pub fn mul_vec3(self, v: Vec3) -> Vec3 {
        self.rotate(v)
    }

    /// Extract the rotation as a scaled axis vector (`axis * angle_rad`).
    #[inline]
    pub fn to_scaled_axis(self) -> Vec3 {
        let q = if self.w < 0.0 { -self } else { self };
        let v = Vec3::new(q.x, q.y, q.z);
        let sin_half = v.length();
        if sin_half < EPSILON {
            Vec3::ZERO
        } else {
            let angle = 2.0 * sin_half.atan2(q.w);
            v * (angle / sin_half)
        }
    }

    /// Rotate `v` by this unit quaternion (alias for [`Self::rotate`]).
    #[inline]
    pub fn transform_vector(self, v: Vec3) -> Vec3 {
        self.rotate(v)
    }

    /// Rotate `v` by the inverse (conjugate) of this unit quaternion.
    #[inline]
    pub fn inverse_transform_vector(self, v: Vec3) -> Vec3 {
        self.conjugate().rotate(v)
    }

    pub fn is_normalized(self) -> bool { (self.length_sq() - 1.0).abs() <= 2e-4 }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() &&
        self.z.is_finite() && self.w.is_finite()
    }
}

// QuatExt is implemented generically once for crate::Quat in
// helpers/euler.rs (dispatches via Self::new/to_mat4, works for every
// backend) — no per-backend duplicate needed here.

// ── Operators ─────────────────────────────────────────────────────────────────

impl Mul for Quat {
    type Output = Self;
    #[inline] fn mul(self, r: Self) -> Self { self.mul_quat(r) }
}
impl MulAssign for Quat {
    #[inline] fn mul_assign(&mut self, r: Self) { *self = self.mul_quat(r); }
}
impl Neg for Quat {
    type Output = Self;
    #[inline] fn neg(self) -> Self { Self::new(-self.x,-self.y,-self.z,-self.w) }
}
impl Add for Quat {
    type Output = Self;
    #[inline] fn add(self,r:Self)->Self{Self::new(self.x+r.x,self.y+r.y,self.z+r.z,self.w+r.w)}
}
impl Sub for Quat {
    type Output = Self;
    #[inline] fn sub(self,r:Self)->Self{Self::new(self.x-r.x,self.y-r.y,self.z-r.z,self.w-r.w)}
}
impl Mul<f32> for Quat {
    type Output = Self;
    #[inline] fn mul(self,s:f32)->Self{Self::new(self.x*s,self.y*s,self.z*s,self.w*s)}
}

impl Mul<Vec3> for Quat {
    type Output = Vec3;
    #[inline] fn mul(self, v: Vec3) -> Vec3 { self.rotate(v) }
}

impl PartialEq for Quat {
    fn eq(&self, r:&Self) -> bool {
        self.x==r.x && self.y==r.y && self.z==r.z && self.w==r.w
    }
}
impl Default for Quat { fn default() -> Self { Self::IDENTITY } }

impl fmt::Display for Quat {
    fn fmt(&self, f:&mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Quat({:.4}, {:.4}, {:.4}, {:.4})", self.x, self.y, self.z, self.w)
    }
        }

// ── Reference operator impls (glam parity) ────────────────────────────────────

impl core::ops::Neg for &Quat {
    type Output = Quat;
    #[inline(always)] fn neg(self) -> Quat { -(*self) }
}
impl core::ops::Add<&Quat> for Quat {
    type Output = Quat;
    #[inline(always)] fn add(self, r: &Quat) -> Quat { self + *r }
}
impl core::ops::Add<Quat> for &Quat {
    type Output = Quat;
    #[inline(always)] fn add(self, r: Quat) -> Quat { *self + r }
}
impl core::ops::Add<&Quat> for &Quat {
    type Output = Quat;
    #[inline(always)] fn add(self, r: &Quat) -> Quat { *self + *r }
}
impl core::ops::Sub<&Quat> for Quat {
    type Output = Quat;
    #[inline(always)] fn sub(self, r: &Quat) -> Quat { self - *r }
}
impl core::ops::Sub<Quat> for &Quat {
    type Output = Quat;
    #[inline(always)] fn sub(self, r: Quat) -> Quat { *self - r }
}
impl core::ops::Sub<&Quat> for &Quat {
    type Output = Quat;
    #[inline(always)] fn sub(self, r: &Quat) -> Quat { *self - *r }
}
impl core::ops::Mul<&Quat> for Quat {
    type Output = Quat;
    #[inline(always)] fn mul(self, r: &Quat) -> Quat { self * *r }
}
impl core::ops::Mul<Quat> for &Quat {
    type Output = Quat;
    #[inline(always)] fn mul(self, r: Quat) -> Quat { *self * r }
}
impl core::ops::Mul<&Quat> for &Quat {
    type Output = Quat;
    #[inline(always)] fn mul(self, r: &Quat) -> Quat { *self * *r }
}
impl core::ops::Mul<f32> for &Quat {
    type Output = Quat;
    #[inline(always)] fn mul(self, s: f32) -> Quat { *self * s }
}
impl core::ops::Mul<&Vec3> for Quat {
    type Output = Vec3;
    #[inline(always)] fn mul(self, v: &Vec3) -> Vec3 { self * *v }
}
impl core::ops::Mul<Vec3> for &Quat {
    type Output = Vec3;
    #[inline(always)] fn mul(self, v: Vec3) -> Vec3 { *self * v }
}
impl core::ops::Mul<&Vec3> for &Quat {
    type Output = Vec3;
    #[inline(always)] fn mul(self, v: &Vec3) -> Vec3 { *self * *v }
}
