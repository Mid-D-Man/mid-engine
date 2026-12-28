// crates/mid-math/src/f32/rot2.rs
//! Unit-complex 2D rotation (`cos`, `sin`).

use core::ops::Mul;
use crate::{Mat2, Vec2};

/// Unit-complex 2D rotation (`cos`, `sin`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct Rot2 {
    pub cos: f32,
    pub sin: f32,
}

impl Rot2 {
    pub const IDENTITY: Self = Self { cos: 1.0, sin: 0.0 };

    /// Returns the identity 2D rotation.
    #[inline]
    pub const fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline]
    pub fn from_angle(angle: f32) -> Self {
        let (sin, cos) = angle.sin_cos();
        Self { cos, sin }
    }

    #[inline]
    pub fn angle(self) -> f32 {
        self.sin.atan2(self.cos)
    }

    #[inline]
    pub fn inverse(self) -> Self {
        Self { cos: self.cos, sin: -self.sin }
    }

    /// Rotate a 2D vector by this rotation.
    #[inline]
    pub fn transform_vector(self, v: Vec2) -> Vec2 {
        self.mul_vec2(v)
    }

    /// Rotate a 2D vector by the inverse of this rotation.
    #[inline]
    pub fn inverse_transform_vector(self, v: Vec2) -> Vec2 {
        self.inverse().mul_vec2(v)
    }

    /// Component-wise linear interpolation (unnormalized).
    #[inline]
    pub fn lerp(self, rhs: Self, s: f32) -> Self {
        Self {
            cos: self.cos + (rhs.cos - self.cos) * s,
            sin: self.sin + (rhs.sin - self.sin) * s,
        }
    }

    #[inline]
    pub fn mul_vec2(self, v: Vec2) -> Vec2 {
        Vec2::new(self.cos * v.x - self.sin * v.y, self.sin * v.x + self.cos * v.y)
    }

    #[inline]
    pub fn mul_rot(self, rhs: Self) -> Self {
        Self {
            cos: self.cos * rhs.cos - self.sin * rhs.sin,
            sin: self.sin * rhs.cos + self.cos * rhs.sin,
        }
    }

    #[inline]
    pub fn to_mat2(self) -> Mat2 {
        Mat2::from_cols(Vec2::new(self.cos, self.sin), Vec2::new(-self.sin, self.cos))
    }

    /// Build a 2D rotation from the first column of a 2×2 rotation matrix.
    #[inline]
    pub fn from_matrix_unchecked(m: Mat2) -> Self {
        Self { cos: m.x_axis.x, sin: m.x_axis.y }.normalize()
    }

    #[inline]
    pub fn normalize(self) -> Self {
        let len = (self.cos * self.cos + self.sin * self.sin).sqrt();
        if len > 0.0 {
            Self { cos: self.cos / len, sin: self.sin / len }
        } else {
            Self::IDENTITY
        }
    }
}

impl Default for Rot2 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mul<Vec2> for Rot2 {
    type Output = Vec2;
    #[inline]
    fn mul(self, v: Vec2) -> Vec2 {
        self.mul_vec2(v)
    }
}

impl Mul<Rot2> for Rot2 {
    type Output = Rot2;
    #[inline]
    fn mul(self, rhs: Rot2) -> Rot2 {
        self.mul_rot(rhs)
    }
}
