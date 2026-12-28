// crates/mid-math/src/f64/drot2.rs
//! Double-precision unit-complex 2D rotation (`cos`, `sin`).

use core::ops::Mul;
use crate::{DMat2, DVec2};

/// Double-precision unit-complex 2D rotation (`cos`, `sin`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct DRot2 {
    pub cos: f64,
    pub sin: f64,
}

impl DRot2 {
    pub const IDENTITY: Self = Self { cos: 1.0, sin: 0.0 };

    /// Returns the identity 2D rotation.
    #[inline]
    pub const fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline]
    pub fn from_angle(angle: f64) -> Self {
        let (sin, cos) = angle.sin_cos();
        Self { cos, sin }
    }

    #[inline]
    pub fn angle(self) -> f64 {
        self.sin.atan2(self.cos)
    }

    #[inline]
    pub fn inverse(self) -> Self {
        Self { cos: self.cos, sin: -self.sin }
    }

    /// Rotate a 2D vector by this rotation.
    #[inline]
    pub fn transform_vector(self, v: DVec2) -> DVec2 {
        self.mul_vec2(v)
    }

    /// Rotate a 2D vector by the inverse of this rotation.
    #[inline]
    pub fn inverse_transform_vector(self, v: DVec2) -> DVec2 {
        self.inverse().mul_vec2(v)
    }

    /// Component-wise linear interpolation (unnormalized).
    #[inline]
    pub fn lerp(self, rhs: Self, s: f64) -> Self {
        Self {
            cos: self.cos + (rhs.cos - self.cos) * s,
            sin: self.sin + (rhs.sin - self.sin) * s,
        }
    }

    #[inline]
    pub fn mul_vec2(self, v: DVec2) -> DVec2 {
        DVec2::new(self.cos * v.x - self.sin * v.y, self.sin * v.x + self.cos * v.y)
    }

    #[inline]
    pub fn mul_rot(self, rhs: Self) -> Self {
        Self {
            cos: self.cos * rhs.cos - self.sin * rhs.sin,
            sin: self.sin * rhs.cos + self.cos * rhs.sin,
        }
    }

    #[inline]
    pub fn to_mat2(self) -> DMat2 {
        DMat2::from_cols(DVec2::new(self.cos, self.sin), DVec2::new(-self.sin, self.cos))
    }

    /// Build a 2D rotation from the first column of a 2×2 rotation matrix.
    #[inline]
    pub fn from_matrix_unchecked(m: DMat2) -> Self {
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

impl Default for DRot2 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mul<DVec2> for DRot2 {
    type Output = DVec2;
    #[inline]
    fn mul(self, v: DVec2) -> DVec2 {
        self.mul_vec2(v)
    }
}

impl Mul<DRot2> for DRot2 {
    type Output = DRot2;
    #[inline]
    fn mul(self, rhs: DRot2) -> DRot2 {
        self.mul_rot(rhs)
    }
}
