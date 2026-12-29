// crates/mid-math/src/f64/dpose2.rs
//! Double-precision 2D rigid isometry (`translation` + `DRot2`).

use core::ops::Mul;
use crate::{DRot2, DVec2};

/// Double-precision 2D rigid isometry (`translation` + `DRot2`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct DPose2 {
    pub translation: DVec2,
    pub rotation: DRot2,
}

impl DPose2 {
    pub const IDENTITY: Self = Self {
        translation: DVec2::ZERO,
        rotation: DRot2::IDENTITY,
    };

    #[inline]
    pub const fn identity() -> Self {
        Self::IDENTITY
    }

    /// Construct a 2D pose from a translation and rotation angle (radians).
    #[inline]
    pub fn new(translation: DVec2, angle: f64) -> Self {
        Self { translation, rotation: DRot2::from_angle(angle) }
    }

    #[inline]
    pub fn from_parts(translation: DVec2, rotation: DRot2) -> Self {
        Self { translation, rotation }
    }

    #[inline]
    pub fn from_translation(translation: DVec2) -> Self {
        Self { translation, rotation: DRot2::IDENTITY }
    }

    /// Construct a pure-rotation pose from an angle (radians), matching `glamx::DPose2::rotation`.
    #[inline]
    pub fn rotation(angle: f64) -> Self {
        Self { translation: DVec2::ZERO, rotation: DRot2::from_angle(angle) }
    }

    /// Construct a pure-rotation pose from a [`DRot2`].
    #[inline]
    pub fn from_rotation(rotation: DRot2) -> Self {
        Self { translation: DVec2::ZERO, rotation }
    }

    /// Construct a pure-translation pose from `(x, y)`, matching `glamx::DPose2::translation`.
    #[inline]
    pub fn translation(x: f64, y: f64) -> Self {
        Self { translation: DVec2::new(x, y), rotation: DRot2::IDENTITY }
    }

    #[inline]
    pub fn transform_point(self, p: DVec2) -> DVec2 {
        self.rotation.mul_vec2(p) + self.translation
    }

    #[inline]
    pub fn transform_vector(self, v: DVec2) -> DVec2 {
        self.rotation.mul_vec2(v)
    }

    #[inline]
    pub fn inverse(self) -> Self {
        let inv_r = self.rotation.inverse();
        Self {
            translation: inv_r.mul_vec2(-self.translation),
            rotation: inv_r,
        }
    }

    #[inline]
    pub fn inverse_transform_point(self, p: DVec2) -> DVec2 {
        self.rotation.inverse().mul_vec2(p - self.translation)
    }

    #[inline]
    pub fn inverse_transform_vector(self, v: DVec2) -> DVec2 {
        self.rotation.inverse().mul_vec2(v)
    }

    /// Computes `self.inverse() * rhs`.
    #[inline]
    pub fn inv_mul(&self, rhs: &Self) -> Self {
        self.inverse().mul_pose(*rhs)
    }

    #[inline]
    pub fn mul_pose(self, rhs: Self) -> Self {
        Self {
            translation: self.transform_point(rhs.translation),
            rotation: self.rotation.mul_rot(rhs.rotation),
        }
    }
}

impl Default for DPose2 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mul<DVec2> for DPose2 {
    type Output = DVec2;
    #[inline]
    fn mul(self, p: DVec2) -> DVec2 {
        self.transform_point(p)
    }
}

impl Mul<DVec2> for &DPose2 {
    type Output = DVec2;
    #[inline]
    fn mul(self, p: DVec2) -> DVec2 {
        self.transform_point(p)
    }
}

impl Mul<&DVec2> for DPose2 {
    type Output = DVec2;
    #[inline]
    fn mul(self, p: &DVec2) -> DVec2 {
        self.transform_point(*p)
    }
}

impl Mul<&DVec2> for &DPose2 {
    type Output = DVec2;
    #[inline]
    fn mul(self, p: &DVec2) -> DVec2 {
        self.transform_point(*p)
    }
}

impl Mul<DPose2> for DPose2 {
    type Output = DPose2;
    #[inline]
    fn mul(self, rhs: DPose2) -> DPose2 {
        self.mul_pose(rhs)
    }
}

impl Mul<&DPose2> for DPose2 {
    type Output = DPose2;
    #[inline]
    fn mul(self, rhs: &DPose2) -> DPose2 {
        self.mul_pose(*rhs)
    }
}

impl Mul<DPose2> for &DPose2 {
    type Output = DPose2;
    #[inline]
    fn mul(self, rhs: DPose2) -> DPose2 {
        self.mul_pose(rhs)
    }
}

impl Mul<&DPose2> for &DPose2 {
    type Output = DPose2;
    #[inline]
    fn mul(self, rhs: &DPose2) -> DPose2 {
        self.mul_pose(*rhs)
    }
}
