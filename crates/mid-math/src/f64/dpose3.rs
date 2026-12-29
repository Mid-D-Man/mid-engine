// crates/mid-math/src/f64/dpose3.rs
//! Double-precision 3D rigid isometry (`translation` + `DQuat`).

use core::ops::Mul;
use crate::{DQuat, DVec3};

/// Double-precision 3D rigid isometry (`translation` + `DQuat`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DPose3 {
    pub translation: DVec3,
    pub rotation: DQuat,
}

impl DPose3 {
    pub const IDENTITY: Self = Self {
        translation: DVec3::ZERO,
        rotation: DQuat::IDENTITY,
    };

    #[inline]
    pub const fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline]
    pub fn from_parts(translation: DVec3, rotation: DQuat) -> Self {
        Self { translation, rotation }
    }

    #[inline]
    pub fn from_translation(translation: DVec3) -> Self {
        Self { translation, rotation: DQuat::IDENTITY }
    }

    /// Construct a pure-rotation pose from a double-precision quaternion.
    #[inline]
    pub fn from_rotation(rotation: DQuat) -> Self {
        Self { translation: DVec3::ZERO, rotation }
    }

    /// Construct a pure-translation pose from `(x, y, z)`, matching `glamx::DPose3::translation`.
    #[inline]
    pub fn translation(x: f64, y: f64, z: f64) -> Self {
        Self { translation: DVec3::new(x, y, z), rotation: DQuat::IDENTITY }
    }

    #[inline]
    pub fn transform_point(self, p: DVec3) -> DVec3 {
        self.rotation.rotate(p) + self.translation
    }

    #[inline]
    pub fn transform_vector(self, v: DVec3) -> DVec3 {
        self.rotation.rotate(v)
    }

    #[inline]
    pub fn inverse(self) -> Self {
        let inv_r = self.rotation.conjugate();
        Self {
            translation: inv_r.rotate(-self.translation),
            rotation: inv_r,
        }
    }

    #[inline]
    pub fn inverse_transform_point(self, p: DVec3) -> DVec3 {
        self.rotation.conjugate().rotate(p - self.translation)
    }

    #[inline]
    pub fn inverse_transform_vector(self, v: DVec3) -> DVec3 {
        self.rotation.conjugate().rotate(v)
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
            rotation: self.rotation.mul_quat(rhs.rotation),
        }
    }
}

impl Default for DPose3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mul<DVec3> for DPose3 {
    type Output = DVec3;
    #[inline]
    fn mul(self, p: DVec3) -> DVec3 {
        self.transform_point(p)
    }
}

impl Mul<DVec3> for &DPose3 {
    type Output = DVec3;
    #[inline]
    fn mul(self, p: DVec3) -> DVec3 {
        self.transform_point(p)
    }
}

impl Mul<&DVec3> for DPose3 {
    type Output = DVec3;
    #[inline]
    fn mul(self, p: &DVec3) -> DVec3 {
        self.transform_point(*p)
    }
}

impl Mul<&DVec3> for &DPose3 {
    type Output = DVec3;
    #[inline]
    fn mul(self, p: &DVec3) -> DVec3 {
        self.transform_point(*p)
    }
}

impl Mul<DPose3> for DPose3 {
    type Output = DPose3;
    #[inline]
    fn mul(self, rhs: DPose3) -> DPose3 {
        self.mul_pose(rhs)
    }
}

impl Mul<&DPose3> for DPose3 {
    type Output = DPose3;
    #[inline]
    fn mul(self, rhs: &DPose3) -> DPose3 {
        self.mul_pose(*rhs)
    }
}

impl Mul<DPose3> for &DPose3 {
    type Output = DPose3;
    #[inline]
    fn mul(self, rhs: DPose3) -> DPose3 {
        self.mul_pose(rhs)
    }
}

impl Mul<&DPose3> for &DPose3 {
    type Output = DPose3;
    #[inline]
    fn mul(self, rhs: &DPose3) -> DPose3 {
        self.mul_pose(*rhs)
    }
}
