// crates/mid-math/src/f32/pose3.rs
//! 3D rigid isometry (`translation` + `Quat`).

use core::ops::Mul;
use crate::{Quat, Vec3};

/// 3D rigid isometry (`translation` + `Quat`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose3 {
    pub translation: Vec3,
    pub rotation: Quat,
}

impl Pose3 {
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
    };

    #[inline]
    pub const fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline]
    pub fn new(translation: Vec3, scaled_axis: Vec3) -> Self {
        Self { translation, rotation: Quat::from_scaled_axis(scaled_axis) }
    }

    #[inline]
    pub fn from_parts(translation: Vec3, rotation: Quat) -> Self {
        Self { translation, rotation }
    }

    #[inline]
    pub fn from_translation(translation: Vec3) -> Self {
        Self { translation, rotation: Quat::IDENTITY }
    }

    /// Construct a pure-rotation pose from a scaled axis (`axis * angle_rad`), matching `glamx::Pose3::rotation`.
    #[inline]
    pub fn rotation(scaled_axis: Vec3) -> Self {
        Self { translation: Vec3::ZERO, rotation: Quat::from_scaled_axis(scaled_axis) }
    }

    /// Construct a pure-rotation pose from a quaternion.
    #[inline]
    pub fn from_rotation(rotation: Quat) -> Self {
        Self { translation: Vec3::ZERO, rotation }
    }

    /// Construct a pure-translation pose from `(x, y, z)`, matching `glamx::Pose3::translation`.
    #[inline]
    pub fn translation(x: f32, y: f32, z: f32) -> Self {
        Self { translation: Vec3::new(x, y, z), rotation: Quat::IDENTITY }
    }

    #[inline]
    pub fn transform_point(self, p: Vec3) -> Vec3 {
        self.rotation.rotate(p) + self.translation
    }

    #[inline]
    pub fn transform_vector(self, v: Vec3) -> Vec3 {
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
    pub fn inverse_transform_point(self, p: Vec3) -> Vec3 {
        self.rotation.conjugate().rotate(p - self.translation)
    }

    #[inline]
    pub fn inverse_transform_vector(self, v: Vec3) -> Vec3 {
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

impl Default for Pose3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mul<Vec3> for Pose3 {
    type Output = Vec3;
    #[inline]
    fn mul(self, p: Vec3) -> Vec3 {
        self.transform_point(p)
    }
}

impl Mul<Vec3> for &Pose3 {
    type Output = Vec3;
    #[inline]
    fn mul(self, p: Vec3) -> Vec3 {
        self.transform_point(p)
    }
}

impl Mul<&Vec3> for Pose3 {
    type Output = Vec3;
    #[inline]
    fn mul(self, p: &Vec3) -> Vec3 {
        self.transform_point(*p)
    }
}

impl Mul<&Vec3> for &Pose3 {
    type Output = Vec3;
    #[inline]
    fn mul(self, p: &Vec3) -> Vec3 {
        self.transform_point(*p)
    }
}

impl Mul<Pose3> for Pose3 {
    type Output = Pose3;
    #[inline]
    fn mul(self, rhs: Pose3) -> Pose3 {
        self.mul_pose(rhs)
    }
}

impl Mul<&Pose3> for Pose3 {
    type Output = Pose3;
    #[inline]
    fn mul(self, rhs: &Pose3) -> Pose3 {
        self.mul_pose(*rhs)
    }
}

impl Mul<Pose3> for &Pose3 {
    type Output = Pose3;
    #[inline]
    fn mul(self, rhs: Pose3) -> Pose3 {
        self.mul_pose(rhs)
    }
}

impl Mul<&Pose3> for &Pose3 {
    type Output = Pose3;
    #[inline]
    fn mul(self, rhs: &Pose3) -> Pose3 {
        self.mul_pose(*rhs)
    }
}
