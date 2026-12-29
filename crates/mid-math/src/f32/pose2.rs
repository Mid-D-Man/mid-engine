// crates/mid-math/src/f32/pose2.rs
//! 2D rigid isometry (`translation` + `Rot2`).

use core::ops::Mul;
use crate::{Rot2, Vec2};

/// 2D rigid isometry (`translation` + `Rot2`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct Pose2 {
    pub translation: Vec2,
    pub rotation: Rot2,
}

impl Pose2 {
    pub const IDENTITY: Self = Self {
        translation: Vec2::ZERO,
        rotation: Rot2::IDENTITY,
    };

    #[inline]
    pub const fn identity() -> Self {
        Self::IDENTITY
    }

    /// Construct a 2D pose from a translation and rotation angle (radians).
    #[inline]
    pub fn new(translation: Vec2, angle: f32) -> Self {
        Self { translation, rotation: Rot2::from_angle(angle) }
    }

    #[inline]
    pub fn from_parts(translation: Vec2, rotation: Rot2) -> Self {
        Self { translation, rotation }
    }

    #[inline]
    pub fn from_translation(translation: Vec2) -> Self {
        Self { translation, rotation: Rot2::IDENTITY }
    }

    /// Construct a pure-rotation pose from an angle (radians), matching `glamx::Pose2::rotation`.
    #[inline]
    pub fn rotation(angle: f32) -> Self {
        Self { translation: Vec2::ZERO, rotation: Rot2::from_angle(angle) }
    }

    /// Construct a pure-rotation pose from a [`Rot2`].
    #[inline]
    pub fn from_rotation(rotation: Rot2) -> Self {
        Self { translation: Vec2::ZERO, rotation }
    }

    /// Construct a pure-translation pose from `(x, y)`, matching `glamx::Pose2::translation`.
    #[inline]
    pub fn translation(x: f32, y: f32) -> Self {
        Self { translation: Vec2::new(x, y), rotation: Rot2::IDENTITY }
    }

    #[inline]
    pub fn transform_point(self, p: Vec2) -> Vec2 {
        self.rotation.mul_vec2(p) + self.translation
    }

    #[inline]
    pub fn transform_vector(self, v: Vec2) -> Vec2 {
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
    pub fn inverse_transform_point(self, p: Vec2) -> Vec2 {
        self.rotation.inverse().mul_vec2(p - self.translation)
    }

    #[inline]
    pub fn inverse_transform_vector(self, v: Vec2) -> Vec2 {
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

impl Default for Pose2 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mul<Vec2> for Pose2 {
    type Output = Vec2;
    #[inline]
    fn mul(self, p: Vec2) -> Vec2 {
        self.transform_point(p)
    }
}

impl Mul<Vec2> for &Pose2 {
    type Output = Vec2;
    #[inline]
    fn mul(self, p: Vec2) -> Vec2 {
        self.transform_point(p)
    }
}

impl Mul<&Vec2> for Pose2 {
    type Output = Vec2;
    #[inline]
    fn mul(self, p: &Vec2) -> Vec2 {
        self.transform_point(*p)
    }
}

impl Mul<&Vec2> for &Pose2 {
    type Output = Vec2;
    #[inline]
    fn mul(self, p: &Vec2) -> Vec2 {
        self.transform_point(*p)
    }
}

impl Mul<Pose2> for Pose2 {
    type Output = Pose2;
    #[inline]
    fn mul(self, rhs: Pose2) -> Pose2 {
        self.mul_pose(rhs)
    }
}

impl Mul<&Pose2> for Pose2 {
    type Output = Pose2;
    #[inline]
    fn mul(self, rhs: &Pose2) -> Pose2 {
        self.mul_pose(*rhs)
    }
}

impl Mul<Pose2> for &Pose2 {
    type Output = Pose2;
    #[inline]
    fn mul(self, rhs: Pose2) -> Pose2 {
        self.mul_pose(rhs)
    }
}

impl Mul<&Pose2> for &Pose2 {
    type Output = Pose2;
    #[inline]
    fn mul(self, rhs: &Pose2) -> Pose2 {
        self.mul_pose(*rhs)
    }
}
