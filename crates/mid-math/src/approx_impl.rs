// crates/mid-math/src/approx_impl.rs
//! Optional `approx` (`AbsDiffEq`, `RelativeEq`) implementations for `mid-math` types.

use approx::{AbsDiffEq, RelativeEq};

use crate::{
    DMat2, DMat3, DPose2, DPose3, DQuat, DRot2, DVec2, DVec3, DVec4, Mat2, Mat3, Pose2, Pose3,
    Quat, Rot2, Vec2, Vec3, Vec4,
};

macro_rules! impl_approx_fields {
    ($ty:ty, $scalar:ty, $($field:ident),+ $(,)?) => {
        impl AbsDiffEq for $ty {
            type Epsilon = $scalar;

            #[inline]
            fn default_epsilon() -> Self::Epsilon {
                <$scalar>::default_epsilon()
            }

            #[inline]
            fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
                $(AbsDiffEq::abs_diff_eq(&self.$field, &other.$field, epsilon))&&+
            }
        }

        impl RelativeEq for $ty {
            #[inline]
            fn default_max_relative() -> Self::Epsilon {
                <$scalar>::default_max_relative()
            }

            #[inline]
            fn relative_eq(
                &self,
                other: &Self,
                epsilon: Self::Epsilon,
                max_relative: Self::Epsilon,
            ) -> bool {
                $(RelativeEq::relative_eq(&self.$field, &other.$field, epsilon, max_relative))&&+
            }
        }
    };
}

impl_approx_fields!(Vec2, f32, x, y);
impl_approx_fields!(Vec3, f32, x, y, z);
impl_approx_fields!(Vec4, f32, x, y, z, w);
impl_approx_fields!(Quat, f32, x, y, z, w);
impl_approx_fields!(Rot2, f32, cos, sin);
impl_approx_fields!(Pose2, f32, translation, rotation);
impl_approx_fields!(Pose3, f32, translation, rotation);
impl_approx_fields!(Mat2, f32, x_axis, y_axis);

impl_approx_fields!(DVec2, f64, x, y);
impl_approx_fields!(DVec3, f64, x, y, z);
impl_approx_fields!(DVec4, f64, x, y, z, w);
impl_approx_fields!(DQuat, f64, x, y, z, w);
impl_approx_fields!(DRot2, f64, cos, sin);
impl_approx_fields!(DPose2, f64, translation, rotation);
impl_approx_fields!(DPose3, f64, translation, rotation);
impl_approx_fields!(DMat2, f64, x_axis, y_axis);

macro_rules! impl_approx_mat3 {
    ($ty:ty, $scalar:ty) => {
        impl AbsDiffEq for $ty {
            type Epsilon = $scalar;

            #[inline]
            fn default_epsilon() -> Self::Epsilon {
                <$scalar>::default_epsilon()
            }

            #[inline]
            fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
                for c in 0..3 {
                    for r in 0..3 {
                        if !AbsDiffEq::abs_diff_eq(&self.cols[c][r], &other.cols[c][r], epsilon) {
                            return false;
                        }
                    }
                }
                true
            }
        }

        impl RelativeEq for $ty {
            #[inline]
            fn default_max_relative() -> Self::Epsilon {
                <$scalar>::default_max_relative()
            }

            #[inline]
            fn relative_eq(
                &self,
                other: &Self,
                epsilon: Self::Epsilon,
                max_relative: Self::Epsilon,
            ) -> bool {
                for c in 0..3 {
                    for r in 0..3 {
                        if !RelativeEq::relative_eq(&self.cols[c][r], &other.cols[c][r], epsilon, max_relative) {
                            return false;
                        }
                    }
                }
                true
            }
        }
    };
}

impl_approx_mat3!(Mat3, f32);
impl_approx_mat3!(DMat3, f64);
