// Modified by Mid Engine (Apache-2.0): zero-dependency `approx` replacement (Deps Step 4). Added `default_*_for` helpers to avoid E0790 in `relative_eq!`/`ulps_eq!` macros (Deps Step 4 fix v1).
//! Minimal `approx` compatibility layer with zero external dependencies.

use mid_math::{
    DMat2, DMat3, DPose2, DPose3, DQuat, DRot2, DVec2, DVec3, DVec4, Mat2, Mat3, Pose2, Pose3,
    Quat, Rot2, Vec2, Vec3, Vec4,
};

/// Equality comparisons using an absolute difference tolerance.
pub trait AbsDiffEq<Rhs = Self>
where
    Rhs: ?Sized,
{
    /// Tolerance type used for comparisons.
    type Epsilon: Copy;

    /// Returns the default absolute difference tolerance.
    fn default_epsilon() -> Self::Epsilon;

    /// Returns `true` if `self` and `other` differ by at most `epsilon`.
    fn abs_diff_eq(&self, other: &Rhs, epsilon: Self::Epsilon) -> bool;
}

/// Equality comparisons using combined absolute and relative tolerances.
pub trait RelativeEq<Rhs = Self>: AbsDiffEq<Rhs>
where
    Rhs: ?Sized,
{
    /// Returns the default maximum relative tolerance.
    fn default_max_relative() -> Self::Epsilon;

    /// Returns `true` if `self` and `other` are within `epsilon` or `max_relative`.
    fn relative_eq(
        &self,
        other: &Rhs,
        epsilon: Self::Epsilon,
        max_relative: Self::Epsilon,
    ) -> bool;
}

/// Equality comparisons using combined absolute and ULP tolerances.
pub trait UlpsEq<Rhs = Self>: AbsDiffEq<Rhs>
where
    Rhs: ?Sized,
{
    /// Returns the default maximum ULP distance.
    fn default_max_ulps() -> u32;

    /// Returns `true` if `self` and `other` are within `epsilon` or `max_ulps` ULPs.
    fn ulps_eq(&self, other: &Rhs, epsilon: Self::Epsilon, max_ulps: u32) -> bool;
}

macro_rules! impl_approx_float {
    ($t:ty, $bits:ty) => {
        impl AbsDiffEq for $t {
            type Epsilon = $t;

            #[inline]
            fn default_epsilon() -> Self::Epsilon {
                <$t>::EPSILON
            }

            #[inline]
            fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
                (*self - *other).abs() <= epsilon
            }
        }

        impl RelativeEq for $t {
            #[inline]
            fn default_max_relative() -> Self::Epsilon {
                <$t>::EPSILON
            }

            #[inline]
            fn relative_eq(
                &self,
                other: &Self,
                epsilon: Self::Epsilon,
                max_relative: Self::Epsilon,
            ) -> bool {
                if *self == *other {
                    return true;
                }
                let abs_diff = (*self - *other).abs();
                if abs_diff <= epsilon {
                    return true;
                }
                let abs_a = self.abs();
                let abs_b = other.abs();
                let largest = if abs_b > abs_a { abs_b } else { abs_a };
                abs_diff <= largest * max_relative
            }
        }

        impl UlpsEq for $t {
            #[inline]
            fn default_max_ulps() -> u32 {
                4
            }

            #[inline]
            fn ulps_eq(&self, other: &Self, epsilon: Self::Epsilon, max_ulps: u32) -> bool {
                if *self == *other {
                    return true;
                }
                if (*self - *other).abs() <= epsilon {
                    return true;
                }
                if self.is_sign_negative() != other.is_sign_negative() {
                    return false;
                }
                let a: $bits = self.to_bits();
                let b: $bits = other.to_bits();
                a.abs_diff(b) <= max_ulps as $bits
            }
        }
    };
}

impl_approx_float!(f32, u32);
impl_approx_float!(f64, u64);

macro_rules! impl_approx_fields {
    ($ty:ty, $scalar:ty, $($field:ident),+ $(,)?) => {
        impl AbsDiffEq for $ty {
            type Epsilon = $scalar;

            #[inline]
            fn default_epsilon() -> Self::Epsilon {
                <$scalar>::EPSILON
            }

            #[inline]
            fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
                $(AbsDiffEq::abs_diff_eq(&self.$field, &other.$field, epsilon))&&+
            }
        }

        impl RelativeEq for $ty {
            #[inline]
            fn default_max_relative() -> Self::Epsilon {
                <$scalar>::EPSILON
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
                <$scalar>::EPSILON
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
                <$scalar>::EPSILON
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
                        if !RelativeEq::relative_eq(
                            &self.cols[c][r],
                            &other.cols[c][r],
                            epsilon,
                            max_relative,
                        ) {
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

/// Returns `T::default_epsilon()` inferred from `val`.
#[inline]
pub fn default_epsilon_for<T: AbsDiffEq + ?Sized>(_: &T) -> T::Epsilon {
    T::default_epsilon()
}

/// Returns `T::default_max_relative()` inferred from `val`.
#[inline]
pub fn default_max_relative_for<T: RelativeEq + ?Sized>(_: &T) -> T::Epsilon {
    T::default_max_relative()
}

/// Returns `T::default_max_ulps()` inferred from `val`.
#[inline]
pub fn default_max_ulps_for<T: UlpsEq + ?Sized>(_: &T) -> u32 {
    T::default_max_ulps()
}
