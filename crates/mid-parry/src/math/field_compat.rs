// Modified by Mid Engine (Apache-2.0): zero-dependency `simba::scalar::{ComplexField, RealField}` replacement (Deps Step 4). Changed `impl_field_std!` parameter from `$t:ty` to `$t:ident` for `core::$t::consts::*` paths (Deps Step 4 fix v2).
//! Minimal `ComplexField` / `RealField` compatibility traits backed by `f32`/`f64`.

use crate::num::{One, Zero};
use core::ops::{Add, Div, Mul, Neg, Sub};

/// Subset of `simba::scalar::ComplexField` used by `mid-parry`.
pub trait ComplexField: Copy + Sized {
    /// Returns the square root of `self`.
    fn sqrt(self) -> Self;

    /// Returns the absolute value of `self`.
    fn abs(self) -> Self;

    /// Returns the sine of `self` (in radians).
    fn sin(self) -> Self;

    /// Returns the cosine of `self` (in radians).
    fn cos(self) -> Self;

    /// Returns `(sin(self), cos(self))`.
    fn sin_cos(self) -> (Self, Self);

    /// Returns the largest integer less than or equal to `self`.
    fn floor(self) -> Self;
}

/// Subset of `simba::scalar::RealField` used by `mid-parry`.
pub trait RealField:
    ComplexField
    + One
    + Zero
    + PartialEq
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Returns machine epsilon for this real type.
    fn default_epsilon() -> Self;

    /// Returns Archimedes' constant `π`.
    fn pi() -> Self;

    /// Returns `2π`.
    fn two_pi() -> Self;

    /// Returns `π / 2`.
    fn frac_pi_2() -> Self;

    /// Returns `π / 4`.
    fn frac_pi_4() -> Self;

    /// Returns the minimum of `self` and `other`.
    fn min(self, other: Self) -> Self;

    /// Returns the maximum of `self` and `other`.
    fn max(self, other: Self) -> Self;

    /// Computes the four-quadrant arctangent of `self` (`y`) and `other` (`x`).
    fn atan2(self, other: Self) -> Self;
}

#[cfg(feature = "std")]
macro_rules! impl_field_std {
    ($t:ident) => {
        impl ComplexField for $t {
            #[inline]
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }
            #[inline]
            fn abs(self) -> Self {
                <$t>::abs(self)
            }
            #[inline]
            fn sin(self) -> Self {
                <$t>::sin(self)
            }
            #[inline]
            fn cos(self) -> Self {
                <$t>::cos(self)
            }
            #[inline]
            fn sin_cos(self) -> (Self, Self) {
                <$t>::sin_cos(self)
            }
            #[inline]
            fn floor(self) -> Self {
                <$t>::floor(self)
            }
        }

        impl RealField for $t {
            #[inline]
            fn default_epsilon() -> Self {
                <$t>::EPSILON
            }
            #[inline]
            fn pi() -> Self {
                core::$t::consts::PI
            }
            #[inline]
            fn two_pi() -> Self {
                core::$t::consts::TAU
            }
            #[inline]
            fn frac_pi_2() -> Self {
                core::$t::consts::FRAC_PI_2
            }
            #[inline]
            fn frac_pi_4() -> Self {
                core::$t::consts::FRAC_PI_4
            }
            #[inline]
            fn min(self, other: Self) -> Self {
                <$t>::min(self, other)
            }
            #[inline]
            fn max(self, other: Self) -> Self {
                <$t>::max(self, other)
            }
            #[inline]
            fn atan2(self, other: Self) -> Self {
                <$t>::atan2(self, other)
            }
        }
    };
}

#[cfg(feature = "std")]
impl_field_std!(f32);
#[cfg(feature = "std")]
impl_field_std!(f64);

#[cfg(not(feature = "std"))]
mod nostd_impl {
    use super::{ComplexField, RealField};

    #[inline]
    fn abs_f64(x: f64) -> f64 {
        f64::from_bits(x.to_bits() & !(1u64 << 63))
    }

    #[inline]
    fn floor_f64(x: f64) -> f64 {
        if !x.is_finite() || abs_f64(x) >= 4_503_599_627_370_496.0 {
            return x;
        }
        let i = x as i64;
        let f = i as f64;
        if f > x {
            f - 1.0
        } else {
            f
        }
    }

    #[inline]
    fn sqrt_f64(x: f64) -> f64 {
        if x <= 0.0 || x.is_nan() {
            return if x == 0.0 { x } else { f64::NAN };
        }
        if x.is_infinite() {
            return x;
        }
        let mut g = f64::from_bits((x.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
        for _ in 0..6 {
            g = 0.5 * (g + x / g);
        }
        g
    }

    #[inline]
    fn sin_cos_f64(x: f64) -> (f64, f64) {
        let k = floor_f64(x * core::f64::consts::FRAC_2_PI + 0.5);
        let r = x - k * core::f64::consts::FRAC_PI_2;
        let r2 = r * r;
        let s = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362880.0 - r2 / 39916800.0)))));
        let c = 1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0 + r2 * (1.0 / 40320.0 - r2 / 3628800.0))));
        match (k as i64) & 3 {
            0 => (s, c),
            1 => (c, -s),
            2 => (-s, -c),
            _ => (-c, s),
        }
    }

    #[inline]
    fn atan_f64(z: f64) -> f64 {
        let abs_z = abs_f64(z);
        let neg = z < 0.0;
        let (x, invert) = if abs_z > 1.0 { (1.0 / abs_z, true) } else { (abs_z, false) };
        let (t, shift) = if x > 0.267_949_192_431_122_7 {
            let s3 = 1.732_050_807_568_877_2;
            ((s3 * x - 1.0) / (s3 + x), core::f64::consts::FRAC_PI_6)
        } else {
            (x, 0.0)
        };
        let t2 = t * t;
        let poly = t * (1.0 + t2 * (-1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (-1.0 / 7.0 + t2 * (1.0 / 9.0 - t2 / 11.0)))));
        let mut res = shift + poly;
        if invert {
            res = core::f64::consts::FRAC_PI_2 - res;
        }
        if neg { -res } else { res }
    }

    #[inline]
    fn atan2_f64(y: f64, x: f64) -> f64 {
        if x > 0.0 {
            atan_f64(y / x)
        } else if x < 0.0 {
            if y >= 0.0 {
                atan_f64(y / x) + core::f64::consts::PI
            } else {
                atan_f64(y / x) - core::f64::consts::PI
            }
        } else if y > 0.0 {
            core::f64::consts::FRAC_PI_2
        } else if y < 0.0 {
            -core::f64::consts::FRAC_PI_2
        } else {
            0.0
        }
    }

    impl ComplexField for f32 {
        #[inline]
        fn sqrt(self) -> Self { sqrt_f64(self as f64) as f32 }
        #[inline]
        fn abs(self) -> Self { f32::from_bits(self.to_bits() & !(1u32 << 31)) }
        #[inline]
        fn sin(self) -> Self { sin_cos_f64(self as f64).0 as f32 }
        #[inline]
        fn cos(self) -> Self { sin_cos_f64(self as f64).1 as f32 }
        #[inline]
        fn sin_cos(self) -> (Self, Self) {
            let (s, c) = sin_cos_f64(self as f64);
            (s as f32, c as f32)
        }
        #[inline]
        fn floor(self) -> Self { floor_f64(self as f64) as f32 }
    }

    impl RealField for f32 {
        #[inline]
        fn default_epsilon() -> Self { f32::EPSILON }
        #[inline]
        fn pi() -> Self { core::f32::consts::PI }
        #[inline]
        fn two_pi() -> Self { core::f32::consts::TAU }
        #[inline]
        fn frac_pi_2() -> Self { core::f32::consts::FRAC_PI_2 }
        #[inline]
        fn frac_pi_4() -> Self { core::f32::consts::FRAC_PI_4 }
        #[inline]
        fn min(self, other: Self) -> Self { if self < other { self } else { other } }
        #[inline]
        fn max(self, other: Self) -> Self { if self > other { self } else { other } }
        #[inline]
        fn atan2(self, other: Self) -> Self { atan2_f64(self as f64, other as f64) as f32 }
    }

    impl ComplexField for f64 {
        #[inline]
        fn sqrt(self) -> Self { sqrt_f64(self) }
        #[inline]
        fn abs(self) -> Self { abs_f64(self) }
        #[inline]
        fn sin(self) -> Self { sin_cos_f64(self).0 }
        #[inline]
        fn cos(self) -> Self { sin_cos_f64(self).1 }
        #[inline]
        fn sin_cos(self) -> (Self, Self) { sin_cos_f64(self) }
        #[inline]
        fn floor(self) -> Self { floor_f64(self) }
    }

    impl RealField for f64 {
        #[inline]
        fn default_epsilon() -> Self { f64::EPSILON }
        #[inline]
        fn pi() -> Self { core::f64::consts::PI }
        #[inline]
        fn two_pi() -> Self { core::f64::consts::TAU }
        #[inline]
        fn frac_pi_2() -> Self { core::f64::consts::FRAC_PI_2 }
        #[inline]
        fn frac_pi_4() -> Self { core::f64::consts::FRAC_PI_4 }
        #[inline]
        fn min(self, other: Self) -> Self { if self < other { self } else { other } }
        #[inline]
        fn max(self, other: Self) -> Self { if self > other { self } else { other } }
        #[inline]
        fn atan2(self, other: Self) -> Self { atan2_f64(self, other) }
    }
}
