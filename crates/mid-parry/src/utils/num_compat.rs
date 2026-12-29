// Modified by Mid Engine (Apache-2.0): zero-dependency `num-traits` replacement (Deps Step 4). Dropped `'static` bounds on `AsPrimitive<T>` to fix E0310 (Deps Step 4 fix v1).
//! Minimal `num-traits` compatibility layer with zero external dependencies.

/// Defines an additive identity element for `Self`.
pub trait Zero: Sized {
    /// Returns the additive identity element (`0`).
    fn zero() -> Self;

    /// Returns `true` if `self` is equal to the additive identity.
    fn is_zero(&self) -> bool;
}

/// Defines a multiplicative identity element for `Self`.
pub trait One: Sized {
    /// Returns the multiplicative identity element (`1`).
    fn one() -> Self;
}

/// Numbers with upper and lower bounds.
pub trait Bounded {
    /// Returns the smallest finite value representable by this type.
    fn min_value() -> Self;

    /// Returns the largest finite value representable by this type.
    fn max_value() -> Self;
}

/// Lossless or `as`-cast numeric conversion matching `num_traits::AsPrimitive`.
pub trait AsPrimitive<T>: Copy
where
    T: Copy,
{
    /// Converts `self` to `T` using the `as` operator.
    fn as_(self) -> T;
}

/// Converts integer values to `Self` (matching `num_traits::FromPrimitive`).
pub trait FromPrimitive: Sized {
    /// Converts an `i64` to return an optional value of this type.
    fn from_i64(n: i64) -> Option<Self>;

    /// Converts a `u64` to return an optional value of this type.
    fn from_u64(n: u64) -> Option<Self>;
}

/// Minimal `num_traits::float::FloatCore` compatibility module.
pub mod float {
    /// Core floating-point decoding trait matching `num_traits::float::FloatCore`.
    pub trait FloatCore: Copy {
        /// Returns `(mantissa, exponent, sign)` such that `self == sign * mantissa * 2^exponent`.
        fn integer_decode(self) -> (u64, i16, i8);
    }

    impl FloatCore for f32 {
        #[inline]
        fn integer_decode(self) -> (u64, i16, i8) {
            let bits = self.to_bits();
            let sign: i8 = if bits >> 31 == 0 { 1 } else { -1 };
            let mut exponent: i16 = ((bits >> 23) & 0xff) as i16;
            let mantissa = if exponent == 0 {
                (bits & 0x7f_ffff) << 1
            } else {
                (bits & 0x7f_ffff) | 0x80_0000
            };
            exponent -= 127 + 23;
            (mantissa as u64, exponent, sign)
        }
    }

    impl FloatCore for f64 {
        #[inline]
        fn integer_decode(self) -> (u64, i16, i8) {
            let bits = self.to_bits();
            let sign: i8 = if bits >> 63 == 0 { 1 } else { -1 };
            let mut exponent: i16 = ((bits >> 52) & 0x7ff) as i16;
            let mantissa = if exponent == 0 {
                (bits & 0x000f_ffff_ffff_ffff) << 1
            } else {
                (bits & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000
            };
            exponent -= 1023 + 52;
            (mantissa, exponent, sign)
        }
    }
}

macro_rules! impl_int_traits {
    ($($t:ty),+ $(,)?) => {
        $(
            impl Zero for $t {
                #[inline]
                fn zero() -> Self {
                    0
                }
                #[inline]
                fn is_zero(&self) -> bool {
                    *self == 0
                }
            }

            impl One for $t {
                #[inline]
                fn one() -> Self {
                    1
                }
            }

            impl Bounded for $t {
                #[inline]
                fn min_value() -> Self {
                    <$t>::MIN
                }
                #[inline]
                fn max_value() -> Self {
                    <$t>::MAX
                }
            }
        )+
    };
}

impl_int_traits!(i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);

macro_rules! impl_float_traits {
    ($($t:ty),+ $(,)?) => {
        $(
            impl Zero for $t {
                #[inline]
                fn zero() -> Self {
                    0.0
                }
                #[inline]
                fn is_zero(&self) -> bool {
                    *self == 0.0
                }
            }

            impl One for $t {
                #[inline]
                fn one() -> Self {
                    1.0
                }
            }

            impl Bounded for $t {
                #[inline]
                fn min_value() -> Self {
                    <$t>::MIN
                }
                #[inline]
                fn max_value() -> Self {
                    <$t>::MAX
                }
            }
        )+
    };
}

impl_float_traits!(f32, f64);

macro_rules! impl_as_primitive {
    ($src:ty => $($dst:ty),+ $(,)?) => {
        $(
            impl AsPrimitive<$dst> for $src {
                #[inline]
                fn as_(self) -> $dst {
                    self as $dst
                }
            }
        )+
    };
}

impl_as_primitive!(f32 => f32, f64, i32, i64, u32, u64, usize, isize);
impl_as_primitive!(f64 => f32, f64, i32, i64, u32, u64, usize, isize);
impl_as_primitive!(i32 => f32, f64, i32, i64, u32, u64, usize, isize);
impl_as_primitive!(i64 => f32, f64, i32, i64, u32, u64, usize, isize);
impl_as_primitive!(u32 => f32, f64, i32, i64, u32, u64, usize, isize);
impl_as_primitive!(u64 => f32, f64, i32, i64, u32, u64, usize, isize);
impl_as_primitive!(usize => f32, f64, i32, i64, u32, u64, usize, isize);
impl_as_primitive!(isize => f32, f64, i32, i64, u32, u64, usize, isize);
