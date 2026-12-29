// Modified by Mid Engine (Apache-2.0): Added `mid_bitflags!`, `log_debug!`, and `log_warn!` macros (Deps Step 3). Added `relative_eq!`, `assert_relative_eq!`, and `ulps_eq!` macros (Deps Step 4). Fixed E0790 by calling `default_*_for(left_val)` helpers (Deps Step 4 fix v1).
/// Inner implementation of [`for_each_dim!`]. A tt-muncher that replaces every
/// occurrence of the sentinel `[ii]` in the token stream with `.$f` (i.e. `.x`,
/// `.y`, or `.z`) for the current dimension.
#[doc(hidden)]
macro_rules! for_each_dim_inner {
    // Base case: no more input tokens, emit accumulated output.
    ($f:ident [$($out:tt)*]) => { $($out)* };

    // Match the [ii] sentinel and replace with .field_name.
    ($f:ident [$($out:tt)*] [ii] $($rest:tt)*) => {
        for_each_dim_inner!($f [$($out)* . $f] $($rest)*)
    };

    // Recurse into `{ }` delimited groups.
    ($f:ident [$($out:tt)*] { $($inner:tt)* } $($rest:tt)*) => {
        for_each_dim_inner!($f [$($out)* { for_each_dim_inner!($f [] $($inner)*) }] $($rest)*)
    };

    // Recurse into `( )` delimited groups.
    ($f:ident [$($out:tt)*] ( $($inner:tt)* ) $($rest:tt)*) => {
        for_each_dim_inner!($f [$($out)* ( for_each_dim_inner!($f [] $($inner)*) )] $($rest)*)
    };

    // Recurse into `[ ]` delimited groups (general case, NOT [ii]).
    ($f:ident [$($out:tt)*] [ $($inner:tt)* ] $($rest:tt)*) => {
        for_each_dim_inner!($f [$($out)* [ for_each_dim_inner!($f [] $($inner)*) ]] $($rest)*)
    };

    // Pass through any other token unchanged.
    ($f:ident [$($out:tt)*] $other:tt $($rest:tt)*) => {
        for_each_dim_inner!($f [$($out)* $other] $($rest)*)
    };
}

/// Unrolls a loop over spatial dimensions (2 or 3 depending on features),
/// replacing occurrences of the sentinel `[ii]` with direct field access
/// (`.x`, `.y`, `.z`) on glam vectors. This avoids bracket indexing which
/// is not supported on SPIR-V targets.
///
/// # Usage
///
/// Basic form — every `[ii]` in the body is replaced with `.x`, `.y`, `.z`
/// in successive unrolled iterations:
/// ```ignore
/// for_each_dim! {
///     min[ii] = a[ii].min(b[ii]);
/// }
/// // Expands to:
/// //   min.x = a.x.min(b.x);
/// //   min.y = a.y.min(b.y);
/// //   min.z = a.z.min(b.z);  // only in 3D
/// ```
///
/// With a dimension index (provided as a `const usize`):
/// ```ignore
/// for_each_dim! { i =>
///     if mask & (1 << i) != 0 {
///         result[ii] = -result[ii];
///     }
/// }
/// ```
///
/// # Limitations
///
/// - The sentinel `[ii]` is replaced **everywhere** it appears in the body,
///   so avoid using `[ii]` for other purposes inside the macro.
macro_rules! for_each_dim {
    ($i:ident => $($body:tt)*) => {{
        #[cfg(feature = "dim2")]
        {
            { const $i: usize = 0; for_each_dim_inner!(x [] $($body)*); }
            { const $i: usize = 1; for_each_dim_inner!(y [] $($body)*); }
        }
        #[cfg(feature = "dim3")]
        {
            { const $i: usize = 0; for_each_dim_inner!(x [] $($body)*); }
            { const $i: usize = 1; for_each_dim_inner!(y [] $($body)*); }
            { const $i: usize = 2; for_each_dim_inner!(z [] $($body)*); }
        }
    }};
    ($($body:tt)*) => {{
        #[cfg(feature = "dim2")]
        {
            for_each_dim_inner!(x [] $($body)*);
            for_each_dim_inner!(y [] $($body)*);
        }
        #[cfg(feature = "dim3")]
        {
            for_each_dim_inner!(x [] $($body)*);
            for_each_dim_inner!(y [] $($body)*);
            for_each_dim_inner!(z [] $($body)*);
        }
    }};
}

/// Defines `bitflags`-compatible constants, methods, and bitwise operators
/// on an existing tuple struct (`struct Flags(u8 | u16 | u32 | u64)`) with
/// zero external dependencies and no `unsafe`.
#[allow(unused_macros)]
macro_rules! mid_bitflags {
    (
        $(#[doc = $impl_doc:literal])*
        impl $name:ident: $repr:ty {
            $(
                $(#[doc = $doc:literal])*
                $(#[cfg($cfg:meta)])*
                const $flag:ident = $value:expr;
            )*
        }
    ) => {
        impl $name {
            $(
                $(#[doc = $doc])*
                $(#[cfg($cfg)])*
                pub const $flag: Self = Self($value);
            )*

            /// Returns an empty set of flags.
            #[inline]
            #[allow(dead_code)]
            pub const fn empty() -> Self {
                Self(0)
            }

            /// Returns the set containing all defined flags.
            #[inline]
            #[allow(dead_code)]
            pub const fn all() -> Self {
                let mut bits: $repr = 0;
                $(
                    $(#[cfg($cfg)])*
                    {
                        bits |= Self::$flag.0;
                    }
                )*
                Self(bits)
            }

            /// Returns the raw underlying bits.
            #[inline]
            #[allow(dead_code)]
            pub const fn bits(&self) -> $repr {
                self.0
            }

            /// Converts from raw bits, returning `None` if unknown bits are set.
            #[inline]
            #[allow(dead_code)]
            pub const fn from_bits(bits: $repr) -> Option<Self> {
                if (bits & !Self::all().0) == 0 {
                    Some(Self(bits))
                } else {
                    None
                }
            }

            /// Converts from raw bits, truncating any unknown bits.
            #[inline]
            #[allow(dead_code)]
            pub const fn from_bits_truncate(bits: $repr) -> Self {
                Self(bits & Self::all().0)
            }

            /// Converts from raw bits without truncating unknown bits.
            #[inline]
            #[allow(dead_code)]
            pub const fn from_bits_retain(bits: $repr) -> Self {
                Self(bits)
            }

            /// Returns `true` if no flags are currently stored.
            #[inline]
            #[allow(dead_code)]
            pub const fn is_empty(&self) -> bool {
                self.0 == 0
            }

            /// Returns `true` if all defined flags are currently stored.
            #[inline]
            #[allow(dead_code)]
            pub const fn is_all(&self) -> bool {
                (self.0 & Self::all().0) == Self::all().0
            }

            /// Returns `true` if all of the flags in `other` are contained within `self`.
            #[inline]
            #[allow(dead_code)]
            pub const fn contains(&self, other: Self) -> bool {
                (self.0 & other.0) == other.0
            }

            /// Returns `true` if there are flags common to both `self` and `other`.
            #[inline]
            #[allow(dead_code)]
            pub const fn intersects(&self, other: Self) -> bool {
                (self.0 & other.0) != 0
            }

            /// Inserts the specified flags in-place.
            #[inline]
            #[allow(dead_code)]
            pub fn insert(&mut self, other: Self) {
                self.0 |= other.0;
            }

            /// Removes the specified flags in-place.
            #[inline]
            #[allow(dead_code)]
            pub fn remove(&mut self, other: Self) {
                self.0 &= !other.0;
            }

            /// Toggles the specified flags in-place.
            #[inline]
            #[allow(dead_code)]
            pub fn toggle(&mut self, other: Self) {
                self.0 ^= other.0;
            }

            /// Inserts or removes the specified flags depending on `value`.
            #[inline]
            #[allow(dead_code)]
            pub fn set(&mut self, other: Self, value: bool) {
                if value {
                    self.insert(other);
                } else {
                    self.remove(other);
                }
            }
        }

        impl core::ops::BitOr for $name {
            type Output = Self;
            #[inline]
            fn bitor(self, rhs: Self) -> Self {
                Self(self.0 | rhs.0)
            }
        }

        impl core::ops::BitOrAssign for $name {
            #[inline]
            fn bitor_assign(&mut self, rhs: Self) {
                self.0 |= rhs.0;
            }
        }

        impl core::ops::BitAnd for $name {
            type Output = Self;
            #[inline]
            fn bitand(self, rhs: Self) -> Self {
                Self(self.0 & rhs.0)
            }
        }

        impl core::ops::BitAndAssign for $name {
            #[inline]
            fn bitand_assign(&mut self, rhs: Self) {
                self.0 &= rhs.0;
            }
        }

        impl core::ops::BitXor for $name {
            type Output = Self;
            #[inline]
            fn bitxor(self, rhs: Self) -> Self {
                Self(self.0 ^ rhs.0)
            }
        }

        impl core::ops::BitXorAssign for $name {
            #[inline]
            fn bitxor_assign(&mut self, rhs: Self) {
                self.0 ^= rhs.0;
            }
        }

        impl core::ops::Sub for $name {
            type Output = Self;
            #[inline]
            fn sub(self, rhs: Self) -> Self {
                Self(self.0 & !rhs.0)
            }
        }

        impl core::ops::SubAssign for $name {
            #[inline]
            fn sub_assign(&mut self, rhs: Self) {
                self.0 &= !rhs.0;
            }
        }

        impl core::ops::Not for $name {
            type Output = Self;
            #[inline]
            fn not(self) -> Self {
                Self(Self::all().0 & !self.0)
            }
        }
    };
}

/// Zero-dependency no-op debug log macro replacing `log::debug!`.
#[allow(unused_macros)]
macro_rules! log_debug {
    ($($arg:tt)*) => {
        if false {
            let _ = format_args!($($arg)*);
        }
    };
}

/// Zero-dependency no-op warning log macro replacing `log::warn!`.
#[allow(unused_macros)]
macro_rules! log_warn {
    ($($arg:tt)*) => {
        if false {
            let _ = format_args!($($arg)*);
        }
    };
}

/// Zero-dependency replacement for `approx::relative_eq!`.
#[allow(unused_macros)]
macro_rules! relative_eq {
    ($left:expr, $right:expr $(,)?) => {{
        match (&($left), &($right)) {
            (left_val, right_val) => {
                crate::approx::RelativeEq::relative_eq(
                    left_val,
                    right_val,
                    crate::approx::default_epsilon_for(left_val),
                    crate::approx::default_max_relative_for(left_val),
                )
            }
        }
    }};
    ($left:expr, $right:expr, epsilon = $eps:expr $(,)?) => {{
        match (&($left), &($right)) {
            (left_val, right_val) => {
                crate::approx::RelativeEq::relative_eq(
                    left_val,
                    right_val,
                    $eps,
                    crate::approx::default_max_relative_for(left_val),
                )
            }
        }
    }};
    ($left:expr, $right:expr, max_relative = $max_rel:expr $(,)?) => {{
        match (&($left), &($right)) {
            (left_val, right_val) => {
                crate::approx::RelativeEq::relative_eq(
                    left_val,
                    right_val,
                    crate::approx::default_epsilon_for(left_val),
                    $max_rel,
                )
            }
        }
    }};
    ($left:expr, $right:expr, epsilon = $eps:expr, max_relative = $max_rel:expr $(,)?) => {{
        match (&($left), &($right)) {
            (left_val, right_val) => {
                crate::approx::RelativeEq::relative_eq(left_val, right_val, $eps, $max_rel)
            }
        }
    }};
}

/// Zero-dependency replacement for `approx::assert_relative_eq!`.
#[allow(unused_macros)]
macro_rules! assert_relative_eq {
    ($left:expr, $right:expr $(, $($rest:tt)*)?) => {{
        match (&($left), &($right)) {
            (left_val, right_val) => {
                if !relative_eq!(*left_val, *right_val $(, $($rest)*)?) {
                    panic!(
                        "assert_relative_eq! failed: left = {:?}, right = {:?}",
                        left_val, right_val
                    );
                }
            }
        }
    }};
}

/// Zero-dependency replacement for `approx::ulps_eq!`.
#[allow(unused_macros)]
macro_rules! ulps_eq {
    ($left:expr, $right:expr $(,)?) => {{
        match (&($left), &($right)) {
            (left_val, right_val) => {
                crate::approx::UlpsEq::ulps_eq(
                    left_val,
                    right_val,
                    crate::approx::default_epsilon_for(left_val),
                    crate::approx::default_max_ulps_for(left_val),
                )
            }
        }
    }};
    ($left:expr, $right:expr, epsilon = $eps:expr $(,)?) => {{
        match (&($left), &($right)) {
            (left_val, right_val) => {
                crate::approx::UlpsEq::ulps_eq(
                    left_val,
                    right_val,
                    $eps,
                    crate::approx::default_max_ulps_for(left_val),
                )
            }
        }
    }};
    ($left:expr, $right:expr, max_ulps = $max_ulps:expr $(,)?) => {{
        match (&($left), &($right)) {
            (left_val, right_val) => {
                crate::approx::UlpsEq::ulps_eq(
                    left_val,
                    right_val,
                    crate::approx::default_epsilon_for(left_val),
                    $max_ulps,
                )
            }
        }
    }};
    ($left:expr, $right:expr, epsilon = $eps:expr, max_ulps = $max_ulps:expr $(,)?) => {{
        match (&($left), &($right)) {
            (left_val, right_val) => {
                crate::approx::UlpsEq::ulps_eq(left_val, right_val, $eps, $max_ulps)
            }
        }
    }};
}
