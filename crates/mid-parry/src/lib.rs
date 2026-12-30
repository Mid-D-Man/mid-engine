// Modified by Mid Engine (Apache-2.0): removed `pub extern crate glamx;` re-export (Math Step 4). Re-exported `utils::either_compat` as `either` (Deps Step 2). Replaced `approx`, `num-traits`, and `simba` with compat modules and `mid_math::wide::float` (Deps Step 4). Added opt-in 3D f32 C-ABI `ffi` module (FFI Step 1).
/*!
parry
========

**parry** is a 2 and 3-dimensional geometric library written with
the rust programming language.

*/

#![deny(non_camel_case_types)]
#![deny(unused_parens)]
#![deny(non_upper_case_globals)]
#![deny(unused_results)]
#![deny(unused_qualifications)]
#![warn(missing_docs)]
#![warn(unused_imports)]
#![allow(missing_copy_implementations)]
#![allow(clippy::too_many_arguments)] // Maybe revisit this one later.
#![allow(clippy::module_inception)]
#![allow(clippy::manual_range_contains)] // This usually makes it way more verbose that it could be.
#![allow(clippy::type_complexity)] // Complains about closures that are fairly simple.
#![cfg_attr(feature = "dim2", doc(html_root_url = "https://docs.rs/parry2d"))]
#![cfg_attr(feature = "dim3", doc(html_root_url = "https://docs.rs/parry3d"))]
#![no_std]

#[cfg(all(feature = "simd8", feature = "enhanced-determinism"))]
core::compile_error!(
    "8-lanes SIMD cannot be enabled when the `enhanced-determinism` feature is also enabled because it breaks cross-platform determinism."
);

#[allow(unused_macros)]
macro_rules! array(
    ($callback: expr; SIMD_WIDTH) => {
        {
            #[inline(always)]
            #[allow(dead_code)]
            fn create_arr<T>(callback: impl FnMut(usize) -> T) -> [T; SIMD_WIDTH] {
                // Width-agnostic: `N` is inferred from the `[T; SIMD_WIDTH]` return type,
                // so this covers the 1-, 4-, and 8-lane builds alike.
                core::array::from_fn(callback)
            }

            create_arr($callback)
        }
    }
);

#[cfg(feature = "std")]
extern crate std;

#[cfg(feature = "alloc")]
#[cfg_attr(test, macro_use)]
extern crate alloc;

#[cfg(feature = "serde")]
#[macro_use]
extern crate serde;
pub use crate::utils::approx_compat as approx;
pub use crate::utils::either_compat as either;
pub use crate::utils::num_compat as num;

#[macro_use]
mod macros;

pub mod bounding_volume;
pub mod mass_properties;
pub mod math;
pub mod partitioning;
pub mod query;
pub mod shape;
#[cfg(feature = "alloc")]
pub mod transformation;
pub mod utils;
#[cfg(all(feature = "ffi", feature = "dim3", feature = "f32"))]
pub mod ffi;

mod simd {
    // 8-lane SIMD on x86/x86_64 via `mid_math::wide::float::{f32x8, Mask8}`.
    #[cfg(all(feature = "simd8", feature = "f32", any(target_arch = "x86", target_arch = "x86_64")))]
    pub use mid_math::wide::float::{f32x8 as SimdReal, Mask8 as SimdBool};
    // 4-lane SIMD via `mid_math::wide::float::{f32x4, Mask4}` (SSE2/NEON/WASM/scalar).
    #[cfg(all(feature = "f32", not(all(feature = "simd8", any(target_arch = "x86", target_arch = "x86_64")))))]
    pub use mid_math::wide::float::{f32x4 as SimdReal, Mask4 as SimdBool};

    // Portable 4-lane scalar fallback for `f64` builds (`mid_math::wide::float` covers f32).
    #[cfg(feature = "f64")]
    #[derive(Clone, Copy, Debug)]
    pub struct SimdBool(pub [bool; 4]);

    #[cfg(feature = "f64")]
    #[derive(Clone, Copy, Debug)]
    pub struct SimdReal(pub [f64; 4]);

    #[cfg(feature = "f64")]
    #[allow(dead_code)]
    impl SimdReal {
        #[inline]
        pub fn splat(v: f64) -> Self {
            Self([v; 4])
        }
        #[inline]
        pub fn from_array(a: [f64; 4]) -> Self {
            Self(a)
        }
        #[inline]
        pub fn to_array(self) -> [f64; 4] {
            self.0
        }
        #[inline]
        pub fn blend(mask: SimdBool, if_true: Self, if_false: Self) -> Self {
            Self([
                if mask.0[0] { if_true.0[0] } else { if_false.0[0] },
                if mask.0[1] { if_true.0[1] } else { if_false.0[1] },
                if mask.0[2] { if_true.0[2] } else { if_false.0[2] },
                if mask.0[3] { if_true.0[3] } else { if_false.0[3] },
            ])
        }
    }

    /// The number of lanes of a SIMD number.
    #[cfg(all(feature = "simd8", feature = "f32", any(target_arch = "x86", target_arch = "x86_64")))]
    pub const SIMD_WIDTH: usize = 8;
    /// SIMD_WIDTH - 1
    #[cfg(all(feature = "simd8", feature = "f32", any(target_arch = "x86", target_arch = "x86_64")))]
    pub const SIMD_LAST_INDEX: usize = 7;

    /// The number of lanes of a SIMD number.
    #[cfg(not(all(feature = "simd8", feature = "f32", any(target_arch = "x86", target_arch = "x86_64"))))]
    pub const SIMD_WIDTH: usize = 4;
    /// SIMD_WIDTH - 1
    #[cfg(not(all(feature = "simd8", feature = "f32", any(target_arch = "x86", target_arch = "x86_64"))))]
    pub const SIMD_LAST_INDEX: usize = 3;
}
