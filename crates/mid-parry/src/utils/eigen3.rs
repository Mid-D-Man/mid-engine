// Modified by Mid Engine (Apache-2.0): re-export `SymmetricEigen3` from `mid_math_seam` under `std`.
//! Re-export of `SymmetricEigen3` from `mid_math_seam` (with `glamx` fallback for `no_std`).

#[cfg(all(feature = "f32", feature = "std"))]
pub use crate::math::mid_math_seam::SymmetricEigen3;
#[cfg(all(feature = "f32", not(feature = "std")))]
pub use glamx::SymmetricEigen3;

#[cfg(all(feature = "f64", feature = "std"))]
pub use crate::math::mid_math_seam::DSymmetricEigen3 as SymmetricEigen3;
#[cfg(all(feature = "f64", not(feature = "std")))]
pub use glamx::DSymmetricEigen3 as SymmetricEigen3;
