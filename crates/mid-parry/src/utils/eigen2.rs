// Modified by Mid Engine (Apache-2.0): re-export `SymmetricEigen2` from `mid_math_seam` under `std`.
//! Re-export of `SymmetricEigen2` from `mid_math_seam` (with `glamx` fallback for `no_std`).

#[cfg(all(feature = "f32", feature = "std"))]
pub use crate::math::mid_math_seam::SymmetricEigen2;
#[cfg(all(feature = "f32", not(feature = "std")))]
pub use glamx::SymmetricEigen2;

#[cfg(all(feature = "f64", feature = "std"))]
pub use crate::math::mid_math_seam::DSymmetricEigen2 as SymmetricEigen2;
#[cfg(all(feature = "f64", not(feature = "std")))]
pub use glamx::DSymmetricEigen2 as SymmetricEigen2;
