// Modified by Mid Engine (Apache-2.0): re-export `SymmetricEigen3` directly from `mid_math` (Math Step 4).
//! Re-export of `SymmetricEigen3` from `mid_math`.

#[cfg(feature = "f32")]
pub use mid_math::SymmetricEigen3;

#[cfg(feature = "f64")]
pub use mid_math::DSymmetricEigen3 as SymmetricEigen3;
