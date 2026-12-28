// Modified by Mid Engine (Apache-2.0): re-export `SymmetricEigen2` directly from `mid_math` (Math Step 4).
//! Re-export of `SymmetricEigen2` from `mid_math`.

#[cfg(feature = "f32")]
pub use mid_math::SymmetricEigen2;

#[cfg(feature = "f64")]
pub use mid_math::DSymmetricEigen2 as SymmetricEigen2;
