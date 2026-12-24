// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "math/real.rs"
// ============================================================================
// crates/mid-physics/src/math/real.rs
//! Numeric precision seam for `mid-physics`.
//!
//! Default gameplay physics runs in `f32` (matching `mid-math`'s fast SIMD
//! backends and `armv7` scalar budget on the Galaxy A13). Large-world scenes
//! shift coordinates at the `mid-ecs` boundary using `DVec3::to_view_relative`
//! (`GlobalTransformLWC`), keeping solver arithmetic small and jitter-free.
//!
//! When M3 enables fixed-point rollback multiplayer, implement [`Real`] for
//! `mid_math::fixed::Fixed16` (or `Fixed12`) once deterministic integer
//! `sqrt`, `sin`/`cos`, `FixedQuat`, and `FixedMat3` helpers land in
//! `mid-math::fixed`.

use core::ops::{Add, Div, Mul, Neg, Sub};

/// Minimal scalar trait mirroring `mid-ui`'s `f32`/`f64` parity seam.
pub trait Real:
    Copy
    + PartialEq
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + Default
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    const HALF: Self;

    fn from_f32(v: f32) -> Self;
    fn to_f32(self) -> f32;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    fn clamp(self, lo: Self, hi: Self) -> Self;
}

impl Real for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const HALF: Self = 0.5;

    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
    #[inline(always)]
    fn abs(self) -> Self {
        f32::abs(self)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        f32::min(self, other)
    }
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        f32::max(self, other)
    }
    #[inline(always)]
    fn clamp(self, lo: Self, hi: Self) -> Self {
        f32::clamp(self, lo, hi)
    }
}

impl Real for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const HALF: Self = 0.5;

    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v as f64
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline(always)]
    fn abs(self) -> Self {
        f64::abs(self)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        f64::min(self, other)
    }
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        f64::max(self, other)
    }
    #[inline(always)]
    fn clamp(self, lo: Self, hi: Self) -> Self {
        f64::clamp(self, lo, hi)
    }
}

/// Converts a large-world `f64` coordinate into local `f32` simulation space
/// relative to `origin` using `mid_math::DVec3::to_view_relative`.
#[inline]
pub fn world_to_sim_origin(world_pos: mid_math::DVec3, sim_origin: mid_math::DVec3) -> mid_math::Vec3 {
    world_pos.to_view_relative(sim_origin)
}

/// Active scalar precision used by the default M1 solver core.
/// Switch to a `mid_math::fixed` type in M3 once deterministic integer math
/// (`sqrt`, trig, `FixedQuat`, `FixedMat3`) lands.
pub type SimScalar = f32;
