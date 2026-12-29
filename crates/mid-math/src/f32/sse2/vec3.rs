// crates/mid-math/src/f32/sse2/vec3.rs


use core::ops::{Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign};

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::sse2::{dot3, dot3_in_x, dot3_into_m128, m128_abs, rsqrt_nr};
use crate::f32::sse2::vec4::Vec4;
use crate::f32::vec2::Vec2;
use crate::EPSILON;
use crate::impl_vec3_deref;
use crate::BVec3;

#[repr(C)]
union UnionCast {
    f: [f32; 4],
    v: Vec3,
}

/// 3-dimensional vector. 16 bytes, 16-byte aligned. Backed by __m128.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Vec3(pub(crate) __m128);

impl_vec3_deref!(Vec3);

impl Vec3 {
    pub const ZERO:  Self = unsafe { UnionCast { f: [ 0.0,  0.0,  0.0, 0.0] }.v };
    pub const ONE:   Self = unsafe { UnionCast { f: [ 1.0,  1.0,  1.0, 0.0] }.v };
    pub const X:     Self = unsafe { UnionCast { f: [ 1.0,  0.0,  0.0, 0.0] }.v };
    pub const Y:     Self = unsafe { UnionCast { f: [ 0.0,  1.0,  0.0, 0.0] }.v };
    pub const Z:     Self = unsafe { UnionCast { f: [ 0.0,  0.0,  1.0, 0.0] }.v };
    pub const NEG_X: Self = unsafe { UnionCast { f: [-1.0,  0.0,  0.0, 0.0] }.v };
    pub const NEG_Y: Self = unsafe { UnionCast { f: [ 0.0, -1.0,  0.0, 0.0] }.v };
    pub const NEG_ONE:      Self = unsafe { UnionCast { f: [-1.0, -1.0, -1.0, 0.0] }.v };
    pub const NEG_Z:        Self = unsafe { UnionCast { f: [ 0.0,  0.0, -1.0, 0.0] }.v };
    pub const MIN:          Self = unsafe { UnionCast { f: [f32::MIN, f32::MIN, f32::MIN, 0.0] }.v };
    pub const MAX:          Self = unsafe { UnionCast { f: [f32::MAX, f32::MAX, f32::MAX, 0.0] }.v };
    pub const NAN:          Self = unsafe { UnionCast { f: [f32::NAN, f32::NAN, f32::NAN, f32::NAN] }.v };
    pub const INFINITY:     Self = unsafe { UnionCast { f: [f32::INFINITY, f32::INFINITY, f32::INFINITY, 0.0] }.v };
    pub const NEG_INFINITY: Self = unsafe { UnionCast { f: [f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0] }.v };

    #[inline(always)]
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self(unsafe { _mm_set_ps(0.0, z, y, x) })
    }

    #[inline(always)]
    pub fn splat(v: f32) -> Self {
        Self(unsafe { _mm_set_ps(0.0, v, v, v) })
    }

    #[inline(always)] pub fn from_array(a: [f32; 3]) -> Self { Self::new(a[0], a[1], a[2]) }
    #[inline(always)] pub fn to_array(self) -> [f32; 3] { [self.x, self.y, self.z] }
    #[inline(always)] pub fn map<F: Fn(f32) -> f32>(self, f: F) -> Self { Self::new(f(self.x), f(self.y), f(self.z)) }

    #[inline(always)]
    pub fn extend(self, w: f32) -> Vec4 {
        Vec4(unsafe { _mm_set_ps(w, self.z, self.y, self.x) })
    }

    #[inline(always)]
    pub fn truncate(self) -> Vec2 { Vec2::new(self.x, self.y) }
    #[inline(always)]
    pub fn as_ivec3(self) -> crate::IVec3 {
        crate::IVec3::new(self.x as i32, self.y as i32, self.z as i32)
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f32 {
        unsafe { dot3(self.0, rhs.0) }
    }

    #[inline]
    pub fn dot_into_vec(self, rhs: Self) -> Self {
        Self(unsafe { dot3_into_m128(self.0, rhs.0) })
    }

    /// SSE2 baseline: 2 muls + 1 sub. AVX+FMA override lives in
    /// `avx/vec3.rs` — fuses into 1 mul + 1 fmsub.
    #[cfg(not(all(target_feature = "avx", target_feature = "fma")))]
    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        unsafe {
            let a_yzx = _mm_shuffle_ps::<0b00_00_10_01>(self.0, self.0);
            let b_zxy = _mm_shuffle_ps::<0b00_01_00_10>(rhs.0,  rhs.0);
            let a_zxy = _mm_shuffle_ps::<0b00_01_00_10>(self.0, self.0);
            let b_yzx = _mm_shuffle_ps::<0b00_00_10_01>(rhs.0,  rhs.0);
            Self(_mm_sub_ps(
                _mm_mul_ps(a_yzx, b_zxy),
                _mm_mul_ps(a_zxy, b_yzx),
            ))
        }
    }

    #[inline] pub fn length_sq(self) -> f32 { self.dot(self) }
    /// Alias for [`Self::length_sq`] matching `glam`/`glamx` naming.
    #[inline] pub fn length_squared(self) -> f32 { self.length_sq() }

    #[inline]
    pub fn length(self) -> f32 {
        unsafe {
            let dot = dot3_in_x(self.0, self.0);
            _mm_cvtss_f32(_mm_sqrt_ps(dot))
        }
    }

    #[inline]
    pub fn length_recip(self) -> f32 {
        unsafe {
            let dot = dot3_in_x(self.0, self.0);
            _mm_cvtss_f32(_mm_div_ps(Self::ONE.0, _mm_sqrt_ps(dot)))
        }
    }

    /// Normalize to unit length.
    ///
    /// **Undefined (NaN in practice) for zero-length input.**
    /// Use [`Self::normalize_or_zero()`] for safe behaviour.
    ///
    /// OPT-3 (Build 7): removed the zero-guard mask (cmpgt + andps), matching
    /// glam's `normalize()` contract. The mask saved nothing on non-zero inputs
    /// but cost 2 SSE ops on every call, explaining the remaining gap vs glam.
    #[inline]
    pub fn normalize(self) -> Self {
        unsafe {
            let dot     = dot3_into_m128(self.0, self.0);
            let inv_len = rsqrt_nr(dot);
            Self(_mm_mul_ps(self.0, inv_len))
        }
    }

    #[inline]
    pub fn try_normalize(self) -> Option<Self> {
        let rcp = self.length_recip();
        if rcp.is_finite() && rcp > 0.0 { Some(self * rcp) } else { None }
    }

    #[inline] pub fn normalize_or(self, fallback: Self) -> Self { self.try_normalize().unwrap_or(fallback) }
    #[inline] pub fn normalize_or_zero(self) -> Self { self.normalize_or(Self::ZERO) }
    /// Normalizes `self` and returns `(normalized, length)`.
    /// Returns `(Self::ZERO, 0.0)` if the length is below `EPSILON`.
    #[inline]
    pub fn normalize_and_length(self) -> (Self, f32) {
        let l = self.length();
        if l < EPSILON { (Self::ZERO, 0.0) } else { (self / l, l) }
    }
    /// Index (0-2) of the minimum component.
    #[inline]
    pub fn min_position(self) -> usize {
        if self.x <= self.y && self.x <= self.z { 0 } else if self.y <= self.z { 1 } else { 2 }
    }
    /// Index (0-2) of the maximum component.
    #[inline]
    pub fn max_position(self) -> usize {
        if self.x >= self.y && self.x >= self.z { 0 } else if self.y >= self.z { 1 } else { 2 }
    }
    #[inline(always)] pub fn signum(self) -> Self { Self::new(self.x.signum(), self.y.signum(), self.z.signum()) }
    #[inline]
    pub fn sin_cos(self) -> (Self, Self) {
        let (sx, cx) = self.x.sin_cos();
        let (sy, cy) = self.y.sin_cos();
        let (sz, cz) = self.z.sin_cos();
        (Self::new(sx, sy, sz), Self::new(cx, cy, cz))
    }
    #[inline] pub fn is_normalized(self) -> bool { (self.length_sq() - 1.0).abs() <= 2e-4 }

    #[inline]
    pub fn lerp(self, rhs: Self, t: f32) -> Self {
        unsafe {
            let tt = _mm_set1_ps(t);
            Self(_mm_add_ps(self.0, _mm_mul_ps(_mm_sub_ps(rhs.0, self.0), tt)))
        }
    }

    #[inline] pub fn reflect(self, n: Self) -> Self { self - n * (2.0 * self.dot(n)) }
    #[inline] pub fn distance(self, rhs: Self) -> f32 { (self - rhs).length() }
    #[inline] pub fn distance_sq(self, rhs: Self) -> f32 { (self - rhs).length_sq() }
    /// Alias for [`Self::distance_sq`] matching `glam`/`glamx` naming.
    #[inline] pub fn distance_squared(self, rhs: Self) -> f32 { self.distance_sq(rhs) }

    #[inline] pub fn min(self, rhs: Self) -> Self { Self(unsafe { _mm_min_ps(self.0, rhs.0) }) }
    #[inline] pub fn max(self, rhs: Self) -> Self { Self(unsafe { _mm_max_ps(self.0, rhs.0) }) }
    #[inline] pub fn clamp(self, lo: Self, hi: Self) -> Self { self.max(lo).min(hi) }
    #[inline] pub fn abs(self) -> Self { Self(unsafe { m128_abs(self.0) }) }
    #[inline(always)] pub fn floor(self) -> Self { Self::new(self.x.floor(), self.y.floor(), self.z.floor()) }
    #[inline(always)] pub fn ceil(self)  -> Self { Self::new(self.x.ceil(),  self.y.ceil(),  self.z.ceil()) }
    #[inline(always)] pub fn round(self) -> Self { Self::new(self.x.round(), self.y.round(), self.z.round()) }
    /// Minimum of lanes `x`, `y`, `z` (padding lane 3 is ignored so this is
    /// safe on `BvhNodeSimd` values transmuted from `mid_parry::partitioning::BvhNode`).
    #[inline(always)] pub fn min_element(self) -> f32 { self.x.min(self.y).min(self.z) }
    /// Maximum of lanes `x`, `y`, `z` (padding lane 3 is ignored so this is
    /// safe on `BvhNodeSimd` values transmuted from `mid_parry::partitioning::BvhNode`).
    #[inline(always)] pub fn max_element(self) -> f32 { self.x.max(self.y).max(self.z) }
    #[inline(always)] pub fn cmpge(self, r: Self) -> BVec3 { BVec3::new(self.x >= r.x, self.y >= r.y, self.z >= r.z) }
    #[inline(always)] pub fn cmpgt(self, r: Self) -> BVec3 { BVec3::new(self.x >  r.x, self.y >  r.y, self.z >  r.z) }
    #[inline(always)] pub fn cmple(self, r: Self) -> BVec3 { BVec3::new(self.x <= r.x, self.y <= r.y, self.z <= r.z) }
    #[inline(always)] pub fn cmplt(self, r: Self) -> BVec3 { BVec3::new(self.x <  r.x, self.y <  r.y, self.z <  r.z) }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    #[inline]
    pub fn is_nan(self) -> bool {
        self.x.is_nan() || self.y.is_nan() || self.z.is_nan()
    }

    #[inline]
    pub fn approx_eq(self, rhs: Self) -> bool {
        (self - rhs).abs().length_sq() < EPSILON * EPSILON
    }

    #[inline]
    pub fn abs_diff_eq(self, rhs: Self, max_abs_diff: f32) -> bool {
        (self.x - rhs.x).abs() < max_abs_diff
            && (self.y - rhs.y).abs() < max_abs_diff
            && (self.z - rhs.z).abs() < max_abs_diff
    }

    #[inline]
    pub fn approx_eq_eps(self, rhs: Self, eps: f32) -> bool {
        (self.x - rhs.x).abs() < eps
            && (self.y - rhs.y).abs() < eps
            && (self.z - rhs.z).abs() < eps
    }

    // ── p1: angle between ─────────────────────────────────────────────────────

    #[inline]
    pub fn angle_between(self, rhs: Self) -> f32 {
        let denom = (self.length_sq() * rhs.length_sq()).sqrt();
        if denom < EPSILON { 0.0 } else { (self.dot(rhs) / denom).clamp(-1.0, 1.0).acos() }
    }

    // ── p2: project / reject ──────────────────────────────────────────────────

    #[inline]
    pub fn project_onto(self, rhs: Self) -> Self {
        let d = rhs.length_sq();
        if d < EPSILON { Self::ZERO } else { rhs * (self.dot(rhs) / d) }
    }

    #[inline]
    pub fn reject_from(self, rhs: Self) -> Self { self - self.project_onto(rhs) }

    // ── p7: movement / clamping helpers ──────────────────────────────────────

    #[inline]
    pub fn move_towards(self, target: Self, max_dist: f32) -> Self {
        let d = target - self;
        let len = d.length();
        if len <= max_dist || len < EPSILON { target } else { self + d / len * max_dist }
    }

    #[inline]
    pub fn clamp_length(self, min: f32, max: f32) -> Self {
        let len = self.length();
        if len < EPSILON { return Self::ZERO; }
        let clamped = len.clamp(min, max);
        if (clamped - len).abs() < EPSILON { self } else { self * (clamped / len) }
    }

    #[inline]
    pub fn clamp_length_max(self, max: f32) -> Self {
        let len = self.length();
        if len > max && len > EPSILON { self * (max / len) } else { self }
    }

    #[inline]
    pub fn clamp_length_min(self, min: f32) -> Self {
        let len = self.length();
        if len < min && len > EPSILON { self * (min / len) } else { self }
    }

    #[inline] pub fn midpoint(self, rhs: Self) -> Self { (self + rhs) * 0.5 }

    #[inline]
    pub fn is_parallel(self, rhs: Self) -> bool {
        self.cross(rhs).length_sq() < EPSILON * EPSILON
    }

    #[inline]
    pub fn is_perpendicular(self, rhs: Self) -> bool { self.dot(rhs).abs() < EPSILON }

    // ── p6: spherical coordinates ─────────────────────────────────────────────

    #[inline]
    pub fn to_spherical(self) -> (f32, f32, f32) {
        let r = self.length();
        if r < EPSILON { return (0.0, 0.0, 0.0); }
        let theta = (self.z / r).clamp(-1.0, 1.0).acos();
        let phi   = self.y.atan2(self.x);
        (r, theta, phi)
    }

    #[inline]
    pub fn from_spherical(r: f32, theta: f32, phi: f32) -> Self {
        let sin_theta = theta.sin();
        Self::new(r * sin_theta * phi.cos(), r * sin_theta * phi.sin(), r * theta.cos())
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline(always)] fn add(self, r: Self) -> Self { Self(unsafe { _mm_add_ps(self.0, r.0) }) }
}
impl Sub for Vec3 {
    type Output = Self;
    #[inline(always)] fn sub(self, r: Self) -> Self { Self(unsafe { _mm_sub_ps(self.0, r.0) }) }
}
impl Mul<f32> for Vec3 {
    type Output = Self;
    #[inline(always)] fn mul(self, s: f32) -> Self { Self(unsafe { _mm_mul_ps(self.0, _mm_set1_ps(s)) }) }
}
impl Mul<Vec3> for f32 {
    type Output = Vec3;
    #[inline(always)] fn mul(self, v: Vec3) -> Vec3 { Vec3(unsafe { _mm_mul_ps(_mm_set1_ps(self), v.0) }) }
}
impl Mul for Vec3 {
    type Output = Self;
    #[inline(always)] fn mul(self, r: Self) -> Self { Self(unsafe { _mm_mul_ps(self.0, r.0) }) }
}
impl Div<f32> for Vec3 {
    type Output = Self;
    #[inline(always)] fn div(self, s: f32) -> Self { Self(unsafe { _mm_div_ps(self.0, _mm_set1_ps(s)) }) }
}
impl Div for Vec3 {
    type Output = Self;
    // SAFETY: SSE2 is guaranteed on x86/x86_64 targets using this module.
    #[inline(always)] fn div(self, r: Self) -> Self { Self(unsafe { _mm_div_ps(self.0, r.0) }) }
}
impl Neg for Vec3 {
    type Output = Self;
    #[inline(always)] fn neg(self) -> Self { Self(unsafe { _mm_xor_ps(self.0, _mm_set1_ps(-0.0)) }) }
}
impl AddAssign for Vec3 {
    #[inline(always)] fn add_assign(&mut self, r: Self) { self.0 = unsafe { _mm_add_ps(self.0, r.0) }; }
}
impl SubAssign for Vec3 {
    #[inline(always)] fn sub_assign(&mut self, r: Self) { self.0 = unsafe { _mm_sub_ps(self.0, r.0) }; }
}
impl MulAssign<f32> for Vec3 {
    #[inline(always)] fn mul_assign(&mut self, s: f32) { self.0 = unsafe { _mm_mul_ps(self.0, _mm_set1_ps(s)) }; }
}
impl MulAssign for Vec3 {
    // SAFETY: SSE2 is guaranteed on x86/x86_64 targets using this module.
    #[inline(always)] fn mul_assign(&mut self, r: Self) { self.0 = unsafe { _mm_mul_ps(self.0, r.0) }; }
}
impl DivAssign<f32> for Vec3 {
    #[inline(always)] fn div_assign(&mut self, s: f32) { self.0 = unsafe { _mm_div_ps(self.0, _mm_set1_ps(s)) }; }
}
impl DivAssign for Vec3 {
    // SAFETY: SSE2 is guaranteed on x86/x86_64 targets using this module.
    #[inline(always)] fn div_assign(&mut self, r: Self) { self.0 = unsafe { _mm_div_ps(self.0, r.0) }; }
}

impl PartialEq for Vec3 {
    #[inline]
    fn eq(&self, rhs: &Self) -> bool {
        unsafe { (_mm_movemask_ps(_mm_cmpeq_ps(self.0, rhs.0)) & 0b0111) == 0b0111 }
    }
}

impl Default for Vec3 { fn default() -> Self { Self::ZERO } }

impl core::fmt::Debug for Vec3 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("Vec3").field(&self.x).field(&self.y).field(&self.z).finish()
    }
}
impl core::fmt::Display for Vec3 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "({}, {}, {})", self.x, self.y, self.z)
    }
}
impl From<[f32; 3]> for Vec3 { #[inline] fn from(a: [f32; 3]) -> Self { Self::new(a[0], a[1], a[2]) } }
impl From<Vec3> for [f32; 3] { #[inline] fn from(v: Vec3) -> Self { [v.x, v.y, v.z] } }
impl From<(f32, f32, f32)> for Vec3 { #[inline] fn from(t: (f32, f32, f32)) -> Self { Self::new(t.0, t.1, t.2) } }
impl From<Vec3> for (f32, f32, f32) { #[inline] fn from(v: Vec3) -> Self { (v.x, v.y, v.z) } }

impl Index<usize> for Vec3 {
    type Output = f32;
    #[inline(always)]
    fn index(&self, i: usize) -> &f32 {
        match i {
            0 => &self.x,
            1 => &self.y,
            2 => &self.z,
            _ => panic!("Vec3 index {i} out of bounds"),
        }
    }
}

impl IndexMut<usize> for Vec3 {
    #[inline(always)]
    fn index_mut(&mut self, i: usize) -> &mut f32 {
        match i {
            0 => &mut self.x,
            1 => &mut self.y,
            2 => &mut self.z,
            _ => panic!("Vec3 index {i} out of bounds"),
        }
    }
}

impl AsRef<[f32; 3]> for Vec3 {
    #[inline(always)]
    fn as_ref(&self) -> &[f32; 3] {
        // SAFETY: Vec3 is #[repr(transparent)] over __m128 (16 B, align 16); lanes 0..3 are contiguous f32 values.
        unsafe { &*(self as *const Self).cast::<[f32; 3]>() }
    }
}

impl AsMut<[f32; 3]> for Vec3 {
    #[inline(always)]
    fn as_mut(&mut self) -> &mut [f32; 3] {
        // SAFETY: Vec3 is #[repr(transparent)] over __m128 (16 B, align 16); lanes 0..3 are contiguous f32 values.
        unsafe { &mut *(self as *mut Self).cast::<[f32; 3]>() }
    }
}

// ── Reference operator impls & Sum (glam parity) ─────────────────────────────

impl core::iter::Sum for Vec3 {
    #[inline]
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |acc, x| acc + x)
    }
}

impl<'a> core::iter::Sum<&'a Vec3> for Vec3 {
    #[inline]
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |acc, x| acc + *x)
    }
}

impl core::ops::Neg for &Vec3 {
    type Output = Vec3;
    #[inline(always)] fn neg(self) -> Vec3 { -(*self) }
}

impl core::ops::Add<&Vec3> for Vec3 {
    type Output = Vec3;
    #[inline(always)] fn add(self, r: &Vec3) -> Vec3 { self + *r }
}
impl core::ops::Add<Vec3> for &Vec3 {
    type Output = Vec3;
    #[inline(always)] fn add(self, r: Vec3) -> Vec3 { *self + r }
}
impl core::ops::Add<&Vec3> for &Vec3 {
    type Output = Vec3;
    #[inline(always)] fn add(self, r: &Vec3) -> Vec3 { *self + *r }
}

impl core::ops::Sub<&Vec3> for Vec3 {
    type Output = Vec3;
    #[inline(always)] fn sub(self, r: &Vec3) -> Vec3 { self - *r }
}
impl core::ops::Sub<Vec3> for &Vec3 {
    type Output = Vec3;
    #[inline(always)] fn sub(self, r: Vec3) -> Vec3 { *self - r }
}
impl core::ops::Sub<&Vec3> for &Vec3 {
    type Output = Vec3;
    #[inline(always)] fn sub(self, r: &Vec3) -> Vec3 { *self - *r }
}

impl core::ops::Mul<&Vec3> for Vec3 {
    type Output = Vec3;
    #[inline(always)] fn mul(self, r: &Vec3) -> Vec3 { self * *r }
}
impl core::ops::Mul<Vec3> for &Vec3 {
    type Output = Vec3;
    #[inline(always)] fn mul(self, r: Vec3) -> Vec3 { *self * r }
}
impl core::ops::Mul<&Vec3> for &Vec3 {
    type Output = Vec3;
    #[inline(always)] fn mul(self, r: &Vec3) -> Vec3 { *self * *r }
}
impl core::ops::Mul<f32> for &Vec3 {
    type Output = Vec3;
    #[inline(always)] fn mul(self, s: f32) -> Vec3 { *self * s }
}
impl core::ops::Mul<&Vec3> for f32 {
    type Output = Vec3;
    #[inline(always)] fn mul(self, v: &Vec3) -> Vec3 { self * *v }
}

impl core::ops::Div<&Vec3> for Vec3 {
    type Output = Vec3;
    #[inline(always)] fn div(self, r: &Vec3) -> Vec3 { self / *r }
}
impl core::ops::Div<Vec3> for &Vec3 {
    type Output = Vec3;
    #[inline(always)] fn div(self, r: Vec3) -> Vec3 { *self / r }
}
impl core::ops::Div<&Vec3> for &Vec3 {
    type Output = Vec3;
    #[inline(always)] fn div(self, r: &Vec3) -> Vec3 { *self / *r }
}
impl core::ops::Div<f32> for &Vec3 {
    type Output = Vec3;
    #[inline(always)] fn div(self, s: f32) -> Vec3 { *self / s }
}
