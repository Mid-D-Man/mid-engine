// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-parry.md, section "crates/mid-parry/src/utils/approx_compat.rs"
// ============================================================================
//! Zero-dependency drop-in replacement for the `approx` crate's scalar
//! comparison helpers (used in 9 files of `parry/src`).

/// Returns `true` if `|a - b| <= epsilon`.
#[inline]
pub fn abs_diff_eq_f32(a: f32, b: f32, epsilon: f32) -> bool {
    (a - b).abs() <= epsilon
}

/// Returns `true` if `|a - b| <= epsilon`.
#[inline]
pub fn abs_diff_eq_f64(a: f64, b: f64, epsilon: f64) -> bool {
    (a - b).abs() <= epsilon
}

/// Returns `true` if `a` and `b` agree within absolute `epsilon` or
/// `max_relative * max(|a|, |b|)`.
#[inline]
pub fn relative_eq_f32(a: f32, b: f32, epsilon: f32, max_relative: f32) -> bool {
    if a == b {
        return true;
    }
    let diff = (a - b).abs();
    if diff <= epsilon {
        return true;
    }
    diff <= max_relative * a.abs().max(b.abs())
}

/// Returns `true` if `a` and `b` agree within absolute `epsilon` or
/// `max_relative * max(|a|, |b|)`.
#[inline]
pub fn relative_eq_f64(a: f64, b: f64, epsilon: f64, max_relative: f64) -> bool {
    if a == b {
        return true;
    }
    let diff = (a - b).abs();
    if diff <= epsilon {
        return true;
    }
    diff <= max_relative * a.abs().max(b.abs())
}

/// Returns `true` if `a` and `b` are within `epsilon` or `max_ulps` ULPs.
#[inline]
pub fn ulps_eq_f32(a: f32, b: f32, epsilon: f32, max_ulps: u32) -> bool {
    if abs_diff_eq_f32(a, b, epsilon) {
        return true;
    }
    if a.is_sign_positive() != b.is_sign_positive() {
        return false;
    }
    a.to_bits().abs_diff(b.to_bits()) <= max_ulps
}

/// Returns `true` if `a` and `b` are within `epsilon` or `max_ulps` ULPs.
#[inline]
pub fn ulps_eq_f64(a: f64, b: f64, epsilon: f64, max_ulps: u64) -> bool {
    if abs_diff_eq_f64(a, b, epsilon) {
        return true;
    }
    if a.is_sign_positive() != b.is_sign_positive() {
        return false;
    }
    a.to_bits().abs_diff(b.to_bits()) <= max_ulps
}
