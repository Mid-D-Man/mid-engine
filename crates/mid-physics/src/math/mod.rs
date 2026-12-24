// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "math/"
// ============================================================================
//! Scalar precision seam and large-world coordinate helpers.

pub mod real;

pub use real::{world_to_sim_origin, Real, SimScalar};
