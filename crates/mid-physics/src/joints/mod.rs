// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "joints/"
// ============================================================================
//! Rigid-body joints and zero-allocation sequential-impulse constraint solver.

pub mod solver;
pub mod types;

pub use solver::solve_joints;
pub use types::{orthonormal_basis, Joint, JointHandle, JointKind};
