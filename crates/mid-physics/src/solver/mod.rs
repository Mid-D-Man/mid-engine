// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "solver/"
// ============================================================================
//! Pluggable contact solver seam keeping the TGS Soft vs PGS Decision Gate open.

pub mod pgs;
pub mod position;
pub mod tgs_soft;
pub mod traits;

pub use pgs::PgsSolver;
pub use tgs_soft::TgsSoftSolver;
pub use traits::{ContactSolver, SolverConfig};
