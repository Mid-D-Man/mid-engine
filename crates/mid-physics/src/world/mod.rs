// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "world/"
// ============================================================================
//! Fixed-timestep rigid-body simulation world and per-tick diagnostics.

pub mod physics_world;

pub use physics_world::{BodyHandle, PhysicsStats, PhysicsWorld};
