// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "body/"
// ============================================================================
//! Rigid-body state, material properties, inertia tensors, and integration.

pub mod rigid_body;

pub use rigid_body::{
    integrate, PhysicsMaterial, RigidBody, SLEEP_ANGULAR_SPEED_SQ, SLEEP_LINEAR_SPEED_SQ,
    SLEEP_TIME_THRESHOLD,
};
