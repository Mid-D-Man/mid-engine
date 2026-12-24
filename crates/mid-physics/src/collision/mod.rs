// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "collision/"
// ============================================================================
//! Collider shape descriptors and deterministic narrowphase contact manifolds.

pub mod collider;
pub mod narrowphase;

pub use collider::{Collider, ColliderShape, WorldObb};
pub use narrowphase::{generate_manifold, ContactManifold, ContactPoint, MAX_MANIFOLD_POINTS};
