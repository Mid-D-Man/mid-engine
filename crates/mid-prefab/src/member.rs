// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "member.rs"
// ============================================================================
//! [`PrefabMember`]: what a spawned entity remembers about where it came from.

use mid_ecs::reflect::register_shell_component;
use mid_reflect::{impl_reflect_struct, RegistryError, TypeRegistry};

/// The name [`PrefabMember`] is registered under.
pub const MEMBER_TYPE: &str = "mid_prefab::PrefabMember";

/// Which prefab and which of its nodes an entity was spawned from. A Sparse
/// Shell component. Capturing the entity again keeps the node id, even after a
/// rename, and never writes this component into a file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefabMember {
    /// The prefab's name.
    pub prefab: String,
    /// The node's id.
    pub node: String,
}

impl_reflect_struct!("mid_prefab::PrefabMember" => PrefabMember { prefab: String, node: String });

/// Registers [`PrefabMember`], so that an inspector shows it and a clone of a
/// spawned entity keeps it.
///
/// # Errors
/// [`RegistryError`] if another type already has the name.
pub fn register(registry: &mut TypeRegistry) -> Result<(), RegistryError> {
    register_shell_component::<PrefabMember>(registry)
}
