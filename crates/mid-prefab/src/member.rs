// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "member.rs"
// ============================================================================
//! [`PrefabMember`] and [`PrefabInstance`]: what spawned entities remember
//! about where they came from.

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

/// The name [`PrefabInstance`] is registered under.
pub const INSTANCE_TYPE: &str = "mid_prefab::PrefabInstance";

/// On the root of a spawned prefab: which prefab it is, and what it looked
/// like when it was spawned. The changes made since are worked out against
/// that, so that applying them writes only what was changed here. A Sparse
/// Shell component, never written into a prefab.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefabInstance {
    /// The prefab's name when it was spawned.
    pub prefab: String,
    /// Its asset ID as text; empty if it had none.
    pub asset: String,
    /// What was spawned, as JSON. For this crate to read; an inspector has no
    /// reason to show it.
    pub record: String,
}

impl_reflect_struct!("mid_prefab::PrefabInstance" => PrefabInstance {
    prefab: String,
    asset: String,
    record: String
});

/// Registers [`PrefabMember`] and [`PrefabInstance`], so that an inspector
/// shows them and a clone of a spawned entity keeps them.
///
/// # Errors
/// [`RegistryError`] if another type already has one of the names.
pub fn register(registry: &mut TypeRegistry) -> Result<(), RegistryError> {
    register_shell_component::<PrefabMember>(registry)?;
    register_shell_component::<PrefabInstance>(registry)
}
