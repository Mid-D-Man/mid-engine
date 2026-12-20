// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs.md, section "stats.rs: world statistics (gap 2)"
// ============================================================================
//! The Archetype Core's half of [`World::stats`](crate::World::stats): one row
//! per archetype, read straight from the tables.

use super::{ArchetypeId, Archetypes};
use crate::component::ComponentId;
use crate::stats::ArchetypeStats;

impl Archetypes {
    /// One [`ArchetypeStats`] per archetype that exists, in id order.
    ///
    /// Zero-row archetypes are included: the empty archetype (id 0) is always
    /// there, and a bundle insert leaves intermediate archetypes behind that
    /// no entity ever sat in (see `insert_bundle`). Each archetype owns
    /// exactly one table, so this is also the list of tables.
    ///
    /// A pure read: no allocation beyond the returned vectors, and nothing
    /// here is reachable from a query or a structural change.
    pub(crate) fn stats_rows(&self) -> Vec<ArchetypeStats> {
        let mut rows: Vec<ArchetypeStats> = self
            .archetypes
            .iter()
            .map(|(id, archetype)| ArchetypeStats {
                id,
                rows: archetype.table.len(),
                component_ids: archetype.component_ids.clone(),
                component_names: archetype
                    .component_ids
                    .iter()
                    .map(|component| {
                        self.type_names
                            .get(component.as_u32() as usize)
                            .copied()
                            .unwrap_or("<unregistered>")
                    })
                    .collect(),
                stamps: self
                    .table_stamps_of(id)
                    .expect("the archetype was just enumerated"),
            })
            .collect();
        // The sparse set's dense order is insertion order, which is also id
        // order today; sorting makes the promise independent of that.
        rows.sort_by_key(|row| row.id.as_u32());
        rows
    }

    /// How many archetypes exist, the empty one and zero-row ones included.
    pub(crate) fn archetype_total(&self) -> usize {
        self.archetypes.len()
    }

    /// How many entities are in `id`'s table. `None` if no such archetype.
    pub(crate) fn rows_in(&self, id: ArchetypeId) -> Option<usize> {
        self.archetypes
            .get(id)
            .map(|archetype| archetype.table.len())
    }

    /// The component ids in `id`'s signature, in id order. `None` if no such
    /// archetype.
    pub(crate) fn components_in(&self, id: ArchetypeId) -> Option<&[ComponentId]> {
        self.archetypes
            .get(id)
            .map(|archetype| archetype.component_ids.as_slice())
    }

    /// `std::any::type_name` of the type registered as `id`. `None` for an id
    /// this world never handed out.
    pub(crate) fn name_of(&self, id: ComponentId) -> Option<&'static str> {
        self.type_names.get(id.as_u32() as usize).copied()
    }
}
