// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-table-changes.md, section "API"
// ============================================================================
//! The public side of gap 13: asking a [`World`] which tables changed.
//!
//! A table here is an archetype's storage (one table per archetype). Three
//! questions, each answered from the stamps in `archetype/table_stamps.rs`
//! without looking at a single row:
//!
//! - *Did a column of this table change since X?* ([`World::static_component_table_changed`],
//!   [`World::static_component_table_added`]; typed forms
//!   [`World::changed_archetypes`] and [`World::added_archetypes`]).
//! - *Did a row enter or leave this table, or a toggleable component of a row
//!   switch, since X?* ([`World::archetype_structure_changed`],
//!   [`World::structure_changed_archetypes`]).
//! - *What are the raw stamps?* ([`World::table_stamps`]).
//!
//! **A "no" is a proof; a "yes" is a hint.** The stamps are conservative (see
//! `table_stamps.rs`): `false` means no row of that column changed, `true`
//! means one might have, and the rows (`query_changed` and friends, which
//! skip the clean tables by this same test) say which. The structure answer
//! is exact.
//!
//! "Since X" is a [`ChangeTracker`] in the typed forms and a [`Tick`] in the
//! id-based ones, compared against the world's tick now, exactly as
//! [`World::query_changed`] and [`World::static_component_changed_rows`] do:
//! call [`World::increment_change_tick`] between a step's writes and the check
//! that should see them.
//!
//! Archetype Core only, like every per-row tick. The Sparse Shell has no
//! tables and no stamps. The enumerations include archetypes that queries hide
//! by default (`Disabled`): a tool asking which tables changed wants them.

use crate::archetype::{ArchetypeId, TableStamps};
use crate::tick::{ChangeTracker, Tick};
use crate::world::World;

impl World {
    /// Whether the table of `archetype`'s column for `component` may hold a
    /// value inserted or changed after `last_run`. `Some(false)` proves it
    /// does not. `None` if the archetype does not exist or its table has no
    /// column for the component (an archetype whose signature lists the
    /// component but has never held a row has none yet).
    ///
    /// The id-based counterpart of [`Self::changed_archetypes`], and the test
    /// [`Self::static_component_changed_rows`] runs first.
    pub fn static_component_table_changed(
        &self,
        archetype: ArchetypeId,
        component: crate::component::ComponentId,
        last_run: Tick,
    ) -> Option<bool> {
        self.archetypes
            .column_dirty(archetype, component, last_run, self.change_tick(), false)
    }

    /// As [`Self::static_component_table_changed`], for values *inserted*
    /// after `last_run`: the test [`Self::static_component_added_rows`] runs
    /// first.
    pub fn static_component_table_added(
        &self,
        archetype: ArchetypeId,
        component: crate::component::ComponentId,
        last_run: Tick,
    ) -> Option<bool> {
        self.archetypes
            .column_dirty(archetype, component, last_run, self.change_tick(), true)
    }

    /// Whether a row entered or left `archetype`'s table (a spawn, a despawn,
    /// an archetype change either way), or a toggleable component of one of
    /// its rows was switched on or off, after `last_run`. Exact. `None` for an
    /// archetype that does not exist.
    ///
    /// What a tool that keeps a list of entities needs: a despawn changes no
    /// row's tick, so only this reports it.
    pub fn archetype_structure_changed(
        &self,
        archetype: ArchetypeId,
        last_run: Tick,
    ) -> Option<bool> {
        self.archetypes
            .structure_dirty(archetype, last_run, self.change_tick())
    }

    /// The archetypes whose table may hold a `T` that was inserted or changed
    /// after `tracker`'s last-checked tick, in id order. Empty for a type that
    /// was never archetype-tracked. A superset of the archetypes
    /// [`Self::query_changed`] yields rows from (it also skips the ones
    /// hidden by default).
    pub fn changed_archetypes<T: 'static>(&self, tracker: &ChangeTracker) -> Vec<ArchetypeId> {
        self.dirty_archetypes::<T>(tracker, false)
    }

    /// As [`Self::changed_archetypes`], for values inserted after the
    /// tracker's tick.
    pub fn added_archetypes<T: 'static>(&self, tracker: &ChangeTracker) -> Vec<ArchetypeId> {
        self.dirty_archetypes::<T>(tracker, true)
    }

    fn dirty_archetypes<T: 'static>(
        &self,
        tracker: &ChangeTracker,
        added_only: bool,
    ) -> Vec<ArchetypeId> {
        let Some(id) = self.archetypes.existing_component_id::<T>() else {
            return Vec::new();
        };
        self.archetypes
            .all_archetype_ids()
            .into_iter()
            .filter(|&archetype| {
                self.archetypes.column_dirty(
                    archetype,
                    id,
                    tracker.last_run(),
                    self.change_tick(),
                    added_only,
                ) == Some(true)
            })
            .collect()
    }

    /// The archetypes where a row entered or left, or a toggleable component
    /// switched, after `tracker`'s last-checked tick, in id order. See
    /// [`Self::archetype_structure_changed`].
    pub fn structure_changed_archetypes(&self, tracker: &ChangeTracker) -> Vec<ArchetypeId> {
        self.archetypes
            .all_archetype_ids()
            .into_iter()
            .filter(|&archetype| {
                self.archetypes
                    .structure_dirty(archetype, tracker.last_run(), self.change_tick())
                    == Some(true)
            })
            .collect()
    }

    /// The raw stamps of one table: its structure tick and one `(added,
    /// changed)` pair per column. `None` for an archetype that does not
    /// exist. For tools and tests; to ask a question, use the methods above,
    /// which handle the wrapping comparison.
    pub fn table_stamps(&self, archetype: ArchetypeId) -> Option<TableStamps> {
        self.archetypes.table_stamps_of(archetype)
    }
}
