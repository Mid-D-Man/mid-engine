// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-table-changes.md, section "Storage: `archetype/table_stamps.rs`"
// ============================================================================
//! Table-level change stamps (gap 13): a cheap, conservative answer to "did
//! anything in this table change since tick X?", kept next to the per-row
//! ticks it summarises.
//!
//! Three kinds of stamp, all plain [`Tick`]s on the world's change-tick
//! counter, all compared with the same wrapping rule as a row's own tick
//! ([`Tick::is_newer_than`]):
//!
//! - **`added`**, per (table, component): at least as new as the `added`
//!   tick of every row of that column.
//! - **`changed`**, per (table, component): at least as new as the `changed`
//!   tick of every row of that column.
//! - **`structure`**, per table: the last tick at which a row entered or left
//!   the table (spawn, despawn, an archetype change either way) or a
//!   toggleable component of a row was switched on or off.
//!
//! **The one invariant everything leans on.** A stamp is a *superset*, never
//! an exact maximum: it may be newer than every row (a false positive: the
//! reader then looks at the rows, which stay the truth), but it is never
//! older than any row (a false negative would make a reader skip a table that
//! holds a change). So "the stamp is not newer than `last_run`" proves "no
//! row of the column is", and a reader may skip the table on that alone.
//!
//! **Where the stamps move.** Conservative on writes, as decided: a stamp is
//! set when a *mutable* access to a column is handed out (`get_static_mut`, a
//! `_mut` query loading an archetype, a mutable FFI span), not on every
//! dereference of a `Mut`. A system that borrows a column mutably and writes
//! nothing therefore marks its table changed; one that writes marks it too.
//! The exact, per-`DerefMut` form is recorded in the docs as not built yet.
//! A row that enters a table stamps every column of that table added and
//! changed at the world's tick, because the row may carry older ticks from
//! its previous table that the destination's stamp has to cover.
//!
//! **Why atomics.** A `WorldCell` query and the windows of a parallel query
//! reach a table through a shared reference, and several windows of one
//! column may stamp it at the same moment. An `AtomicU32` written with
//! `Relaxed` ordering is data-race free there and costs what a plain store
//! costs on the hardware the engine targets; it keeps the whole module safe
//! code. Stamps are only *read* at points where the world is not being
//! written (any `&World` or `&mut World` borrow), so no ordering is needed.
//!
//! **Two newtypes make the invariant checkable by the compiler.**
//! [`TickColumns`] replaces the bare `SparseSet` of per-row ticks and
//! [`Rows`] replaces the bare `Vec<Entity>`. Both `Deref` to what they
//! replaced, so every read compiles unchanged, but neither is `DerefMut`: a
//! write path (push a row, remove a row, hand out a mutable tick column) has
//! to go through a method here, and each of those methods stamps. A new
//! write path added later fails to compile instead of silently skipping a
//! stamp.
//!
//! Child module of `archetype`, like `toggle_store.rs`, so `Table` and
//! friends stay private to the Archetype Core.

use std::ops::Deref;
use std::sync::atomic::{AtomicU32, Ordering};

use mid_collections::SparseSet;

use crate::component::ComponentId;
use crate::interior::Interior;
use crate::tick::{ComponentTicks, Tick};
use crate::world::Entity;

/// The two per-column stamps of one table (see the module docs).
pub(crate) struct ColumnStamp {
    added: AtomicU32,
    changed: AtomicU32,
}

impl ColumnStamp {
    fn new() -> Self {
        Self {
            added: AtomicU32::new(Tick::ZERO.get()),
            changed: AtomicU32::new(Tick::ZERO.get()),
        }
    }

    /// The stamp for `added`: not older than any row's `added` tick.
    #[inline]
    pub(crate) fn added(&self) -> Tick {
        Tick::new(self.added.load(Ordering::Relaxed))
    }

    /// The stamp for `changed`: not older than any row's `changed` tick.
    #[inline]
    pub(crate) fn changed(&self) -> Tick {
        Tick::new(self.changed.load(Ordering::Relaxed))
    }

    /// Marks the column changed at `tick`: called when a mutable access to
    /// it is handed out. Works through `&self` (see the module docs).
    #[inline]
    pub(crate) fn mark_changed(&self, tick: Tick) {
        self.changed.store(tick.get(), Ordering::Relaxed);
    }

    /// Marks the column both added and changed at `tick`: a row entered it,
    /// or a component of a row was switched back on.
    #[inline]
    pub(crate) fn mark_entered(&self, tick: Tick) {
        self.added.store(tick.get(), Ordering::Relaxed);
        self.changed.store(tick.get(), Ordering::Relaxed);
    }

    fn check_tick(&mut self, now: Tick) {
        let mut added = Tick::new(*self.added.get_mut());
        let mut changed = Tick::new(*self.changed.get_mut());
        added.check_tick(now);
        changed.check_tick(now);
        *self.added.get_mut() = added.get();
        *self.changed.get_mut() = changed.get();
    }
}

/// Two columns of row ticks borrowed at once.
pub(crate) type TickColumnPair<'a> = (
    Option<&'a mut Interior<Vec<ComponentTicks>>>,
    Option<&'a mut Interior<Vec<ComponentTicks>>>,
);

/// The per-row change ticks of every column of one table, with the
/// per-column stamps that summarise them. Reads go through `Deref`, to the
/// `SparseSet` this replaced; every write goes through a method below.
pub(crate) struct TickColumns {
    cols: SparseSet<ComponentId, Interior<Vec<ComponentTicks>>>,
    /// Same key set as `cols`, always: [`Self::ensure`] is the only place
    /// either is inserted into.
    stamps: SparseSet<ComponentId, ColumnStamp>,
}

impl Deref for TickColumns {
    type Target = SparseSet<ComponentId, Interior<Vec<ComponentTicks>>>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.cols
    }
}

impl TickColumns {
    pub(crate) fn new() -> Self {
        Self {
            cols: SparseSet::new(),
            stamps: SparseSet::new(),
        }
    }

    /// Makes sure `id` has a (possibly empty) tick column and a stamp:
    /// called alongside every `ensure_column`, so the key sets of the two
    /// stay equal.
    pub(crate) fn ensure(&mut self, id: ComponentId) {
        if !self.cols.contains(id) {
            self.cols.insert(id, Interior::new(Vec::new()));
            self.stamps.insert(id, ColumnStamp::new());
        }
    }

    /// The stamps of `id`'s column, if the table has one.
    #[inline]
    pub(crate) fn stamp(&self, id: ComponentId) -> Option<&ColumnStamp> {
        self.stamps.get(id)
    }

    /// Appends the ticks of a row that is entering the table. The column
    /// must exist ([`Self::ensure`]). The stamp is raised to `now`, not to
    /// the row's own ticks: a row moved from another table keeps the ticks it
    /// had there, which may be newer than this column's stamp, and `now` is
    /// at least as new as any tick the world has handed out.
    pub(crate) fn push(&mut self, id: ComponentId, ticks: ComponentTicks, now: Tick) {
        self.cols
            .get_mut(id)
            .expect("ensure always runs before a push")
            .push(ticks);
        self.stamps
            .get(id)
            .expect("ensure keeps stamps and columns in step")
            .mark_entered(now);
    }

    /// Removes and returns the ticks of `row`, swapping the last row in. No
    /// stamp moves: the remaining rows' ticks are unchanged, and the table's
    /// `structure` stamp (in [`Rows`]) records the departure.
    pub(crate) fn swap_remove(&mut self, id: ComponentId, row: usize) -> ComponentTicks {
        self.cols
            .get_mut(id)
            .expect("a column that holds the row has ticks for it")
            .swap_remove(row)
    }

    /// Removes the ticks of `row` from every column (a row leaving the
    /// table for good).
    pub(crate) fn swap_remove_all(&mut self, row: usize) {
        for ticks in self.cols.values_mut() {
            ticks.swap_remove(row);
        }
    }

    /// The tick column of `id` for writing. Marks the column changed at
    /// `tick`, because whoever asks for it is about to write.
    #[inline]
    pub(crate) fn get_mut_at(
        &mut self,
        id: ComponentId,
        tick: Tick,
    ) -> Option<&mut Interior<Vec<ComponentTicks>>> {
        let ticks = self.cols.get_mut(id)?;
        if let Some(stamp) = self.stamps.get(id) {
            stamp.mark_changed(tick);
        }
        Some(ticks)
    }

    /// [`Self::get_mut_at`] for two different columns at once.
    #[inline]
    pub(crate) fn get_disjoint_mut_at(
        &mut self,
        a: ComponentId,
        b: ComponentId,
        tick: Tick,
    ) -> TickColumnPair<'_> {
        for id in [a, b] {
            if let Some(stamp) = self.stamps.get(id) {
                stamp.mark_changed(tick);
            }
        }
        self.cols.get_disjoint_mut(a, b)
    }

    /// Every column's tick vector for writing, with its stamp, for a loader
    /// that decides per column whether it is written (and marks the stamp
    /// itself).
    pub(crate) fn iter_mut_stamped(
        &mut self,
    ) -> impl Iterator<
        Item = (
            ComponentId,
            &mut Interior<Vec<ComponentTicks>>,
            Option<&ColumnStamp>,
        ),
    > + '_ {
        let Self { cols, stamps } = self;
        let stamps: &SparseSet<ComponentId, ColumnStamp> = stamps;
        cols.iter_mut()
            .map(move |(id, ticks)| (id, ticks, stamps.get(id)))
    }

    /// Clamps every row tick and every stamp to
    /// [`crate::MAX_CHANGE_AGE`] (see `World::check_change_ticks`). A stamp
    /// is clamped by the same rule as the rows it covers, so it stays at
    /// least as new as each of them (an older value clamps to the same age
    /// as a newer one only when both are past the limit).
    pub(crate) fn check_ticks(&mut self, now: Tick) {
        for ticks in self.cols.values_mut() {
            for row in ticks.iter_mut() {
                row.check_tick(now);
            }
        }
        for stamp in self.stamps.values_mut() {
            stamp.check_tick(now);
        }
    }
}

/// The entities of one table, one per row, with the table's `structure`
/// stamp. Reads go through `Deref` to the `Vec<Entity>` this replaced.
pub(crate) struct Rows {
    list: Vec<Entity>,
    structure: Tick,
}

impl Deref for Rows {
    type Target = Vec<Entity>;

    #[inline]
    fn deref(&self) -> &Vec<Entity> {
        &self.list
    }
}

impl Rows {
    pub(crate) fn new() -> Self {
        Self {
            list: Vec::new(),
            structure: Tick::ZERO,
        }
    }

    /// The last tick a row entered or left, or a toggleable component of a
    /// row was switched. [`Tick::ZERO`] for a table that never had any.
    #[inline]
    pub(crate) fn structure(&self) -> Tick {
        self.structure
    }

    /// Appends `entity` as the last row, at `now`.
    pub(crate) fn enter(&mut self, entity: Entity, now: Tick) {
        self.list.push(entity);
        self.structure = now;
    }

    /// Removes `row`, swapping the last row into it, at `now`. Returns the
    /// removed entity.
    pub(crate) fn leave(&mut self, row: usize, now: Tick) -> Entity {
        self.structure = now;
        self.list.swap_remove(row)
    }

    /// Records a structure change that moved no row (a component of a row
    /// switched on or off).
    pub(crate) fn mark_structure(&mut self, now: Tick) {
        self.structure = now;
    }

    /// Clamps the stamp like a row tick (see [`TickColumns::check_ticks`]).
    pub(crate) fn check_tick(&mut self, now: Tick) {
        self.structure.check_tick(now);
    }
}

// ── Reads over the whole Core ────────────────────────────────────────

use super::{ArchetypeId, Archetypes};

/// A table's stamps as plain data, for statistics and tools: the table's
/// `structure` stamp and one `(added, changed)` pair per column it has.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableStamps {
    /// The last tick a row entered or left the table, or a toggleable
    /// component of a row was switched on or off. [`Tick::ZERO`] for a table
    /// that never had a row.
    pub structure: Tick,
    /// One entry per component column the table has created so far, in the
    /// order the columns were made.
    pub columns: Vec<ColumnStamps>,
}

/// The two stamps of one column (see [`TableStamps`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnStamps {
    /// The Archetype Core component the column holds.
    pub component: ComponentId,
    /// Not older than the `added` tick of any row of the column.
    pub added: Tick,
    /// Not older than the `changed` tick of any row of the column.
    pub changed: Tick,
}

impl Archetypes {
    /// Whether `component_id`'s column in `archetype_id`'s table may hold a
    /// row added (`added_only`) or added-or-changed after `last_run`,
    /// measured at `this_run`. `Some(false)` is a proof that no row does;
    /// `Some(true)` only says one might. `None` when the archetype does not
    /// exist or its table has no column for the component yet (callers treat
    /// that as "cannot skip" or "nothing there", whichever their own
    /// no-column case already is).
    #[inline]
    pub(crate) fn column_dirty(
        &self,
        archetype_id: ArchetypeId,
        component_id: ComponentId,
        last_run: Tick,
        this_run: Tick,
        added_only: bool,
    ) -> Option<bool> {
        let stamp = self
            .archetypes
            .get(archetype_id)?
            .table
            .ticks
            .stamp(component_id)?;
        let tick = if added_only {
            stamp.added()
        } else {
            stamp.changed()
        };
        Some(tick.is_newer_than(last_run, this_run))
    }

    /// Whether a row entered or left `archetype_id`'s table, or one of its
    /// toggleable components was switched, after `last_run`. Exact (a
    /// structure stamp is set only by those events). `None` for an archetype
    /// that does not exist.
    #[inline]
    pub(crate) fn structure_dirty(
        &self,
        archetype_id: ArchetypeId,
        last_run: Tick,
        this_run: Tick,
    ) -> Option<bool> {
        let table = &self.archetypes.get(archetype_id)?.table;
        Some(table.entities.structure().is_newer_than(last_run, this_run))
    }

    /// The stamps of one table as plain data. `None` for an archetype that
    /// does not exist.
    pub(crate) fn table_stamps_of(&self, archetype_id: ArchetypeId) -> Option<TableStamps> {
        let table = &self.archetypes.get(archetype_id)?.table;
        Some(TableStamps {
            structure: table.entities.structure(),
            columns: table
                .ticks
                .keys()
                .filter_map(|component| {
                    let stamp = table.ticks.stamp(component)?;
                    Some(ColumnStamps {
                        component,
                        added: stamp.added(),
                        changed: stamp.changed(),
                    })
                })
                .collect(),
        })
    }

    /// Every archetype id, in id order: what the `changed_*` enumerations
    /// walk. Includes the ones hidden from queries by default (a tool that
    /// asks which tables changed wants the disabled ones too, as the raw C
    /// enumerations do).
    pub(crate) fn all_archetype_ids(&self) -> Vec<ArchetypeId> {
        let mut ids: Vec<ArchetypeId> = self.archetypes.keys().collect();
        ids.sort_by_key(|id| id.as_u32());
        ids
    }
}

#[cfg(test)]
impl Archetypes {
    /// Sets both stamps of one column to [`Tick::ZERO`]: a deliberately wrong
    /// stamp, to show which readers believe it. Never use outside a test.
    pub(crate) fn forget_column_stamp(&self, archetype_id: ArchetypeId, component_id: ComponentId) {
        let stamp = self
            .archetypes
            .get(archetype_id)
            .expect("the archetype exists")
            .table
            .ticks
            .stamp(component_id)
            .expect("the column exists");
        stamp.added.store(Tick::ZERO.get(), Ordering::Relaxed);
        stamp.changed.store(Tick::ZERO.get(), Ordering::Relaxed);
    }

    /// The invariant of the module docs, checked on every table: each
    /// column has a stamp and a tick column, and every row's `added` and
    /// `changed` tick is no newer than its column's stamp (ages measured at
    /// `now`).
    pub(crate) fn check_stamps(&self, now: Tick) -> Result<(), String> {
        for (id, archetype) in self.archetypes.iter() {
            let table = &archetype.table;
            let cols: Vec<ComponentId> = table.ticks.keys().collect();
            let stamped: Vec<ComponentId> = table.ticks.stamps.keys().collect();
            if cols != stamped {
                return Err(format!(
                    "archetype {}: tick columns and stamps differ",
                    id.as_u32()
                ));
            }
            let age = |tick: Tick| now.relative_to(tick).get();
            for (component, rows) in table.ticks.iter() {
                let stamp = table.ticks.stamp(component).expect("keys match");
                for (row, ticks) in rows.iter().enumerate() {
                    if age(stamp.added()) > age(ticks.added) {
                        return Err(format!(
                            "archetype {} component {} row {row}: added stamp {} older than row tick {} (now {})",
                            id.as_u32(),
                            component.as_u32(),
                            stamp.added().get(),
                            ticks.added.get(),
                            now.get()
                        ));
                    }
                    if age(stamp.changed()) > age(ticks.changed) {
                        return Err(format!(
                            "archetype {} component {} row {row}: changed stamp {} older than row tick {}",
                            id.as_u32(),
                            component.as_u32(),
                            stamp.changed().get(),
                            ticks.changed.get()
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tick::{ChangeTracker, Mut};
    use crate::world::World;
    use std::collections::HashMap;

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct A(u32);
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct B(u32);
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct C(u32);

    fn core_id<T: 'static>(world: &World) -> ComponentId {
        world
            .archetypes
            .existing_component_id::<T>()
            .expect("the type was inserted")
    }

    /// The archetype `entity` sits in, found by scanning the tables.
    fn archetype_of(world: &World, entity: Entity) -> ArchetypeId {
        world
            .archetypes
            .archetypes
            .iter()
            .find(|(_, a)| a.table.entities.contains(&entity))
            .map(|(id, _)| id)
            .expect("the entity is in a table")
    }

    #[test]
    fn every_reader_believes_the_stamp_before_it_looks_at_a_row() {
        // The skip is an optimisation whose outputs equal the row walk's, so
        // only a *wrong* stamp shows who consults it: with the stamp forgotten
        // (zero, "nothing ever changed here"), each reader must come back
        // empty although the rows say otherwise.
        use crate::ffi::MidEcsTestHealthStatic as H;
        use crate::query_data::Changed;
        use crate::{DynQuery, DynTerm, Storage};

        let mut world = World::new();
        world.register_ffi_static_component::<H>("FfiHealthStatic");
        let es: Vec<Entity> = (0..3).map(|hp| world.spawn_bundle((H { hp },))).collect();
        let arch = archetype_of(&world, es[0]);
        let h = core_id::<H>(&world);
        world.increment_change_tick();
        let mut tracker = ChangeTracker::new();
        tracker.update(&world);
        world.increment_change_tick();
        world.get_static_mut::<H>(es[1]).unwrap().hp = 50;
        world.increment_change_tick();
        let since = tracker.last_run();
        let term = world.dyn_term_of::<H>(Storage::Core);
        let DynTerm::Core(_) = term else {
            panic!("a Core type");
        };
        let dyn_changed = |world: &World| {
            world
                .dyn_query(&DynQuery {
                    changed: vec![term],
                    since,
                    ..DynQuery::new()
                })
                .unwrap()
                .total
        };
        let filtered = |world: &World| {
            world
                .query_data_filtered_since::<Entity, Changed<H>>(&tracker)
                .count()
        };

        // With the true stamp every reader finds the one written row.
        assert_eq!(world.query_changed::<H>(&tracker).count(), 1);
        assert_eq!(filtered(&world), 1);
        assert_eq!(dyn_changed(&world), 1);
        assert_eq!(
            world.static_component_changed_rows(arch, h, since),
            Some(vec![1])
        );

        world.archetypes.forget_column_stamp(arch, h);
        assert_eq!(
            world.query_changed::<H>(&tracker).count(),
            0,
            "query_changed"
        );
        assert_eq!(filtered(&world), 0, "the Changed filter");
        assert_eq!(dyn_changed(&world), 0, "the run-time query");
        assert_eq!(
            world.static_component_changed_rows(arch, h, since),
            Some(Vec::new()),
            "the C row function"
        );
    }

    #[test]
    fn a_new_row_stamps_its_columns_and_the_structure_tick() {
        let mut world = World::new();
        world.increment_change_tick();
        let now = world.change_tick();
        let e = world.spawn_bundle((A(1), B(2)));
        let arch = archetype_of(&world, e);
        let stamps = world.table_stamps(arch).unwrap();
        assert_eq!(stamps.structure, now);
        assert_eq!(stamps.columns.len(), 2);
        for column in &stamps.columns {
            assert_eq!((column.added, column.changed), (now, now));
        }
        world.archetypes.check_stamps(now).unwrap();
    }

    #[test]
    fn a_table_nobody_touched_is_clean_for_a_tracker_that_has_seen_it() {
        let mut world = World::new();
        let e = world.spawn();
        world.insert_static(e, A(1));
        let arch = archetype_of(&world, e);
        let a = core_id::<A>(&world);
        let mut tracker = ChangeTracker::new();
        assert_eq!(
            world.static_component_table_changed(arch, a, Tick::ZERO),
            Some(true)
        );
        assert_eq!(world.changed_archetypes::<A>(&tracker), vec![arch]);
        world.increment_change_tick();
        tracker.update(&world);
        world.increment_change_tick();
        assert_eq!(
            world.static_component_table_changed(arch, a, tracker.last_run()),
            Some(false)
        );
        assert_eq!(
            world.static_component_table_added(arch, a, tracker.last_run()),
            Some(false)
        );
        assert!(world.changed_archetypes::<A>(&tracker).is_empty());
        assert!(world.added_archetypes::<A>(&tracker).is_empty());
        assert!(world.structure_changed_archetypes(&tracker).is_empty());
        assert_eq!(world.query_changed::<A>(&tracker).count(), 0);
    }

    #[test]
    fn get_static_mut_marks_changed_and_leaves_added_and_structure_alone() {
        let mut world = World::new();
        let e = world.spawn();
        world.insert_static(e, A(1));
        let arch = archetype_of(&world, e);
        let a = core_id::<A>(&world);
        world.increment_change_tick();
        let mut tracker = ChangeTracker::new();
        tracker.update(&world);
        world.increment_change_tick();
        world.get_static_mut::<A>(e).unwrap().0 = 9;
        world.increment_change_tick();
        let since = tracker.last_run();
        assert_eq!(
            world.static_component_table_changed(arch, a, since),
            Some(true)
        );
        assert_eq!(
            world.static_component_table_added(arch, a, since),
            Some(false)
        );
        assert_eq!(world.archetype_structure_changed(arch, since), Some(false));
        assert_eq!(world.changed_archetypes::<A>(&tracker), vec![arch]);
        assert!(world.added_archetypes::<A>(&tracker).is_empty());
        world.archetypes.check_stamps(world.change_tick()).unwrap();
    }

    #[test]
    fn a_mutable_query_that_writes_nothing_marks_the_table_but_not_the_rows() {
        // The documented conservative choice: the hint says "might", the
        // rows say "no".
        let mut world = World::new();
        let e = world.spawn();
        world.insert_static(e, A(1));
        let arch = archetype_of(&world, e);
        let a = core_id::<A>(&world);
        world.increment_change_tick();
        let mut tracker = ChangeTracker::new();
        tracker.update(&world);
        world.increment_change_tick();
        for (_, value) in world.query_static_mut::<A>() {
            let _ = &*value;
        }
        world.increment_change_tick();
        assert_eq!(
            world.static_component_table_changed(arch, a, tracker.last_run()),
            Some(true)
        );
        assert_eq!(world.query_changed::<A>(&tracker).count(), 0);
        let rows = world.archetypes.ticks_in(arch, a).unwrap();
        assert!(rows
            .iter()
            .all(|t| !t.is_changed(tracker.last_run(), world.change_tick())));
    }

    #[test]
    fn a_despawn_changes_the_structure_tick_only() {
        let mut world = World::new();
        let keep = world.spawn_bundle((A(1),));
        let gone = world.spawn_bundle((A(2),));
        let arch = archetype_of(&world, keep);
        let a = core_id::<A>(&world);
        world.increment_change_tick();
        let mut tracker = ChangeTracker::new();
        tracker.update(&world);
        world.increment_change_tick();
        let at = world.change_tick();
        assert!(world.despawn(gone));
        world.increment_change_tick();
        let since = tracker.last_run();
        assert_eq!(world.archetype_structure_changed(arch, since), Some(true));
        assert_eq!(world.table_stamps(arch).unwrap().structure, at);
        assert_eq!(
            world.static_component_table_changed(arch, a, since),
            Some(false)
        );
        assert_eq!(world.structure_changed_archetypes(&tracker), vec![arch]);
    }

    #[test]
    fn moving_between_tables_stamps_both_structures_and_the_destination_columns() {
        let mut world = World::new();
        let e = world.spawn_bundle((A(1),));
        let from = archetype_of(&world, e);
        world.increment_change_tick();
        let mut tracker = ChangeTracker::new();
        tracker.update(&world);
        world.increment_change_tick();
        let at = world.change_tick();
        assert!(world.insert_static(e, B(5)));
        let to = archetype_of(&world, e);
        assert_ne!(from, to);
        let a = core_id::<A>(&world);
        assert_eq!(world.table_stamps(from).unwrap().structure, at);
        assert_eq!(world.table_stamps(to).unwrap().structure, at);
        let dest = world.table_stamps(to).unwrap();
        let col_a = dest.columns.iter().find(|c| c.component == a).unwrap();
        // The carried `A` keeps its old row ticks, but the stamp covers it.
        assert_eq!((col_a.added, col_a.changed), (at, at));
        world.increment_change_tick();
        world.archetypes.check_stamps(world.change_tick()).unwrap();
        assert_eq!(world.query_changed::<A>(&tracker).count(), 0);
    }

    #[test]
    fn switching_a_toggleable_component_marks_structure_and_added_on_the_way_back() {
        let mut world = World::new();
        world.register_toggleable::<B>().unwrap();
        let e = world.spawn_bundle((A(1), B(2)));
        let arch = archetype_of(&world, e);
        let b = core_id::<B>(&world);
        world.increment_change_tick();
        let mut tracker = ChangeTracker::new();
        tracker.update(&world);
        world.increment_change_tick();
        let off_at = world.change_tick();
        assert_eq!(world.set_component_enabled::<B>(e, false), Ok(true));
        assert_eq!(world.table_stamps(arch).unwrap().structure, off_at);
        world.increment_change_tick();
        let on_at = world.change_tick();
        assert_eq!(world.set_component_enabled::<B>(e, true), Ok(true));
        let stamps = world.table_stamps(arch).unwrap();
        assert_eq!(stamps.structure, on_at);
        let col_b = stamps.columns.iter().find(|c| c.component == b).unwrap();
        assert_eq!((col_b.added, col_b.changed), (on_at, on_at));
        world.increment_change_tick();
        assert_eq!(
            world.static_component_table_added(arch, b, tracker.last_run()),
            Some(true)
        );
        world.archetypes.check_stamps(world.change_tick()).unwrap();
    }

    #[test]
    fn the_check_clamps_stamps_with_the_rows_they_cover() {
        let mut world = World::new();
        let e = world.spawn_bundle((A(1),));
        let arch = archetype_of(&world, e);
        let far = Tick::new(crate::tick::MAX_CHANGE_AGE.wrapping_add(50));
        world.set_change_tick(far);
        world.check_change_ticks();
        world.archetypes.check_stamps(far).unwrap();
        for column in world.table_stamps(arch).unwrap().columns {
            assert!(far.relative_to(column.added).get() <= crate::tick::MAX_CHANGE_AGE);
            assert!(far.relative_to(column.changed).get() <= crate::tick::MAX_CHANGE_AGE);
        }
        let structure = world.table_stamps(arch).unwrap().structure;
        assert!(far.relative_to(structure).get() <= crate::tick::MAX_CHANGE_AGE);
    }

    #[test]
    fn a_filtered_data_query_skips_a_clean_table_and_still_finds_a_dirty_one() {
        use crate::query_data::Changed;
        let mut world = World::new();
        let clean = world.spawn_bundle((A(1),));
        let dirty = world.spawn_bundle((A(2), C(0)));
        world.increment_change_tick();
        let mut tracker = ChangeTracker::new();
        tracker.update(&world);
        world.increment_change_tick();
        world.get_static_mut::<A>(dirty).unwrap().0 = 20;
        world.increment_change_tick();
        let found: Vec<Entity> = world
            .query_data_filtered_since::<Entity, Changed<A>>(&tracker)
            .collect();
        assert_eq!(found, vec![dirty]);
        assert!(!found.contains(&clean));
    }

    #[test]
    fn windows_of_a_parallel_query_mark_the_column_once_before_they_split() {
        use crate::batching::BatchingStrategy;
        let mut world = World::new();
        let e = world.spawn_bundle((A(1),));
        for i in 0..40 {
            world.spawn_bundle((A(i),));
        }
        let arch = archetype_of(&world, e);
        let a = core_id::<A>(&world);
        world.increment_change_tick();
        let mut tracker = ChangeTracker::new();
        tracker.update(&world);
        world.increment_change_tick();
        let this_run = world.change_tick();
        let cell = world.as_world_cell();
        // SAFETY: the only live access.
        let batches = unsafe {
            cell.query_batches::<Mut<A>, ()>(
                &BatchingStrategy::fixed(4),
                4,
                this_run,
                Tick::default(),
            )
        };
        std::thread::scope(|scope| {
            for batch in batches {
                scope.spawn(move || {
                    for mut value in batch {
                        value.0 += 1;
                    }
                });
            }
        });
        world.increment_change_tick();
        assert_eq!(
            world.static_component_table_changed(arch, a, tracker.last_run()),
            Some(true)
        );
        assert_eq!(world.query_changed::<A>(&tracker).count(), 41);
        world.archetypes.check_stamps(world.change_tick()).unwrap();
    }

    /// A small deterministic generator, so a failure replays.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }

        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
    }

    type Snapshot = HashMap<u32, (Vec<Entity>, Tick)>;

    fn snapshot(world: &World) -> Snapshot {
        world
            .archetypes
            .archetypes
            .iter()
            .map(|(id, a)| {
                (
                    id.as_u32(),
                    (a.table.entities.to_vec(), a.table.entities.structure()),
                )
            })
            .collect()
    }

    /// Random structural changes, writes, toggles, disables and clock jumps.
    /// After every step: the stamps cover every row; the structure tick moved
    /// in exactly the tables whose entity list changed (or that saw a
    /// toggle); and the three change readers, which skip clean tables, agree
    /// with a brute-force walk over the raw row ticks for several `last_run`
    /// values.
    fn run_model(seed: u64, steps: usize) {
        let mut rng = Lcg(seed);
        let mut world = World::new();
        world.register_toggleable::<B>().unwrap();
        let mut entities: Vec<Entity> = Vec::new();
        let mut next_value = 0u32;
        for step in 0..steps {
            let before = snapshot(&world);
            let now = world.change_tick();
            let mut toggled = false;
            let pick = |rng: &mut Lcg, list: &Vec<Entity>| -> Option<Entity> {
                if list.is_empty() {
                    None
                } else {
                    Some(list[rng.below(list.len() as u32) as usize])
                }
            };
            next_value += 1;
            let op = rng.below(14);
            match op {
                0 => entities.push(world.spawn_bundle((A(next_value),))),
                1 => entities.push(world.spawn_bundle((A(next_value), B(next_value)))),
                2 => {
                    let e = world.spawn();
                    entities.push(e);
                }
                3 => {
                    if let Some(e) = pick(&mut rng, &entities) {
                        world.insert_static(e, C(next_value));
                    }
                }
                4 => {
                    if let Some(e) = pick(&mut rng, &entities) {
                        world.insert_static(e, B(next_value));
                    }
                }
                5 => {
                    if let Some(e) = pick(&mut rng, &entities) {
                        world.remove_static::<B>(e);
                    }
                }
                6 => {
                    if let Some(e) = pick(&mut rng, &entities) {
                        world.remove_static::<A>(e);
                    }
                }
                7 => {
                    if let Some(e) = pick(&mut rng, &entities) {
                        world.despawn(e);
                    }
                }
                8 => {
                    if let Some(e) = pick(&mut rng, &entities) {
                        if let Some(a) = world.get_static_mut::<A>(e) {
                            a.0 = next_value;
                        }
                    }
                }
                9 => {
                    for (_, mut a) in world.query_static_mut::<A>() {
                        if rng.below(3) == 0 {
                            a.0 = next_value;
                        }
                    }
                }
                10 => {
                    world.increment_change_tick();
                }
                11 => {
                    if let Some(e) = pick(&mut rng, &entities) {
                        let on = rng.below(2) == 0;
                        if let Ok(true) = world.set_component_enabled::<B>(e, on) {
                            toggled = true;
                        }
                    }
                }
                12 => {
                    if let Some(e) = pick(&mut rng, &entities) {
                        let on = rng.below(2) == 0;
                        world.set_disabled(e, on);
                    }
                }
                _ => {
                    if rng.below(40) == 0 {
                        // A clock jump, then the check. At most 10^9 ticks, which
                        // keeps a clamped age (MAX_CHANGE_AGE) plus the jump
                        // under 2^32: the contract of `check_change_ticks`,
                        // which a real world meets by running it every
                        // CHECK_TICK_THRESHOLD ticks. Many jumps in a row
                        // still carry old rows past the clamp limit.
                        let far = Tick::new(
                            world
                                .change_tick()
                                .get()
                                .wrapping_add(1 + rng.below(1_000_000_000)),
                        );
                        world.set_change_tick(far);
                        world.check_change_ticks();
                    } else {
                        world.increment_change_tick();
                    }
                }
            }

            let now_after = world.change_tick();
            world
                .archetypes
                .check_stamps(now_after)
                .unwrap_or_else(|e| panic!("seed {seed} step {step}: {e}"));

            // Structure ticks: moved exactly where the entity list moved.
            let after = snapshot(&world);
            for (id, (list, structure)) in &after {
                let (old_list, old_structure) = before
                    .get(id)
                    .cloned()
                    .unwrap_or_else(|| (Vec::new(), Tick::ZERO));
                if *list != old_list {
                    assert_eq!(
                        *structure, now,
                        "seed {seed} step {step}: archetype {id} changed rows but its structure tick did not move"
                    );
                } else if toggled && *structure == now {
                    // a toggle in this table: allowed
                } else if now_after == now {
                    assert_eq!(
                        *structure, old_structure,
                        "seed {seed} step {step}: archetype {id} kept its rows but its structure tick moved"
                    );
                }
            }

            // Readers agree with a brute-force walk over the raw row ticks, for
            // several trackers.
            let this_run = world.change_tick();
            let last_runs = [
                Tick::ZERO,
                this_run,
                Tick::new(this_run.get().wrapping_sub(1)),
                Tick::new(this_run.get().wrapping_sub(1 + rng.below(6))),
            ];
            let mut ids: Vec<ComponentId> = Vec::new();
            for id in [
                world.archetypes.existing_component_id::<A>(),
                world.archetypes.existing_component_id::<B>(),
                world.archetypes.existing_component_id::<C>(),
            ]
            .into_iter()
            .flatten()
            {
                ids.push(id);
            }
            for &last_run in &last_runs {
                let tracker = ChangeTracker::at(last_run);
                // The hint is a proof when it says no, for every type.
                for arch in after.keys() {
                    let arch = ArchetypeId::from_u32(*arch);
                    for &component in &ids {
                        let Some(rows) = world.archetypes.ticks_in(arch, component) else {
                            continue;
                        };
                        let any_changed = rows.iter().any(|t| t.is_changed(last_run, this_run));
                        let any_added = rows.iter().any(|t| t.is_added(last_run, this_run));
                        if world.static_component_table_changed(arch, component, last_run)
                            == Some(false)
                        {
                            assert!(
                                !any_changed,
                                "seed {seed} step {step}: a clean table had a changed row"
                            );
                        }
                        if world.static_component_table_added(arch, component, last_run)
                            == Some(false)
                        {
                            assert!(
                                !any_added,
                                "seed {seed} step {step}: a clean table had an added row"
                            );
                        }
                    }
                }
                // The typed readers (which skip clean tables) against the
                // rows. `A` and `C` are not toggleable, so every row counts.
                check_typed::<A>(&world, &tracker, seed, step);
                check_typed::<C>(&world, &tracker, seed, step);
            }
        }
    }

    /// `query_changed` and `query_added` for `T` against a walk over the
    /// visible archetypes' raw row ticks.
    fn check_typed<T: 'static>(world: &World, tracker: &ChangeTracker, seed: u64, step: usize) {
        let Some(id) = world.archetypes.existing_component_id::<T>() else {
            return;
        };
        let this_run = world.change_tick();
        for added_only in [false, true] {
            let mut brute: Vec<u64> = Vec::new();
            for arch in world.archetypes.archetypes_visible_with(id) {
                let archetype = world.archetypes.archetypes.get(arch).unwrap();
                let rows = world.archetypes.ticks_in(arch, id).unwrap();
                for (row, t) in rows.iter().enumerate() {
                    let hit = if added_only {
                        t.is_added(tracker.last_run(), this_run)
                    } else {
                        t.is_changed(tracker.last_run(), this_run)
                    };
                    if hit {
                        brute.push(archetype.table.entities[row].as_ffi());
                    }
                }
            }
            let mut got: Vec<u64> = if added_only {
                world
                    .query_added::<T>(tracker)
                    .map(|(e, _)| e.as_ffi())
                    .collect()
            } else {
                world
                    .query_changed::<T>(tracker)
                    .map(|(e, _)| e.as_ffi())
                    .collect()
            };
            brute.sort_unstable();
            got.sort_unstable();
            assert_eq!(
                got, brute,
                "seed {seed} step {step}: typed reader (added_only={added_only})"
            );
        }
    }

    #[test]
    fn random_operations_keep_the_stamps_covering_and_the_readers_exact() {
        for seed in 1..=40u64 {
            run_model(seed, 300);
        }
    }

    #[test]
    fn one_long_random_run() {
        run_model(0xC0FFEE, 4000);
    }
}
