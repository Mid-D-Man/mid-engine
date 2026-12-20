// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-toggle.md, section "Storage: `archetype/toggle_store.rs`"
// ============================================================================
//! The off bits of toggleable Archetype Core components (gap 6b).
//!
//! A component type that was registered toggleable (`World::register_toggleable`)
//! can be switched off on one entity without being removed: its value, its
//! change ticks and the entity's archetype all stay as they are, and queries
//! stop seeing it (`toggle.rs`). What this file keeps is the switch itself:
//! per table, per toggleable column, one bit per row, set when the row's
//! component is off.
//!
//! Three properties the rest of the crate leans on:
//!
//! - **Lazy.** A column has bits in a table only while at least one of its
//!   rows is off. A table that has no off row has an empty `Table::off`, so
//!   every structural move pays one `is_empty` test and nothing else, and a
//!   world that never toggles anything never allocates here.
//! - **Rows, not entities.** The bits are indexed by row, like the ticks, so
//!   they move with the row: [`Table::take_toggles`] and [`Table::put_toggles`]
//!   are called at every place a row leaves or enters a table (insert,
//!   remove, the bundle forms, the FFI writes, despawn). The off state
//!   therefore follows the entity through an archetype change, and a swap
//!   remove carries the last row's bits into the hole it fills.
//! - **Rows at or past the table's length are always clear.** A swap remove
//!   clears the vacated last row, so a pushed row starts "on" without the
//!   pusher having to say so.
//!
//! Child module of `archetype`, not a sibling: `Table`, `Archetype` and
//! `Archetypes` are private there, and a child sees them without anything
//! being widened.

use std::any::TypeId;

use super::{ArchetypeId, Archetypes, Table};
use crate::component::ComponentId;
use crate::tick::Tick;
use crate::world::Entity;

/// The off bits of one column of one table: bit `r` set means row `r`'s
/// component is switched off.
#[derive(Debug, Default, Clone)]
pub(crate) struct OffBits {
    words: Vec<u64>,
    /// How many bits are set. Kept so a table can tell, without scanning,
    /// whether a column has any off row, and so an emptied column can be
    /// dropped.
    count: usize,
}

impl OffBits {
    /// Whether row `row` is off. A row past the allocated words is on.
    #[inline]
    pub(crate) fn is_off(&self, row: usize) -> bool {
        self.words
            .get(row >> 6)
            .is_some_and(|word| (word >> (row & 63)) & 1 != 0)
    }

    /// How many rows are off.
    #[inline]
    pub(crate) fn count(&self) -> usize {
        self.count
    }

    /// Sets row `row` off (`true`) or on (`false`). `true` if the bit
    /// changed.
    pub(crate) fn set(&mut self, row: usize, off: bool) -> bool {
        let word = row >> 6;
        let mask = 1u64 << (row & 63);
        if off {
            if word >= self.words.len() {
                self.words.resize(word + 1, 0);
            }
            if self.words[word] & mask != 0 {
                return false;
            }
            self.words[word] |= mask;
            self.count += 1;
            true
        } else {
            match self.words.get_mut(word) {
                Some(w) if *w & mask != 0 => {
                    *w &= !mask;
                    self.count -= 1;
                    true
                }
                _ => false,
            }
        }
    }

    /// The bit counterpart of `Vec::swap_remove(row)` on a column of
    /// `last + 1` rows: returns row `row`'s bit, moves the bit of row `last`
    /// into row `row` and clears row `last`.
    pub(crate) fn swap_remove(&mut self, row: usize, last: usize) -> bool {
        let removed = self.is_off(row);
        if row != last {
            let moved = self.is_off(last);
            self.set(row, moved);
        }
        self.set(last, false);
        removed
    }

    /// The rows from `from` up to `len` that are on, as runs of
    /// consecutive rows (`start..end`).
    #[cfg(test)]
    pub(crate) fn on_runs(&self, len: usize) -> Vec<std::ops::Range<usize>> {
        let mut runs = Vec::new();
        let mut start = None;
        for row in 0..len {
            match (self.is_off(row), start) {
                (false, None) => start = Some(row),
                (true, Some(s)) => {
                    runs.push(s..row);
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = start {
            runs.push(s..len);
        }
        runs
    }
}

/// The toggleable components that were off in one row at the moment it
/// left a table: what [`Table::take_toggles`] hands to
/// [`Table::put_toggles`] on the table the row enters. `None` (the usual
/// case) means nothing was off and costs no allocation.
#[derive(Debug, Default)]
pub(crate) struct Toggles(Option<Vec<ComponentId>>);

impl Toggles {
    /// Whether anything was off.
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}

impl Table {
    /// Whether this table has any row with a toggleable component off.
    #[inline]
    pub(crate) fn has_off_rows(&self) -> bool {
        !self.off.is_empty()
    }

    /// Whether row `row`'s `id` is off. `false` when the column has no off
    /// row, or the table has no such column.
    #[inline]
    pub(crate) fn is_off(&self, id: ComponentId, row: usize) -> bool {
        self.off.get(id).is_some_and(|bits| bits.is_off(row))
    }

    /// How many rows of this table have `id` off.
    #[inline]
    pub(crate) fn off_count(&self, id: ComponentId) -> usize {
        self.off.get(id).map_or(0, OffBits::count)
    }

    /// The off bits of `id` in this table, if any row has it off.
    #[inline]
    pub(crate) fn off_bits(&self, id: ComponentId) -> Option<&OffBits> {
        self.off.get(id)
    }

    /// Sets row `row`'s `id` off or on. `true` if the state changed. The
    /// column's bits are created on the first off row and dropped when the
    /// last one is switched on.
    pub(crate) fn set_off(&mut self, id: ComponentId, row: usize, off: bool) -> bool {
        if off {
            if !self.off.contains(id) {
                self.off.insert(id, OffBits::default());
            }
            self.off
                .get_mut(id)
                .expect("just ensured present")
                .set(row, true)
        } else {
            let Some(bits) = self.off.get_mut(id) else {
                return false;
            };
            let changed = bits.set(row, false);
            if bits.count() == 0 {
                self.off.remove(id);
            }
            changed
        }
    }

    /// Takes row `row` out of every column's bits, the bit counterpart of
    /// the `swap_remove` the caller does on the columns, ticks and entity
    /// list: the last row's bits (row `last`) fill the hole. Returns the
    /// components that were off in the removed row. Call it while the
    /// table still has `last + 1` rows.
    pub(crate) fn take_toggles(&mut self, row: usize, last: usize) -> Toggles {
        if self.off.is_empty() {
            return Toggles(None);
        }
        let mut was_off = Vec::new();
        let mut emptied = Vec::new();
        for (id, bits) in self.off.iter_mut() {
            if bits.swap_remove(row, last) {
                was_off.push(id);
            }
            if bits.count() == 0 {
                emptied.push(id);
            }
        }
        for id in emptied {
            self.off.remove(id);
        }
        Toggles((!was_off.is_empty()).then_some(was_off))
    }

    /// Puts the off state of a row that arrived from another table into row
    /// `row` (the row the caller just pushed). A component this table has no
    /// column for is dropped: it was removed on the way.
    pub(crate) fn put_toggles(&mut self, row: usize, toggles: Toggles) {
        let Some(ids) = toggles.0 else {
            return;
        };
        for id in ids {
            if self.columns.contains(id) {
                self.set_off(id, row, true);
            }
        }
    }
}

impl Archetypes {
    /// Records that `type_id` was registered toggleable, and marks its id if
    /// it has one already. A type with none (not held in the Core yet, or
    /// kept in the Sparse Shell for good) is marked when its id is issued, if
    /// ever: registering never issues one, so a Shell type stays out of the
    /// Core's numbering altogether.
    pub(crate) fn mark_toggleable_type(&mut self, type_id: TypeId) {
        self.toggle_types.insert(type_id, ());
        if let Some(id) = self.existing_id_of_type(type_id) {
            self.mark_toggleable(id);
        }
    }

    /// Marks `id` toggleable. Idempotent. A component may be switched off
    /// only after this.
    pub(crate) fn mark_toggleable(&mut self, id: ComponentId) {
        let index = id.as_u32() as usize;
        if self.toggleable.len() <= index {
            self.toggleable.resize(index + 1, false);
        }
        self.toggleable[index] = true;
    }

    /// Whether `id` was marked toggleable.
    #[inline]
    pub(crate) fn is_toggleable(&self, id: ComponentId) -> bool {
        self.toggleable
            .get(id.as_u32() as usize)
            .copied()
            .unwrap_or(false)
    }

    /// Whether any component has ever been switched off in this world. It
    /// only ever goes from `false` to `true`; every query reads it once and
    /// takes the code it had before toggles existed while it is `false`.
    #[inline]
    pub(crate) fn any_off(&self) -> bool {
        self.any_off
    }

    /// The off bits of `id` in archetype `archetype_id`'s table, if any row
    /// of it is off there. Row `r` of the table is bit `r`.
    pub(crate) fn off_bits_of(
        &self,
        archetype_id: ArchetypeId,
        id: ComponentId,
    ) -> Option<&OffBits> {
        self.archetypes.get(archetype_id)?.table.off_bits(id)
    }

    /// Whether some row of some archetype has `id` switched off right now.
    /// Queries ask this once, when they are built, for each toggleable type
    /// they name; it walks the archetypes, never the rows.
    pub(crate) fn id_has_off(&self, id: ComponentId) -> bool {
        self.archetypes
            .iter()
            .any(|(_, archetype)| archetype.table.off_count(id) > 0)
    }

    /// Whether `entity`'s `id` is switched off. `false` for an entity with no
    /// location, one without `id`, and a component that is on.
    pub(crate) fn is_off(&self, entity: Entity, id: ComponentId) -> bool {
        if !self.any_off {
            return false;
        }
        let Some(location) = self.locations.get(entity) else {
            return false;
        };
        self.archetypes
            .get(location.archetype_id)
            .is_some_and(|archetype| archetype.table.is_off(id, location.row))
    }

    /// Stamps `entity`'s `id` as added and changed at `tick`: what switching
    /// the component back on does, since to a query it has just appeared.
    /// `false` if the entity has no such column or tick entry.
    pub(crate) fn restamp(&mut self, entity: Entity, id: ComponentId, tick: Tick) -> bool {
        let Some(location) = self.locations.get(entity).copied() else {
            return false;
        };
        let Some(archetype) = self.archetypes.get_mut(location.archetype_id) else {
            return false;
        };
        // The component just appeared to queries: stamp its column added and
        // changed (and the table's structure, since a row's visible set moved).
        if let Some(stamp) = archetype.table.ticks.stamp(id) {
            stamp.mark_entered(tick);
        }
        archetype.table.entities.mark_structure(tick);
        let Some(ticks) = archetype.table.ticks.get_mut_at(id, tick) else {
            return false;
        };
        match ticks.as_mut_slice().get_mut(location.row) {
            Some(row_ticks) => {
                row_ticks.added = tick;
                row_ticks.changed = tick;
                true
            }
            None => false,
        }
    }

    /// Switches `entity`'s `id` off (`off == true`) or on. `Some(changed)`
    /// when the entity has the component and it was toggleable; `None`
    /// otherwise (no location, no such column, not toggleable).
    pub(crate) fn set_off(&mut self, entity: Entity, id: ComponentId, off: bool) -> Option<bool> {
        let now = self.now;
        if !self.is_toggleable(id) {
            return None;
        }
        let location = *self.locations.get(entity)?;
        let archetype = self.archetypes.get_mut(location.archetype_id)?;
        if !archetype.component_ids.contains(&id) {
            return None;
        }
        let changed = archetype.table.set_off(id, location.row, off);
        if changed {
            // The rows a query sees in this table moved (off) or came back (on).
            archetype.table.entities.mark_structure(now);
        }
        if off && changed {
            self.any_off = true;
        }
        Some(changed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fresh_column_has_every_row_on() {
        let bits = OffBits::default();
        assert!(!bits.is_off(0));
        assert!(!bits.is_off(1_000_000));
        assert_eq!(bits.count(), 0);
    }

    #[test]
    fn set_reports_a_change_only_when_the_bit_moves() {
        let mut bits = OffBits::default();
        assert!(bits.set(5, true));
        assert!(!bits.set(5, true));
        assert!(bits.is_off(5));
        assert_eq!(bits.count(), 1);
        assert!(bits.set(5, false));
        assert!(!bits.set(5, false));
        assert!(!bits.is_off(5));
        assert_eq!(bits.count(), 0);
    }

    #[test]
    fn clearing_a_row_past_the_words_is_a_no_op() {
        let mut bits = OffBits::default();
        assert!(!bits.set(9_999, false));
        assert_eq!(bits.count(), 0);
    }

    #[test]
    fn bits_in_different_words_are_independent() {
        let mut bits = OffBits::default();
        for row in [0, 63, 64, 65, 127, 128, 1000] {
            assert!(bits.set(row, true));
        }
        assert_eq!(bits.count(), 7);
        for row in 0..1100 {
            let expected = matches!(row, 0 | 63 | 64 | 65 | 127 | 128 | 1000);
            assert_eq!(bits.is_off(row), expected, "row {row}");
        }
    }

    #[test]
    fn swap_remove_moves_the_last_bit_into_the_hole() {
        let mut bits = OffBits::default();
        bits.set(2, true);
        bits.set(7, true);
        // 8 rows, remove row 2 (off): row 7 (off) fills it.
        assert!(bits.swap_remove(2, 7));
        assert!(bits.is_off(2));
        assert!(!bits.is_off(7));
        assert_eq!(bits.count(), 1);
    }

    #[test]
    fn swap_remove_of_an_on_row_pulls_an_off_last_row_in() {
        let mut bits = OffBits::default();
        bits.set(7, true);
        assert!(!bits.swap_remove(3, 7));
        assert!(bits.is_off(3));
        assert!(!bits.is_off(7));
        assert_eq!(bits.count(), 1);
    }

    #[test]
    fn swap_remove_of_an_off_row_pulls_an_on_last_row_in() {
        let mut bits = OffBits::default();
        bits.set(3, true);
        assert!(bits.swap_remove(3, 7));
        assert!(!bits.is_off(3));
        assert_eq!(bits.count(), 0);
    }

    #[test]
    fn swap_remove_of_the_last_row_clears_it() {
        let mut bits = OffBits::default();
        bits.set(7, true);
        assert!(bits.swap_remove(7, 7));
        assert!(!bits.is_off(7));
        assert_eq!(bits.count(), 0);
    }

    #[test]
    fn on_runs_lists_the_stretches_of_on_rows() {
        let mut bits = OffBits::default();
        bits.set(0, true);
        bits.set(3, true);
        bits.set(4, true);
        assert_eq!(bits.on_runs(8), vec![1..3, 5..8]);
        assert_eq!(bits.on_runs(0), Vec::<std::ops::Range<usize>>::new());
        let none = OffBits::default();
        assert_eq!(none.on_runs(4), vec![0..4]);
    }

    #[test]
    fn default_toggles_hold_nothing() {
        assert!(Toggles::default().is_empty());
    }
}
