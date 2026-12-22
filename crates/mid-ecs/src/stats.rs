// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs.md, section "stats.rs: world statistics (gap 2)"
// ============================================================================
//! A snapshot of what a [`World`] holds: how many entities, which archetypes
//! exist with how many rows each, and how many entities carry each Sparse
//! Shell component.
//!
//! [`World::stats`] returns plain data, owned and detached from the world, so
//! a tool can keep it, diff two of them, or send it somewhere without holding
//! a borrow. It reads counts that the storage already keeps; nothing is
//! recomputed per row, and nothing on a query or a structural-change path
//! knows it exists. The one thing recorded for it is each component type's
//! `std::any::type_name`, taken once when the type is first registered.
//!
//! Per-system run times are a different thing, read from the schedule
//! (`Schedule::system_timings`).

use crate::archetype::{ArchetypeId, TableStamps};
use crate::component::ComponentId;
use crate::world::World;

/// One archetype: an exact set of Archetype Core component types and the
/// table of entities that have exactly that set.
///
/// There is one table per archetype, so a list of these is also the list of
/// tables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchetypeStats {
    /// The archetype's id; the same `u32` the C API calls an archetype id.
    pub id: ArchetypeId,
    /// How many entities are in its table. Zero is normal: the empty archetype
    /// (id 0) is always listed, and a bundle insert leaves intermediate
    /// archetypes behind that no entity sat in.
    pub rows: usize,
    /// The component ids in its signature, in id order. These are Archetype
    /// Core ids, a numbering of their own: the same number can mean another
    /// type in the Sparse Shell.
    pub component_ids: Vec<ComponentId>,
    /// `std::any::type_name` of each component, same order and length as
    /// [`Self::component_ids`]. The compiler defines the text, so use it to
    /// show a type to a person, not to look one up.
    pub component_names: Vec<&'static str>,
    /// The table's change stamps (gap 13): the tick of the last structure
    /// change and, per column, the conservative added and changed ticks. See
    /// [`crate::TableStamps`] and `World::changed_archetypes`.
    pub stamps: TableStamps,
}

impl ArchetypeStats {
    /// `(id, name)` for each component in the signature.
    pub fn components(&self) -> impl Iterator<Item = (ComponentId, &'static str)> + '_ {
        self.component_ids
            .iter()
            .copied()
            .zip(self.component_names.iter().copied())
    }
}

/// One Sparse Shell component type and how many entities hold it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellComponentStats {
    /// The type's Sparse Shell id (a numbering of its own, see
    /// [`ArchetypeStats::component_ids`]).
    pub id: ComponentId,
    /// `std::any::type_name` of the type.
    pub name: &'static str,
    /// How many entities hold it now. A type everyone has lost stays listed
    /// with zero.
    pub entities: usize,
}

/// What [`World::stats`] returns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorldStats {
    /// Live entities, the same number as [`World::entity_count`].
    pub entities: usize,
    /// Every archetype, in id order, empty ones included.
    pub archetypes: Vec<ArchetypeStats>,
    /// Every Sparse Shell component type that has storage, in id order.
    pub shell: Vec<ShellComponentStats>,
    /// How many observers the world has, the same number as
    /// [`World::observer_count`].
    pub observers: usize,
}

impl WorldStats {
    /// How many archetypes (and so how many tables) exist.
    pub fn archetype_count(&self) -> usize {
        self.archetypes.len()
    }

    /// How many archetypes hold at least one entity.
    pub fn occupied_archetype_count(&self) -> usize {
        self.archetypes.iter().filter(|a| a.rows > 0).count()
    }

    /// How many Sparse Shell component types have storage.
    pub fn shell_type_count(&self) -> usize {
        self.shell.len()
    }

    /// The rows of every table added up. Every live entity sits in exactly one
    /// table (the empty one until it gets an Archetype Core component), so
    /// this equals [`Self::entities`] for a world whose entities were all
    /// spawned in the ordinary way.
    pub fn total_rows(&self) -> usize {
        self.archetypes.iter().map(|a| a.rows).sum()
    }
}

impl World {
    /// A snapshot of the world's contents: see [`WorldStats`].
    ///
    /// Cost is proportional to the number of archetypes and Shell types, never
    /// to the number of entities. Takes `&self`, so it can be called through a
    /// shared borrow while nothing is changing the world.
    pub fn stats(&self) -> WorldStats {
        WorldStats {
            entities: self.entity_count(),
            archetypes: self.archetypes.stats_rows(),
            shell: self.components.stats_rows(),
            observers: self.observer_count(),
        }
    }
}

/// The single-number and single-archetype reads the C API is built from.
/// Crate-private: Rust callers use [`World::stats`], which holds the same
/// numbers; these exist so a C call for one count does not build a whole
/// snapshot.
impl World {
    /// How many archetypes exist.
    pub(crate) fn archetype_count(&self) -> usize {
        self.archetypes.archetype_total()
    }

    /// How many Sparse Shell component types have storage.
    pub(crate) fn shell_type_count(&self) -> usize {
        self.components.type_count()
    }

    /// Rows in one archetype's table; `None` if it does not exist.
    pub(crate) fn archetype_row_count(&self, id: ArchetypeId) -> Option<usize> {
        self.archetypes.rows_in(id)
    }

    /// The component ids in one archetype's signature; `None` if it does not
    /// exist.
    pub(crate) fn archetype_component_ids(&self, id: ArchetypeId) -> Option<&[ComponentId]> {
        self.archetypes.components_in(id)
    }

    /// The type name of an Archetype Core component; `None` for an id the
    /// Core never assigned.
    pub(crate) fn static_component_name(&self, id: ComponentId) -> Option<&'static str> {
        self.archetypes.name_of(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    struct Pos(f32);
    #[derive(Debug, PartialEq)]
    struct Vel(f32);
    #[derive(Debug, PartialEq)]
    struct Tag;
    #[derive(Debug, PartialEq)]
    struct Mood(u8);
    #[derive(Debug, PartialEq)]
    struct Aura(u8);

    fn row_for<'a>(stats: &'a WorldStats, names: &[&str]) -> Option<&'a ArchetypeStats> {
        stats.archetypes.iter().find(|a| {
            a.component_names.len() == names.len()
                && names
                    .iter()
                    .all(|n| a.component_names.iter().any(|c| c.ends_with(n)))
        })
    }

    #[test]
    fn a_new_world_has_the_empty_archetype_and_nothing_else() {
        let stats = World::new().stats();
        assert_eq!(stats.entities, 0);
        assert_eq!(stats.archetype_count(), 1);
        assert_eq!(stats.archetypes[0].id.as_u32(), 0);
        assert_eq!(stats.archetypes[0].rows, 0);
        assert!(stats.archetypes[0].component_ids.is_empty());
        assert!(stats.archetypes[0].component_names.is_empty());
        assert_eq!(stats.shell_type_count(), 0);
        assert_eq!(stats.occupied_archetype_count(), 0);
        assert_eq!(stats.total_rows(), 0);
    }

    #[test]
    fn the_observer_count_follows_adding_and_removing_observers() {
        use crate::observer::{Add, On};
        let mut world = World::new();
        assert_eq!(world.stats().observers, 0);
        let first = world.add_observer(|_on: On<Add<Pos>>| {});
        let e = world.spawn();
        world.observe(e, |_on: On<Add<Vel>>| {});
        assert_eq!(world.stats().observers, 2);
        assert_eq!(world.stats().observers, world.observer_count());
        world.remove_observer(first);
        assert_eq!(world.stats().observers, 1);
    }

    #[test]
    fn spawned_entities_without_components_sit_in_the_empty_archetype() {
        let mut world = World::new();
        world.spawn();
        world.spawn();
        world.spawn();
        let stats = world.stats();
        assert_eq!(stats.entities, 3);
        assert_eq!(stats.archetypes[0].rows, 3);
        assert_eq!(stats.total_rows(), 3);
        assert_eq!(stats.occupied_archetype_count(), 1);
    }

    #[test]
    fn rows_follow_entities_through_inserts_migrations_and_despawns() {
        let mut world = World::new();
        let a = world.spawn();
        let b = world.spawn();
        let c = world.spawn();
        world.insert_static(a, Pos(1.0));
        world.insert_static(b, Pos(2.0));
        world.insert_static(b, Vel(2.0));
        world.insert_static(c, Pos(3.0));
        world.insert_static(c, Vel(3.0));

        let stats = world.stats();
        assert_eq!(stats.entities, 3);
        assert_eq!(row_for(&stats, &["Pos"]).unwrap().rows, 1);
        assert_eq!(row_for(&stats, &["Pos", "Vel"]).unwrap().rows, 2);
        assert_eq!(stats.total_rows(), stats.entities);

        // `b` loses Vel: it migrates from {Pos, Vel} to {Pos}.
        world.remove_static::<Vel>(b);
        let stats = world.stats();
        assert_eq!(row_for(&stats, &["Pos"]).unwrap().rows, 2);
        assert_eq!(row_for(&stats, &["Pos", "Vel"]).unwrap().rows, 1);

        // Despawning removes the row, and the archetype stays listed.
        world.despawn(c);
        let stats = world.stats();
        assert_eq!(stats.entities, 2);
        assert_eq!(row_for(&stats, &["Pos", "Vel"]).unwrap().rows, 0);
        assert_eq!(stats.total_rows(), stats.entities);
    }

    #[test]
    fn archetype_names_and_ids_line_up_and_are_in_id_order() {
        let mut world = World::new();
        let e = world.spawn();
        world.insert_static(e, Pos(0.0));
        world.insert_static(e, Vel(0.0));
        let stats = world.stats();

        let ids: Vec<u32> = stats.archetypes.iter().map(|a| a.id.as_u32()).collect();
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        assert_eq!(ids, sorted, "archetypes come back in id order");

        for archetype in &stats.archetypes {
            assert_eq!(
                archetype.component_ids.len(),
                archetype.component_names.len()
            );
            assert_eq!(
                archetype.components().count(),
                archetype.component_ids.len()
            );
        }
        let both = row_for(&stats, &["Pos", "Vel"]).unwrap();
        assert_eq!(both.rows, 1);
        let names: Vec<&str> = both.components().map(|(_, n)| n).collect();
        assert!(names.iter().any(|n| n.ends_with("Pos")));
        assert!(names.iter().any(|n| n.ends_with("Vel")));
        assert!(
            names.iter().all(|n| n.contains("stats::tests::")),
            "the name is the type's full path: {names:?}"
        );
    }

    #[test]
    fn a_bundle_insert_leaves_zero_row_intermediate_archetypes_listed() {
        let mut world = World::new();
        let e = world.spawn();
        world.insert_bundle(e, (Tag, Pos(1.0), Vel(1.0)));
        let stats = world.stats();
        // Only the full set holds the entity; the archetypes on the way to
        // it (see `insert_bundle`) exist with no rows.
        assert_eq!(stats.occupied_archetype_count(), 1);
        assert_eq!(row_for(&stats, &["Tag", "Pos", "Vel"]).unwrap().rows, 1);
        assert!(stats.archetype_count() > stats.occupied_archetype_count());
        assert!(stats.archetypes.iter().filter(|a| a.rows == 0).count() >= 2);
        assert_eq!(stats.total_rows(), stats.entities);
    }

    #[test]
    fn spawn_bundle_goes_straight_to_its_archetype() {
        let mut world = World::new();
        world.spawn_bundle((Pos(1.0), Vel(1.0)));
        world.spawn_bundle((Pos(2.0), Vel(2.0)));
        let stats = world.stats();
        assert_eq!(stats.entities, 2);
        assert_eq!(row_for(&stats, &["Pos", "Vel"]).unwrap().rows, 2);
        assert_eq!(stats.total_rows(), 2);
    }

    #[test]
    fn shell_types_count_their_holders_and_keep_zero_after_removal() {
        let mut world = World::new();
        let a = world.spawn();
        let b = world.spawn();
        let c = world.spawn();
        world.insert(a, Mood(1));
        world.insert(b, Mood(2));
        world.insert(c, Aura(3));

        let stats = world.stats();
        assert_eq!(stats.shell_type_count(), 2);
        let mood = stats
            .shell
            .iter()
            .find(|s| s.name.ends_with("Mood"))
            .unwrap();
        let aura = stats
            .shell
            .iter()
            .find(|s| s.name.ends_with("Aura"))
            .unwrap();
        assert_eq!(mood.entities, 2);
        assert_eq!(aura.entities, 1);

        world.remove::<Mood>(a);
        world.remove::<Mood>(b);
        let stats = world.stats();
        let mood = stats
            .shell
            .iter()
            .find(|s| s.name.ends_with("Mood"))
            .unwrap();
        assert_eq!(mood.entities, 0, "a type everyone lost stays listed");
        assert_eq!(stats.shell_type_count(), 2);

        // Shell data is not in any table.
        assert_eq!(stats.archetypes[0].rows, 3);
    }

    #[test]
    fn shell_stats_are_in_id_order_and_ids_are_distinct() {
        let mut world = World::new();
        let e = world.spawn();
        world.insert(e, Mood(1));
        world.insert(e, Aura(1));
        let stats = world.stats();
        let ids: Vec<u32> = stats.shell.iter().map(|s| s.id.as_u32()).collect();
        assert_eq!(ids.len(), 2);
        assert!(ids[0] < ids[1]);
    }

    #[test]
    fn a_shell_type_registered_for_ffi_but_never_inserted_is_not_listed() {
        // `register_ffi_component` gives the type an id and a name but creates
        // no column; a row appears with the first insert.
        #[derive(zerocopy::IntoBytes, zerocopy::Immutable, zerocopy::KnownLayout)]
        #[repr(C)]
        struct Ffi {
            v: u32,
        }
        let mut world = World::new();
        world.register_ffi_component::<Ffi>("Ffi");
        assert_eq!(world.stats().shell_type_count(), 0);
        let e = world.spawn();
        world.insert(e, Ffi { v: 1 });
        assert_eq!(world.stats().shell_type_count(), 1);
    }

    #[test]
    fn shell_and_core_are_reported_side_by_side() {
        let mut world = World::new();
        let e = world.spawn();
        world.insert_static(e, Pos(1.0));
        world.insert(e, Mood(1));
        let stats = world.stats();
        assert_eq!(stats.entities, 1);
        assert_eq!(row_for(&stats, &["Pos"]).unwrap().rows, 1);
        assert_eq!(stats.shell_type_count(), 1);
        assert_eq!(stats.shell[0].entities, 1);
    }

    #[test]
    fn a_snapshot_is_detached_from_the_world() {
        let mut world = World::new();
        let e = world.spawn();
        world.insert_static(e, Pos(1.0));
        let before = world.stats();
        world.spawn();
        let after = world.stats();
        assert_eq!(before.entities, 1, "the first snapshot did not move");
        assert_eq!(after.entities, 2);
        assert_ne!(before, after);
        assert_eq!(before, before.clone());
    }

    #[test]
    fn entity_count_agrees_with_the_world() {
        let mut world = World::new();
        for _ in 0..10 {
            world.spawn();
        }
        assert_eq!(world.stats().entities, world.entity_count());
    }
}
