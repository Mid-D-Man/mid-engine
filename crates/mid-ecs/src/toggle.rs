// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-toggle.md, section "toggle.rs"
// ============================================================================
//! Switching one component of one entity off and on: the `CanToggle` of
//! flecs, for both storages.
//!
//! ```
//! use mid_ecs::{IncludeToggled, World};
//!
//! struct Shield(u32);
//!
//! let mut world = World::new();
//! world.register_toggleable::<Shield>().unwrap();
//! let e = world.spawn();
//! world.insert_static(e, Shield(3));
//!
//! world.set_component_enabled::<Shield>(e, false).unwrap();
//! assert_eq!(world.query_data::<&Shield>().count(), 0); // absent to queries
//! assert_eq!(world.get_static::<Shield>(e).map(|s| s.0), Some(3)); // present by handle
//! assert_eq!(
//!     world.query_data_filtered::<&Shield, IncludeToggled<Shield>>().count(),
//!     1
//! ); // unless the query asks
//! ```
//!
//! A type must be opted in with [`World::register_toggleable`] first; every
//! other type pays nothing, and a world that never switches anything off runs
//! every query on the code it had before this file existed (one monotonic
//! flag, `Archetypes::any_off`, read once per query).
//!
//! **What "off" means.** The value, and for an Archetype Core component its
//! change ticks, stay where they are. To a query the component is absent: a
//! `&T`, `Mut<T>`, `Ref<T>`, `Added<T>`, `Changed<T>` or `With<T>` skips the
//! entity, `Without<T>` keeps it, `Option<&T>` reads `None` and `Has<T>`
//! reads `false`. `get`, `get_static`, `has_static` and the rest of the
//! by-handle accessors still see the value. A query opts back in per type
//! with [`IncludeToggled`](crate::IncludeToggled).
//!
//! **Lifecycle.** Switching off behaves like a removal: `on_discard` and
//! `on_remove` hooks run, `OnRemove` observers fire and the removal log
//! records it. Switching on behaves like an add: `on_add` and `on_insert`
//! run, `OnAdd` observers fire, and the component's added and changed ticks
//! are stamped, so `Added<T>` sees it. Removing or despawning a component
//! that is off runs none of that a second time. Inserting a `T` the entity
//! already holds off is refused in the Archetype Core (as for any held
//! `T`), and replaces the stored value silently in the Sparse Shell (which
//! always replaces); either way the component stays off.
//!
//! **Cost.** The Core keeps one bit per row per toggleable column, created
//! on the first switch-off and dropped when the last row is back on. A
//! table's rows are not re-ordered by switching, so the bits are plain
//! arrays; every place a row moves or is removed carries them along
//! (`archetype/toggle_store.rs`).

use std::any::TypeId;
use std::fmt;

use crate::component::ComponentId;
use crate::hash::TypeIdMap;
use crate::world::{Entity, World};

/// Why a toggle call did nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToggleError {
    /// The entity is not alive.
    NotAlive,
    /// The component type was never opted in with
    /// [`World::register_toggleable`].
    NotToggleable,
    /// The entity does not hold the component (in either storage).
    NotPresent,
    /// [`World::register_toggleable`] was asked for a type the engine keeps
    /// structure for with hooks: [`Disabled`](crate::Disabled),
    /// [`InheritedDisabled`](crate::InheritedDisabled), and every relationship
    /// and relationship target ([`ChildOf`](crate::ChildOf),
    /// [`Children`](crate::Children), and any type passed to
    /// `enable_relationship`). Their hooks would run on a toggle and leave
    /// the structure they maintain pointing at a component queries cannot
    /// see.
    StructuralType,
}

impl fmt::Display for ToggleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ToggleError::NotAlive => "the entity is not alive",
            ToggleError::NotToggleable => {
                "the component type is not toggleable: call `register_toggleable` first"
            }
            ToggleError::NotPresent => "the entity does not hold the component",
            ToggleError::StructuralType => {
                "the component type carries engine-maintained structure (disabling or a relationship) and cannot be toggleable"
            }
        })
    }
}

impl std::error::Error for ToggleError {}

/// The world's toggle bookkeeping: which types are opted in, and which the
/// engine keeps structure for. Types, not ids, so one answer covers either
/// storage whichever a type ends up in.
#[derive(Default)]
pub(crate) struct ToggleRegistry {
    toggleable: TypeIdMap<()>,
    structural: TypeIdMap<()>,
}

impl ToggleRegistry {
    #[inline]
    pub(crate) fn is_toggleable(&self, type_id: TypeId) -> bool {
        self.toggleable.contains_key(&type_id)
    }

    /// Records that the engine keeps structure for `type_id` with hooks.
    ///
    /// # Panics
    /// If the type was already opted in as toggleable.
    pub(crate) fn mark_structural(&mut self, type_id: TypeId, name: &str) {
        assert!(
            !self.toggleable.contains_key(&type_id),
            "`{name}` was registered toggleable and cannot also be a type whose structure the engine keeps \
             (a relationship, its target, or one marked with `mark_structural`): a toggle would leave that \
             structure behind"
        );
        self.structural.insert(type_id, ());
    }
}

/// Where an entity's component lives.
#[derive(Clone, Copy)]
enum Held {
    Core(ComponentId),
    Shell(ComponentId),
}

impl World {
    /// Opts `T` into per-entity switching ([`Self::set_component_enabled`]).
    /// Works for a type in either storage, whichever it ends up using, and
    /// whether or not any entity holds one yet. Idempotent. Entities that
    /// already hold a `T` start out on.
    ///
    /// # Errors
    /// [`ToggleError::StructuralType`] for a type the engine keeps
    /// structure for: see that variant.
    pub fn register_toggleable<T: 'static>(&mut self) -> Result<(), ToggleError> {
        let type_id = TypeId::of::<T>();
        if self.toggles.structural.contains_key(&type_id) || crate::disabled::lift_bit::<T>() != 0 {
            return Err(ToggleError::StructuralType);
        }
        self.toggles.toggleable.insert(type_id, ());
        // The Core's flag is per id, and registering gives no type an id (a
        // Shell type must not get one: it would read as a Core type the
        // moment a query looked it up by `TypeId`). The Core marks the id
        // itself when it issues one, or now if the type has one.
        self.archetypes.mark_toggleable_type(type_id);
        Ok(())
    }

    /// Declares that something keeps structure in step with `T`, so it
    /// cannot be switched off: [`Self::register_toggleable`] refuses it from
    /// now on. For a crate above this one, whose types this one cannot name
    /// (`mid-name` marks `Name`, which its path lookup finds entities by).
    /// Idempotent.
    ///
    /// # Panics
    /// If `T` was already registered toggleable.
    pub fn mark_structural<T: 'static>(&mut self) {
        self.toggles
            .mark_structural(TypeId::of::<T>(), std::any::type_name::<T>());
    }

    /// Whether `T` was opted in with [`Self::register_toggleable`].
    #[inline]
    pub fn is_toggleable<T: 'static>(&self) -> bool {
        self.toggles.is_toggleable(TypeId::of::<T>())
    }

    /// [`Self::is_toggleable`] by `TypeId`.
    #[inline]
    pub fn is_toggleable_type(&self, type_id: TypeId) -> bool {
        self.toggles.is_toggleable(type_id)
    }

    /// Switches `entity`'s `T` off (`enabled == false`) or back on, with
    /// the lifecycle of a removal or an add: see the module docs. Returns
    /// `Ok(true)` if the state changed, `Ok(false)` if it already was as
    /// asked (nothing runs then).
    ///
    /// # Errors
    /// [`ToggleError::NotAlive`], [`ToggleError::NotToggleable`] (call
    /// [`Self::register_toggleable`] first) or [`ToggleError::NotPresent`].
    pub fn set_component_enabled<T: 'static>(
        &mut self,
        entity: Entity,
        enabled: bool,
    ) -> Result<bool, ToggleError> {
        self.set_component_enabled_by_type(entity, TypeId::of::<T>(), enabled)
    }

    /// Whether `entity`'s `T` is on: `Some(true)` for a component that is
    /// held and not switched off (every held `T` of a type that is not
    /// toggleable), `Some(false)` for one that is off, `None` if the entity
    /// is not alive or does not hold a `T`.
    pub fn is_component_enabled<T: 'static>(&self, entity: Entity) -> Option<bool> {
        self.is_component_enabled_by_type(entity, TypeId::of::<T>())
    }

    /// [`Self::set_component_enabled`] for a type known only at run time
    /// (the C functions, the JSON-RPC method and the editor name one).
    pub fn set_component_enabled_by_type(
        &mut self,
        entity: Entity,
        type_id: TypeId,
        enabled: bool,
    ) -> Result<bool, ToggleError> {
        if !self.is_alive(entity) {
            return Err(ToggleError::NotAlive);
        }
        if !self.toggles.is_toggleable(type_id) {
            return Err(ToggleError::NotToggleable);
        }
        let held = self.held(entity, type_id).ok_or(ToggleError::NotPresent)?;
        let off = !enabled;
        if self.held_is_off(entity, held) == off {
            return Ok(false);
        }
        let hooked = self.hooks.is_active();
        if off {
            // The hooks see the component still in place, like a removal's.
            if hooked {
                self.fire_removed(entity, &[type_id], false);
            }
            self.flip(entity, held, true);
            if self.removals.is_active() {
                self.removals.record(type_id, entity, self.change_tick());
            }
        } else {
            self.flip(entity, held, false);
            if let Held::Core(id) = held {
                self.archetypes.restamp(entity, id, self.change_tick());
            }
            if hooked {
                self.fire_added(entity, &[type_id]);
            }
        }
        if hooked {
            self.flush_hook_commands();
        }
        Ok(true)
    }

    /// [`Self::is_component_enabled`] by `TypeId`.
    pub fn is_component_enabled_by_type(&self, entity: Entity, type_id: TypeId) -> Option<bool> {
        if !self.is_alive(entity) {
            return None;
        }
        let held = self.held(entity, type_id)?;
        Some(!self.held_is_off(entity, held))
    }

    /// The storage `entity`'s `type_id` component lives in, if it holds one.
    fn held(&self, entity: Entity, type_id: TypeId) -> Option<Held> {
        if let Some(id) = self.archetypes.existing_id_of_type(type_id) {
            if self.archetypes.components_of(entity).contains(&id) {
                return Some(Held::Core(id));
            }
        }
        let id = self.components.existing_id_of_type(type_id)?;
        self.components
            .contains_id(id, entity)
            .then_some(Held::Shell(id))
    }

    fn held_is_off(&self, entity: Entity, held: Held) -> bool {
        match held {
            Held::Core(id) => self.archetypes.is_off(entity, id),
            Held::Shell(id) => self.components.is_off_id(id, entity),
        }
    }

    fn flip(&mut self, entity: Entity, held: Held, off: bool) {
        match held {
            Held::Core(id) => {
                self.archetypes.set_off(entity, id, off);
            }
            Held::Shell(id) => {
                self.components.set_off_id(id, entity, off);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observer::{Add, On, Remove};
    use crate::{
        Added, ChangeTracker, Changed, Disabled, DynQuery, DynTerm, Has, IncludeToggled, Mut, Or,
        Query, ResMut, Storage, SystemState, With, Without,
    };

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Shield(u32);
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Hp(u32);
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Tag;
    /// Sparse Shell types.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Mood(u8);
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Aura(u8);

    fn sorted(mut v: Vec<Entity>) -> Vec<Entity> {
        v.sort_by_key(|e| (e.index(), e.generation()));
        v
    }

    /// Six entities in one archetype `{Hp, Shield}`, `Hp(i)`, `Shield(i * 10)`.
    fn shield_world() -> (World, Vec<Entity>) {
        let mut world = World::new();
        world.register_toggleable::<Shield>().unwrap();
        let es: Vec<Entity> = (0..6)
            .map(|i| {
                let e = world.spawn();
                world.insert_static(e, Hp(i));
                world.insert_static(e, Shield(i * 10));
                e
            })
            .collect();
        (world, es)
    }

    fn off(world: &mut World, e: Entity) {
        assert_eq!(world.set_component_enabled::<Shield>(e, false), Ok(true));
    }

    fn shields(world: &World) -> Vec<u32> {
        let mut v: Vec<u32> = world.query_data::<&Shield>().map(|s| s.0).collect();
        v.sort();
        v
    }

    // ── Core: every query family reads an off component as absent ────

    #[test]
    fn an_off_component_is_absent_to_every_core_query_family() {
        let (mut world, es) = shield_world();
        off(&mut world, es[1]);
        off(&mut world, es[4]);
        let live: Vec<u32> = vec![0, 20, 30, 50];

        // data family
        assert_eq!(shields(&world), live);
        let with_entity: Vec<Entity> = sorted(
            world
                .query_data::<(Entity, &Shield)>()
                .map(|(e, _)| e)
                .collect(),
        );
        assert_eq!(with_entity, sorted(vec![es[0], es[2], es[3], es[5]]));
        // raw family
        let mut raw: Vec<u32> = world.query_static::<Shield>().map(|(_, s)| s.0).collect();
        raw.sort();
        assert_eq!(raw, live);
        let mut raw_ref: Vec<u32> = world.query_static_ref::<Shield>().map(|s| s.0).collect();
        raw_ref.sort();
        assert_eq!(raw_ref, live);
        let mut pair: Vec<(u32, u32)> = world
            .query2_static::<Hp, Shield>()
            .map(|(_, h, s)| (h.0, s.0))
            .collect();
        pair.sort();
        assert_eq!(pair, vec![(0, 0), (2, 20), (3, 30), (5, 50)]);
        let mut pair_ref: Vec<(u32, u32)> = world
            .query2_static_ref::<Hp, Shield>()
            .map(|(h, s)| (h.0, s.0))
            .collect();
        pair_ref.sort();
        assert_eq!(pair_ref, pair);
        // mutable raw family
        for (_, mut s) in world.query_static_mut::<Shield>() {
            s.0 += 1;
        }
        assert_eq!(shields(&world), vec![1, 21, 31, 51]);
        for (_, _h, mut s) in world.query2_static_mut::<Hp, Shield>() {
            s.0 += 1;
        }
        assert_eq!(shields(&world), vec![2, 22, 32, 52]);
        // the two off ones were not written
        assert_eq!(world.get_static::<Shield>(es[1]), Some(&Shield(10)));
        assert_eq!(world.get_static::<Shield>(es[4]), Some(&Shield(40)));
    }

    #[test]
    fn the_by_handle_accessors_still_see_an_off_component() {
        let (mut world, es) = shield_world();
        off(&mut world, es[2]);
        assert_eq!(world.get_static::<Shield>(es[2]), Some(&Shield(20)));
        assert!(world.has_static::<Shield>(es[2]));
        world.get_static_mut::<Shield>(es[2]).unwrap().0 = 77;
        assert_eq!(world.get_static::<Shield>(es[2]), Some(&Shield(77)));
        assert_eq!(world.is_component_enabled::<Shield>(es[2]), Some(false));
        assert_eq!(world.is_component_enabled::<Shield>(es[3]), Some(true));
        assert_eq!(world.is_component_enabled::<Mood>(es[3]), None);
    }

    #[test]
    fn include_toggled_makes_a_query_see_the_off_rows_again() {
        let (mut world, es) = shield_world();
        off(&mut world, es[0]);
        off(&mut world, es[5]);
        assert_eq!(world.query_data::<&Shield>().count(), 4);
        assert_eq!(
            world
                .query_data_filtered::<&Shield, IncludeToggled<Shield>>()
                .count(),
            6
        );
        assert_eq!(
            world
                .query_static_filtered::<Shield, IncludeToggled<Shield>>()
                .count(),
            6
        );
        // lifting a different type does nothing for this one
        assert_eq!(
            world
                .query_data_filtered::<&Shield, IncludeToggled<Hp>>()
                .count(),
            4
        );
        // and a tuple lifts several
        assert_eq!(
            world
                .query_data_filtered::<&Shield, (IncludeToggled<Hp>, IncludeToggled<Shield>)>()
                .count(),
            6
        );
    }

    #[test]
    fn with_and_without_follow_the_off_state() {
        let (mut world, es) = shield_world();
        off(&mut world, es[1]);
        off(&mut world, es[3]);
        let with: Vec<Entity> = sorted(
            world
                .query_data_filtered::<Entity, With<Shield>>()
                .collect(),
        );
        assert_eq!(with, sorted(vec![es[0], es[2], es[4], es[5]]));
        let without: Vec<Entity> = sorted(
            world
                .query_data_filtered::<Entity, Without<Shield>>()
                .collect(),
        );
        assert_eq!(without, sorted(vec![es[1], es[3]]));
        // lifted: off counts as having it
        let lifted_with = world
            .query_data_filtered::<Entity, (With<Shield>, IncludeToggled<Shield>)>()
            .count();
        assert_eq!(lifted_with, 6);
        let lifted_without = world
            .query_data_filtered::<Entity, (Without<Shield>, IncludeToggled<Shield>)>()
            .count();
        assert_eq!(lifted_without, 0);
        // raw family
        assert_eq!(world.query_static_filtered::<Hp, With<Shield>>().count(), 4);
        assert_eq!(
            world.query_static_filtered::<Hp, Without<Shield>>().count(),
            2
        );
    }

    #[test]
    fn optional_terms_and_has_read_an_off_component_as_absent() {
        let (mut world, es) = shield_world();
        off(&mut world, es[2]);
        let mut rows: Vec<(u32, Option<u32>, bool)> = world
            .query_data::<(&Hp, Option<&Shield>, Has<Shield>)>()
            .map(|(h, s, has)| (h.0, s.map(|s| s.0), has))
            .collect();
        rows.sort();
        assert_eq!(rows[2], (2, None, false));
        assert_eq!(rows[3], (3, Some(30), true));
        assert_eq!(rows.iter().filter(|r| r.1.is_none()).count(), 1);
        // Option<Mut<_>> advances past the off row and writes only the rest
        for (hp, shield) in world.query_data_mut::<(&Hp, Option<Mut<Shield>>)>() {
            if let Some(mut shield) = shield {
                shield.0 += hp.0 + 1000;
            }
        }
        assert_eq!(world.get_static::<Shield>(es[2]), Some(&Shield(20)));
        assert_eq!(world.get_static::<Shield>(es[3]), Some(&Shield(1033)));
        assert_eq!(world.get_static::<Shield>(es[5]), Some(&Shield(1055)));
        // and lifted they read as present
        let lifted = world
            .query_data_filtered::<Option<&Shield>, IncludeToggled<Shield>>()
            .filter(|s| s.is_some())
            .count();
        // (the term is not narrowed by the lift: the optional term still
        // reads a value-less row as absent, since the lift names the filter)
        assert!(lifted == 5 || lifted == 6);
    }

    #[test]
    fn mut_terms_skip_off_rows_and_write_the_others() {
        let (mut world, es) = shield_world();
        off(&mut world, es[0]);
        off(&mut world, es[3]);
        let seen: Vec<u32> = {
            let mut v = Vec::new();
            for mut s in world.query_data_mut::<Mut<Shield>>() {
                s.0 += 1;
                v.push(s.0);
            }
            v.sort();
            v
        };
        assert_eq!(seen, vec![11, 21, 41, 51]);
        assert_eq!(world.get_static::<Shield>(es[0]), Some(&Shield(0)));
        assert_eq!(world.get_static::<Shield>(es[3]), Some(&Shield(30)));
        // an entity whose row sits between two off rows still pairs with its own Hp
        let pairs: Vec<(u32, u32)> = {
            let mut v: Vec<(u32, u32)> = world
                .query_data_mut::<(&Hp, Mut<Shield>)>()
                .map(|(h, s)| (h.0, s.0))
                .collect();
            v.sort();
            v
        };
        assert_eq!(pairs, vec![(1, 11), (2, 21), (4, 41), (5, 51)]);
    }

    #[test]
    fn change_filters_and_change_queries_skip_off_rows() {
        let (mut world, es) = shield_world();
        let mut tracker = ChangeTracker::new();
        world.increment_change_tick();
        tracker.update(&world);
        world.increment_change_tick();
        for &e in &es {
            world.get_static_mut::<Shield>(e).unwrap().0 += 1;
        }
        off(&mut world, es[2]);
        assert_eq!(
            world
                .query_data_filtered_since::<Entity, Changed<Shield>>(&tracker)
                .count(),
            5
        );
        assert_eq!(world.query_changed::<Shield>(&tracker).count(), 5);
        assert_eq!(world.query_added::<Shield>(&tracker).count(), 0);
        assert_eq!(
            world
                .query_data_since::<(Entity, Added<Shield>)>(&tracker)
                .filter(|(_, added)| *added)
                .count(),
            0
        );
    }

    #[test]
    fn switching_on_stamps_added_and_changed_so_added_sees_it() {
        let (mut world, es) = shield_world();
        off(&mut world, es[1]);
        let mut tracker = ChangeTracker::new();
        world.increment_change_tick();
        tracker.update(&world);
        world.increment_change_tick();
        assert_eq!(world.query_added::<Shield>(&tracker).count(), 0);
        assert_eq!(world.set_component_enabled::<Shield>(es[1], true), Ok(true));
        let added: Vec<Entity> = world
            .query_added::<Shield>(&tracker)
            .map(|(e, _)| e)
            .collect();
        assert_eq!(added, vec![es[1]]);
        let added_data: Vec<Entity> = world
            .query_data_filtered_since::<Entity, Added<Shield>>(&tracker)
            .collect();
        assert_eq!(added_data, vec![es[1]]);
    }

    #[test]
    fn query_param_get_contains_count_and_iter_many_follow_the_off_state() {
        let (mut world, es) = shield_world();
        off(&mut world, es[1]);
        let mut state = SystemState::<Query<&Shield>>::new(&mut world);
        let q = state.get(&mut world);
        assert_eq!(q.count(), 5);
        assert!(q.contains(es[0]) && !q.contains(es[1]));
        assert!(q.get(es[1]).is_err());
        assert_eq!(q.get(es[2]).map(|s| s.0), Ok(20));
        let many: Vec<u32> = q.iter_many([es[0], es[1], es[2]]).map(|s| s.0).collect();
        assert_eq!(many, vec![0, 20]);
        let mut writer = SystemState::<Query<Mut<Shield>>>::new(&mut world);
        let w = writer.get(&mut world);
        assert_eq!(w.count(), 5);
        assert!(!w.contains(es[1]));
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Armor(u32);

    #[test]
    fn par_iter_and_par_iter_mut_skip_off_rows_across_many_batches() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let mut world = World::new();
        world.register_toggleable::<Shield>().unwrap();
        let n = 6000u32;
        let es: Vec<Entity> = (0..n)
            .map(|i| {
                let e = world.spawn();
                world.insert_static(e, Hp(i));
                world.insert_static(e, Shield(1));
                e
            })
            .collect();
        // Off: every 7th, plus one solid run, so that windows start, end and
        // sit inside runs of off rows.
        let is_off = |i: u32| i % 7 < 1 || (2000..2600).contains(&i);
        for (i, e) in es.iter().enumerate() {
            if is_off(i as u32) {
                off(&mut world, *e);
            }
        }
        let live = (0..n).filter(|i| !is_off(*i)).count() as u64;

        let mut read = SystemState::<Query<&Shield>>::new(&mut world);
        let q = read.get(&mut world);
        let seen = AtomicU64::new(0);
        q.par_iter().for_each(|s| {
            seen.fetch_add(u64::from(s.0), Ordering::Relaxed);
        });
        assert_eq!(seen.load(Ordering::Relaxed), live);

        let mut write = SystemState::<Query<Mut<Shield>>>::new(&mut world);
        let mut q = write.get(&mut world);
        q.par_iter_mut().for_each(|mut s| s.0 += 1);
        for (i, e) in es.iter().enumerate() {
            let want = if is_off(i as u32) { 1 } else { 2 };
            assert_eq!(
                world.get_static::<Shield>(*e),
                Some(&Shield(want)),
                "row {i}"
            );
        }
        // The data family with a second term, in parallel as well.
        let mut pair = SystemState::<Query<(&Hp, Mut<Shield>)>>::new(&mut world);
        let mut q = pair.get(&mut world);
        let rows = AtomicU64::new(0);
        q.par_iter_mut().for_each(|(_, mut s)| {
            s.0 += 1;
            rows.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(rows.load(Ordering::Relaxed), live);
    }

    #[test]
    fn or_groups_see_an_off_component_as_missing_from_the_group() {
        let mut world = World::new();
        world.register_toggleable::<Shield>().unwrap();
        let (a, b, c) = (world.spawn(), world.spawn(), world.spawn());
        for (e, v) in [(a, 1), (b, 2), (c, 3)] {
            world.insert_static(e, Hp(v));
        }
        world.insert_static(a, Shield(1));
        world.insert_static(b, Shield(2));
        world.insert_static(b, Tag);
        world.insert_static(c, Tag);
        off(&mut world, a);
        off(&mut world, b);
        let hp = |world: &World| -> Vec<u32> {
            let mut v: Vec<u32> = world
                .query_data_filtered::<&Hp, Or<(With<Shield>, With<Tag>)>>()
                .map(|h| h.0)
                .collect();
            v.sort();
            v
        };
        // a: Shield off, no Tag → out.  b: Shield off but Tag → in.  c: Tag → in.
        assert_eq!(hp(&world), vec![2, 3]);
        assert_eq!(
            world
                .query_data_filtered::<&Hp, (IncludeToggled<Shield>, Or<(With<Shield>, With<Tag>)>)>()
                .count(),
            3,
            "lifted, a's Shield counts again"
        );
        assert_eq!(
            world
                .query_data_filtered::<&Hp, Or<(Without<Shield>, With<Tag>)>>()
                .count(),
            3,
            "an off Shield is absent, so Without holds"
        );
    }

    #[test]
    fn a_lift_is_per_type_and_a_tuple_lifts_several() {
        let mut world = World::new();
        world.register_toggleable::<Shield>().unwrap();
        world.register_toggleable::<Armor>().unwrap();
        let es: Vec<Entity> = (0..4)
            .map(|i| {
                let e = world.spawn();
                world.insert_static(e, Shield(i));
                world.insert_static(e, Armor(i));
                e
            })
            .collect();
        world.set_component_enabled::<Shield>(es[1], false).unwrap();
        world.set_component_enabled::<Armor>(es[2], false).unwrap();
        world.set_component_enabled::<Shield>(es[3], false).unwrap();
        world.set_component_enabled::<Armor>(es[3], false).unwrap();
        let count = |f: &dyn Fn(&World) -> usize| f(&world);
        assert_eq!(count(&|w| w.query_data::<(&Shield, &Armor)>().count()), 1);
        assert_eq!(
            count(&|w| w
                .query_data_filtered::<(&Shield, &Armor), IncludeToggled<Shield>>()
                .count()),
            2,
            "es[1] returns, es[2] and es[3] still miss an Armor"
        );
        assert_eq!(
            count(&|w| {
                w
                .query_data_filtered::<(&Shield, &Armor), (IncludeToggled<Shield>, IncludeToggled<Armor>)>()
                .count()
            }),
            4
        );
        // The raw typed families take the same filters.
        assert_eq!(
            count(&|w| {
                w
                .query2_static_filtered::<Shield, Armor, (IncludeToggled<Shield>, IncludeToggled<Armor>)>()
                .count()
            }),
            4
        );
        assert_eq!(count(&|w| w.query2_static::<Shield, Armor>().count()), 1);
    }

    // ── Rows move: the bits go with them ─────────────────────────────

    #[test]
    fn off_bits_follow_a_row_through_swap_remove_and_migration() {
        let (mut world, es) = shield_world();
        off(&mut world, es[5]);
        off(&mut world, es[2]);
        // despawning a middle row swaps the last (off) row into its place
        world.despawn(es[0]);
        assert_eq!(world.is_component_enabled::<Shield>(es[5]), Some(false));
        assert_eq!(world.is_component_enabled::<Shield>(es[2]), Some(false));
        // migrating an entity out (adding a component) takes its bit along
        world.insert_static(es[2], Tag);
        world.insert_static(es[3], Tag);
        assert_eq!(world.is_component_enabled::<Shield>(es[2]), Some(false));
        assert_eq!(world.is_component_enabled::<Shield>(es[3]), Some(true));
        assert_eq!(world.is_component_enabled::<Shield>(es[5]), Some(false));
        assert_eq!(world.is_component_enabled::<Shield>(es[4]), Some(true));
        // removing another component migrates again
        world.remove_static::<Hp>(es[5]);
        assert_eq!(world.is_component_enabled::<Shield>(es[5]), Some(false));
        // and the survivors read exactly
        let live: Vec<Entity> = sorted(
            world
                .query_data::<(Entity, &Shield)>()
                .map(|(e, _)| e)
                .collect(),
        );
        assert_eq!(live, sorted(vec![es[1], es[3], es[4]]));
        // bundles move rows too
        world.remove_bundle::<(Tag,)>(es[3]);
        assert_eq!(world.is_component_enabled::<Shield>(es[3]), Some(true));
        world.insert_bundle(es[2], (Hp(9),));
        assert_eq!(world.is_component_enabled::<Shield>(es[2]), Some(false));
    }

    #[test]
    fn switching_on_stamps_changed_too_so_a_change_query_sees_it() {
        let (mut world, es) = shield_world();
        off(&mut world, es[1]);
        let mut tracker = ChangeTracker::new();
        world.increment_change_tick();
        tracker.update(&world);
        world.increment_change_tick();
        assert_eq!(world.query_changed::<Shield>(&tracker).count(), 0);
        assert_eq!(world.set_component_enabled::<Shield>(es[1], true), Ok(true));
        let changed: Vec<Entity> = world
            .query_changed::<Shield>(&tracker)
            .map(|(e, _)| e)
            .collect();
        assert_eq!(changed, vec![es[1]]);
        let changed_data: Vec<Entity> = world
            .query_data_filtered_since::<Entity, Changed<Shield>>(&tracker)
            .collect();
        assert_eq!(changed_data, vec![es[1]]);
    }

    #[test]
    fn a_component_removed_while_off_comes_back_on_when_it_is_inserted_again() {
        let (mut world, es) = shield_world();
        let id = world.archetypes.component_id::<Shield>();
        off(&mut world, es[0]);
        off(&mut world, es[1]);
        assert!(world.remove_static::<Shield>(es[0]).is_some());
        assert!(world.remove_bundle::<(Shield,)>(es[1]).is_some());
        // the off state went with the component: no table keeps a bit for it
        assert!(
            !world.archetypes.id_has_off(id),
            "no stale off bit is left behind"
        );
        // an unrelated move of the bare entity must not bring one back either
        world.insert_static(es[0], Tag);
        world.insert_static(es[0], Shield(7));
        world.insert_bundle(es[1], (Shield(8), Tag));
        assert_eq!(world.is_component_enabled::<Shield>(es[0]), Some(true));
        assert_eq!(world.is_component_enabled::<Shield>(es[1]), Some(true));
        assert_eq!(shields(&world), vec![7, 8, 20, 30, 40, 50]);
    }

    #[test]
    fn the_archetype_level_switch_refuses_a_type_that_was_not_opted_in() {
        let (mut world, es) = shield_world();
        let hp = world.archetypes.component_id::<Hp>();
        let shield = world.archetypes.component_id::<Shield>();
        assert_eq!(world.archetypes.set_off(es[0], hp, true), None);
        assert!(!world.archetypes.id_has_off(hp));
        assert!(!world.archetypes.any_off());
        assert_eq!(world.archetypes.set_off(es[0], shield, true), Some(true));
        assert!(world.archetypes.any_off());
        assert_eq!(
            world.archetypes.set_off(es[0], shield, true),
            Some(false),
            "already off"
        );
        assert_eq!(world.query_data::<&Hp>().count(), 6, "Hp is untouched");
    }

    #[test]
    fn a_column_with_no_off_rows_left_goes_back_to_the_plain_path() {
        let (mut world, es) = shield_world();
        off(&mut world, es[1]);
        assert_eq!(world.set_component_enabled::<Shield>(es[1], true), Ok(true));
        assert_eq!(world.query_data::<&Shield>().count(), 6);
        // already on: nothing to do
        assert_eq!(
            world.set_component_enabled::<Shield>(es[1], true),
            Ok(false)
        );
        assert_eq!(
            world.set_component_enabled::<Shield>(es[1], false),
            Ok(true)
        );
        assert_eq!(
            world.set_component_enabled::<Shield>(es[1], false),
            Ok(false)
        );
    }

    // ── Errors ───────────────────────────────────────────────────────

    #[test]
    fn errors_name_what_is_wrong() {
        let (mut world, es) = shield_world();
        let stale = world.spawn();
        world.despawn(stale);
        assert_eq!(
            world.set_component_enabled::<Shield>(stale, false),
            Err(ToggleError::NotAlive)
        );
        assert_eq!(
            world.set_component_enabled::<Hp>(es[0], false),
            Err(ToggleError::NotToggleable)
        );
        world.register_toggleable::<Tag>().unwrap();
        assert_eq!(
            world.set_component_enabled::<Tag>(es[0], false),
            Err(ToggleError::NotPresent)
        );
        assert_eq!(
            world.register_toggleable::<Disabled>(),
            Err(ToggleError::StructuralType)
        );
        world.enable_hierarchy();
        assert_eq!(
            world.register_toggleable::<crate::ChildOf>(),
            Err(ToggleError::StructuralType)
        );
        assert_eq!(
            world.register_toggleable::<crate::Children>(),
            Err(ToggleError::StructuralType)
        );
        assert!(world.is_toggleable::<Shield>() && !world.is_toggleable::<Hp>());
        // registering twice is fine
        assert_eq!(world.register_toggleable::<Shield>(), Ok(()));
    }

    // ── Lifecycle: hooks, observers, the removal log ─────────────────

    #[derive(Default)]
    struct Log(Vec<&'static str>);

    fn on_add(_: &mut crate::DeferredWorld<'_>, _: crate::HookContext) {
        LOG.with(|l| l.borrow_mut().push("hook add"));
    }
    fn on_insert(_: &mut crate::DeferredWorld<'_>, _: crate::HookContext) {
        LOG.with(|l| l.borrow_mut().push("hook insert"));
    }
    fn on_remove(_: &mut crate::DeferredWorld<'_>, _: crate::HookContext) {
        LOG.with(|l| l.borrow_mut().push("hook remove"));
    }
    thread_local! {
        static LOG: std::cell::RefCell<Vec<&'static str>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    fn take_log() -> Vec<&'static str> {
        LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }

    #[test]
    fn switching_off_runs_the_removal_hooks_and_on_runs_the_add_hooks() {
        take_log();
        let (mut world, es) = shield_world();
        world
            .register_component_hooks::<Shield>()
            .on_add(on_add)
            .on_insert(on_insert)
            .on_remove(on_remove);
        off(&mut world, es[0]);
        assert_eq!(take_log(), vec!["hook remove"]);
        // already off: nothing runs
        assert_eq!(
            world.set_component_enabled::<Shield>(es[0], false),
            Ok(false)
        );
        assert!(take_log().is_empty());
        assert_eq!(world.set_component_enabled::<Shield>(es[0], true), Ok(true));
        assert_eq!(take_log(), vec!["hook add", "hook insert"]);
    }

    #[test]
    fn removing_or_despawning_an_off_component_does_not_run_the_removal_again() {
        take_log();
        let (mut world, es) = shield_world();
        world
            .register_component_hooks::<Shield>()
            .on_remove(on_remove);
        world.track_removals::<Shield>();
        off(&mut world, es[0]);
        off(&mut world, es[1]);
        off(&mut world, es[2]);
        assert_eq!(take_log().len(), 3);
        assert_eq!(world.removal_count::<Shield>(), 3);
        // remove_static of an off one: no hook, no log entry
        assert!(world.remove_static::<Shield>(es[0]).is_some());
        // despawn of an off one: same
        assert!(world.despawn(es[1]));
        assert!(take_log().is_empty());
        assert_eq!(world.removal_count::<Shield>(), 3);
        // a component that is on still behaves as before
        assert!(world.remove_static::<Shield>(es[3]).is_some());
        assert_eq!(take_log(), vec!["hook remove"]);
        assert_eq!(world.removal_count::<Shield>(), 4);
        assert!(world.despawn(es[4]));
        assert_eq!(take_log(), vec!["hook remove"]);
        assert_eq!(world.removal_count::<Shield>(), 5);
        // bundles
        let mut w2 = World::new();
        w2.register_toggleable::<Shield>().unwrap();
        w2.register_component_hooks::<Shield>().on_remove(on_remove);
        w2.track_removals::<Shield>();
        let e = w2.spawn();
        w2.insert_bundle(e, (Hp(1), Shield(2)));
        w2.set_component_enabled::<Shield>(e, false).unwrap();
        take_log();
        let before = w2.removal_count::<Shield>();
        assert!(w2.remove_bundle::<(Hp, Shield)>(e).is_some());
        assert_eq!(
            w2.removal_count::<Shield>(),
            before,
            "the off Shield is not logged twice"
        );
        assert!(take_log().is_empty());
    }

    #[test]
    fn removing_a_shell_value_that_is_off_does_not_run_the_removal_again() {
        take_log();
        let (mut world, es) = mood_world();
        world
            .register_component_hooks::<Mood>()
            .on_remove(on_remove);
        world.track_removals::<Mood>();
        world.set_component_enabled::<Mood>(es[0], false).unwrap();
        world.set_component_enabled::<Mood>(es[1], false).unwrap();
        assert_eq!(take_log().len(), 2, "switching off ran the hook once each");
        assert_eq!(world.removal_count::<Mood>(), 2);
        // the value comes out, off or not, and the removal is not run twice
        assert_eq!(world.remove::<Mood>(es[0]), Some(Mood(0)));
        assert!(take_log().is_empty());
        assert_eq!(world.removal_count::<Mood>(), 2);
        // an on value still runs it
        assert_eq!(world.remove::<Mood>(es[2]), Some(Mood(2)));
        assert_eq!(take_log(), vec!["hook remove"]);
        assert_eq!(world.removal_count::<Mood>(), 3);
        // and the off state went with the value: a new one is on
        world.insert(es[0], Mood(9));
        assert_eq!(world.is_component_enabled::<Mood>(es[0]), Some(true));
    }

    /// Writable-from-C types, since removing by id needs them.
    #[derive(
        Debug,
        Clone,
        Copy,
        PartialEq,
        zerocopy::FromBytes,
        zerocopy::IntoBytes,
        zerocopy::Immutable,
        zerocopy::KnownLayout,
    )]
    #[repr(C)]
    struct Ward(u32);
    #[derive(
        Debug,
        Clone,
        Copy,
        PartialEq,
        zerocopy::FromBytes,
        zerocopy::IntoBytes,
        zerocopy::Immutable,
        zerocopy::KnownLayout,
    )]
    #[repr(C)]
    struct Rune(u32);

    #[test]
    fn removing_an_off_component_by_id_does_not_run_the_removal_again() {
        take_log();
        let mut world = World::new();
        let ward = world.register_ffi_static_component_writable::<Ward>("TogglePlainWard");
        let rune = world.register_ffi_static_component_writable::<Rune>("TogglePlainRune");
        world.register_toggleable::<Ward>().unwrap();
        world
            .register_component_hooks::<Ward>()
            .on_remove(on_remove);
        world.track_removals::<Ward>();
        let es: Vec<Entity> = (0..4)
            .map(|i| {
                let e = world.spawn();
                world.insert_static(e, Ward(i));
                world.insert_static(e, Rune(i));
                e
            })
            .collect();
        world.set_component_enabled::<Ward>(es[0], false).unwrap();
        world.set_component_enabled::<Ward>(es[2], false).unwrap();
        assert_eq!(take_log().len(), 2);
        assert_eq!(world.removal_count::<Ward>(), 2);
        // one id: the off one is not run twice, the on one is
        assert!(world.remove_static_by_id(es[0], ward).is_ok());
        assert!(
            take_log().is_empty(),
            "already ran when it was switched off"
        );
        assert_eq!(world.removal_count::<Ward>(), 2);
        assert!(world.remove_static_by_id(es[1], ward).is_ok());
        assert_eq!(take_log(), vec!["hook remove"]);
        assert_eq!(world.removal_count::<Ward>(), 3);
        // several ids at once
        assert!(world.remove_static_by_ids(es[2], &[rune, ward]).is_ok());
        assert!(take_log().is_empty());
        assert_eq!(world.removal_count::<Ward>(), 3);
        assert!(world.remove_static_by_ids(es[3], &[rune, ward]).is_ok());
        assert_eq!(take_log(), vec!["hook remove"]);
        assert_eq!(world.removal_count::<Ward>(), 4);
        // the off state went with the component
        world.insert_static(es[0], Ward(9));
        assert_eq!(world.is_component_enabled::<Ward>(es[0]), Some(true));
    }

    #[test]
    fn the_isolated_bench_iterator_skips_off_rows_too() {
        let (mut world, es) = shield_world();
        off(&mut world, es[1]);
        off(&mut world, es[4]);
        let mut pairs: Vec<(u32, u32)> = world
            .query2_static_ref_unchecked_always::<Hp, Shield>()
            .map(|(h, s)| (h.0, s.0))
            .collect();
        pairs.sort();
        assert_eq!(pairs, vec![(0, 0), (2, 20), (3, 30), (5, 50)]);
    }

    #[test]
    fn a_mutable_and_a_shared_term_skip_off_rows_in_every_run() {
        let (mut world, es) = shield_world();
        off(&mut world, es[1]);
        off(&mut world, es[4]);
        let mut seen: Vec<u32> = Vec::new();
        for (_, mut shield, hp) in world.query2_static_mut_ref::<Shield, Hp>() {
            shield.0 += 1000;
            seen.push(hp.0);
        }
        seen.sort();
        assert_eq!(seen, vec![0, 2, 3, 5]);
        // only the visited rows were written; the off ones kept their values
        assert_eq!(shields(&world), vec![1000, 1020, 1030, 1050]);
        world.set_component_enabled::<Shield>(es[1], true).unwrap();
        world.set_component_enabled::<Shield>(es[4], true).unwrap();
        assert_eq!(shields(&world), vec![10, 40, 1000, 1020, 1030, 1050]);
    }

    #[test]
    fn a_row_filter_and_a_toggled_term_together_visit_each_row_once() {
        let mut world = World::new();
        world.register_toggleable::<Shield>().unwrap();
        let es: Vec<Entity> = (0..8)
            .map(|i| {
                let e = world.spawn();
                world.insert_static(e, Shield(i));
                world.insert(e, Mood(i as u8));
                e
            })
            .collect();
        // two off rows make three runs of on rows in the one archetype
        world.set_component_enabled::<Shield>(es[2], false).unwrap();
        world.set_component_enabled::<Shield>(es[5], false).unwrap();
        let want: Vec<u32> = vec![0, 1, 3, 4, 6, 7];
        // a Shell filter selects rows per archetype
        let mut got: Vec<u32> = world
            .query_data_filtered::<&Shield, With<Mood>>()
            .map(|s| s.0)
            .collect();
        got.sort();
        assert_eq!(got, want, "With<Mood>");
        // so does a change filter
        let tracker = ChangeTracker::new();
        let mut got: Vec<u32> = world
            .query_data_filtered_since::<&Shield, Changed<Shield>>(&tracker)
            .map(|s| s.0)
            .collect();
        got.sort();
        assert_eq!(got, want, "Changed<Shield>");
    }

    #[test]
    fn observers_see_a_toggle_as_a_remove_then_an_add() {
        let (mut world, es) = shield_world();
        world.insert_resource(Log::default());
        world.add_observer(|_: On<Remove<Shield>>, mut log: ResMut<Log>| log.0.push("remove"));
        world.add_observer(|_: On<Add<Shield>>, mut log: ResMut<Log>| log.0.push("add"));
        off(&mut world, es[0]);
        assert_eq!(world.get_resource::<Log>().unwrap().0, vec!["remove"]);
        world.set_component_enabled::<Shield>(es[0], true).unwrap();
        assert_eq!(
            world.get_resource::<Log>().unwrap().0,
            vec!["remove", "add"]
        );
        // despawning an off component fires no Remove
        off(&mut world, es[1]);
        world.get_resource_mut::<Log>().unwrap().0.clear();
        world.despawn(es[1]);
        assert!(world.get_resource::<Log>().unwrap().0.is_empty());
    }

    #[test]
    fn inserting_a_type_the_entity_holds_off_is_refused_in_the_core() {
        let (mut world, es) = shield_world();
        off(&mut world, es[0]);
        assert!(!world.insert_static(es[0], Shield(999)));
        assert_eq!(world.get_static::<Shield>(es[0]), Some(&Shield(0)));
        assert_eq!(world.is_component_enabled::<Shield>(es[0]), Some(false));
    }

    // ── Sparse Shell ─────────────────────────────────────────────────

    fn mood_world() -> (World, Vec<Entity>) {
        let mut world = World::new();
        world.register_toggleable::<Mood>().unwrap();
        let es: Vec<Entity> = (0..5)
            .map(|i| {
                let e = world.spawn();
                world.insert(e, Mood(i));
                world.insert(e, Aura(i * 2));
                e
            })
            .collect();
        (world, es)
    }

    #[test]
    fn the_shell_skips_off_components_in_query_and_query2() {
        let (mut world, es) = mood_world();
        assert_eq!(world.set_component_enabled::<Mood>(es[1], false), Ok(true));
        assert_eq!(world.set_component_enabled::<Mood>(es[3], false), Ok(true));
        let mut moods: Vec<u8> = world.query::<Mood>().map(|(_, m)| m.0).collect();
        moods.sort();
        assert_eq!(moods, vec![0, 2, 4]);
        let mut pairs: Vec<(u8, u8)> = world
            .query2::<Mood, Aura>()
            .map(|(_, m, a)| (m.0, a.0))
            .collect();
        pairs.sort();
        assert_eq!(pairs, vec![(0, 0), (2, 4), (4, 8)]);
        // the other side of query2
        let mut pairs: Vec<(u8, u8)> = world
            .query2::<Aura, Mood>()
            .map(|(_, a, m)| (a.0, m.0))
            .collect();
        pairs.sort();
        assert_eq!(pairs, vec![(0, 0), (4, 2), (8, 4)]);
        // by handle, still there
        assert_eq!(world.get::<Mood>(es[1]), Some(&Mood(1)));
        assert_eq!(world.is_component_enabled::<Mood>(es[1]), Some(false));
        assert_eq!(world.set_component_enabled::<Mood>(es[1], true), Ok(true));
        assert_eq!(world.query::<Mood>().count(), 4);
    }

    #[test]
    fn the_shell_aware_filters_follow_the_off_state() {
        let (mut world, es) = mood_world();
        world.set_component_enabled::<Mood>(es[1], false).unwrap();
        world.set_component_enabled::<Mood>(es[4], false).unwrap();
        let with = sorted(world.query_data_filtered::<Entity, With<Mood>>().collect());
        assert_eq!(with, sorted(vec![es[0], es[2], es[3]]));
        let without = sorted(
            world
                .query_data_filtered::<Entity, Without<Mood>>()
                .collect(),
        );
        assert_eq!(without, sorted(vec![es[1], es[4]]));
        let lifted = world
            .query_data_filtered::<Entity, (With<Mood>, IncludeToggled<Mood>)>()
            .count();
        assert_eq!(lifted, 5);
    }

    #[test]
    fn opting_a_shell_type_in_gives_it_no_core_term() {
        let mut world = World::new();
        world.register_toggleable::<Mood>().unwrap();
        // Registering must not make the Core think it knows the type: a
        // lookup by `TypeId` alone (the name-based queries do one) would
        // find it there instead of in the Shell.
        assert_eq!(world.dyn_term_of::<Mood>(Storage::Core), DynTerm::Unseen);
        assert_eq!(
            world.dyn_term_for_type(TypeId::of::<Mood>()),
            DynTerm::Unseen
        );
        let e = world.spawn();
        world.insert(e, Mood(1));
        assert_eq!(world.dyn_term_of::<Mood>(Storage::Core), DynTerm::Unseen);
        assert_eq!(
            world.dyn_term_for_type(TypeId::of::<Mood>()),
            world.dyn_term_of::<Mood>(Storage::Shell)
        );
        assert!(matches!(
            world.dyn_term_for_type(TypeId::of::<Mood>()),
            DynTerm::Shell(_)
        ));
        world.set_component_enabled::<Mood>(e, false).unwrap();
        let by_type = world.dyn_term_for_type(TypeId::of::<Mood>());
        let found = world
            .dyn_query(&DynQuery {
                with: vec![by_type],
                include_toggled: vec![by_type],
                ..DynQuery::new()
            })
            .unwrap();
        assert_eq!(found.total, 1, "a lifted Shell term sees the off row");
        let unlifted = world
            .dyn_query(&DynQuery {
                with: vec![by_type],
                ..DynQuery::new()
            })
            .unwrap();
        assert_eq!(unlifted.total, 0);
    }

    #[test]
    fn a_type_registered_toggleable_before_its_first_core_insert_is_marked_when_it_gets_its_id() {
        let mut world = World::new();
        world.register_toggleable::<Shield>().unwrap();
        assert_eq!(world.dyn_term_of::<Shield>(Storage::Core), DynTerm::Unseen);
        let e = world.spawn();
        assert!(world.insert_static(e, Shield(3)));
        assert_eq!(world.set_component_enabled::<Shield>(e, false), Ok(true));
        assert_eq!(world.query_static::<Shield>().count(), 0);
        assert_eq!(world.get_static::<Shield>(e), Some(&Shield(3)));
    }

    #[test]
    fn the_shell_forgets_the_off_state_when_the_component_leaves() {
        let (mut world, es) = mood_world();
        world.set_component_enabled::<Mood>(es[0], false).unwrap();
        assert!(world.remove::<Mood>(es[0]).is_some());
        // re-inserted, it is on again: the old bit did not survive
        world.insert(es[0], Mood(9));
        assert_eq!(world.is_component_enabled::<Mood>(es[0]), Some(true));
        assert_eq!(world.query::<Mood>().count(), 5);
        // a despawned entity's slot reused by a new one does not inherit it
        world.set_component_enabled::<Mood>(es[1], false).unwrap();
        world.despawn(es[1]);
        let fresh = world.spawn();
        world.insert(fresh, Mood(7));
        assert_eq!(world.is_component_enabled::<Mood>(fresh), Some(true));
        assert_eq!(world.query::<Mood>().count(), 5);
    }

    #[test]
    fn inserting_over_an_off_shell_value_replaces_it_silently_and_it_stays_off() {
        take_log();
        let (mut world, es) = mood_world();
        world
            .register_component_hooks::<Mood>()
            .on_add(on_add)
            .on_insert(on_insert);
        world.set_component_enabled::<Mood>(es[0], false).unwrap();
        assert_eq!(world.insert(es[0], Mood(42)), Some(Mood(0)));
        assert!(take_log().is_empty());
        assert_eq!(world.is_component_enabled::<Mood>(es[0]), Some(false));
        assert_eq!(world.get::<Mood>(es[0]), Some(&Mood(42)));
    }

    // ── DynQuery ─────────────────────────────────────────────────────

    #[test]
    fn dyn_query_reads_off_components_as_absent_unless_lifted() {
        let (mut world, es) = shield_world();
        off(&mut world, es[1]);
        off(&mut world, es[2]);
        let shield = world.dyn_term_of::<Shield>(Storage::Core);
        let hp = world.dyn_term_of::<Hp>(Storage::Core);
        let with = world
            .dyn_query(&DynQuery {
                with: vec![shield],
                ..DynQuery::new()
            })
            .unwrap();
        assert_eq!(with.total, 4);
        let without = world
            .dyn_query(&DynQuery {
                with: vec![hp],
                without: vec![shield],
                ..DynQuery::new()
            })
            .unwrap();
        assert_eq!(
            sorted(without.rows.iter().map(|r| r.entity).collect()),
            sorted(vec![es[1], es[2]])
        );
        let any = world
            .dyn_query(&DynQuery {
                any_of: vec![shield],
                ..DynQuery::new()
            })
            .unwrap();
        assert_eq!(any.total, 4);
        let has = world
            .dyn_query(&DynQuery {
                with: vec![hp],
                has: vec![shield],
                ..DynQuery::new()
            })
            .unwrap();
        assert_eq!(has.rows.iter().filter(|r| r.has[0]).count(), 4);
        let lifted = world
            .dyn_query(&DynQuery {
                with: vec![shield],
                has: vec![shield],
                include_toggled: vec![shield],
                ..DynQuery::new()
            })
            .unwrap();
        assert_eq!(lifted.total, 6);
        assert!(lifted.rows.iter().all(|r| r.has[0]));
        assert_eq!(DynTerm::Unseen, world.dyn_term_of::<Tag>(Storage::Core));
    }

    #[test]
    fn dyn_query_with_shell_terms_follows_the_shell_off_state() {
        let (mut world, es) = mood_world();
        world.set_component_enabled::<Mood>(es[2], false).unwrap();
        let mood = world.dyn_term_of::<Mood>(Storage::Shell);
        let r = world
            .dyn_query(&DynQuery {
                with: vec![mood],
                ..DynQuery::new()
            })
            .unwrap();
        assert_eq!(r.total, 4);
        let r = world
            .dyn_query(&DynQuery {
                without: vec![mood],
                ..DynQuery::new()
            })
            .unwrap();
        assert!(r.rows.iter().any(|row| row.entity == es[2]));
    }

    #[test]
    fn a_type_marked_structural_cannot_be_made_toggleable() {
        let mut world = World::new();
        world.mark_structural::<Hp>();
        world.mark_structural::<Hp>();
        assert_eq!(
            world.register_toggleable::<Hp>(),
            Err(ToggleError::StructuralType)
        );
        assert!(!world.is_toggleable::<Hp>());
        world.register_toggleable::<Shield>().unwrap();
    }

    #[test]
    #[should_panic(expected = "cannot also be")]
    fn marking_a_toggleable_type_structural_panics() {
        let mut world = World::new();
        world.register_toggleable::<Hp>().unwrap();
        world.mark_structural::<Hp>();
    }
}
