// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-disabling.md, section "disabled.rs"
// ============================================================================
//! Disabling an entity: [`Disabled`], [`InheritedDisabled`], and the
//! default skip every query applies to them.
//!
//! A disabled entity is an ordinary entity that carries the marker
//! [`Disabled`]. Queries do not visit it unless asked to (see below), so
//! systems stop seeing it while its data stays in the world. Both markers
//! live in the Archetype Core, so for every query that runs over archetypes
//! the skip costs one byte test per archetype, once per query; nothing runs
//! per row. The two Sparse Shell iterators (`World::query`, `query2`) have
//! no archetypes to test: until the first disabled archetype exists they
//! do nothing extra, and after it each row costs one entity-location lookup.
//!
//! # Inherited state
//!
//! An entity is *effectively* disabled when it carries [`Disabled`] itself
//! or when an ancestor does (Unity's `activeInHierarchy`). The engine keeps
//! the second case as the marker [`InheritedDisabled`], which the entity
//! holds exactly when it has a parent that is effectively disabled and does
//! not carry [`Disabled`] itself. Nothing but the engine writes it. Three
//! things keep it true:
//!
//! - the `Disabled` hooks (`on_add`, `on_remove`), for a change of the
//!   entity's own marker;
//! - the `ChildOf` hooks in `relationship.rs`, for a new, changed or removed
//!   parent;
//! - [`World::enable_disabling`], which brings a world whose markers were
//!   placed by hand into line.
//!
//! The hooks only queue a command; the command re-derives the marker of the
//! entity from its parent and walks down the subtree for as long as the
//! effective state changes. A world that never calls
//! [`World::enable_disabling`] (directly or through [`World::set_disabled`])
//! keeps no hooks for this and pays nothing for it.
//!
//! # What queries skip
//!
//! Every query skips archetypes holding [`Disabled`] or
//! [`InheritedDisabled`]: the typed ones (`query_static*`, `query_data*`),
//! the Shell ones (`query`, `query2`), the `Query` system parameter (`iter`,
//! `get`, `contains`, `count`, `iter_many`, `par_iter`), the change queries
//! and [`DynQuery`](crate::dyn_query::DynQuery). The skip is lifted by:
//!
//! - [`IncludeDisabled`](crate::filter::IncludeDisabled) in the filter (or
//!   [`DynQuery::include_disabled`](crate::dyn_query::DynQuery::include_disabled))
//!   lifts both;
//! - naming a marker in the filter (`With`, `Without`, `Or`; a term of
//!   `with`, `without`, `any_of`, `added` or `changed` for a `DynQuery`)
//!   lifts that marker's skip. `With<Disabled>` lists the entities that
//!   carry `Disabled`; `Without<Disabled>` lists the ones that do not,
//!   which still excludes the inherited ones.
//!
//! The plain Shell `query` and `query2` have no filter to lift it with; to
//! see disabled entities there, query the entity through
//! `query_data_filtered::<(Entity, &T), IncludeDisabled>` instead.
//!
//! Not filtered:
//!
//! - access by handle, which names the entity on purpose: `World::get`,
//!   `get_static`, `get_static_mut`, `has_static`;
//! - structural enumeration, which is not a query: [`World::entities`],
//!   `entity_count`, `world.stats`, `archetypes_with`, and the raw spans and
//!   `mid_ecs_world_archetypes_*` functions of the C API;
//! - a data term that names a marker (`Added<Disabled>`, `Changed<Disabled>`)
//!   does not lift the skip, since it is a term and not a filter: add
//!   `IncludeDisabled`. A `DynQuery` `added` or `changed` term does lift.
//!
//! Engine passes that keep a derived value true see disabled entities:
//! `propagate_transforms` (a disabled root and its subtree still compose, so
//! the global transform is right on the frame the entity is enabled), and
//! the name lookup of `mid-name`.

use std::any::TypeId;

use crate::hierarchy::ChildOf;
use crate::hooks::{DeferredWorld, HookContext};
use crate::world::{Entity, World};

/// The default-skip bit of [`Disabled`] in an archetype's `hide_mask`.
pub(crate) const HIDE_OWN: u8 = 0b01;
/// The default-skip bit of [`InheritedDisabled`].
pub(crate) const HIDE_INHERITED: u8 = 0b10;
/// Both bits: what [`IncludeDisabled`](crate::filter::IncludeDisabled)
/// lifts.
pub(crate) const HIDE_ALL: u8 = HIDE_OWN | HIDE_INHERITED;

/// Marks an entity as disabled: queries skip it by default, and so do its
/// descendants (through [`InheritedDisabled`]). Set it with
/// [`World::set_disabled`]. It is an Archetype Core component; inserting it
/// by hand with `insert_static` works but keeps the descendants in line
/// only once [`World::enable_disabling`] has run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Disabled;

/// Marks an entity that is disabled because an ancestor is. Kept by the
/// engine (see the module docs); never insert or remove it by hand. An
/// entity that carries [`Disabled`] itself never carries this.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct InheritedDisabled;

/// The default-skip bit naming `T` in a filter lifts: [`HIDE_OWN`] for
/// [`Disabled`], [`HIDE_INHERITED`] for [`InheritedDisabled`], `0` for
/// anything else. A pure function of the type, so it folds to a constant.
#[inline]
pub(crate) fn lift_bit<T: 'static>() -> u8 {
    let id = TypeId::of::<T>();
    if id == TypeId::of::<Disabled>() {
        HIDE_OWN
    } else if id == TypeId::of::<InheritedDisabled>() {
        HIDE_INHERITED
    } else {
        0
    }
}

impl World {
    /// Registers the hooks that keep [`InheritedDisabled`] true, and brings
    /// the markers already in the world into line. Idempotent.
    /// [`Self::set_disabled`] calls it; call it directly before inserting
    /// [`Disabled`] by hand if descendants should follow.
    ///
    /// The `ChildOf` side needs the hierarchy hooks too
    /// ([`Self::enable_hierarchy`], which the hierarchy methods call
    /// themselves).
    ///
    /// # Panics
    /// If a hook of the same kind was already registered for [`Disabled`]
    /// (one per kind: react from an observer instead).
    pub fn enable_disabling(&mut self) {
        if self.disabling_enabled {
            return;
        }
        self.disabling_enabled = true;
        self.register_component_hooks::<Disabled>()
            .on_add(own_marker_changed)
            .on_remove(own_marker_changed);
        sync_all(self);
    }

    /// Disables or enables `entity`. Returns `false` if it is not alive,
    /// `true` otherwise (also when nothing changed). Its descendants follow
    /// before this returns, as long as it is not called from inside a hook
    /// or a command, where they follow when the outermost operation ends.
    ///
    /// Calls [`Self::enable_disabling`].
    pub fn set_disabled(&mut self, entity: Entity, disabled: bool) -> bool {
        if !self.is_alive(entity) {
            return false;
        }
        self.enable_disabling();
        if disabled {
            if !self.has_static::<Disabled>(entity) {
                self.insert_static(entity, Disabled);
            }
        } else {
            self.remove_static::<Disabled>(entity);
        }
        true
    }

    /// Whether `entity` itself carries [`Disabled`]. `false` if it is not
    /// alive.
    #[inline]
    pub fn is_disabled(&self, entity: Entity) -> bool {
        self.has_static::<Disabled>(entity)
    }

    /// Whether `entity` is disabled, itself or through an ancestor: it
    /// carries [`Disabled`] or [`InheritedDisabled`]. `false` if it is not
    /// alive. Only as current as [`Self::enable_disabling`] makes the
    /// inherited marker.
    #[inline]
    pub fn is_effectively_disabled(&self, entity: Entity) -> bool {
        self.has_static::<Disabled>(entity) || self.has_static::<InheritedDisabled>(entity)
    }
}

/// `on_add` and `on_remove` of [`Disabled`]: the entity's own marker
/// changed, so what its subtree inherits may have.
fn own_marker_changed(world: &mut DeferredWorld<'_>, ctx: HookContext) {
    let entity = ctx.entity;
    world
        .commands()
        .queue(move |w| refresh_subtree(w, entity, false));
}

/// Called from the generic relationship hooks for every relationship; acts
/// for [`ChildOf`] only, and only in a world that enabled disabling.
#[inline]
pub(crate) fn on_relink<R: 'static>(world: &mut DeferredWorld<'_>, source: Entity) {
    if TypeId::of::<R>() == TypeId::of::<ChildOf>() && world.disabling_enabled() {
        world
            .commands()
            .queue(move |w| refresh_subtree(w, source, false));
    }
}

/// Makes `entity`'s [`InheritedDisabled`] what its parent says. Returns
/// whether its effective state (own or inherited) changed.
fn refresh_one(world: &mut World, entity: Entity) -> bool {
    let own = world.has_static::<Disabled>(entity);
    let inherited = world.has_static::<InheritedDisabled>(entity);
    let wanted = !own
        && world
            .parent(entity)
            .is_some_and(|parent| world.is_effectively_disabled(parent));
    if wanted != inherited {
        if wanted {
            world.insert_static(entity, InheritedDisabled);
        } else {
            world.remove_static::<InheritedDisabled>(entity);
        }
    }
    (own || inherited) != (own || wanted)
}

/// Re-derives the marker of `root` and of the descendants that depend on
/// it. The root's children are always visited (its own marker or its
/// parent just changed); below that a branch is entered only where the
/// effective state changed, or everywhere with `force`. Iterative: a deep
/// hierarchy costs no stack and no hook rounds.
pub(crate) fn refresh_subtree(world: &mut World, root: Entity, force: bool) {
    if !world.is_alive(root) {
        return;
    }
    refresh_one(world, root);
    let mut stack: Vec<Entity> = world.children(root).to_vec();
    while let Some(entity) = stack.pop() {
        if !world.is_alive(entity) {
            continue;
        }
        let changed = refresh_one(world, entity);
        if changed || force {
            stack.extend_from_slice(world.children(entity));
        }
    }
}

/// Brings every entity into line: the whole world, from its roots down.
fn sync_all(world: &mut World) {
    let roots: Vec<Entity> = world
        .entities()
        .filter(|&e| world.parent(e).is_none())
        .collect();
    for root in roots {
        refresh_subtree(world, root, true);
    }
}

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "reflect"))]
mod tests_reflect;
