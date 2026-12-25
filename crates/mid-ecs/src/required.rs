// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-required-components.md, section "required.rs"
// ============================================================================
//! Required components: adding `A` also adds what `A` requires, if the entity
//! does not hold it.
//!
//! ```
//! use mid_ecs::World;
//!
//! #[derive(Default)]
//! struct Transform;
//! struct Enemy;
//!
//! let mut world = World::new();
//! world.require_static::<Enemy, Transform>().unwrap();
//!
//! let e = world.spawn();
//! world.insert_static(e, Enemy);
//! assert!(world.has_static::<Transform>(e));
//! ```
//!
//! [`World::require`] puts the required component in the Sparse Shell, like
//! [`World::insert`]; [`World::require_static`] puts it in the Archetype Core,
//! like [`World::insert_static`]. The requiring component may live in either.
//!
//! A requirement only acts when a component is **added**. Removing is free:
//! the required component can be removed while the other stays, and removing
//! the other leaves it in place. A value you give always wins: for a type that
//! something requires, `insert_static` replaces a value already there, as
//! [`World::insert`] does.

use std::any::{type_name, TypeId};
use std::fmt;
use std::sync::Arc;

use crate::hash::TypeIdMap;
use crate::world::{Entity, World};

/// Adds one required component to an entity that does not hold it, without
/// running any hook. Returns whether it did.
type AddMissing = Arc<dyn Fn(&mut World, Entity) -> bool + Send + Sync>;

/// One component another one requires.
#[derive(Clone)]
struct Requirement {
    type_id: TypeId,
    add: AddMissing,
}

/// Why a requirement was not registered. Nothing changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequireError {
    /// `required` is `component` itself, or already requires it, directly or
    /// through others.
    Cycle {
        /// The type that was to require something.
        component: &'static str,
        /// The type it was to require.
        required: &'static str,
    },
    /// `component` was already registered to require `required`.
    AlreadyRequired {
        /// The requiring type.
        component: &'static str,
        /// The required type.
        required: &'static str,
    },
    /// Entities already hold `component`, whose requirements this would
    /// change.
    InUse {
        /// The type that is held.
        component: &'static str,
    },
}

impl fmt::Display for RequireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RequireError::Cycle {
                component,
                required,
            } if component == required => write!(f, "`{component}` cannot require itself"),
            RequireError::Cycle {
                component,
                required,
            } => write!(
                f,
                "`{required}` already requires `{component}`: requirements cannot go in a circle"
            ),
            RequireError::AlreadyRequired {
                component,
                required,
            } => write!(f, "`{component}` already requires `{required}`"),
            RequireError::InUse { component } => write!(
                f,
                "entities already hold `{component}`: register its requirements before anything uses it"
            ),
        }
    }
}

impl std::error::Error for RequireError {}

/// The world's requirements.
#[derive(Default)]
pub(crate) struct RequiredRegistry {
    /// What each type was registered to require, in registration order.
    direct: TypeIdMap<Vec<Requirement>>,
    /// For each type with a requirement, everything an add of it adds: nearest
    /// first, each type once. Rebuilt on every registration.
    resolved: TypeIdMap<Arc<[Requirement]>>,
    /// Every type something requires.
    targets: TypeIdMap<()>,
    /// The names of the registered types, for the errors.
    names: TypeIdMap<&'static str>,
    /// Set while a copy writes one component of one entity: that add pulls
    /// nothing in (`reflect_clone.rs`).
    copying: Option<(Entity, TypeId)>,
}

impl RequiredRegistry {
    /// Whether no requirement was ever registered: the one check an add pays
    /// in a world without them.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.direct.is_empty()
    }

    /// Whether some type requires `type_id`.
    #[inline]
    pub(crate) fn is_required(&self, type_id: TypeId) -> bool {
        !self.targets.is_empty() && self.targets.contains_key(&type_id)
    }

    /// Every type something requires, in no particular order.
    pub(crate) fn targets(&self) -> Vec<TypeId> {
        self.targets.keys().copied().collect()
    }

    /// Marks, or unmarks, the component a copy is writing.
    pub(crate) fn set_copying(&mut self, copying: Option<(Entity, TypeId)>) {
        self.copying = copying;
    }

    /// Whether an add of `from` adds `on`.
    fn depends(&self, from: TypeId, on: TypeId) -> bool {
        self.resolved
            .get(&from)
            .is_some_and(|list| list.iter().any(|r| r.type_id == on))
    }

    fn name(&self, type_id: TypeId) -> &'static str {
        self.names.get(&type_id).copied().unwrap_or("?")
    }

    /// Rebuilds `resolved`: breadth first from each type, so the nearest
    /// requirement of a type decides its constructor, and between two equally
    /// near the one registered first.
    fn resolve(&mut self) {
        let mut resolved = TypeIdMap::default();
        for (&component, first) in &self.direct {
            let mut list: Vec<Requirement> = first.clone();
            let mut at = 0;
            while at < list.len() {
                for next in self.direct.get(&list[at].type_id).into_iter().flatten() {
                    if !list.iter().any(|r| r.type_id == next.type_id) {
                        list.push(next.clone());
                    }
                }
                at += 1;
            }
            resolved.insert(component, Arc::from(list));
        }
        self.resolved = resolved;
    }
}

impl World {
    /// Makes an add of `A` also add a default `B`, in the Sparse Shell, to an
    /// entity that does not hold one. See [`Self::require_with`].
    ///
    /// # Errors
    /// As [`Self::require_with`].
    ///
    /// # Panics
    /// As [`Self::require_with`].
    pub fn require<A: 'static, B: Default + 'static>(&mut self) -> Result<(), RequireError> {
        self.require_with::<A, B>(B::default)
    }

    /// Makes an add of `A` also add `make()`, a `B` in the Sparse Shell, to an
    /// entity that does not hold a `B`.
    ///
    /// Requirements are transitive: if `B` requires `C`, an add of `A` adds
    /// `C` too. Where two requirements give a constructor for one type, the
    /// nearer wins, then the one registered first.
    ///
    /// Register before anything holds `A`, or a type that requires `A`.
    ///
    /// # Errors
    /// [`RequireError::Cycle`] if `B` is `A` or already requires it,
    /// [`RequireError::AlreadyRequired`] if this pair is registered,
    /// [`RequireError::InUse`] if an entity holds `A` or a type that requires
    /// it. Nothing changes on an error.
    ///
    /// # Panics
    /// If `B` was already used with the Archetype Core. `make` must not panic:
    /// an add it interrupts is left half done, as with a hook.
    pub fn require_with<A: 'static, B: 'static>(
        &mut self,
        make: fn() -> B,
    ) -> Result<(), RequireError> {
        self.check_requirement::<A, B>()?;
        self.claim_shell::<B>();
        self.record_requirement::<A, B>(Arc::new(move |world: &mut World, entity| {
            if world.components.has::<B>(entity) {
                return false;
            }
            world.components.insert(entity, make());
            true
        }));
        Ok(())
    }

    /// [`Self::require`] with `B` in the Archetype Core.
    ///
    /// # Errors
    /// As [`Self::require_with`].
    ///
    /// # Panics
    /// If `B` was already used with the Sparse Shell.
    pub fn require_static<A: 'static, B: Default + 'static>(&mut self) -> Result<(), RequireError> {
        self.require_static_with::<A, B>(B::default)
    }

    /// [`Self::require_with`] with `B` in the Archetype Core.
    ///
    /// # Errors
    /// As [`Self::require_with`].
    ///
    /// # Panics
    /// If `B` was already used with the Sparse Shell. `make` must not panic.
    pub fn require_static_with<A: 'static, B: 'static>(
        &mut self,
        make: fn() -> B,
    ) -> Result<(), RequireError> {
        self.check_requirement::<A, B>()?;
        self.claim_core::<B>();
        self.record_requirement::<A, B>(Arc::new(move |world: &mut World, entity| {
            let id = world.archetypes.component_id::<B>();
            if world.archetypes.components_of(entity).contains(&id) {
                return false;
            }
            let tick = world.change_tick();
            world.archetypes.insert(entity, id, make(), tick)
        }));
        Ok(())
    }

    /// Whether an add of `A` adds `B`, directly or through other requirements.
    pub fn requires<A: 'static, B: 'static>(&self) -> bool {
        self.required.depends(TypeId::of::<A>(), TypeId::of::<B>())
    }

    /// Every type an add of `type_id` adds, nearest first. For code that
    /// inserts several components one at a time: inserting them in ascending
    /// order of this count puts each required one before what requires it, so
    /// its given value is in place and no default is made only to be replaced.
    pub fn required_type_ids(&self, type_id: TypeId) -> impl Iterator<Item = TypeId> + '_ {
        self.required
            .resolved
            .get(&type_id)
            .into_iter()
            .flat_map(|list| list.iter().map(|r| r.type_id))
    }

    fn check_requirement<A: 'static, B: 'static>(&self) -> Result<(), RequireError> {
        let (a, b) = (TypeId::of::<A>(), TypeId::of::<B>());
        let (component, required) = (type_name::<A>(), type_name::<B>());
        if a == b || self.required.depends(b, a) {
            return Err(RequireError::Cycle {
                component,
                required,
            });
        }
        let direct = self.required.direct.get(&a);
        if direct.is_some_and(|list| list.iter().any(|r| r.type_id == b)) {
            return Err(RequireError::AlreadyRequired {
                component,
                required,
            });
        }
        // What an add of `A` adds is about to grow, and so is what an add of
        // anything requiring `A` adds: none of them may be held yet.
        if self.anything_holds(a) {
            return Err(RequireError::InUse { component });
        }
        for &other in self.required.resolved.keys() {
            if self.required.depends(other, a) && self.anything_holds(other) {
                return Err(RequireError::InUse {
                    component: self.required.name(other),
                });
            }
        }
        Ok(())
    }

    /// Whether any entity holds a component of `type_id`, in either storage,
    /// switched off or not.
    fn anything_holds(&self, type_id: TypeId) -> bool {
        self.components.is_live(type_id)
            || self
                .archetypes
                .existing_id_of_type(type_id)
                .is_some_and(|id| self.archetypes.holds_any(id))
    }

    fn record_requirement<A: 'static, B: 'static>(&mut self, add: AddMissing) {
        let (a, b) = (TypeId::of::<A>(), TypeId::of::<B>());
        let registry = &mut self.required;
        registry.names.insert(a, type_name::<A>());
        registry.names.insert(b, type_name::<B>());
        registry.targets.insert(b, ());
        registry
            .direct
            .entry(a)
            .or_default()
            .push(Requirement { type_id: b, add });
        registry.resolve();
    }

    /// Adds what `types`, just added to `entity`, require and it does not
    /// hold, without running hooks. Returns the types added.
    pub(crate) fn add_required(&mut self, entity: Entity, types: &[TypeId]) -> Vec<TypeId> {
        let mut added = Vec::new();
        for &type_id in types {
            if self.required.copying == Some((entity, type_id)) {
                // A copy is writing this one: it gets what the original holds.
                self.required.copying = None;
                continue;
            }
            let Some(list) = self.required.resolved.get(&type_id).cloned() else {
                continue;
            };
            for requirement in list.iter() {
                if (requirement.add)(self, entity) {
                    added.push(requirement.type_id);
                }
            }
        }
        added
    }

    /// For a copy: adds those of `wanted` (types the original holds, each with
    /// whether it is switched off there) that one of `givers` requires and
    /// `entity` does not hold, with their constructors, runs their hooks, and
    /// switches off those that were off.
    pub(crate) fn fill_required(
        &mut self,
        entity: Entity,
        givers: &[TypeId],
        wanted: &[(TypeId, bool)],
    ) {
        let mut added = Vec::new();
        let mut off = Vec::new();
        for &(type_id, was_off) in wanted {
            let requirement = givers.iter().find_map(|giver| {
                let list = self.required.resolved.get(giver)?;
                list.iter().find(|r| r.type_id == type_id).cloned()
            });
            let Some(requirement) = requirement else {
                continue;
            };
            if (requirement.add)(self, entity) {
                added.push(type_id);
                if was_off {
                    off.push(type_id);
                }
            }
        }
        if !added.is_empty() && self.hooks.is_active() {
            self.fire_added(entity, &added);
            self.flush_hook_commands();
        }
        for type_id in off {
            // Refused if the type is not toggleable here: it stays on.
            let _ = self.set_component_enabled_by_type(entity, type_id, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::observer::{Add, On};
    use crate::{
        Added, Changed, ChildOf, ComponentFfiError, ComponentId, Disabled, ResMut, SystemState,
    };
    use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

    /// Archetype Core.
    #[derive(Debug, Clone, Copy, Default, PartialEq)]
    struct Body(u32);
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Enemy(u32);
    #[derive(Debug, Clone, Copy, Default, PartialEq)]
    struct Speed(u32);
    /// Sparse Shell.
    #[derive(Debug, Clone, Copy, Default, PartialEq)]
    struct Brain(u32);
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Boss(u32);

    /// What the hooks saw, in order.
    #[derive(Default)]
    struct Log(Vec<String>);

    fn note(world: &mut crate::DeferredWorld<'_>, what: String) {
        world.get_resource_mut::<Log>().expect("a log").0.push(what);
    }

    fn log_hooks<T: 'static>(world: &mut World) {
        world
            .register_component_hooks::<T>()
            .on_add(|w, c| note(w, format!("add {}", short(c.type_id))))
            .on_insert(|w, c| note(w, format!("insert {}", short(c.type_id))))
            .on_discard(|w, c| note(w, format!("discard {}", short(c.type_id))));
    }

    fn short(type_id: TypeId) -> &'static str {
        [
            (TypeId::of::<Body>(), "Body"),
            (TypeId::of::<Enemy>(), "Enemy"),
            (TypeId::of::<Speed>(), "Speed"),
            (TypeId::of::<Brain>(), "Brain"),
            (TypeId::of::<Boss>(), "Boss"),
        ]
        .iter()
        .find(|(t, _)| *t == type_id)
        .map_or("?", |(_, n)| n)
    }

    fn take_log(world: &mut World) -> Vec<String> {
        std::mem::take(&mut world.get_resource_mut::<Log>().expect("a log").0)
    }

    fn sorted(mut v: Vec<String>) -> Vec<String> {
        v.sort();
        v
    }

    // ── what an add pulls in ───────────────────────────────────────────

    #[test]
    fn an_add_pulls_in_what_is_required_from_and_into_either_storage() {
        // Core requires Core and Shell.
        let mut world = World::new();
        world.require_static::<Enemy, Body>().unwrap();
        world.require::<Enemy, Brain>().unwrap();
        let e = world.spawn();
        assert!(world.insert_static(e, Enemy(1)));
        assert_eq!(world.get_static::<Body>(e), Some(&Body(0)));
        assert_eq!(world.get::<Brain>(e), Some(&Brain(0)));

        // Shell requires Core and Shell.
        let mut world = World::new();
        world.require_static::<Boss, Body>().unwrap();
        world.require::<Boss, Brain>().unwrap();
        let e = world.spawn();
        assert_eq!(world.insert(e, Boss(1)), None);
        assert_eq!(world.get_static::<Body>(e), Some(&Body(0)));
        assert_eq!(world.get::<Brain>(e), Some(&Brain(0)));
    }

    #[test]
    fn requirements_are_transitive_and_the_nearest_constructor_wins() {
        #[derive(Debug, PartialEq)]
        struct Z(u32);
        struct X;
        struct Y;
        struct A;
        struct B;

        // A requires X then Y; both require Z, with different values: the
        // first registered at the same depth wins.
        let mut world = World::new();
        world.require_static_with::<A, X>(|| X).unwrap();
        world.require_static_with::<A, Y>(|| Y).unwrap();
        world.require_static_with::<Y, Z>(|| Z(20)).unwrap();
        world.require_static_with::<X, Z>(|| Z(10)).unwrap();
        let e = world.spawn();
        world.insert_static(e, A);
        assert_eq!(world.get_static::<Z>(e), Some(&Z(10)));
        assert!(world.requires::<A, Z>());
        assert!(!world.requires::<Z, A>());
        assert_eq!(world.required_type_ids(TypeId::of::<A>()).count(), 3);
        assert_eq!(world.required_type_ids(TypeId::of::<X>()).count(), 1);
        assert_eq!(world.required_type_ids(TypeId::of::<Z>()).count(), 0);

        // A direct requirement beats an inherited one, whenever registered.
        let mut world = World::new();
        world.require_static_with::<B, X>(|| X).unwrap();
        world.require_static_with::<X, Z>(|| Z(10)).unwrap();
        world.require_static_with::<B, Z>(|| Z(30)).unwrap();
        let e = world.spawn();
        world.insert_static(e, B);
        assert_eq!(world.get_static::<Z>(e), Some(&Z(30)));
    }

    #[test]
    fn what_is_already_held_is_left_alone_and_no_value_is_made_for_it() {
        #[derive(Debug, PartialEq)]
        struct Counted(u32);
        let mut world = World::new();
        world
            .require_static_with::<Enemy, Counted>(|| panic!("a held value needs no default"))
            .unwrap();
        world
            .require_with::<Enemy, Brain>(|| panic!("a held value needs no default"))
            .unwrap();
        let e = world.spawn();
        world.insert_static(e, Counted(7));
        world.insert(e, Brain(8));
        assert!(world.insert_static(e, Enemy(1)));
        assert_eq!(world.get_static::<Counted>(e), Some(&Counted(7)));
        assert_eq!(world.get::<Brain>(e), Some(&Brain(8)));
    }

    #[test]
    fn a_value_you_give_wins_in_every_order() {
        let mut world = World::new();
        world.require_static::<Enemy, Body>().unwrap();

        let before = world.spawn();
        world.insert_static(before, Body(1));
        world.insert_static(before, Enemy(0));

        let together = world.spawn_bundle((Enemy(0), Body(2)));

        let after = world.spawn();
        world.insert_static(after, Enemy(0));
        assert_eq!(world.get_static::<Body>(after), Some(&Body(0)));
        assert!(world.insert_static(after, Body(3)), "replaced, not ignored");

        for (e, want) in [(before, 1), (together, 2), (after, 3)] {
            assert_eq!(world.get_static::<Body>(e), Some(&Body(want)));
        }
    }

    #[test]
    fn insert_static_replaces_only_a_type_something_requires() {
        let mut world = World::new();
        world.require_static::<Enemy, Body>().unwrap();
        let e = world.spawn();
        assert!(world.insert_static(e, Speed(1)));
        assert!(!world.insert_static(e, Speed(2)), "as without requirements");
        assert_eq!(world.get_static::<Speed>(e), Some(&Speed(1)));
        // The requiring type is not required by anything, so it stays too.
        assert!(world.insert_static(e, Enemy(1)));
        assert!(!world.insert_static(e, Enemy(2)));
        assert_eq!(world.get_static::<Enemy>(e), Some(&Enemy(1)));
        // Without any requirement on it, a type is never replaced.
        let mut plain = World::new();
        let e = plain.spawn();
        plain.insert_static(e, Body(1));
        assert!(!plain.insert_static(e, Body(2)));
    }

    #[test]
    fn replacing_runs_discard_then_insert_and_stamps_changed_not_added() {
        let mut world = World::new();
        world.insert_resource(Log::default());
        world.require_static::<Enemy, Body>().unwrap();
        log_hooks::<Body>(&mut world);
        let e = world.spawn();
        world.insert_static(e, Enemy(0));
        take_log(&mut world);

        let mut added = SystemState::<crate::Query<Entity, Added<Body>>>::new(&mut world);
        let mut changed = SystemState::<crate::Query<Entity, Changed<Body>>>::new(&mut world);
        added.get(&mut world);
        changed.get(&mut world);
        world.increment_change_tick();

        assert!(world.insert_static(e, Body(5)));
        assert_eq!(take_log(&mut world), ["discard Body", "insert Body"]);
        assert_eq!(added.get(&mut world).iter().count(), 0);
        assert_eq!(changed.get(&mut world).iter().count(), 1);
    }

    #[test]
    fn a_switched_off_value_is_replaced_in_place_and_nothing_fires() {
        let mut world = World::new();
        world.insert_resource(Log::default());
        world.register_toggleable::<Body>().unwrap();
        world.require_static::<Enemy, Body>().unwrap();
        log_hooks::<Body>(&mut world);
        let e = world.spawn();
        world.insert_static(e, Enemy(0));
        world.set_component_enabled::<Body>(e, false).unwrap();
        take_log(&mut world);
        assert!(world.insert_static(e, Body(5)));
        assert_eq!(take_log(&mut world), Vec::<String>::new());
        assert_eq!(world.is_component_enabled::<Body>(e), Some(false));
        assert_eq!(world.get_static::<Body>(e), Some(&Body(5)));
    }

    #[test]
    fn a_requirement_acts_only_when_the_requiring_component_is_added() {
        let mut world = World::new();
        world.register_toggleable::<Enemy>().unwrap();
        world.require_static::<Enemy, Body>().unwrap();
        world.require_static::<Boss, Body>().unwrap();
        let e = world.spawn();
        world.insert_static(e, Enemy(0));
        world.insert(e, Boss(0));

        // Removal is free, both ways.
        assert!(world.remove_static::<Body>(e).is_some());
        assert!(world.has_static::<Enemy>(e) && world.has::<Boss>(e));
        // Overwriting is not an add.
        world.insert(e, Boss(1));
        assert!(!world.has_static::<Body>(e));
        // Nor is a refused insert, or switching the component off and on.
        assert!(!world.insert_static(e, Enemy(1)));
        world.set_component_enabled::<Enemy>(e, false).unwrap();
        world.set_component_enabled::<Enemy>(e, true).unwrap();
        assert!(!world.has_static::<Body>(e));
        // Removing and adding again is.
        world.remove_static::<Enemy>(e);
        world.insert_static(e, Enemy(2));
        assert!(world.has_static::<Body>(e));
        world.remove_static::<Enemy>(e);
        assert!(world.has_static::<Body>(e), "removing A leaves B");
    }

    // ── hooks and observers ────────────────────────────────────────────

    #[test]
    fn every_component_is_in_place_before_any_hook_runs() {
        fn sees_body(world: &mut crate::DeferredWorld<'_>, ctx: crate::HookContext) {
            let seen = world.get_static::<Body>(ctx.entity).is_some()
                && world.get::<Brain>(ctx.entity).is_some();
            note(world, format!("requirements there: {seen}"));
        }
        let mut world = World::new();
        world.insert_resource(Log::default());
        world.require_static::<Enemy, Body>().unwrap();
        world.require::<Body, Brain>().unwrap();
        world.register_component_hooks::<Enemy>().on_add(sees_body);
        let e = world.spawn();
        world.insert_static(e, Enemy(0));
        assert_eq!(take_log(&mut world), ["requirements there: true"]);
    }

    #[test]
    fn hooks_and_observers_run_for_each_component_added() {
        let mut world = World::new();
        world.insert_resource(Log::default());
        world.require_static::<Enemy, Body>().unwrap();
        world.require::<Enemy, Brain>().unwrap();
        log_hooks::<Enemy>(&mut world);
        log_hooks::<Body>(&mut world);
        log_hooks::<Brain>(&mut world);
        world.add_observer(|_: On<Add<Body>>, mut log: ResMut<Log>| {
            log.0.push("observed Body".to_string());
        });
        let e = world.spawn();
        world.insert_static(e, Enemy(0));
        let log = take_log(&mut world);
        // Every on_add before every on_insert.
        let first_insert = log.iter().position(|l| l.starts_with("insert")).unwrap();
        assert!(log[first_insert..].iter().all(|l| !l.starts_with("add")));
        assert_eq!(
            sorted(log),
            sorted(
                [
                    "add Body",
                    "add Brain",
                    "add Enemy",
                    "insert Body",
                    "insert Brain",
                    "insert Enemy",
                    "observed Body",
                ]
                .map(String::from)
                .to_vec()
            )
        );
    }

    // ── the other add paths ────────────────────────────────────────────

    #[test]
    fn bundles_pull_requirements_in_and_overwrite_only_required_members() {
        let mut world = World::new();
        world.insert_resource(Log::default());
        world.require_static::<Enemy, Body>().unwrap();
        world.require::<Speed, Brain>().unwrap();
        log_hooks::<Body>(&mut world);
        log_hooks::<Speed>(&mut world);

        let spawned = world.spawn_bundle((Enemy(1), Speed(1)));
        assert!(world.has_static::<Body>(spawned) && world.has::<Brain>(spawned));
        let reservation = world.reserve_entity();
        let reserved = world.spawn_bundle_reserved(reservation, (Enemy(1),));
        assert!(world.has_static::<Body>(reserved));

        let e = world.spawn();
        assert!(world.insert_bundle(e, (Enemy(2), Speed(2))));
        assert!(world.has_static::<Body>(e) && world.has::<Brain>(e));

        // `Body` is held and required: overwritten. `Speed` is new.
        let e = world.spawn();
        world.insert_static(e, Enemy(0));
        take_log(&mut world);
        assert!(world.insert_bundle(e, (Body(9), Speed(9))));
        assert_eq!(world.get_static::<Body>(e), Some(&Body(9)));
        assert_eq!(world.get_static::<Speed>(e), Some(&Speed(9)));
        assert!(world.has::<Brain>(e), "the new member's requirements");
        assert_eq!(
            take_log(&mut world),
            ["discard Body", "add Speed", "insert Speed", "insert Body"]
        );
        // All members held, all required: still an overwrite.
        assert!(world.insert_bundle(e, (Body(10),)));
        assert_eq!(world.get_static::<Body>(e), Some(&Body(10)));
        // A held member nothing requires refuses the whole bundle.
        assert!(!world.insert_bundle(e, (Body(11), Enemy(11))));
        assert_eq!(world.get_static::<Body>(e), Some(&Body(10)));
        assert_eq!(world.get_static::<Enemy>(e), Some(&Enemy(0)));
    }

    #[test]
    fn every_add_path_pulls_requirements_in_with_no_hooks_registered() {
        let mut world = World::new();
        world.require_static::<Enemy, Body>().unwrap();
        let spawned = world.spawn_bundle((Enemy(1),));
        let bundled = world.spawn();
        assert!(world.insert_bundle(bundled, (Enemy(2),)));
        let typed = world.spawn();
        world.insert_static(typed, Enemy(3));
        for e in [spawned, bundled, typed] {
            assert_eq!(world.get_static::<Body>(e), Some(&Body(0)));
        }
    }

    #[test]
    fn queued_inserts_behave_like_direct_ones() {
        let mut world = World::new();
        world.require_static::<Enemy, Body>().unwrap();
        world.require::<Enemy, Brain>().unwrap();
        let mut queue = crate::CommandQueue::new(&world);
        queue
            .commands()
            .spawn()
            .insert_static(Enemy(1))
            .insert_static(Body(5));
        queue.commands().spawn_bundle((Enemy(2),));
        queue.apply(&mut world);
        let mut bodies: Vec<u32> = world
            .entities()
            .filter_map(|e| world.get_static::<Body>(e).map(|b| b.0))
            .collect();
        bodies.sort_unstable();
        assert_eq!(bodies, [0, 5]);
        assert_eq!(
            world.entities().filter(|&e| world.has::<Brain>(e)).count(),
            2
        );
    }

    #[test]
    fn a_required_component_can_be_one_the_engine_hooks() {
        let mut world = World::new();
        world
            .require_static_with::<Enemy, Disabled>(|| Disabled)
            .unwrap();
        world.enable_disabling();
        let e = world.spawn();
        world.insert_static(e, Enemy(0));
        assert!(world.is_disabled(e));
        // Replacing it is an overwrite, which the markers ignore.
        assert!(world.insert_static(e, Disabled));
        assert!(world.is_disabled(e));
    }

    #[test]
    fn replacing_a_required_relationship_moves_the_link() {
        let mut world = World::new();
        world
            .require_static_with::<Enemy, ChildOf>(|| ChildOf(Entity::dead()))
            .unwrap();
        world.enable_hierarchy();
        let (one, two, child) = (world.spawn(), world.spawn(), world.spawn());
        world.set_parent(child, one).unwrap();
        assert_eq!(world.children(one), [child]);
        assert!(world.insert_static(child, ChildOf(two)));
        assert_eq!(world.parent(child), Some(two));
        assert_eq!(world.children(one), []);
        assert_eq!(world.children(two), [child]);
    }

    // ── byte inserts ───────────────────────────────────────────────────

    #[repr(C)]
    #[derive(
        Debug, Clone, Copy, Default, PartialEq, IntoBytes, FromBytes, Immutable, KnownLayout,
    )]
    struct Pos(u32);
    #[repr(C)]
    #[derive(
        Debug, Clone, Copy, Default, PartialEq, IntoBytes, FromBytes, Immutable, KnownLayout,
    )]
    struct Vel(u32);
    #[repr(C)]
    #[derive(
        Debug, Clone, Copy, Default, PartialEq, IntoBytes, FromBytes, Immutable, KnownLayout,
    )]
    struct Mass(u32);

    fn byte_world() -> (World, ComponentId, ComponentId, ComponentId) {
        let mut world = World::new();
        let pos = world.register_ffi_static_component_writable::<Pos>("Pos");
        let vel = world.register_ffi_static_component_writable::<Vel>("Vel");
        let mass = world.register_ffi_static_component_writable::<Mass>("Mass");
        world.require_static::<Pos, Vel>().unwrap();
        (world, pos, vel, mass)
    }

    #[test]
    fn a_byte_insert_pulls_in_and_overwrites_like_a_typed_one() {
        let (mut world, pos, vel, _) = byte_world();
        let e = world.spawn();
        world
            .insert_static_bytes(e, pos, &1u32.to_ne_bytes())
            .unwrap();
        assert_eq!(world.get_static::<Vel>(e), Some(&Vel(0)));
        world
            .insert_static_bytes(e, vel, &5u32.to_ne_bytes())
            .unwrap();
        assert_eq!(world.get_static::<Vel>(e), Some(&Vel(5)));
        // `Pos` is not required, so it is still refused.
        assert_eq!(
            world.insert_static_bytes(e, pos, &2u32.to_ne_bytes()),
            Err(ComponentFfiError::AlreadyPresent)
        );
    }

    #[test]
    fn a_bad_overwrite_is_refused_before_any_hook_runs() {
        let (mut world, pos, vel, _) = byte_world();
        world.insert_resource(Log::default());
        let e = world.spawn();
        world
            .insert_static_bytes(e, pos, &1u32.to_ne_bytes())
            .unwrap();
        log_hooks::<Vel>(&mut world);
        assert_eq!(
            world.insert_static_bytes(e, vel, &[1, 2]),
            Err(ComponentFfiError::SizeMismatch)
        );
        assert_eq!(
            world.insert_static_bytes_many(e, &[(vel, &[1, 2][..])]),
            Err(ComponentFfiError::SizeMismatch)
        );
        assert_eq!(take_log(&mut world), Vec::<String>::new());
    }

    #[test]
    fn a_byte_bundle_overwrites_required_members_all_or_nothing() {
        let (mut world, pos, vel, mass) = byte_world();
        let bytes = |n: u32| n.to_ne_bytes();
        let e = world.spawn();
        world
            .insert_static_bytes_many(e, &[(pos, &bytes(1))])
            .unwrap();
        assert_eq!(world.get_static::<Vel>(e), Some(&Vel(0)));
        world
            .insert_static_bytes_many(e, &[(vel, &bytes(7)), (mass, &bytes(3))])
            .unwrap();
        assert_eq!(world.get_static::<Vel>(e), Some(&Vel(7)));
        assert_eq!(world.get_static::<Mass>(e), Some(&Mass(3)));
        // `Mass` is held and not required: nothing changes, `Vel` included.
        assert_eq!(
            world.insert_static_bytes_many(e, &[(vel, &bytes(8)), (mass, &bytes(4))]),
            Err(ComponentFfiError::AlreadyPresent)
        );
        assert_eq!(
            world.insert_static_bytes_many(e, &[(vel, &bytes(8)), (vel, &bytes(9))]),
            Err(ComponentFfiError::Duplicate)
        );
        assert_eq!(world.get_static::<Vel>(e), Some(&Vel(7)));
    }

    // ── registration ───────────────────────────────────────────────────

    #[test]
    fn circles_and_repeats_are_refused() {
        struct A;
        struct B;
        struct C;
        let mut world = World::new();
        let circle = |r: Result<(), RequireError>| matches!(r, Err(RequireError::Cycle { .. }));
        assert!(circle(world.require_static_with::<A, A>(|| A)));
        world.require_static_with::<A, B>(|| B).unwrap();
        assert!(circle(world.require_static_with::<B, A>(|| A)));
        world.require_static_with::<B, C>(|| C).unwrap();
        assert!(circle(world.require_static_with::<C, A>(|| A)));
        assert!(matches!(
            world.require_static_with::<A, B>(|| B),
            Err(RequireError::AlreadyRequired { .. })
        ));
        // Registering what is already inherited is allowed: it names the
        // constructor to use.
        world.require_static_with::<A, C>(|| C).unwrap();
    }

    #[test]
    fn a_requirement_is_refused_once_something_holds_the_type() {
        struct A;
        struct B;
        struct C;
        let in_use = |r: Result<(), RequireError>| matches!(r, Err(RequireError::InUse { .. }));

        // Held in the Core, in the Shell, switched off, and on a disabled
        // entity.
        let mut world = World::new();
        let e = world.spawn();
        world.insert_static(e, A);
        assert!(in_use(world.require_static_with::<A, B>(|| B)));
        world.remove_static::<A>(e);
        world.require_static_with::<A, B>(|| B).unwrap();

        let mut world = World::new();
        world.register_toggleable::<A>().unwrap();
        let e = world.spawn();
        world.insert(e, A);
        world.set_component_enabled::<A>(e, false).unwrap();
        world.set_disabled(e, true);
        assert!(in_use(world.require_static_with::<A, B>(|| B)));
        world.despawn(e);
        world.require_static_with::<A, B>(|| B).unwrap();

        // Held by something that requires the type: its list would grow too.
        let e = world.spawn();
        world.insert(e, A);
        world.remove_static::<B>(e);
        assert!(in_use(world.require_static_with::<B, C>(|| C)));
        world.despawn(e);
        world.require_static_with::<B, C>(|| C).unwrap();
        assert!(world.requires::<A, C>());
    }

    #[test]
    fn a_refused_registration_changes_nothing() {
        struct A;
        #[derive(Default)]
        struct B;
        let mut world = World::new();
        let e = world.spawn();
        world.insert(e, A);
        assert!(world.require_static::<A, B>().is_err());
        assert!(!world.requires::<A, B>());
        // `B` was not claimed for the Core either.
        world.insert(e, B);
    }

    #[test]
    #[should_panic(expected = "exactly one storage system")]
    fn requiring_a_type_into_the_other_storage_panics() {
        let mut world = World::new();
        let e = world.spawn();
        world.insert(e, Brain(0));
        let _ = world.require_static::<Enemy, Brain>();
    }

    #[test]
    fn the_errors_name_the_types() {
        let error = RequireError::Cycle {
            component: "A",
            required: "A",
        };
        assert_eq!(error.to_string(), "`A` cannot require itself");
        let error = RequireError::AlreadyRequired {
            component: "A",
            required: "B",
        };
        assert_eq!(error.to_string(), "`A` already requires `B`");
        let mut world = World::new();
        let e = world.spawn();
        world.insert(e, Boss(0));
        let message = world.require::<Boss, Brain>().unwrap_err().to_string();
        assert!(
            message.contains("Boss") && message.contains("already hold"),
            "{message}"
        );
    }

    // ── against a model ────────────────────────────────────────────────

    /// Types 0 to 2 are Archetype Core, 3 to 5 Sparse Shell.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct C<const N: usize>(u32);
    impl<const N: usize> Default for C<N> {
        fn default() -> Self {
            C(100 + N as u32)
        }
    }

    const TYPES: usize = 6;

    macro_rules! with_type {
        ($t:expr, $n:ident => $body:expr) => {
            match $t {
                0 => {
                    const $n: usize = 0;
                    $body
                }
                1 => {
                    const $n: usize = 1;
                    $body
                }
                2 => {
                    const $n: usize = 2;
                    $body
                }
                3 => {
                    const $n: usize = 3;
                    $body
                }
                4 => {
                    const $n: usize = 4;
                    $body
                }
                _ => {
                    const $n: usize = 5;
                    $body
                }
            }
        };
    }

    fn require_pair<const A: usize, const B: usize>(world: &mut World) {
        if B < 3 {
            world.require_static::<C<A>, C<B>>().unwrap();
        } else {
            world.require::<C<A>, C<B>>().unwrap();
        }
    }

    fn count_adds<const N: usize>(world: &mut World) {
        fn added<const N: usize>(world: &mut crate::DeferredWorld<'_>, ctx: crate::HookContext) {
            let adds = world.get_resource_mut::<Adds>().expect("counts");
            *adds.0.entry((ctx.entity.as_ffi(), N)).or_insert(0) += 1;
        }
        world.register_component_hooks::<C<N>>().on_add(added::<N>);
    }

    #[derive(Default)]
    struct Adds(BTreeMap<(u64, usize), u32>);

    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
    }

    /// What the world should hold: per live entity, type number to value.
    struct Model {
        closure: Vec<Vec<usize>>,
        required: [bool; TYPES],
        held: BTreeMap<u64, BTreeMap<usize, u32>>,
        adds: BTreeMap<(u64, usize), u32>,
    }

    impl Model {
        fn put(&mut self, e: u64, t: usize, value: u32) {
            self.held.get_mut(&e).unwrap().insert(t, value);
            *self.adds.entry((e, t)).or_insert(0) += 1;
        }

        fn pull(&mut self, e: u64, t: usize) {
            for r in self.closure[t].clone() {
                if !self.held[&e].contains_key(&r) {
                    self.put(e, r, 100 + r as u32);
                }
            }
        }

        /// One component: `insert` or `insert_static`.
        fn insert(&mut self, e: u64, t: usize, value: u32) {
            if self.held[&e].contains_key(&t) {
                // The Shell always overwrites, the Core only what is required.
                if t >= 3 || self.required[t] {
                    self.held.get_mut(&e).unwrap().insert(t, value);
                }
            } else {
                self.put(e, t, value);
                self.pull(e, t);
            }
        }

        /// `insert_bundle` of two Core types.
        fn bundle(&mut self, e: u64, pair: [(usize, u32); 2]) {
            let held = &self.held[&e];
            if pair
                .iter()
                .any(|(t, _)| held.contains_key(t) && !self.required[*t])
            {
                return;
            }
            let new: Vec<usize> = pair
                .iter()
                .map(|p| p.0)
                .filter(|t| !held.contains_key(t))
                .collect();
            for (t, value) in pair {
                if new.contains(&t) {
                    self.put(e, t, value);
                } else {
                    self.held.get_mut(&e).unwrap().insert(t, value);
                }
            }
            for t in new {
                self.pull(e, t);
            }
        }
    }

    fn value_of(world: &World, e: Entity, t: usize) -> Option<u32> {
        with_type!(t, N => if N < 3 {
            world.get_static::<C<N>>(e).map(|c| c.0)
        } else {
            world.get::<C<N>>(e).map(|c| c.0)
        })
    }

    #[test]
    fn random_adds_and_removals_match_the_model() {
        let mut edges_tried = 0;
        let mut pulled = 0;
        let mut overwritten = 0;
        for seed in 1..=300u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let mut world = World::new();
            world.insert_resource(Adds::default());

            // A random order of the types, and requirements only forwards in
            // it, so there is no circle.
            let mut order: Vec<usize> = (0..TYPES).collect();
            for i in (1..TYPES).rev() {
                order.swap(i, rng.below(i + 1));
            }
            let mut direct = vec![Vec::new(); TYPES];
            for i in 0..TYPES {
                for j in i + 1..TYPES {
                    if rng.below(4) == 0 {
                        direct[order[i]].push(order[j]);
                    }
                }
            }
            for (a, list) in direct.iter().enumerate() {
                for &b in list {
                    with_type!(a, A => with_type!(b, B => require_pair::<A, B>(&mut world)));
                    edges_tried += 1;
                }
            }
            for t in 0..TYPES {
                with_type!(t, N => count_adds::<N>(&mut world));
            }

            let mut model = Model {
                closure: (0..TYPES)
                    .map(|t| {
                        let mut seen = direct[t].clone();
                        let mut at = 0;
                        while at < seen.len() {
                            for &n in &direct[seen[at]] {
                                if !seen.contains(&n) {
                                    seen.push(n);
                                }
                            }
                            at += 1;
                        }
                        seen
                    })
                    .collect(),
                required: [0, 1, 2, 3, 4, 5].map(|t| direct.iter().any(|l| l.contains(&t))),
                held: BTreeMap::new(),
                adds: BTreeMap::new(),
            };
            let mut live: Vec<Entity> = Vec::new();

            for step in 0..200u32 {
                if live.is_empty() || rng.below(12) == 0 {
                    let e = world.spawn();
                    live.push(e);
                    model.held.insert(e.as_ffi(), BTreeMap::new());
                    continue;
                }
                let at = rng.below(live.len());
                let e = live[at];
                let key = e.as_ffi();
                let t = rng.below(TYPES);
                match rng.below(8) {
                    0..=3 => {
                        let value = 1000 + step;
                        overwritten += usize::from(model.held[&key].contains_key(&t));
                        with_type!(t, N => if N < 3 {
                            world.insert_static(e, C::<N>(value));
                        } else {
                            world.insert(e, C::<N>(value));
                        });
                        model.insert(key, t, value);
                    }
                    4 => {
                        let pair = [(rng.below(3), 2000 + step), (0, 3000 + step)];
                        if pair[0].0 == 0 {
                            continue;
                        }
                        let first = pair[0].1;
                        let second = C::<0>(pair[1].1);
                        if pair[0].0 == 1 {
                            world.insert_bundle(e, (C::<1>(first), second));
                        } else {
                            world.insert_bundle(e, (C::<2>(first), second));
                        }
                        model.bundle(key, pair);
                    }
                    5 | 6 => {
                        with_type!(t, N => if N < 3 {
                            world.remove_static::<C<N>>(e);
                        } else {
                            world.remove::<C<N>>(e);
                        });
                        model.held.get_mut(&key).unwrap().remove(&t);
                    }
                    _ => {
                        world.despawn(e);
                        live.swap_remove(at);
                        model.held.remove(&key);
                    }
                }
                if let Some(held) = model.held.get(&key) {
                    for t in 0..TYPES {
                        assert_eq!(
                            value_of(&world, e, t),
                            held.get(&t).copied(),
                            "seed {seed} step {step} type {t} requirements {direct:?}"
                        );
                    }
                }
            }
            for &e in &live {
                for t in 0..TYPES {
                    assert_eq!(
                        value_of(&world, e, t),
                        model.held[&e.as_ffi()].get(&t).copied()
                    );
                }
            }
            assert_eq!(
                world.get_resource::<Adds>().unwrap().0,
                model.adds,
                "seed {seed}"
            );
            pulled += model.adds.len();
        }
        // The run exercised what it is meant to.
        assert!(edges_tried > 1000 && pulled > 5000 && overwritten > 5000);
    }
}
