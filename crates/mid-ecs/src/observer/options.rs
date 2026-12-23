// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-observer-propagation.md, section "Options and replay: `observer/options.rs`"
// ============================================================================
//! [`ObserverOptions`]: what an observer can ask for when it is added, beyond
//! the event it listens to.
//!
//! - [`yield_existing`](ObserverOptions::yield_existing): an observer of
//!   [`Add<T>`](super::Add) or [`Insert<T>`](super::Insert) also runs for
//!   everything that already has `T`, once, as it is added. The observer can
//!   tell the replay from a live delivery with
//!   [`On::is_replay`](super::On::is_replay).
//! - [`descendants`](ObserverOptions::descendants): an observer scoped to an
//!   entity also hears the events that are triggered at the entities below it.
//!
//! ```
//! use mid_ecs::observer::{Add, ObserverOptions, On};
//! use mid_ecs::{ResMut, World};
//!
//! struct Health(u32);
//!
//! #[derive(Default)]
//! struct Seen(Vec<bool>);
//!
//! let mut world = World::new();
//! world.insert_resource(Seen::default());
//! let early = world.spawn();
//! world.insert_static(early, Health(10));
//!
//! world.add_observer_with(
//!     |on: On<Add<Health>>, mut seen: ResMut<Seen>| seen.0.push(on.is_replay()),
//!     ObserverOptions::new().yield_existing(),
//! );
//! let late = world.spawn();
//! world.insert_static(late, Health(20));
//!
//! // First the replay for `early`, then the live delivery for `late`.
//! assert_eq!(world.get_resource::<Seen>().unwrap().0, [true, false]);
//! ```

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::sync::atomic::AtomicBool;

use super::route::Route;
use super::{Delivery, Event, Lifecycle, ObserverId, TriggerSlot};
use crate::hierarchy::ChildOf;
use crate::hooks::HookKind;
use crate::relationship::Relationship;
use crate::system::IntoSystem;
use crate::world::{Entity, World};

/// What an observer asks for when it is added
/// ([`World::add_observer_with`], [`World::observe_with`]).
///
/// The default asks for nothing and is what [`World::add_observer`] and
/// [`World::observe`] use.
#[derive(Clone, Copy, Default)]
pub struct ObserverOptions {
    pub(super) yield_existing: bool,
    pub(super) descendants: Option<Route>,
}

impl fmt::Debug for ObserverOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ObserverOptions")
            .field("yield_existing", &self.yield_existing)
            .field("descendants", &self.descendants.is_some())
            .finish()
    }
}

impl ObserverOptions {
    /// Asks for nothing.
    pub const fn new() -> Self {
        Self {
            yield_existing: false,
            descendants: None,
        }
    }

    /// Also run for everything that already has the component, once, as the
    /// observer is added. Only for an observer of [`Add<T>`](super::Add) or
    /// [`Insert<T>`](super::Insert): the other events have nothing that
    /// "already exists". Adding the observer panics otherwise.
    ///
    /// The replay is delivered the way a trigger is: at once when the
    /// observer is added with `&mut World`, and when the commands that add
    /// it are applied (after the observer that queued them has finished)
    /// when it is added from inside an observer. It covers what a default
    /// query sees: entities that are disabled and components that are
    /// switched off are left out. It goes in storage order (the Archetype
    /// Core archetype by archetype and row by row, then the Sparse Shell),
    /// each delivery at the entity with [`On::is_replay`](super::On::is_replay)
    /// `true`. For an observer scoped to an entity, the replay covers that
    /// entity, and with [`descendants`](Self::descendants) everything below
    /// it as well.
    pub const fn yield_existing(mut self) -> Self {
        self.yield_existing = true;
        self
    }

    /// Also run for events triggered at an entity below the one this
    /// observer is scoped to, following `ChildOf` from the entity the event
    /// was triggered at up to the scoped entity. Shorthand for
    /// [`descendants_via::<ChildOf>()`](Self::descendants_via).
    pub fn descendants(self) -> Self {
        self.descendants_via::<ChildOf>()
    }

    /// As [`descendants`](Self::descendants), following the relationship `R`
    /// instead of the hierarchy: the observer scoped to `a` runs for an event
    /// triggered at `b` when `b` points at `a` through `R`, directly or
    /// through other entities that do.
    ///
    /// Only for an observer scoped to an entity ([`World::observe_with`]), and
    /// only for an event that does not propagate (one with a
    /// [`Propagates`](super::Propagates) impl or [`Event::PROPAGATE`] already
    /// reaches the entities along its own route): adding the observer panics
    /// otherwise. The observer is told the entity of the step as
    /// [`On::target`](super::On::target) (the one it is scoped to) and the one
    /// the event was triggered at as [`On::original_target`](super::On::original_target).
    ///
    /// The event is delivered at its own entity first, to the observers that
    /// are scoped to it and the global ones, as always; the observers that
    /// asked for descendants then hear it from the entities it passes on the
    /// way up, nearest first. A world in which no observer asked pays nothing
    /// for this.
    pub fn descendants_via<R: Relationship>(mut self) -> Self {
        self.descendants = Some(Route::of::<R>());
        self
    }

    /// Panics for a combination the observer cannot honour. `event` is what
    /// `On<E>` told the registry about its event type.
    pub(super) fn check(
        &self,
        name: &str,
        scope: Option<Entity>,
        lifecycle: Option<&Lifecycle>,
        propagates: bool,
    ) {
        if self.yield_existing
            && !lifecycle.is_some_and(|l| matches!(l.kind, HookKind::Add | HookKind::Insert))
        {
            panic!(
                "observer `{name}`: yield_existing is for an observer of `Add<T>` or `Insert<T>`; \
                 the other events have nothing that already exists"
            );
        }
        if self.descendants.is_some() {
            if scope.is_none() {
                panic!(
                    "observer `{name}`: descendants is for an observer scoped to an entity \
                     (`observe_with`); a global observer hears every event already"
                );
            }
            if propagates {
                panic!(
                    "observer `{name}`: descendants is for an event that does not propagate; \
                     this event reaches the entities along its own route"
                );
            }
        }
    }
}

impl World {
    /// As [`Self::add_observer`], with [`ObserverOptions`].
    ///
    /// # Panics
    /// As `add_observer`, and if the options do not fit the observer (see
    /// [`ObserverOptions::yield_existing`] and
    /// [`ObserverOptions::descendants_via`]). Nothing is added then.
    pub fn add_observer_with<M, S: IntoSystem<M>>(
        &mut self,
        system: S,
        options: ObserverOptions,
    ) -> ObserverId {
        self.register_observer(None, system, options)
    }

    /// As [`Self::observe`], with [`ObserverOptions`].
    ///
    /// # Panics
    /// As [`Self::add_observer_with`].
    pub fn observe_with<M, S: IntoSystem<M>>(
        &mut self,
        entity: Entity,
        system: S,
        options: ObserverOptions,
    ) -> ObserverId {
        self.register_observer(Some(entity), system, options)
    }

    /// Queues the replay of observer `id` (`yield_existing`) the way a
    /// trigger is queued, and delivers it now unless deliveries are already
    /// running further up the stack.
    pub(super) fn queue_replay(
        &mut self,
        id: u64,
        lifecycle: Lifecycle,
        scope: Option<Entity>,
        descendants: Option<Route>,
    ) {
        self.observers.queue.push_back(Box::new(move |world| {
            world.replay(id, lifecycle, scope, descendants);
        }));
        self.deliver_queued();
    }

    /// Finds what the observer is to be told about, now, and tells it.
    fn replay(
        &mut self,
        id: u64,
        lifecycle: Lifecycle,
        scope: Option<Entity>,
        descendants: Option<Route>,
    ) {
        if !self.observers.entries.contains_key(&id) {
            return; // removed since it was added
        }
        let mut holders = Vec::new();
        (lifecycle.holders)(self, &mut holders);
        if let Some(scope) = scope {
            let mut within: HashSet<Entity> = HashSet::from([scope]);
            if let Some(route) = descendants {
                let mut queue: VecDeque<Entity> = VecDeque::from([scope]);
                let mut below = Vec::new();
                while let Some(at) = queue.pop_front() {
                    below.clear();
                    (route.sources)(self, at, &mut below);
                    for &next in &below {
                        if within.insert(next) {
                            queue.push_back(next);
                        }
                    }
                }
            }
            holders.retain(|entity| within.contains(entity));
        }
        (lifecycle.replay)(self, id, scope, &holders);
    }

    /// One replayed delivery of `event` to observer `id`, for `entity`: the
    /// observer's scope, if it has one, is the target it is told.
    pub(super) fn replay_one<E: Event>(
        &mut self,
        event: E,
        id: u64,
        scope: Option<Entity>,
        entity: Entity,
    ) {
        if !self.is_alive(entity) || !self.observers.entries.contains_key(&id) {
            return; // despawned or removed by an earlier delivery of the replay
        }
        let target = scope.unwrap_or(entity);
        if let Some(slot) = self.get_resource_mut::<TriggerSlot<E>>() {
            slot.0 = Some(Delivery {
                event,
                target: Some(target),
                original: Some(entity),
                propagate: AtomicBool::new(false),
                replay: true,
            });
        }
        self.run_observers(&[id], Some(target));
        if let Some(slot) = self.get_resource_mut::<TriggerSlot<E>>() {
            slot.0 = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::Commands;
    use crate::observer::{Add, Insert, On, Remove};
    use crate::system_param::ResMut;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    // A component stored in the Archetype Core, one in the Sparse Shell.
    struct Core(#[allow(dead_code)] u32);
    struct Other;
    struct Shell(#[allow(dead_code)] u32);

    // A relationship that is not the hierarchy, with loops allowed.
    #[derive(Debug)]
    struct Follows(Entity);
    #[derive(Debug)]
    struct Followers(Vec<Entity>);
    impl crate::relationship::Relationship for Follows {
        type Target = Followers;
        fn get(&self) -> Entity {
            self.0
        }
        fn from_entity(entity: Entity) -> Self {
            Follows(entity)
        }
    }
    impl crate::relationship::RelationshipTarget for Followers {
        type Relationship = Follows;
        fn sources(&self) -> &[Entity] {
            &self.0
        }
        fn sources_mut(&mut self, _: crate::relationship::Internal) -> &mut Vec<Entity> {
            &mut self.0
        }
        fn from_sources(sources: Vec<Entity>, _: crate::relationship::Internal) -> Self {
            Followers(sources)
        }
    }

    #[derive(Default)]
    struct Seen(Vec<(Entity, Entity, bool)>);

    /// (target, original target, is_replay) of every delivery.
    fn see<E: Event>(on: On<E>, mut seen: ResMut<Seen>) {
        seen.0.push((
            on.target().unwrap(),
            on.original_target().unwrap(),
            on.is_replay(),
        ));
    }

    fn world() -> World {
        let mut w = World::new();
        w.insert_resource(Seen::default());
        w
    }

    fn seen(w: &World) -> Vec<(Entity, Entity, bool)> {
        w.get_resource::<Seen>().unwrap().0.clone()
    }

    fn entities(w: &World) -> Vec<Entity> {
        seen(w).iter().map(|s| s.1).collect()
    }

    fn replay() -> ObserverOptions {
        ObserverOptions::new().yield_existing()
    }

    // ── what is replayed ─────────────────────────────────────────────

    #[test]
    fn without_the_option_an_observer_hears_only_what_comes_after() {
        let mut w = world();
        let early = w.spawn();
        w.insert_static(early, Core(1));
        w.add_observer(see::<Add<Core>>);
        assert!(seen(&w).is_empty());
        let late = w.spawn();
        w.insert_static(late, Core(2));
        assert_eq!(seen(&w), [(late, late, false)]);
    }

    #[test]
    fn default_options_are_what_add_observer_uses() {
        let mut w = world();
        let early = w.spawn();
        w.insert_static(early, Core(1));
        w.add_observer_with(see::<Add<Core>>, ObserverOptions::new());
        assert!(seen(&w).is_empty());
        assert_eq!(w.observer_count(), 1);
    }

    #[test]
    fn the_replay_goes_through_the_core_in_storage_order_and_is_marked() {
        let mut w = world();
        // Archetypes: {Core} first, then {Core, Other}.
        let e1 = w.spawn();
        w.insert_static(e1, Core(1));
        let e2 = w.spawn();
        w.insert_static(e2, Core(2));
        w.insert_static(e2, Other);
        let e3 = w.spawn();
        w.insert_static(e3, Core(3));
        let mut expected = Vec::new();
        for (entity, _) in w.query_static::<Core>() {
            expected.push(entity);
        }
        assert_eq!(expected.len(), 3);
        w.add_observer_with(see::<Add<Core>>, replay());
        assert_eq!(entities(&w), expected);
        assert!(seen(&w).iter().all(|s| s.0 == s.1 && s.2));
    }

    #[test]
    fn the_replay_goes_through_the_shell_too() {
        let mut w = world();
        let [a, b, c] = [w.spawn(), w.spawn(), w.spawn()];
        for (e, n) in [(a, 1), (b, 2), (c, 3)] {
            w.insert(e, Shell(n));
        }
        let hidden = w.spawn();
        w.insert(hidden, Shell(9));
        w.set_disabled(hidden, true);
        let expected: Vec<Entity> = w.query::<Shell>().map(|(e, _)| e).collect();
        assert_eq!(expected.len(), 3, "the disabled one is not in a query");
        w.add_observer_with(see::<Add<Shell>>, replay());
        assert_eq!(entities(&w), expected);
        assert!(seen(&w).iter().all(|s| s.2));
    }

    #[test]
    fn an_insert_observer_is_replayed_the_same_way() {
        let mut w = world();
        let e = w.spawn();
        w.insert_static(e, Core(1));
        w.add_observer_with(see::<Insert<Core>>, replay());
        assert_eq!(seen(&w), [(e, e, true)]);
        let late = w.spawn();
        w.insert_static(late, Core(2));
        assert_eq!(seen(&w).last(), Some(&(late, late, false)));
        // A Shell value that is overwritten is an Insert as well.
        let shell = w.spawn();
        w.insert(shell, Shell(1));
        w.add_observer_with(see::<Insert<Shell>>, replay());
        let before = seen(&w).len();
        w.insert(shell, Shell(2));
        assert_eq!(seen(&w).len(), before + 1);
        assert!(!seen(&w).last().unwrap().2);
    }

    #[test]
    fn the_replay_leaves_out_what_a_query_leaves_out() {
        let mut w = world();
        w.register_toggleable::<Core>().unwrap();
        let [shown, hidden, off, gone] = [w.spawn(), w.spawn(), w.spawn(), w.spawn()];
        for e in [shown, hidden, off, gone] {
            w.insert_static(e, Core(1));
        }
        w.set_disabled(hidden, true);
        w.set_component_enabled::<Core>(off, false).unwrap();
        w.despawn(gone);
        w.add_observer_with(see::<Add<Core>>, replay());
        assert_eq!(entities(&w), [shown]);
    }

    #[test]
    fn a_replay_of_nothing_is_nothing() {
        let mut w = world();
        w.add_observer_with(see::<Add<Core>>, replay());
        assert!(seen(&w).is_empty());
        assert_eq!(w.observer_count(), 1);
    }

    #[test]
    fn a_scoped_observer_is_replayed_for_its_own_entity_only() {
        let mut w = world();
        let [a, b] = [w.spawn(), w.spawn()];
        w.insert_static(a, Core(1));
        w.insert_static(b, Core(2));
        w.observe_with(a, see::<Add<Core>>, replay());
        assert_eq!(seen(&w), [(a, a, true)]);
    }

    #[test]
    fn a_scoped_observer_of_an_entity_without_the_component_is_replayed_nothing() {
        let mut w = world();
        let [a, b] = [w.spawn(), w.spawn()];
        w.insert_static(b, Core(2));
        w.observe_with(a, see::<Add<Core>>, replay());
        assert!(seen(&w).is_empty());
    }

    #[test]
    fn with_descendants_the_replay_covers_the_subtree_in_storage_order() {
        let mut w = world();
        let root = w.spawn();
        let outsider = w.spawn();
        let k1 = w.spawn_child(root).unwrap();
        let g1 = w.spawn_child(k1).unwrap();
        let k2 = w.spawn_child(root).unwrap();
        // Storage order is the order they got the component in.
        for e in [g1, outsider, root, k2, k1] {
            w.insert_static(e, Core(1));
        }
        let storage: Vec<Entity> = w.query_static::<Core>().map(|(e, _)| e).collect();
        w.observe_with(root, see::<Add<Core>>, replay().descendants());
        let expected: Vec<Entity> = storage.into_iter().filter(|e| *e != outsider).collect();
        assert_eq!(entities(&w), expected);
        // The observer is told its own entity as the target.
        assert!(seen(&w).iter().all(|s| s.0 == root && s.2));
    }

    #[test]
    fn replay_without_descendants_does_not_look_below_the_scope() {
        let mut w = world();
        let root = w.spawn();
        let kid = w.spawn_child(root).unwrap();
        w.insert_static(kid, Core(1));
        w.observe_with(root, see::<Add<Core>>, replay());
        assert!(seen(&w).is_empty());
    }

    #[test]
    fn a_replay_follows_the_route_that_was_asked() {
        let mut w = world();
        let [top, fan, child] = [w.spawn(), w.spawn(), w.spawn()];
        w.relate::<Follows>(fan, top).unwrap();
        w.set_parent(child, top).unwrap();
        for e in [top, fan, child] {
            w.insert_static(e, Core(1));
        }
        w.observe_with(top, see::<Add<Core>>, replay().descendants_via::<Follows>());
        assert_eq!(entities(&w), [top, fan]);
    }

    #[test]
    fn a_replay_over_a_loop_in_the_route_ends() {
        let mut w = world();
        let [a, b, c] = [w.spawn(), w.spawn(), w.spawn()];
        w.relate::<Follows>(a, b).unwrap();
        w.relate::<Follows>(b, c).unwrap();
        w.relate::<Follows>(c, a).unwrap();
        for e in [a, b, c] {
            w.insert_static(e, Core(1));
        }
        w.observe_with(a, see::<Add<Core>>, replay().descendants_via::<Follows>());
        let heard = entities(&w);
        assert_eq!(heard.len(), 3, "each once");
        assert_eq!(
            heard.into_iter().collect::<HashSet<_>>(),
            HashSet::from([a, b, c])
        );
    }

    // ── when it runs ─────────────────────────────────────────────────

    #[test]
    fn the_commands_methods_carry_the_options() {
        #[derive(Default)]
        struct Late(Option<Entity>);
        fn adder(
            _on: On<Remove<Other>>,
            mut commands: Commands,
            late: crate::system_param::Res<Late>,
        ) {
            // A scoped observer that asks for the descendants and for the
            // replay, added through the entity's commands.
            let root = late.0.unwrap();
            commands
                .entity(root)
                .observe_with(see::<Add<Core>>, replay().descendants());
        }
        let mut w = world();
        let root = w.spawn();
        let kid = w.spawn_child(root).unwrap();
        w.insert_static(kid, Core(1));
        w.insert_static(root, Other);
        w.insert_resource(Late(Some(root)));
        w.add_observer(adder);
        w.remove_static::<Other>(root);
        // Replayed for the child, as the observer asked...
        assert_eq!(seen(&w), [(root, kid, true)]);
        // ...and it hears what happens below the root from now on.
        let kid2 = w.spawn_child(root).unwrap();
        w.insert_static(kid2, Core(2));
        assert_eq!(seen(&w).last(), Some(&(root, kid2, false)));
    }

    #[test]
    fn the_replay_is_delivered_before_add_observer_with_returns() {
        let mut w = world();
        let e = w.spawn();
        w.insert_static(e, Core(1));
        let id = w.add_observer_with(see::<Add<Core>>, replay());
        assert_eq!(seen(&w).len(), 1);
        assert!(w.remove_observer(id));
    }

    #[test]
    fn an_observer_added_from_inside_an_observer_is_replayed_after_that_one_finishes() {
        #[derive(Default)]
        struct Order(Vec<&'static str>);
        fn replayed(on: On<Add<Core>>, mut order: ResMut<Order>) {
            order.0.push(if on.is_replay() { "replay" } else { "live" });
        }
        fn adder(_on: On<Remove<Other>>, mut order: ResMut<Order>, mut commands: Commands) {
            order.0.push("adder starts");
            commands.add_observer_with(replayed, replay());
            order.0.push("adder ends");
        }
        let mut w = world();
        w.insert_resource(Order::default());
        let e = w.spawn();
        w.insert_static(e, Core(1));
        w.insert_static(e, Other);
        w.add_observer(adder);
        w.remove_static::<Other>(e);
        assert_eq!(
            w.get_resource::<Order>().unwrap().0,
            ["adder starts", "adder ends", "replay"]
        );
    }

    #[test]
    fn an_observer_that_removes_itself_stops_its_own_replay() {
        #[derive(Default)]
        struct Me(Option<ObserverId>);
        fn once(
            on: On<Add<Core>>,
            mut seen: ResMut<Seen>,
            me: crate::system_param::Res<Me>,
            mut commands: Commands,
        ) {
            seen.0.push((
                on.target().unwrap(),
                on.original_target().unwrap(),
                on.is_replay(),
            ));
            let id = me.0.unwrap();
            commands.queue(move |w| {
                w.remove_observer(id);
            });
        }
        let mut w = world();
        for _ in 0..3 {
            let e = w.spawn();
            w.insert_static(e, Core(1));
        }
        // The replay runs before `add_observer_with` returns, so the id the
        // observer will get is named first.
        let id = ObserverId(w.observers.next);
        w.insert_resource(Me(Some(id)));
        w.add_observer_with(once, replay());
        assert_eq!(seen(&w).len(), 1);
        assert_eq!(w.observer_count(), 0);
    }

    #[test]
    fn an_earlier_delivery_that_despawns_a_later_holder_skips_it() {
        fn reap_next(on: On<Add<Core>>, mut commands: Commands, mut seen: ResMut<Seen>) {
            let me = on.original_target().unwrap();
            seen.0.push((me, me, on.is_replay()));
            // Despawn the entity that came last in the replay.
            commands.queue(move |w| {
                let last = w.query_static::<Core>().map(|(e, _)| e).last();
                if let Some(last) = last {
                    if last != me {
                        w.despawn(last);
                    }
                }
            });
        }
        let mut w = world();
        let all: Vec<Entity> = (0..4).map(|_| w.spawn()).collect();
        for e in &all {
            w.insert_static(*e, Core(1));
        }
        let order: Vec<Entity> = w.query_static::<Core>().map(|(e, _)| e).collect();
        w.add_observer_with(reap_next, replay());
        let heard = entities(&w);
        assert_eq!(heard[0], order[0]);
        assert!(
            !heard.contains(&order[3]),
            "the last was despawned before its turn"
        );
        assert!(heard.len() < 4);
    }

    #[test]
    fn an_observer_removed_before_its_queued_replay_runs_is_not_replayed() {
        fn adder(_on: On<Remove<Other>>, mut commands: Commands) {
            commands.queue(|w| {
                // The replay waits behind the observer that is running (this
                // command is applied inside it), so the removal comes first.
                let id = w.add_observer_with(see::<Add<Core>>, replay());
                assert!(w.remove_observer(id));
            });
        }
        let mut w = world();
        let e = w.spawn();
        w.insert_static(e, Core(1));
        w.insert_static(e, Other);
        w.add_observer(adder);
        w.remove_static::<Other>(e);
        assert!(seen(&w).is_empty());
        assert_eq!(w.observer_count(), 1);
    }

    // ── what is refused ──────────────────────────────────────────────

    #[test]
    fn yield_existing_is_refused_for_what_has_nothing_that_exists() {
        let mut w = world();
        fn custom(_on: On<Probe>) {}
        struct Probe;
        impl Event for Probe {}
        type Attempt = Box<dyn Fn(&mut World)>;
        let attempts: [Attempt; 4] = [
            Box::new(|w| {
                w.add_observer_with(see::<Remove<Core>>, replay());
            }),
            Box::new(|w| {
                w.add_observer_with(custom, replay());
            }),
            Box::new(|w| {
                w.add_observer_with(see::<crate::observer::Discard<Core>>, replay());
            }),
            Box::new(|w| {
                w.add_observer_with(see::<crate::observer::Despawn<Core>>, replay());
            }),
        ];
        for attempt in attempts {
            assert!(catch_unwind(AssertUnwindSafe(|| attempt(&mut w))).is_err());
            assert_eq!(w.observer_count(), 0);
        }
    }

    #[test]
    fn descendants_is_refused_for_a_global_observer() {
        let mut w = world();
        let result = catch_unwind(AssertUnwindSafe(|| {
            w.add_observer_with(see::<Add<Core>>, ObserverOptions::new().descendants());
        }));
        assert!(result.is_err());
        assert_eq!(w.observer_count(), 0);
        assert_eq!(w.observers.climbers(), 0);
    }

    #[test]
    fn an_option_that_is_refused_triggers_no_replay() {
        let mut w = world();
        let e = w.spawn();
        w.insert_static(e, Core(1));
        let result = catch_unwind(AssertUnwindSafe(|| {
            w.add_observer_with(see::<Add<Core>>, replay().descendants());
        }));
        assert!(result.is_err());
        assert!(seen(&w).is_empty());
    }

    #[test]
    fn the_options_are_debug_and_copy() {
        let a = replay().descendants();
        let b = a;
        let text = format!("{a:?} {b:?}");
        assert!(text.contains("yield_existing: true"));
        assert!(text.contains("descendants: true"));
        assert_eq!(
            format!("{:?}", ObserverOptions::default()),
            "ObserverOptions { yield_existing: false, descendants: false }"
        );
    }

    // ── against a model ──────────────────────────────────────────────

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

        fn chance(&mut self, percent: u32) -> bool {
            self.below(100) < percent
        }
    }

    /// Random worlds: who holds the component, who is disabled or switched
    /// off, a random tree, a scope or none, with or without descendants. The
    /// replay must be exactly the visible holders (inside the scope's
    /// subtree if there is one), each once, in the order a query lists them.
    #[test]
    fn random_worlds_replay_what_the_model_says() {
        for seed in 0..150u64 {
            let mut rng = Lcg(seed * 31337 + 5);
            let mut w = world();
            w.register_toggleable::<Core>().unwrap();
            let n = 1 + rng.below(14) as usize;
            let ents: Vec<Entity> = (0..n).map(|_| w.spawn()).collect();
            let mut parent: Vec<Option<usize>> = vec![None; n];
            for i in 1..n {
                if rng.chance(70) {
                    let p = rng.below(i as u32) as usize;
                    w.set_parent(ents[i], ents[p]).unwrap();
                    parent[i] = Some(p);
                }
            }
            let mut visible = vec![false; n];
            for i in 0..n {
                if rng.chance(70) {
                    w.insert_static(ents[i], Core(i as u32));
                    visible[i] = true;
                    if rng.chance(15) {
                        w.set_disabled(ents[i], true);
                        visible[i] = false;
                    } else if rng.chance(15) {
                        w.set_component_enabled::<Core>(ents[i], false).unwrap();
                        visible[i] = false;
                    }
                }
            }
            // A disabled entity hides its descendants too.
            let hidden_above = |mut i: usize| loop {
                match parent[i] {
                    Some(p) => {
                        if w.is_disabled(ents[p]) {
                            return true;
                        }
                        i = p;
                    }
                    None => return false,
                }
            };
            let hidden: Vec<bool> = (0..n).map(hidden_above).collect();
            for (shown, hidden) in visible.iter_mut().zip(hidden) {
                *shown = *shown && !hidden;
            }
            let order: Vec<Entity> = w.query_static::<Core>().map(|(e, _)| e).collect();
            let scope = rng.chance(60).then(|| rng.below(n as u32) as usize);
            let below = rng.chance(50);
            let in_subtree = |mut i: usize, root: usize| loop {
                if i == root {
                    return true;
                }
                match parent[i] {
                    Some(p) => i = p,
                    None => return false,
                }
            };
            let options = if below && scope.is_some() {
                replay().descendants()
            } else {
                replay()
            };
            match scope {
                Some(s) => w.observe_with(ents[s], see::<Add<Core>>, options),
                None => w.add_observer_with(see::<Add<Core>>, options),
            };
            let expected: Vec<Entity> = order
                .iter()
                .copied()
                .filter(|e| {
                    let i = ents.iter().position(|x| x == e).unwrap();
                    visible[i]
                        && match scope {
                            None => true,
                            Some(s) => i == s || (below && in_subtree(i, s)),
                        }
                })
                .collect();
            assert_eq!(
                entities(&w),
                expected,
                "seed {seed} scope {scope:?} below {below}"
            );
            assert!(seen(&w).iter().all(|s| s.2));
            if let Some(s) = scope {
                assert!(seen(&w).iter().all(|d| d.0 == ents[s]));
            }
        }
    }
}
