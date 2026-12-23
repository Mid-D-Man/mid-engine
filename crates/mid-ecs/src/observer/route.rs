// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-observer-propagation.md, section "Routes: `observer/route.rs`"
// ============================================================================
//! The routes an event travels: [`Propagates`], [`Direction`], and the
//! delivery loops for an event that goes up, an event that goes down, and an
//! observer that asks to hear what happens below it.
//!
//! An event type names its route with [`Propagates`]:
//!
//! ```
//! use mid_ecs::observer::{Direction, On, Propagates};
//! use mid_ecs::{ChildOf, ResMut, World};
//!
//! // Goes down: delivered at the entity, then at its children, then theirs.
//! struct Reset;
//! impl Propagates for Reset {
//!     type Route = ChildOf;
//!     const DIRECTION: Direction = Direction::Down;
//! }
//!
//! #[derive(Default)]
//! struct Heard(Vec<&'static str>);
//!
//! let mut world = World::new();
//! world.insert_resource(Heard::default());
//! let panel = world.spawn();
//! let button = world.spawn_child(panel).unwrap();
//! world.observe(button, |_on: On<Reset>, mut heard: ResMut<Heard>| {
//!     heard.0.push("button");
//! });
//! world.trigger_targets(Reset, panel);
//! assert_eq!(world.get_resource::<Heard>().unwrap().0, ["button"]);
//! ```

use std::any::TypeId;
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::Ordering;

use super::{Delivery, Event, TriggerSlot};
use crate::hierarchy::ChildOf;
use crate::relationship::Relationship;
use crate::world::{Entity, World};

/// Which way along its route an event goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    /// From the entity it was triggered at to the entity that entity points
    /// at through the route's [`Relationship`], and on from there: for
    /// `ChildOf`, to the parent, the grandparent, and so on to the root.
    Up,
    /// From the entity it was triggered at to every entity that points at it
    /// through the route's [`Relationship`], nearest first: for `ChildOf`, to
    /// the children, then the grandchildren, and so on.
    Down,
}

/// Gives an event type a route: the [`Relationship`] it follows, which way,
/// and whether it starts moving by itself.
///
/// Write only this impl. `Event` comes with it, through a blanket impl, so
/// writing `impl Event for Click {}` as well is a compile error (conflicting
/// implementations). An event with no `Propagates` impl keeps its
/// [`Event::PROPAGATE`] flag: off, or on and climbing `ChildOf`.
///
/// An event is delivered at its target first, and then, as long as the
/// observers of the step leave the flag on ([`On::propagate`](super::On::propagate)),
/// at the next entity of the route. The next entities are chosen after the
/// observers of a step have run and their commands have been applied.
///
/// ```
/// use mid_ecs::observer::{Direction, Propagates};
/// use mid_ecs::ChildOf;
///
/// struct Click;
/// impl Propagates for Click {
///     type Route = ChildOf;
/// }
///
/// // Moves only when an observer asks for each step.
/// struct Drag;
/// impl Propagates for Drag {
///     type Route = ChildOf;
///     const AUTO: bool = false;
/// }
/// # let _ = (Direction::Up, Click, Drag);
/// ```
pub trait Propagates: Send + Sync + 'static {
    /// The relationship the event follows. For [`Direction::Up`] the next
    /// entity is [`Relationship::get`]; for [`Direction::Down`] the next
    /// entities are the sources listed in the target component.
    type Route: Relationship;

    /// Which way the event goes. Up unless the type says otherwise.
    const DIRECTION: Direction = Direction::Up;

    /// Whether the flag is on at the start of each step. With `false` an
    /// observer must say `on.propagate(true)` for the event to move on from
    /// the entity it is at; the flag is back to off at the next step, so each
    /// step has to ask again.
    const AUTO: bool = true;
}

impl<T: Propagates> Event for T {
    const PROPAGATE: bool = true;

    fn propagation() -> Propagation {
        Propagation::of::<T>()
    }
}

/// One relationship, as the three things delivery needs from it (not for
/// use outside this crate).
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct Route {
    /// Names the relationship: two routes are the same when the keys are.
    pub(crate) key: TypeId,
    /// The entity `from` points at.
    pub(crate) next: fn(&World, Entity) -> Option<Entity>,
    /// Pushes the entities that point at `from`, in the order they were
    /// added.
    pub(crate) sources: fn(&World, Entity, &mut Vec<Entity>),
}

impl Route {
    pub(crate) fn of<R: Relationship>() -> Route {
        Route {
            key: TypeId::of::<R>(),
            next: |world, from| world.relation_target::<R>(from),
            sources: |world, from, out| {
                out.extend_from_slice(world.relation_sources::<R::Target>(from));
            },
        }
    }

    /// The hierarchy: what an event with only `PROPAGATE` set follows.
    pub(crate) fn hierarchy() -> Route {
        Route::of::<ChildOf>()
    }
}

/// How an event travels (not for use outside this crate).
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct Propagation {
    pub(crate) direction: Direction,
    pub(crate) auto: bool,
    pub(crate) route: Route,
}

impl Propagation {
    /// What an event gets from the `PROPAGATE` flag alone.
    pub(crate) fn hierarchy_up() -> Propagation {
        Propagation {
            direction: Direction::Up,
            auto: true,
            route: Route::hierarchy(),
        }
    }

    pub(crate) fn of<T: Propagates>() -> Propagation {
        Propagation {
            direction: T::DIRECTION,
            auto: T::AUTO,
            route: Route::of::<T::Route>(),
        }
    }
}

impl World {
    /// Sets the flag of the delivery in the slot to `auto` (the start of a
    /// step), and moves the slot's target to `at`.
    fn step_to<E: Event>(&mut self, at: Option<Entity>, auto: bool) {
        if let Some(delivery) = self
            .get_resource_mut::<TriggerSlot<E>>()
            .and_then(|slot| slot.0.as_mut())
        {
            delivery.target = at;
            delivery.propagate.store(auto, Ordering::Relaxed);
        }
    }

    /// Whether an observer left the flag on at the end of a step.
    fn flag_is_on<E: Event>(&self) -> bool {
        self.get_resource::<TriggerSlot<E>>()
            .and_then(|slot| slot.0.as_ref())
            .is_some_and(|delivery: &Delivery<E>| delivery.propagate.load(Ordering::Relaxed))
    }

    /// An event that goes up: at `target`, then at each next entity of the
    /// route until the flag is off, the route ends, or it comes back round.
    pub(super) fn deliver_up<E: Event>(
        &mut self,
        ids: &[u64],
        target: Option<Entity>,
        propagation: Propagation,
    ) {
        let mut here = target;
        // Brent's cycle check, for a route that can loop: a `ChildOf` made by
        // raw inserts in a world that never enabled the hierarchy (which
        // refuses them), or any relationship that is not `ACYCLIC`.
        let mut marker = target;
        let mut since_marker = 0usize;
        let mut window = 1usize;
        loop {
            self.step_to::<E>(here, propagation.auto);
            self.run_observers(ids, here);
            let Some(at) = here else { break };
            if !self.flag_is_on::<E>() {
                break;
            }
            let Some(next) = (propagation.route.next)(self, at) else {
                break;
            };
            since_marker += 1;
            if Some(next) == marker {
                break;
            }
            if since_marker == window {
                marker = Some(next);
                window *= 2;
                since_marker = 0;
            }
            here = Some(next);
        }
    }

    /// An event that goes down: at `target`, then at everything that points
    /// at it, nearest first. The flag is read per entity: when it is off at
    /// an entity, the entities that point at that one are skipped and the
    /// rest of the walk goes on.
    pub(super) fn deliver_down<E: Event>(
        &mut self,
        ids: &[u64],
        target: Option<Entity>,
        propagation: Propagation,
    ) {
        let Some(start) = target else {
            self.step_to::<E>(None, propagation.auto);
            self.run_observers(ids, None);
            return;
        };
        let mut seen: HashSet<Entity> = HashSet::from([start]);
        let mut queue: VecDeque<Entity> = VecDeque::from([start]);
        let mut below: Vec<Entity> = Vec::new();
        while let Some(at) = queue.pop_front() {
            if !self.is_alive(at) {
                continue; // despawned by an observer since it was queued
            }
            self.step_to::<E>(Some(at), propagation.auto);
            self.run_observers(ids, Some(at));
            if !self.flag_is_on::<E>() {
                continue;
            }
            below.clear();
            (propagation.route.sources)(self, at, &mut below);
            for &next in &below {
                if seen.insert(next) {
                    queue.push_back(next);
                }
            }
        }
    }

    /// Before `entity` is despawned: where each route that some observer
    /// asked to climb leads from it, so that the events of its despawn, which
    /// are delivered when it is gone, can still be heard from above
    /// (`deliver_to_ancestors`). Nothing while no observer has asked.
    pub(crate) fn remember_ancestry(&mut self, entity: Entity) {
        for at in 0..self.observers.climbing.len() {
            let route = self.observers.climbing[at].0;
            if let Some(next) = (route.next)(self, entity) {
                self.observers.gone.insert((entity, route.key), next);
            }
        }
    }

    /// For an event that does not propagate: the observers that asked to
    /// hear what happens below them. Follows each such observer's route up
    /// from `origin`; at each entity it comes to, runs the observers of that
    /// route that are scoped to it. Routes go one after another, in the order
    /// their first observer was added. The delivery's target is the entity of
    /// the step and its original target is `origin`.
    pub(super) fn deliver_to_ancestors<E: Event>(&mut self, ids: &[u64], origin: Entity) {
        // The distinct routes among the observers that asked, each with its
        // observers in the order they were added.
        let mut routes: Vec<(Route, Vec<u64>)> = Vec::new();
        for &id in ids {
            let Some(route) = self
                .observers
                .entries
                .get(&id)
                .and_then(|entry| entry.descendants)
            else {
                continue;
            };
            match routes.iter_mut().find(|(known, _)| known.key == route.key) {
                Some((_, group)) => group.push(id),
                None => routes.push((route, vec![id])),
            }
        }
        for (route, group) in routes {
            let mut here = origin;
            let mut marker = origin;
            let mut since_marker = 0usize;
            let mut window = 1usize;
            loop {
                // An entity that is gone (its despawn is what is being
                // delivered) is followed through what was noted before it
                // went.
                let next = if self.is_alive(here) {
                    (route.next)(self, here)
                } else {
                    self.observers.gone.get(&(here, route.key)).copied()
                };
                let Some(next) = next else { break };
                since_marker += 1;
                if next == marker {
                    break;
                }
                if since_marker == window {
                    marker = next;
                    window *= 2;
                    since_marker = 0;
                }
                self.step_to::<E>(Some(next), false);
                self.run_observers(&group, Some(next));
                here = next;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::Commands;
    use crate::observer::{Add, ObserverOptions, On};
    use crate::relationship::{Internal, RelationshipTarget};
    use crate::system_param::{Res, ResMut};
    use std::panic::{catch_unwind, AssertUnwindSafe};

    // A relationship that is not the hierarchy, with loops allowed.
    #[derive(Debug)]
    struct Follows(Entity);
    #[derive(Debug)]
    struct Followers(Vec<Entity>);

    impl Relationship for Follows {
        type Target = Followers;
        fn get(&self) -> Entity {
            self.0
        }
        fn from_entity(entity: Entity) -> Self {
            Follows(entity)
        }
    }

    impl RelationshipTarget for Followers {
        type Relationship = Follows;
        fn sources(&self) -> &[Entity] {
            &self.0
        }
        fn sources_mut(&mut self, _: Internal) -> &mut Vec<Entity> {
            &mut self.0
        }
        fn from_sources(sources: Vec<Entity>, _: Internal) -> Self {
            Followers(sources)
        }
    }

    macro_rules! route_event {
        ($name:ident, $route:ty, $direction:expr, $auto:expr) => {
            struct $name;
            impl Propagates for $name {
                type Route = $route;
                const DIRECTION: Direction = $direction;
                const AUTO: bool = $auto;
            }
        };
    }

    route_event!(UpFollows, Follows, Direction::Up, true);
    route_event!(UpFollowsManual, Follows, Direction::Up, false);
    route_event!(DownFollows, Follows, Direction::Down, true);
    route_event!(DownFollowsManual, Follows, Direction::Down, false);
    route_event!(UpHierarchy, ChildOf, Direction::Up, true);
    route_event!(Spread, ChildOf, Direction::Down, true);
    route_event!(SpreadManual, ChildOf, Direction::Down, false);

    struct Flagged;
    impl Event for Flagged {
        const PROPAGATE: bool = true;
    }

    struct Hit;
    impl Event for Hit {}

    struct Tag;

    /// Every delivery: the entity of the step and the one it started at.
    #[derive(Default)]
    struct Log(Vec<(Entity, Entity)>);
    /// Entities at which an observer says `propagate(false)`.
    #[derive(Default)]
    struct Stop(HashSet<Entity>);
    /// Entities at which an observer says `propagate(true)`.
    #[derive(Default)]
    struct Go(HashSet<Entity>);
    #[derive(Default)]
    struct Count(usize);
    #[derive(Default)]
    struct Names(Vec<(&'static str, Entity, Entity)>);

    fn record<E: Event>(mut on: On<E>, mut log: ResMut<Log>, stop: Res<Stop>, go: Res<Go>) {
        let at = on.target().unwrap();
        log.0.push((at, on.original_target().unwrap()));
        if stop.0.contains(&at) {
            on.propagate(false);
        }
        if go.0.contains(&at) {
            on.propagate(true);
        }
    }

    fn world() -> World {
        let mut w = World::new();
        w.insert_resource(Log::default());
        w.insert_resource(Stop::default());
        w.insert_resource(Go::default());
        w.insert_resource(Count::default());
        w.insert_resource(Names::default());
        w
    }

    fn targets(w: &World) -> Vec<Entity> {
        w.get_resource::<Log>()
            .unwrap()
            .0
            .iter()
            .map(|d| d.0)
            .collect()
    }

    fn originals(w: &World) -> Vec<Entity> {
        w.get_resource::<Log>()
            .unwrap()
            .0
            .iter()
            .map(|d| d.1)
            .collect()
    }

    fn stop_at(w: &mut World, at: &[Entity]) {
        w.get_resource_mut::<Stop>().unwrap().0 = at.iter().copied().collect();
    }

    fn go_at(w: &mut World, at: &[Entity]) {
        w.get_resource_mut::<Go>().unwrap().0 = at.iter().copied().collect();
    }

    /// a follows b, b follows c.
    fn chain(w: &mut World) -> [Entity; 3] {
        let [a, b, c] = [w.spawn(), w.spawn(), w.spawn()];
        w.relate::<Follows>(a, b).unwrap();
        w.relate::<Follows>(b, c).unwrap();
        [a, b, c]
    }

    /// root, with children k1 and k2; k1 with g1 and g2; k2 with g3.
    fn tree(w: &mut World) -> [Entity; 6] {
        let root = w.spawn();
        let k1 = w.spawn_child(root).unwrap();
        let k2 = w.spawn_child(root).unwrap();
        let g1 = w.spawn_child(k1).unwrap();
        let g2 = w.spawn_child(k1).unwrap();
        let g3 = w.spawn_child(k2).unwrap();
        [root, k1, k2, g1, g2, g3]
    }

    // ── going up ─────────────────────────────────────────────────────

    #[test]
    fn an_event_with_a_route_climbs_that_relationship_and_not_the_hierarchy() {
        let mut w = world();
        let [a, b, c] = chain(&mut w);
        let z = w.spawn();
        w.set_parent(a, z).unwrap();
        w.add_observer(record::<UpFollows>);
        w.trigger_targets(UpFollows, a);
        assert_eq!(targets(&w), [a, b, c]);
        assert_eq!(originals(&w), [a, a, a]);
    }

    #[test]
    fn a_route_of_child_of_climbs_like_the_propagate_flag() {
        let mut w = world();
        let [_, k1, _, g1, _, _] = tree(&mut w);
        w.add_observer(record::<UpHierarchy>);
        w.add_observer(record::<Flagged>);
        w.trigger_targets(UpHierarchy, g1);
        let by_route = targets(&w);
        w.get_resource_mut::<Log>().unwrap().0.clear();
        w.trigger_targets(Flagged, g1);
        assert_eq!(targets(&w), by_route);
        assert_eq!(by_route.len(), 3);
        assert_eq!(by_route[..2], [g1, k1]);
    }

    #[test]
    fn a_propagate_flag_alone_still_means_up_the_hierarchy() {
        let flags = [Flagged::PROPAGATE, Hit::PROPAGATE];
        assert_eq!(flags, [true, false]);
        let p = Flagged::propagation();
        assert_eq!((p.direction, p.auto), (Direction::Up, true));
        assert_eq!(p.route.key, TypeId::of::<ChildOf>());
    }

    #[test]
    fn a_propagates_impl_gives_the_event_its_flag_and_its_route() {
        let flags = [UpFollows::PROPAGATE, DownFollowsManual::PROPAGATE];
        assert_eq!(flags, [true, true]);
        let p = DownFollowsManual::propagation();
        assert_eq!(p.direction, Direction::Down);
        assert!(!p.auto);
        assert_eq!(p.route.key, TypeId::of::<Follows>());
    }

    #[test]
    fn propagate_false_ends_an_upward_route_after_its_step() {
        let mut w = world();
        let [a, b, _c] = chain(&mut w);
        stop_at(&mut w, &[b]);
        w.add_observer(record::<UpFollows>);
        w.trigger_targets(UpFollows, a);
        assert_eq!(targets(&w), [a, b]);
    }

    #[test]
    fn an_upward_event_that_asks_for_each_step_moves_only_as_far_as_it_is_asked() {
        for (asked, expected) in [(0usize, 1usize), (1, 2), (2, 3)] {
            let mut w = world();
            let all = chain(&mut w);
            go_at(&mut w, &all[..asked]);
            w.add_observer(record::<UpFollowsManual>);
            w.trigger_targets(UpFollowsManual, all[0]);
            assert_eq!(targets(&w), all[..expected], "asked at {asked} entities");
        }
        // Asking at the second step only does not help: the first step did
        // not ask, so there is no second step.
        let mut w = world();
        let all = chain(&mut w);
        go_at(&mut w, &[all[1]]);
        w.add_observer(record::<UpFollowsManual>);
        w.trigger_targets(UpFollowsManual, all[0]);
        assert_eq!(targets(&w), [all[0]]);
    }

    #[test]
    fn a_loop_in_the_route_ends_an_upward_climb() {
        let mut w = world();
        let [a, b, c] = [w.spawn(), w.spawn(), w.spawn()];
        w.relate::<Follows>(a, b).unwrap();
        w.relate::<Follows>(b, c).unwrap();
        w.relate::<Follows>(c, a).unwrap();
        w.add_observer(record::<UpFollows>);
        w.trigger_targets(UpFollows, a);
        let heard = targets(&w);
        assert!(
            heard.len() <= 6,
            "each entity of a loop once or twice: {heard:?}"
        );
        for e in [a, b, c] {
            assert!(heard.contains(&e));
        }
    }

    #[test]
    fn a_route_event_without_a_target_runs_once() {
        fn count(_on: On<UpFollows>, mut n: ResMut<Count>) {
            n.0 += 1;
        }
        fn count_down(_on: On<DownFollows>, mut n: ResMut<Count>) {
            n.0 += 10;
        }
        let mut w = world();
        w.add_observer(count);
        w.add_observer(count_down);
        w.trigger(UpFollows);
        w.trigger(DownFollows);
        assert_eq!(w.get_resource::<Count>().unwrap().0, 11);
    }

    // ── going down ───────────────────────────────────────────────────

    #[test]
    fn a_downward_event_reaches_the_children_nearest_first() {
        let mut w = world();
        let [root, k1, k2, g1, g2, g3] = tree(&mut w);
        w.add_observer(record::<Spread>);
        w.trigger_targets(Spread, root);
        assert_eq!(targets(&w), [root, k1, k2, g1, g2, g3]);
        assert!(originals(&w).iter().all(|&o| o == root));
    }

    #[test]
    fn a_downward_event_started_in_the_middle_stays_below_its_start() {
        let mut w = world();
        let [_, k1, _, g1, g2, _] = tree(&mut w);
        w.add_observer(record::<Spread>);
        w.trigger_targets(Spread, k1);
        assert_eq!(targets(&w), [k1, g1, g2]);
        assert_eq!(originals(&w), [k1, k1, k1]);
    }

    #[test]
    fn propagate_false_on_the_way_down_skips_only_what_is_below_that_entity() {
        let mut w = world();
        let [root, k1, k2, _g1, _g2, g3] = tree(&mut w);
        stop_at(&mut w, &[k1]);
        w.add_observer(record::<Spread>);
        w.trigger_targets(Spread, root);
        assert_eq!(targets(&w), [root, k1, k2, g3]);
    }

    #[test]
    fn stopping_at_the_start_of_a_downward_event_ends_it_there() {
        let mut w = world();
        let [root, ..] = tree(&mut w);
        stop_at(&mut w, &[root]);
        w.add_observer(record::<Spread>);
        w.trigger_targets(Spread, root);
        assert_eq!(targets(&w), [root]);
    }

    #[test]
    fn a_downward_event_that_asks_for_each_step_goes_where_it_is_asked() {
        let mut w = world();
        let [root, k1, k2, _g1, _g2, g3] = tree(&mut w);
        go_at(&mut w, &[root, k2]);
        w.add_observer(record::<SpreadManual>);
        w.trigger_targets(SpreadManual, root);
        // k1 is heard but does not ask, so g1 and g2 are not reached; k2 asks.
        assert_eq!(targets(&w), [root, k1, k2, g3]);
    }

    #[test]
    fn a_downward_walk_over_a_loop_delivers_once_to_each() {
        let mut w = world();
        let [a, b, c] = [w.spawn(), w.spawn(), w.spawn()];
        w.relate::<Follows>(b, a).unwrap();
        w.relate::<Follows>(c, b).unwrap();
        w.relate::<Follows>(a, c).unwrap();
        w.add_observer(record::<DownFollows>);
        w.trigger_targets(DownFollows, a);
        assert_eq!(targets(&w), [a, b, c]);
    }

    #[test]
    fn a_wide_and_deep_walk_delivers_each_entity_once() {
        let mut w = world();
        let [top, left, right, bottom] = [w.spawn(), w.spawn(), w.spawn(), w.spawn()];
        w.relate::<Follows>(left, top).unwrap();
        w.relate::<Follows>(right, top).unwrap();
        w.relate::<Follows>(bottom, left).unwrap();
        w.add_observer(record::<DownFollows>);
        w.trigger_targets(DownFollows, top);
        assert_eq!(targets(&w), [top, left, right, bottom]);
    }

    #[test]
    fn an_entity_despawned_before_its_turn_is_skipped_with_what_is_below_it() {
        // (when this entity is reached, despawn that one)
        #[derive(Default)]
        struct Victim(Option<(Entity, Entity)>);
        fn reaper(on: On<Spread>, mut commands: Commands, victim: Res<Victim>) {
            if let Some((when, who)) = victim.0 {
                if on.target() == Some(when) {
                    commands.despawn(who);
                }
            }
        }
        // Before it was queued: k2 is despawned at the root's step, so it is
        // not a child of the root when the children are read.
        let mut w = world();
        let [root, k1, k2, g1, g2, _g3] = tree(&mut w);
        w.insert_resource(Victim(Some((root, k2))));
        w.add_observer(reaper);
        w.add_observer(record::<Spread>);
        w.trigger_targets(Spread, root);
        assert_eq!(targets(&w), [root, k1, g1, g2]);

        // After it was queued: k2 waits in the queue behind k1 when k1's
        // observer despawns it, and is dead when its turn comes.
        let mut w = world();
        let [root, k1, k2, g1, g2, _g3] = tree(&mut w);
        w.insert_resource(Victim(Some((k1, k2))));
        w.add_observer(reaper);
        w.add_observer(record::<Spread>);
        w.trigger_targets(Spread, root);
        assert_eq!(targets(&w), [root, k1, g1, g2]);
        assert!(!w.is_alive(k2));
    }

    #[test]
    fn an_observer_that_despawns_its_own_entity_ends_the_walk_below_it() {
        fn suicide(on: On<Spread>, mut commands: Commands, go: Res<Go>) {
            let at = on.target().unwrap();
            if go.0.contains(&at) {
                commands.despawn(at);
            }
        }
        let mut w = world();
        let [root, k1, k2, _g1, _g2, g3] = tree(&mut w);
        go_at(&mut w, &[k1]);
        w.add_observer(record::<Spread>);
        w.add_observer(suicide);
        w.trigger_targets(Spread, root);
        assert_eq!(targets(&w), [root, k1, k2, g3]);
    }

    #[test]
    fn a_scoped_observer_hears_a_downward_event_at_its_own_entity_only() {
        let mut w = world();
        let [root, _, _, g1, _, _] = tree(&mut w);
        w.observe(g1, |on: On<Spread>, mut names: ResMut<Names>| {
            names
                .0
                .push(("g1", on.target().unwrap(), on.original_target().unwrap()));
        });
        w.add_observer(record::<Spread>);
        w.trigger_targets(Spread, root);
        let names = &w.get_resource::<Names>().unwrap().0;
        assert_eq!(names, &[("g1", g1, root)]);
        assert_eq!(targets(&w).len(), 6, "the global observer heard every step");
    }

    // ── what an observer below asks to hear ──────────────────────────

    fn note<E: Event>(
        label: &'static str,
    ) -> impl Fn(On<E>, ResMut<Names>) + Send + Sync + 'static {
        move |on, mut names| {
            names
                .0
                .push((label, on.target().unwrap(), on.original_target().unwrap()));
        }
    }

    fn heard(w: &World) -> Vec<(&'static str, Entity, Entity)> {
        w.get_resource::<Names>().unwrap().0.clone()
    }

    fn log_add(name: &'static str) -> impl Fn(On<Add<Tag>>, ResMut<Names>) + Send + Sync + 'static {
        move |on, mut names| {
            names
                .0
                .push((name, on.target().unwrap(), on.original_target().unwrap()));
        }
    }

    #[test]
    fn an_observer_that_asked_hears_what_happens_below_its_entity() {
        let mut w = world();
        let [root, k1, _, g1, _, g3] = tree(&mut w);
        w.observe_with(root, log_add("root"), ObserverOptions::new().descendants());
        w.insert_static(g1, Tag);
        w.insert_static(k1, Tag);
        w.insert_static(root, Tag);
        let outsider = w.spawn();
        w.insert_static(outsider, Tag);
        w.insert_static(g3, Tag);
        let names = &w.get_resource::<Names>().unwrap().0;
        assert_eq!(
            names,
            &[
                ("root", root, g1),
                ("root", root, k1),
                ("root", root, root),
                ("root", root, g3),
            ]
        );
    }

    #[test]
    fn an_observer_that_did_not_ask_hears_only_its_own_entity() {
        let mut w = world();
        let [root, _, _, g1, _, _] = tree(&mut w);
        w.observe(root, log_add("root"));
        w.insert_static(g1, Tag);
        assert!(w.get_resource::<Names>().unwrap().0.is_empty());
        w.insert_static(root, Tag);
        assert_eq!(w.get_resource::<Names>().unwrap().0.len(), 1);
    }

    #[test]
    fn the_observers_that_asked_hear_it_once_and_the_global_ones_once() {
        let mut w = world();
        let [root, k1, _, g1, _, _] = tree(&mut w);
        w.add_observer(log_add("global"));
        w.observe_with(root, log_add("root"), ObserverOptions::new().descendants());
        w.observe_with(k1, log_add("k1"), ObserverOptions::new().descendants());
        w.insert_static(g1, Tag);
        let names = &w.get_resource::<Names>().unwrap().0;
        assert_eq!(
            names,
            &[("global", g1, g1), ("k1", k1, g1), ("root", root, g1)],
            "at the entity first, then nearest ancestor first"
        );
    }

    #[test]
    fn a_removal_and_a_despawn_are_both_heard_from_above() {
        use crate::observer::{Despawn, Discard, Remove};
        let mut w = world();
        let [root, _, _, g1, _, g3] = tree(&mut w);
        w.insert_static(g1, Tag);
        w.insert_static(g3, Tag);
        let ask = ObserverOptions::new().descendants();
        w.observe_with(root, note::<Remove<Tag>>("remove"), ask);
        w.observe_with(root, note::<Discard<Tag>>("discard"), ask);
        w.observe_with(root, note::<Despawn<Tag>>("despawn"), ask);
        w.remove_static::<Tag>(g1);
        assert_eq!(heard(&w), [("discard", root, g1), ("remove", root, g1)]);
        w.despawn(g3);
        assert_eq!(
            heard(&w)[2..],
            [
                ("despawn", root, g3),
                ("discard", root, g3),
                ("remove", root, g3)
            ]
        );
        assert!(w.observers.gone.is_empty());
    }

    #[test]
    fn a_despawn_climbs_through_entities_that_went_with_it() {
        use crate::observer::Despawn;
        let mut w = world();
        let top = w.spawn();
        let mut below = vec![top];
        for _ in 0..4 {
            below.push(w.spawn_child(*below.last().unwrap()).unwrap());
        }
        // Only the leaf says anything; its climb passes three that are gone.
        let leaf = below[4];
        w.insert_static(leaf, Tag);
        let ask = ObserverOptions::new().descendants();
        w.observe_with(top, note::<Despawn<Tag>>("top"), ask);
        w.despawn(below[1]);
        assert!(!w.is_alive(leaf));
        assert_eq!(heard(&w), [("top", top, leaf)]);
        assert!(w.observers.gone.is_empty());
    }

    #[test]
    fn a_despawned_subtree_is_heard_above_it_once_for_each_entity() {
        use crate::observer::Despawn;
        let mut w = world();
        let [root, k1, _, g1, g2, g3] = tree(&mut w);
        for e in [k1, g1, g2, g3] {
            w.insert_static(e, Tag);
        }
        let ask = ObserverOptions::new().descendants();
        w.observe_with(root, note::<Despawn<Tag>>("root"), ask);
        w.despawn(k1);
        let heard = heard(&w);
        assert_eq!(heard.len(), 3);
        assert!(heard.iter().all(|h| h.1 == root));
        let originals: HashSet<Entity> = heard.iter().map(|h| h.2).collect();
        assert_eq!(originals, HashSet::from([k1, g1, g2]));
    }

    #[test]
    fn an_observer_on_an_entity_despawned_with_them_does_not_hear_them() {
        use crate::observer::Despawn;
        let mut w = world();
        let [root, k1, _, g1, _, _] = tree(&mut w);
        w.insert_static(g1, Tag);
        let ask = ObserverOptions::new().descendants();
        w.observe_with(k1, note::<Despawn<Tag>>("k1"), ask);
        w.observe_with(root, note::<Despawn<Tag>>("root"), ask);
        w.despawn(k1);
        assert_eq!(heard(&w), [("root", root, g1)]);
        assert_eq!(w.observer_count(), 1);
    }

    #[test]
    fn a_despawn_asked_for_inside_an_observer_is_heard_from_above() {
        use crate::observer::Despawn;
        struct Kill(Entity);
        impl Event for Kill {}
        let mut w = world();
        let [root, k1, _, g1, _, _] = tree(&mut w);
        w.insert_static(g1, Tag);
        let ask = ObserverOptions::new().descendants();
        w.observe_with(root, note::<Despawn<Tag>>("root"), ask);
        // What the despawn says waits for this observer to return.
        w.add_observer(|on: On<Kill>, mut commands: Commands| commands.despawn(on.event().0));
        w.trigger(Kill(k1));
        assert_eq!(heard(&w), [("root", root, g1)]);
        assert!(w.observers.gone.is_empty());

        // And when the observer runs among the hooks of an insert.
        struct Doomed;
        w.add_observer(|on: On<Add<Doomed>>, mut commands: Commands| {
            commands.despawn(on.target().unwrap());
        });
        let g3 = w.spawn_child(root).unwrap();
        w.insert_static(g3, Tag);
        w.insert_static(g3, Doomed);
        assert!(!w.is_alive(g3));
        assert_eq!(heard(&w)[1..], [("root", root, g3)]);
        assert!(w.observers.gone.is_empty());
    }

    #[test]
    fn a_despawn_climbs_every_route_that_was_asked_for() {
        use crate::observer::Despawn;
        let mut w = world();
        let [e, q, p] = [w.spawn(), w.spawn(), w.spawn()];
        w.relate::<Follows>(e, q).unwrap();
        w.set_parent(e, p).unwrap();
        w.insert_static(e, Tag);
        let hierarchy = ObserverOptions::new().descendants();
        let follows = ObserverOptions::new().descendants_via::<Follows>();
        w.observe_with(p, note::<Despawn<Tag>>("parent"), hierarchy);
        w.observe_with(q, note::<Despawn<Tag>>("followed"), follows);
        w.despawn(e);
        assert_eq!(heard(&w), [("parent", p, e), ("followed", q, e)]);
    }

    #[test]
    fn what_is_noted_for_a_despawn_goes_even_when_nothing_is_delivered() {
        let mut w = world();
        let [root, _, _, g1, _, _] = tree(&mut w);
        w.observe_with(
            root,
            note::<Hit>("hit"),
            ObserverOptions::new().descendants(),
        );
        // Its parent keeps another child, so no hook queues anything.
        w.despawn(g1);
        assert!(heard(&w).is_empty());
        assert!(w.observers.gone.is_empty());
    }

    #[test]
    fn only_the_routes_somebody_asked_for_are_noted() {
        let mut w = world();
        let [e, q, p] = [w.spawn(), w.spawn(), w.spawn()];
        w.relate::<Follows>(e, q).unwrap();
        w.set_parent(e, p).unwrap();
        w.observe(p, note::<Hit>("own"));
        w.remember_ancestry(e);
        assert!(w.observers.gone.is_empty());

        let hierarchy = ObserverOptions::new().descendants();
        let a = w.observe_with(p, note::<Hit>("a"), hierarchy);
        let b = w.observe_with(p, note::<Hit>("b"), hierarchy);
        w.remember_ancestry(e);
        let parent_of_e = (e, TypeId::of::<ChildOf>());
        assert_eq!(w.observers.gone.len(), 1);
        assert_eq!(w.observers.gone.get(&parent_of_e), Some(&p));

        let follows = ObserverOptions::new().descendants_via::<Follows>();
        let c = w.observe_with(q, note::<Hit>("c"), follows);
        w.remember_ancestry(e);
        assert_eq!(w.observers.gone.len(), 2);

        // A route stays while anyone still asks for it.
        assert_eq!(w.observers.climbing.len(), 2);
        w.remove_observer(a);
        assert_eq!(w.observers.climbing.len(), 2);
        w.remove_observer(b);
        assert_eq!(w.observers.climbing.len(), 1);
        w.remove_observer(c);
        assert!(w.observers.climbing.is_empty());
    }

    #[test]
    fn a_panic_while_a_despawn_is_heard_drops_what_was_noted() {
        use crate::observer::Despawn;
        let mut w = world();
        let [root, _, _, g1, _, _] = tree(&mut w);
        w.insert_static(g1, Tag);
        let ask = ObserverOptions::new().descendants();
        w.observe_with(
            root,
            |_: On<Despawn<Tag>>| {
                panic!("boom");
            },
            ask,
        );
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            w.despawn(g1);
        }));
        assert!(outcome.is_err());
        assert!(w.observers.gone.is_empty());
    }

    #[test]
    fn what_was_noted_is_dropped_when_another_hook_command_panics() {
        fn on_despawn(w: &mut crate::DeferredWorld<'_>, _: crate::HookContext) {
            w.commands().queue(|_| panic!("boom"));
        }
        struct Bomb;
        let mut w = world();
        let [root, _, _, g1, _, _] = tree(&mut w);
        w.register_component_hooks::<Bomb>().on_despawn(on_despawn);
        w.insert_static(g1, Bomb);
        w.observe_with(
            root,
            note::<Hit>("hit"),
            ObserverOptions::new().descendants(),
        );
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            w.despawn(g1);
        }));
        assert!(outcome.is_err());
        assert!(w.observers.gone.is_empty());
    }

    /// Random `ChildOf` forests with observers scoped to random entities, and
    /// random despawns, one at a time or several asked for inside one
    /// observer: every entity that goes says so once to each observer on a
    /// living entity that was above it.
    #[test]
    fn random_despawns_are_heard_above_as_the_model_says() {
        use crate::observer::Despawn;
        struct Kill(Vec<Entity>);
        impl Event for Kill {}
        #[derive(Default)]
        struct Said(Vec<(usize, usize)>);

        for seed in 0..400u64 {
            let mut rng = Lcg(seed * 7919 + 11);
            let mut w = world();
            w.insert_resource(Said::default());
            let n = 2 + rng.below(14) as usize;
            let ents: Vec<Entity> = (0..n).map(|_| w.spawn()).collect();
            let mut parent: Vec<Option<usize>> = vec![None; n];
            let mut tagged = vec![false; n];
            for i in 0..n {
                // Mostly the one before, so that the chains are long.
                if i > 0 && rng.chance(85) {
                    let p = if rng.chance(50) {
                        i - 1
                    } else {
                        rng.below(i as u32) as usize
                    };
                    w.set_parent(ents[i], ents[p]).unwrap();
                    parent[i] = Some(p);
                }
                if rng.chance(70) {
                    w.insert_static(ents[i], Tag);
                    tagged[i] = true;
                }
            }
            let mut scopes: Vec<usize> = Vec::new();
            // Mostly high in the forest, where there is something to hear.
            for observer in 0..2 + rng.below(6) as usize {
                let high = 1 + rng.below(n as u32);
                let scope = rng.below(high) as usize;
                let all = ents.clone();
                w.observe_with(
                    ents[scope],
                    move |on: On<Despawn<Tag>>, mut said: ResMut<Said>| {
                        let from = on.original_target().unwrap();
                        let from = all.iter().position(|e| *e == from).unwrap();
                        said.0.push((observer, from));
                    },
                    ObserverOptions::new().descendants(),
                );
                scopes.push(scope);
            }

            let wanted = 1 + rng.below(3) as usize;
            let picks: Vec<usize> = (0..wanted)
                .map(|_| 1 + rng.below(n as u32 - 1) as usize)
                .collect();
            // `gone[i]`: `i` or something above it was picked.
            let mut gone = vec![false; n];
            for i in 0..n {
                gone[i] = picks.contains(&i) || parent[i].is_some_and(|p| gone[p]);
            }
            if seed % 2 == 0 {
                w.add_observer(|on: On<Kill>, mut commands: Commands| {
                    for &e in &on.event().0 {
                        commands.despawn(e);
                    }
                });
                w.trigger(Kill(picks.iter().map(|&i| ents[i]).collect()));
            } else {
                // One at a time: what is above may still be alive when an
                // earlier one is heard.
                gone = vec![false; n];
            }

            let mut expected: Vec<(usize, usize)> = Vec::new();
            let mut hear = |gone: &[bool], went: &[usize]| {
                for &i in went {
                    if !tagged[i] {
                        continue;
                    }
                    let mut at = parent[i];
                    while let Some(a) = at {
                        for (observer, scope) in scopes.iter().enumerate() {
                            if *scope == a && !gone[a] {
                                expected.push((observer, i));
                            }
                        }
                        at = parent[a];
                    }
                }
            };
            if seed % 2 == 0 {
                let went: Vec<usize> = (0..n).filter(|&i| gone[i]).collect();
                hear(&gone, &went);
            } else {
                for &pick in &picks {
                    let was = gone.clone();
                    for i in 0..n {
                        gone[i] = was[i] || i == pick || parent[i].is_some_and(|p| gone[p]);
                    }
                    let went: Vec<usize> = (0..n).filter(|&i| gone[i] && !was[i]).collect();
                    w.despawn(ents[pick]);
                    hear(&gone, &went);
                }
            }

            let mut said = w.get_resource::<Said>().unwrap().0.clone();
            said.sort_unstable();
            expected.sort_unstable();
            assert_eq!(
                said, expected,
                "seed {seed} parents {parent:?} picks {picks:?}"
            );
            assert!(w.observers.gone.is_empty(), "seed {seed}");
        }
    }

    #[test]
    fn every_lifecycle_event_of_a_live_descendant_climbs() {
        use crate::observer::{Discard, Insert, Remove};
        struct Mood(#[allow(dead_code)] u32);
        let mut w = world();
        let [root, _, _, g1, _, _] = tree(&mut w);
        let ask = ObserverOptions::new().descendants();
        w.observe_with(root, note::<Add<Tag>>("add tag"), ask);
        w.observe_with(root, note::<Insert<Tag>>("insert tag"), ask);
        w.observe_with(root, note::<Discard<Tag>>("discard tag"), ask);
        w.observe_with(root, note::<Remove<Tag>>("remove tag"), ask);
        w.observe_with(root, note::<Add<Mood>>("add mood"), ask);
        w.observe_with(root, note::<Insert<Mood>>("insert mood"), ask);
        w.observe_with(root, note::<Discard<Mood>>("discard mood"), ask);
        w.register_toggleable::<Tag>().unwrap();
        let took = |w: &mut World| -> Vec<&'static str> {
            let names = std::mem::take(&mut w.get_resource_mut::<Names>().unwrap().0);
            assert!(names.iter().all(|n| n.1 == root && n.2 == g1), "{names:?}");
            let mut labels: Vec<_> = names.iter().map(|n| n.0).collect();
            labels.sort_unstable();
            labels
        };
        w.insert_static(g1, Tag);
        assert_eq!(took(&mut w), ["add tag", "insert tag"]);
        w.insert(g1, Mood(1));
        assert_eq!(took(&mut w), ["add mood", "insert mood"]);
        w.insert(g1, Mood(2));
        assert_eq!(took(&mut w), ["discard mood", "insert mood"]);
        w.set_component_enabled::<Tag>(g1, false).unwrap();
        // Switching off has the lifecycle of a removal, back on of an add.
        assert_eq!(took(&mut w), ["discard tag", "remove tag"]);
        w.set_component_enabled::<Tag>(g1, true).unwrap();
        assert_eq!(took(&mut w), ["add tag", "insert tag"]);
        w.remove_static::<Tag>(g1);
        assert_eq!(took(&mut w), ["discard tag", "remove tag"]);
    }

    #[test]
    fn a_custom_event_is_heard_from_below_too() {
        fn on_hit(on: On<Hit>, mut names: ResMut<Names>) {
            names
                .0
                .push(("hit", on.target().unwrap(), on.original_target().unwrap()));
        }
        let mut w = world();
        let [root, _, _, g1, _, _] = tree(&mut w);
        w.observe_with(root, on_hit, ObserverOptions::new().descendants());
        w.trigger_targets(Hit, g1);
        w.trigger(Hit);
        assert_eq!(w.get_resource::<Names>().unwrap().0, [("hit", root, g1)]);
    }

    #[test]
    fn descendants_via_follows_the_other_relationship() {
        let mut w = world();
        let [a, b, c] = chain(&mut w); // a follows b, b follows c
        let parent = w.spawn();
        w.set_parent(a, parent).unwrap();
        w.observe_with(
            c,
            log_add("c"),
            ObserverOptions::new().descendants_via::<Follows>(),
        );
        w.observe_with(
            parent,
            log_add("parent"),
            ObserverOptions::new().descendants(),
        );
        w.insert_static(a, Tag);
        let names = &w.get_resource::<Names>().unwrap().0;
        // Two routes: the first one asked (Follows, from `c`) goes first.
        assert_eq!(names, &[("c", c, a), ("parent", parent, a)]);
        let _ = b;
    }

    #[test]
    fn routes_are_climbed_one_after_another_in_the_order_they_were_asked() {
        let mut w = world();
        let [e, q, p] = [w.spawn(), w.spawn(), w.spawn()];
        w.relate::<Follows>(e, q).unwrap();
        w.set_parent(e, p).unwrap();
        let hier = ObserverOptions::new().descendants();
        let follows = ObserverOptions::new().descendants_via::<Follows>();
        w.observe_with(p, log_add("o1"), hier);
        w.observe_with(q, log_add("o2"), follows);
        w.observe_with(p, log_add("o3"), hier);
        w.insert_static(e, Tag);
        let names: Vec<_> = w
            .get_resource::<Names>()
            .unwrap()
            .0
            .iter()
            .map(|n| n.0)
            .collect();
        assert_eq!(names, ["o1", "o3", "o2"]);
    }

    #[test]
    fn a_loop_in_the_route_ends_the_climb_of_an_observer_that_asked() {
        let mut w = world();
        let [a, b, c] = [w.spawn(), w.spawn(), w.spawn()];
        w.relate::<Follows>(a, b).unwrap();
        w.relate::<Follows>(b, c).unwrap();
        w.relate::<Follows>(c, a).unwrap();
        w.observe_with(
            c,
            log_add("c"),
            ObserverOptions::new().descendants_via::<Follows>(),
        );
        w.insert_static(a, Tag);
        let heard = w.get_resource::<Names>().unwrap().0.len();
        assert!((1..=2).contains(&heard), "{heard}");
    }

    #[test]
    fn an_option_the_observer_cannot_honour_is_refused_and_adds_nothing() {
        fn plain(_on: On<Hit>) {}
        let mut w = world();
        let e = w.spawn();
        let ask = ObserverOptions::new().descendants();
        type Attempt = Box<dyn Fn(&mut World)>;
        let refused: [Attempt; 2] = [
            Box::new(move |w| {
                w.add_observer_with(plain, ask);
            }),
            Box::new(move |w| {
                w.observe_with(e, record::<UpFollows>, ask);
            }),
        ];
        for add in refused {
            assert!(catch_unwind(AssertUnwindSafe(|| add(&mut w))).is_err());
            assert_eq!(w.observer_count(), 0);
            assert_eq!(w.observers.climbers(), 0);
        }
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                w.observe_with(e, record::<Flagged>, ask);
            }))
            .is_err(),
            "an event with only the PROPAGATE flag already propagates"
        );
    }

    #[test]
    fn removing_an_observer_that_asked_takes_it_off_the_count() {
        let mut w = world();
        let e = w.spawn();
        let id = w.observe_with(e, log_add("e"), ObserverOptions::new().descendants());
        assert_eq!(w.observers.climbers(), 1);
        assert!(w.remove_observer(id));
        assert_eq!(w.observers.climbers(), 0);
        // One whose entity is gone stays until it is next triggered at (as
        // with any scoped observer), and then counts off the same way.
        fn on_hit(_on: On<Hit>) {}
        let doomed = w.spawn();
        w.observe_with(doomed, on_hit, ObserverOptions::new().descendants());
        w.despawn(doomed);
        assert_eq!((w.observer_count(), w.observers.climbers()), (1, 1));
        w.trigger_targets(Hit, doomed);
        assert_eq!((w.observer_count(), w.observers.climbers()), (0, 0));
    }

    // ── against a model ──────────────────────────────────────────────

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

        fn chance(&mut self, percent: u32) -> bool {
            self.below(100) < percent
        }
    }

    /// Random graphs of `Follows`: what an event that goes up or down, by
    /// itself or when asked, delivers at, compared with a walk written again
    /// from the rules.
    #[test]
    fn random_graphs_deliver_in_the_order_the_model_says() {
        for seed in 0..60u64 {
            let mut rng = Lcg(seed * 7919 + 1);
            let n = 2 + rng.below(12) as usize;
            // The upward walks use a graph without a loop (targets have lower
            // indexes); the downward walks use arbitrary graphs.
            for cyclic in [false, true] {
                let mut w = world();
                let ents: Vec<Entity> = (0..n).map(|_| w.spawn()).collect();
                let mut target: Vec<Option<usize>> = vec![None; n];
                for i in 0..n {
                    if rng.chance(70) {
                        let t = if cyclic {
                            rng.below(n as u32) as usize
                        } else if i > 0 {
                            rng.below(i as u32) as usize
                        } else {
                            continue;
                        };
                        if t != i && w.relate::<Follows>(ents[i], ents[t]).is_ok() {
                            target[i] = Some(t);
                        }
                    }
                }
                let sources =
                    |x: usize| -> Vec<usize> { (0..n).filter(|&i| target[i] == Some(x)).collect() };
                let stop: HashSet<usize> = (0..n).filter(|_| rng.chance(25)).collect();
                let go: HashSet<usize> = (0..n).filter(|_| rng.chance(60)).collect();
                let start = rng.below(n as u32) as usize;

                // The four events, one at a time.
                for kind in 0..4 {
                    if kind < 2 && cyclic {
                        continue; // Brent's walk may deliver a loop twice; tested apart
                    }
                    let auto = kind % 2 == 0;
                    let up = kind < 2;
                    let picked: Vec<Entity> = if auto {
                        stop.iter().map(|&i| ents[i]).collect()
                    } else {
                        go.iter().map(|&i| ents[i]).collect()
                    };
                    let mut w2 = world();
                    // Rebuild the same graph in a fresh world per event, so
                    // observers of the other kinds do not hear this one.
                    let e2: Vec<Entity> = (0..n).map(|_| w2.spawn()).collect();
                    for i in 0..n {
                        if let Some(t) = target[i] {
                            w2.relate::<Follows>(e2[i], e2[t]).unwrap();
                        }
                    }
                    let picked: Vec<Entity> = picked
                        .iter()
                        .map(|p| e2[ents.iter().position(|e| e == p).unwrap()])
                        .collect();
                    if auto {
                        stop_at(&mut w2, &picked);
                    } else {
                        go_at(&mut w2, &picked);
                    }
                    match (up, auto) {
                        (true, true) => {
                            w2.add_observer(record::<UpFollows>);
                            w2.trigger_targets(UpFollows, e2[start]);
                        }
                        (true, false) => {
                            w2.add_observer(record::<UpFollowsManual>);
                            w2.trigger_targets(UpFollowsManual, e2[start]);
                        }
                        (false, true) => {
                            w2.add_observer(record::<DownFollows>);
                            w2.trigger_targets(DownFollows, e2[start]);
                        }
                        (false, false) => {
                            w2.add_observer(record::<DownFollowsManual>);
                            w2.trigger_targets(DownFollowsManual, e2[start]);
                        }
                    }
                    let heard: Vec<usize> = targets(&w2)
                        .iter()
                        .map(|t| e2.iter().position(|e| e == t).unwrap())
                        .collect();

                    // The model.
                    let moves_on = |at: usize| {
                        if auto {
                            !stop.contains(&at)
                        } else {
                            go.contains(&at)
                        }
                    };
                    let mut expected = Vec::new();
                    if up {
                        let mut at = start;
                        loop {
                            expected.push(at);
                            if !moves_on(at) {
                                break;
                            }
                            match target[at] {
                                Some(t) => at = t,
                                None => break,
                            }
                        }
                    } else {
                        let mut seen = HashSet::from([start]);
                        let mut queue = VecDeque::from([start]);
                        while let Some(at) = queue.pop_front() {
                            expected.push(at);
                            if moves_on(at) {
                                for s in sources(at) {
                                    if seen.insert(s) {
                                        queue.push_back(s);
                                    }
                                }
                            }
                        }
                    }
                    assert_eq!(
                        heard, expected,
                        "seed {seed} cyclic {cyclic} up {up} auto {auto} start {start} \
                         targets {target:?} stop {stop:?} go {go:?}"
                    );
                    assert!(originals(&w2).iter().all(|o| *o == e2[start]));
                }
            }
        }
    }

    /// Random forests of `ChildOf` and `Follows` with observers scoped to
    /// random entities that asked, or did not, to hear what happens below
    /// them: who hears an event triggered at a random entity, in what order,
    /// compared with the rules written again.
    #[test]
    fn random_observers_below_hear_what_the_model_says() {
        #[derive(Clone, Copy)]
        enum Ask {
            No,
            Hierarchy,
            Follows,
        }

        #[derive(Default)]
        struct Heard(Vec<(usize, Entity, Entity)>);

        for seed in 0..80u64 {
            let mut rng = Lcg(seed * 104729 + 3);
            let mut w = world();
            w.insert_resource(Heard::default());
            let n = 2 + rng.below(10) as usize;
            let ents: Vec<Entity> = (0..n).map(|_| w.spawn()).collect();
            let mut parent: Vec<Option<usize>> = vec![None; n];
            let mut follows: Vec<Option<usize>> = vec![None; n];
            for i in 1..n {
                if rng.chance(70) {
                    let p = rng.below(i as u32) as usize;
                    w.set_parent(ents[i], ents[p]).unwrap();
                    parent[i] = Some(p);
                }
                if rng.chance(60) {
                    let t = rng.below(i as u32) as usize;
                    w.relate::<Follows>(ents[i], ents[t]).unwrap();
                    follows[i] = Some(t);
                }
            }
            // Observers: `None` scope is global.
            let k = rng.below(8) as usize;
            let mut observers: Vec<(Option<usize>, Ask)> = Vec::new();
            for index in 0..k {
                let scope = if rng.chance(15) {
                    None
                } else {
                    Some(rng.below(n as u32) as usize)
                };
                let ask = match (scope, rng.below(3)) {
                    (None, _) | (_, 0) => Ask::No,
                    (_, 1) => Ask::Hierarchy,
                    _ => Ask::Follows,
                };
                let system = move |on: On<Hit>, mut heard: ResMut<Heard>| {
                    heard
                        .0
                        .push((index, on.target().unwrap(), on.original_target().unwrap()));
                };
                match (scope, ask) {
                    (None, _) => {
                        w.add_observer(system);
                    }
                    (Some(s), Ask::No) => {
                        w.observe(ents[s], system);
                    }
                    (Some(s), Ask::Hierarchy) => {
                        w.observe_with(ents[s], system, ObserverOptions::new().descendants());
                    }
                    (Some(s), Ask::Follows) => {
                        w.observe_with(
                            ents[s],
                            system,
                            ObserverOptions::new().descendants_via::<Follows>(),
                        );
                    }
                }
                observers.push((scope, ask));
            }
            let at = rng.below(n as u32) as usize;
            w.trigger_targets(Hit, ents[at]);
            let heard: Vec<(usize, Entity, Entity)> = w.get_resource::<Heard>().unwrap().0.clone();

            // The model.
            let mut expected: Vec<(usize, Entity, Entity)> = Vec::new();
            for (i, (scope, _)) in observers.iter().enumerate() {
                if scope.is_none() || *scope == Some(at) {
                    expected.push((i, ents[at], ents[at]));
                }
            }
            let mut routes: Vec<u8> = Vec::new();
            for (_, ask) in &observers {
                let key = match ask {
                    Ask::No => continue,
                    Ask::Hierarchy => 0,
                    Ask::Follows => 1,
                };
                if !routes.contains(&key) {
                    routes.push(key);
                }
            }
            for key in routes {
                let next = |x: usize| if key == 0 { parent[x] } else { follows[x] };
                let mut here = at;
                while let Some(up) = next(here) {
                    for (i, (scope, ask)) in observers.iter().enumerate() {
                        let asked = matches!((ask, key), (Ask::Hierarchy, 0) | (Ask::Follows, 1));
                        if asked && *scope == Some(up) {
                            expected.push((i, ents[up], ents[at]));
                        }
                    }
                    here = up;
                }
            }
            assert_eq!(
                heard,
                expected,
                "seed {seed} at {at} observers {}",
                observers.len()
            );
        }
    }
}
