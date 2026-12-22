// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs.md, section "Commands: `commands.rs` (`CommandQueue`,
// `Commands`, `EntityCommands`)", and "entity_alloc.rs" for reserved ids
// ============================================================================
//! Deferred structural changes: queue them while a query borrows the
//! [`World`], apply them afterwards.
//!
//! A query holds `&World` for as long as its iterator lives, so nothing
//! that spawns, despawns, inserts or removes can run inside that loop.
//! [`CommandQueue`] records those changes instead and
//! [`CommandQueue::apply`] runs them, in the order they were queued,
//! once the borrow has ended:
//!
//! ```
//! use mid_ecs::{CommandQueue, World};
//!
//! struct Health(i32);
//!
//! let mut world = World::new();
//! let doomed = world.spawn();
//! world.insert_static(doomed, Health(0));
//!
//! let mut queue = CommandQueue::new(&world);
//! {
//!     let mut commands = queue.commands();
//!     for (entity, health) in world.query_static::<Health>() {
//!         if health.0 <= 0 {
//!             commands.despawn(entity);
//!         }
//!     }
//! }
//! queue.apply(&mut world);
//! assert!(!world.is_alive(doomed));
//! ```
//!
//! Design decisions and their history live in `docs/mid-ecs.md`
//! ("Commands"); this comment only says what the code does.
//!
//! - **Order.** Commands run first-queued-first.
//! - **Semantics.** Each command does exactly what the `World` method it
//!   names does when called at that point, no more. A command aimed at an
//!   entity that is no longer alive does nothing, and `insert_static` of a
//!   component the entity already has is a no-op (the first value stays).
//! - **Byte inserts.** [`EntityCommands::insert_static_bytes`] is the
//!   type-erased insert (and [`EntityCommands::remove_static_by_id`] the
//!   type-erased removal) for components registered writable for the FFI.
//! - **Spawning.** [`Commands::spawn`] reserves a real [`Entity`] id at
//!   once (see `entity_alloc.rs`) and returns an [`EntityCommands`] for it,
//!   so `commands.spawn().insert_static(a).insert_static(b)` works and
//!   [`EntityCommands::id`] can hand the id on in the same system. The id
//!   is not alive until the queue is applied. [`CommandQueue::apply`]
//!   returns the spawned entities in spawn order. A queue that is cleared
//!   or dropped unapplied gives its reserved ids back.
//! - **One world.** A queue is made for one world ([`CommandQueue::new`])
//!   and panics if it is applied to another.
//! - **Generic escape hatch.** [`Commands::queue`] and
//!   [`EntityCommands::queue`] take any closure, which is how Sparse Shell
//!   components (`World::insert`) and anything else without a dedicated
//!   method are queued.
//! - **Cost.** Removals and despawns store no payload. Inserts and
//!   bundles box one closure each (the boxed value is the component), so
//!   an insert allocates.
//! - **`Send`.** Not required of the stored closures yet: `World` itself
//!   does not require `Send` of its components.

use crate::archetype::Bundle;
use crate::component::ComponentId;
use crate::entity_alloc::{RemoteAllocator, ReservedEntity};
use crate::system::IntoSystem;
use crate::world::{Entity, World};

enum Command {
    /// Spawns the reserved entity, empty.
    Spawn(ReservedEntity),
    /// Spawns the reserved entity with a bundle.
    SpawnWith(
        ReservedEntity,
        Box<dyn FnOnce(&mut World, ReservedEntity) -> Entity + Send>,
    ),
    Despawn(Entity),
    /// Runs against one entity (inserts, custom per-entity commands).
    OnEntity(Entity, Box<dyn FnOnce(&mut World, Entity) + Send>),
    /// A removal: a monomorphised function pointer, so no allocation.
    Remove(Entity, fn(&mut World, Entity)),
    OnWorld(Box<dyn FnOnce(&mut World) + Send>),
    /// [`World::set_parent`] between two entities.
    Link {
        child: Entity,
        parent: Entity,
    },
}

/// An ordered buffer of deferred [`World`] changes. See the module docs.
pub struct CommandQueue {
    commands: Vec<Command>,
    /// Spawns queued since the last apply or clear.
    spawns: usize,
    /// Where this queue's reserved entity ids come from: the world it was
    /// made for.
    source: RemoteAllocator,
}

impl CommandQueue {
    /// An empty queue for `world`. It reserves entity ids from that world
    /// and can only be applied to it.
    pub fn new(world: &World) -> Self {
        Self::from_source(world.remote_allocator())
    }

    /// An empty queue for `world` with room for `capacity` commands before
    /// it grows.
    pub fn with_capacity(world: &World, capacity: usize) -> Self {
        let mut queue = Self::new(world);
        queue.commands.reserve(capacity);
        queue
    }

    /// Whether this queue was made for `world`, which is the only world
    /// [`Self::apply`] accepts.
    #[inline]
    pub fn is_for(&self, world: &World) -> bool {
        world.is_entity_source(&self.source)
    }

    pub(crate) fn from_source(source: RemoteAllocator) -> Self {
        Self {
            commands: Vec::new(),
            spawns: 0,
            source,
        }
    }

    /// Number of commands waiting to be applied.
    #[inline]
    pub fn len(&self) -> usize {
        self.commands.len()
    }

    /// Whether no commands are waiting.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// Number of spawn commands waiting, which is exactly how many
    /// entities the next [`CommandQueue::apply`] will return.
    #[inline]
    pub fn spawn_count(&self) -> usize {
        self.spawns
    }

    /// Drops every waiting command without running it. The entity ids the
    /// queued spawns reserved go back to the world's allocator.
    pub fn clear(&mut self) {
        self.commands.clear();
        self.spawns = 0;
    }

    /// The recording interface onto this queue.
    #[inline]
    pub fn commands(&mut self) -> Commands<'_> {
        Commands { queue: self }
    }

    /// Runs every waiting command against `world`, first-queued first,
    /// and leaves the queue empty (capacity kept) and reusable.
    ///
    /// Returns the entities spawned by this call, in the order their
    /// spawn commands ran. The vector allocates only if something was
    /// spawned.
    ///
    /// If a command panics, the commands after it are dropped unrun (their
    /// reserved ids go back to the allocator), the queue is left empty and
    /// reusable, and the panic propagates.
    ///
    /// # Panics
    /// If the queue was made for a different world.
    pub fn apply(&mut self, world: &mut World) -> Vec<Entity> {
        assert!(
            self.is_for(world),
            "a CommandQueue was applied to a different World than the one it was made for"
        );
        let mut spawned = Vec::with_capacity(self.spawns);
        self.spawns = 0;
        for command in self.commands.drain(..) {
            match command {
                Command::Spawn(reservation) => spawned.push(world.spawn_reserved(reservation)),
                Command::SpawnWith(reservation, spawn) => spawned.push(spawn(world, reservation)),
                Command::Despawn(entity) => {
                    world.despawn(entity);
                }
                Command::OnEntity(entity, run) => run(world, entity),
                Command::Remove(entity, run) => run(world, entity),
                Command::OnWorld(run) => run(world),
                Command::Link { child, parent } => {
                    let _ = world.set_parent(child, parent);
                }
            }
        }
        spawned
    }

    fn push(&mut self, command: Command) {
        self.commands.push(command);
    }

    /// Reserves an id and queues the spawn of it.
    fn push_spawn(&mut self) -> Entity {
        let reservation = self.source.reserve();
        let entity = reservation.entity();
        self.spawns += 1;
        self.commands.push(Command::Spawn(reservation));
        entity
    }

    /// Reserves an id and queues the spawn of it with `spawn`.
    fn push_spawn_with(
        &mut self,
        spawn: Box<dyn FnOnce(&mut World, ReservedEntity) -> Entity + Send>,
    ) -> Entity {
        let reservation = self.source.reserve();
        let entity = reservation.entity();
        self.spawns += 1;
        self.commands.push(Command::SpawnWith(reservation, spawn));
        entity
    }
}

impl std::fmt::Debug for CommandQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommandQueue")
            .field("len", &self.commands.len())
            .finish()
    }
}

/// Records [`World`] changes onto a [`CommandQueue`]. Get one from
/// [`CommandQueue::commands`].
pub struct Commands<'q> {
    queue: &'q mut CommandQueue,
}

impl Commands<'_> {
    /// Queues a spawn. The id is reserved now, so [`EntityCommands::id`] can
    /// be used at once, but the entity is not alive until the queue is
    /// applied. The returned [`EntityCommands`] targets it.
    pub fn spawn(&mut self) -> EntityCommands<'_> {
        let target = self.queue.push_spawn();
        EntityCommands {
            queue: &mut *self.queue,
            target,
        }
    }

    /// Queues a spawn that attaches `bundle` in the same step
    /// ([`World::spawn_bundle`]).
    #[allow(private_bounds)]
    pub fn spawn_bundle<B: Bundle + Send>(&mut self, bundle: B) -> EntityCommands<'_> {
        let target = self
            .queue
            .push_spawn_with(Box::new(move |world, reservation| {
                world.spawn_bundle_reserved(reservation, bundle)
            }));
        EntityCommands {
            queue: &mut *self.queue,
            target,
        }
    }

    /// Targets an entity that already exists.
    pub fn entity(&mut self, entity: Entity) -> EntityCommands<'_> {
        EntityCommands {
            queue: &mut *self.queue,
            target: entity,
        }
    }

    /// Queues [`World::despawn`].
    pub fn despawn(&mut self, entity: Entity) {
        self.queue.push(Command::Despawn(entity));
    }

    /// Queues [`World::insert_resource`].
    pub fn insert_resource<T: Send + 'static>(&mut self, value: T) {
        self.queue.push(Command::OnWorld(Box::new(move |world| {
            world.insert_resource(value);
        })));
    }

    /// Queues [`World::remove_resource`].
    pub fn remove_resource<T: 'static>(&mut self) {
        self.queue.push(Command::OnWorld(Box::new(|world| {
            world.remove_resource::<T>();
        })));
    }

    /// Queues a message to be written when the commands are applied
    /// ([`World::write_message`]).
    pub fn write_message<M: Send + Sync + 'static>(&mut self, message: M) {
        self.queue(move |world| world.write_message(message));
    }

    /// Queues [`World::trigger`].
    pub fn trigger<E: crate::observer::Event>(&mut self, event: E) {
        self.queue(move |world| world.trigger(event));
    }

    /// Queues [`World::trigger_targets`].
    pub fn trigger_targets<E: crate::observer::Event>(&mut self, event: E, target: Entity) {
        self.queue(move |world| world.trigger_targets(event, target));
    }

    /// Queues [`World::add_observer`].
    pub fn add_observer<M: 'static, S: IntoSystem<M> + Send + 'static>(&mut self, system: S) {
        self.queue(move |world| {
            world.add_observer(system);
        });
    }

    /// Queues [`World::add_observer_with`]. A `yield_existing` replay runs
    /// when the commands are applied, after the observer that queued them (if
    /// it was one) has finished.
    pub fn add_observer_with<M: 'static, S: IntoSystem<M> + Send + 'static>(
        &mut self,
        system: S,
        options: crate::observer::ObserverOptions,
    ) {
        self.queue(move |world| {
            world.add_observer_with(system, options);
        });
    }

    /// Queues any closure over the whole world. The way to queue Sparse
    /// Shell inserts (`World::insert`) or anything else without a
    /// dedicated method.
    pub fn queue(&mut self, command: impl FnOnce(&mut World) + Send + 'static) {
        self.queue.push(Command::OnWorld(Box::new(command)));
    }
}

/// Records changes to one entity: either one that exists
/// ([`Commands::entity`]) or one a queued spawn has reserved
/// ([`Commands::spawn`]). Methods chain.
pub struct EntityCommands<'q> {
    queue: &'q mut CommandQueue,
    target: Entity,
}

impl EntityCommands<'_> {
    /// The entity these commands target. For a queued spawn it is not alive
    /// until the queue is applied.
    #[inline]
    pub fn id(&self) -> Entity {
        self.target
    }

    /// Queues [`World::insert_static`].
    pub fn insert_static<T: Send + 'static>(&mut self, component: T) -> &mut Self {
        self.queue.push(Command::OnEntity(
            self.target,
            Box::new(move |world, entity| {
                world.insert_static(entity, component);
            }),
        ));
        self
    }

    /// Queues [`World::insert_static_bytes`]: attaches the
    /// `component_id` component, built from a *copy* of `bytes` taken now,
    /// for a component registered writable
    /// ([`World::register_ffi_static_component_writable`]). Nothing is
    /// checked until the command runs, because a queue has no world: if it
    /// then fails (the entity has been despawned, already has the
    /// component, or the id is unknown to the world it runs against) it
    /// does nothing, like every other command. A caller that wants those
    /// errors up front checks them against a world first
    /// ([`World::static_component_write_size`]).
    pub fn insert_static_bytes(&mut self, component_id: ComponentId, bytes: &[u8]) -> &mut Self {
        let bytes = bytes.to_vec();
        self.queue.push(Command::OnEntity(
            self.target,
            Box::new(move |world, entity| {
                let _ = world.insert_static_bytes(entity, component_id, &bytes);
            }),
        ));
        self
    }

    /// Queues [`World::remove_static_by_id`]: detaches the `component_id`
    /// component for a component registered writable
    /// ([`World::register_ffi_static_component_writable`]). Like
    /// [`Self::insert_static_bytes`], nothing is checked until the command
    /// runs: if it then fails (the entity has been despawned, no longer
    /// has the component, or the id is unknown to the world it runs
    /// against) it does nothing.
    pub fn remove_static_by_id(&mut self, component_id: ComponentId) -> &mut Self {
        self.queue.push(Command::OnEntity(
            self.target,
            Box::new(move |world, entity| {
                let _ = world.remove_static_by_id(entity, component_id);
            }),
        ));
        self
    }

    /// Queues [`World::insert_static_bytes_many`]: attaches several
    /// components, each built from a *copy* of its bytes taken now, in one
    /// structural change. All or nothing when it runs; if it then fails
    /// (the entity is gone, has any of the components already, or the world
    /// it runs against does not know one) it does nothing, like every other
    /// command. A caller that wants those errors up front checks them
    /// against a world first ([`World::check_static_component_list`]).
    pub fn insert_static_bytes_many(&mut self, entries: &[(ComponentId, &[u8])]) -> &mut Self {
        let entries: Vec<(ComponentId, Vec<u8>)> = entries
            .iter()
            .map(|(id, bytes)| (*id, bytes.to_vec()))
            .collect();
        self.queue.push(Command::OnEntity(
            self.target,
            Box::new(move |world, entity| {
                let borrowed: Vec<(ComponentId, &[u8])> = entries
                    .iter()
                    .map(|(id, bytes)| (*id, bytes.as_slice()))
                    .collect();
                let _ = world.insert_static_bytes_many(entity, &borrowed);
            }),
        ));
        self
    }

    /// Queues [`World::remove_static_by_ids`]: detaches several components
    /// in one structural change. All or nothing when it runs; a no-op if
    /// the entity is gone, lacks any of them, or the world does not know
    /// one.
    pub fn remove_static_by_ids(&mut self, component_ids: &[ComponentId]) -> &mut Self {
        let component_ids = component_ids.to_vec();
        self.queue.push(Command::OnEntity(
            self.target,
            Box::new(move |world, entity| {
                let _ = world.remove_static_by_ids(entity, &component_ids);
            }),
        ));
        self
    }

    /// Queues [`World::remove_static`].
    pub fn remove_static<T: 'static>(&mut self) -> &mut Self {
        self.queue
            .push(Command::Remove(self.target, |world, entity| {
                world.remove_static::<T>(entity);
            }));
        self
    }

    /// Queues [`World::insert_bundle`].
    #[allow(private_bounds)]
    pub fn insert_bundle<B: Bundle + Send>(&mut self, bundle: B) -> &mut Self {
        self.queue.push(Command::OnEntity(
            self.target,
            Box::new(move |world, entity| {
                world.insert_bundle(entity, bundle);
            }),
        ));
        self
    }

    /// Queues [`World::remove_bundle`].
    #[allow(private_bounds)]
    pub fn remove_bundle<B: Bundle>(&mut self) -> &mut Self {
        self.queue
            .push(Command::Remove(self.target, |world, entity| {
                world.remove_bundle::<B>(entity);
            }));
        self
    }

    /// Queues any closure over the world and this entity. The way to
    /// queue Sparse Shell inserts and removals for it.
    pub fn queue(
        &mut self,
        command: impl FnOnce(&mut World, Entity) + Send + 'static,
    ) -> &mut Self {
        self.queue
            .push(Command::OnEntity(self.target, Box::new(command)));
        self
    }

    /// Queues [`World::observe`] for this entity: an observer that runs
    /// for events triggered at it.
    pub fn observe<M: 'static, S: IntoSystem<M> + Send + 'static>(
        &mut self,
        system: S,
    ) -> &mut Self {
        self.queue(move |world, entity| {
            world.observe(entity, system);
        })
    }

    /// Queues [`World::observe_with`] for this entity.
    pub fn observe_with<M: 'static, S: IntoSystem<M> + Send + 'static>(
        &mut self,
        system: S,
        options: crate::observer::ObserverOptions,
    ) -> &mut Self {
        self.queue(move |world, entity| {
            world.observe_with(entity, system, options);
        })
    }

    /// Queues [`World::trigger_targets`] at this entity.
    pub fn trigger<E: crate::observer::Event>(&mut self, event: E) -> &mut Self {
        self.queue(move |world, entity| world.trigger_targets(event, entity))
    }

    /// Queues [`World::set_parent`] with this entity as the child. Refused
    /// links (a dead entity, a cycle) do nothing, like every other command.
    pub fn set_parent(&mut self, parent: Entity) -> &mut Self {
        self.queue(move |world, child| {
            let _ = world.set_parent(child, parent);
        })
    }

    /// Queues [`World::add_child`] with this entity as the parent.
    pub fn add_child(&mut self, child: Entity) -> &mut Self {
        self.queue(move |world, parent| {
            let _ = world.set_parent(child, parent);
        })
    }

    /// Queues [`World::add_children`] with this entity as the parent: all
    /// or none.
    pub fn add_children(&mut self, children: &[Entity]) -> &mut Self {
        let children = children.to_vec();
        self.queue(move |world, parent| {
            let _ = world.add_children(parent, &children);
        })
    }

    /// Queues [`World::relate`] with this entity as the source: it will point
    /// at `target` through `R`. Refused links (a dead entity, a loop in an
    /// acyclic relationship) do nothing, like every other command. `target` may
    /// be a queued spawn's real id (`commands.spawn().id()`).
    pub fn relate<R: crate::relationship::Relationship>(&mut self, target: Entity) -> &mut Self {
        self.queue(move |world, source| {
            let _ = world.relate::<R>(source, target);
        })
    }

    /// Queues [`World::unrelate`]: removes this entity's `R`.
    pub fn unrelate<R: crate::relationship::Relationship>(&mut self) -> &mut Self {
        self.queue(|world, source| {
            world.unrelate::<R>(source);
        })
    }

    /// Queues [`World::remove_parent`].
    pub fn remove_parent(&mut self) -> &mut Self {
        self.queue(|world, child| {
            world.remove_parent(child);
        })
    }

    /// Queues [`World::clear_children`]: detaches every child.
    pub fn clear_children(&mut self) -> &mut Self {
        self.queue(|world, parent| {
            world.clear_children(parent);
        })
    }

    /// Queues [`World::despawn_children`]: despawns everything below this
    /// entity, keeping it.
    pub fn despawn_children(&mut self) -> &mut Self {
        self.queue(|world, parent| {
            world.despawn_children(parent);
        })
    }

    /// Spawns children of this entity: each entity `f` spawns through the
    /// [`ChildSpawner`] becomes a child, in the order spawned. Works on an
    /// entity that is itself a queued spawn.
    ///
    /// ```
    /// use mid_ecs::{CommandQueue, World};
    ///
    /// let mut world = World::new();
    /// let mut queue = CommandQueue::new(&world);
    /// queue.commands().spawn().with_children(|kids| {
    ///     kids.spawn();
    ///     kids.spawn();
    /// });
    /// let spawned = queue.apply(&mut world);
    /// // spawned: the parent, then its two children.
    /// assert_eq!(world.children(spawned[0]), &spawned[1..]);
    /// ```
    pub fn with_children(&mut self, f: impl FnOnce(&mut ChildSpawner<'_>)) -> &mut Self {
        let mut spawner = ChildSpawner {
            queue: &mut *self.queue,
            parent: self.target,
        };
        f(&mut spawner);
        self
    }

    /// Queues [`World::despawn`] for this entity.
    pub fn despawn(self) {
        self.queue.push(Command::Despawn(self.target));
    }
}

/// Spawns the children of one entity. See [`EntityCommands::with_children`].
pub struct ChildSpawner<'q> {
    queue: &'q mut CommandQueue,
    parent: Entity,
}

impl ChildSpawner<'_> {
    /// Queues a spawn whose entity becomes the next child. The returned
    /// [`EntityCommands`] targets it, so components can be chained on.
    pub fn spawn(&mut self) -> EntityCommands<'_> {
        let child = self.queue.push_spawn();
        self.queue.push(Command::Link {
            child,
            parent: self.parent,
        });
        EntityCommands {
            queue: &mut *self.queue,
            target: child,
        }
    }

    /// [`Self::spawn`] with `bundle` attached in the same step
    /// ([`World::spawn_bundle`]).
    #[allow(private_bounds)]
    pub fn spawn_bundle<B: Bundle + Send>(&mut self, bundle: B) -> EntityCommands<'_> {
        let child = self
            .queue
            .push_spawn_with(Box::new(move |world, reservation| {
                world.spawn_bundle_reserved(reservation, bundle)
            }));
        self.queue.push(Command::Link {
            child,
            parent: self.parent,
        });
        EntityCommands {
            queue: &mut *self.queue,
            target: child,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Pos(f32);
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Vel(f32);
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Health(i32);
    #[derive(Debug, PartialEq)]
    struct Score(u32);
    #[derive(Debug, PartialEq)]
    struct Tag(&'static str);

    #[test]
    fn new_queue_is_empty() {
        let world = World::new();
        let q = CommandQueue::new(&world);
        assert!(q.is_empty());
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn spawn_count_matches_what_apply_returns() {
        let mut world = World::new();
        let mut q = CommandQueue::new(&world);
        assert_eq!(q.spawn_count(), 0);
        {
            let mut c = q.commands();
            c.spawn();
            c.spawn_bundle((Pos(1.0), Vel(1.0)));
            c.despawn(world.spawn());
            c.insert_resource(Score(1));
        }
        assert_eq!(q.len(), 4);
        assert_eq!(q.spawn_count(), 2, "only spawns count, not other commands");
        let spawned = q.apply(&mut world);
        assert_eq!(spawned.len(), 2);
        assert_eq!(q.spawn_count(), 0);
    }

    #[test]
    fn spawn_count_resets_on_clear() {
        let world = World::new();
        let mut q = CommandQueue::new(&world);
        q.commands().spawn();
        q.clear();
        assert_eq!(q.spawn_count(), 0);
    }

    #[test]
    fn nothing_happens_until_apply() {
        let mut world = World::new();
        let mut q = CommandQueue::new(&world);
        q.commands().spawn().insert_static(Pos(1.0));
        assert_eq!(world.entity_count(), 0);
        assert_eq!(q.len(), 2);
        q.apply(&mut world);
        assert_eq!(world.entity_count(), 1);
    }

    #[test]
    fn spawn_returns_the_real_entities_in_order() {
        let mut world = World::new();
        let mut q = CommandQueue::new(&world);
        {
            let mut c = q.commands();
            c.spawn().insert_static(Pos(1.0));
            c.spawn().insert_static(Pos(2.0));
            c.spawn().insert_static(Pos(3.0));
        }
        let spawned = q.apply(&mut world);
        assert_eq!(spawned.len(), 3);
        assert_eq!(world.get_static::<Pos>(spawned[0]), Some(&Pos(1.0)));
        assert_eq!(world.get_static::<Pos>(spawned[1]), Some(&Pos(2.0)));
        assert_eq!(world.get_static::<Pos>(spawned[2]), Some(&Pos(3.0)));
    }

    #[test]
    fn apply_with_no_spawns_returns_an_empty_vec() {
        let mut world = World::new();
        let mut q = CommandQueue::new(&world);
        q.commands().insert_resource(Score(1));
        assert!(q.apply(&mut world).is_empty());
    }

    #[test]
    fn chained_inserts_reach_the_spawned_entity() {
        let mut world = World::new();
        let mut q = CommandQueue::new(&world);
        q.commands()
            .spawn()
            .insert_static(Pos(1.0))
            .insert_static(Vel(2.0))
            .insert_static(Health(3));
        let e = q.apply(&mut world)[0];
        assert_eq!(world.get_static::<Pos>(e), Some(&Pos(1.0)));
        assert_eq!(world.get_static::<Vel>(e), Some(&Vel(2.0)));
        assert_eq!(world.get_static::<Health>(e), Some(&Health(3)));
    }

    #[test]
    fn interleaved_spawns_each_get_their_own_inserts() {
        let mut world = World::new();
        let mut q = CommandQueue::new(&world);
        {
            let mut c = q.commands();
            let mut a = c.spawn();
            a.insert_static(Health(1));
            drop(a);
            let mut b = c.spawn();
            b.insert_static(Health(2));
            drop(b);
        }
        let s = q.apply(&mut world);
        assert_eq!(world.get_static::<Health>(s[0]), Some(&Health(1)));
        assert_eq!(world.get_static::<Health>(s[1]), Some(&Health(2)));
    }

    #[test]
    fn spawn_bundle_attaches_every_component() {
        let mut world = World::new();
        let mut q = CommandQueue::new(&world);
        q.commands().spawn_bundle((Pos(1.0), Vel(2.0)));
        let e = q.apply(&mut world)[0];
        assert_eq!(world.get_static::<Pos>(e), Some(&Pos(1.0)));
        assert_eq!(world.get_static::<Vel>(e), Some(&Vel(2.0)));
    }

    #[test]
    fn spawn_bundle_target_accepts_further_commands() {
        let mut world = World::new();
        let mut q = CommandQueue::new(&world);
        q.commands()
            .spawn_bundle((Pos(1.0), Vel(2.0)))
            .insert_static(Health(9));
        let e = q.apply(&mut world)[0];
        assert_eq!(world.get_static::<Health>(e), Some(&Health(9)));
        assert_eq!(world.get_static::<Pos>(e), Some(&Pos(1.0)));
    }

    #[test]
    fn insert_and_remove_on_an_existing_entity() {
        let mut world = World::new();
        let e = world.spawn();
        world.insert_static(e, Pos(1.0));
        let mut q = CommandQueue::new(&world);
        {
            let mut c = q.commands();
            c.entity(e).insert_static(Vel(5.0)).remove_static::<Pos>();
        }
        q.apply(&mut world);
        assert!(!world.has_static::<Pos>(e));
        assert_eq!(world.get_static::<Vel>(e), Some(&Vel(5.0)));
    }

    #[test]
    fn bundle_insert_and_remove_on_an_existing_entity() {
        let mut world = World::new();
        let e = world.spawn();
        let mut q = CommandQueue::new(&world);
        q.commands().entity(e).insert_bundle((Pos(1.0), Vel(2.0)));
        q.apply(&mut world);
        assert!(world.has_static::<Pos>(e) && world.has_static::<Vel>(e));
        q.commands().entity(e).remove_bundle::<(Pos, Vel)>();
        q.apply(&mut world);
        assert!(!world.has_static::<Pos>(e) && !world.has_static::<Vel>(e));
    }

    #[test]
    fn despawn_an_existing_entity() {
        let mut world = World::new();
        let e = world.spawn();
        let mut q = CommandQueue::new(&world);
        q.commands().despawn(e);
        assert!(world.is_alive(e));
        q.apply(&mut world);
        assert!(!world.is_alive(e));
    }

    #[test]
    fn entity_commands_despawn_works_on_existing_and_spawned_targets() {
        let mut world = World::new();
        let e = world.spawn();
        let mut q = CommandQueue::new(&world);
        {
            let mut c = q.commands();
            c.entity(e).despawn();
            c.spawn().despawn();
        }
        let spawned = q.apply(&mut world);
        assert!(!world.is_alive(e));
        assert!(!world.is_alive(spawned[0]));
        assert_eq!(world.entity_count(), 0);
    }

    #[test]
    fn commands_run_first_queued_first() {
        let mut world = World::new();
        let e = world.spawn();
        let mut q = CommandQueue::new(&world);
        // Insert then remove: gone.
        q.commands()
            .entity(e)
            .insert_static(Pos(1.0))
            .remove_static::<Pos>();
        q.apply(&mut world);
        assert!(!world.has_static::<Pos>(e));
        // Remove then insert: present.
        q.commands()
            .entity(e)
            .remove_static::<Pos>()
            .insert_static(Pos(2.0));
        q.apply(&mut world);
        assert_eq!(world.get_static::<Pos>(e), Some(&Pos(2.0)));
    }

    #[test]
    fn inserting_a_component_the_entity_already_has_keeps_the_first_value() {
        // Each command has exactly the semantics of the World method it
        // queues, and World::insert_static is a no-op on a component the
        // entity already carries.
        let mut world = World::new();
        let e = world.spawn();
        let mut q = CommandQueue::new(&world);
        q.commands()
            .entity(e)
            .insert_static(Health(1))
            .insert_static(Health(2));
        q.apply(&mut world);
        assert_eq!(world.get_static::<Health>(e), Some(&Health(1)));
    }

    #[test]
    fn commands_on_a_dead_entity_do_nothing() {
        let mut world = World::new();
        let e = world.spawn();
        world.despawn(e);
        let mut q = CommandQueue::new(&world);
        {
            let mut c = q.commands();
            c.entity(e)
                .insert_static(Pos(1.0))
                .insert_bundle((Vel(1.0), Health(1)))
                .remove_static::<Pos>();
            c.despawn(e);
        }
        q.apply(&mut world);
        assert_eq!(world.entity_count(), 0);
    }

    #[test]
    fn a_command_after_an_earlier_despawn_does_nothing() {
        let mut world = World::new();
        let e = world.spawn();
        let mut q = CommandQueue::new(&world);
        {
            let mut c = q.commands();
            c.despawn(e);
            c.entity(e).insert_static(Pos(1.0));
        }
        q.apply(&mut world);
        assert!(!world.is_alive(e));
        // The recycled slot must not have picked up the dead entity's insert.
        let fresh = world.spawn();
        assert!(!world.has_static::<Pos>(fresh));
    }

    #[test]
    fn despawn_while_iterating_a_query() {
        let mut world = World::new();
        let mut alive = Vec::new();
        for hp in [5, 0, 3, -1, 8, 0] {
            let e = world.spawn();
            world.insert_static(e, Health(hp));
            if hp > 0 {
                alive.push(e);
            }
        }
        let mut q = CommandQueue::new(&world);
        {
            let mut c = q.commands();
            for (e, h) in world.query_static::<Health>() {
                if h.0 <= 0 {
                    c.despawn(e);
                }
            }
        }
        assert_eq!(world.entity_count(), 6);
        q.apply(&mut world);
        assert_eq!(world.entity_count(), 3);
        for e in alive {
            assert!(world.is_alive(e));
        }
    }

    #[test]
    fn spawn_while_iterating_a_query() {
        let mut world = World::new();
        for i in 0..4 {
            let e = world.spawn();
            world.insert_static(e, Pos(i as f32));
        }
        let mut q = CommandQueue::new(&world);
        {
            let mut c = q.commands();
            for (_, p) in world.query_static::<Pos>() {
                c.spawn().insert_static(Vel(p.0 * 10.0));
            }
        }
        q.apply(&mut world);
        let mut vels: Vec<f32> = world.query_static::<Vel>().map(|(_, v)| v.0).collect();
        vels.sort_by(f32::total_cmp);
        assert_eq!(vels, vec![0.0, 10.0, 20.0, 30.0]);
    }

    #[test]
    fn apply_leaves_the_queue_empty_and_reusable() {
        let mut world = World::new();
        let mut q = CommandQueue::with_capacity(&world, 16);
        q.commands().spawn().insert_static(Health(1));
        q.apply(&mut world);
        assert!(q.is_empty());
        q.commands().spawn().insert_static(Health(2));
        let second = q.apply(&mut world);
        assert_eq!(second.len(), 1);
        assert_eq!(world.get_static::<Health>(second[0]), Some(&Health(2)));
        assert_eq!(world.entity_count(), 2);
    }

    #[test]
    fn slot_numbering_restarts_after_apply() {
        let mut world = World::new();
        let mut q = CommandQueue::new(&world);
        q.commands().spawn();
        q.commands().spawn();
        let first = q.apply(&mut world);
        // A fresh spawn after apply is slot 0 again; its insert must land
        // on the new entity, not on either entity from the first apply.
        q.commands().spawn().insert_static(Health(7));
        let second = q.apply(&mut world);
        assert_eq!(world.get_static::<Health>(second[0]), Some(&Health(7)));
        assert!(!world.has_static::<Health>(first[0]));
        assert!(!world.has_static::<Health>(first[1]));
    }

    #[test]
    fn clear_drops_pending_commands_unrun_and_restarts_slot_numbering() {
        let mut world = World::new();
        let mut q = CommandQueue::new(&world);
        q.commands().spawn().insert_static(Pos(1.0));
        q.clear();
        assert!(q.is_empty());
        // Queued straight after clear, with no apply in between: the new
        // spawn must be slot 0 again, and the cleared spawn must not run.
        q.commands().spawn().insert_static(Pos(2.0));
        let spawned = q.apply(&mut world);
        assert_eq!(spawned.len(), 1);
        assert_eq!(world.entity_count(), 1);
        assert_eq!(world.get_static::<Pos>(spawned[0]), Some(&Pos(2.0)));
    }

    #[test]
    fn dropping_a_queue_does_not_apply_it() {
        let mut world = World::new();
        {
            let mut q = CommandQueue::new(&world);
            q.commands().spawn();
        }
        assert_eq!(world.entity_count(), 0);
        world.spawn();
        assert_eq!(world.entity_count(), 1);
    }

    #[test]
    fn resource_commands() {
        let mut world = World::new();
        let mut q = CommandQueue::new(&world);
        q.commands().insert_resource(Score(10));
        q.apply(&mut world);
        assert_eq!(world.get_resource::<Score>(), Some(&Score(10)));
        q.commands().remove_resource::<Score>();
        q.apply(&mut world);
        assert_eq!(world.get_resource::<Score>(), None);
    }

    #[test]
    fn custom_world_command_sees_earlier_effects() {
        let mut world = World::new();
        let mut q = CommandQueue::new(&world);
        {
            let mut c = q.commands();
            c.insert_resource(Score(1));
            c.queue(|w| {
                let s = w.get_resource::<Score>().map_or(0, |s| s.0);
                w.insert_resource(Score(s + 100));
            });
        }
        q.apply(&mut world);
        assert_eq!(world.get_resource::<Score>(), Some(&Score(101)));
    }

    #[test]
    fn custom_entity_command_reaches_sparse_shell() {
        let mut world = World::new();
        let mut q = CommandQueue::new(&world);
        q.commands()
            .spawn()
            .queue(|w, e| {
                w.insert(e, Tag("sparse"));
            })
            .insert_static(Pos(1.0));
        let e = q.apply(&mut world)[0];
        assert_eq!(world.get::<Tag>(e), Some(&Tag("sparse")));
        assert_eq!(world.get_static::<Pos>(e), Some(&Pos(1.0)));
    }

    #[test]
    fn a_panicking_command_drops_the_rest_and_leaves_the_queue_usable() {
        let mut world = World::new();
        let mut q = CommandQueue::new(&world);
        {
            let mut c = q.commands();
            c.spawn().insert_static(Health(1));
            c.queue(|_| panic!("boom"));
            c.spawn().insert_static(Health(2));
        }
        let result = catch_unwind(AssertUnwindSafe(|| q.apply(&mut world)));
        assert!(result.is_err());
        assert!(q.is_empty());
        assert_eq!(
            world.entity_count(),
            1,
            "only the spawn before the panic ran"
        );
        // Reusable, with slot numbering reset.
        q.commands().spawn().insert_static(Health(3));
        let e = q.apply(&mut world)[0];
        assert_eq!(world.get_static::<Health>(e), Some(&Health(3)));
    }

    #[test]
    fn inserted_components_count_as_added_to_a_tracker_that_predates_apply() {
        use crate::tick::ChangeTracker;
        let mut world = World::new();
        let e = world.spawn();
        let mut tracker = ChangeTracker::new();
        tracker.update(&world);
        world.increment_change_tick();
        let mut q = CommandQueue::new(&world);
        q.commands().entity(e).insert_static(Health(1));
        q.apply(&mut world);
        let added: Vec<Entity> = world
            .query_added::<Health>(&tracker)
            .map(|(e, _)| e)
            .collect();
        assert_eq!(added, vec![e]);
        // And once the tracker catches up, it is no longer new.
        world.increment_change_tick();
        tracker.update(&world);
        assert_eq!(world.query_added::<Health>(&tracker).count(), 0);
    }

    // ── Byte inserts and queued-spawn addressing ─────────────────────

    use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

    #[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, Immutable, KnownLayout)]
    #[repr(C)]
    struct Hp(u32);

    #[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, Immutable, KnownLayout)]
    #[repr(C)]
    struct Mana(u32);

    fn byte_world() -> (World, ComponentId, ComponentId) {
        let mut world = World::new();
        let hp = world.register_ffi_static_component_writable::<Hp>("Hp");
        let mana = world.register_ffi_static_component_writable::<Mana>("Mana");
        (world, hp, mana)
    }

    #[test]
    fn a_queued_spawn_reserves_a_real_id_that_is_alive_only_after_apply() {
        let mut world = World::new();
        let mut queue = CommandQueue::new(&world);
        let (a, b) = {
            let mut commands = queue.commands();
            (
                commands.spawn().id(),
                commands.spawn_bundle((Pos(1.0),)).id(),
            )
        };
        assert_ne!(a, b);
        assert!(!world.is_alive(a) && !world.is_alive(b));
        assert_eq!(world.entity_count(), 0);
        let spawned = queue.apply(&mut world);
        assert_eq!(
            spawned,
            vec![a, b],
            "apply returns the reserved ids in spawn order"
        );
        assert!(world.is_alive(a) && world.is_alive(b));
        assert_eq!(world.get_static::<Pos>(b), Some(&Pos(1.0)));
    }

    #[test]
    fn a_reserved_id_can_be_handed_on_within_the_same_queue() {
        let mut world = World::new();
        let mut queue = CommandQueue::new(&world);
        {
            let mut commands = queue.commands();
            let parent = commands.spawn().id();
            commands.spawn().set_parent(parent);
            commands.entity(parent).insert_static(Tag("p"));
        }
        let spawned = queue.apply(&mut world);
        assert_eq!(world.children(spawned[0]), &[spawned[1]]);
        assert_eq!(world.get_static::<Tag>(spawned[0]), Some(&Tag("p")));
    }

    #[test]
    fn a_cleared_queue_gives_its_reserved_ids_back_and_the_old_ids_stay_dead() {
        let mut world = World::new();
        let mut queue = CommandQueue::new(&world);
        let stale = queue.commands().spawn().id();
        queue.clear();
        assert_eq!(queue.spawn_count(), 0);
        let reused = world.spawn();
        assert_eq!(reused.index(), stale.index(), "the slot is reused");
        assert_ne!(reused, stale);
        assert!(world.is_alive(reused));
        assert!(!world.is_alive(stale));
    }

    #[test]
    fn a_dropped_queue_gives_its_reserved_ids_back() {
        let mut world = World::new();
        let first = {
            let mut queue = CommandQueue::new(&world);
            let id = queue.commands().spawn().id();
            drop(queue);
            id
        };
        assert_eq!(world.spawn().index(), first.index());
    }

    #[test]
    #[should_panic(expected = "different World than the one it was made for")]
    fn applying_a_queue_to_another_world_panics() {
        let made_for = World::new();
        let mut other = World::new();
        let mut queue = CommandQueue::new(&made_for);
        queue.commands().spawn();
        queue.apply(&mut other);
    }

    /// A queue with no spawn in it holds no reservation to give the mistake
    /// away, so the check on `apply` is the only thing between its
    /// commands and the wrong world. Both worlds issue the same first id.
    #[test]
    fn a_queue_without_spawns_is_still_refused_by_another_world_and_runs_nothing() {
        let mut made_for = World::new();
        let mut other = World::new();
        let in_made_for = made_for.spawn();
        let in_other = other.spawn();
        assert_eq!(in_made_for, in_other, "the test needs identical ids");
        let mut queue = CommandQueue::new(&made_for);
        queue.commands().entity(in_made_for).despawn();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            queue.apply(&mut other);
        }));
        assert!(result.is_err());
        assert!(other.is_alive(in_other), "the wrong world was touched");
        assert!(queue.is_for(&made_for) && !queue.is_for(&other));
        queue.apply(&mut made_for);
        assert!(!made_for.is_alive(in_made_for));
    }

    #[test]
    fn a_failing_apply_hands_the_unrun_spawns_back() {
        let mut world = World::new();
        let mut queue = CommandQueue::new(&world);
        let later = {
            let mut commands = queue.commands();
            commands.queue(|_| panic!("boom"));
            commands.spawn().id()
        };
        let result = catch_unwind(AssertUnwindSafe(|| queue.apply(&mut world)));
        assert!(result.is_err());
        assert!(queue.is_empty());
        assert!(!world.is_alive(later));
        assert_eq!(
            world.spawn().index(),
            later.index(),
            "the unrun spawn's slot was returned"
        );
    }

    #[test]
    fn commands_on_another_thread_reserve_distinct_ids_through_the_remote_allocator() {
        let mut world = World::new();
        let remote = world.remote_allocator();
        let reservations: Vec<_> = std::thread::scope(|s| {
            (0..4)
                .map(|_| {
                    let remote = remote.clone();
                    s.spawn(move || (0..100).map(|_| remote.reserve()).collect::<Vec<_>>())
                })
                .collect::<Vec<_>>()
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        let ids: Vec<_> = reservations.iter().map(|r| r.entity()).collect();
        let mut sorted = ids.clone();
        sorted.sort_by_key(|e| e.as_ffi());
        sorted.dedup();
        assert_eq!(sorted.len(), 400);
        assert!(ids.iter().all(|&e| !world.is_alive(e)));
        for r in reservations {
            world.spawn_reserved(r);
        }
        assert_eq!(world.entity_count(), 400);
        assert!(ids.iter().all(|&e| world.is_alive(e)));
    }

    #[test]
    fn byte_inserts_on_queued_spawns_give_each_entity_its_own_components_in_order() {
        let (mut world, hp, mana) = byte_world();
        let mut queue = CommandQueue::new(&world);
        {
            let mut commands = queue.commands();
            let first = commands.spawn().id();
            let second = commands.spawn().id();
            commands
                .entity(second)
                .insert_static_bytes(hp, &20u32.to_ne_bytes());
            commands
                .entity(first)
                .insert_static_bytes(hp, &10u32.to_ne_bytes())
                .insert_static_bytes(mana, &5u32.to_ne_bytes());
        }
        assert_eq!(world.entity_count(), 0, "nothing before apply");
        let spawned = queue.apply(&mut world);
        assert_eq!(spawned.len(), 2);
        assert_eq!(world.get_static::<Hp>(spawned[0]), Some(&Hp(10)));
        assert_eq!(world.get_static::<Mana>(spawned[0]), Some(&Mana(5)));
        assert_eq!(world.get_static::<Hp>(spawned[1]), Some(&Hp(20)));
        assert_eq!(world.get_static::<Mana>(spawned[1]), None);
    }

    #[test]
    fn a_byte_insert_onto_an_existing_entity_runs_at_apply_not_before() {
        let (mut world, hp, _) = byte_world();
        let e = world.spawn();
        let mut queue = CommandQueue::new(&world);
        queue
            .commands()
            .entity(e)
            .insert_static_bytes(hp, &7u32.to_ne_bytes());
        assert_eq!(world.get_static::<Hp>(e), None);
        queue.apply(&mut world);
        assert_eq!(world.get_static::<Hp>(e), Some(&Hp(7)));
    }

    #[test]
    fn a_byte_insert_copies_its_bytes_when_queued() {
        let (mut world, hp, _) = byte_world();
        let e = world.spawn();
        let mut bytes = 5u32.to_ne_bytes();
        let mut queue = CommandQueue::new(&world);
        queue.commands().entity(e).insert_static_bytes(hp, &bytes);
        bytes = 99u32.to_ne_bytes();
        let _ = bytes;
        queue.apply(&mut world);
        assert_eq!(world.get_static::<Hp>(e), Some(&Hp(5)));
    }

    #[test]
    fn a_byte_insert_that_no_longer_applies_does_nothing_and_never_panics() {
        let (mut world, hp, _) = byte_world();
        let dead = world.spawn();
        let present = world.spawn();
        world.insert_static(present, Hp(1));
        let mut queue = CommandQueue::new(&world);
        {
            let mut commands = queue.commands();
            commands
                .entity(dead)
                .insert_static_bytes(hp, &2u32.to_ne_bytes());
            commands
                .entity(present)
                .insert_static_bytes(hp, &2u32.to_ne_bytes());
            // An id this world never issued, and a wrong length.
            commands
                .entity(present)
                .insert_static_bytes(ComponentId::from_u32(9999), &2u32.to_ne_bytes());
            commands.entity(present).insert_static_bytes(hp, &[1, 2, 3]);
        }
        world.despawn(dead);
        queue.apply(&mut world);
        assert!(!world.is_alive(dead));
        assert_eq!(world.get_static::<Hp>(present), Some(&Hp(1)));
    }

    #[test]
    fn a_queued_byte_remove_runs_at_apply_in_order_with_inserts() {
        let (mut world, hp, mana) = byte_world();
        let e = world.spawn();
        world.insert_static(e, Hp(1));
        let mut queue = CommandQueue::new(&world);
        queue
            .commands()
            .entity(e)
            .insert_static_bytes(mana, &8u32.to_ne_bytes())
            .remove_static_by_id(hp)
            // Insert then remove the same component: it ends up absent.
            .insert_static_bytes(hp, &9u32.to_ne_bytes())
            .remove_static_by_id(hp);
        assert_eq!(
            world.get_static::<Hp>(e),
            Some(&Hp(1)),
            "nothing before apply"
        );
        queue.apply(&mut world);
        assert_eq!(world.get_static::<Hp>(e), None);
        assert_eq!(world.get_static::<Mana>(e), Some(&Mana(8)));
    }

    #[test]
    fn a_queued_byte_remove_that_no_longer_applies_does_nothing_and_never_panics() {
        let (mut world, hp, mana) = byte_world();
        let dead = world.spawn();
        world.insert_static(dead, Hp(1));
        let lacks = world.spawn();
        world.insert_static(lacks, Hp(2));
        let mut queue = CommandQueue::new(&world);
        {
            let mut commands = queue.commands();
            commands.entity(dead).remove_static_by_id(hp);
            // `lacks` has Hp but not Mana; and an id this world never issued.
            commands.entity(lacks).remove_static_by_id(mana);
            commands
                .entity(lacks)
                .remove_static_by_id(ComponentId::from_u32(9999));
        }
        world.despawn(dead);
        queue.apply(&mut world);
        assert!(!world.is_alive(dead));
        assert_eq!(world.get_static::<Hp>(lacks), Some(&Hp(2)));
    }

    // ── Bundles ──────────────────────────────────────────────────────

    #[test]
    fn queued_bundles_run_in_order_onto_spawn_slots_and_existing_entities() {
        let (mut world, hp, mana) = byte_world();
        let existing = world.spawn();
        world.insert_static(existing, Hp(1));
        let mut queue = CommandQueue::new(&world);
        {
            let mut commands = queue.commands();
            let spawned = commands.spawn().id();
            commands.entity(spawned).insert_static_bytes_many(&[
                (hp, &10u32.to_ne_bytes()[..]),
                (mana, &11u32.to_ne_bytes()[..]),
            ]);
            // On the existing entity: add a Mana, then drop both.
            commands
                .entity(existing)
                .insert_static_bytes_many(&[(mana, &5u32.to_ne_bytes()[..])])
                .remove_static_by_ids(&[hp, mana]);
        }
        assert_eq!(world.entity_count(), 1, "nothing before apply");
        let spawned = queue.apply(&mut world);
        assert_eq!(world.get_static::<Hp>(spawned[0]), Some(&Hp(10)));
        assert_eq!(world.get_static::<Mana>(spawned[0]), Some(&Mana(11)));
        assert!(!world.has_static::<Hp>(existing) && !world.has_static::<Mana>(existing));
    }

    #[test]
    fn a_queued_bundle_copies_its_bytes_when_queued() {
        let (mut world, hp, mana) = byte_world();
        let e = world.spawn();
        let mut bytes = 5u32.to_ne_bytes();
        let mut queue = CommandQueue::new(&world);
        queue
            .commands()
            .entity(e)
            .insert_static_bytes_many(&[(hp, &bytes[..]), (mana, &bytes[..])]);
        bytes = 99u32.to_ne_bytes();
        let _ = bytes;
        queue.apply(&mut world);
        assert_eq!(world.get_static::<Hp>(e), Some(&Hp(5)));
        assert_eq!(world.get_static::<Mana>(e), Some(&Mana(5)));
    }

    #[test]
    fn a_queued_bundle_that_no_longer_applies_does_nothing_all_or_nothing() {
        let (mut world, hp, mana) = byte_world();
        let dead = world.spawn();
        let has_hp = world.spawn();
        world.insert_static(has_hp, Hp(1));
        let has_only_hp = world.spawn();
        world.insert_static(has_only_hp, Hp(2));
        let four = 9u32.to_ne_bytes();
        let mut queue = CommandQueue::new(&world);
        {
            let mut commands = queue.commands();
            commands
                .entity(dead)
                .insert_static_bytes_many(&[(hp, &four[..]), (mana, &four[..])]);
            // Already has Hp, so Mana must not be attached either.
            commands
                .entity(has_hp)
                .insert_static_bytes_many(&[(mana, &four[..]), (hp, &four[..])]);
            // Lacks Mana, so Hp must not be removed either.
            commands
                .entity(has_only_hp)
                .remove_static_by_ids(&[hp, mana]);
            // A repeat, an id this world never issued, and a wrong length.
            commands
                .entity(has_only_hp)
                .insert_static_bytes_many(&[(mana, &four[..]), (mana, &four[..])]);
            commands
                .entity(has_only_hp)
                .insert_static_bytes_many(&[(ComponentId::from_u32(9999), &four[..])]);
            commands
                .entity(has_only_hp)
                .insert_static_bytes_many(&[(mana, &[1u8][..])]);
        }
        world.despawn(dead);
        queue.apply(&mut world);
        assert!(!world.is_alive(dead));
        assert_eq!(world.get_static::<Hp>(has_hp), Some(&Hp(1)));
        assert!(!world.has_static::<Mana>(has_hp));
        assert_eq!(world.get_static::<Hp>(has_only_hp), Some(&Hp(2)));
        assert!(!world.has_static::<Mana>(has_only_hp));
    }
}
