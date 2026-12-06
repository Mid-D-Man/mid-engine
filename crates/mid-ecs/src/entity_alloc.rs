// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs.md, section "entity_alloc.rs"
// ============================================================================
//! Entity ids: who hands them out, and which of them are alive.
//!
//! Two things are kept apart here.
//!
//! - **The id source** ([`Shared`], behind an `Arc`): a counter of indices
//!   never used yet and a stack of freed ids ready to be reused. It is
//!   thread-safe, so an id can be reserved through a shared reference,
//!   from a system's `Commands` or from another thread that holds no
//!   reference to the world ([`RemoteAllocator`]).
//! - **The live table** ([`Entities`], owned by the `World`): for each index,
//!   the generation of the entity that is alive there, or 0 if none is.
//!   Only the world changes it, so it needs no synchronisation.
//!
//! A reserved id is not alive. It is a [`ReservedEntity`], which becomes a
//! live entity only when the world adopts it (`World::spawn_reserved`, or a
//! queued spawn being applied). A reservation that is dropped instead goes
//! back to the free stack with its generation advanced, so a copy of the
//! `Entity` taken from it can never name a later entity.
//!
//! Generations are odd, start at 1 and advance by 2 each time a slot is
//! freed, which is the sequence `GenerationalIndexAllocator` produced, so
//! the ids a world issues are the same as before this module existed.

use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use mid_collections::GenerationalIndex;

use crate::world::Entity;

/// The generation a never-used slot is issued with.
const FIRST_GENERATION: u32 = 1;

/// The id source. See the module docs.
struct Shared {
    /// The next index that has never been handed out. A `u64` so that
    /// running past `u32::MAX` under contention cannot wrap back to 0.
    fresh: AtomicU64,
    /// Freed ids, each already carrying the generation it will be reissued
    /// with. Last in, first out.
    free: Mutex<Vec<GenerationalIndex>>,
    /// The length of `free`, kept in step under its lock. A reader that sees
    /// 0 skips the lock and takes a new index; if an id was freed a moment
    /// before, it is simply used by a later take.
    free_len: AtomicUsize,
}

impl Shared {
    fn new() -> Self {
        Self::with_fresh(0)
    }

    fn with_fresh(fresh: u32) -> Self {
        Self {
            fresh: AtomicU64::new(u64::from(fresh)),
            free: Mutex::new(Vec::new()),
            free_len: AtomicUsize::new(0),
        }
    }

    fn lock_free(&self) -> std::sync::MutexGuard<'_, Vec<GenerationalIndex>> {
        // A panic while the lock is held can only be an allocation failure in
        // `Vec::push`; the stack is still a valid stack, so it stays usable.
        self.free.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Hands out an id: the most recently freed one, or a new index.
    ///
    /// # Panics
    /// If every index below `u32::MAX` has been issued and none is free.
    fn take(&self) -> Entity {
        if self.free_len.load(Ordering::Relaxed) != 0 {
            let mut free = self.lock_free();
            if let Some(id) = free.pop() {
                self.free_len.store(free.len(), Ordering::Relaxed);
                return Entity(id);
            }
        }
        let index = self.fresh.fetch_add(1, Ordering::Relaxed);
        if index >= u64::from(u32::MAX) {
            panic!("entity index space exhausted: every index below u32::MAX was issued");
        }
        Entity(id_of(index as u32, FIRST_GENERATION))
    }

    /// Takes back an id that was issued but never became alive, or whose
    /// entity has just died. The generation advances so the old `Entity`
    /// value stays dead.
    fn give_back(&self, entity: Entity) {
        let next = entity.generation().wrapping_add(2);
        let mut free = self.lock_free();
        free.push(id_of(entity.index(), next));
        self.free_len.store(free.len(), Ordering::Relaxed);
    }
}

#[inline]
fn id_of(index: u32, generation: u32) -> GenerationalIndex {
    GenerationalIndex::from_ffi((u64::from(generation) << 32) | u64::from(index))
}

/// An entity id that has been handed out but is not alive yet.
///
/// Get one from [`RemoteAllocator::reserve`] or from `Commands`. It becomes
/// alive when the world adopts it. Dropping it unused returns the id to the
/// allocator; nothing leaks.
#[must_use = "a reservation that is dropped hands its id back unused"]
pub struct ReservedEntity {
    entity: Entity,
    /// `None` once the world has taken the id.
    owner: Option<Arc<Shared>>,
}

impl ReservedEntity {
    /// The id this reservation holds. It can be stored and handed on at
    /// once, but it is not alive (`World::is_alive` is `false`) until the
    /// reservation is adopted.
    #[inline]
    pub fn entity(&self) -> Entity {
        self.entity
    }

    /// Gives up the claim and returns the id, which the caller must make
    /// alive.
    fn into_entity(mut self) -> Entity {
        self.owner = None;
        self.entity
    }
}

impl Drop for ReservedEntity {
    fn drop(&mut self) {
        if let Some(owner) = self.owner.take() {
            owner.give_back(self.entity);
        }
    }
}

impl fmt::Debug for ReservedEntity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ReservedEntity").field(&self.entity).finish()
    }
}

/// A handle that reserves entity ids without a reference to the world.
///
/// It is `Clone`, `Send` and `Sync`, so a loader thread can hold one and
/// reserve ids while the world is busy. Get it from `World::remote_allocator`.
/// The reservations it makes are adopted by the world they came from.
#[derive(Clone)]
pub struct RemoteAllocator {
    shared: Arc<Shared>,
}

impl RemoteAllocator {
    /// Reserves one id.
    ///
    /// # Panics
    /// If the index space (`u32::MAX` indices) is exhausted.
    #[inline]
    pub fn reserve(&self) -> ReservedEntity {
        reserve_from(&self.shared)
    }
}

impl fmt::Debug for RemoteAllocator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemoteAllocator").finish_non_exhaustive()
    }
}

#[inline]
fn reserve_from(shared: &Arc<Shared>) -> ReservedEntity {
    ReservedEntity {
        entity: shared.take(),
        owner: Some(Arc::clone(shared)),
    }
}

/// The world's entity bookkeeping: the id source plus the live table.
pub(crate) struct Entities {
    shared: Arc<Shared>,
    /// For each index, the generation of the entity alive there, 0 if none.
    /// Shorter than the number of indices issued: an index only gets an
    /// entry once an entity there becomes alive.
    live: Vec<u32>,
    live_count: usize,
}

impl Entities {
    pub(crate) fn new() -> Self {
        Self {
            shared: Arc::new(Shared::new()),
            live: Vec::new(),
            live_count: 0,
        }
    }

    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            shared: Arc::new(Shared::new()),
            live: Vec::with_capacity(capacity),
            live_count: 0,
        }
    }

    /// A handle that reserves ids for this world from anywhere.
    pub(crate) fn remote(&self) -> RemoteAllocator {
        RemoteAllocator {
            shared: Arc::clone(&self.shared),
        }
    }

    /// Reserves an id for this world.
    #[inline]
    pub(crate) fn reserve(&self) -> ReservedEntity {
        reserve_from(&self.shared)
    }

    /// Whether `reservation` came from this world's id source.
    #[inline]
    pub(crate) fn owns(&self, reservation: &ReservedEntity) -> bool {
        reservation
            .owner
            .as_ref()
            .is_some_and(|owner| Arc::ptr_eq(owner, &self.shared))
    }

    /// Whether `other` is this world's id source. For queues made for a
    /// world to check that they are applied to it.
    #[inline]
    pub(crate) fn is_source(&self, other: &RemoteAllocator) -> bool {
        Arc::ptr_eq(&other.shared, &self.shared)
    }

    /// A new live entity, taking the most recently freed id or a new index.
    #[inline]
    pub(crate) fn spawn(&mut self) -> Entity {
        let entity = self.shared.take();
        self.make_live(entity);
        entity
    }

    /// Makes the entity a reservation holds alive. The caller has checked
    /// [`Self::owns`].
    #[inline]
    pub(crate) fn adopt(&mut self, reservation: ReservedEntity) -> Entity {
        debug_assert!(self.owns(&reservation));
        let entity = reservation.into_entity();
        self.make_live(entity);
        entity
    }

    #[inline]
    fn make_live(&mut self, entity: Entity) {
        let index = entity.index() as usize;
        if index >= self.live.len() {
            self.live.resize(index + 1, 0);
        }
        debug_assert_eq!(self.live[index], 0, "an id was issued while still alive");
        self.live[index] = entity.generation();
        self.live_count += 1;
    }

    /// Kills `entity` and frees its id. `false` if it was not alive.
    pub(crate) fn free(&mut self, entity: Entity) -> bool {
        if !self.is_alive(entity) {
            return false;
        }
        self.live[entity.index() as usize] = 0;
        self.live_count -= 1;
        self.shared.give_back(entity);
        true
    }

    #[inline]
    pub(crate) fn is_alive(&self, entity: Entity) -> bool {
        // 0 marks a slot with nothing alive in it. No id is issued with it
        // (generations are odd), but an `Entity` built from a number can
        // carry it, and must not match such a slot.
        let generation = entity.generation();
        generation != 0 && self.live.get(entity.index() as usize) == Some(&generation)
    }

    /// How many entities are alive.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.live_count
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.live_count == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::thread;

    #[test]
    fn new_indices_count_up_from_generation_one() {
        let mut e = Entities::new();
        let a = e.spawn();
        let b = e.spawn();
        assert_eq!((a.index(), a.generation()), (0, 1));
        assert_eq!((b.index(), b.generation()), (1, 1));
        assert_eq!(e.len(), 2);
    }

    #[test]
    fn a_freed_slot_is_reused_last_in_first_out_with_the_next_odd_generation() {
        let mut e = Entities::new();
        let a = e.spawn();
        let b = e.spawn();
        assert!(e.free(a));
        assert!(e.free(b));
        let c = e.spawn();
        let d = e.spawn();
        assert_eq!((c.index(), c.generation()), (b.index(), 3));
        assert_eq!((d.index(), d.generation()), (a.index(), 3));
        assert!(!e.is_alive(a) && !e.is_alive(b));
        assert!(e.is_alive(c) && e.is_alive(d));
    }

    #[test]
    fn a_made_up_generation_0_never_matches_an_empty_slot() {
        let mut e = Entities::new();
        let freed = e.spawn();
        let kept = e.spawn();
        let reserved = e.reserve();
        let later = e.spawn();
        assert!(e.free(freed));
        // A freed slot, a reserved one that was never adopted, live ones and
        // one past the table.
        for index in [
            freed.index(),
            reserved.entity().index(),
            kept.index(),
            later.index(),
            100,
        ] {
            let made_up = Entity(id_of(index, 0));
            assert!(!e.is_alive(made_up), "{made_up}");
            assert!(!e.free(made_up), "{made_up}");
        }
        assert_eq!(e.len(), 2);
        // The free stack was not touched: the freed slot comes back once.
        let a = e.spawn();
        let b = e.spawn();
        assert_eq!((a.index(), a.generation()), (freed.index(), 3));
        assert_ne!(a.index(), b.index());
        assert_eq!(e.len(), 4);
    }

    #[test]
    fn freeing_twice_or_freeing_a_stranger_does_nothing() {
        let mut e = Entities::new();
        let a = e.spawn();
        assert!(e.free(a));
        assert!(!e.free(a));
        assert!(!e.free(Entity::from_ffi(99)));
        assert_eq!(e.len(), 0);
        // The slot went onto the free stack exactly once.
        let b = e.spawn();
        let c = e.spawn();
        assert_ne!(b.index(), c.index());
    }

    #[test]
    fn a_reserved_id_is_not_alive_until_adopted() {
        let mut e = Entities::new();
        let r = e.reserve();
        let id = r.entity();
        assert!(!e.is_alive(id));
        assert_eq!(e.len(), 0);
        assert!(e.owns(&r));
        assert_eq!(e.adopt(r), id);
        assert!(e.is_alive(id));
        assert_eq!(e.len(), 1);
    }

    #[test]
    fn reservations_and_spawns_never_hand_out_the_same_index() {
        let mut e = Entities::new();
        let r1 = e.reserve();
        let spawned = e.spawn();
        let r2 = e.reserve();
        let indices: HashSet<u32> = [r1.entity().index(), spawned.index(), r2.entity().index()]
            .into_iter()
            .collect();
        assert_eq!(indices.len(), 3);
    }

    #[test]
    fn a_dropped_reservation_returns_its_slot_and_the_old_id_stays_dead() {
        let mut e = Entities::new();
        let r = e.reserve();
        let stale = r.entity();
        drop(r);
        let next = e.spawn();
        assert_eq!(next.index(), stale.index());
        assert_eq!(next.generation(), stale.generation().wrapping_add(2));
        assert!(e.is_alive(next));
        assert!(
            !e.is_alive(stale),
            "a copy of a dropped reservation must not name the next entity"
        );
    }

    #[test]
    fn a_reservation_from_another_world_is_refused() {
        let a = Entities::new();
        let b = Entities::new();
        let r = b.reserve();
        assert!(!a.owns(&r));
        assert!(b.owns(&r));
        let remote = b.remote();
        assert!(b.is_source(&remote) && !a.is_source(&remote));
    }

    #[test]
    fn many_threads_reserve_distinct_ids_and_the_world_adopts_them_all() {
        const THREADS: usize = 8;
        const PER_THREAD: usize = 2_000;
        let mut e = Entities::new();
        let remote = e.remote();
        let batches: Vec<Vec<ReservedEntity>> = thread::scope(|s| {
            let handles: Vec<_> = (0..THREADS)
                .map(|_| {
                    let remote = remote.clone();
                    s.spawn(move || {
                        (0..PER_THREAD)
                            .map(|_| remote.reserve())
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let ids: Vec<Entity> = batches.iter().flatten().map(|r| r.entity()).collect();
        let unique: HashSet<Entity> = ids.iter().copied().collect();
        assert_eq!(unique.len(), THREADS * PER_THREAD);
        assert!(ids.iter().all(|&id| !e.is_alive(id)));
        for r in batches.into_iter().flatten() {
            e.adopt(r);
        }
        assert_eq!(e.len(), THREADS * PER_THREAD);
        assert!(ids.iter().all(|&id| e.is_alive(id)));
    }

    #[test]
    fn threads_reuse_freed_slots_instead_of_growing_the_index_space() {
        let mut e = Entities::new();
        let spawned: Vec<Entity> = (0..1_000).map(|_| e.spawn()).collect();
        for id in &spawned {
            e.free(*id);
        }
        let remote = e.remote();
        let batches: Vec<Vec<ReservedEntity>> = thread::scope(|s| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let remote = remote.clone();
                    s.spawn(move || (0..250).map(|_| remote.reserve()).collect::<Vec<_>>())
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let max_index = batches
            .iter()
            .flatten()
            .map(|r| r.entity().index())
            .max()
            .unwrap();
        assert!(
            max_index < 1_000,
            "every reservation should have reused a freed slot"
        );
        assert!(batches
            .iter()
            .flatten()
            .all(|r| r.entity().generation() == 3));
    }

    #[test]
    #[should_panic(expected = "entity index space exhausted")]
    fn running_out_of_indices_panics() {
        let shared = Shared::with_fresh(u32::MAX);
        shared.take();
    }

    #[test]
    fn u32_max_minus_one_is_the_last_index_issued() {
        let shared = Shared::with_fresh(u32::MAX - 1);
        assert_eq!(shared.take().index(), u32::MAX - 1);
    }
}
