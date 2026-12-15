// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-relationships.md
// ============================================================================
//! Relationships: one entity pointing at another through a component, with
//! the other side kept in step by component hooks.
//!
//! A [`Relationship`] is a component on the *source* entity that holds one
//! target entity ("this entity follows that one"). Its [`RelationshipTarget`]
//! is a component on the *target* entity that lists every source pointing at
//! it, in the order they were added. The relationship is the source of truth:
//! insert or remove it and the target's list follows, an empty list is
//! removed, and a dead or invalid target removes the relationship again.
//! [`ChildOf`](crate::hierarchy::ChildOf) and
//! [`Children`](crate::hierarchy::Children) are one such pair.
//!
//! A relationship is one-to-many: a source points at at most one target; a
//! target is pointed at by many sources. Both components live in the
//! Archetype Core (the hooks read nothing else), and one that is inserted
//! through the Sparse Shell is taken out again.
//!
//! Three choices are per relationship, as `const`s:
//! - [`Relationship::ACYCLIC`]: refuse a link that would make a source its own
//!   ancestor. Off by default, so a relationship that does not need it pays
//!   no walk up the chain on every link.
//! - [`Relationship::ALLOW_SELF_REFERENTIAL`]: allow a source to point at
//!   itself. Off by default; cannot be combined with `ACYCLIC`.
//! - [`RelationshipTarget::LINKED_SPAWN`]: despawning a target despawns its
//!   sources (as a parent despawns its children). Off by default: the sources
//!   then lose the relationship and stay alive.
//!
//! The hooks are not registered until [`World::enable_relationship`] is
//! called for the relationship (a world without hooks pays nothing on
//! structural changes). [`World::relate`] calls it itself;
//! [`World::enable_hierarchy`] does it for `ChildOf`.
//!
//! ```
//! use mid_ecs::{Entity, Internal, Relationship, RelationshipTarget, World};
//!
//! struct Follows(Entity);
//! struct Followers(Vec<Entity>);
//!
//! impl Relationship for Follows {
//!     type Target = Followers;
//!     fn get(&self) -> Entity { self.0 }
//!     fn from_entity(entity: Entity) -> Self { Follows(entity) }
//! }
//! impl RelationshipTarget for Followers {
//!     type Relationship = Follows;
//!     fn sources(&self) -> &[Entity] { &self.0 }
//!     fn sources_mut(&mut self, _: Internal) -> &mut Vec<Entity> { &mut self.0 }
//!     fn from_sources(sources: Vec<Entity>, _: Internal) -> Self { Followers(sources) }
//! }
//!
//! let mut world = World::new();
//! let (a, b, star) = (world.spawn(), world.spawn(), world.spawn());
//! world.relate::<Follows>(a, star).unwrap();
//! world.relate::<Follows>(b, star).unwrap();
//! assert_eq!(world.relation_sources::<Followers>(star), &[a, b]);
//!
//! // Despawning the target does not despawn the followers: they just
//! // stop following.
//! world.despawn(star);
//! assert!(world.is_alive(a) && world.relation_target::<Follows>(a).is_none());
//! ```

use std::collections::HashSet;
use std::fmt;
use std::marker::PhantomData;

use crate::hierarchy::{ChildOf, Children};
use crate::hooks::{DeferredWorld, HookContext};
use crate::world::{Entity, World};

/// A chain of relationships longer than this is treated as a loop when
/// walking up. A real one is nowhere near it; the bound only guarantees that a
/// corrupted one cannot make a walk spin forever.
pub(crate) const MAX_DEPTH: usize = 1 << 20;

/// A token that only this crate can make. The methods of
/// [`RelationshipTarget`] that take one are the hooks' own: they change a
/// target's list, which only the hooks may do, because a list that disagrees
/// with the relationships behind it is a corrupt world. Implementors write the
/// methods; they cannot call them.
///
/// ```compile_fail
/// use mid_ecs::Internal;
/// let _ = Internal(());
/// ```
pub struct Internal(());

/// A component on a *source* entity that points at one *target* entity.
/// See the [module docs](self) for the model and the three per-relationship
/// choices.
///
/// Implement it together with [`RelationshipTarget`] for the target side. The
/// component must have no way to change its entity in place that skips the
/// hooks: move a source with [`World::relate`], not by writing through
/// `get_static_mut`.
pub trait Relationship: Sized + Send + Sync + 'static {
    /// The component on the target entities that lists their sources.
    type Target: RelationshipTarget<Relationship = Self>;

    /// Refuse (and take out again) a link that would make a source its own
    /// ancestor: a loop of any length. Off by default; a relationship that
    /// needs it (a hierarchy) turns it on. Costs a walk up the chain per link.
    ///
    /// A relationship without it can form loops, and the traversals
    /// ([`World::iter_ancestors`], [`World::iter_descendants`]) then keep a
    /// visited set so they still end.
    ///
    /// Cannot be combined with [`Self::ALLOW_SELF_REFERENTIAL`]: a source that
    /// points at itself is the shortest loop ([`World::enable_relationship`]
    /// panics).
    const ACYCLIC: bool = false;

    /// Allow a source to point at itself. Off by default.
    const ALLOW_SELF_REFERENTIAL: bool = false;

    /// The target entity.
    fn get(&self) -> Entity;

    /// A relationship pointing at `entity`. Fields other than the entity
    /// take their default: [`World::relate`] moves a source by removing the
    /// old value and inserting a new one made here.
    fn from_entity(entity: Entity) -> Self;
}

/// A component on a *target* entity that lists its sources, in the order they
/// were added. See [`Relationship`].
pub trait RelationshipTarget: Sized + Send + Sync + 'static {
    /// Despawning a target despawns the sources listed in it, and theirs in
    /// turn if they are targets of a linked relationship too. Off by
    /// default: the sources then lose the relationship and stay alive.
    ///
    /// To get around it, break the relationship first, then despawn.
    const LINKED_SPAWN: bool = false;

    /// The relationship that fills this list.
    type Relationship: Relationship<Target = Self>;

    /// The sources, in the order they were added.
    fn sources(&self) -> &[Entity];

    /// The list, for the hooks to change. Takes an [`Internal`], so only this
    /// crate calls it.
    fn sources_mut(&mut self, token: Internal) -> &mut Vec<Entity>;

    /// A target with these sources, for the hooks to create when the first
    /// source arrives. Takes an [`Internal`], so only this crate calls it: a
    /// target cannot be inserted by hand.
    fn from_sources(sources: Vec<Entity>, token: Internal) -> Self;
}

/// Why a relationship change was refused. Nothing changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelationshipError {
    /// The entity is not alive.
    NotAlive(Entity),
    /// The source points at itself and the relationship does not allow that
    /// ([`Relationship::ALLOW_SELF_REFERENTIAL`]).
    SelfReferential(Entity),
    /// The target is the source or one of its descendants, so the link would
    /// make the source its own ancestor ([`Relationship::ACYCLIC`]).
    Cycle {
        /// The entity being given a target.
        source: Entity,
        /// The target that would have closed the loop.
        target: Entity,
    },
}

impl fmt::Display for RelationshipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RelationshipError::NotAlive(e) => write!(f, "{e:?} is not alive"),
            RelationshipError::SelfReferential(e) => {
                write!(f, "{e:?} cannot point at itself through this relationship")
            }
            RelationshipError::Cycle { source, target } => {
                write!(f, "pointing {source:?} at {target:?} would create a cycle")
            }
        }
    }
}

impl std::error::Error for RelationshipError {}

// ── hooks ───────────────────────────────────────────────────────────────────

// Whether walking up from `at` reaches `target` (including `at == target`).
pub(crate) fn reaches(
    mut at: Entity,
    target: Entity,
    next_up: impl Fn(Entity) -> Option<Entity>,
) -> bool {
    for _ in 0..MAX_DEPTH {
        if at == target {
            return true;
        }
        match next_up(at) {
            Some(up) => at = up,
            None => return false,
        }
    }
    true
}

fn target_of<R: Relationship>(relationship: &R) -> Entity {
    relationship.get()
}

// Appends `source` to `target`'s list, creating it if there is none. Runs as
// a hook-queued command, so it re-checks that the link it was queued for
// still stands: a later change in the same operation may have undone it.
fn link_source<R: Relationship>(world: &mut World, target: Entity, source: Entity) {
    if !world.is_alive(target)
        || !world.is_alive(source)
        || world.get_static::<R>(source).map(target_of) != Some(target)
    {
        return;
    }
    match world.get_static_mut::<R::Target>(target) {
        Some(list) => {
            let sources = list.sources_mut(Internal(()));
            debug_assert!(!sources.contains(&source), "source linked twice");
            sources.push(source);
        }
        None => {
            world.insert_static(target, R::Target::from_sources(vec![source], Internal(())));
        }
    }
}

fn relationship_on_insert<R: Relationship>(world: &mut DeferredWorld<'_>, ctx: HookContext) {
    let source = ctx.entity;
    // `ChildOf` only: the inherited disabled state follows the parent
    // (`disabled.rs`). A no-op for every other relationship.
    crate::disabled::on_relink::<R>(world, source);
    let Some(target) = world.get_static::<R>(source).map(target_of) else {
        // Inserted through the Sparse Shell, which relationships do not
        // read. Take it out again rather than leave a link nothing follows.
        if world.get::<R>(source).is_some() {
            world.commands().queue(move |w| {
                w.remove::<R>(source);
            });
        }
        return;
    };
    let valid = world.is_alive(target)
        && (R::ALLOW_SELF_REFERENTIAL || target != source)
        && !(R::ACYCLIC && reaches(target, source, |e| world.get_static::<R>(e).map(target_of)));
    if valid {
        world
            .commands()
            .queue(move |w| link_source::<R>(w, target, source));
    } else {
        world.commands().queue(move |w| {
            if w.get_static::<R>(source).map(target_of) == Some(target) {
                w.remove_static::<R>(source);
            }
        });
    }
}

fn relationship_on_discard<R: Relationship>(world: &mut DeferredWorld<'_>, ctx: HookContext) {
    let source = ctx.entity;
    // See `relationship_on_insert`: a removed or replaced parent changes
    // the inherited disabled state of `source`.
    crate::disabled::on_relink::<R>(world, source);
    let Some(target) = world.get_static::<R>(source).map(target_of) else {
        return;
    };
    let Some(list) = world.get_static_mut::<R::Target>(target) else {
        return;
    };
    let sources = list.sources_mut(Internal(()));
    // Searched from the back: removing the newest source first (the order a
    // linked despawn walks them in) is then constant time.
    if let Some(index) = sources.iter().rposition(|&e| e == source) {
        sources.remove(index);
    }
    if sources.is_empty() {
        world.commands().queue(move |w| {
            if w.get_static::<R::Target>(target)
                .is_some_and(|t| t.sources().is_empty())
            {
                w.remove_static::<R::Target>(target);
            }
        });
    }
}

fn target_on_discard<T: RelationshipTarget>(world: &mut DeferredWorld<'_>, ctx: HookContext) {
    let target = ctx.entity;
    let Some(list) = world.get_static::<T>(target) else {
        return;
    };
    if list.sources().is_empty() {
        return;
    }
    // Losing the list while the target is alive means the sources are
    // detached. A linked target that is being despawned despawns them
    // instead (`target_on_despawn`), and is gone by the time this runs. An
    // unlinked one detaches them either way: they must not keep pointing at
    // a dead entity.
    let sources = list.sources().to_vec();
    world.commands().queue(move |w| {
        if T::LINKED_SPAWN && !w.is_alive(target) {
            return;
        }
        for source in sources {
            if w.get_static::<T::Relationship>(source).map(target_of) == Some(target) {
                w.remove_static::<T::Relationship>(source);
            }
        }
    });
}

fn target_on_despawn<T: RelationshipTarget>(world: &mut DeferredWorld<'_>, ctx: HookContext) {
    let target = ctx.entity;
    let Some(list) = world.get_static::<T>(target) else {
        return;
    };
    if list.sources().is_empty() {
        return;
    }
    let sources = list.sources().to_vec();
    // One command for the whole subtree, not one per level: levels would each
    // cost a round of the hook-command loop, which is bounded.
    world.commands().queue(move |w| {
        despawn_linked::<T>(w, &sources, Some(target));
    });
}

// Despawns `roots` and everything below them through `T`, deepest and last
// first. When `expected_target` is given, a root that no longer points at it
// has been moved by something else in the meantime and is left alone, and
// the walk never goes through `expected_target` itself. Returns how many of
// the entities it walked are gone afterwards.
fn despawn_linked<T: RelationshipTarget>(
    world: &mut World,
    roots: &[Entity],
    expected_target: Option<Entity>,
) -> usize {
    // A relationship that did not opt in to the cycle check can loop, and a
    // loop must not make this walk forever.
    let mut seen = (!<T::Relationship as Relationship>::ACYCLIC).then(HashSet::new);
    if let (Some(seen), Some(target)) = (&mut seen, expected_target) {
        seen.insert(target);
    }
    let mut order = Vec::new();
    let mut stack = Vec::new();
    for &root in roots {
        if let Some(target) = expected_target {
            if world.relation_target::<T::Relationship>(root) != Some(target) {
                continue;
            }
        }
        stack.push(root);
        while let Some(entity) = stack.pop() {
            if let Some(seen) = &mut seen {
                if !seen.insert(entity) {
                    continue;
                }
            }
            order.push(entity);
            stack.extend(world.relation_sources::<T>(entity).iter().rev().copied());
        }
    }
    // Reverse pre-order: every source goes before its target, and the last
    // sibling before the first, which keeps each list removal at the end of
    // its list.
    let mut despawned = 0;
    for &entity in order.iter().rev() {
        if world.despawn(entity) {
            despawned += 1;
        }
    }
    if seen.is_none() {
        return despawned;
    }
    // In a loop that guarantee is gone: despawning one entity can take later
    // ones in `order` with it (its own linked despawn), and the call for them
    // then reports `false`. So the count is taken afterwards.
    order
        .iter()
        .filter(|&&entity| !world.is_alive(entity))
        .count()
}

// ── World API ───────────────────────────────────────────────────────────────

impl World {
    /// Registers the hooks that keep `R` and its [`RelationshipTarget`] in
    /// step. Idempotent per relationship. Takes effect for changes made after
    /// the call: an `R` inserted before it has no matching list.
    ///
    /// [`Self::relate`] calls this itself, so it only needs calling directly
    /// before inserting `R` by hand with [`World::insert_static`] (or in a
    /// bundle).
    ///
    /// Once any hook is registered, every structural change in this world
    /// checks the hook table, which a world without hooks does not. That is
    /// the cost of a relationship.
    ///
    /// # Panics
    /// If a hook of the same kind was already registered for `R` or its target
    /// (one per kind: react from an observer instead), or if `R` sets both
    /// [`Relationship::ACYCLIC`] and [`Relationship::ALLOW_SELF_REFERENTIAL`].
    pub fn enable_relationship<R: Relationship>(&mut self) {
        assert!(
            !(R::ACYCLIC && R::ALLOW_SELF_REFERENTIAL),
            "a relationship cannot be both ACYCLIC and ALLOW_SELF_REFERENTIAL: \
             pointing at itself is the shortest loop"
        );
        if self
            .relationships
            .insert(std::any::TypeId::of::<R>(), ())
            .is_some()
        {
            return;
        }
        self.toggles
            .mark_structural(std::any::TypeId::of::<R>(), std::any::type_name::<R>());
        self.toggles.mark_structural(
            std::any::TypeId::of::<R::Target>(),
            std::any::type_name::<R::Target>(),
        );
        self.register_component_hooks::<R>()
            .on_insert(relationship_on_insert::<R>)
            .on_discard(relationship_on_discard::<R>);
        let target_hooks = self.register_component_hooks::<R::Target>();
        target_hooks.on_discard(target_on_discard::<R::Target>);
        if R::Target::LINKED_SPAWN {
            target_hooks.on_despawn(target_on_despawn::<R::Target>);
        }
    }

    /// The entity `source` points at through `R`, if it has one.
    #[inline]
    pub fn relation_target<R: Relationship>(&self, source: Entity) -> Option<Entity> {
        self.get_static::<R>(source).map(target_of)
    }

    /// The sources pointing at `target` through `T`'s relationship, in the
    /// order they were added. Empty if there are none (or `target` is not
    /// alive).
    #[inline]
    pub fn relation_sources<T: RelationshipTarget>(&self, target: Entity) -> &[Entity] {
        self.get_static::<T>(target).map_or(&[], |t| t.sources())
    }

    // Everything `relate` checks, with no changes made.
    pub(crate) fn check_relation<R: Relationship>(
        &self,
        source: Entity,
        target: Entity,
    ) -> Result<(), RelationshipError> {
        if !self.is_alive(source) {
            return Err(RelationshipError::NotAlive(source));
        }
        if !self.is_alive(target) {
            return Err(RelationshipError::NotAlive(target));
        }
        if source == target {
            if !R::ALLOW_SELF_REFERENTIAL {
                return Err(RelationshipError::SelfReferential(source));
            }
        } else if R::ACYCLIC && reaches(target, source, |e| self.relation_target::<R>(e)) {
            return Err(RelationshipError::Cycle { source, target });
        }
        Ok(())
    }

    // `relate` for a relationship whose hooks the caller knows are registered.
    pub(crate) fn relate_enabled<R: Relationship>(
        &mut self,
        source: Entity,
        target: Entity,
    ) -> Result<(), RelationshipError> {
        self.check_relation::<R>(source, target)?;
        if self.relation_target::<R>(source) == Some(target) {
            return Ok(());
        }
        // The Archetype Core never overwrites, so a move is a removal (which
        // takes `source` out of the old target's list) and an insert.
        self.remove_static::<R>(source);
        self.insert_static(source, R::from_entity(target));
        Ok(())
    }

    /// Makes `source` point at `target` through `R`, last in the target's
    /// list. If `source` already points elsewhere it is moved (the old `R` is
    /// removed and a new one made with [`Relationship::from_entity`]); if it
    /// already points at `target` nothing changes and it keeps its place.
    /// Enables the relationship.
    ///
    /// # Errors
    /// [`RelationshipError`] if either entity is dead, they are the same and
    /// the relationship does not allow that, or the relationship is
    /// [`ACYCLIC`](Relationship::ACYCLIC) and `target` is `source` or a
    /// descendant of it. Nothing changes then.
    pub fn relate<R: Relationship>(
        &mut self,
        source: Entity,
        target: Entity,
    ) -> Result<(), RelationshipError> {
        self.enable_relationship::<R>();
        self.relate_enabled::<R>(source, target)
    }

    /// Removes `source`'s `R`, leaving it alive. `false` if it had none.
    pub fn unrelate<R: Relationship>(&mut self, source: Entity) -> bool {
        self.remove_static::<R>(source).is_some()
    }

    /// The entities above `entity` through `R`, nearest first: its target, that
    /// entity's target and so on. Does not include `entity`.
    ///
    /// For a relationship that is not [`ACYCLIC`](Relationship::ACYCLIC) the
    /// walk yields each entity once and stops when it would come back to one
    /// it has seen (or to `entity`).
    pub fn iter_ancestors<R: Relationship>(&self, entity: Entity) -> Ancestors<'_, R> {
        Ancestors {
            world: self,
            next: self.relation_target::<R>(entity),
            left: MAX_DEPTH,
            seen: (!R::ACYCLIC).then(|| HashSet::from([entity])),
            relationship: PhantomData,
        }
    }

    /// Everything below `entity` through `T`'s relationship, depth first, each
    /// target's sources in order. Does not include `entity`.
    ///
    /// For a relationship that is not [`ACYCLIC`](Relationship::ACYCLIC) the
    /// walk yields each entity once.
    pub fn iter_descendants<T: RelationshipTarget>(&self, entity: Entity) -> Descendants<'_, T> {
        Descendants {
            world: self,
            stack: self
                .relation_sources::<T>(entity)
                .iter()
                .rev()
                .copied()
                .collect(),
            seen: (!<T::Relationship as Relationship>::ACYCLIC).then(|| HashSet::from([entity])),
            target: PhantomData,
        }
    }

    /// The topmost entity above `entity` through `R`, or `entity` itself if
    /// it points at nothing. For a relationship that is not acyclic and has a
    /// loop, the last entity before the walk would have repeated.
    pub fn root_ancestor<R: Relationship>(&self, entity: Entity) -> Entity {
        self.iter_ancestors::<R>(entity).last().unwrap_or(entity)
    }

    /// Removes `R` from every source of `target` (through `T`), leaving them
    /// alive. Returns how many there were.
    pub fn clear_related<T: RelationshipTarget>(&mut self, target: Entity) -> usize {
        let count = self.relation_sources::<T>(target).len();
        if count > 0 {
            // Losing the list detaches what it listed (`target_on_discard`).
            self.remove_static::<T>(target);
        }
        count
    }

    /// Despawns every source of `target` (through `T`) and everything below
    /// them, keeping `target`. Returns how many entities it despawned, not
    /// counting `target`. Works whether or not the target is
    /// [`LINKED_SPAWN`](RelationshipTarget::LINKED_SPAWN).
    ///
    /// One exception: if `T` is linked and not acyclic, `target` may itself be
    /// owned by one of its sources (a loop), and despawning that source
    /// despawns `target` with it.
    pub fn despawn_related<T: RelationshipTarget>(&mut self, target: Entity) -> usize {
        let sources = self.relation_sources::<T>(target).to_vec();
        if sources.is_empty() {
            return 0;
        }
        despawn_linked::<T>(self, &sources, Some(target))
    }
}

/// The entities above one through a relationship, nearest first. See
/// [`World::iter_ancestors`] (and [`World::ancestors`] for the hierarchy).
pub struct Ancestors<'w, R: Relationship = ChildOf> {
    world: &'w World,
    next: Option<Entity>,
    left: usize,
    // Some only for a relationship that may have loops.
    seen: Option<HashSet<Entity>>,
    relationship: PhantomData<fn() -> R>,
}

impl<R: Relationship> Iterator for Ancestors<'_, R> {
    type Item = Entity;

    fn next(&mut self) -> Option<Entity> {
        let current = self.next?;
        if self.left == 0 {
            return None;
        }
        if let Some(seen) = &mut self.seen {
            if !seen.insert(current) {
                self.next = None;
                return None;
            }
        }
        self.left -= 1;
        self.next = self.world.relation_target::<R>(current);
        Some(current)
    }
}

/// The entities below one through a relationship, depth first. See
/// [`World::iter_descendants`] (and [`World::descendants`] for the
/// hierarchy).
pub struct Descendants<'w, T: RelationshipTarget = Children> {
    world: &'w World,
    stack: Vec<Entity>,
    // Some only for a relationship that may have loops.
    seen: Option<HashSet<Entity>>,
    target: PhantomData<fn() -> T>,
}

impl<T: RelationshipTarget> Iterator for Descendants<'_, T> {
    type Item = Entity;

    fn next(&mut self) -> Option<Entity> {
        loop {
            let entity = self.stack.pop()?;
            if let Some(seen) = &mut self.seen {
                if !seen.insert(entity) {
                    continue;
                }
            }
            self.stack.extend(
                self.world
                    .relation_sources::<T>(entity)
                    .iter()
                    .rev()
                    .copied(),
            );
            return Some(entity);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::CommandQueue;
    use std::collections::HashMap;

    // A pair of components per combination of the three per-relationship
    // choices, so each combination is exercised on its own type.
    macro_rules! pair {
        ($rel:ident, $tgt:ident, acyclic = $a:expr, self_ok = $s:expr, linked = $l:expr) => {
            #[derive(Debug)]
            struct $rel(Entity);
            #[derive(Debug)]
            struct $tgt(Vec<Entity>);
            impl Relationship for $rel {
                type Target = $tgt;
                const ACYCLIC: bool = $a;
                const ALLOW_SELF_REFERENTIAL: bool = $s;
                fn get(&self) -> Entity {
                    self.0
                }
                fn from_entity(entity: Entity) -> Self {
                    $rel(entity)
                }
            }
            impl RelationshipTarget for $tgt {
                const LINKED_SPAWN: bool = $l;
                type Relationship = $rel;
                fn sources(&self) -> &[Entity] {
                    &self.0
                }
                fn sources_mut(&mut self, _: Internal) -> &mut Vec<Entity> {
                    &mut self.0
                }
                fn from_sources(sources: Vec<Entity>, _: Internal) -> Self {
                    $tgt(sources)
                }
            }
        };
    }

    // The defaults: loops allowed, no self, sources outlive the target.
    pair!(
        Follows,
        Followers,
        acyclic = false,
        self_ok = false,
        linked = false
    );
    // Loops refused.
    pair!(
        Needs,
        NeededBy,
        acyclic = true,
        self_ok = false,
        linked = false
    );
    // Despawning the target despawns the sources; loops allowed.
    pair!(
        OwnedBy,
        Owns,
        acyclic = false,
        self_ok = false,
        linked = true
    );
    // Self allowed.
    pair!(
        Likes,
        LikedBy,
        acyclic = false,
        self_ok = true,
        linked = false
    );
    // Like the hierarchy: loops refused, despawn cascades.
    pair!(In, Contains, acyclic = true, self_ok = false, linked = true);
    // Both opted in: a contradiction `enable_relationship` refuses.
    pair!(
        Bad,
        BadTarget,
        acyclic = true,
        self_ok = true,
        linked = false
    );

    // A relationship with a field besides the entity.
    #[derive(Debug)]
    struct Slotted {
        target: Entity,
        slot: u32,
    }
    #[derive(Debug)]
    struct SlottedHere(Vec<Entity>);
    impl Relationship for Slotted {
        type Target = SlottedHere;
        fn get(&self) -> Entity {
            self.target
        }
        fn from_entity(entity: Entity) -> Self {
            Slotted {
                target: entity,
                slot: 0,
            }
        }
    }
    impl RelationshipTarget for SlottedHere {
        type Relationship = Slotted;
        fn sources(&self) -> &[Entity] {
            &self.0
        }
        fn sources_mut(&mut self, _: Internal) -> &mut Vec<Entity> {
            &mut self.0
        }
        fn from_sources(sources: Vec<Entity>, _: Internal) -> Self {
            SlottedHere(sources)
        }
    }

    fn spawn_n<const N: usize>(w: &mut World) -> [Entity; N] {
        std::array::from_fn(|_| w.spawn())
    }

    // Every structural claim a relationship makes, checked from the outside:
    // the two components agree, order is kept, an empty target list does not
    // exist, nothing points at a dead entity, and (for an acyclic one) no loop.
    fn assert_consistent<R: Relationship>(w: &World, entities: &[Entity]) {
        for &e in entities {
            if !w.is_alive(e) {
                assert!(
                    w.get_static::<R>(e).is_none(),
                    "{e:?} dead but has the relationship"
                );
                assert!(
                    w.get_static::<R::Target>(e).is_none(),
                    "{e:?} dead but has the target"
                );
                continue;
            }
            let sources = w.relation_sources::<R::Target>(e);
            assert_eq!(
                w.get_static::<R::Target>(e).is_some(),
                !sources.is_empty(),
                "{e:?}: the target exists exactly when it is non-empty"
            );
            let mut seen = HashSet::new();
            for &s in sources {
                assert!(w.is_alive(s), "{e:?} lists dead source {s:?}");
                assert!(seen.insert(s), "{e:?} lists {s:?} twice");
                assert_eq!(
                    w.relation_target::<R>(s),
                    Some(e),
                    "{s:?} listed under {e:?} but points elsewhere"
                );
            }
            if let Some(t) = w.relation_target::<R>(e) {
                assert!(w.is_alive(t), "{e:?} points at dead {t:?}");
                assert!(
                    w.relation_sources::<R::Target>(t).contains(&e),
                    "{e:?} not listed under {t:?}"
                );
            }
            if R::ACYCLIC {
                assert!(
                    w.iter_ancestors::<R>(e).count() < 100_000,
                    "{e:?}: ancestors never end"
                );
                assert!(
                    w.iter_ancestors::<R>(e).all(|a| a != e),
                    "{e:?} is its own ancestor"
                );
            }
        }
    }

    // ── the basic model ──────────────────────────────────────────────────

    #[test]
    fn a_relationship_and_its_target_follow_each_other() {
        let mut w = World::new();
        let [a, b, star] = spawn_n(&mut w);
        w.relate::<Follows>(a, star).unwrap();
        w.relate::<Follows>(b, star).unwrap();
        assert_eq!(w.relation_target::<Follows>(a), Some(star));
        assert_eq!(w.relation_sources::<Followers>(star), &[a, b]);
        assert!(w.relation_target::<Follows>(star).is_none());
        assert!(w.relation_sources::<Followers>(a).is_empty());
        assert_consistent::<Follows>(&w, &[a, b, star]);
    }

    #[test]
    fn relate_enables_the_hooks_itself_and_enabling_twice_is_harmless() {
        let mut w = World::new();
        let [a, star] = spawn_n(&mut w);
        w.enable_relationship::<Follows>();
        w.enable_relationship::<Follows>();
        w.relate::<Follows>(a, star).unwrap();
        w.relate::<Follows>(a, star).unwrap();
        assert_eq!(w.relation_sources::<Followers>(star), &[a]);
    }

    #[test]
    fn a_raw_insert_is_followed_only_once_the_relationship_is_enabled() {
        let mut w = World::new();
        let [a, b, star] = spawn_n(&mut w);
        assert!(w.insert_static(a, Follows(star)));
        assert!(
            w.get_static::<Followers>(star).is_none(),
            "not enabled: not followed"
        );
        w.enable_relationship::<Follows>();
        assert!(w.insert_static(b, Follows(star)));
        assert_eq!(w.relation_sources::<Followers>(star), &[b]);
    }

    #[test]
    fn moving_a_source_puts_it_last_and_drops_an_emptied_target() {
        let mut w = World::new();
        let [a, b, c, t1, t2] = spawn_n(&mut w);
        w.relate::<Follows>(a, t1).unwrap();
        w.relate::<Follows>(b, t1).unwrap();
        w.relate::<Follows>(c, t2).unwrap();
        w.relate::<Follows>(a, t2).unwrap();
        assert_eq!(w.relation_sources::<Followers>(t1), &[b]);
        assert_eq!(w.relation_sources::<Followers>(t2), &[c, a]);
        w.relate::<Follows>(b, t2).unwrap();
        assert!(
            w.get_static::<Followers>(t1).is_none(),
            "an empty list is removed"
        );
        assert_consistent::<Follows>(&w, &[a, b, c, t1, t2]);
    }

    #[test]
    fn relating_to_the_same_target_again_keeps_the_place() {
        let mut w = World::new();
        let [a, b, c, t] = spawn_n(&mut w);
        for s in [a, b, c] {
            w.relate::<Follows>(s, t).unwrap();
        }
        w.relate::<Follows>(a, t).unwrap();
        assert_eq!(w.relation_sources::<Followers>(t), &[a, b, c]);
    }

    #[test]
    fn unrelate_detaches_and_reports_whether_there_was_anything() {
        let mut w = World::new();
        let [a, t] = spawn_n(&mut w);
        assert!(!w.unrelate::<Follows>(a));
        w.relate::<Follows>(a, t).unwrap();
        assert!(w.unrelate::<Follows>(a));
        assert!(w.is_alive(a));
        assert!(w.get_static::<Followers>(t).is_none());
        assert!(!w.unrelate::<Follows>(a));
    }

    #[test]
    fn extra_fields_are_rebuilt_by_from_entity_on_a_move() {
        let mut w = World::new();
        let [a, t1, t2] = spawn_n(&mut w);
        w.relate::<Slotted>(a, t1).unwrap();
        w.get_static_mut::<Slotted>(a).unwrap().slot = 9;
        w.relate::<Slotted>(a, t1).unwrap();
        assert_eq!(
            w.get_static::<Slotted>(a).unwrap().slot,
            9,
            "same target: untouched"
        );
        w.relate::<Slotted>(a, t2).unwrap();
        let moved = w.get_static::<Slotted>(a).unwrap();
        assert_eq!(
            (moved.target, moved.slot),
            (t2, 0),
            "a move builds a new one"
        );
    }

    // ── refusals ─────────────────────────────────────────────────────────

    #[test]
    fn refused_links_change_nothing() {
        let mut w = World::new();
        let [a, t] = spawn_n(&mut w);
        let dead = w.spawn();
        w.despawn(dead);
        assert_eq!(
            w.relate::<Follows>(dead, t),
            Err(RelationshipError::NotAlive(dead))
        );
        assert_eq!(
            w.relate::<Follows>(a, dead),
            Err(RelationshipError::NotAlive(dead))
        );
        assert_eq!(
            w.relate::<Follows>(a, a),
            Err(RelationshipError::SelfReferential(a))
        );
        assert!(w.get_static::<Follows>(a).is_none());
        w.relate::<Follows>(a, t).unwrap();
        assert!(w.relate::<Follows>(a, a).is_err());
        assert_eq!(
            w.relation_target::<Follows>(a),
            Some(t),
            "a refusal leaves the old link"
        );
        assert_consistent::<Follows>(&w, &[a, t, dead]);
    }

    #[test]
    fn a_relationship_may_point_at_itself_only_if_it_says_so() {
        let mut w = World::new();
        let [a, b] = spawn_n(&mut w);
        w.relate::<Likes>(a, a).unwrap();
        w.relate::<Likes>(b, a).unwrap();
        assert_eq!(w.relation_sources::<LikedBy>(a), &[a, b]);
        assert_consistent::<Likes>(&w, &[a, b]);
        w.despawn(a);
        assert!(w.is_alive(b));
        assert!(
            w.relation_target::<Likes>(b).is_none(),
            "b stops liking a dead entity"
        );
        assert_consistent::<Likes>(&w, &[a, b]);
    }

    #[test]
    fn a_relationship_that_did_not_opt_in_may_form_loops() {
        let mut w = World::new();
        let [a, b, c] = spawn_n(&mut w);
        w.relate::<Follows>(a, b).unwrap();
        w.relate::<Follows>(b, c).unwrap();
        w.relate::<Follows>(c, a).unwrap();
        assert_eq!(w.relation_target::<Follows>(c), Some(a));
        assert_consistent::<Follows>(&w, &[a, b, c]);
        // Neither walk is allowed to spin: each entity once, never the start.
        assert_eq!(
            w.iter_ancestors::<Follows>(a).collect::<Vec<_>>(),
            vec![b, c]
        );
        assert_eq!(
            w.iter_descendants::<Followers>(a).collect::<Vec<_>>(),
            vec![c, b]
        );
        assert_eq!(w.root_ancestor::<Follows>(a), c);
    }

    #[test]
    fn an_acyclic_relationship_refuses_a_loop_at_any_depth() {
        let mut w = World::new();
        let chain: Vec<Entity> = (0..50).map(|_| w.spawn()).collect();
        for pair in chain.windows(2) {
            w.relate::<Needs>(pair[0], pair[1]).unwrap();
        }
        let (first, last) = (chain[0], chain[49]);
        assert_eq!(
            w.relate::<Needs>(last, first),
            Err(RelationshipError::Cycle {
                source: last,
                target: first
            })
        );
        assert!(w.relate::<Needs>(last, chain[20]).is_err());
        assert!(
            w.relate::<Needs>(first, chain[49]).is_ok(),
            "a shortcut down the chain is no loop"
        );
        assert_consistent::<Needs>(&w, &chain);
    }

    #[test]
    fn an_invalid_raw_insert_is_taken_out_again() {
        let mut w = World::new();
        w.enable_relationship::<Needs>();
        w.enable_relationship::<Follows>();
        let [a, b] = spawn_n(&mut w);
        let dead = w.spawn();
        w.despawn(dead);
        // Dead target, self, and (for the acyclic one) a loop.
        assert!(w.insert_static(a, Needs(dead)));
        assert!(w.get_static::<Needs>(a).is_none());
        assert!(w.insert_static(a, Follows(a)));
        assert!(w.get_static::<Follows>(a).is_none());
        w.relate::<Needs>(a, b).unwrap();
        assert!(w.insert_static(b, Needs(a)));
        assert!(w.get_static::<Needs>(b).is_none(), "the loop was refused");
        assert_eq!(
            w.relation_target::<Needs>(a),
            Some(b),
            "and the old link is untouched"
        );
        assert_consistent::<Needs>(&w, &[a, b]);
        assert_consistent::<Follows>(&w, &[a, b]);
    }

    #[test]
    fn a_sparse_shell_relationship_is_rejected() {
        let mut w = World::new();
        w.enable_relationship::<Follows>();
        let [a, t] = spawn_n(&mut w);
        w.insert(a, Follows(t));
        assert!(
            w.get::<Follows>(a).is_none(),
            "the Sparse Shell copy was taken out"
        );
        assert!(w.get_static::<Followers>(t).is_none());
    }

    #[test]
    #[should_panic(expected = "both ACYCLIC and ALLOW_SELF_REFERENTIAL")]
    fn acyclic_and_self_referential_together_are_refused() {
        World::new().enable_relationship::<Bad>();
    }

    #[test]
    #[should_panic(expected = "already has an on_discard hook")]
    fn a_hook_already_on_the_target_is_a_panic_not_a_silent_fight() {
        fn mine(_: &mut DeferredWorld<'_>, _: HookContext) {}
        let mut w = World::new();
        w.register_component_hooks::<Followers>().on_discard(mine);
        w.enable_relationship::<Follows>();
    }

    // ── despawn ──────────────────────────────────────────────────────────

    #[test]
    fn despawning_an_unlinked_target_detaches_its_sources_and_keeps_them_alive() {
        let mut w = World::new();
        let [a, b, star, other] = spawn_n(&mut w);
        w.relate::<Follows>(a, star).unwrap();
        w.relate::<Follows>(b, star).unwrap();
        w.relate::<Follows>(star, other).unwrap();
        assert!(w.despawn(star));
        assert!(w.is_alive(a) && w.is_alive(b));
        assert!(
            w.relation_target::<Follows>(a).is_none() && w.relation_target::<Follows>(b).is_none()
        );
        assert!(
            w.get_static::<Followers>(other).is_none(),
            "the dead source left its target's list"
        );
        assert_consistent::<Follows>(&w, &[a, b, star, other]);
    }

    #[test]
    fn despawning_a_source_updates_its_target() {
        let mut w = World::new();
        let [a, b, t] = spawn_n(&mut w);
        w.relate::<Follows>(a, t).unwrap();
        w.relate::<Follows>(b, t).unwrap();
        w.despawn(a);
        assert_eq!(w.relation_sources::<Followers>(t), &[b]);
        w.despawn(b);
        assert!(w.get_static::<Followers>(t).is_none());
    }

    #[test]
    fn removing_the_target_component_by_hand_detaches_the_sources_of_either_kind() {
        let mut w = World::new();
        let [a, b, t, c, d, u] = spawn_n(&mut w);
        w.relate::<Follows>(a, t).unwrap();
        w.relate::<Follows>(b, t).unwrap();
        w.relate::<OwnedBy>(c, u).unwrap();
        w.relate::<OwnedBy>(d, u).unwrap();
        assert!(w.remove_static::<Followers>(t).is_some());
        assert!(w.remove_static::<Owns>(u).is_some());
        for e in [a, b, c, d, t, u] {
            assert!(
                w.is_alive(e),
                "removing the list is a detach, not a despawn"
            );
        }
        assert!(w.get_static::<Follows>(a).is_none() && w.get_static::<OwnedBy>(d).is_none());
        assert_consistent::<Follows>(&w, &[a, b, t]);
        assert_consistent::<OwnedBy>(&w, &[c, d, u]);
    }

    #[test]
    fn a_linked_target_takes_its_sources_and_theirs_with_it() {
        let mut w = World::new();
        let [root, a, b, a1, a2, outside] = spawn_n(&mut w);
        for (s, t) in [(a, root), (b, root), (a1, a), (a2, a)] {
            w.relate::<OwnedBy>(s, t).unwrap();
        }
        w.despawn(root);
        for e in [root, a, b, a1, a2] {
            assert!(!w.is_alive(e), "{e:?} should be gone");
        }
        assert!(w.is_alive(outside));
        assert_consistent::<OwnedBy>(&w, &[root, a, b, a1, a2, outside]);
    }

    #[test]
    fn linked_despawn_through_a_loop_ends() {
        let mut w = World::new();
        let [a, b, c, tail, outside] = spawn_n(&mut w);
        for (s, t) in [(a, b), (b, c), (c, a), (tail, c)] {
            w.relate::<OwnedBy>(s, t).unwrap();
        }
        w.despawn(a);
        for e in [a, b, c, tail] {
            assert!(!w.is_alive(e), "{e:?} was in the loop or hung off it");
        }
        assert!(w.is_alive(outside));
    }

    #[test]
    fn a_linked_acyclic_relationship_despawns_a_chain_far_deeper_than_the_hook_round_limit() {
        let mut w = World::new();
        let chain: Vec<Entity> = (0..2_500).map(|_| w.spawn()).collect();
        for pair in chain.windows(2) {
            w.relate::<In>(pair[1], pair[0]).unwrap();
        }
        w.despawn(chain[0]);
        assert_eq!(w.entity_count(), 0);
    }

    #[test]
    fn despawn_related_removes_the_sources_and_keeps_the_target_of_any_kind() {
        let mut w = World::new();
        let [t, a, b, a1, keep] = spawn_n(&mut w);
        // Unlinked: the sources and what hangs off them still go.
        for (s, to) in [(a, t), (b, t), (a1, a), (keep, keep)] {
            if s != to {
                w.relate::<Follows>(s, to).unwrap();
            }
        }
        assert_eq!(w.despawn_related::<Followers>(t), 3);
        assert!(w.is_alive(t) && w.is_alive(keep));
        assert!(!w.is_alive(a) && !w.is_alive(b) && !w.is_alive(a1));
        assert!(w.get_static::<Followers>(t).is_none());
        assert_eq!(w.despawn_related::<Followers>(t), 0);
    }

    #[test]
    fn despawn_related_never_removes_the_target_even_in_a_loop() {
        let mut w = World::new();
        let [a, b, c] = spawn_n(&mut w);
        w.relate::<Follows>(b, a).unwrap();
        w.relate::<Follows>(c, b).unwrap();
        w.relate::<Follows>(a, c).unwrap();
        assert_eq!(w.despawn_related::<Followers>(a), 2);
        assert!(w.is_alive(a) && !w.is_alive(b) && !w.is_alive(c));
    }

    #[test]
    fn clear_related_detaches_everything_and_keeps_it_alive() {
        let mut w = World::new();
        let [t, a, b] = spawn_n(&mut w);
        w.relate::<Follows>(a, t).unwrap();
        w.relate::<Follows>(b, t).unwrap();
        assert_eq!(w.clear_related::<Followers>(t), 2);
        assert!(w.is_alive(a) && w.is_alive(b));
        assert!(w.relation_target::<Follows>(a).is_none());
        assert_eq!(w.clear_related::<Followers>(t), 0);
    }

    // ── another hook acts in the same flush ──────────────────────────────

    // A component whose hooks move a source of `Follows` somewhere else. Its
    // hooks queue commands like any hook, so they are ordered against the
    // relationship hooks' own commands by the order the hooks fired in.
    #[derive(Debug)]
    struct Mover {
        who: Entity,
        to: Entity,
    }

    fn mover_moves(world: &mut DeferredWorld<'_>, ctx: HookContext) {
        let Some(m) = world.get_static::<Mover>(ctx.entity) else {
            return;
        };
        let (who, to) = (m.who, m.to);
        world.commands().queue(move |w| {
            let _ = w.relate::<Follows>(who, to);
        });
    }

    #[test]
    fn a_source_moved_by_another_hook_is_not_detached_by_its_old_targets_removal() {
        // Tried with the Mover first and last on the entity, since which of
        // the two hooks fires first decides which command runs first.
        for mover_first in [true, false] {
            let mut w = World::new();
            w.enable_relationship::<Follows>();
            w.register_component_hooks::<Mover>()
                .on_discard(mover_moves);
            let [a, b, star, elsewhere] = spawn_n(&mut w);
            if mover_first {
                w.insert_static(
                    star,
                    Mover {
                        who: a,
                        to: elsewhere,
                    },
                );
            }
            w.relate::<Follows>(a, star).unwrap();
            w.relate::<Follows>(b, star).unwrap();
            if !mover_first {
                w.insert_static(
                    star,
                    Mover {
                        who: a,
                        to: elsewhere,
                    },
                );
            }
            w.despawn(star);
            assert_eq!(
                w.relation_target::<Follows>(a),
                Some(elsewhere),
                "mover_first={mover_first}: a was moved, and the detach must not undo that"
            );
            assert!(w.relation_target::<Follows>(b).is_none());
            assert_consistent::<Follows>(&w, &[a, b, star, elsewhere]);
        }
    }

    // A component whose on_insert hook moves a source of `Follows`.
    #[derive(Debug)]
    struct Rescuer {
        who: Entity,
        to: Entity,
    }

    fn rescuer_moves(world: &mut DeferredWorld<'_>, ctx: HookContext) {
        let Some(m) = world.get_static::<Rescuer>(ctx.entity) else {
            return;
        };
        let (who, to) = (m.who, m.to);
        world.commands().queue(move |w| {
            let _ = w.relate::<Follows>(who, to);
        });
    }

    #[test]
    fn an_invalid_insert_does_not_take_out_a_link_made_since() {
        let mut w = World::new();
        w.enable_relationship::<Follows>();
        w.register_component_hooks::<Rescuer>()
            .on_insert(rescuer_moves);
        let [a, good] = spawn_n(&mut w);
        let dead = w.spawn();
        w.despawn(dead);
        // One bundle: the invalid `Follows(dead)` and a component whose hook
        // re-targets `a`. Both orders, as above.
        let rescue = || Rescuer { who: a, to: good };
        assert!(w.insert_bundle(a, (rescue(), Follows(dead))));
        assert_eq!(w.relation_target::<Follows>(a), Some(good), "rescuer first");
        w.unrelate::<Follows>(a);
        w.remove_static::<Rescuer>(a);
        assert!(w.insert_bundle(a, (Follows(dead), rescue())));
        assert_eq!(w.relation_target::<Follows>(a), Some(good), "rescuer last");
        assert_consistent::<Follows>(&w, &[a, good, dead]);
    }

    // ── several relationships at once, traversal ────────────────────────

    #[test]
    fn relationships_on_the_same_entities_do_not_interfere() {
        let mut w = World::new();
        let [a, b, c] = spawn_n(&mut w);
        w.relate::<Follows>(a, b).unwrap();
        w.relate::<Needs>(b, c).unwrap();
        w.set_parent(c, a).unwrap();
        w.relate::<Needs>(a, b).unwrap();
        assert_eq!(w.relation_sources::<Followers>(b), &[a]);
        assert_eq!(w.relation_sources::<NeededBy>(c), &[b]);
        assert_eq!(w.children(a), &[c]);
        w.unrelate::<Follows>(a);
        assert_eq!(
            w.relation_sources::<NeededBy>(b),
            &[a],
            "the others are untouched"
        );
        assert_eq!(w.parent(c), Some(a));
        // Despawning `a` cascades through ChildOf (linked) and not through the others.
        w.despawn(a);
        assert!(!w.is_alive(c));
        assert!(w.is_alive(b));
    }

    #[test]
    fn traversals_on_an_acyclic_relationship_match_the_hierarchys() {
        let mut w = World::new();
        let [root, a, b, a1, a2] = spawn_n(&mut w);
        for (s, t) in [(a, root), (b, root), (a1, a), (a2, a)] {
            w.relate::<In>(s, t).unwrap();
        }
        assert_eq!(
            w.iter_descendants::<Contains>(root).collect::<Vec<_>>(),
            vec![a, a1, a2, b]
        );
        assert_eq!(
            w.iter_ancestors::<In>(a2).collect::<Vec<_>>(),
            vec![a, root]
        );
        assert_eq!(w.root_ancestor::<In>(a2), root);
        assert_eq!(w.root_ancestor::<In>(root), root);
        // The hierarchy's own methods are this, over ChildOf.
        w.set_parent(a, root).unwrap();
        w.set_parent(a1, a).unwrap();
        assert_eq!(
            w.descendants(root).collect::<Vec<_>>(),
            w.iter_descendants::<Children>(root).collect::<Vec<_>>()
        );
    }

    // ── Commands ─────────────────────────────────────────────────────────

    #[test]
    fn commands_relate_and_unrelate_including_to_a_queued_spawn() {
        let mut w = World::new();
        let [a, b] = spawn_n(&mut w);
        let mut queue = CommandQueue::new(&w);
        let new = {
            let mut commands = queue.commands();
            let new = commands.spawn().id();
            commands.entity(a).relate::<Follows>(new);
            commands.entity(b).relate::<Follows>(new);
            commands.entity(b).unrelate::<Follows>();
            new
        };
        queue.apply(&mut w);
        assert!(w.is_alive(new));
        assert_eq!(w.relation_sources::<Followers>(new), &[a]);
    }

    #[test]
    fn a_refused_relate_command_does_nothing_and_does_not_panic() {
        let mut w = World::new();
        let [a, b] = spawn_n(&mut w);
        let dead = w.spawn();
        w.despawn(dead);
        w.relate::<Needs>(a, b).unwrap();
        let mut queue = CommandQueue::new(&w);
        {
            let mut commands = queue.commands();
            commands.entity(a).relate::<Needs>(dead);
            commands.entity(b).relate::<Needs>(a);
            commands.entity(b).relate::<Needs>(b);
        }
        queue.apply(&mut w);
        assert_eq!(w.relation_target::<Needs>(a), Some(b));
        assert!(w.relation_target::<Needs>(b).is_none());
    }

    // ── a random history against a model, for every combination ─────────

    struct Lcg(u64);
    impl Lcg {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as usize) % n
        }
    }

    struct Model {
        acyclic: bool,
        self_ok: bool,
        linked: bool,
        target: HashMap<Entity, Entity>,
        sources: HashMap<Entity, Vec<Entity>>,
        alive: Vec<Entity>,
    }

    impl Model {
        fn new<R: Relationship>() -> Self {
            Model {
                acyclic: R::ACYCLIC,
                self_ok: R::ALLOW_SELF_REFERENTIAL,
                linked: <R::Target as RelationshipTarget>::LINKED_SPAWN,
                target: HashMap::new(),
                sources: HashMap::new(),
                alive: Vec::new(),
            }
        }
        fn is_alive(&self, e: Entity) -> bool {
            self.alive.contains(&e)
        }
        fn sources_of(&self, e: Entity) -> Vec<Entity> {
            self.sources.get(&e).cloned().unwrap_or_default()
        }
        fn reaches(&self, from: Entity, to: Entity) -> bool {
            let mut at = from;
            for _ in 0..10_000 {
                if at == to {
                    return true;
                }
                match self.target.get(&at) {
                    Some(&p) => at = p,
                    None => return false,
                }
            }
            true
        }
        fn detach(&mut self, source: Entity) -> bool {
            let Some(t) = self.target.remove(&source) else {
                return false;
            };
            if let Some(list) = self.sources.get_mut(&t) {
                list.retain(|&e| e != source);
                if list.is_empty() {
                    self.sources.remove(&t);
                }
            }
            true
        }
        fn attach(&mut self, source: Entity, target: Entity) {
            self.target.insert(source, target);
            self.sources.entry(target).or_default().push(source);
        }
        fn check(&self, source: Entity, target: Entity) -> Result<(), RelationshipError> {
            if !self.is_alive(source) {
                Err(RelationshipError::NotAlive(source))
            } else if !self.is_alive(target) {
                Err(RelationshipError::NotAlive(target))
            } else if source == target {
                if self.self_ok {
                    Ok(())
                } else {
                    Err(RelationshipError::SelfReferential(source))
                }
            } else if self.acyclic && self.reaches(target, source) {
                Err(RelationshipError::Cycle { source, target })
            } else {
                Ok(())
            }
        }
        fn relate(&mut self, source: Entity, target: Entity) -> Result<(), RelationshipError> {
            self.check(source, target)?;
            if self.target.get(&source) != Some(&target) {
                self.detach(source);
                self.attach(source, target);
            }
            Ok(())
        }
        // `root` and everything below it through the sources, each once.
        fn below(&self, root: Entity) -> Vec<Entity> {
            let mut out = vec![root];
            let mut i = 0;
            while i < out.len() {
                for s in self.sources_of(out[i]) {
                    if !out.contains(&s) {
                        out.push(s);
                    }
                }
                i += 1;
            }
            out
        }
        fn despawn_all(&mut self, set: &[Entity]) {
            for &e in set {
                self.detach(e);
                self.sources.remove(&e);
                self.alive.retain(|&a| a != e);
            }
            // Whatever pointed at a removed entity loses the relationship.
            self.target
                .retain(|s, t| !set.contains(s) && !set.contains(t));
        }
        // The entities `World::iter_descendants` yields: depth first, each once.
        fn descendants(&self, root: Entity) -> Vec<Entity> {
            let mut seen = vec![root];
            let mut out = Vec::new();
            let mut stack: Vec<Entity> = self.sources_of(root).into_iter().rev().collect();
            while let Some(e) = stack.pop() {
                if self.acyclic || !seen.contains(&e) {
                    seen.push(e);
                    out.push(e);
                    stack.extend(self.sources_of(e).into_iter().rev());
                }
            }
            out
        }
        fn ancestors(&self, start: Entity) -> Vec<Entity> {
            let mut seen = vec![start];
            let mut out = Vec::new();
            let mut at = self.target.get(&start).copied();
            while let Some(e) = at {
                if !self.acyclic && seen.contains(&e) {
                    break;
                }
                seen.push(e);
                out.push(e);
                at = self.target.get(&e).copied();
            }
            out
        }
    }

    // Counts what a run reached, so it cannot pass by never getting there.
    #[derive(Default, Debug)]
    struct Reached {
        links: usize,
        moves: usize,
        refused_loops: usize,
        accepted_loops: usize,
        cascades: usize,
        detaches_by_despawn: usize,
        refused_raw: usize,
        target_taken_by_its_own_source: usize,
    }

    fn random_history<R: Relationship>() -> Reached {
        let mut reached = Reached::default();
        for seed in 0..8u64 {
            let mut rng = Lcg(seed * 7919 + 1);
            let mut w = World::new();
            w.enable_relationship::<R>();
            let mut m = Model::new::<R>();
            let mut everyone: Vec<Entity> = Vec::new();
            for step in 0..500 {
                while m.alive.len() < 10 {
                    let e = w.spawn();
                    m.alive.push(e);
                    everyone.push(e);
                }
                let live = m.alive.clone();
                let pick = |rng: &mut Lcg| {
                    if rng.below(10) == 0 {
                        everyone[rng.below(everyone.len())]
                    } else {
                        live[rng.below(live.len())]
                    }
                };
                let (a, b) = (pick(&mut rng), pick(&mut rng));
                let op = match rng.below(14) {
                    0 => 0,
                    1..=6 => 1,
                    7 => 2,
                    8 => 3,
                    9 => 4,
                    10 => 5,
                    11 | 12 => 6,
                    _ => 7,
                };
                let ctx = format!(
                    "{} seed {seed} step {step} op {op}",
                    std::any::type_name::<R>()
                );
                match op {
                    0 => {
                        let e = w.spawn();
                        m.alive.push(e);
                        everyone.push(e);
                    }
                    1 => {
                        let had = m.target.contains_key(&a);
                        let would_loop =
                            m.is_alive(a) && m.is_alive(b) && a != b && m.reaches(b, a);
                        let expect = m.relate(a, b);
                        assert_eq!(w.relate::<R>(a, b), expect, "{ctx}");
                        match expect {
                            Ok(()) => {
                                reached.links += 1;
                                reached.moves += usize::from(had);
                                reached.accepted_loops += usize::from(would_loop);
                            }
                            Err(RelationshipError::Cycle { .. }) => reached.refused_loops += 1,
                            Err(_) => {}
                        }
                    }
                    2 => assert_eq!(w.unrelate::<R>(a), m.detach(a), "{ctx}"),
                    3 => {
                        // `despawn` takes everything below it if linked, only
                        // itself (and detaches its sources) if not.
                        let set = if !m.is_alive(a) {
                            vec![]
                        } else if m.linked {
                            m.below(a)
                        } else {
                            vec![a]
                        };
                        reached.cascades += usize::from(set.len() > 2);
                        reached.detaches_by_despawn +=
                            usize::from(!m.linked && !m.sources_of(a).is_empty());
                        assert_eq!(w.despawn(a), m.is_alive(a), "{ctx}");
                        m.despawn_all(&set);
                    }
                    4 => {
                        // The call counts the sources and what hangs off them,
                        // not the target. If the relationship is linked and
                        // loops back, though, despawning a source despawns
                        // what it owns, and the target may be one of those.
                        let mut walk = m.below(a);
                        walk.remove(0);
                        let expect = if m.is_alive(a) { walk.len() } else { 0 };
                        let dead: Vec<Entity> = if !m.is_alive(a) {
                            vec![]
                        } else if m.linked {
                            let mut all = walk.clone();
                            let mut i = 0;
                            while i < all.len() {
                                for s in m.sources_of(all[i]) {
                                    if !all.contains(&s) {
                                        all.push(s);
                                    }
                                }
                                i += 1;
                            }
                            all
                        } else {
                            walk.clone()
                        };
                        reached.target_taken_by_its_own_source += usize::from(dead.contains(&a));
                        assert_eq!(w.despawn_related::<R::Target>(a), expect, "{ctx}");
                        m.despawn_all(&dead);
                    }
                    5 => {
                        let n = m.sources_of(a).len();
                        assert_eq!(w.clear_related::<R::Target>(a), n, "{ctx}");
                        for s in m.sources_of(a) {
                            m.detach(s);
                        }
                    }
                    6 => {
                        // A raw insert: ignored if `a` already has one,
                        // refused afterwards if the link is invalid.
                        let inserted = m.is_alive(a) && !m.target.contains_key(&a);
                        assert_eq!(w.insert_static(a, R::from_entity(b)), inserted, "{ctx}");
                        if inserted && m.check(a, b).is_ok() {
                            m.attach(a, b);
                        } else if inserted {
                            reached.refused_raw += 1;
                        }
                    }
                    _ => {
                        // Removing the target by hand detaches the sources.
                        let had = !m.sources_of(a).is_empty();
                        assert_eq!(w.remove_static::<R::Target>(a).is_some(), had, "{ctx}");
                        for s in m.sources_of(a) {
                            m.detach(s);
                        }
                    }
                }
                for &e in &everyone {
                    assert_eq!(w.is_alive(e), m.is_alive(e), "{ctx}: liveness of {e:?}");
                    assert_eq!(
                        w.relation_target::<R>(e),
                        m.target.get(&e).copied(),
                        "{ctx}: target of {e:?}"
                    );
                    assert_eq!(
                        w.relation_sources::<R::Target>(e),
                        m.sources_of(e).as_slice(),
                        "{ctx}: sources of {e:?}"
                    );
                    if m.is_alive(e) {
                        assert_eq!(
                            w.iter_descendants::<R::Target>(e).collect::<Vec<_>>(),
                            m.descendants(e),
                            "{ctx}: below {e:?}"
                        );
                        assert_eq!(
                            w.iter_ancestors::<R>(e).collect::<Vec<_>>(),
                            m.ancestors(e),
                            "{ctx}: above {e:?}"
                        );
                    }
                }
                assert_consistent::<R>(&w, &everyone);
            }
        }
        reached
    }

    #[test]
    fn random_histories_match_a_model_for_every_combination_of_choices() {
        let plain = random_history::<Follows>();
        assert!(plain.links > 300 && plain.moves > 100, "{plain:?}");
        assert!(
            plain.accepted_loops > 20,
            "loops were allowed and never formed: {plain:?}"
        );
        assert!(plain.detaches_by_despawn > 10, "{plain:?}");

        let acyclic = random_history::<Needs>();
        assert!(
            acyclic.links > 300 && acyclic.refused_loops > 20,
            "{acyclic:?}"
        );
        assert!(acyclic.refused_raw > 10, "{acyclic:?}");

        let linked = random_history::<OwnedBy>();
        assert!(
            linked.links > 300 && linked.accepted_loops > 10,
            "{linked:?}"
        );
        assert!(linked.cascades > 3, "{linked:?}");
        assert!(linked.target_taken_by_its_own_source > 0, "{linked:?}");

        let selfish = random_history::<Likes>();
        assert!(selfish.links > 300, "{selfish:?}");

        let tree = random_history::<In>();
        assert!(tree.links > 300 && tree.refused_loops > 20, "{tree:?}");
        assert!(tree.cascades > 3 && tree.refused_raw > 10, "{tree:?}");
    }

    #[test]
    fn the_hierarchy_runs_through_the_same_history_check() {
        let h = random_history::<ChildOf>();
        assert!(
            h.links > 300 && h.refused_loops > 20 && h.cascades > 3,
            "{h:?}"
        );
    }
}
