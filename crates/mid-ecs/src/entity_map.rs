// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-reflect.md, section "Entity remapping and cloning"
// ============================================================================
//! Entity remapping: what a reference to an entity becomes when the entity it
//! points at has been copied.
//!
//! An [`Entity`] is a handle into one world. Copy an entity, or a whole set of
//! them, and every component that holds a handle to a copied entity has to be
//! pointed at the copy, or the copy would still act on the original. That is
//! what [`EntityMapper`] does for one handle, [`MapEntities`] does for a
//! component that holds handles, and [`EntityMap`] is the mapper the copying
//! functions use: a table from original to copy.
//!
//! This file has no reflection in it, so a component can implement
//! [`MapEntities`] without the `reflect` feature. The code that finds the
//! handles inside reflected values, and does the copying, is in
//! `reflect_clone.rs`.

use std::collections::HashMap;

use crate::world::Entity;

/// Turns one entity handle into the handle it should become.
pub trait EntityMapper {
    /// The handle `entity` becomes. A mapper that does not know `entity`
    /// decides for itself what to return; [`EntityMap`] follows its
    /// [`Outside`] rule.
    fn map_entity(&mut self, entity: Entity) -> Entity;
}

/// A value that holds entity handles and can point them somewhere else.
///
/// Implement this for a component whose handles the automatic search of its
/// reflected type does not find, or finds and should not all change: a
/// component that stores an entity as a bare `u64`, say. With the `reflect`
/// feature, register it with `reflect_clone::register_map_entities` and the
/// copying functions use it instead of the search, for that type wherever it
/// appears.
pub trait MapEntities {
    /// Passes every entity handle `self` holds through `mapper`.
    fn map_entities(&mut self, mapper: &mut dyn EntityMapper);
}

impl MapEntities for Entity {
    fn map_entities(&mut self, mapper: &mut dyn EntityMapper) {
        *self = mapper.map_entity(*self);
    }
}

impl<T: MapEntities> MapEntities for Option<T> {
    fn map_entities(&mut self, mapper: &mut dyn EntityMapper) {
        if let Some(inner) = self {
            inner.map_entities(mapper);
        }
    }
}

impl<T: MapEntities> MapEntities for Vec<T> {
    fn map_entities(&mut self, mapper: &mut dyn EntityMapper) {
        for item in self {
            item.map_entities(mapper);
        }
    }
}

impl<T: MapEntities, const N: usize> MapEntities for [T; N] {
    fn map_entities(&mut self, mapper: &mut dyn EntityMapper) {
        for item in self {
            item.map_entities(mapper);
        }
    }
}

/// What an [`EntityMap`] does with a handle it has no copy for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Outside {
    /// Leave it as it is. Right inside one world: the handle still points at
    /// the entity it always did.
    #[default]
    Keep,
    /// Replace it with [`Entity::dead`]. Right between two worlds: the handle
    /// was issued by the other world, and in this one it could point at an
    /// unrelated live entity that happens to have the same index and
    /// generation.
    Dead,
}

/// A table from the entities that were copied to their copies, and the rule
/// for every other handle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityMap {
    to: HashMap<Entity, Entity>,
    /// The originals in the order they were added, so that listing the map
    /// gives the same answer every time.
    order: Vec<Entity>,
    outside: Outside,
}

impl EntityMap {
    /// An empty map whose unknown handles follow `outside`.
    pub fn new(outside: Outside) -> Self {
        Self {
            to: HashMap::new(),
            order: Vec::new(),
            outside,
        }
    }

    /// The rule for handles the map has no copy for.
    pub fn outside(&self) -> Outside {
        self.outside
    }

    /// Records that `copy` stands for `original`. Returns the copy it stood
    /// for before, if `original` was already in the map.
    pub fn insert(&mut self, original: Entity, copy: Entity) -> Option<Entity> {
        let before = self.to.insert(original, copy);
        if before.is_none() {
            self.order.push(original);
        }
        before
    }

    /// The copy of `original`, if there is one. Ignores the [`Outside`] rule.
    pub fn get(&self, original: Entity) -> Option<Entity> {
        self.to.get(&original).copied()
    }

    /// Whether `original` has a copy.
    pub fn contains(&self, original: Entity) -> bool {
        self.to.contains_key(&original)
    }

    /// How many entities have a copy.
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// Whether nothing has a copy.
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Every `(original, copy)` pair, in the order they were added.
    pub fn iter(&self) -> impl Iterator<Item = (Entity, Entity)> + '_ {
        self.order.iter().map(|o| (*o, self.to[o]))
    }
}

impl EntityMapper for EntityMap {
    fn map_entity(&mut self, entity: Entity) -> Entity {
        match self.to.get(&entity) {
            Some(copy) => *copy,
            None => match self.outside {
                Outside::Keep => entity,
                Outside::Dead => Entity::dead(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::World;

    fn three() -> (World, Entity, Entity, Entity) {
        let mut w = World::new();
        let a = w.spawn();
        let b = w.spawn();
        let c = w.spawn();
        (w, a, b, c)
    }

    #[test]
    fn a_mapped_entity_becomes_its_copy() {
        let (_w, a, b, _c) = three();
        let mut map = EntityMap::new(Outside::Keep);
        map.insert(a, b);
        assert_eq!(map.map_entity(a), b);
    }

    #[test]
    fn keep_leaves_an_unknown_entity_alone() {
        let (_w, a, b, c) = three();
        let mut map = EntityMap::new(Outside::Keep);
        map.insert(a, b);
        assert_eq!(map.map_entity(c), c);
    }

    #[test]
    fn dead_replaces_an_unknown_entity_with_a_handle_that_is_never_alive() {
        let (w, a, b, c) = three();
        let mut map = EntityMap::new(Outside::Dead);
        map.insert(a, b);
        let out = map.map_entity(c);
        assert_eq!(out, Entity::dead());
        assert_eq!(out.as_ffi(), 0, "the C API hands this out as 0");
        assert_ne!(out, c);
        assert!(!w.is_alive(out));
    }

    #[test]
    fn the_dead_handle_is_dead_in_a_world_that_has_spawned_many_entities() {
        // Index 0 generation 0 would be a live entity in no world: a slot's
        // generation starts at 1 and only ever grows by 2.
        let mut w = World::new();
        for _ in 0..64 {
            let e = w.spawn();
            assert_ne!(e, Entity::dead());
            w.despawn(e);
            let e = w.spawn();
            assert_ne!(e, Entity::dead());
        }
        assert!(!w.is_alive(Entity::dead()));
    }

    #[test]
    fn insert_reports_the_copy_it_replaces_and_keeps_the_order() {
        let (_w, a, b, c) = three();
        let mut map = EntityMap::new(Outside::Keep);
        assert_eq!(map.insert(a, b), None);
        assert_eq!(map.insert(b, c), None);
        assert_eq!(map.insert(a, c), Some(b));
        assert_eq!(map.len(), 2);
        assert!(!map.is_empty());
        assert_eq!(map.iter().collect::<Vec<_>>(), vec![(a, c), (b, c)]);
        assert_eq!(map.get(a), Some(c));
        assert!(map.contains(b));
        assert!(!map.contains(c));
    }

    #[test]
    fn get_ignores_the_outside_rule() {
        let (_w, a, _b, _c) = three();
        let map = EntityMap::new(Outside::Dead);
        assert_eq!(map.get(a), None);
        assert!(map.is_empty());
        assert_eq!(map.outside(), Outside::Dead);
    }

    #[test]
    fn map_entities_reaches_every_handle_in_the_std_containers() {
        let (_w, a, b, c) = three();
        let mut map = EntityMap::new(Outside::Keep);
        map.insert(a, b);

        let mut one = a;
        one.map_entities(&mut map);
        assert_eq!(one, b);

        let mut some = Some(a);
        some.map_entities(&mut map);
        assert_eq!(some, Some(b));
        let mut none: Option<Entity> = None;
        none.map_entities(&mut map);
        assert_eq!(none, None);

        let mut list = vec![a, c, a];
        list.map_entities(&mut map);
        assert_eq!(list, vec![b, c, b]);

        let mut array = [a, c, a];
        array.map_entities(&mut map);
        assert_eq!(array, [b, c, b]);

        let mut nested = vec![Some(a), None, Some(c)];
        nested.map_entities(&mut map);
        assert_eq!(nested, vec![Some(b), None, Some(c)]);
    }
}
