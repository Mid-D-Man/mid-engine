// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-name.md, section "world.rs"
// ============================================================================
//! [`WorldNames`]: naming entities and finding them by path.

use mid_ecs::{Entity, IncludeDisabled, With, World};

use crate::name::{Name, NameError};
use crate::path::EntityPath;

/// Naming and path lookup on a [`World`]. `mid-name` is a separate crate, so
/// these are methods of a trait: `use mid_name::WorldNames;` brings them in.
///
/// Lookup follows two rules, both first-match:
///
/// - the first segment of [`find_by_path`](Self::find_by_path) is looked for
///   among the **root** entities (those with no parent) by scanning every
///   [`Name`]; among equal names the entity with the lowest index wins;
/// - every later segment is looked for among the children of the entity found
///   so far, in the order of `Children`; the first one with that name wins.
///
/// There is no backtracking: the first match at a level is the only one
/// tried, so a path whose first match has no child of the next name finds
/// nothing, even if a later twin of that match has one.
///
/// There is no index: a root lookup costs one pass over the named entities,
/// and each later segment one pass over that entity's children.
///
/// ```
/// use mid_ecs::World;
/// use mid_name::{EntityPath, WorldNames};
///
/// let mut world = World::new();
/// let player = world.spawn_named("Player").unwrap();
/// let arm = world.spawn_named("Arm").unwrap();
/// world.set_parent(arm, player).unwrap();
///
/// let path = EntityPath::parse("Player/Arm").unwrap();
/// assert_eq!(world.find_by_path(&path), Some(arm));
/// assert_eq!(world.path_of(arm), Some(path));
/// ```
pub trait WorldNames {
    /// Spawns an entity that has the name `name`. Nothing is spawned when the
    /// name is refused.
    ///
    /// # Errors
    /// [`NameError::Empty`].
    ///
    /// # Panics
    /// If the world registered [`Name`] toggleable: a path finds entities by
    /// it, so it cannot be switched off. `world.mark_structural::<Name>()` at
    /// setup makes that registration fail instead.
    fn spawn_named(&mut self, name: &str) -> Result<Entity, NameError>;

    /// Gives `entity` the name `name`, replacing any it had.
    ///
    /// # Errors
    /// [`NameError::Empty`], checked first, then [`NameError::NotAlive`].
    /// Nothing changes on error.
    ///
    /// # Panics
    /// As [`Self::spawn_named`].
    fn set_name(&mut self, entity: Entity, name: &str) -> Result<(), NameError>;

    /// The name of `entity`, or `None` if it has none or is not alive.
    fn name_of(&self, entity: Entity) -> Option<&str>;

    /// Takes the name off `entity`. Returns whether it had one.
    fn remove_name(&mut self, entity: Entity) -> bool;

    /// The entity `path` leads to from the roots, or `None`. See the trait
    /// documentation for how each segment is matched.
    fn find_by_path(&self, path: &EntityPath) -> Option<Entity>;

    /// The entity `path` leads to from `parent`: its first segment is looked
    /// for among the children of `parent`. `None` if `parent` is not alive or
    /// nothing matches.
    fn find_child_by_path(&self, parent: Entity, path: &EntityPath) -> Option<Entity>;

    /// The names of `entity` and its ancestors, from the root down, or `None`
    /// if `entity` is not alive or it or any ancestor has no name.
    ///
    /// `find_by_path` of the result gives `entity` back when every name on
    /// the chain is unique at its level (among the roots, or among the
    /// siblings). Otherwise a twin can take its place, or hide it: the first
    /// match is the only one tried at each level, with no backtracking. Any
    /// entity the result does reach has the same path.
    fn path_of(&self, entity: Entity) -> Option<EntityPath>;
}

/// The first entity of `children`, in order, that is named `text`.
fn child_named(world: &World, children: &[Entity], text: &str, hash: u64) -> Option<Entity> {
    children.iter().copied().find(|&child| {
        world
            .get::<Name>(child)
            .is_some_and(|name| name.matches_hashed(text, hash))
    })
}

/// The root entity named `text` with the lowest index. A disabled root is
/// found like any other: a path names a place in the hierarchy, and
/// [`WorldNames::path_of`] already walks through disabled ancestors, so
/// lookup has to as well or `find_by_path(path_of(e))` would stop returning
/// `e` for everything below a disabled root. This is why it asks for
/// `IncludeDisabled` instead of using `World::query`, which skips them.
fn root_named(world: &World, text: &str, hash: u64) -> Option<Entity> {
    world
        .query_data_filtered::<Entity, (With<Name>, IncludeDisabled)>()
        .filter(|&entity| {
            world.parent(entity).is_none()
                && world
                    .get::<Name>(entity)
                    .is_some_and(|name| name.matches_hashed(text, hash))
        })
        .min_by_key(|entity| entity.index())
}

/// Follows `segments` down from `start`, each among the children of the
/// entity before it.
fn descend(world: &World, start: Entity, segments: &[String]) -> Option<Entity> {
    let mut at = start;
    for segment in segments {
        let hash = Name::hash_of(segment);
        at = child_named(world, world.children(at), segment, hash)?;
    }
    Some(at)
}

impl WorldNames for World {
    fn spawn_named(&mut self, name: &str) -> Result<Entity, NameError> {
        let name = Name::new(name)?;
        // A path finds entities by `Name`, so it is never switched off.
        self.mark_structural::<Name>();
        let entity = self.spawn();
        self.insert(entity, name);
        Ok(entity)
    }

    fn set_name(&mut self, entity: Entity, name: &str) -> Result<(), NameError> {
        let name = Name::new(name)?;
        if !self.is_alive(entity) {
            return Err(NameError::NotAlive);
        }
        self.mark_structural::<Name>();
        self.insert(entity, name);
        Ok(())
    }

    fn name_of(&self, entity: Entity) -> Option<&str> {
        self.get::<Name>(entity).map(Name::as_str)
    }

    fn remove_name(&mut self, entity: Entity) -> bool {
        self.remove::<Name>(entity).is_some()
    }

    fn find_by_path(&self, path: &EntityPath) -> Option<Entity> {
        let (first, rest) = path.segments().split_first()?;
        let root = root_named(self, first, Name::hash_of(first))?;
        descend(self, root, rest)
    }

    fn find_child_by_path(&self, parent: Entity, path: &EntityPath) -> Option<Entity> {
        if !self.is_alive(parent) {
            return None;
        }
        descend(self, parent, path.segments())
    }

    fn path_of(&self, entity: Entity) -> Option<EntityPath> {
        let mut segments = vec![self.get::<Name>(entity)?.as_str().to_owned()];
        for ancestor in self.ancestors(entity) {
            segments.push(self.get::<Name>(ancestor)?.as_str().to_owned());
        }
        segments.reverse();
        EntityPath::from_segments(segments).ok()
    }
}

#[cfg(test)]
mod tests {
    use mid_ecs::ToggleError;

    use super::*;

    #[test]
    fn a_name_cannot_be_switched_off() {
        let mut world = World::new();
        world.spawn_named("a").unwrap();
        assert_eq!(
            world.register_toggleable::<Name>(),
            Err(ToggleError::StructuralType)
        );
        // `set_name` marks it too.
        let mut world = World::new();
        let e = world.spawn();
        world.set_name(e, "b").unwrap();
        assert!(world.register_toggleable::<Name>().is_err());
    }

    #[test]
    #[should_panic(expected = "cannot also be")]
    fn naming_in_a_world_that_made_names_toggleable_panics() {
        let mut world = World::new();
        world.register_toggleable::<Name>().unwrap();
        let _ = world.spawn_named("a");
    }
}
