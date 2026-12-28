// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "library.rs"
// ============================================================================
//! [`PrefabLibrary`]: prefabs by name, held by a world as a resource, so that
//! Rust, C, the remote protocol and the editor all see the same ones.

use std::collections::BTreeMap;

use mid_ecs::{Entity, World};

use crate::prefab::{Prefab, PrefabError};
use crate::spawn::Spawned;

/// Prefabs by name.
#[derive(Debug, Clone, Default)]
pub struct PrefabLibrary {
    prefabs: BTreeMap<String, Prefab>,
}

impl PrefabLibrary {
    /// Adds `prefab` under its name, returning the one it replaced.
    ///
    /// # Errors
    /// [`PrefabError::Invalid`] if it is not well formed; nothing changes.
    pub fn insert(&mut self, prefab: Prefab) -> Result<Option<Prefab>, PrefabError> {
        prefab.validate()?;
        Ok(self.prefabs.insert(prefab.name.clone(), prefab))
    }

    /// The prefab called `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Prefab> {
        self.prefabs.get(name)
    }

    /// Takes the prefab called `name` out.
    pub fn remove(&mut self, name: &str) -> Option<Prefab> {
        self.prefabs.remove(name)
    }

    /// The names, sorted.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.prefabs.keys().map(String::as_str)
    }

    /// How many prefabs there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.prefabs.len()
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.prefabs.is_empty()
    }
}

/// The library of a world. Implemented for [`World`].
pub trait WorldPrefabs {
    /// The library, if anything was ever added.
    fn prefabs(&self) -> Option<&PrefabLibrary>;

    /// Adds or replaces a prefab.
    ///
    /// # Errors
    /// [`PrefabError::Invalid`].
    fn add_prefab(&mut self, prefab: Prefab) -> Result<(), PrefabError>;

    /// [`Prefab::capture`] straight into the library. Returns how many
    /// components were left out as unregistered.
    ///
    /// # Errors
    /// As [`Prefab::capture`].
    fn capture_prefab(&mut self, root: Entity, name: &str) -> Result<usize, PrefabError>;

    /// [`Prefab::spawn`] of the prefab called `name`.
    ///
    /// # Errors
    /// [`PrefabError::NoSuchPrefab`], or as [`Prefab::spawn`].
    fn spawn_prefab(&mut self, name: &str, parent: Option<Entity>) -> Result<Spawned, PrefabError>;

    /// Removes the prefab called `name`. Whether there was one.
    fn remove_prefab(&mut self, name: &str) -> bool;
}

impl WorldPrefabs for World {
    fn prefabs(&self) -> Option<&PrefabLibrary> {
        self.get_resource::<PrefabLibrary>()
    }

    fn add_prefab(&mut self, prefab: Prefab) -> Result<(), PrefabError> {
        if let Some(library) = self.get_resource_mut::<PrefabLibrary>() {
            library.insert(prefab)?;
        } else {
            let mut library = PrefabLibrary::default();
            library.insert(prefab)?;
            self.insert_resource(library);
        }
        Ok(())
    }

    fn capture_prefab(&mut self, root: Entity, name: &str) -> Result<usize, PrefabError> {
        let captured = Prefab::capture(self, root, name)?;
        let left_out = captured.unregistered.iter().map(|(_, n)| n).sum();
        self.add_prefab(captured.prefab)?;
        Ok(left_out)
    }

    fn spawn_prefab(&mut self, name: &str, parent: Option<Entity>) -> Result<Spawned, PrefabError> {
        let prefab = self
            .prefabs()
            .and_then(|library| library.get(name))
            .cloned()
            .ok_or_else(|| PrefabError::NoSuchPrefab(name.to_string()))?;
        prefab.spawn(self, parent)
    }

    fn remove_prefab(&mut self, name: &str) -> bool {
        self.get_resource_mut::<PrefabLibrary>()
            .is_some_and(|library| library.remove(name).is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefab::Node;
    use crate::testing::{world, Unregistered};

    fn one(name: &str, id: &str) -> Prefab {
        Prefab {
            name: name.into(),
            nodes: vec![Node {
                id: id.into(),
                ..Node::default()
            }],
        }
    }

    #[test]
    fn prefabs_are_kept_by_name_in_order() {
        let mut library = PrefabLibrary::default();
        assert!(library.is_empty());
        assert_eq!(library.insert(one("b", "x")), Ok(None));
        assert_eq!(library.insert(one("a", "x")), Ok(None));
        assert_eq!(library.insert(one("b", "y")), Ok(Some(one("b", "x"))));
        assert_eq!(library.len(), 2);
        assert_eq!(library.names().collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(library.get("b"), Some(&one("b", "y")));
        assert_eq!(library.remove("a"), Some(one("a", "x")));
        assert_eq!(library.remove("a"), None);
        assert!(!library.is_empty());
    }

    #[test]
    fn a_broken_prefab_is_not_added() {
        let mut library = PrefabLibrary::default();
        assert!(library.insert(one("", "x")).is_err());
        assert!(library.is_empty());
        let mut world = World::new();
        assert!(world.add_prefab(one("", "x")).is_err());
        assert!(world.prefabs().is_none());
    }

    #[test]
    fn a_world_captures_and_spawns_by_name() {
        let mut world = world();
        assert!(!world.remove_prefab("p"));
        assert_eq!(
            world.spawn_prefab("p", None),
            Err(PrefabError::NoSuchPrefab("p".into()))
        );
        let root = world.spawn();
        let child = world.spawn();
        world.set_parent(child, root).unwrap();
        world.insert(root, Unregistered(0));
        world.insert(child, Unregistered(1));
        assert_eq!(world.capture_prefab(root, "p"), Ok(2));
        world.add_prefab(one("q", "x")).unwrap();
        assert_eq!(world.prefabs().unwrap().len(), 2);

        let spawned = world.spawn_prefab("p", None).unwrap();
        assert_eq!(spawned.nodes.len(), 2);
        assert_eq!(world.entity_count(), 4);
        assert!(world.remove_prefab("p"));
        assert!(!world.remove_prefab("p"));
    }

    #[test]
    fn a_failed_capture_adds_nothing() {
        let mut world = world();
        let gone = world.spawn();
        world.despawn(gone);
        assert_eq!(
            world.capture_prefab(gone, "p"),
            Err(PrefabError::NotAlive(gone))
        );
        assert!(world.prefabs().is_none());
    }
}
