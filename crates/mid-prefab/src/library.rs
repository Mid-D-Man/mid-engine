// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "library.rs"
// ============================================================================
//! [`PrefabLibrary`]: prefabs by name, held by a world as a resource, so that
//! Rust, C, the remote protocol and the editor all see the same ones. It is
//! where a variant finds its base and a nested prefab is found.

use std::collections::{BTreeMap, HashSet};

use mid_ecs::{Entity, World};
use mid_storage::AssetId;

use crate::apply::ApplyTo;
use crate::instance::{changes, Changes, Scope};
use crate::prefab::{invalid, Prefab, PrefabError};
use crate::reference::PrefabRef;
use crate::revert::revert;
use crate::spawn::{commit, prepare, Spawned};
use crate::unpack::{unpack, Unpack};

/// Prefabs by name, each with an asset ID.
#[derive(Debug, Clone, Default)]
pub struct PrefabLibrary {
    prefabs: BTreeMap<String, Prefab>,
    recording: bool,
}

impl PrefabLibrary {
    /// Adds `prefab` under its name, returning the one it replaced.
    ///
    /// A prefab without an ID keeps that of the one it replaces, or is given a
    /// new one. References by name alone, in it and to it, are given IDs, and
    /// references by ID are given the current names.
    ///
    /// # Errors
    /// [`PrefabError::Invalid`] if it is not well formed, carries the ID of
    /// another prefab, or would contain itself through the prefabs held. A
    /// prefab it names need not be here yet. Nothing changes then.
    pub fn insert(&mut self, mut prefab: Prefab) -> Result<Option<Prefab>, PrefabError> {
        prefab.validate()?;
        if prefab.id.is_none() {
            let kept = self.get(&prefab.name).and_then(|p| p.id);
            prefab.id = Some(kept.unwrap_or_else(AssetId::new_random));
        }
        if let Some(other) = self
            .prefabs
            .values()
            .find(|p| p.id == prefab.id && p.name != prefab.name)
        {
            return Err(invalid(format!(
                "`{}` carries the ID of `{}`",
                prefab.name, other.name
            )));
        }
        for reference in prefab.references_mut() {
            if let Some(found) = self.lookup(reference) {
                reference.id = found.id;
                reference.name.clone_from(&found.name);
            }
        }
        prefab.validate()?;
        self.check_cycle(&prefab)?;

        let (name, id) = (prefab.name.clone(), prefab.id);
        let old = self.prefabs.insert(name.clone(), prefab);
        for other in self.prefabs.values_mut() {
            for reference in other.references_mut() {
                if reference.id == id {
                    reference.name.clone_from(&name);
                } else if reference.id.is_none() && reference.name == name {
                    reference.id = id;
                }
            }
        }
        Ok(old)
    }

    /// Whether following what `prefab` names comes back to it.
    fn check_cycle(&self, prefab: &Prefab) -> Result<(), PrefabError> {
        let mut todo: Vec<&PrefabRef> = prefab.references().collect();
        let mut seen: HashSet<&str> = HashSet::new();
        while let Some(reference) = todo.pop() {
            if prefab.is_meant_by(reference) {
                return Err(invalid(format!("`{}` would contain itself", prefab.name)));
            }
            // The one being replaced is not followed: it is going.
            let next = self.lookup(reference).filter(|p| p.name != prefab.name);
            if let Some(next) = next {
                if seen.insert(&next.name) {
                    todo.extend(next.references());
                }
            }
        }
        Ok(())
    }

    /// The prefab called `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Prefab> {
        self.prefabs.get(name)
    }

    /// The prefab with this asset ID.
    #[must_use]
    pub fn get_by_id(&self, id: AssetId) -> Option<&Prefab> {
        self.prefabs.values().find(|p| p.id == Some(id))
    }

    /// The prefab a reference means: by its ID if it has one, else by name.
    #[must_use]
    pub fn lookup(&self, reference: &PrefabRef) -> Option<&Prefab> {
        match reference.id {
            Some(id) => self.get_by_id(id),
            None => self.get(&reference.name),
        }
    }

    /// The names of the prefabs that are variants of, or nest, the one called
    /// `name`, sorted. They cannot be spawned once it is removed.
    #[must_use]
    pub fn dependants(&self, name: &str) -> Vec<&str> {
        let Some(target) = self.get(name) else {
            return Vec::new();
        };
        self.prefabs
            .values()
            .filter(|p| p.name != name && p.references().any(|r| target.is_meant_by(r)))
            .map(|p| p.name.as_str())
            .collect()
    }

    /// Spawns the prefab called `name`, as [`Prefab::spawn_from`].
    ///
    /// # Errors
    /// [`PrefabError::NoSuchPrefab`], or as [`Prefab::spawn`].
    pub fn spawn(
        &self,
        world: &mut World,
        name: &str,
        parent: Option<Entity>,
    ) -> Result<Spawned, PrefabError> {
        let prefab = self
            .get(name)
            .ok_or_else(|| PrefabError::NoSuchPrefab(name.to_string()))?;
        prefab.spawn_from(world, self, parent)
    }

    /// Whether spawning keeps, on each instance's root, what was spawned. Off
    /// until turned on, which an authoring tool does and a game usually does
    /// not. Without it spawning is cheaper, and an instance cannot be reverted,
    /// applied, saved as a variant or kept as a link by a capture; its entities
    /// still say which prefab they came from. It counts for what is spawned
    /// afterwards.
    pub fn set_recording(&mut self, on: bool) {
        self.recording = on;
    }

    /// See [`PrefabLibrary::set_recording`].
    #[must_use]
    pub fn is_recording(&self) -> bool {
        self.recording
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

    /// [`PrefabLibrary::set_recording`] on the world's library, which is made
    /// if there is none.
    fn set_prefab_recording(&mut self, on: bool);

    /// [`Prefab::capture`] straight into the library. Returns how many
    /// components were left out as unregistered. Placed prefabs are copied in.
    ///
    /// # Errors
    /// As [`Prefab::capture`].
    fn capture_prefab(&mut self, root: Entity, name: &str) -> Result<usize, PrefabError>;

    /// [`PrefabLibrary::capture_linked`] straight into the library: placed
    /// prefabs stay links. Returns how many components were left out.
    ///
    /// # Errors
    /// As [`PrefabLibrary::capture_linked`] and [`PrefabLibrary::insert`].
    fn capture_prefab_linked(&mut self, root: Entity, name: &str) -> Result<usize, PrefabError>;

    /// [`Prefab::spawn`] of the prefab called `name`.
    ///
    /// # Errors
    /// [`PrefabError::NoSuchPrefab`], or as [`Prefab::spawn`].
    fn spawn_prefab(&mut self, name: &str, parent: Option<Entity>) -> Result<Spawned, PrefabError>;

    /// Removes the prefab called `name`. Whether there was one.
    fn remove_prefab(&mut self, name: &str) -> bool;

    /// What the instance `entity` is part of holds that was not spawned.
    ///
    /// # Errors
    /// [`PrefabError::NotAnInstance`].
    fn prefab_changes(&self, entity: Entity) -> Result<Changes, PrefabError>;

    /// [`revert`](crate::revert()).
    ///
    /// # Errors
    /// As there.
    fn revert_prefab(&mut self, entity: Entity, scope: &Scope) -> Result<usize, PrefabError>;

    /// [`PrefabLibrary::apply_targets`].
    ///
    /// # Errors
    /// As there.
    fn prefab_apply_targets(
        &self,
        entity: Entity,
        scope: &Scope,
    ) -> Result<Vec<ApplyTo>, PrefabError>;

    /// [`PrefabLibrary::apply`].
    ///
    /// # Errors
    /// As there.
    fn apply_prefab(
        &mut self,
        entity: Entity,
        scope: &Scope,
        to: &ApplyTo,
    ) -> Result<usize, PrefabError>;

    /// [`unpack`](crate::unpack()).
    ///
    /// # Errors
    /// As there.
    fn unpack_prefab(&mut self, entity: Entity, how: Unpack) -> Result<(), PrefabError>;

    /// [`PrefabLibrary::save_variant`].
    ///
    /// # Errors
    /// As there.
    fn save_prefab_variant(&mut self, entity: Entity, name: &str) -> Result<(), PrefabError>;
}

/// Runs `run` with the world's library taken out of it, so that both can be
/// changed.
fn with_library<T>(world: &mut World, run: impl FnOnce(&mut PrefabLibrary, &mut World) -> T) -> T {
    let mut library = world.remove_resource::<PrefabLibrary>().unwrap_or_default();
    let out = run(&mut library, world);
    world.insert_resource(library);
    out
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

    fn set_prefab_recording(&mut self, on: bool) {
        with_library(self, |library, _| library.set_recording(on));
    }

    fn capture_prefab(&mut self, root: Entity, name: &str) -> Result<usize, PrefabError> {
        let captured = Prefab::capture(self, root, name)?;
        let left_out = captured.unregistered.iter().map(|(_, n)| n).sum();
        self.add_prefab(captured.prefab)?;
        Ok(left_out)
    }

    fn capture_prefab_linked(&mut self, root: Entity, name: &str) -> Result<usize, PrefabError> {
        with_library(self, |library, world| {
            let captured = library.capture_linked(world, root, name)?;
            let left_out = captured.unregistered.iter().map(|(_, n)| n).sum();
            library.insert(captured.prefab)?;
            Ok(left_out)
        })
    }

    fn spawn_prefab(&mut self, name: &str, parent: Option<Entity>) -> Result<Spawned, PrefabError> {
        let ready = {
            let missing = || PrefabError::NoSuchPrefab(name.to_string());
            let library = self.prefabs().ok_or_else(missing)?;
            let prefab = library.get(name).ok_or_else(missing)?;
            prepare(prefab, self, Some(library), parent)?
        };
        commit(self, ready)
    }

    fn remove_prefab(&mut self, name: &str) -> bool {
        self.get_resource_mut::<PrefabLibrary>()
            .is_some_and(|library| library.remove(name).is_some())
    }

    fn prefab_changes(&self, entity: Entity) -> Result<Changes, PrefabError> {
        changes(self, entity)
    }

    fn revert_prefab(&mut self, entity: Entity, scope: &Scope) -> Result<usize, PrefabError> {
        revert(self, entity, scope)
    }

    fn prefab_apply_targets(
        &self,
        entity: Entity,
        scope: &Scope,
    ) -> Result<Vec<ApplyTo>, PrefabError> {
        match self.prefabs() {
            Some(library) => library.apply_targets(self, entity, scope),
            None => PrefabLibrary::default().apply_targets(self, entity, scope),
        }
    }

    fn apply_prefab(
        &mut self,
        entity: Entity,
        scope: &Scope,
        to: &ApplyTo,
    ) -> Result<usize, PrefabError> {
        with_library(self, |library, world| {
            library.apply(world, entity, scope, to)
        })
    }

    fn unpack_prefab(&mut self, entity: Entity, how: Unpack) -> Result<(), PrefabError> {
        unpack(self, entity, how)
    }

    fn save_prefab_variant(&mut self, entity: Entity, name: &str) -> Result<(), PrefabError> {
        with_library(self, |library, world| {
            library.save_variant(world, entity, name)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefab::Node;
    use crate::testing::{world, Unregistered};

    fn one(name: &str, id: &str) -> Prefab {
        Prefab::new(
            name,
            vec![Node {
                id: id.into(),
                ..Node::default()
            }],
        )
    }

    /// The id of the root node, which tells the prefabs of these tests apart.
    fn root(prefab: Option<&Prefab>) -> &str {
        &prefab.unwrap().nodes[0].id
    }

    #[test]
    fn prefabs_are_kept_by_name_in_order() {
        let mut library = PrefabLibrary::default();
        assert!(library.is_empty());
        assert_eq!(library.insert(one("b", "x")), Ok(None));
        assert_eq!(library.insert(one("a", "x")), Ok(None));
        let id = library.get("b").unwrap().id;
        assert!(id.is_some());
        let old = library.insert(one("b", "y")).unwrap();
        assert_eq!(root(old.as_ref()), "x");
        assert_eq!(library.len(), 2);
        assert_eq!(library.names().collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(root(library.get("b")), "y");
        // Replacing by name keeps the ID.
        assert_eq!(library.get("b").unwrap().id, id);
        assert_eq!(library.get_by_id(id.unwrap()), library.get("b"));
        assert_eq!(root(library.remove("a").as_ref()), "x");
        assert_eq!(library.remove("a"), None);
        assert!(!library.is_empty());
    }

    fn nesting(name: &str, other: PrefabRef) -> Prefab {
        let mut prefab = one(name, "root");
        prefab.nodes.push(Node {
            id: "inner".into(),
            parent: Some("root".into()),
            prefab: Some(other),
            ..Node::default()
        });
        prefab
    }

    fn inner<'a>(library: &'a PrefabLibrary, name: &str) -> &'a PrefabRef {
        library.get(name).unwrap().nodes[1].prefab.as_ref().unwrap()
    }

    #[test]
    fn references_get_ids_and_keep_names_current() {
        let mut library = PrefabLibrary::default();
        // Named before it is here: the ID follows when it arrives.
        library
            .insert(nesting("tank", PrefabRef::named("gun")))
            .unwrap();
        assert_eq!(inner(&library, "tank").id, None);
        library.insert(one("gun", "x")).unwrap();
        let id = library.get("gun").unwrap().id;
        assert_eq!(inner(&library, "tank").id, id);
        assert_eq!(library.dependants("gun"), ["tank"]);
        assert!(library.dependants("tank").is_empty());

        // The same ID under a new name: the reference follows it.
        let mut renamed = library.remove("gun").unwrap();
        renamed.name = "cannon".into();
        library.insert(renamed).unwrap();
        assert_eq!(inner(&library, "tank").name, "cannon");
        assert_eq!(inner(&library, "tank").id, id);
    }

    #[test]
    fn a_taken_id_and_a_cycle_are_refused() {
        let mut library = PrefabLibrary::default();
        library.insert(one("gun", "x")).unwrap();
        let mut copy = library.get("gun").unwrap().clone();
        copy.name = "other".into();
        let error = library.insert(copy).unwrap_err().to_string();
        assert!(error.contains("carries the ID"), "{error}");

        library
            .insert(nesting("tank", PrefabRef::named("gun")))
            .unwrap();
        library
            .insert(nesting("base", PrefabRef::named("tank")))
            .unwrap();
        for back in ["tank", "base"] {
            let error = library
                .insert(nesting("gun", PrefabRef::named(back)))
                .unwrap_err()
                .to_string();
            assert!(error.contains("contain itself"), "{error}");
        }
        assert_eq!(library.len(), 3);
        assert_eq!(root(library.get("gun")), "x");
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
