// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "scene.rs"
// ============================================================================
//! [`Scene`]: a level, any number of trees of entities kept as one file.

use std::collections::HashSet;
use std::fs;

use mid_ecs::{Entity, SkipReason, World};
use mid_reflect::Value;
use mid_storage::{write_atomic, ProjectPath, ProjectRoot, StorageError, SCENE_SUFFIX};

use crate::capture::read_nodes;
use crate::prefab::{check_nodes, document_value, read_document, Node, PrefabError};
use crate::spawn::{make_nodes, Made};
use crate::write::document;

/// Trees of entities kept as data. The nodes are those of a [`Prefab`](crate::Prefab); a scene
/// may have any number of roots, and none at all.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scene {
    /// What the scene is called. Not empty, and not tied to the file's name.
    pub name: String,
    /// Every node after its parent. Roots and siblings are in the order they are spawned in.
    pub nodes: Vec<Node>,
}

/// What [`Scene::capture`] made.
#[derive(Debug, Clone, PartialEq)]
pub struct CapturedScene {
    /// The scene.
    pub scene: Scene,
    /// Per node id, how many components were left out because the registry does not know them.
    /// Empty when the scene is complete.
    pub unregistered: Vec<(String, usize)>,
}

/// What [`Scene::spawn`] made.
#[derive(Debug, Clone, PartialEq)]
pub struct SpawnedScene {
    /// The entities of the roots, in the scene's order. Capture these to save the scene again.
    pub roots: Vec<Entity>,
    /// Each node's id and its entity, in the scene's order.
    pub nodes: Vec<(String, Entity)>,
    /// What could not be written, as the node's id and the reason.
    pub skipped: Vec<(String, SkipReason)>,
}

impl SpawnedScene {
    /// The entity made for the node `id`.
    #[must_use]
    pub fn entity(&self, id: &str) -> Option<Entity> {
        self.nodes
            .iter()
            .find(|(node, _)| node == id)
            .map(|&(_, entity)| entity)
    }
}

impl Scene {
    /// Reads `roots` and everything below them into a scene called `name`. The world is not
    /// changed. Which entities are roots of the level is the caller's to say: a world also holds
    /// things that are not part of one.
    ///
    /// As [`Prefab::capture`](crate::Prefab::capture), except that handles from under one root to
    /// under another are kept, and so is [`PrefabMember`](crate::PrefabMember), which says what
    /// an entity was spawned from.
    ///
    /// # Errors
    /// [`PrefabError::NoRegistry`], [`PrefabError::NotAlive`], or [`PrefabError::Invalid`] for an
    /// empty `name` or a root that is listed twice or is below another one.
    pub fn capture(
        world: &World,
        roots: &[Entity],
        name: &str,
    ) -> Result<CapturedScene, PrefabError> {
        let (nodes, unregistered) = read_nodes(world, roots, true)?;
        let scene = Scene {
            name: name.to_string(),
            nodes,
        };
        scene.validate()?;
        Ok(CapturedScene {
            scene,
            unregistered,
        })
    }

    /// Adds the scene's entities to the world. What is there already stays.
    ///
    /// Everything is checked first, so on an error nothing was spawned. Unlike
    /// [`Prefab::spawn`](crate::Prefab::spawn) it marks nothing: an entity has a
    /// [`PrefabMember`](crate::PrefabMember) only where the file lists one.
    ///
    /// # Errors
    /// [`PrefabError`]: a scene that is not well formed, a component name or value the registry
    /// refuses, or no registry.
    pub fn spawn(&self, world: &mut World) -> Result<SpawnedScene, PrefabError> {
        self.validate()?;
        let Made { nodes, skipped } = make_nodes(world, &self.nodes, None)?;
        let roots: HashSet<&str> = self
            .nodes
            .iter()
            .filter(|node| node.parent.is_none())
            .map(|node| node.id.as_str())
            .collect();
        let roots = nodes
            .iter()
            .filter(|(id, _)| roots.contains(id.as_str()))
            .map(|&(_, entity)| entity)
            .collect();
        Ok(SpawnedScene {
            roots,
            nodes,
            skipped,
        })
    }

    /// # Errors
    /// [`PrefabError::Invalid`] for an empty name, a bad or repeated id, or a parent that is not
    /// listed before its child.
    pub fn validate(&self) -> Result<(), PrefabError> {
        if self.name.is_empty() {
            return Err(PrefabError::Invalid("the name is empty".into()));
        }
        check_nodes(&self.nodes, false)
    }

    /// The scene as a [`Value`], in the form of [`Prefab::to_value`](crate::Prefab::to_value).
    #[must_use]
    pub fn to_value(&self) -> Value {
        document_value(&self.name, &self.nodes)
    }

    /// Reads [`Self::to_value`]'s form.
    ///
    /// # Errors
    /// As [`Prefab::from_value`](crate::Prefab::from_value), without the rule of one root.
    pub fn from_value(value: &Value) -> Result<Self, PrefabError> {
        let (name, nodes) = read_document(value, "a scene", "a scene from a newer version")?;
        let scene = Scene { name, nodes };
        scene.validate()?;
        Ok(scene)
    }

    /// The scene as `.mdix` text. The same scene always gives the same text.
    #[must_use]
    pub fn to_mdix(&self) -> String {
        document(&self.name, &self.nodes)
    }

    /// Reads `.mdix` text. `@IMPORTS`, `@DLM` and `@SECURITY` are refused.
    ///
    /// # Errors
    /// [`PrefabError::Source`] if the text is refused or cannot be read, and as
    /// [`Self::from_value`].
    #[cfg(feature = "dixscript")]
    pub fn from_mdix(source: &str) -> Result<Self, PrefabError> {
        Self::from_value(&crate::load::read_value(source)?)
    }

    /// Writes the scene to `path` in the project, making folders as needed. The file that was
    /// there is replaced whole or not at all.
    ///
    /// # Errors
    /// [`StorageError::Invalid`] if `path` does not end in `.scene.mdix` or the scene is not well
    /// formed; [`StorageError::Io`].
    pub fn save(&self, project: &ProjectRoot, path: &ProjectPath) -> Result<(), StorageError> {
        scene_path(path)?;
        self.validate()
            .map_err(|e| StorageError::Invalid(e.to_string()))?;
        let file = project.file(path);
        write_atomic(&file, self.to_mdix().as_bytes())
            .map_err(|error| StorageError::Io { path: file, error })
    }

    /// Reads the scene at `path` in the project.
    ///
    /// # Errors
    /// [`StorageError::Invalid`] if `path` does not end in `.scene.mdix` or what is in the file
    /// is not a scene; [`StorageError::Io`].
    #[cfg(feature = "dixscript")]
    pub fn load(project: &ProjectRoot, path: &ProjectPath) -> Result<Self, StorageError> {
        scene_path(path)?;
        let file = project.file(path);
        let text =
            fs::read_to_string(&file).map_err(|error| StorageError::Io { path: file, error })?;
        Self::from_mdix(&text).map_err(|e| StorageError::Invalid(format!("{path}: {e}")))
    }
}

fn scene_path(path: &ProjectPath) -> Result<(), StorageError> {
    if path.as_str().ends_with(SCENE_SUFFIX) {
        Ok(())
    } else {
        Err(StorageError::Invalid(format!(
            "`{path}` does not end in {SCENE_SUFFIX}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use mid_ecs::{GlobalTransform, LocalTransform};
    use mid_name::WorldNames;
    use mid_reflect::Reflect as _;
    use mid_storage::Project;

    use super::*;
    use crate::member::{PrefabMember, MEMBER_TYPE};
    use crate::prefab::Prefab;
    use crate::testing::{world, Follow, Health, Tag, Target, Unregistered};

    fn named(world: &mut World, name: &str, parent: Option<Entity>) -> Entity {
        let entity = world.spawn_named(name).unwrap();
        if let Some(parent) = parent {
            world.set_parent(entity, parent).unwrap();
        }
        entity
    }

    /// Two trees that point at each other, and a spawned prefab's mark.
    fn level(world: &mut World) -> [Entity; 2] {
        let player = named(world, "Player", None);
        let gun = named(world, "Gun", Some(player));
        let camera = named(world, "Camera", None);
        world.insert(
            camera,
            Follow {
                leader: Some(gun),
                buddies: vec![player, camera],
                speed: 0.1,
            },
        );
        world.insert_static(gun, Target(camera));
        world.insert_static(player, LocalTransform::IDENTITY);
        world.insert_static(player, GlobalTransform::default());
        world.insert(
            gun,
            PrefabMember {
                prefab: "Rifle".into(),
                node: "Barrel".into(),
            },
        );
        [player, camera]
    }

    fn capture(world: &World, roots: &[Entity]) -> Scene {
        let got = Scene::capture(world, roots, "Level").unwrap();
        assert!(got.unregistered.is_empty(), "{:?}", got.unregistered);
        got.scene
    }

    fn components<'s>(scene: &'s Scene, id: &str) -> Vec<&'s str> {
        let node = scene.nodes.iter().find(|n| n.id == id).unwrap();
        node.components.iter().map(|(n, _)| n.as_str()).collect()
    }

    #[test]
    fn several_roots_are_read_root_after_root() {
        let mut world = world();
        let roots = level(&mut world);
        let scene = capture(&world, &roots);
        let tree: Vec<_> = scene
            .nodes
            .iter()
            .map(|n| (n.id.as_str(), n.parent.as_deref()))
            .collect();
        // A marked entity keeps the id it was spawned as.
        assert_eq!(
            tree,
            [
                ("Player", None),
                ("Barrel", Some("Player")),
                ("Camera", None)
            ]
        );
        assert!(components(&scene, "Barrel").contains(&MEMBER_TYPE));
    }

    #[test]
    fn a_spawned_scene_is_wired_as_it_was() {
        let mut source = world();
        let roots = level(&mut source);
        let scene = capture(&source, &roots);

        let mut into = world();
        // Something already there, which stays.
        let old = named(&mut into, "Old", None);
        let made = scene.spawn(&mut into).unwrap();
        assert!(made.skipped.is_empty(), "{:?}", made.skipped);
        assert!(into.is_alive(old));
        let [player, gun, camera] =
            ["Player", "Barrel", "Camera"].map(|id| made.entity(id).unwrap());
        assert_eq!(made.roots, [player, camera]);
        assert_eq!(into.name_of(gun), Some("Gun"));
        assert_eq!(into.get_static::<Target>(gun).unwrap().0, camera);
        let follow = into.get::<Follow>(camera).unwrap();
        assert_eq!(follow.leader, Some(gun));
        assert_eq!(follow.buddies, [player, camera]);
        // The mark is what the file says, and no other entity gets one.
        assert_eq!(into.get::<PrefabMember>(gun).unwrap().prefab, "Rifle");
        assert!(into.get::<PrefabMember>(player).is_none());
        assert!(into.get::<PrefabMember>(camera).is_none());
        // The hierarchy came from `parent`.
        assert_eq!(capture(&into, &made.roots), scene);
    }

    #[test]
    fn a_handle_out_of_the_scene_is_dead() {
        let mut world = world();
        let outside = world.spawn();
        let root = named(&mut world, "Root", None);
        world.insert_static(root, Target(outside));
        let scene = capture(&world, &[root]);
        assert_eq!(
            scene.nodes[0]
                .components
                .iter()
                .find(|(n, _)| n == "test::Target"),
            Some(&("test::Target".to_string(), Some(Entity::dead().to_value())))
        );
    }

    #[test]
    fn what_cannot_be_captured_is_an_error() {
        let mut world = world();
        let root = named(&mut world, "Root", None);
        let child = named(&mut world, "Child", Some(root));
        for roots in [vec![root, root], vec![root, child], vec![child, root]] {
            assert!(
                matches!(
                    Scene::capture(&world, &roots, "s"),
                    Err(PrefabError::Invalid(_))
                ),
                "{roots:?}"
            );
        }
        let gone = world.spawn();
        world.despawn(gone);
        assert_eq!(
            Scene::capture(&world, &[root, gone], "s"),
            Err(PrefabError::NotAlive(gone))
        );
        assert!(Scene::capture(&world, &[root], "").is_err());
        // A child given alone is a root of the scene.
        assert_eq!(capture(&world, &[child]).nodes[0].parent, None);
    }

    #[test]
    fn what_the_registry_does_not_know_is_counted() {
        let mut world = world();
        let root = named(&mut world, "Root", None);
        world.insert(root, Unregistered(1));
        let got = Scene::capture(&world, &[root], "s").unwrap();
        assert_eq!(got.unregistered, [("Root".to_string(), 1)]);
    }

    #[test]
    fn a_bad_node_spawns_nothing() {
        let mut source = world();
        let roots = level(&mut source);
        let mut scene = capture(&source, &roots);
        scene.nodes[2]
            .components
            .push(("test::Nothing".into(), None));
        let mut into = world();
        let before = into.entity_count();
        assert!(matches!(
            scene.spawn(&mut into),
            Err(PrefabError::UnknownComponent { .. })
        ));
        assert_eq!(into.entity_count(), before);
    }

    #[test]
    fn switched_off_and_removed_survive() {
        let mut source = world();
        source.register_toggleable::<Health>().unwrap();
        source.require_static::<Tag, Health>().unwrap();
        let a = named(&mut source, "A", None);
        source.insert(a, Tag {});
        source.set_component_enabled::<Health>(a, false).unwrap();
        let b = named(&mut source, "B", None);
        source.insert(b, Tag {});
        source.remove_static::<Health>(b);
        let scene = capture(&source, &[a, b]);

        let mut into = world();
        into.register_toggleable::<Health>().unwrap();
        into.require_static::<Tag, Health>().unwrap();
        let made = scene.spawn(&mut into).unwrap();
        assert_eq!(capture(&into, &made.roots), scene);
    }

    #[test]
    fn an_empty_scene_is_a_scene() {
        let mut world = world();
        let scene = capture(&world, &[]);
        assert!(scene.nodes.is_empty());
        assert_eq!(Scene::from_value(&scene.to_value()), Ok(scene.clone()));
        assert!(scene.spawn(&mut world).unwrap().roots.is_empty());
        #[cfg(feature = "dixscript")]
        assert_eq!(Scene::from_mdix(&scene.to_mdix()), Ok(scene));
    }

    #[test]
    fn many_things_of_one_name_get_numbers() {
        let mut world = world();
        let roots: Vec<Entity> = (0..1200).map(|_| named(&mut world, "Rock", None)).collect();
        let scene = capture(&world, &roots);
        assert_eq!(scene.nodes[0].id, "Rock");
        assert_eq!(scene.nodes[1].id, "Rock.001");
        assert_eq!(scene.nodes[1199].id, "Rock.1199");
    }

    #[test]
    fn a_prefab_is_still_one_tree() {
        let mut world = world();
        let roots = level(&mut world);
        let scene = capture(&world, &roots);
        assert!(matches!(
            Prefab::from_value(&scene.to_value()),
            Err(PrefabError::Invalid(_))
        ));
    }

    struct Folder(PathBuf);

    impl Folder {
        fn new() -> Self {
            static SERIAL: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "mid-scene-{}-{}",
                std::process::id(),
                SERIAL.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&dir);
            Self(dir)
        }

        fn project(&self) -> ProjectRoot {
            ProjectRoot::create(&self.0, &Project::new("game").unwrap()).unwrap()
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn path(text: &str) -> ProjectPath {
        ProjectPath::new(text).unwrap()
    }

    #[test]
    fn a_scene_file_must_be_named_as_one() {
        let folder = Folder::new();
        let project = folder.project();
        let scene = Scene {
            name: "s".into(),
            nodes: Vec::new(),
        };
        assert!(matches!(
            scene.save(&project, &path("scenes/a.mdix")),
            Err(StorageError::Invalid(_))
        ));
        assert!(Scene::default()
            .save(&project, &path("a.scene.mdix"))
            .is_err());
        assert!(!project.file(&path("a.scene.mdix")).exists());
    }

    #[cfg(feature = "dixscript")]
    #[test]
    fn save_then_load_then_save_gives_the_same_file() {
        let folder = Folder::new();
        let project = folder.project();
        let at = path("scenes/level.scene.mdix");

        let mut first = world();
        let roots = level(&mut first);
        let scene = capture(&first, &roots);
        scene.save(&project, &at).unwrap();
        let text = fs::read_to_string(project.file(&at)).unwrap();

        let loaded = Scene::load(&project, &at).unwrap();
        let mut second = world();
        let made = loaded.spawn(&mut second).unwrap();
        capture(&second, &made.roots).save(&project, &at).unwrap();
        assert_eq!(fs::read_to_string(project.file(&at)).unwrap(), text);
    }

    #[cfg(feature = "dixscript")]
    #[test]
    fn loading_what_is_not_a_scene_is_an_error() {
        let folder = Folder::new();
        let project = folder.project();
        let at = path("a.scene.mdix");
        assert!(matches!(
            Scene::load(&project, &at),
            Err(StorageError::Io { .. })
        ));
        for text in [
            "@DATA(\n  name = \"s\"\n  nodes = x y\n)\n",
            "@DATA(\n  name = \"s\"\n)\n",
            "@IMPORTS(\n  other from \"./other.mdix\"\n)\n@DATA(\n  name = \"s\"\n  nodes = []\n)\n",
        ] {
            fs::write(project.file(&at), text).unwrap();
            assert!(
                matches!(Scene::load(&project, &at), Err(StorageError::Invalid(_))),
                "{text}"
            );
            assert!(Prefab::from_mdix(text).is_err(), "{text}");
        }
    }
}
