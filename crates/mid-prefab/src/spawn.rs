// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "spawn.rs"
// ============================================================================
//! [`Prefab::spawn`]: data made into entities. The data is worked out first
//! (`resolve.rs`), checked whole, and only then spawned.

use std::collections::HashMap;

use mid_ecs::{
    described_handle, ClonePlan, DescribedEntity, Entity, EntityMapper, GlobalTransform,
    GlobalTransformLWC, HandleVisitor, ReflectComponent, SkipReason, World,
};
use mid_name::Name;
use mid_reflect::{Reflect, ReflectError, TypeRegistry, Value};

use crate::capture::DERIVED;
use crate::library::{PrefabLibrary, WorldPrefabs};
use crate::live::{Live, Terms};
use crate::member::{PrefabInstance, PrefabMember};
use crate::prefab::{Node, Prefab, PrefabError};
use crate::record::{Record, Seen};
use crate::resolve::{resolve, Level, Source, Stale, Types};

/// What [`Prefab::spawn`] made.
#[derive(Debug, Clone, PartialEq)]
pub struct Spawned {
    /// The entity of the root node.
    pub root: Entity,
    /// Each node's id and its entity, in the prefab's order.
    pub nodes: Vec<(String, Entity)>,
    /// What could not be written, as the node's id and the reason. Empty when
    /// all of it was.
    pub skipped: Vec<(String, SkipReason)>,
    /// What the prefab says that no longer has anything to apply to, because
    /// a prefab it takes from has changed. Empty when all of it applies.
    pub stale: Vec<Stale>,
}

impl Spawned {
    /// The entity made for the node `id`.
    #[must_use]
    pub fn entity(&self, id: &str) -> Option<Entity> {
        self.nodes
            .iter()
            .find(|(node, _)| node == id)
            .map(|&(_, entity)| entity)
    }
}

/// A prefab with what it takes from others put in: what spawning it would
/// make, as data.
#[derive(Debug, Clone, PartialEq)]
pub struct Flattened {
    /// Every node by address, parents first. None of them places a prefab.
    pub nodes: Vec<Node>,
    /// As [`Spawned::stale`].
    pub stale: Vec<Stale>,
}

/// Turns the node ids in a value into the handles of the set being spawned.
struct FromIds<'a> {
    index: &'a HashMap<&'a str, usize>,
    /// The first id that names no node.
    unknown: Option<String>,
}

impl EntityMapper for FromIds<'_> {
    fn map_entity(&mut self, entity: Entity) -> Entity {
        entity
    }
}

impl HandleVisitor for FromIds<'_> {
    fn visit(&mut self, value: &mut Value) -> Result<(), ReflectError> {
        let handle = match value {
            Value::Str(id) => match self.index.get(id.as_str()) {
                Some(&i) => described_handle(i),
                None => {
                    self.unknown.get_or_insert_with(|| id.clone());
                    Entity::dead()
                }
            },
            // Only ids point at things. A number written by hand could
            // otherwise land on a node by accident.
            Value::Int(_) | Value::UInt(_) => Entity::dead(),
            // Not a handle at all: left for the type to refuse.
            _ => return Ok(()),
        };
        *value = handle.to_value();
        Ok(())
    }

    fn mapper(&mut self) -> &mut dyn EntityMapper {
        self
    }
}

/// The hierarchy is said by `parent`, never by a component.
const HIERARCHY: [&str; 3] = [
    "mid_ecs::ChildOf",
    "mid_ecs::Children",
    "mid_ecs::InheritedDisabled",
];

/// What a component listed without a value is given.
fn default_value(name: &str) -> Value {
    if name == DERIVED[0] {
        GlobalTransform::default().to_value()
    } else if name == DERIVED[1] {
        GlobalTransformLWC::default().to_value()
    } else {
        // A marker: a struct with no fields.
        Value::Map(Vec::new())
    }
}

fn is_component(registry: &TypeRegistry, name: &str) -> bool {
    registry
        .get(name)
        .is_some_and(|r| r.data::<ReflectComponent>().is_some())
}

/// Checks one node against the registry and turns it into what `mid-ecs`
/// spawns.
fn describe(
    node: &Node,
    plan: &ClonePlan,
    registry: &TypeRegistry,
    index: &HashMap<&str, usize>,
) -> Result<DescribedEntity, PrefabError> {
    let unknown = |component: &str| PrefabError::UnknownComponent {
        node: node.id.clone(),
        component: component.to_string(),
    };
    let mut components = Vec::with_capacity(node.components.len());
    for (name, value) in &node.components {
        if HIERARCHY.contains(&name.as_str()) {
            return Err(PrefabError::Invalid(format!(
                "node `{}` lists `{name}`, which `parent` says instead",
                node.id
            )));
        }
        if !is_component(registry, name) {
            return Err(unknown(name));
        }
        let bad = |message: String| PrefabError::BadValue {
            node: node.id.clone(),
            component: name.clone(),
            message,
        };
        let value = match value {
            Some(value) => {
                let mut value = value.clone();
                let mut visitor = FromIds {
                    index,
                    unknown: None,
                };
                plan.schema()
                    .visit_named(name, &mut value, &mut visitor)
                    .map_err(|e| bad(e.to_string()))?;
                if let Some(id) = visitor.unknown {
                    return Err(bad(format!("no node is called `{id}`")));
                }
                value
            }
            None => default_value(name),
        };
        // Build it once to find a bad value while nothing has been spawned.
        registry
            .construct(name, &value)
            .map_err(|e| bad(e.to_string()))?;
        components.push((name.clone(), value));
    }
    if let Some(name) = node.removed.iter().find(|n| !is_component(registry, n)) {
        return Err(unknown(name));
    }
    Ok(DescribedEntity {
        components,
        off: node.off.clone(),
        parent: node.parent.as_deref().and_then(|p| index.get(p).copied()),
        without: node.removed.clone(),
        unregistered: 0,
    })
}

/// What [`make_nodes`] made.
pub(crate) struct Made {
    /// Each node's id and its entity, in node order.
    pub(crate) nodes: Vec<(String, Entity)>,
    /// What could not be written.
    pub(crate) skipped: Vec<(String, SkipReason)>,
}

/// A parent that was given has to be alive.
fn check_parent(world: &World, parent: Option<Entity>) -> Result<(), PrefabError> {
    match parent.filter(|&p| !world.is_alive(p)) {
        Some(parent) => Err(PrefabError::NotAlive(parent)),
        None => Ok(()),
    }
}

/// Checks every node against the registry and turns them into what `mid-ecs`
/// spawns.
fn describe_all(
    nodes: &[Node],
    plan: &ClonePlan,
    registry: &TypeRegistry,
) -> Result<Vec<DescribedEntity>, PrefabError> {
    let index: HashMap<&str, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, node)| (node.id.as_str(), i))
        .collect();
    nodes
        .iter()
        .map(|node| describe(node, plan, registry, &index))
        .collect()
}

/// Spawns described nodes, `ids[i]` being what node `i` is called.
fn build(
    world: &mut World,
    plan: &ClonePlan,
    set: &[DescribedEntity],
    ids: &[&str],
    parent: Option<Entity>,
) -> Result<Made, PrefabError> {
    // A name added by reflection does not mark itself (`mid-name`).
    world.mark_structural::<Name>();
    let report = world
        .spawn_described(plan, set, parent)
        .map_err(|_| PrefabError::NotAlive(parent.unwrap_or_else(Entity::dead)))?;

    let nodes: Vec<(String, Entity)> = ids
        .iter()
        .enumerate()
        .filter_map(|(i, id)| Some((id.to_string(), report.copy_of(described_handle(i))?)))
        .collect();
    // The report names what it was given by node number.
    let skipped = report
        .skipped
        .into_iter()
        .filter_map(|skip| {
            let node = (0..ids.len()).find(|&i| described_handle(i) == skip.source)?;
            Some((ids[node].to_string(), skip.reason))
        })
        .collect();
    Ok(Made { nodes, skipped })
}

/// Checks every node against the registry, then makes them all, the roots under `parent`. On an
/// error nothing was spawned. The nodes must have passed `check_nodes`.
pub(crate) fn make_nodes(
    world: &mut World,
    nodes: &[Node],
    parent: Option<Entity>,
) -> Result<Made, PrefabError> {
    check_parent(world, parent)?;
    let (plan, set) = {
        let registry = world.type_registry().ok_or(PrefabError::NoRegistry)?;
        let plan = ClonePlan::new(registry);
        let set = describe_all(nodes, &plan, registry)?;
        (plan, set)
    };
    let ids: Vec<&str> = nodes.iter().map(|node| node.id.as_str()).collect();
    build(world, &plan, &set, &ids, parent)
}

/// A prefab worked out and checked, ready to spawn.
pub(crate) struct Prepared {
    plan: ClonePlan,
    /// `None` for a prefab that takes nothing from another: its own nodes are
    /// then the whole of it, and are not copied.
    level: Option<Level>,
    /// The address of each node.
    ids: Vec<String>,
    set: Vec<DescribedEntity>,
    source: Source,
    parent: Option<Entity>,
    /// Whether to keep what was spawned on the root.
    record: bool,
}

/// Everything that can refuse the prefab, without touching the world.
pub(crate) fn prepare(
    prefab: &Prefab,
    world: &World,
    library: Option<&PrefabLibrary>,
    parent: Option<Entity>,
) -> Result<Prepared, PrefabError> {
    prefab.validate()?;
    check_parent(world, parent)?;
    let registry = world.type_registry().ok_or(PrefabError::NoRegistry)?;
    let plan = ClonePlan::new(registry);
    let types = Types {
        plan: &plan,
        registry,
    };
    let level = match prefab.is_linked() {
        true => Some(resolve(prefab, library, types)?),
        false => None,
    };
    let (ids, set) = {
        let taken: Vec<Node>;
        let nodes = match &level {
            Some(level) => {
                taken = level.nodes.iter().map(|n| n.to_node()).collect();
                &taken
            }
            None => &prefab.nodes,
        };
        let ids = nodes.iter().map(|n| n.id.clone()).collect();
        (ids, describe_all(nodes, &plan, registry)?)
    };
    Ok(Prepared {
        plan,
        set,
        ids,
        level,
        source: Source {
            name: prefab.name.clone(),
            id: prefab.id,
        },
        parent,
        record: library.is_some_and(PrefabLibrary::is_recording),
    })
}

/// Spawns what was prepared.
pub(crate) fn commit(world: &mut World, ready: Prepared) -> Result<Spawned, PrefabError> {
    let Prepared {
        plan,
        level,
        ids,
        set,
        source,
        parent,
        record,
    } = ready;
    let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
    let Made { nodes, skipped } = build(world, &plan, &set, &ids, parent)?;
    for (id, entity) in &nodes {
        world.insert(
            *entity,
            PrefabMember {
                prefab: source.name.clone(),
                node: id.clone(),
            },
        );
    }
    // A hook may have despawned it already; the handle says so itself.
    let root = nodes.first().map_or_else(Entity::dead, |&(_, e)| e);
    if record && world.is_alive(root) {
        let record = spawned_record(world, &plan, level.as_ref(), source, root, &nodes)?;
        world.insert(root, PrefabInstance::of(&record));
    }
    Ok(Spawned {
        root,
        nodes,
        skipped,
        stale: level.map(|level| level.stale).unwrap_or_default(),
    })
}

/// What has just been spawned, read back.
fn spawned_record(
    world: &World,
    plan: &ClonePlan,
    level: Option<&Level>,
    source: Source,
    root: Entity,
    nodes: &[(String, Entity)],
) -> Result<Record, PrefabError> {
    let registry = world.type_registry().ok_or(PrefabError::NoRegistry)?;
    let types = Types { plan, registry };
    let live = Live::read(world, plan, registry, &[root], false)?;
    let addresses: HashMap<Entity, &str> = nodes.iter().map(|(a, e)| (*e, a.as_str())).collect();
    // What a hook hung below the instance is not part of it.
    let own: Vec<usize> = (0..live.entities.len())
        .filter(|&i| addresses.contains_key(&live.entities[i]))
        .collect();
    let position: HashMap<Entity, usize> = own
        .iter()
        .enumerate()
        .map(|(at, &i)| (live.entities[i], at))
        .collect();

    let handle = |e: Entity| match addresses.get(&e) {
        Some(address) => Value::Str(address.to_string()),
        None => Entity::dead().to_value(),
    };
    let number = |e: Entity| {
        position
            .get(&e)
            .map_or_else(Entity::dead, |&at| described_handle(at))
    };
    let terms = Terms {
        handle: &handle,
        number: &number,
    };
    let captured = own
        .iter()
        .map(|&i| {
            let entity = live.entities[i];
            let parent = live.described[i]
                .parent
                .and_then(|p| addresses.get(&live.entities[p]))
                .map(|a| a.to_string());
            let address = addresses[&entity].to_string();
            live.node(plan, i, address, parent, &terms)
        })
        .collect::<Result<Vec<_>, _>>()?;

    let (mut links, mut base) = (Vec::new(), None);
    if let Some(level) = level {
        let seen = Seen::new(&captured, level);
        for (at, source, sub) in &level.links {
            links.push((at.clone(), seen.pure(sub, source, Some(at), types)?));
        }
        if let Some((source, of)) = &level.base {
            base = Some(Box::new(seen.pure(of, source, None, types)?));
        }
    }
    Ok(Record {
        source,
        nodes: captured,
        links,
        base,
    })
}

impl Prefab {
    /// Makes the prefab's entities, the root as a child of `parent` if one is
    /// given. A variant and nested prefabs are taken from the world's
    /// [`PrefabLibrary`].
    ///
    /// Everything is checked first, so on an error nothing was spawned. A
    /// component that another requires, and that a node neither lists nor
    /// lists as removed, is added with its default. Every entity made gets a
    /// [`PrefabMember`], and the root a [`PrefabInstance`] if the library is
    /// recording ([`PrefabLibrary::set_recording`]).
    ///
    /// # Errors
    /// [`PrefabError`]: a prefab that is not well formed, one it names that is
    /// not there, a component name or value the registry refuses, no registry,
    /// or a dead `parent`.
    pub fn spawn(&self, world: &mut World, parent: Option<Entity>) -> Result<Spawned, PrefabError> {
        let ready = prepare(self, world, world.prefabs(), parent)?;
        commit(world, ready)
    }

    /// What spawning from `library` would make, without spawning it.
    ///
    /// # Errors
    /// As [`Prefab::spawn_from`].
    pub fn flatten(
        &self,
        world: &World,
        library: Option<&PrefabLibrary>,
    ) -> Result<Flattened, PrefabError> {
        let ready = prepare(self, world, library, None)?;
        Ok(match ready.level {
            Some(level) => Flattened {
                nodes: level.nodes.iter().map(|n| n.to_node()).collect(),
                stale: level.stale,
            },
            None => Flattened {
                nodes: self.nodes.clone(),
                stale: Vec::new(),
            },
        })
    }

    /// [`Prefab::spawn`] taking other prefabs from `library` and not from the
    /// world.
    ///
    /// # Errors
    /// As [`Prefab::spawn`].
    pub fn spawn_from(
        &self,
        world: &mut World,
        library: &PrefabLibrary,
        parent: Option<Entity>,
    ) -> Result<Spawned, PrefabError> {
        let ready = prepare(self, world, Some(library), parent)?;
        commit(world, ready)
    }
}

#[cfg(test)]
mod tests {
    use mid_ecs::LocalTransform;
    use mid_name::WorldNames;

    use super::*;
    use crate::testing::{world, Follow, Health, RawLink, Rng, Stats, Tag, Target};

    fn prefab(json: &str) -> Prefab {
        Prefab::from_json(json).unwrap()
    }

    /// Spawning must fail, and leave no entity behind.
    fn refused(world: &mut World, json: &str) -> PrefabError {
        let before = world.entity_count();
        let error = prefab(json).spawn(world, None).unwrap_err();
        assert_eq!(world.entity_count(), before, "{json}");
        error
    }

    #[test]
    fn a_spawned_tree_holds_what_was_captured() {
        let mut world = world();
        world.register_toggleable::<Health>().unwrap();
        let root = world.spawn_named("Tank").unwrap();
        let gun = world.spawn_named("Gun").unwrap();
        world.set_parent(gun, root).unwrap();
        world.insert_static(root, Health { current: 7, max: 9 });
        world.set_component_enabled::<Health>(root, false).unwrap();
        world.insert_static(gun, Target(root));
        world.insert(
            root,
            Follow {
                leader: Some(gun),
                buddies: vec![gun, root],
                speed: 1.5,
            },
        );
        world.insert_static(root, RawLink(gun.as_ffi()));

        let made = Prefab::capture(&world, root, "Tank").unwrap().prefab;
        let spawned = made.spawn(&mut world, None).unwrap();
        assert!(spawned.skipped.is_empty(), "{:?}", spawned.skipped);
        let (tank, barrel) = (spawned.root, spawned.entity("Gun").unwrap());
        assert_ne!(tank, root);
        assert_eq!(world.name_of(barrel), Some("Gun"));
        assert_eq!(world.parent(barrel), Some(tank));
        assert_eq!(world.parent(tank), None);
        assert_eq!(
            world.get_static::<Health>(tank),
            Some(&Health { current: 7, max: 9 })
        );
        assert_eq!(
            world.is_component_enabled::<Health>(tank),
            Some(false),
            "switched off stays switched off"
        );
        // Handles point inside the new copy, not at the original.
        assert_eq!(world.get_static::<Target>(barrel), Some(&Target(tank)));
        let follow = world.get::<Follow>(tank).unwrap();
        assert_eq!(follow.leader, Some(barrel));
        assert_eq!(follow.buddies, [barrel, tank]);
        assert_eq!(
            world.get_static::<RawLink>(tank),
            Some(&RawLink(barrel.as_ffi()))
        );
        assert_eq!(
            world.get::<PrefabMember>(barrel),
            Some(&PrefabMember {
                prefab: "Tank".into(),
                node: "Gun".into()
            })
        );
        // And the copy reads back as the same prefab.
        let again = Prefab::capture(&world, tank, "Tank").unwrap().prefab;
        assert_eq!(again, made);
    }

    #[test]
    fn the_root_goes_under_the_parent_given() {
        let mut world = world();
        let parent = world.spawn();
        let spawned = prefab(r#"{"name":"p","nodes":[{"id":"a"},{"id":"b","parent":"a"}]}"#)
            .spawn(&mut world, Some(parent))
            .unwrap();
        assert_eq!(world.parent(spawned.root), Some(parent));
        assert_eq!(world.children(parent), [spawned.root]);
        assert_eq!(
            world.parent(spawned.entity("b").unwrap()),
            Some(spawned.root)
        );
        assert!(spawned.entity("c").is_none());
    }

    #[test]
    fn a_name_spawned_this_way_cannot_be_switched_off() {
        let mut world = world();
        prefab(
            r#"{"name":"p","nodes":[{"id":"a","components":[{"type":"mid_name::Name","value":{"name":"x"}}]}]}"#,
        )
        .spawn(&mut world, None)
        .unwrap();
        assert!(world.register_toggleable::<Name>().is_err());
    }

    #[test]
    fn required_components_are_filled_unless_removed() {
        let mut world = world();
        world.require_static::<Tag, Health>().unwrap();
        let spawned = prefab(
            r#"{"name":"p","nodes":[
                {"id":"a","components":[{"type":"test::Tag"}]},
                {"id":"b","parent":"a","removed":["test::Health"],"components":[{"type":"test::Tag"}]},
                {"id":"c","parent":"a","components":[
                    {"type":"test::Tag"},
                    {"type":"test::Health","value":{"current":1,"max":2}}
                ]}
            ]}"#,
        )
        .spawn(&mut world, None)
        .unwrap();
        let health = |id: &str| {
            world
                .get_static::<Health>(spawned.entity(id).unwrap())
                .copied()
        };
        assert_eq!(health("a"), Some(Health::default()));
        assert_eq!(health("b"), None);
        assert_eq!(health("c"), Some(Health { current: 1, max: 2 }));
    }

    #[test]
    fn a_component_without_a_value_is_the_default() {
        let mut world = world();
        let spawned = prefab(
            r#"{"name":"p","nodes":[{"id":"a","components":[
                {"type":"test::Tag"},
                {"type":"mid_ecs::GlobalTransform"},
                {"type":"mid_ecs::GlobalTransformLWC"}
            ]}]}"#,
        )
        .spawn(&mut world, None)
        .unwrap();
        assert!(world.get::<Tag>(spawned.root).is_some());
        assert_eq!(
            world.get_static::<GlobalTransform>(spawned.root),
            Some(&GlobalTransform::default())
        );
        assert!(world
            .get_static::<GlobalTransformLWC>(spawned.root)
            .is_some());
    }

    #[test]
    fn transforms_are_computed_after_spawning() {
        let mut world = world();
        let root = world.spawn();
        let child = world.spawn();
        world.set_parent(child, root).unwrap();
        for (entity, x) in [(root, 1.0), (child, 2.0)] {
            let mut local = LocalTransform::IDENTITY;
            local.translation.x = x;
            world.insert_static(entity, local);
            world.insert_static(entity, GlobalTransform::default());
        }
        let made = Prefab::capture(&world, root, "p").unwrap().prefab;
        let spawned = made.spawn(&mut world, None).unwrap();
        world.propagate_transforms();
        let child = spawned.nodes[1].1;
        let global = world.get_static::<GlobalTransform>(child).unwrap();
        assert_eq!(global.0.translation.x, 3.0);
    }

    #[test]
    fn every_refusal_leaves_the_world_as_it_was() {
        let mut world = world();
        let good = r#"{"type":"test::Health","value":{"current":1,"max":2}}"#;
        let with = |bad: &str| {
            format!(
                r#"{{"name":"p","nodes":[{{"id":"a","components":[{good}]}},{{"id":"b","parent":"a","components":[{bad}]}}]}}"#
            )
        };

        let unknown = refused(&mut world, &with(r#"{"type":"test::Nope"}"#));
        assert_eq!(
            unknown,
            PrefabError::UnknownComponent {
                node: "b".into(),
                component: "test::Nope".into()
            }
        );
        // A registered type that is not a component.
        assert!(matches!(
            refused(&mut world, &with(r#"{"type":"mid_ecs::Entity","value":0}"#)),
            PrefabError::UnknownComponent { .. }
        ));
        for bad in [
            r#"{"type":"test::Health","value":{"current":1}}"#,
            r#"{"type":"test::Health","value":{"current":1,"max":2,"mox":3}}"#,
            r#"{"type":"test::Health","value":"full"}"#,
            // A missing value is an empty struct, which this is not.
            r#"{"type":"test::Health"}"#,
        ] {
            assert!(
                matches!(
                    refused(&mut world, &with(bad)),
                    PrefabError::BadValue { .. }
                ),
                "{bad}"
            );
        }
        let lost = refused(&mut world, &with(r#"{"type":"test::Target","value":"c"}"#));
        assert!(lost.to_string().contains("no node is called `c`"), "{lost}");
        for name in HIERARCHY {
            let bad = format!(r#"{{"type":"{name}","value":0}}"#);
            assert!(
                matches!(refused(&mut world, &with(&bad)), PrefabError::Invalid(_)),
                "{name}"
            );
        }
        assert!(matches!(
            refused(
                &mut world,
                r#"{"name":"p","nodes":[{"id":"a","removed":["test::Nope"]}]}"#
            ),
            PrefabError::UnknownComponent { .. }
        ));

        let gone = world.spawn();
        world.despawn(gone);
        let one = prefab(r#"{"name":"p","nodes":[{"id":"a"}]}"#);
        assert_eq!(
            one.spawn(&mut world, Some(gone)),
            Err(PrefabError::NotAlive(gone))
        );
        assert_eq!(
            one.spawn(&mut World::new(), None),
            Err(PrefabError::NoRegistry)
        );
        let mut broken = one;
        broken.nodes[0].parent = Some("a".into());
        assert!(matches!(
            broken.spawn(&mut world, None),
            Err(PrefabError::Invalid(_))
        ));
        assert_eq!(world.entity_count(), 0);
    }

    #[test]
    fn a_number_in_a_handle_field_points_at_nothing() {
        let mut world = world();
        // Even the number the engine uses for the first node.
        for number in [0, described_handle(0).as_ffi(), 7] {
            let json = format!(
                r#"{{"name":"p","nodes":[{{"id":"a","components":[{{"type":"test::Target","value":{number}}}]}}]}}"#
            );
            let spawned = prefab(&json).spawn(&mut world, None).unwrap();
            assert_eq!(
                world.get_static::<Target>(spawned.root),
                Some(&Target(Entity::dead())),
                "{number}"
            );
        }
        assert!(matches!(
            refused(
                &mut world,
                r#"{"name":"p","nodes":[{"id":"a","components":[{"type":"test::Target","value":true}]}]}"#
            ),
            PrefabError::BadValue { .. }
        ));
    }

    /// One random tree with every kind of test component.
    fn random_tree(world: &mut World, rng: &mut Rng) -> Entity {
        let count = 1 + rng.below(8);
        let mut entities = vec![world.spawn()];
        for _ in 1..count {
            let child = world.spawn();
            let parent = entities[rng.below(entities.len())];
            world.set_parent(child, parent).unwrap();
            entities.push(child);
        }
        let outside = world.spawn();
        let any = |rng: &mut Rng, entities: &[Entity]| {
            if rng.chance(20) {
                outside
            } else {
                entities[rng.below(entities.len())]
            }
        };
        const TEXT: [&str; 7] = ["", "a", "Gun", "Gun.001", "x/y", "true", "say \"hi\"\n"];
        for i in 0..entities.len() {
            let entity = entities[i];
            if rng.chance(70) {
                let name = TEXT[rng.below(TEXT.len())];
                if !name.is_empty() {
                    world.set_name(entity, name).unwrap();
                }
            }
            if rng.chance(50) {
                let health = Health {
                    current: rng.next() as i32,
                    max: rng.below(100) as i32,
                };
                world.insert_static(entity, health);
                if rng.chance(30) {
                    world
                        .set_component_enabled::<Health>(entity, false)
                        .unwrap();
                }
            }
            if rng.chance(30) {
                world.insert(entity, Tag {});
                // What `Tag` pulls in is sometimes taken away again.
                if rng.chance(30) {
                    world.remove_static::<Health>(entity);
                }
            }
            if rng.chance(30) {
                let target = any(rng, &entities);
                world.insert_static(entity, Target(target));
            }
            if rng.chance(30) {
                let follow = Follow {
                    leader: rng.chance(50).then(|| any(rng, &entities)),
                    buddies: (0..rng.below(3)).map(|_| any(rng, &entities)).collect(),
                    speed: rng.below(1000) as f32 / 8.0,
                };
                world.insert(entity, follow);
            }
            if rng.chance(30) {
                let stats = Stats {
                    title: TEXT[rng.below(TEXT.len())].to_string(),
                    ratio: f64::from(rng.next() as i32) / 1024.0,
                    big: if rng.chance(50) {
                        u64::MAX - rng.next() % 9
                    } else {
                        rng.next() % 9
                    },
                    values: (0..rng.below(4)).map(|_| rng.next() as i64).collect(),
                };
                world.insert(entity, stats);
            }
            if rng.chance(15) {
                let link = any(rng, &entities);
                world.insert_static(entity, RawLink(link.as_ffi()));
            }
            if rng.chance(50) {
                let mut local = LocalTransform::IDENTITY;
                local.translation.x = rng.below(100) as f32 - 50.0;
                world.insert_static(entity, local);
                world.insert_static(entity, GlobalTransform::default());
            }
        }
        entities[0]
    }

    #[test]
    fn random_trees_survive_capture_text_and_spawn() {
        let mut nodes = 0;
        for seed in 0..600 {
            let mut rng = Rng::new(seed);
            let mut world = world();
            world.register_toggleable::<Health>().unwrap();
            world.require_static::<Tag, Health>().unwrap();
            let root = random_tree(&mut world, &mut rng);
            let made = Prefab::capture(&world, root, "p").unwrap().prefab;
            nodes += made.nodes.len();

            #[cfg(feature = "dixscript")]
            let read = {
                let text = made.to_mdix();
                let read =
                    Prefab::from_mdix(&text).unwrap_or_else(|e| panic!("{seed}: {e}\n{text}"));
                assert_eq!(read.to_mdix(), text, "seed {seed}");
                read
            };
            #[cfg(not(feature = "dixscript"))]
            let read = Prefab::from_json(&made.to_json()).unwrap();

            // Into a world that never saw the original.
            let mut other = crate::testing::world();
            other.register_toggleable::<Health>().unwrap();
            other.require_static::<Tag, Health>().unwrap();
            let spawned = read.spawn(&mut other, None).unwrap();
            assert!(
                spawned.skipped.is_empty(),
                "seed {seed}: {:?}",
                spawned.skipped
            );
            let again = Prefab::capture(&other, spawned.root, "p").unwrap().prefab;
            // `RawLink` is kept as the number of a place in the tree, so it
            // compares like everything else.
            assert_eq!(again, made, "seed {seed}");
        }
        assert!(nodes > 2000, "{nodes}");
    }
}

#[cfg(test)]
mod tests_disabled {
    use super::*;
    use crate::testing::world;

    #[test]
    fn a_disabled_tree_comes_back_disabled_the_same_way() {
        for which in [0, 1, 2] {
            let mut world = world();
            let root = world.spawn();
            let child = world.spawn();
            let grandchild = world.spawn();
            world.set_parent(child, root).unwrap();
            world.set_parent(grandchild, child).unwrap();
            let tree = [root, child, grandchild];
            world.set_disabled(tree[which], true);

            let made = Prefab::capture(&world, root, "p").unwrap().prefab;
            let spawned = made.spawn(&mut world, None).unwrap();
            assert!(spawned.skipped.is_empty(), "{:?}", spawned.skipped);
            for (i, &(_, entity)) in spawned.nodes.iter().enumerate() {
                assert_eq!(world.is_disabled(entity), i == which, "{which} {i}");
                assert_eq!(
                    world.is_effectively_disabled(entity),
                    i >= which,
                    "{which} {i}"
                );
            }
            // Under a disabled parent, and captured from below one.
            let again = Prefab::capture(&world, spawned.nodes[1].1, "p")
                .unwrap()
                .prefab;
            let copy = again.spawn(&mut world, None).unwrap();
            assert_eq!(
                world.is_effectively_disabled(copy.root),
                which == 1,
                "{which}"
            );
        }
    }
}
