// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "linked_tests.rs"
// ============================================================================
//! Prefabs that take from other prefabs, from spawning to applying: scenarios
//! and a random check against what an instance held.

use std::collections::{BTreeMap, HashMap};

use mid_ecs::{ClonePlan, Entity, World};
use mid_name::WorldNames;
use mid_reflect::Value;

use crate::live::Live;
use crate::testing::{world, Follow, Health, RawLink, Rng, Tag, Target};
use crate::{
    ApplyTo, Change, Prefab, PrefabError, PrefabInstance, PrefabLibrary, PrefabMember, Scene,
    Scope, Spawned, StaleKind, Unpack, WorldPrefabs,
};

const GUN: &str = r#"{"name":"Gun","nodes":[
    {"id":"Gun","components":[
        {"type":"mid_name::Name","value":{"name":"Gun"}},
        {"type":"test::Health","value":{"current":1,"max":10}}]},
    {"id":"Barrel","parent":"Gun","components":[
        {"type":"mid_name::Name","value":{"name":"Barrel"}},
        {"type":"test::Health","value":{"current":2,"max":20}},
        {"type":"test::Target","value":"Gun"}]}]}"#;

const TANK: &str = r#"{"name":"Tank","nodes":[
    {"id":"Tank","components":[
        {"type":"mid_name::Name","value":{"name":"Tank"}},
        {"type":"test::Health","value":{"current":100,"max":100}},
        {"type":"test::Target","value":"LeftGun/Barrel"}]},
    {"id":"Turret","parent":"Tank","components":[
        {"type":"mid_name::Name","value":{"name":"Turret"}}]},
    {"id":"LeftGun","parent":"Turret","prefab":"Gun","components":[
        {"type":"mid_name::Name","value":{"name":"LeftGun"}}]},
    {"id":"RightGun","parent":"Turret","prefab":"Gun","components":[
        {"type":"mid_name::Name","value":{"name":"RightGun"}}]}],
  "overrides":[{"node":"RightGun/Barrel","type":"test::Health","field":"current","value":7}]}"#;

const RED: &str = r#"{"name":"Red","base":"Tank",
  "overrides":[
    {"node":"Tank","type":"test::Health","field":"current","value":55},
    {"node":"LeftGun/Barrel","type":"test::Health","field":"max","value":33},
    {"node":"RightGun","remove":true},
    {"node":"Turret","type":"test::Tag"}],
  "nodes":[{"id":"Flag","parent":"Turret","components":[
    {"type":"mid_name::Name","value":{"name":"Flag"}}]}]}"#;

/// A variant of a variant, with a change at each depth.
const RUSTY: &str = r#"{"name":"Rusty","base":"Red",
  "overrides":[
    {"node":"LeftGun","type":"test::Health","field":"max","value":8},
    {"node":"Flag","type":"test::Tag"}],
  "nodes":[{"id":"Spare","parent":"LeftGun/Barrel","components":[
    {"type":"mid_name::Name","value":{"name":"Spare"}},
    {"type":"test::Target","value":"Turret"}]}]}"#;

/// Three prefabs deep, with a variant among the nested ones.
const DEPOT: &str = r#"{"name":"Depot","nodes":[
    {"id":"Depot","components":[{"type":"mid_name::Name","value":{"name":"Depot"}}]},
    {"id":"A","parent":"Depot","prefab":"Tank","components":[
        {"type":"mid_name::Name","value":{"name":"A"}}]},
    {"id":"B","parent":"Depot","prefab":"Rusty","components":[
        {"type":"mid_name::Name","value":{"name":"B"}}]}],
  "overrides":[
    {"node":"A/LeftGun/Barrel","type":"test::Health","field":"current","value":4},
    {"node":"B/Turret","type":"test::Tag","remove":true}]}"#;

fn add(world: &mut World, json: &str) {
    world.add_prefab(Prefab::from_json(json).unwrap()).unwrap();
}

/// A world holding `Gun`, `Tank`, its variant `Red`, `Red`'s variant `Rusty`
/// and `Depot`, which nests them.
fn garage() -> World {
    let mut world = world();
    world.register_toggleable::<Health>().unwrap();
    world.set_prefab_recording(true);
    for json in [GUN, TANK, RED, RUSTY, DEPOT] {
        add(&mut world, json);
    }
    world
}

fn spawn(world: &mut World, name: &str) -> Spawned {
    let spawned = world.spawn_prefab(name, None).unwrap();
    assert!(spawned.skipped.is_empty(), "{:?}", spawned.skipped);
    spawned
}

fn health(world: &World, entity: Entity) -> (i32, i32) {
    let h = world.get_static::<Health>(entity).expect("no Health");
    (h.current, h.max)
}

/// `insert_static` leaves a component that is there as it was.
fn set<T: Clone + PartialEq + std::fmt::Debug + 'static>(world: &mut World, entity: Entity, v: T) {
    match world.get_static_mut::<T>(entity) {
        Some(held) => *held = v.clone(),
        None => {
            world.insert_static(entity, v.clone());
        }
    }
    assert_eq!(world.get_static::<T>(entity), Some(&v));
}

fn set_health(world: &mut World, entity: Entity, current: i32, max: i32) {
    set(world, entity, Health { current, max });
}

fn target(world: &World, entity: Entity) -> Entity {
    world.get_static::<Target>(entity).expect("no Target").0
}

/// What a tree holds, by path of names, whatever the order of siblings and
/// whatever ids a capture would give. Handles are written as the path they
/// point at.
fn state(world: &World, root: Entity) -> BTreeMap<String, String> {
    let nodes = Prefab::capture(world, root, "state").unwrap().prefab.nodes;
    let registry = world.type_registry().unwrap();
    let plan = ClonePlan::new(registry);
    let live = Live::read(world, &plan, registry, &[root], false).unwrap();
    assert_eq!(live.entities.len(), nodes.len());

    let mut paths: HashMap<String, String> = HashMap::new();
    for (node, &entity) in nodes.iter().zip(&live.entities) {
        let path = match &node.parent {
            None => String::new(),
            Some(parent) => {
                let name = world.name_of(entity).expect("an unnamed entity");
                format!("{}/{name}", paths[parent])
            }
        };
        paths.insert(node.id.clone(), path);
    }
    fn relabel(value: &mut Value, paths: &HashMap<String, String>) {
        match value {
            Value::Str(s) => {
                if let Some(path) = paths.get(s) {
                    *s = format!("->{path}");
                }
            }
            Value::List(items) => items.iter_mut().for_each(|v| relabel(v, paths)),
            Value::Map(entries) => entries.iter_mut().for_each(|(_, v)| relabel(v, paths)),
            _ => {}
        }
    }
    let mut out = BTreeMap::new();
    for node in &nodes {
        let mut components = BTreeMap::new();
        for (name, value) in &node.components {
            let mut value = value.clone();
            // A name is text that may read like an id.
            if let Some(value) = value.as_mut().filter(|_| name != "mid_name::Name") {
                relabel(value, &paths);
            }
            components.insert(name.clone(), format!("{value:?}"));
        }
        let mut off = node.off.clone();
        off.sort();
        let mut removed = node.removed.clone();
        removed.sort();
        let text = format!("{components:?} off={off:?} removed={removed:?}");
        let path = paths[&node.id].clone();
        assert!(out.insert(path.clone(), text).is_none(), "two at `{path}`");
    }
    out
}

fn assert_unchanged(world: &World, root: Entity) {
    let changes = world.prefab_changes(root).unwrap();
    assert!(
        changes.is_empty(),
        "{:#?} {:?}",
        changes.overrides,
        changes.added
    );
}

#[test]
fn nested_prefabs_spawn_each_with_its_own_copy() {
    let mut world = garage();
    let tank = spawn(&mut world, "Tank");
    assert!(tank.stale.is_empty(), "{:?}", tank.stale);
    let at = |id: &str| tank.entity(id).unwrap_or_else(|| panic!("no {id}"));
    let (left, right) = (at("LeftGun"), at("RightGun"));
    let (lb, rb) = (at("LeftGun/Barrel"), at("RightGun/Barrel"));
    assert_eq!(tank.nodes.len(), 6);
    assert_eq!(world.parent(left), Some(at("Turret")));
    assert_eq!(world.parent(lb), Some(left));
    assert_eq!(health(&world, lb), (2, 20));
    assert_eq!(health(&world, rb), (7, 20));
    assert_eq!(target(&world, lb), left, "each copy points into itself");
    assert_eq!(target(&world, rb), right);
    assert_eq!(
        target(&world, tank.root),
        lb,
        "and the outer one into the copy"
    );
    assert_unchanged(&world, tank.root);
    assert_eq!(world.prefab_changes(lb).unwrap().root, tank.root);
}

#[test]
fn a_variant_changes_adds_and_removes() {
    let mut world = garage();
    let red = spawn(&mut world, "Red");
    assert!(red.stale.is_empty(), "{:?}", red.stale);
    let at = |id: &str| red.entity(id).unwrap_or_else(|| panic!("no {id}"));
    assert_eq!(red.entity("RightGun"), None);
    assert_eq!(red.entity("RightGun/Barrel"), None);
    assert_eq!(health(&world, red.root), (55, 100));
    assert_eq!(health(&world, at("LeftGun/Barrel")), (2, 33));
    assert!(world.get::<Tag>(at("Turret")).is_some());
    assert_eq!(world.parent(at("Flag")), Some(at("Turret")));
    assert_eq!(target(&world, red.root), at("LeftGun/Barrel"));
    assert_eq!(world.entity_count(), 5);
    assert_eq!(
        world.get::<PrefabMember>(at("Turret")).unwrap().prefab,
        "Red"
    );
    assert_unchanged(&world, red.root);
}

#[test]
fn what_no_longer_applies_is_skipped_and_reported() {
    let mut world = garage();
    add(&mut world, r#"{"name":"Gun","nodes":[{"id":"Gun"}]}"#);
    let tank = spawn(&mut world, "Tank");
    let kinds: Vec<(&str, &StaleKind)> = tank
        .stale
        .iter()
        .map(|s| (s.node.as_str(), &s.what))
        .collect();
    assert!(
        kinds.contains(&("RightGun/Barrel", &StaleKind::NoNode)),
        "{kinds:?}"
    );
    assert!(
        kinds
            .iter()
            .any(|(n, k)| *n == "Tank" && matches!(k, StaleKind::NoTarget { .. })),
        "{kinds:?}"
    );
    assert_eq!(target(&world, tank.root), Entity::dead());
    assert_unchanged(&world, tank.root);
    // The override is still in the file, and applies again with the barrel.
    add(&mut world, GUN);
    let again = spawn(&mut world, "Tank");
    assert!(again.stale.is_empty(), "{:?}", again.stale);
    assert_eq!(
        health(&world, again.entity("RightGun/Barrel").unwrap()),
        (7, 20)
    );
}

#[test]
fn changes_are_listed_and_reverted() {
    let mut world = garage();
    let fresh = spawn(&mut world, "Tank");
    let before = state(&world, fresh.root);
    let tank = spawn(&mut world, "Tank");
    let at = |id: &str| tank.entity(id).unwrap();
    let turret = at("Turret");

    set_health(&mut world, tank.root, 1, 100);
    world.insert(turret, Tag {});
    world.remove_static::<Target>(at("LeftGun/Barrel"));
    world.despawn(at("RightGun"));
    let extra = world.spawn_named("Extra").unwrap();
    world.set_parent(extra, turret).unwrap();

    let changes = world.prefab_changes(tank.root).unwrap();
    assert_eq!(changes.added, [extra]);
    let said: Vec<(&str, Option<&str>)> = changes
        .overrides
        .iter()
        .map(|o| (o.node.as_str(), o.change.component()))
        .collect();
    assert_eq!(said.len(), 4, "{:#?}", changes.overrides);
    assert!(said.contains(&("Tank", Some("test::Health"))));
    assert!(said.contains(&("Turret", Some("test::Tag"))));
    assert!(said.contains(&("LeftGun/Barrel", Some("test::Target"))));
    assert!(said.contains(&("RightGun", None)));
    assert!(changes.overrides.iter().any(|o| matches!(
        &o.change,
        Change::Field { path, value: Value::Int(1), .. } if path == "current"
    )));

    assert_eq!(world.revert_prefab(tank.root, &Scope::Instance), Ok(5));
    assert!(!world.is_alive(extra));
    assert_unchanged(&world, tank.root);
    assert_eq!(state(&world, tank.root), before);
}

#[test]
fn reverting_one_entity_or_component_leaves_the_rest() {
    let mut world = garage();
    let tank = spawn(&mut world, "Tank");
    let turret = tank.entity("Turret").unwrap();
    let lb = tank.entity("LeftGun/Barrel").unwrap();
    set_health(&mut world, tank.root, 1, 2);
    set(&mut world, tank.root, Target(turret));
    world.insert(turret, Tag {});

    let health_only = Scope::Component(tank.root, "test::Health".into());
    assert_eq!(world.revert_prefab(tank.root, &health_only), Ok(2));
    assert_eq!(health(&world, tank.root), (100, 100));
    assert_eq!(target(&world, tank.root), turret);
    assert!(world.get::<Tag>(turret).is_some());

    assert_eq!(
        world.revert_prefab(tank.root, &Scope::Entity(tank.root)),
        Ok(1)
    );
    assert_eq!(target(&world, tank.root), lb);
    assert!(world.get::<Tag>(turret).is_some());
    assert_eq!(world.revert_prefab(turret, &Scope::Entity(turret)), Ok(1));
    assert_unchanged(&world, tank.root);
}

#[test]
fn applying_to_the_prefab_itself() {
    let mut world = garage();
    let tank = spawn(&mut world, "Tank");
    let turret = tank.entity("Turret").unwrap();
    set_health(&mut world, tank.entity("LeftGun/Barrel").unwrap(), 9, 20);
    let extra = world.spawn_named("Extra").unwrap();
    world.set_parent(extra, turret).unwrap();
    set_health(&mut world, extra, 3, 3);
    set(&mut world, extra, Target(tank.entity("RightGun").unwrap()));
    let before = state(&world, tank.root);

    assert_eq!(
        world.apply_prefab(tank.root, &Scope::Instance, &ApplyTo::Own),
        Ok(2)
    );
    assert_unchanged(&world, tank.root);
    let again = spawn(&mut world, "Tank");
    assert_eq!(state(&world, again.root), before);
    let gun = spawn(&mut world, "Gun");
    assert_eq!(
        health(&world, gun.entity("Barrel").unwrap()),
        (2, 20),
        "the nested prefab is as it was"
    );
}

#[test]
fn applying_into_a_nested_prefab_clears_what_hid_it() {
    let mut world = garage();
    let tank = spawn(&mut world, "Tank");
    let rb = tank.entity("RightGun/Barrel").unwrap();
    set_health(&mut world, rb, 11, 20);
    assert_eq!(
        world.prefab_apply_targets(tank.root, &Scope::Instance),
        Ok(vec![ApplyTo::Own, ApplyTo::Nested("RightGun".into())])
    );
    let to = ApplyTo::Nested("RightGun".into());
    assert_eq!(world.apply_prefab(rb, &Scope::Instance, &to), Ok(1));
    assert_unchanged(&world, tank.root);

    let gun = spawn(&mut world, "Gun");
    assert_eq!(health(&world, gun.entity("Barrel").unwrap()), (11, 20));
    let again = spawn(&mut world, "Tank");
    for side in ["LeftGun/Barrel", "RightGun/Barrel"] {
        assert_eq!(
            health(&world, again.entity(side).unwrap()),
            (11, 20),
            "{side}"
        );
    }
}

#[test]
fn applying_to_the_base_of_a_variant() {
    let mut world = garage();
    let red = spawn(&mut world, "Red");
    // `current` is one the variant overrides, `max` one it does not.
    set_health(&mut world, red.root, 60, 200);
    let targets = world
        .prefab_apply_targets(red.root, &Scope::Instance)
        .unwrap();
    assert_eq!(targets, [ApplyTo::Own, ApplyTo::Base]);
    assert_eq!(
        world.apply_prefab(red.root, &Scope::Instance, &ApplyTo::Base),
        Ok(2)
    );
    assert_unchanged(&world, red.root);
    let tank = spawn(&mut world, "Tank");
    assert_eq!(health(&world, tank.root), (60, 200));
    let red = spawn(&mut world, "Red");
    assert_eq!(health(&world, red.root), (60, 200));
}

#[test]
fn unpacking_one_level_keeps_what_is_nested_as_instances() {
    let mut world = garage();
    let tank = spawn(&mut world, "Tank");
    let before = state(&world, tank.root);
    let (left, right) = (
        tank.entity("LeftGun").unwrap(),
        tank.entity("RightGun").unwrap(),
    );
    world.unpack_prefab(tank.root, Unpack::OneLevel).unwrap();
    assert_eq!(state(&world, tank.root), before);
    assert!(world.get::<PrefabInstance>(tank.root).is_none());
    assert!(world.get::<PrefabMember>(tank.root).is_none());
    for gun in [left, right] {
        assert_eq!(world.get::<PrefabInstance>(gun).unwrap().prefab, "Gun");
    }
    assert_unchanged(&world, left);
    // What the outer prefab changed is now the instance's own change.
    let changes = world.prefab_changes(right).unwrap();
    assert_eq!(changes.overrides.len(), 1, "{:#?}", changes.overrides);
    assert_eq!(changes.overrides[0].node, "Barrel");
}

#[test]
fn unpacking_a_variant_one_level_gives_an_instance_of_its_base() {
    let mut world = garage();
    let red = spawn(&mut world, "Red");
    let before = state(&world, red.root);
    world.unpack_prefab(red.root, Unpack::OneLevel).unwrap();
    assert_eq!(state(&world, red.root), before);
    let instance = world.get::<PrefabInstance>(red.root).unwrap();
    assert_eq!(instance.prefab, "Tank");
    let changes = world.prefab_changes(red.root).unwrap();
    assert_eq!(changes.added, [red.entity("Flag").unwrap()]);
    assert_eq!(changes.overrides.len(), 4, "{:#?}", changes.overrides);
    assert_eq!(world.revert_prefab(red.root, &Scope::Instance), Ok(5));
    let tank = spawn(&mut world, "Tank");
    assert_eq!(state(&world, red.root), state(&world, tank.root));
}

#[test]
fn unpacking_completely_leaves_no_marks() {
    let mut world = garage();
    let tank = spawn(&mut world, "Tank");
    let before = state(&world, tank.root);
    world.unpack_prefab(tank.root, Unpack::Completely).unwrap();
    assert_eq!(state(&world, tank.root), before);
    for &(_, entity) in &tank.nodes {
        assert!(world.get::<PrefabInstance>(entity).is_none());
        assert!(world.get::<PrefabMember>(entity).is_none());
    }
    assert!(world.prefab_changes(tank.root).is_err());
}

#[test]
fn capturing_keeps_a_placed_prefab_as_a_link() {
    let mut world = garage();
    let rig = world.spawn_named("Rig").unwrap();
    let gun = world.spawn_prefab("Gun", Some(rig)).unwrap();
    set_health(&mut world, gun.entity("Barrel").unwrap(), 5, 5);
    set(&mut world, rig, Target(gun.entity("Barrel").unwrap()));
    let before = state(&world, rig);

    world.capture_prefab_linked(rig, "Linked").unwrap();
    world.capture_prefab(rig, "Flat").unwrap();
    let library = world.prefabs().unwrap();
    let linked = library.get("Linked").unwrap();
    assert_eq!(linked.nodes.len(), 2, "{linked:#?}");
    assert_eq!(linked.nodes[1].prefab.as_ref().unwrap().name, "Gun");
    assert_eq!(linked.overrides.len(), 2, "{:#?}", linked.overrides);
    assert!(!library.get("Flat").unwrap().is_linked());
    assert_eq!(library.dependants("Gun"), ["Linked", "Tank"]);

    for name in ["Linked", "Flat"] {
        let copy = spawn(&mut world, name);
        assert_eq!(state(&world, copy.root), before, "{name}");
    }
}

#[test]
fn saving_an_instance_as_a_variant() {
    let mut world = garage();
    let tank = spawn(&mut world, "Tank");
    set_health(&mut world, tank.root, 8, 8);
    world.despawn(tank.entity("RightGun").unwrap());
    let extra = world.spawn_named("Extra").unwrap();
    world
        .set_parent(extra, tank.entity("Turret").unwrap())
        .unwrap();
    let before = state(&world, tank.root);

    world.save_prefab_variant(tank.root, "Mine").unwrap();
    let mine = world.prefabs().unwrap().get("Mine").unwrap();
    assert_eq!(mine.base.as_ref().unwrap().name, "Tank");
    assert_eq!(mine.nodes.len(), 1, "{mine:#?}");
    let copy = spawn(&mut world, "Mine");
    assert_eq!(state(&world, copy.root), before);
    // The instance it was saved from is now one of the variant.
    assert_eq!(
        world.get::<PrefabInstance>(tank.root).unwrap().prefab,
        "Mine"
    );
    assert_unchanged(&world, tank.root);
    assert_eq!(state(&world, tank.root), before);
}

/// A few edits of the kinds an instance can hold.
fn edit(world: &mut World, rng: &mut Rng, root: Entity, serial: &mut usize) {
    for _ in 0..1 + rng.below(6) {
        let all: Vec<Entity> = std::iter::once(root)
            .chain(world.descendants(root))
            .collect();
        let at = all[rng.below(all.len())];
        let other = all[rng.below(all.len())];
        match rng.below(9) {
            0 => {
                let n = rng.below(4) as i32;
                set_health(world, at, n, 20);
            }
            1 => {
                world.remove_static::<Health>(at);
            }
            2 => {
                set(world, at, Target(other));
            }
            3 => {
                world.remove_static::<Target>(at);
            }
            4 => {
                if world.get::<Tag>(at).is_some() {
                    world.remove::<Tag>(at);
                } else {
                    world.insert(at, Tag {});
                }
            }
            5 => {
                // Refused when there is no Health to switch.
                let _ = world.set_component_enabled::<Health>(at, rng.chance(50));
            }
            6 => {
                if at != root {
                    world.despawn(at);
                }
            }
            7 => {
                *serial += 1;
                let new = world.spawn_named(&format!("New{serial}")).unwrap();
                world.set_parent(new, at).unwrap();
                if rng.chance(50) {
                    set(world, new, Target(other));
                }
            }
            _ => {
                world.insert(
                    at,
                    Follow {
                        leader: Some(other),
                        buddies: vec![other, root],
                        speed: rng.below(3) as f32,
                    },
                );
            }
        }
    }
}

fn random_scope(world: &World, rng: &mut Rng, root: Entity) -> Scope {
    let all: Vec<Entity> = std::iter::once(root)
        .chain(world.descendants(root))
        .collect();
    let at = all[rng.below(all.len())];
    match rng.below(4) {
        0 => Scope::Entity(at),
        1 => {
            let names = ["test::Health", "test::Target", "test::Tag", "test::Follow"];
            Scope::Component(at, names[rng.below(names.len())].into())
        }
        _ => Scope::Instance,
    }
}

/// A single component of an added entity is refused, as it has nothing to go
/// back to.
fn refused(error: &PrefabError) -> bool {
    matches!(error, PrefabError::Invalid(why) if why.contains("added since spawning"))
}

/// After applying, the one thing that may remain is a handle to something the
/// chosen prefab has no node for.
fn only_unsayable_handles_left(
    world: &World,
    root: Entity,
    scope: &Scope,
    to: &ApplyTo,
    what: &str,
) {
    assert!(
        *to != ApplyTo::Own || *scope != Scope::Instance,
        "still to apply: {what}"
    );
    let holds_handles = |c: &str| c == "test::Target" || c == "test::Follow";
    fn points_out(value: &Value, at: &str) -> bool {
        match value {
            Value::Str(s) => s != at && !s.starts_with(&format!("{at}/")),
            Value::List(list) => list.iter().any(|v| points_out(v, at)),
            Value::Map(map) => map.iter().any(|(_, v)| points_out(v, at)),
            _ => false,
        }
    }
    match scope {
        Scope::Instance => {
            let left = world.prefab_changes(root).unwrap();
            assert!(left.added.is_empty(), "{what}: {left:#?}");
            for one in &left.overrides {
                let Change::Set {
                    component,
                    value: Some(value),
                } = &one.change
                else {
                    panic!("{what}: {left:#?}");
                };
                assert!(holds_handles(component), "{what}: {left:#?}");
                if let ApplyTo::Nested(at) = to {
                    assert!(points_out(value, at), "{what}: {left:#?}");
                }
            }
        }
        Scope::Component(_, component) => assert!(holds_handles(component), "{what}"),
        Scope::Entity(_) => {}
    }
}

#[test]
fn random_edits_survive_reverting_applying_and_saving() {
    let mut serial = 0;
    for seed in 0..1500 {
        let mut rng = Rng::new(seed);
        let mut world = garage();
        let name = ["Gun", "Tank", "Red", "Rusty", "Depot"][rng.below(5)];
        let fresh = spawn(&mut world, name);
        assert!(fresh.stale.is_empty(), "{name}: {:?}", fresh.stale);
        assert_unchanged(&world, fresh.root);
        let spawned = state(&world, fresh.root);
        let instance = spawn(&mut world, name);
        let root = instance.root;
        edit(&mut world, &mut rng, root, &mut serial);
        let edited = state(&world, root);
        let scope = random_scope(&world, &mut rng, root);
        let why = |what: &str| format!("seed {seed}, {name}, {scope:?}, {what}");

        match rng.below(3) {
            0 => {
                match world.revert_prefab(root, &scope) {
                    Ok(_) => {}
                    Err(e) if refused(&e) => continue,
                    Err(e) => panic!("{e}: {}", why("revert")),
                }
                // A node brought back has a new handle, so a scope that named
                // one of the old entities cannot be asked again.
                if scope == Scope::Instance {
                    assert_eq!(state(&world, root), spawned, "{}", why("revert"));
                }
                world.revert_prefab(root, &Scope::Instance).unwrap();
                assert_eq!(state(&world, root), spawned, "{}", why("revert all"));
                assert_unchanged(&world, root);
            }
            1 => {
                let targets = match world.prefab_apply_targets(root, &scope) {
                    Ok(targets) => targets,
                    Err(e) if refused(&e) => continue,
                    Err(e) => panic!("{e}: {}", why("targets")),
                };
                let Some(to) = targets.get(rng.below(targets.len().max(1))) else {
                    continue;
                };
                let what = why(&format!("apply {to:?}"));
                world
                    .apply_prefab(root, &scope, to)
                    .unwrap_or_else(|e| panic!("{e}: {what}"));
                assert_eq!(state(&world, root), edited, "{what}");
                if world.prefab_apply_targets(root, &scope) != Ok(Vec::new()) {
                    only_unsayable_handles_left(&world, root, &scope, to, &what);
                }
                // Every prefab still spawns.
                for other in ["Gun", "Tank", "Red", "Rusty", "Depot"] {
                    spawn(&mut world, other);
                }
                // What is left goes into the instance's own prefab, and that
                // then spawns what the instance holds. Not so where a change
                // went into a prefab used twice over: the other use has it
                // too, as it should.
                let used_once = *to == ApplyTo::Own || matches!(name, "Red" | "Rusty");
                world
                    .apply_prefab(root, &Scope::Instance, &ApplyTo::Own)
                    .unwrap_or_else(|e| panic!("{e}: then own, {what}"));
                assert_unchanged(&world, root);
                assert_eq!(state(&world, root), edited, "then own, {what}");
                let copy = spawn(&mut world, name);
                if used_once {
                    assert_eq!(state(&world, copy.root), edited, "then own, {what}");
                }
            }
            _ => {
                world
                    .save_prefab_variant(root, "Saved")
                    .unwrap_or_else(|e| panic!("{e}: {}", why("save")));
                let copy = spawn(&mut world, "Saved");
                assert_eq!(state(&world, copy.root), edited, "{}", why("save"));
                assert_eq!(state(&world, root), edited, "{}", why("save"));
                assert_unchanged(&world, root);
                // And it is the same prefab after being written and read.
                #[cfg(feature = "dixscript")]
                {
                    let saved = world.prefabs().unwrap().get("Saved").unwrap();
                    let text = saved.to_mdix();
                    let read = Prefab::from_mdix(&text)
                        .unwrap_or_else(|e| panic!("{e}: {}\n{text}", why("read")));
                    world.add_prefab(read).unwrap();
                    let copy = spawn(&mut world, "Saved");
                    assert_eq!(state(&world, copy.root), edited, "{}\n{text}", why("read"));
                }
            }
        }
    }
}

/// A handle the chosen prefab has no node for stays a change of the instance,
/// for its own prefab to take.
#[test]
fn a_handle_the_target_cannot_say_stays_a_change() {
    let mut world = garage();
    let red = spawn(&mut world, "Red");
    let turret = red.entity("Turret").unwrap();
    let flag = red.entity("Flag").unwrap();
    let added = world.spawn_child(turret).unwrap();
    world.set_name(added, "Added").unwrap();
    set(&mut world, added, Target(flag));

    world
        .apply_prefab(red.root, &Scope::Instance, &ApplyTo::Base)
        .unwrap();
    assert_eq!(target(&world, added), flag);
    let left = world.prefab_changes(red.root).unwrap();
    assert_eq!(left.overrides.len(), 1, "{left:#?}");
    assert!(left.added.is_empty(), "{left:#?}");
    // Tank has no Flag to point at.
    let tank = spawn(&mut world, "Tank");
    let copy = tank.entity("Added").unwrap();
    assert_eq!(target(&world, copy), Entity::dead());

    world
        .apply_prefab(red.root, &Scope::Instance, &ApplyTo::Own)
        .unwrap();
    assert!(world.prefab_changes(red.root).unwrap().is_empty());
    let again = spawn(&mut world, "Red");
    let copy = again.entity("Added").unwrap();
    assert_eq!(target(&world, copy), again.entity("Flag").unwrap());
}

#[test]
fn a_handle_out_of_a_nested_prefab_stays_a_change() {
    let mut world = garage();
    let tank = spawn(&mut world, "Tank");
    let barrel = tank.entity("LeftGun/Barrel").unwrap();
    let turret = tank.entity("Turret").unwrap();
    set(&mut world, barrel, Target(turret));
    set_health(&mut world, barrel, 9, 90);

    let into = ApplyTo::Nested("LeftGun".into());
    world
        .apply_prefab(tank.root, &Scope::Instance, &into)
        .unwrap();
    assert_eq!(target(&world, barrel), turret);
    let left = world.prefab_changes(tank.root).unwrap();
    assert_eq!(left.overrides.len(), 1, "{left:#?}");
    let gun = spawn(&mut world, "Gun");
    let copy = gun.entity("Barrel").unwrap();
    assert_eq!(target(&world, copy), Entity::dead());
    assert_eq!(health(&world, copy), (9, 90));

    world
        .apply_prefab(tank.root, &Scope::Instance, &ApplyTo::Own)
        .unwrap();
    assert!(world.prefab_changes(tank.root).unwrap().is_empty());
    let again = spawn(&mut world, "Tank");
    let copy = again.entity("LeftGun/Barrel").unwrap();
    assert_eq!(target(&world, copy), again.entity("Turret").unwrap());
}

/// What the outer prefab added under a nested one is not the nested one's.
#[test]
fn a_node_added_under_a_nested_prefab_cannot_be_applied_into_it() {
    let mut world = garage();
    let rusty = spawn(&mut world, "Rusty");
    let spare = rusty.entity("Spare").unwrap();
    set_health(&mut world, spare, 3, 3);
    let targets = world
        .prefab_apply_targets(rusty.root, &Scope::Instance)
        .unwrap();
    assert_eq!(targets, vec![ApplyTo::Own]);
}

/// Spawns a plain prefab `Rig` of a root with three named children, the root's
/// `RawLink` pointing at `B`.
fn rig(world: &mut World) -> Spawned {
    let root = world.spawn();
    world.set_name(root, "Rig").unwrap();
    let mut children = Vec::new();
    for name in ["A", "B", "C"] {
        let child = world.spawn_child(root).unwrap();
        world.set_name(child, name).unwrap();
        children.push(child);
    }
    set(world, root, RawLink(children[1].as_ffi()));
    let captured = Prefab::capture(world, root, "Rig").unwrap();
    world.add_prefab(captured.prefab).unwrap();
    spawn(world, "Rig")
}

fn link(world: &World, entity: Entity) -> Entity {
    Entity::from_ffi(world.get_static::<RawLink>(entity).expect("no RawLink").0)
}

#[test]
fn numbered_handles_still_point_right_after_applying() {
    for (remove, point_at) in [
        (Some("A"), "B"),
        (Some("A"), "C"),
        (None, "C"),
        (Some("C"), "A"),
    ] {
        let mut world = garage();
        let instance = rig(&mut world);
        let what = format!("remove {remove:?}, point at {point_at}");
        let at = instance.entity(point_at).unwrap();
        set(&mut world, instance.root, RawLink(at.as_ffi()));
        if let Some(remove) = remove {
            let gone = instance.entity(remove).unwrap();
            world.despawn(gone);
        }
        let added = world.spawn_child(instance.root).unwrap();
        world.set_name(added, "D").unwrap();
        set(&mut world, added, RawLink(at.as_ffi()));

        world
            .apply_prefab(instance.root, &Scope::Instance, &ApplyTo::Own)
            .unwrap();
        let left = world.prefab_changes(instance.root).unwrap();
        assert!(left.is_empty(), "{what}: {left:#?}");
        let again = spawn(&mut world, "Rig");
        let wanted = again.entity(point_at).unwrap();
        assert_eq!(link(&world, again.root), wanted, "{what}");
        assert_eq!(link(&world, again.entity("D").unwrap()), wanted, "{what}");
    }
}

#[test]
fn an_instance_in_a_saved_scene_can_still_be_listed_and_reverted() {
    let mut world = garage();
    let tank = spawn(&mut world, "Tank");
    set_health(&mut world, tank.root, 1, 100);
    let before = world.prefab_changes(tank.root).unwrap().overrides;
    assert_eq!(before.len(), 1);
    let captured = Scene::capture(&world, &[tank.root], "level").unwrap();
    assert!(captured.unregistered.is_empty());
    let scene = Scene::from_value(&captured.scene.to_value()).unwrap();
    #[cfg(feature = "dixscript")]
    let scene = Scene::from_mdix(&scene.to_mdix()).unwrap();

    let mut later = garage();
    let loaded = scene.spawn(&mut later).unwrap();
    assert!(loaded.skipped.is_empty(), "{:?}", loaded.skipped);
    let root = loaded.roots[0];
    assert_eq!(later.prefab_changes(root).unwrap().overrides, before);
    assert_eq!(later.revert_prefab(root, &Scope::Instance).unwrap(), 1);
    assert_eq!(health(&later, root), (100, 100));
    assert_unchanged(&later, root);
}

#[test]
fn a_reference_to_a_prefab_that_was_made_again_says_so() {
    let mut library = PrefabLibrary::default();
    library.insert(Prefab::from_json(GUN).unwrap()).unwrap();
    library.insert(Prefab::from_json(TANK).unwrap()).unwrap();
    library.remove("Gun");
    let mut world = world();
    let said = |library: &PrefabLibrary, world: &mut World| {
        library.spawn(world, "Tank", None).unwrap_err().to_string()
    };
    assert_eq!(
        said(&library, &mut world),
        "there is no prefab called `Gun`"
    );
    library.insert(Prefab::from_json(GUN).unwrap()).unwrap();
    let why = said(&library, &mut world);
    assert!(why.contains("built from another `Gun`"), "{why}");
    assert_eq!(world.entity_count(), 0);
}

#[test]
fn unpacking_one_level_leaves_a_prefab_placed_on_the_instance_as_it_is() {
    let mut world = garage();
    let tank = spawn(&mut world, "Tank");
    let extra = world.spawn_prefab("Gun", Some(tank.root)).unwrap();
    world.unpack_prefab(tank.root, Unpack::OneLevel).unwrap();
    assert!(world.get::<PrefabMember>(tank.root).is_none());
    for &(_, entity) in &extra.nodes {
        assert!(world.get::<PrefabMember>(entity).is_some());
    }
    assert_eq!(
        world.get::<PrefabInstance>(extra.root).unwrap().prefab,
        "Gun"
    );
    assert_unchanged(&world, extra.root);
}

#[test]
fn a_library_records_only_once_told_to() {
    let mut library = PrefabLibrary::default();
    library.insert(Prefab::from_json(GUN).unwrap()).unwrap();
    assert!(!library.is_recording());
    let mut world = world();
    let before = library.spawn(&mut world, "Gun", None).unwrap();
    assert!(world.get::<PrefabInstance>(before.root).is_none());
    assert!(world.get::<PrefabMember>(before.root).is_some());
    let why = world.prefab_changes(before.root).unwrap_err().to_string();
    assert!(why.contains("while recording was on"), "{why}");

    library.set_recording(true);
    assert!(library.is_recording());
    let after = library.spawn(&mut world, "Gun", None).unwrap();
    assert!(world.get::<PrefabInstance>(after.root).is_some());
    assert!(world.prefab_changes(after.root).unwrap().is_empty());
    // It counts for what is spawned afterwards.
    assert!(world.prefab_changes(before.root).is_err());

    library.set_recording(false);
    let last = library.spawn(&mut world, "Gun", None).unwrap();
    assert!(world.get::<PrefabInstance>(last.root).is_none());
}

#[test]
fn turning_recording_on_in_a_world_makes_its_library() {
    let mut world = world();
    assert!(world.prefabs().is_none());
    world.set_prefab_recording(true);
    assert!(world.prefabs().unwrap().is_recording());
    add(&mut world, GUN);
    let gun = spawn(&mut world, "Gun");
    assert!(world.get::<PrefabInstance>(gun.root).is_some());
    // A prefab that is not in the library goes by the same switch.
    let loose = Prefab::from_json(GUN)
        .unwrap()
        .spawn(&mut world, None)
        .unwrap();
    assert!(world.get::<PrefabInstance>(loose.root).is_some());
    world.set_prefab_recording(false);
    let unrecorded = spawn(&mut world, "Gun");
    assert!(world.get::<PrefabInstance>(unrecorded.root).is_none());
}

#[test]
fn removing_the_last_nested_prefab_drops_overrides_that_have_nothing_left_to_change() {
    let mut world = garage();
    // The override names a node that was never there.
    add(
        &mut world,
        r#"{"name":"Rack","nodes":[
            {"id":"Rack","components":[]},
            {"id":"Only","parent":"Rack","prefab":"Gun","components":[
                {"type":"mid_name::Name","value":{"name":"Only"}}]}],
          "overrides":[{"node":"Gone","type":"test::Tag"}]}"#,
    );
    let rack = spawn(&mut world, "Rack");
    assert_eq!(rack.stale.len(), 1, "{:?}", rack.stale);
    world.despawn(rack.entity("Only").unwrap());
    world
        .apply_prefab(rack.root, &Scope::Instance, &ApplyTo::Own)
        .unwrap();
    assert!(spawn(&mut world, "Rack").stale.is_empty());
}

#[test]
fn without_a_record_a_placed_prefab_is_copied_and_there_is_nothing_to_unpack() {
    let mut world = world();
    add(&mut world, GUN);
    let rig = world.spawn_named("Rig").unwrap();
    let gun = world.spawn_prefab("Gun", Some(rig)).unwrap();
    world.capture_prefab_linked(rig, "rig").unwrap();
    let kept = world.prefabs().unwrap().get("rig").unwrap().to_json();
    assert!(kept.contains("Barrel"), "copied in: {kept}");
    assert!(!kept.contains(r#""prefab""#), "not a link: {kept}");
    assert!(matches!(
        world.unpack_prefab(gun.root, Unpack::OneLevel),
        Err(PrefabError::NotAnInstance(_))
    ));
}
