// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "tests/"
// ============================================================================
//! The prefab methods over the wire: what they keep, what they spawn and what
//! they refuse.

use mid_ecs::reflect::register_component;
use mid_ecs::{Entity, World};
use mid_name::WorldNames;
use mid_reflect::{impl_reflect_newtype, Value};

use super::{id, keys, registry, Fixture, Health, Mood};
use crate::{code, Session};

/// A component that holds an entity.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Link(Entity);
impl_reflect_newtype!("test::Link" => Link(Entity));

/// The usual test world, with `Link` registered as well.
fn fixture() -> Fixture {
    let mut f = Fixture::new();
    let mut r = registry();
    register_component::<Link>(&mut r).unwrap();
    f.world.set_type_registry(r);
    f
}

/// A root called `Tank` with a child called `Gun` that points back at it.
fn tank(f: &mut Fixture) -> (Entity, Entity) {
    let root = f.named("Tank", None);
    let gun = f.named("Gun", Some(root));
    f.world.insert_static(gun, Link(root));
    f.world.insert(gun, Mood(4));
    (root, gun)
}

fn entity_in(result: &Value, key: &str) -> Entity {
    Entity::from_ffi(result.get(key).unwrap().as_u64().unwrap())
}

fn names(f: &mut Fixture) -> Value {
    f.ok("world.list_prefabs", "{}")
        .get("prefabs")
        .unwrap()
        .clone()
}

#[test]
fn a_captured_prefab_is_kept_returned_and_spawned() {
    let mut f = fixture();
    let (root, gun) = tank(&mut f);
    f.world.insert(gun, 9u64);
    let captured = f.ok("world.capture_prefab", r#"{"entity":"Tank","name":"tank"}"#);
    assert_eq!(keys(&captured), ["prefab", "mdix", "left_out"]);
    assert_eq!(
        captured.get("left_out").unwrap().to_json(),
        r#"[{"node":"Gun","count":1}]"#
    );
    let mdix = captured.get("mdix").unwrap().as_str().unwrap();
    assert!(mdix.contains("name = \"tank\""), "{mdix}");
    assert_eq!(names(&mut f).to_json(), r#"["tank"]"#);

    let kept = f.ok("world.get_prefab", r#"{"name":"tank"}"#);
    assert_eq!(kept.get("prefab"), captured.get("prefab"));
    assert_eq!(kept.get("mdix"), captured.get("mdix"));

    let holder = f.world.spawn();
    let spawned = f.ok(
        "world.spawn_prefab",
        &format!(r#"{{"name":"tank","parent":{}}}"#, id(holder)),
    );
    assert_eq!(keys(&spawned), ["entity", "nodes", "skipped"]);
    let copy = entity_in(&spawned, "entity");
    assert_ne!(copy, root);
    assert_eq!(f.world.parent(copy), Some(holder));
    let nodes = spawned.get("nodes").unwrap().as_list().unwrap();
    assert_eq!(nodes.len(), 2);
    assert_eq!(nodes[1].get("id"), Some(&Value::from("Gun")));
    let barrel = entity_in(&nodes[1], "entity");
    assert_eq!(f.world.name_of(barrel), Some("Gun"));
    assert_eq!(f.world.get_static::<Link>(barrel), Some(&Link(copy)));
    assert_eq!(f.world.get::<Mood>(barrel), Some(&Mood(4)));
    assert!(spawned
        .get("skipped")
        .unwrap()
        .as_list()
        .unwrap()
        .is_empty());

    assert_eq!(
        f.ok("world.remove_prefab", r#"{"name":"tank"}"#),
        Value::Null
    );
    assert_eq!(names(&mut f).to_json(), "[]");
    assert!(f.world.is_alive(copy), "what was spawned stays");
}

#[test]
fn a_prefab_given_as_json_is_added_or_spawned_without_being_kept() {
    let mut f = fixture();
    let json = r#"{"name":"crate","nodes":[{"id":"a","components":[{"type":"test::Health","value":{"current":3,"max":5}}]}]}"#;

    let spawned = f.ok("world.spawn_prefab", &format!(r#"{{"prefab":{json}}}"#));
    let entity = entity_in(&spawned, "entity");
    assert_eq!(
        f.world.get_static::<Health>(entity),
        Some(&Health { current: 3, max: 5 })
    );
    assert_eq!(names(&mut f).to_json(), "[]");

    let params = format!(r#"{{"prefab":{json}}}"#);
    assert_eq!(
        f.ok("world.add_prefab", &params).to_json(),
        r#"{"name":"crate","replaced":false}"#
    );
    assert_eq!(
        f.ok("world.add_prefab", &params).to_json(),
        r#"{"name":"crate","replaced":true}"#
    );
    f.ok("world.spawn_prefab", r#"{"name":"crate"}"#);
}

#[test]
fn refusals_have_their_codes_and_spawn_nothing() {
    let mut f = fixture();
    let (root, _) = tank(&mut f);
    let count = f.world.entity_count();
    let gone = f.world.spawn();
    f.world.despawn(gone);

    let one = |components: &str| {
        format!(r#"{{"prefab":{{"name":"p","nodes":[{{"id":"a","components":[{components}]}}]}}}}"#)
    };
    for (method, params, expected) in [
        (
            "world.spawn_prefab",
            r#"{"name":"none"}"#.to_string(),
            code::NOT_PRESENT,
        ),
        (
            "world.get_prefab",
            r#"{"name":"none"}"#.to_string(),
            code::NOT_PRESENT,
        ),
        (
            "world.remove_prefab",
            r#"{"name":"none"}"#.to_string(),
            code::NOT_PRESENT,
        ),
        ("world.spawn_prefab", "{}".to_string(), code::INVALID_PARAMS),
        (
            "world.spawn_prefab",
            r#"{"name":"a","prefab":{}}"#.to_string(),
            code::INVALID_PARAMS,
        ),
        (
            "world.spawn_prefab",
            one(r#"{"type":"test::Nope"}"#),
            code::UNKNOWN_TYPE,
        ),
        (
            "world.spawn_prefab",
            one(r#"{"type":"test::Health","value":1}"#),
            code::BAD_VALUE,
        ),
        (
            "world.add_prefab",
            r#"{"prefab":{"name":"p","nodes":[]}}"#.to_string(),
            code::BAD_VALUE,
        ),
        (
            "world.add_prefab",
            r#"{"prefab":{"name":"p","base":"q","nodes":[{"id":"a"}]}}"#.to_string(),
            code::REFUSED,
        ),
        (
            "world.capture_prefab",
            format!(r#"{{"entity":{},"name":"p"}}"#, id(gone)),
            code::ENTITY_NOT_ALIVE,
        ),
        (
            "world.capture_prefab",
            format!(r#"{{"entity":{},"name":""}}"#, id(root)),
            code::BAD_VALUE,
        ),
    ] {
        assert_eq!(f.code(method, &params), expected, "{method} {params}");
    }
    f.ok(
        "world.capture_prefab",
        &format!(r#"{{"entity":{},"name":"tank"}}"#, id(root)),
    );
    assert_eq!(
        f.code(
            "world.spawn_prefab",
            &format!(r#"{{"name":"tank","parent":{}}}"#, id(gone))
        ),
        code::ENTITY_NOT_ALIVE
    );
    assert_eq!(f.world.entity_count(), count);
    assert_eq!(names(&mut f).to_json(), r#"["tank"]"#);
}

#[test]
fn a_type_the_world_keeps_in_the_other_storage_is_refused_and_not_a_panic() {
    let mut f = fixture();
    let entity = f.world.spawn();
    // The registry says `Health` is a Core component.
    f.world.insert(entity, Health { current: 1, max: 1 });
    let params = r#"{"prefab":{"name":"p","nodes":[{"id":"a","components":[{"type":"test::Health","value":{"current":1,"max":1}}]}]}}"#;
    assert_eq!(f.code("world.spawn_prefab", params), code::REFUSED);
}

#[test]
fn a_world_without_a_registry_says_so() {
    let mut world = World::new();
    world.spawn();
    let mut session = Session::new();
    for request in [
        r#"{"jsonrpc":"2.0","id":1,"method":"world.capture_prefab","params":{"entity":4294967296,"name":"p"}}"#,
        r#"{"jsonrpc":"2.0","id":1,"method":"world.spawn_prefab","params":{"prefab":{"name":"p","nodes":[{"id":"a"}]}}}"#,
    ] {
        let reply = session.handle(&mut world, request).unwrap();
        assert!(reply.contains(&code::NO_REGISTRY.to_string()), "{reply}");
    }
    assert_eq!(world.entity_count(), 1);
}
