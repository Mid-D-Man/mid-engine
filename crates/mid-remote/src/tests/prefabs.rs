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
    assert_eq!(keys(&spawned), ["entity", "nodes", "skipped", "stale"]);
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
            r#"{"prefab":{"format_version":2,"name":"p","nodes":[{"id":"a"}]}}"#.to_string(),
            code::REFUSED,
        ),
        (
            "world.spawn_prefab",
            r#"{"prefab":{"name":"p","base":"q"}}"#.to_string(),
            code::NOT_PRESENT,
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

    // Nor when it comes in through a nested prefab or a base.
    f.ok("world.add_prefab", params);
    let nesting =
        r#"{"prefab":{"name":"n","nodes":[{"id":"a"},{"id":"b","parent":"a","prefab":"p"}]}}"#;
    assert_eq!(f.code("world.spawn_prefab", nesting), code::REFUSED);
    let variant = r#"{"prefab":{"name":"v","base":"p"}}"#;
    assert_eq!(f.code("world.spawn_prefab", variant), code::REFUSED);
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

/// A `tank` that links a `gun` with a `Barrel`, and one spawned copy: its
/// root, gun and barrel.
fn linked(f: &mut Fixture) -> (Entity, Entity, Entity) {
    f.ok("world.set_prefab_recording", r#"{"on":true}"#);
    let gun = f.named("Gun", None);
    f.named("Barrel", Some(gun));
    f.ok("world.capture_prefab", r#"{"entity":"Gun","name":"gun"}"#);
    f.world.despawn(gun);
    let tank = f.named("Tank", None);
    f.ok(
        "world.spawn_prefab",
        &format!(r#"{{"name":"gun","parent":{}}}"#, id(tank)),
    );
    let captured = f.ok(
        "world.capture_prefab",
        r#"{"entity":"Tank","name":"tank","keep_links":true}"#,
    );
    let text = captured.get("prefab").unwrap().to_json();
    assert!(text.contains(r#""prefab":{"id":"#), "a link: {text}");
    assert!(!text.contains("Barrel"), "not a copy: {text}");
    f.world.despawn(tank);

    let spawned = f.ok("world.spawn_prefab", r#"{"name":"tank"}"#);
    let root = entity_in(&spawned, "entity");
    let nodes = spawned.get("nodes").unwrap().as_list().unwrap();
    let node = |wanted: &str| {
        let found = nodes
            .iter()
            .find(|n| n.get("id").unwrap().as_str() == Some(wanted));
        entity_in(found.expect(wanted), "entity")
    };
    (root, node("Gun"), node("Gun/Barrel"))
}

fn changed_nodes(f: &mut Fixture, entity: Entity) -> Vec<String> {
    let changes = f.ok(
        "world.prefab_changes",
        &format!(r#"{{"entity":{}}}"#, id(entity)),
    );
    let list = changes.get("overrides").unwrap().as_list().unwrap();
    list.iter()
        .map(|o| o.get("node").unwrap().as_str().unwrap().to_string())
        .collect()
}

#[test]
fn an_instance_is_listed_reverted_applied_saved_and_unpacked() {
    let mut f = fixture();
    let (root, gun, barrel) = linked(&mut f);
    let changes = f.ok(
        "world.prefab_changes",
        &format!(r#"{{"entity":{}}}"#, id(barrel)),
    );
    assert_eq!(
        keys(&changes),
        ["root", "prefab", "overrides", "added", "nodes"]
    );
    assert_eq!(entity_in(&changes, "root"), root);
    assert_eq!(changes.get("prefab"), Some(&Value::from("tank")));
    assert_eq!(changed_nodes(&mut f, root), [] as [&str; 0]);

    f.world.set_name(barrel, "Muzzle").unwrap();
    assert_eq!(changed_nodes(&mut f, root), ["Gun/Barrel"]);
    let one = format!(r#"{{"entity":{},"scope":"entity"}}"#, id(barrel));
    assert_eq!(
        f.ok("world.prefab_apply_targets", &one).to_json(),
        r#"{"targets":[{"to":"own"},{"to":"nested","at":"Gun"}]}"#
    );
    let named = format!(
        r#"{{"entity":{},"scope":"component","component":"mid_name::Name"}}"#,
        id(barrel)
    );
    // A change elsewhere, which the scope of one component leaves alone.
    f.world.set_name(gun, "Cannon").unwrap();
    assert_eq!(
        f.ok("world.revert_prefab", &named).to_json(),
        r#"{"reverted":1}"#
    );
    assert_eq!(f.world.name_of(barrel), Some("Barrel"));
    assert_eq!(f.world.name_of(gun), Some("Cannon"));
    let cannon = format!(r#"{{"entity":{},"scope":"entity"}}"#, id(gun));
    assert_eq!(
        f.ok("world.revert_prefab", &cannon).to_json(),
        r#"{"reverted":1}"#
    );
    assert_eq!(f.world.name_of(gun), Some("Gun"));

    f.world.set_name(barrel, "Muzzle").unwrap();
    let into_gun = format!(r#"{{"entity":{},"into":"nested","at":"Gun"}}"#, id(root));
    assert_eq!(
        f.ok("world.apply_prefab", &into_gun).to_json(),
        r#"{"applied":1}"#
    );
    let gun_text = f.ok("world.get_prefab", r#"{"name":"gun"}"#);
    assert!(gun_text.get("prefab").unwrap().to_json().contains("Muzzle"));
    assert_eq!(changed_nodes(&mut f, root), [] as [&str; 0]);

    f.world.despawn(barrel);
    let save = format!(r#"{{"entity":{},"name":"stubby"}}"#, id(root));
    let saved = f.ok("world.save_prefab_variant", &save);
    assert_eq!(keys(&saved), ["prefab", "mdix"]);
    let base = saved.get("prefab").unwrap().get("base").unwrap();
    assert_eq!(base.get("name"), Some(&Value::from("tank")));
    assert_eq!(names(&mut f).to_json(), r#"["gun","stubby","tank"]"#);

    let whole = format!(r#"{{"entity":{}}}"#, id(root));
    assert_eq!(f.ok("world.unpack_prefab", &whole), Value::Null);
    let changes = f.ok("world.prefab_changes", &whole);
    assert_eq!(changes.get("prefab"), Some(&Value::from("tank")));
    let all = format!(r#"{{"entity":{},"completely":true}}"#, id(root));
    assert_eq!(f.ok("world.unpack_prefab", &all), Value::Null);
    assert_eq!(f.code("world.prefab_changes", &whole), code::NOT_PRESENT);

    let stale = f.ok(
        "world.spawn_prefab",
        r#"{"prefab":{"name":"s","base":"tank","overrides":[{"node":"gone","remove":true}]}}"#,
    );
    let listed = stale.get("stale").unwrap().as_list().unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].get("node"), Some(&Value::from("gone")));
}

#[test]
fn only_what_is_spawned_while_recording_can_be_compared() {
    let mut f = fixture();
    let _ = tank(&mut f);
    f.ok("world.capture_prefab", r#"{"entity":"Tank","name":"tank"}"#);
    let spawn = |f: &mut Fixture| {
        let spawned = f.ok("world.spawn_prefab", r#"{"name":"tank"}"#);
        format!(r#"{{"entity":{}}}"#, id(entity_in(&spawned, "entity")))
    };
    let before = spawn(&mut f);
    assert_eq!(f.code("world.prefab_changes", &before), code::NOT_PRESENT);

    let on = f.ok("world.set_prefab_recording", r#"{"on":true}"#);
    assert_eq!(on.to_json(), r#"{"recording":true}"#);
    let after = spawn(&mut f);
    f.ok("world.prefab_changes", &after);
    assert_eq!(f.code("world.prefab_changes", &before), code::NOT_PRESENT);

    f.ok("world.set_prefab_recording", r#"{"on":false}"#);
    let last = spawn(&mut f);
    assert_eq!(f.code("world.prefab_changes", &last), code::NOT_PRESENT);
    for params in ["{}", r#"{"on":1}"#] {
        assert_eq!(
            f.code("world.set_prefab_recording", params),
            code::INVALID_PARAMS,
            "{params}"
        );
    }
}

#[test]
fn instance_methods_refuse_what_they_cannot_read() {
    let mut f = fixture();
    let (root, ..) = linked(&mut f);
    let plain = f.world.spawn();
    let gone = f.world.spawn();
    f.world.despawn(gone);
    let count = f.world.entity_count();

    let methods = [
        "world.prefab_changes",
        "world.revert_prefab",
        "world.prefab_apply_targets",
        "world.apply_prefab",
        "world.unpack_prefab",
        "world.save_prefab_variant",
    ];
    for method in methods {
        for (entity, expected) in [(gone, code::ENTITY_NOT_ALIVE), (plain, code::NOT_PRESENT)] {
            let name = if method.ends_with("variant") {
                r#","name":"x""#
            } else {
                ""
            };
            let params = format!(r#"{{"entity":{}{name}}}"#, id(entity));
            assert_eq!(f.code(method, &params), expected, "{method} {params}");
        }
    }

    for (method, extra, expected) in [
        (
            "world.revert_prefab",
            r#""scope":"nope""#,
            code::INVALID_PARAMS,
        ),
        ("world.revert_prefab", r#""scope":1"#, code::INVALID_PARAMS),
        (
            "world.revert_prefab",
            r#""scope":"component""#,
            code::INVALID_PARAMS,
        ),
        (
            "world.revert_prefab",
            r#""component":"mid_name::Name""#,
            code::INVALID_PARAMS,
        ),
        (
            "world.apply_prefab",
            r#""into":"nested""#,
            code::INVALID_PARAMS,
        ),
        ("world.apply_prefab", r#""at":"Gun""#, code::INVALID_PARAMS),
        (
            "world.apply_prefab",
            r#""into":"elsewhere""#,
            code::INVALID_PARAMS,
        ),
        (
            "world.unpack_prefab",
            r#""completely":"yes""#,
            code::INVALID_PARAMS,
        ),
        (
            "world.save_prefab_variant",
            r#""name":"tank""#,
            code::BAD_VALUE,
        ),
    ] {
        let params = format!(r#"{{"entity":{},{extra}}}"#, id(root));
        assert_eq!(f.code(method, &params), expected, "{method} {params}");
    }
    assert_eq!(f.world.entity_count(), count);

    // A target that cannot take the change is refused, and nothing moves.
    f.world.set_name(root, "Moved").unwrap();
    let placement = format!(r#"{{"entity":{}}}"#, id(root));
    assert_eq!(
        f.ok("world.apply_prefab", &placement).to_json(),
        r#"{"applied":0}"#,
        "the root's name is where it was put"
    );
    let extra = f.named("Extra", Some(root));
    let wrong = format!(r#"{{"entity":{},"into":"base"}}"#, id(extra));
    assert_eq!(f.code("world.apply_prefab", &wrong), code::BAD_VALUE);
    assert_eq!(changed_nodes(&mut f, root), [] as [&str; 0]);
    f.ok("world.remove_prefab", r#"{"name":"tank"}"#);
    assert_eq!(f.code("world.apply_prefab", &placement), code::NOT_PRESENT);
    assert_eq!(
        f.ok("world.revert_prefab", &placement).to_json(),
        r#"{"reverted":1}"#,
        "the added one goes"
    );
    assert!(!f.world.is_alive(extra));
}
