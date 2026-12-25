// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "tests/components.rs"
// ============================================================================
//! Entities and their components: schema, stats, queries and every read and
//! write.

use mid_ecs::{ChildOf, Children, World};
use mid_reflect::Value;

use super::{id, json, keys, Fixture, Health, Hidden, Locked, Mood, Nick, Speed};
use crate::{code, Session};

// ── schema and stats ────────────────────────────────────────────────────────

#[test]
fn schema_describes_every_type_and_what_it_can_be_used_as() {
    let mut f = Fixture::new();
    let schema = f.ok("registry.schema", "{}");
    assert_eq!(
        schema.get("test::Health").unwrap(),
        &json(
            r#"{"kind":"struct","fields":[{"name":"current","type":"u32"},{"name":"max","type":"u32"}],
                "component":"core","resource":false}"#
        )
    );
    assert_eq!(
        schema.get("test::Mood").unwrap().get("component"),
        Some(&Value::from("shell"))
    );
    let score = schema.get("test::Score").unwrap();
    assert_eq!(score.get("component"), Some(&Value::Null));
    assert_eq!(score.get("resource"), Some(&Value::Bool(true)));
    let plain = schema.get("test::Plain").unwrap();
    assert_eq!(plain.get("component"), Some(&Value::Null));
    assert_eq!(plain.get("resource"), Some(&Value::Bool(false)));
}

#[test]
fn stats_use_registered_names_and_fall_back_to_rust_names() {
    let mut f = Fixture::new();
    let a = f.healthy(1);
    f.world.insert_static(a, Hidden);
    f.world.insert(a, Mood(1));
    f.world.insert_resource(super::Score { points: 1 });
    f.world.increment_change_tick();

    let stats = f.ok("world.stats", "{}");
    let expected_keys = [
        "tick",
        "entities",
        "archetypes",
        "shell",
        "observers",
        "resources",
    ];
    assert_eq!(keys(&stats), expected_keys);
    assert_eq!(stats.get("observers"), Some(&json("0")));
    f.world
        .add_observer(|_on: mid_ecs::observer::On<mid_ecs::observer::Add<Mood>>| {});
    let after = f.ok("world.stats", "{}");
    assert_eq!(after.get("observers"), Some(&json("1")));
    assert_eq!(
        stats.get("tick").unwrap().as_u64(),
        Some(u64::from(f.world.change_tick().get()))
    );
    assert_eq!(stats.get("entities"), Some(&json("1")));
    let archetypes = stats.get("archetypes").unwrap().as_list().unwrap();
    let held = archetypes
        .iter()
        .find(|a| a.get("rows") == Some(&json("1")))
        .unwrap();
    let names: Vec<&str> = held
        .get("components")
        .unwrap()
        .as_list()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap())
        .collect();
    assert_eq!(names.len(), 2);
    assert!(names.contains(&"test::Health"), "{names:?}");
    assert!(
        names.iter().any(|n| n.ends_with("tests::Hidden")),
        "{names:?}"
    );
    assert_eq!(
        stats.get("shell").unwrap(),
        &json(r#"[{"name":"test::Mood","entities":1}]"#)
    );
    assert_eq!(stats.get("resources").unwrap(), &json(r#"["test::Score"]"#));
}

#[test]
fn stats_need_no_registry() {
    let mut world = World::new();
    world.spawn();
    let reply = Session::new()
        .handle(
            &mut world,
            r#"{"jsonrpc":"2.0","id":1,"method":"world.stats"}"#,
        )
        .unwrap();
    assert!(reply.contains(r#""entities":1"#), "{reply}");
}

#[test]
fn every_method_that_goes_by_name_needs_a_registry() {
    let mut world = World::new();
    let e = world.spawn();
    let mut f = Fixture {
        world,
        session: Session::new(),
    };
    let e = id(e);
    for (method, params) in [
        ("registry.schema", "{}".to_string()),
        ("world.query", "{}".to_string()),
        ("world.get_components", format!(r#"{{"entity":{e}}}"#)),
        ("world.list_components", "{}".to_string()),
        (
            "world.insert_components",
            format!(r#"{{"entity":{e},"components":{{"a":1}}}}"#),
        ),
        (
            "world.remove_components",
            format!(r#"{{"entity":{e},"components":["a"]}}"#),
        ),
        (
            "world.mutate_components",
            format!(r#"{{"entity":{e},"component":"a","path":"","value":1}}"#),
        ),
        (
            "world.spawn_entity",
            r#"{"components":{"a":1}}"#.to_string(),
        ),
        ("world.list_resources", "{}".to_string()),
        ("world.get_resources", r#"{"resource":"a"}"#.to_string()),
        ("world.get_components+watch", format!(r#"{{"entity":{e}}}"#)),
        ("world.query+watch", "{}".to_string()),
    ] {
        assert_eq!(f.code(method, &params), code::NO_REGISTRY, "{method}");
    }
    // What needs no names works without one.
    let spawned = f.ok("world.spawn_entity", "{}");
    let other = spawned.get("entity").unwrap().as_u64().unwrap();
    f.ok(
        "world.reparent_entities",
        &format!(r#"{{"entities":[{other}],"parent":{e}}}"#),
    );
    f.ok("world.despawn_entity", &format!(r#"{{"entity":{e}}}"#));
}

// ── query ───────────────────────────────────────────────────────────────────

#[test]
fn a_query_returns_what_the_reflected_query_returns() {
    let mut f = Fixture::new();
    let a = f.healthy(3);
    let b = f.healthy(4);
    f.world.insert(b, Mood(9));
    let other = f.world.spawn();

    let result = f.ok(
        "world.query",
        r#"{"with":["test::Health"],"without":["test::Mood"],"select":["test::Health"],"has":["test::Mood"]}"#,
    );
    assert_eq!(
        result,
        json(&format!(
            r#"{{"total":1,"count":1,"rows":[{{"entity":{},
                "components":{{"test::Health":{{"current":3,"max":10}}}},
                "has":{{"test::Mood":false}}}}]}}"#,
            id(a)
        ))
    );
    assert_eq!(f.ok("world.query", "{}").get("total"), Some(&json("3")));
    let limited = f.ok("world.query", r#"{"offset":1,"limit":1}"#);
    assert_eq!(limited.get("count"), Some(&json("1")));
    assert_eq!(limited.get("total"), Some(&json("3")));
    assert!(f.world.is_alive(other));
}

#[test]
fn query_errors_have_their_own_codes() {
    let mut f = Fixture::new();
    for (params, expected) in [
        (r#"{"with":["nope"]}"#, code::UNKNOWN_TYPE),
        (r#"{"select":["test::Score"]}"#, code::WRONG_KIND),
        (r#"{"added":["test::Mood"]}"#, code::INVALID_PARAMS),
        (r#"{"with":"test::Health"}"#, code::INVALID_PARAMS),
        (r#"{"limit":-1}"#, code::INVALID_PARAMS),
        (r#"{"filter":[]}"#, code::INVALID_PARAMS),
    ] {
        assert_eq!(f.code("world.query", params), expected, "{params}");
    }
}

// ── get and list ────────────────────────────────────────────────────────────

#[test]
fn get_without_names_returns_every_reflected_component() {
    let mut f = Fixture::new();
    let e = f.healthy(2);
    f.world.insert(e, Mood(5));
    f.world.insert_static(e, Hidden);
    let result = f.ok(
        "world.get_components",
        &format!(r#"{{"entity":{}}}"#, id(e)),
    );
    assert_eq!(
        result,
        json(
            r#"{"components":{"test::Health":{"current":2,"max":10},"test::Mood":5},
                "missing":[],"unreflected":1}"#
        )
    );
}

#[test]
fn get_with_names_reports_the_missing_ones_in_the_order_asked() {
    let mut f = Fixture::new();
    let e = f.healthy(2);
    let result = f.ok(
        "world.get_components",
        &format!(
            r#"{{"entity":{},"components":["test::Mood","test::Health","test::Speed","test::Health"]}}"#,
            id(e)
        ),
    );
    assert_eq!(
        result,
        json(
            r#"{"components":{"test::Health":{"current":2,"max":10}},
                "missing":["test::Mood","test::Speed"]}"#
        )
    );
}

#[test]
fn strict_get_fails_when_something_is_missing_and_only_then() {
    let mut f = Fixture::new();
    let e = f.healthy(2);
    let all_there = format!(
        r#"{{"entity":{},"components":["test::Health"],"strict":true}}"#,
        id(e)
    );
    f.ok("world.get_components", &all_there);
    let one_missing = format!(
        r#"{{"entity":{},"components":["test::Health","test::Mood"],"strict":true}}"#,
        id(e)
    );
    let error = f.err("world.get_components", &one_missing);
    assert_eq!(error.code, code::NOT_PRESENT);
    assert_eq!(error.data, Some(json(r#"{"missing":["test::Mood"]}"#)));
    let loose = one_missing.replace("true", "null");
    f.ok("world.get_components", &loose);
}

#[test]
fn a_small_number_cannot_stand_for_an_empty_slot() {
    let mut f = Fixture::new();
    let gone = f.healthy(1);
    let kept = f.healthy(2);
    f.world.despawn(gone);
    // The freed slot's index, as a client might type it.
    let made_up = id(gone) & 0xFFFF_FFFF;
    let kept_id = id(kept);
    for (method, params) in [
        ("world.get_components", format!(r#"{{"entity":{made_up}}}"#)),
        ("world.despawn_entity", format!(r#"{{"entity":{made_up}}}"#)),
        (
            "world.insert_components",
            format!(r#"{{"entity":{made_up},"components":{{"test::Speed":1.0}}}}"#),
        ),
        (
            "world.insert_components",
            format!(r#"{{"entity":{kept_id},"components":{{"mid_ecs::ChildOf":{made_up}}}}}"#),
        ),
        (
            "world.reparent_entities",
            format!(r#"{{"entities":[{kept_id}],"parent":{made_up}}}"#),
        ),
    ] {
        assert_eq!(
            f.code(method, &params),
            code::ENTITY_NOT_ALIVE,
            "{method} {params}"
        );
    }
    assert_eq!(f.world.entity_count(), 1);
    // The freed slot is handed out once.
    let (a, b) = (f.healthy(3), f.healthy(4));
    assert!(f.world.is_alive(a) && f.world.is_alive(b) && f.world.is_alive(kept));
    assert_eq!(f.world.entity_count(), 3);
}

#[test]
fn get_refuses_dead_entities_and_bad_names() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    f.world.despawn(e);
    let dead = f.err(
        "world.get_components",
        &format!(r#"{{"entity":{}}}"#, id(e)),
    );
    assert_eq!(dead.code, code::ENTITY_NOT_ALIVE);
    assert_eq!(dead.data, Some(json(&format!(r#"{{"entity":{}}}"#, id(e)))));
    assert_eq!(
        f.code(
            "world.get_components",
            &format!(r#"{{"entity":{},"components":["test::Health"]}}"#, id(e))
        ),
        code::ENTITY_NOT_ALIVE
    );
    let e = id(f.healthy(1));
    for (names, expected) in [
        (r#"["nope"]"#, code::UNKNOWN_TYPE),
        (r#"["test::Plain"]"#, code::WRONG_KIND),
        (r#"["test::Score"]"#, code::WRONG_KIND),
        (r#""test::Health""#, code::INVALID_PARAMS),
        (r#"[1]"#, code::INVALID_PARAMS),
    ] {
        assert_eq!(
            f.code(
                "world.get_components",
                &format!(r#"{{"entity":{e},"components":{names}}}"#)
            ),
            expected,
            "{names}"
        );
    }
    assert_eq!(
        f.code("world.get_components", r#"{"entity":1,"strict":1}"#),
        code::INVALID_PARAMS
    );
}

#[test]
fn an_entity_is_a_number_or_a_path_and_nothing_else() {
    let mut f = Fixture::new();
    // A string or a list is a path, which here leads nowhere.
    for entity in [r#""Player/Arm""#, r#"["Player","Arm"]"#] {
        assert_eq!(
            f.code("world.get_components", &format!(r#"{{"entity":{entity}}}"#)),
            code::PATH_NOT_FOUND,
            "{entity}"
        );
    }
    for entity in ["-1", "1.5", "true", "{}", "null"] {
        let error = f.err("world.get_components", &format!(r#"{{"entity":{entity}}}"#));
        assert_eq!(error.code, code::INVALID_PARAMS, "{entity}");
        assert!(
            error
                .message
                .contains("an entity number, a path string or a list of names"),
            "{entity}: {}",
            error.message
        );
    }
    // A number that was never an entity is only a dead one.
    for entity in ["0", "7", "18446744073709551615"] {
        assert_eq!(
            f.code("world.get_components", &format!(r#"{{"entity":{entity}}}"#)),
            code::ENTITY_NOT_ALIVE,
            "{entity}"
        );
    }
}

#[test]
fn list_components_names_what_an_entity_holds_or_all_that_exist() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    f.world.insert(e, Mood(1));
    assert_eq!(
        f.ok(
            "world.list_components",
            &format!(r#"{{"entity":{}}}"#, id(e))
        ),
        json(r#"["test::Health","test::Mood"]"#)
    );
    let all = json(
        r#"["mid_ecs::LocalTransform","mid_ecs::GlobalTransform","mid_ecs::GlobalTransformLWC",
            "mid_ecs::ChildOf","mid_ecs::Children","mid_ecs::Disabled","mid_ecs::InheritedDisabled",
            "test::Health","test::Nick","test::Speed","test::Mood","mid_name::Name","test::Locked"]"#,
    );
    assert_eq!(f.ok("world.list_components", "{}"), all);
    assert_eq!(f.ok("world.list_components", r#"{"entity":null}"#), all);
    f.world.despawn(e);
    assert_eq!(
        f.code(
            "world.list_components",
            &format!(r#"{{"entity":{}}}"#, id(e))
        ),
        code::ENTITY_NOT_ALIVE
    );
}

// ── insert ──────────────────────────────────────────────────────────────────

fn insert(entity: u64, components: &str) -> String {
    format!(r#"{{"entity":{entity},"components":{components}}}"#)
}

#[test]
fn insert_adds_and_replaces_in_both_storages() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    let result = f.ok(
        "world.insert_components",
        &insert(
            id(e),
            r#"{"test::Health":{"current":9,"max":20},"test::Mood":3,"test::Nick":{"name":null}}"#,
        ),
    );
    assert_eq!(result, Value::Null);
    assert_eq!(
        f.world.get_static::<Health>(e),
        Some(&Health {
            current: 9,
            max: 20
        })
    );
    assert_eq!(f.world.get::<Mood>(e), Some(&Mood(3)));
    assert_eq!(f.world.get_static::<Nick>(e), Some(&Nick { name: None }));
}

#[test]
fn one_bad_entry_means_nothing_is_inserted() {
    let mut f = Fixture::new();
    let e = f.world.spawn();
    for (components, expected, named) in [
        (
            r#"{"test::Mood":1,"test::Health":{"current":-1,"max":1}}"#,
            code::BAD_VALUE,
            "test::Health",
        ),
        (
            r#"{"test::Mood":1,"test::Speed":"fast"}"#,
            code::BAD_VALUE,
            "test::Speed",
        ),
        (r#"{"test::Mood":1,"nope":1}"#, code::UNKNOWN_TYPE, "nope"),
        (
            r#"{"test::Mood":1,"test::Plain":{"n":1}}"#,
            code::WRONG_KIND,
            "test::Plain",
        ),
        (
            r#"{"test::Mood":1,"mid_ecs::Children":[]}"#,
            code::REFUSED,
            "mid_ecs::Children",
        ),
    ] {
        let error = f.err("world.insert_components", &insert(id(e), components));
        assert_eq!(error.code, expected, "{components}");
        assert!(error.message.contains(named), "{}", error.message);
        assert_eq!(f.world.get::<Mood>(e), None, "{components}");
    }
    assert_eq!(
        f.code("world.insert_components", &insert(id(e), "[]")),
        code::INVALID_PARAMS
    );
    f.world.despawn(e);
    assert_eq!(
        f.code("world.insert_components", &insert(id(e), "{}")),
        code::ENTITY_NOT_ALIVE
    );
}

#[test]
fn child_of_is_inserted_first_so_its_refusal_changes_nothing() {
    let mut f = Fixture::new();
    let parent = f.world.spawn();
    let child = f.world.spawn();
    f.world.set_parent(child, parent).unwrap();
    let dead = f.world.spawn();
    f.world.despawn(dead);

    for (other, expected) in [
        (child, code::REFUSED),
        (parent, code::REFUSED),
        (dead, code::ENTITY_NOT_ALIVE),
    ] {
        // `ChildOf` is written last, and still goes first.
        let components = format!(r#"{{"test::Mood":1,"mid_ecs::ChildOf":{}}}"#, id(other));
        let error = f.err("world.insert_components", &insert(id(parent), &components));
        assert_eq!(error.code, expected, "{components}");
        assert_eq!(f.world.get::<Mood>(parent), None);
        assert_eq!(f.world.parent(parent), None);
    }

    let other = f.world.spawn();
    let components = format!(r#"{{"test::Mood":1,"mid_ecs::ChildOf":{}}}"#, id(other));
    f.ok("world.insert_components", &insert(id(parent), &components));
    assert_eq!(f.world.parent(parent), Some(other));
    assert_eq!(f.world.get::<Mood>(parent), Some(&Mood(1)));
}

#[test]
fn a_write_to_the_storage_the_world_does_not_use_is_refused_not_a_panic() {
    let mut f = Fixture::new();
    // The registry says Core for `Speed` and Shell for `Mood`; this world
    // uses them the other way round.
    let a = f.world.spawn();
    f.world.insert(a, Speed(1.0));
    f.world.insert_static(a, Mood(1));
    let e = f.world.spawn();
    for components in [r#"{"test::Speed":2.0}"#, r#"{"test::Mood":2}"#] {
        let error = f.err("world.insert_components", &insert(id(e), components));
        assert_eq!(error.code, code::REFUSED, "{components}");
        assert!(error.message.contains("held in the"), "{}", error.message);
        let spawn = format!(r#"{{"components":{components}}}"#);
        assert_eq!(f.code("world.spawn_entity", &spawn), code::REFUSED);
    }
    assert_eq!(f.world.entity_count(), 2);
}

// ── remove ──────────────────────────────────────────────────────────────────

#[test]
fn remove_reports_what_it_removed() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    f.world.insert(e, Mood(1));
    let result = f.ok(
        "world.remove_components",
        &insert(
            id(e),
            r#"["test::Speed","test::Mood","test::Health","test::Mood"]"#,
        ),
    );
    assert_eq!(result, json(r#"{"removed":["test::Mood","test::Health"]}"#));
    assert!(!f.world.has_static::<Health>(e));
    assert_eq!(f.world.get::<Mood>(e), None);
}

#[test]
fn removing_children_is_refused_before_anything_is_removed() {
    let mut f = Fixture::new();
    let parent = f.healthy(1);
    let child = f.world.spawn();
    f.world.set_parent(child, parent).unwrap();
    let error = f.err(
        "world.remove_components",
        &insert(id(parent), r#"["test::Health","mid_ecs::Children"]"#),
    );
    assert_eq!(error.code, code::REFUSED);
    assert!(f.world.has_static::<Health>(parent));
    assert!(f.world.has_static::<Children>(parent));

    f.ok(
        "world.remove_components",
        &insert(id(child), r#"["mid_ecs::ChildOf"]"#),
    );
    assert_eq!(f.world.parent(child), None);
    assert!(f.world.children(parent).is_empty());
}

#[test]
fn a_hand_written_refusal_says_what_was_already_removed() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    f.world.insert_static(e, Locked(1));
    let error = f.err(
        "world.remove_components",
        &insert(id(e), r#"["test::Health","test::Locked"]"#),
    );
    assert_eq!(error.code, code::REFUSED);
    assert_eq!(error.data, Some(json(r#"{"removed":["test::Health"]}"#)));
    assert!(f.world.has_static::<Locked>(e));
}

#[test]
fn remove_checks_names_and_the_entity_first() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    assert_eq!(
        f.code(
            "world.remove_components",
            &insert(id(e), r#"["test::Health","nope"]"#)
        ),
        code::UNKNOWN_TYPE
    );
    assert!(f.world.has_static::<Health>(e));
    f.world.despawn(e);
    assert_eq!(
        f.code("world.remove_components", &insert(id(e), "[]")),
        code::ENTITY_NOT_ALIVE
    );
}

// ── mutate ──────────────────────────────────────────────────────────────────

fn mutate(entity: u64, component: &str, path: &str, value: &str) -> String {
    format!(r#"{{"entity":{entity},"component":"{component}","path":"{path}","value":{value}}}"#)
}

#[test]
fn mutate_sets_one_field_and_null_is_a_value() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    f.world.insert_static(
        e,
        Nick {
            name: Some("a".to_string()),
        },
    );
    f.world.insert(e, Mood(1));
    let m = "world.mutate_components";
    f.ok(m, &mutate(id(e), "test::Health", "current", "7"));
    f.ok(m, &mutate(id(e), "test::Nick", "name", "null"));
    f.ok(m, &mutate(id(e), "test::Mood", "", "4"));
    assert_eq!(f.current(e), 7);
    assert_eq!(f.world.get_static::<Nick>(e), Some(&Nick { name: None }));
    assert_eq!(f.world.get::<Mood>(e), Some(&Mood(4)));
}

#[test]
fn mutate_errors_leave_the_component_alone() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    let m = "world.mutate_components";
    for (params, expected) in [
        (mutate(id(e), "test::Health", "mana", "1"), code::BAD_VALUE),
        (
            mutate(id(e), "test::Health", "current", "\"x\""),
            code::BAD_VALUE,
        ),
        (
            mutate(id(e), "test::Health", "current", "null"),
            code::BAD_VALUE,
        ),
        (mutate(id(e), "test::Speed", "", "1.0"), code::NOT_PRESENT),
        (mutate(id(e), "test::Mood", "", "1"), code::NOT_PRESENT),
        (mutate(id(e), "nope", "", "1"), code::UNKNOWN_TYPE),
    ] {
        assert_eq!(f.code(m, &params), expected, "{params}");
    }
    assert_eq!(f.current(e), 1);
    f.world.despawn(e);
    assert_eq!(
        f.code(m, &mutate(id(e), "test::Health", "current", "1")),
        code::ENTITY_NOT_ALIVE
    );
}

#[test]
fn mutating_child_of_goes_through_the_hierarchy() {
    let mut f = Fixture::new();
    let (a, b, c) = (f.world.spawn(), f.world.spawn(), f.world.spawn());
    f.world.set_parent(b, a).unwrap();
    let m = "world.mutate_components";
    f.ok(
        m,
        &mutate(id(b), "mid_ecs::ChildOf", "", &id(c).to_string()),
    );
    assert_eq!(f.world.children(c), [b]);
    assert!(f.world.children(a).is_empty());
    f.world.set_parent(c, a).unwrap();
    assert_eq!(
        f.code(
            m,
            &mutate(id(c), "mid_ecs::ChildOf", "", &id(b).to_string())
        ),
        code::REFUSED
    );
    assert_eq!(f.world.parent(c), Some(a));
}

// ── spawn, despawn, reparent ────────────────────────────────────────────────

#[test]
fn spawn_returns_a_live_entity_with_its_components() {
    let mut f = Fixture::new();
    let parent = f.world.spawn();
    let params = format!(
        r#"{{"components":{{"test::Health":{{"current":5,"max":6}},"test::Mood":2,"mid_ecs::ChildOf":{}}}}}"#,
        id(parent)
    );
    let result = f.ok("world.spawn_entity", &params);
    let entity = mid_ecs::Entity::from_ffi(result.get("entity").unwrap().as_u64().unwrap());
    assert!(f.world.is_alive(entity));
    assert_eq!(f.current(entity), 5);
    assert_eq!(f.world.get::<Mood>(entity), Some(&Mood(2)));
    assert_eq!(f.world.children(parent), [entity]);

    let empty = f.ok("world.spawn_entity", r#"{"components":null}"#);
    assert_ne!(empty, result);
    assert_eq!(f.world.entity_count(), 3);
}

#[test]
fn given_values_are_in_place_before_a_requirement_could_fill_them() {
    let mut f = Fixture::new();
    // `Health` comes first in the request, and requires `Mood`: inserting it
    // first would make a default `Mood` only to overwrite it.
    f.world
        .require_with::<Health, Mood>(|| panic!("the request gives the value"))
        .unwrap();
    let result = f.ok(
        "world.spawn_entity",
        r#"{"components":{"test::Health":{"current":5,"max":6},"test::Mood":2}}"#,
    );
    let entity = mid_ecs::Entity::from_ffi(result.get("entity").unwrap().as_u64().unwrap());
    assert_eq!(f.world.get::<Mood>(entity), Some(&Mood(2)));
}

#[test]
fn a_spawn_adds_what_its_components_require() {
    let mut f = Fixture::new();
    f.world.require_with::<Health, Mood>(|| Mood(9)).unwrap();
    let result = f.ok(
        "world.spawn_entity",
        r#"{"components":{"test::Health":{"current":5,"max":6}}}"#,
    );
    let entity = mid_ecs::Entity::from_ffi(result.get("entity").unwrap().as_u64().unwrap());
    assert_eq!(f.world.get::<Mood>(entity), Some(&Mood(9)));
}

#[test]
fn a_spawn_that_fails_leaves_no_entity() {
    let mut f = Fixture::new();
    let dead = f.world.spawn();
    f.world.despawn(dead);
    for (components, expected) in [
        (
            r#"{"test::Health":{"current":1}}"#.to_string(),
            code::BAD_VALUE,
        ),
        (r#"{"mid_ecs::Children":[]}"#.to_string(), code::REFUSED),
        // Refused by the world, after the entity was made.
        (
            format!(r#"{{"mid_ecs::ChildOf":{}}}"#, id(dead)),
            code::ENTITY_NOT_ALIVE,
        ),
        // Refused by a hand-written registration, after the entity was made.
        (r#"{"test::Locked":1}"#.to_string(), code::REFUSED),
    ] {
        let params = format!(r#"{{"components":{components}}}"#);
        assert_eq!(
            f.code("world.spawn_entity", &params),
            expected,
            "{components}"
        );
        assert_eq!(f.world.entity_count(), 0, "{components}");
    }
    assert_eq!(
        f.code("world.spawn_entity", r#"{"components":[]}"#),
        code::INVALID_PARAMS
    );
}

#[test]
fn despawn_takes_the_children_along() {
    let mut f = Fixture::new();
    let parent = f.world.spawn();
    let child = f.world.spawn();
    f.world.set_parent(child, parent).unwrap();
    let params = format!(r#"{{"entity":{}}}"#, id(parent));
    assert_eq!(f.ok("world.despawn_entity", &params), Value::Null);
    assert!(!f.world.is_alive(parent));
    assert!(!f.world.is_alive(child));
    assert_eq!(
        f.code("world.despawn_entity", &params),
        code::ENTITY_NOT_ALIVE
    );
}

fn reparent(entities: &[u64], parent: Option<u64>) -> String {
    let parent = parent.map_or(String::new(), |p| format!(r#","parent":{p}"#));
    format!(r#"{{"entities":{entities:?}{parent}}}"#)
}

#[test]
fn reparent_moves_all_or_nothing() {
    let mut f = Fixture::new();
    let (root, a, b) = (f.world.spawn(), f.world.spawn(), f.world.spawn());
    let m = "world.reparent_entities";
    f.ok(m, &reparent(&[id(a), id(b)], Some(id(root))));
    assert_eq!(f.world.children(root), [a, b]);

    let other = f.world.spawn();
    let dead = f.world.spawn();
    f.world.despawn(dead);
    // A cycle on the second, a dead child, a dead parent, itself.
    for (params, expected) in [
        (reparent(&[id(other), id(root)], Some(id(a))), code::REFUSED),
        (
            reparent(&[id(other), id(dead)], Some(id(a))),
            code::ENTITY_NOT_ALIVE,
        ),
        (
            reparent(&[id(other)], Some(id(dead))),
            code::ENTITY_NOT_ALIVE,
        ),
        (reparent(&[], Some(id(dead))), code::ENTITY_NOT_ALIVE),
        (reparent(&[id(other), id(a)], Some(id(a))), code::REFUSED),
    ] {
        assert_eq!(f.code(m, &params), expected, "{params}");
        assert_eq!(f.world.parent(other), None, "{params}");
    }
    assert_eq!(
        f.code(m, &reparent(&[id(a), id(dead)], None)),
        code::ENTITY_NOT_ALIVE
    );
    assert_eq!(f.world.parent(a), Some(root), "nothing was detached");

    f.world.set_parent(other, root).unwrap();
    f.ok(m, &reparent(&[id(a), id(other)], None));
    for detached in [a, other] {
        assert_eq!(f.world.parent(detached), None);
        assert!(!f.world.has_static::<ChildOf>(detached));
    }
    f.ok(m, &format!(r#"{{"entities":[{}],"parent":null}}"#, id(b)));
    assert!(f.world.children(root).is_empty());
    assert_eq!(f.code(m, r#"{"entities":1}"#), code::INVALID_PARAMS);
}
