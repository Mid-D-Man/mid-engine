// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "tests/"
// ============================================================================
//! Names and paths over the wire: `entity` parameters that are paths,
//! `world.resolve_path`, `world.entity_path`, and the `name` and `with_path`
//! terms of `world.query`.

use mid_ecs::Entity;
use mid_name::WorldNames;
use mid_reflect::Value;

use super::{id, json, keys, Fixture, Health, Mood, Speed};
use crate::code;

const NAME: &str = "mid_name::Name";

/// Player > Arm > Hand, and a second root, Enemy. Returns (player, arm, hand,
/// enemy).
fn scene(f: &mut Fixture) -> (Entity, Entity, Entity, Entity) {
    let player = f.named("Player", None);
    let arm = f.named("Arm", Some(player));
    let hand = f.named("Hand", Some(arm));
    let enemy = f.named("Enemy", None);
    (player, arm, hand, enemy)
}

fn resolve(f: &mut Fixture, path: &str) -> u64 {
    f.ok("world.resolve_path", &format!(r#"{{"path":{path}}}"#))
        .get("entity")
        .unwrap()
        .as_u64()
        .unwrap()
}

fn path_of(f: &mut Fixture, entity: &str) -> Value {
    f.ok("world.entity_path", &format!(r#"{{"entity":{entity}}}"#))
}

// ── world.resolve_path ──────────────────────────────────────────────────────

#[test]
fn resolve_path_takes_a_string_and_a_list_and_finds_the_same_entity() {
    let mut f = Fixture::new();
    let (player, arm, hand, enemy) = scene(&mut f);
    assert_eq!(resolve(&mut f, r#""Player""#), id(player));
    assert_eq!(resolve(&mut f, r#""Player/Arm""#), id(arm));
    assert_eq!(resolve(&mut f, r#""Player/Arm/Hand""#), id(hand));
    assert_eq!(resolve(&mut f, r#"["Player","Arm","Hand"]"#), id(hand));
    assert_eq!(resolve(&mut f, r#"["Enemy"]"#), id(enemy));
    // The result is an object, so it can grow.
    let result = f.ok("world.resolve_path", r#"{"path":"Player"}"#);
    assert_eq!(keys(&result), ["entity"]);
}

#[test]
fn resolve_path_refuses_what_is_not_a_path() {
    let mut f = Fixture::new();
    scene(&mut f);
    for path in [
        r#""""#,
        r#""/""#,
        r#""/Player""#,
        r#""Player/""#,
        r#""Player//Arm""#,
        "[]",
        r#"["Player",""]"#,
        r#"["Player",1]"#,
        r#"[["Player"]]"#,
        "5",
        "null",
        "true",
        "{}",
        r#"{"a":1}"#,
    ] {
        let error = f.err("world.resolve_path", &format!(r#"{{"path":{path}}}"#));
        assert_eq!(error.code, code::INVALID_PARAMS, "{path}");
        assert!(
            error.message.contains("`path`"),
            "{path}: {}",
            error.message
        );
    }
    assert_eq!(f.code("world.resolve_path", "{}"), code::INVALID_PARAMS);
    assert_eq!(
        f.code("world.resolve_path", r#"{"path":"Player","entity":1}"#),
        code::INVALID_PARAMS
    );
}

#[test]
fn a_path_that_leads_nowhere_is_path_not_found_and_says_which_path() {
    let mut f = Fixture::new();
    scene(&mut f);
    assert_eq!(code::PATH_NOT_FOUND, -32010);
    for (path, shown) in [
        (r#""Nobody""#, r#"["Nobody"]"#),
        (r#""Player/Foot""#, r#"["Player","Foot"]"#),
        // Arm is not a root.
        (r#""Arm""#, r#"["Arm"]"#),
        (r#"["Player","Hand"]"#, r#"["Player","Hand"]"#),
    ] {
        let error = f.err("world.resolve_path", &format!(r#"{{"path":{path}}}"#));
        assert_eq!(error.code, code::PATH_NOT_FOUND, "{path}");
        assert_eq!(
            error.data,
            Some(json(&format!(r#"{{"path":{shown}}}"#))),
            "{path}"
        );
    }
}

#[test]
fn a_name_with_a_slash_is_reached_by_the_list_form_only() {
    let mut f = Fixture::new();
    let player = f.named("Player", None);
    let odd = f.named("a/b", Some(player));
    assert_eq!(resolve(&mut f, r#"["Player","a/b"]"#), id(odd));
    // The string form splits it into two names.
    assert_eq!(
        f.code("world.resolve_path", r#"{"path":"Player/a/b"}"#),
        code::PATH_NOT_FOUND
    );
    // Its path, as the list says, is exact.
    assert_eq!(
        path_of(&mut f, &id(odd).to_string()),
        json(r#"["Player","a/b"]"#)
    );
}

#[test]
fn equal_names_follow_the_first_match_rules() {
    let mut f = Fixture::new();
    let first = f.named("Twin", None);
    let _second = f.named("Twin", None);
    let root = f.named("Root", None);
    let kid_a = f.named("Kid", Some(root));
    let _kid_b = f.named("Kid", Some(root));
    // Among roots the lowest index wins; among children the first one does.
    assert_eq!(resolve(&mut f, r#""Twin""#), id(first));
    assert_eq!(resolve(&mut f, r#""Root/Kid""#), id(kid_a));
}

// ── entity parameters that are paths ────────────────────────────────────────

#[test]
fn a_string_of_digits_is_a_path_and_a_number_is_an_entity() {
    let mut f = Fixture::new();
    let digits = f.named("42", None);
    // Entity 42 does not exist, so the number is a dead entity ...
    assert_eq!(
        f.code("world.get_components", r#"{"entity":42}"#),
        code::ENTITY_NOT_ALIVE
    );
    // ... and the string is the entity named "42".
    let read = f.ok("world.get_components", r#"{"entity":"42"}"#);
    assert_eq!(
        read.get("components").unwrap().get(NAME),
        Some(&json(r#"{"name":"42"}"#))
    );
    // The number of that entity reads the same one.
    let by_number = f.ok(
        "world.get_components",
        &format!(r#"{{"entity":{}}}"#, id(digits)),
    );
    assert_eq!(by_number, read);
}

#[test]
fn every_method_that_takes_an_entity_takes_a_path() {
    // (method, parameters with `P` where the entity goes)
    let cases = [
        ("world.get_components", r#"{"entity":P}"#),
        ("world.list_components", r#"{"entity":P}"#),
        (
            "world.insert_components",
            r#"{"entity":P,"components":{"test::Speed":2.5}}"#,
        ),
        (
            "world.remove_components",
            r#"{"entity":P,"components":["test::Health"]}"#,
        ),
        (
            "world.mutate_components",
            r#"{"entity":P,"component":"test::Health","path":"current","value":9}"#,
        ),
        ("world.despawn_entity", r#"{"entity":P}"#),
        ("world.reparent_entities", r#"{"entities":[P]}"#),
        ("world.get_components+watch", r#"{"entity":P}"#),
    ];
    for (method, template) in cases {
        for path in [r#""Player/Arm""#, r#"["Player","Arm"]"#] {
            let mut f = Fixture::new();
            let (_, arm, _, _) = scene(&mut f);
            f.world.insert_static(
                arm,
                Health {
                    current: 5,
                    max: 10,
                },
            );
            f.ok(method, &template.replace('P', path));
            // It acted on the entity at the path.
            match method {
                "world.insert_components" => assert!(f.world.has_static::<Speed>(arm)),
                "world.remove_components" => assert!(!f.world.has_static::<Health>(arm)),
                "world.mutate_components" => assert_eq!(f.current(arm), 9),
                "world.despawn_entity" => assert!(!f.world.is_alive(arm)),
                "world.reparent_entities" => assert!(f.world.parent(arm).is_none()),
                _ => {}
            }
        }
        // A path that leads nowhere changes nothing.
        let mut f = Fixture::new();
        let (_, arm, _, _) = scene(&mut f);
        f.world.insert_static(
            arm,
            Health {
                current: 5,
                max: 10,
            },
        );
        let before = f.world.entity_count();
        let error = f.err(method, &template.replace('P', r#""Player/Nope""#));
        assert_eq!(error.code, code::PATH_NOT_FOUND, "{method}");
        assert_eq!(f.world.entity_count(), before, "{method}");
        assert_eq!(f.current(arm), 5, "{method}");
    }
}

#[test]
fn reparent_reads_every_entity_and_the_parent_in_any_form() {
    let mut f = Fixture::new();
    let (player, _, _, enemy) = scene(&mut f);
    let loose = f.named("Loose", None);
    let other = f.named("Other", None);
    // A number, a string path and a list path, under a parent given by path.
    f.ok(
        "world.reparent_entities",
        &format!(
            r#"{{"entities":[{},"Other",["Loose"]],"parent":"Enemy"}}"#,
            id(player)
        ),
    );
    assert_eq!(f.world.parent(player), Some(enemy));
    assert_eq!(f.world.parent(other), Some(enemy));
    assert_eq!(f.world.parent(loose), Some(enemy));
    // Now the paths run through Enemy.
    assert_eq!(resolve(&mut f, r#""Enemy/Other""#), id(other));
    assert_eq!(
        f.code("world.resolve_path", r#"{"path":"Other"}"#),
        code::PATH_NOT_FOUND
    );
    // One bad path in the list stops all of them.
    let before = f.world.children(enemy).len();
    assert_eq!(
        f.code(
            "world.reparent_entities",
            r#"{"entities":["Enemy/Other","Nope"],"parent":"Enemy/Loose"}"#
        ),
        code::PATH_NOT_FOUND
    );
    assert_eq!(f.world.children(enemy).len(), before);
}

#[test]
fn a_watch_on_a_path_follows_the_entity_it_found_and_not_the_path() {
    let mut f = Fixture::new();
    let (_, arm, _, _) = scene(&mut f);
    f.world.insert_static(
        arm,
        Health {
            current: 5,
            max: 10,
        },
    );
    let started = f.ok("world.get_components+watch", r#"{"entity":"Player/Arm"}"#);
    assert!(started.get("watch").is_some());
    // Renaming the entity does not end the watch; it was never a path watch.
    f.ok(
        "world.insert_components",
        &format!(
            r#"{{"entity":{},"components":{{"{NAME}":{{"name":"Forearm"}}}}}}"#,
            id(arm)
        ),
    );
    f.ok(
        "world.mutate_components",
        &format!(
            r#"{{"entity":{},"component":"test::Health","path":"current","value":6}}"#,
            id(arm)
        ),
    );
    let events = f.events();
    assert_eq!(events.len(), 1, "{events:?}");
}

// ── world.entity_path ───────────────────────────────────────────────────────

#[test]
fn entity_path_gives_the_names_from_the_root_down() {
    let mut f = Fixture::new();
    let (player, arm, hand, _) = scene(&mut f);
    assert_eq!(
        path_of(&mut f, &id(player).to_string()),
        json(r#"["Player"]"#)
    );
    assert_eq!(
        path_of(&mut f, &id(arm).to_string()),
        json(r#"["Player","Arm"]"#)
    );
    assert_eq!(
        path_of(&mut f, &id(hand).to_string()),
        json(r#"["Player","Arm","Hand"]"#)
    );
    // The entity may itself be written as a path: the answer is its own path.
    assert_eq!(
        path_of(&mut f, r#""Player/Arm""#),
        json(r#"["Player","Arm"]"#)
    );
}

#[test]
fn entity_path_is_null_when_the_entity_or_an_ancestor_has_no_name() {
    let mut f = Fixture::new();
    let anon = f.world.spawn();
    let kid = f.named("Kid", Some(anon));
    let (player, arm, _, _) = scene(&mut f);
    assert_eq!(path_of(&mut f, &id(anon).to_string()), Value::Null);
    assert_eq!(path_of(&mut f, &id(kid).to_string()), Value::Null);
    // An unnamed child of a named parent.
    let blank = f.world.spawn();
    f.world.set_parent(blank, player).unwrap();
    assert_eq!(path_of(&mut f, &id(blank).to_string()), Value::Null);
    // Naming the ancestor gives the path back.
    f.world.insert(anon, mid_name::Name::new("Anon").unwrap());
    assert_eq!(
        path_of(&mut f, &id(kid).to_string()),
        json(r#"["Anon","Kid"]"#)
    );
    // Taking a name off the middle of a chain makes the end of it null.
    f.world.remove_name(player);
    assert_eq!(path_of(&mut f, &id(arm).to_string()), Value::Null);
}

#[test]
fn entity_path_refuses_a_dead_entity_and_a_path_that_leads_nowhere() {
    let mut f = Fixture::new();
    let (player, arm, _, _) = scene(&mut f);
    f.world.despawn(player);
    let error = f.err("world.entity_path", &format!(r#"{{"entity":{}}}"#, id(arm)));
    assert_eq!(error.code, code::ENTITY_NOT_ALIVE);
    assert_eq!(
        f.code("world.entity_path", r#"{"entity":"Player"}"#),
        code::PATH_NOT_FOUND
    );
    assert_eq!(f.code("world.entity_path", "{}"), code::INVALID_PARAMS);
    assert_eq!(
        f.code("world.entity_path", r#"{"entity":true}"#),
        code::INVALID_PARAMS
    );
}

#[test]
fn a_path_and_the_entity_it_leads_to_give_each_other_back_when_names_are_unique() {
    let mut f = Fixture::new();
    let (_, arm, hand, enemy) = scene(&mut f);
    for entity in [arm, hand, enemy] {
        let path = path_of(&mut f, &id(entity).to_string());
        let back = resolve(&mut f, &path.to_json());
        assert_eq!(back, id(entity));
    }
}

// ── Name as a component ─────────────────────────────────────────────────────

#[test]
fn a_name_is_set_read_and_removed_by_the_component_methods() {
    let mut f = Fixture::new();
    let e = f.world.spawn();
    f.ok(
        "world.insert_components",
        &format!(
            r#"{{"entity":{},"components":{{"{NAME}":{{"name":"Boss"}}}}}}"#,
            id(e)
        ),
    );
    assert_eq!(resolve(&mut f, r#""Boss""#), id(e));
    assert_eq!(f.world.name_of(e), Some("Boss"));
    let read = f.ok(
        "world.get_components",
        &format!(r#"{{"entity":{},"components":["{NAME}"]}}"#, id(e)),
    );
    assert_eq!(
        read.get("components").unwrap().get(NAME),
        Some(&json(r#"{"name":"Boss"}"#))
    );
    // Rename through a field path.
    f.ok(
        "world.mutate_components",
        &format!(
            r#"{{"entity":{},"component":"{NAME}","path":"name","value":"Chief"}}"#,
            id(e)
        ),
    );
    assert_eq!(f.world.name_of(e), Some("Chief"));
    assert_eq!(
        f.code("world.resolve_path", r#"{"path":"Boss"}"#),
        code::PATH_NOT_FOUND
    );
    f.ok(
        "world.remove_components",
        &format!(r#"{{"entity":{},"components":["{NAME}"]}}"#, id(e)),
    );
    assert_eq!(f.world.name_of(e), None);
    assert_eq!(
        f.code("world.resolve_path", r#"{"path":"Chief"}"#),
        code::PATH_NOT_FOUND
    );
}

#[test]
fn an_empty_name_is_refused_and_changes_nothing() {
    let mut f = Fixture::new();
    let e = f.named("Keep", None);
    for call in [format!(
        r#"{{"entity":{},"components":{{"{NAME}":{{"name":""}}}}}}"#,
        id(e)
    )] {
        assert_eq!(f.code("world.insert_components", &call), code::BAD_VALUE);
    }
    assert_eq!(
        f.code(
            "world.mutate_components",
            &format!(
                r#"{{"entity":{},"component":"{NAME}","path":"name","value":""}}"#,
                id(e)
            )
        ),
        code::BAD_VALUE
    );
    assert_eq!(f.world.name_of(e), Some("Keep"));
    // And a spawn that carries one spawns nothing.
    let before = f.world.entity_count();
    assert_eq!(
        f.code(
            "world.spawn_entity",
            &format!(r#"{{"components":{{"{NAME}":{{"name":""}}}}}}"#)
        ),
        code::BAD_VALUE
    );
    assert_eq!(f.world.entity_count(), before);
}

#[test]
fn spawn_entity_can_name_the_entity_and_the_name_is_a_path_at_once() {
    let mut f = Fixture::new();
    let spawned = f.ok(
        "world.spawn_entity",
        &format!(r#"{{"components":{{"{NAME}":{{"name":"Fresh"}}}}}}"#),
    );
    let e = spawned.get("entity").unwrap().as_u64().unwrap();
    assert_eq!(resolve(&mut f, r#""Fresh""#), e);
}

#[test]
fn despawning_a_parent_takes_the_paths_of_its_children_with_it() {
    let mut f = Fixture::new();
    let (player, _, _, _) = scene(&mut f);
    assert_eq!(
        resolve(&mut f, r#""Player/Arm/Hand""#),
        id(f.world.children(f.world.children(player)[0])[0])
    );
    f.ok("world.despawn_entity", r#"{"entity":"Player"}"#);
    for path in [r#""Player""#, r#""Player/Arm""#, r#""Player/Arm/Hand""#] {
        assert_eq!(
            f.code("world.resolve_path", &format!(r#"{{"path":{path}}}"#)),
            code::PATH_NOT_FOUND,
            "{path}"
        );
    }
}

// ── world.query: name and with_path ─────────────────────────────────────────

fn rows(result: &Value) -> Vec<u64> {
    result
        .get("rows")
        .unwrap()
        .as_list()
        .unwrap()
        .iter()
        .map(|row| row.get("entity").unwrap().as_u64().unwrap())
        .collect()
}

fn total(result: &Value) -> u64 {
    result.get("total").unwrap().as_u64().unwrap()
}

#[test]
fn the_name_filter_is_an_exact_match_and_not_a_path() {
    let mut f = Fixture::new();
    let (_, arm, hand, _) = scene(&mut f);
    let lower = f.named("arm", None);
    let slashed = f.named("Player/Arm", None);
    let _ = (hand, lower);
    let result = f.ok("world.query", r#"{"name":"Arm"}"#);
    assert_eq!(rows(&result), [id(arm)], "{}", result.to_json());
    assert_eq!(total(&result), 1);
    // Case matters, and a '/' is only a character: no path is followed.
    let result = f.ok("world.query", r#"{"name":"Player/Arm"}"#);
    assert_eq!(rows(&result), [id(slashed)]);
    let result = f.ok("world.query", r#"{"name":"Ar"}"#);
    assert_eq!(rows(&result), Vec::<u64>::new());
    assert_eq!(total(&result), 0);
}

#[test]
fn the_name_filter_finds_every_entity_with_that_name_and_counts_before_paging() {
    let mut f = Fixture::new();
    let player = f.named("Player", None);
    let twins: Vec<Entity> = (0..5).map(|_| f.named("Twin", Some(player))).collect();
    let _other = f.named("Other", None);
    let all = f.ok("world.query", r#"{"name":"Twin"}"#);
    assert_eq!(rows(&all), twins.iter().map(|e| id(*e)).collect::<Vec<_>>());
    assert_eq!(total(&all), 5);
    assert_eq!(all.get("count").unwrap().as_u64(), Some(5));
    let page = f.ok("world.query", r#"{"name":"Twin","offset":1,"limit":2}"#);
    assert_eq!(rows(&page), [id(twins[1]), id(twins[2])]);
    assert_eq!(total(&page), 5);
    assert_eq!(page.get("count").unwrap().as_u64(), Some(2));
    let none = f.ok("world.query", r#"{"name":"Twin","limit":0}"#);
    assert_eq!(rows(&none), Vec::<u64>::new());
    assert_eq!(total(&none), 5);
    let past = f.ok("world.query", r#"{"name":"Twin","offset":9}"#);
    assert_eq!(rows(&past), Vec::<u64>::new());
    assert_eq!(total(&past), 5);
}

#[test]
fn the_name_filter_combines_with_the_rest_of_the_query() {
    let mut f = Fixture::new();
    let a = f.named("Unit", None);
    let b = f.named("Unit", None);
    let c = f.named("Unit", None);
    f.world.insert_static(
        a,
        Health {
            current: 1,
            max: 10,
        },
    );
    f.world.insert_static(
        b,
        Health {
            current: 2,
            max: 10,
        },
    );
    f.world.insert(c, Mood(3));
    f.world.insert_static(c, Speed(1.0));
    let with = f.ok("world.query", r#"{"name":"Unit","with":["test::Health"]}"#);
    assert_eq!(rows(&with), [id(a), id(b)]);
    let without = f.ok(
        "world.query",
        r#"{"name":"Unit","without":["test::Health"]}"#,
    );
    assert_eq!(rows(&without), [id(c)]);
    // Selected values and presence come back for the filtered rows only.
    let selected = f.ok(
        "world.query",
        r#"{"name":"Unit","select":["test::Health","test::Speed","test::Health"],
            "has":["test::Mood","test::Speed"]}"#,
    );
    let first = &selected.get("rows").unwrap().as_list().unwrap()[0];
    assert_eq!(
        first.get("components"),
        Some(&json(r#"{"test::Health":{"current":1,"max":10}}"#))
    );
    assert_eq!(
        first.get("has"),
        Some(&json(r#"{"test::Mood":false,"test::Speed":false}"#))
    );
    let third = &selected.get("rows").unwrap().as_list().unwrap()[2];
    assert_eq!(
        third.get("components"),
        Some(&json(r#"{"test::Speed":1.0}"#))
    );
    assert_eq!(
        third.get("has"),
        Some(&json(r#"{"test::Mood":true,"test::Speed":true}"#))
    );
}

#[test]
fn a_named_query_is_refused_for_the_same_reasons_and_in_the_same_order_as_without_the_name() {
    let mut f = Fixture::new();
    f.named("Unit", None);
    for body in [
        r#""with":["nope"]"#,
        r#""with":["test::Plain"]"#,
        r#""select":["nope"]"#,
        r#""has":["test::Score"]"#,
        r#""added":["test::Mood"]"#,
        // Two things wrong: the first in query order is reported.
        r#""select":["nope"],"with":["test::Plain"]"#,
        r#""changed":["test::Mood"],"has":["nope"]"#,
        r#""bogus":1"#,
        r#""limit":-1"#,
        r#""since":"x""#,
    ] {
        let plain = f.err("world.query", &format!("{{{body}}}"));
        let named = f.err("world.query", &format!(r#"{{{body},"name":"Unit"}}"#));
        assert_eq!(named.code, plain.code, "{body}");
        assert_eq!(named.message, plain.message, "{body}");
    }
}

#[test]
fn the_name_filter_needs_a_non_empty_string_and_null_is_no_filter() {
    let mut f = Fixture::new();
    let e = f.named("Unit", None);
    for name in [r#""""#, "1", "true", "[]", r#"["Unit"]"#, "{}"] {
        let error = f.err("world.query", &format!(r#"{{"name":{name}}}"#));
        assert_eq!(error.code, code::INVALID_PARAMS, "{name}");
        assert!(
            error.message.contains("`name`"),
            "{name}: {}",
            error.message
        );
    }
    let result = f.ok("world.query", r#"{"name":null}"#);
    assert_eq!(rows(&result), [id(e)]);
}

#[test]
fn with_path_adds_each_rows_path_after_its_entity_and_is_off_by_default() {
    let mut f = Fixture::new();
    let (player, _, hand, _) = scene(&mut f);
    let anon = f.world.spawn();
    f.world.insert_static(player, Health { current: 1, max: 2 });
    f.world.insert_static(anon, Health { current: 1, max: 2 });
    f.world.insert_static(hand, Health { current: 1, max: 2 });

    let plain = f.ok("world.query", r#"{"with":["test::Health"]}"#);
    for row in plain.get("rows").unwrap().as_list().unwrap() {
        assert_eq!(keys(row), ["entity", "components", "has"]);
    }
    for off in [r#"{"with_path":false}"#, r#"{"with_path":null}"#] {
        let result = f.ok("world.query", off);
        for row in result.get("rows").unwrap().as_list().unwrap() {
            assert_eq!(keys(row), ["entity", "components", "has"], "{off}");
        }
    }

    let with = f.ok(
        "world.query",
        r#"{"with":["test::Health"],"with_path":true}"#,
    );
    assert_eq!(keys(&with), ["total", "count", "rows"]);
    let found = with.get("rows").unwrap().as_list().unwrap();
    assert_eq!(found.len(), 3);
    for row in found {
        assert_eq!(keys(row), ["entity", "path", "components", "has"]);
        let entity = row.get("entity").unwrap().as_u64().unwrap();
        // The row's path is what world.entity_path says.
        assert_eq!(
            row.get("path").unwrap(),
            &path_of(&mut f, &entity.to_string()),
            "{}",
            row.to_json()
        );
    }
    let by_entity = |entity: Entity| {
        found
            .iter()
            .find(|row| row.get("entity").unwrap().as_u64() == Some(id(entity)))
            .unwrap()
            .get("path")
            .unwrap()
            .clone()
    };
    assert_eq!(by_entity(player), json(r#"["Player"]"#));
    assert_eq!(by_entity(hand), json(r#"["Player","Arm","Hand"]"#));
    assert_eq!(by_entity(anon), Value::Null);
}

#[test]
fn with_path_works_with_the_name_filter_and_paging() {
    let mut f = Fixture::new();
    let player = f.named("Player", None);
    let kids: Vec<Entity> = (0..4).map(|_| f.named("Kid", Some(player))).collect();
    let result = f.ok(
        "world.query",
        r#"{"name":"Kid","with_path":true,"offset":1,"limit":2}"#,
    );
    assert_eq!(rows(&result), [id(kids[1]), id(kids[2])]);
    for row in result.get("rows").unwrap().as_list().unwrap() {
        assert_eq!(row.get("path"), Some(&json(r#"["Player","Kid"]"#)));
    }
    assert_eq!(total(&result), 4);
    for bad in ["1", r#""yes""#, "[]"] {
        assert_eq!(
            f.code("world.query", &format!(r#"{{"with_path":{bad}}}"#)),
            code::INVALID_PARAMS,
            "{bad}"
        );
    }
}

#[test]
fn a_query_watch_takes_neither_name_nor_with_path() {
    let mut f = Fixture::new();
    for body in [r#"{"name":"Unit"}"#, r#"{"with_path":true}"#] {
        let error = f.err("world.query+watch", body);
        assert_eq!(error.code, code::INVALID_PARAMS, "{body}");
        assert!(
            error.message.contains("unknown parameter"),
            "{}",
            error.message
        );
    }
}

// ── the name filter against the plain query, by hand ────────────────────────

fn pick<'a>(rng: &mut Lcg, list: &[&'a str]) -> &'a str {
    list[rng.next(list.len() as u64) as usize]
}

/// A small deterministic generator, so a failure names its seed.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, below: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % below
    }
}

#[test]
fn a_named_query_equals_the_plain_query_filtered_and_paged_by_hand() {
    let names = ["a", "b", "c", "a/b"];
    let withs = [
        "[]",
        r#"["test::Health"]"#,
        r#"["test::Mood"]"#,
        r#"["test::Health","test::Speed"]"#,
    ];
    let withouts = ["[]", r#"["test::Speed"]"#, r#"["test::Mood"]"#];
    let any_ofs = ["[]", r#"["test::Health","test::Mood"]"#];
    let selects = [
        "[]",
        r#"["test::Health"]"#,
        r#"["test::Speed","test::Health","test::Speed"]"#,
        r#"["test::Mood"]"#,
    ];
    let hass = [
        "[]",
        r#"["test::Mood","test::Speed"]"#,
        r#"["test::Health"]"#,
    ];

    for seed in 0..40u64 {
        let mut rng = Lcg(seed + 1);
        let mut f = Fixture::new();
        let mut entities: Vec<Entity> = Vec::new();
        for _ in 0..(10 + rng.next(30)) {
            let e = f.world.spawn();
            if rng.next(4) != 0 {
                let name = names[rng.next(names.len() as u64) as usize];
                f.world.insert(e, mid_name::Name::new(name).unwrap());
            }
            if rng.next(2) == 0 {
                f.world.insert_static(
                    e,
                    Health {
                        current: rng.next(9) as u32,
                        max: 9,
                    },
                );
            }
            if rng.next(3) == 0 {
                f.world.insert_static(e, Speed(rng.next(5) as f32));
            }
            if rng.next(3) == 0 {
                f.world.insert(e, Mood(rng.next(5) as u8));
            }
            if !entities.is_empty() && rng.next(3) == 0 {
                let parent = entities[rng.next(entities.len() as u64) as usize];
                f.world.set_parent(e, parent).unwrap();
            }
            entities.push(e);
        }

        for round in 0..30 {
            let (with, without, any_of) = (
                pick(&mut rng, &withs),
                pick(&mut rng, &withouts),
                pick(&mut rng, &any_ofs),
            );
            let (select, has) = (pick(&mut rng, &selects), pick(&mut rng, &hass));
            let name = pick(&mut rng, &["a", "b", "c", "a/b", "zzz"]);
            let offset = rng.next(6);
            let limit = match rng.next(4) {
                0 => "null".to_string(),
                _ => rng.next(8).to_string(),
            };
            let base = format!(
                r#""with":{with},"without":{without},"any_of":{any_of},"select":{select},"has":{has}"#
            );

            // By hand: the whole plain result, kept where the name matches,
            // then paged.
            let plain = f.ok("world.query", &format!("{{{base}}}"));
            let kept: Vec<Value> = plain
                .get("rows")
                .unwrap()
                .as_list()
                .unwrap()
                .iter()
                .filter(|row| {
                    let entity = Entity::from_ffi(row.get("entity").unwrap().as_u64().unwrap());
                    f.world.name_of(entity) == Some(name)
                })
                .cloned()
                .collect();
            let page: Vec<Value> = kept
                .iter()
                .skip(offset as usize)
                .take(if limit == "null" {
                    usize::MAX
                } else {
                    limit.parse().unwrap()
                })
                .cloned()
                .collect();
            let expected = Value::map([
                ("total", Value::from_u64(kept.len() as u64)),
                ("count", Value::from_u64(page.len() as u64)),
                ("rows", Value::List(page)),
            ]);

            let actual = f.ok(
                "world.query",
                &format!(
                    r#"{{{base},"name":{},"offset":{offset},"limit":{limit}}}"#,
                    Value::from(name).to_json()
                ),
            );
            assert_eq!(
                actual, expected,
                "seed {seed} round {round}: {base} name {name} offset {offset} limit {limit}"
            );
        }
    }
}
