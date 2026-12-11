// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "tests/"
// ============================================================================
//! Disabling over the wire: `world.set_disabled`, how `world.query` and its
//! watch treat disabled entities, `include_disabled`, and the two marker
//! components as `world.insert_components` and friends see them.

use mid_ecs::Entity;
use mid_reflect::Value;

use super::{id, json, Fixture};
use crate::code;

const SET: &str = "world.set_disabled";
const QUERY: &str = "world.query";
const WATCH: &str = "world.query+watch";

fn set(f: &mut Fixture, e: Entity, disabled: bool) -> Value {
    f.ok(
        SET,
        &format!(r#"{{"entity":{},"disabled":{disabled}}}"#, id(e)),
    )
}

/// The entities of a `world.query` answer, in the order given.
fn found(result: &Value) -> Vec<u64> {
    result
        .get("rows")
        .unwrap()
        .as_list()
        .unwrap()
        .iter()
        .map(|row| row.get("entity").unwrap().as_u64().unwrap())
        .collect()
}

fn health_ids(f: &mut Fixture, extra: &str) -> Vec<u64> {
    let mut v = found(&f.ok(QUERY, &format!(r#"{{"with":["test::Health"]{extra}}}"#)));
    v.sort_unstable();
    v
}

fn sorted(mut v: Vec<u64>) -> Vec<u64> {
    v.sort_unstable();
    v
}

// ── world.set_disabled ────────────────────────────────────────────────────

#[test]
fn set_disabled_disables_and_enables_and_answers_null() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    assert_eq!(set(&mut f, e, true), Value::Null);
    assert!(f.world.is_disabled(e));
    assert_eq!(set(&mut f, e, false), Value::Null);
    assert!(!f.world.is_disabled(e));
    // The state it already has is not an error.
    assert_eq!(set(&mut f, e, false), Value::Null);
    assert_eq!(set(&mut f, e, true), Value::Null);
    assert_eq!(set(&mut f, e, true), Value::Null);
    assert!(f.world.is_disabled(e));
}

#[test]
fn set_disabled_on_a_dead_entity_says_it_is_not_alive() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    f.world.despawn(e);
    let error = f.err(SET, &format!(r#"{{"entity":{},"disabled":true}}"#, id(e)));
    assert_eq!(error.code, code::ENTITY_NOT_ALIVE);
    assert_eq!(
        error.data.unwrap().get("entity"),
        Some(&Value::from_u64(id(e)))
    );
}

#[test]
fn set_disabled_checks_its_parameters() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    let entity = id(e);
    for params in [
        "{}".to_string(),
        format!(r#"{{"entity":{entity}}}"#),
        r#"{"disabled":true}"#.to_string(),
        format!(r#"{{"entity":{entity},"disabled":"yes"}}"#),
        format!(r#"{{"entity":{entity},"disabled":1}}"#),
        format!(r#"{{"entity":{entity},"disabled":null}}"#),
        format!(r#"{{"entity":{entity},"disabled":true,"extra":1}}"#),
    ] {
        assert_eq!(f.code(SET, &params), code::INVALID_PARAMS, "{params}");
    }
    assert!(!f.world.is_disabled(e), "none of them changed anything");
}

#[test]
fn set_disabled_takes_an_entity_by_name_like_the_other_methods() {
    use mid_name::WorldNames;
    let mut f = Fixture::new();
    let e = f.world.spawn_named("Door").unwrap();
    f.ok(SET, r#"{"entity":"Door","disabled":true}"#);
    assert!(f.world.is_disabled(e));
}

#[test]
fn set_disabled_follows_the_hierarchy_over_the_wire() {
    let mut f = Fixture::new();
    let parent = f.healthy(1);
    let kid = f.healthy(2);
    f.world.set_parent(kid, parent).unwrap();
    set(&mut f, parent, true);
    assert!(!f.world.is_disabled(kid));
    assert!(f.world.is_effectively_disabled(kid));
    set(&mut f, parent, false);
    assert!(!f.world.is_effectively_disabled(kid));
}

// ── world.query ───────────────────────────────────────────────────────────

#[test]
fn a_query_skips_disabled_entities_unless_include_disabled_is_true() {
    let mut f = Fixture::new();
    let a = f.healthy(1);
    let b = f.healthy(2);
    let c = f.healthy(3);
    set(&mut f, b, true);
    assert_eq!(health_ids(&mut f, ""), sorted(vec![id(a), id(c)]));
    assert_eq!(
        health_ids(&mut f, r#","include_disabled":false"#),
        sorted(vec![id(a), id(c)])
    );
    assert_eq!(
        health_ids(&mut f, r#","include_disabled":true"#),
        sorted(vec![id(a), id(b), id(c)])
    );
}

#[test]
fn a_query_counts_what_it_matched_in_total() {
    let mut f = Fixture::new();
    let _a = f.healthy(1);
    let b = f.healthy(2);
    set(&mut f, b, true);
    let skipped = f.ok(QUERY, r#"{"with":["test::Health"]}"#);
    assert_eq!(skipped.get("total"), Some(&json("1")));
    let all = f.ok(
        QUERY,
        r#"{"with":["test::Health"],"include_disabled":true}"#,
    );
    assert_eq!(all.get("total"), Some(&json("2")));
}

#[test]
fn children_of_a_disabled_entity_are_skipped_too() {
    let mut f = Fixture::new();
    let parent = f.healthy(1);
    let kid = f.healthy(2);
    let grand = f.healthy(3);
    f.world.set_parent(kid, parent).unwrap();
    f.world.set_parent(grand, kid).unwrap();
    set(&mut f, parent, true);
    assert!(health_ids(&mut f, "").is_empty());
    assert_eq!(
        health_ids(&mut f, r#","include_disabled":true"#),
        sorted(vec![id(parent), id(kid), id(grand)])
    );
}

#[test]
fn a_query_that_names_a_marker_lifts_that_markers_skip() {
    let mut f = Fixture::new();
    let parent = f.healthy(1);
    let kid = f.healthy(2);
    let other = f.healthy(3);
    f.world.set_parent(kid, parent).unwrap();
    set(&mut f, parent, true);
    let with = |f: &mut Fixture, name: &str| {
        sorted(found(&f.ok(QUERY, &format!(r#"{{"with":["{name}"]}}"#))))
    };
    assert_eq!(with(&mut f, "mid_ecs::Disabled"), vec![id(parent)]);
    assert_eq!(with(&mut f, "mid_ecs::InheritedDisabled"), vec![id(kid)]);
    let _ = other;
}

#[test]
fn a_query_selects_values_of_a_disabled_entity_when_asked_for_it() {
    let mut f = Fixture::new();
    let e = f.healthy(7);
    set(&mut f, e, true);
    let result = f.ok(
        QUERY,
        r#"{"with":["test::Health"],"select":["test::Health"],"include_disabled":true}"#,
    );
    let row = &result.get("rows").unwrap().as_list().unwrap()[0];
    assert_eq!(
        row.get("components").unwrap().get("test::Health"),
        Some(&json(r#"{"current":7,"max":10}"#))
    );
}

#[test]
fn include_disabled_must_be_a_boolean() {
    let mut f = Fixture::new();
    for text in [r#""yes""#, "1", "null", "[]"] {
        let error = f.err(QUERY, &format!(r#"{{"include_disabled":{text}}}"#));
        assert_eq!(error.code, code::INVALID_PARAMS, "{text}");
        assert!(
            error.message.contains("include_disabled"),
            "{}",
            error.message
        );
    }
}

// ── direct access and structure are not filtered ──────────────────────────

#[test]
fn get_components_still_reads_a_disabled_entity() {
    let mut f = Fixture::new();
    let e = f.healthy(4);
    set(&mut f, e, true);
    let result = f.ok(
        "world.get_components",
        &format!(r#"{{"entity":{},"components":["test::Health"]}}"#, id(e)),
    );
    assert_eq!(
        result.get("components").unwrap().get("test::Health"),
        Some(&json(r#"{"current":4,"max":10}"#))
    );
}

#[test]
fn list_components_names_the_marker_an_entity_carries() {
    let mut f = Fixture::new();
    let parent = f.healthy(1);
    let kid = f.healthy(2);
    f.world.set_parent(kid, parent).unwrap();
    set(&mut f, parent, true);
    let names = |f: &mut Fixture, e: Entity| -> Vec<String> {
        f.ok(
            "world.list_components",
            &format!(r#"{{"entity":{}}}"#, id(e)),
        )
        .as_list()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
    };
    let parent_names = names(&mut f, parent);
    let kid_names = names(&mut f, kid);
    assert!(parent_names.contains(&"mid_ecs::Disabled".to_string()));
    assert!(!parent_names.contains(&"mid_ecs::InheritedDisabled".to_string()));
    assert!(kid_names.contains(&"mid_ecs::InheritedDisabled".to_string()));
    assert!(!kid_names.contains(&"mid_ecs::Disabled".to_string()));
}

#[test]
fn insert_and_remove_components_can_set_disabled_by_name() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    let kid = f.healthy(2);
    f.world.set_parent(kid, e).unwrap();
    f.ok(
        "world.insert_components",
        &format!(
            r#"{{"entity":{},"components":{{"mid_ecs::Disabled":{{}}}}}}"#,
            id(e)
        ),
    );
    assert!(f.world.is_disabled(e));
    assert!(f.world.is_effectively_disabled(kid));
    f.ok(
        "world.remove_components",
        &format!(
            r#"{{"entity":{},"components":["mid_ecs::Disabled"]}}"#,
            id(e)
        ),
    );
    assert!(!f.world.is_effectively_disabled(e));
    assert!(!f.world.is_effectively_disabled(kid));
}

#[test]
fn inherited_disabled_cannot_be_written_over_the_wire() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    let entity = id(e);
    let insert = f.code(
        "world.insert_components",
        &format!(r#"{{"entity":{entity},"components":{{"mid_ecs::InheritedDisabled":{{}}}}}}"#),
    );
    let remove = f.code(
        "world.remove_components",
        &format!(r#"{{"entity":{entity},"components":["mid_ecs::InheritedDisabled"]}}"#),
    );
    assert_eq!(insert, remove, "both are the same refusal");
    assert_ne!(insert, code::INTERNAL_ERROR);
    assert!(!f.world.is_effectively_disabled(e));
}

#[test]
fn spawning_with_disabled_gives_a_disabled_entity() {
    let mut f = Fixture::new();
    let result = f.ok(
        "world.spawn_entity",
        r#"{"components":{"test::Health":{"current":1,"max":2},"mid_ecs::Disabled":{}}}"#,
    );
    let e = Entity::from_ffi(result.get("entity").unwrap().as_u64().unwrap());
    assert!(f.world.is_disabled(e));
    assert!(health_ids(&mut f, "").is_empty());
}

#[test]
fn world_stats_counts_storage_so_disabled_entities_stay_in_it() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    let before = f.ok("world.stats", "{}");
    set(&mut f, e, true);
    let after = f.ok("world.stats", "{}");
    assert_eq!(
        before.get("entities"),
        after.get("entities"),
        "disabling removes nothing"
    );
}

// ── watching a query ──────────────────────────────────────────────────────

#[test]
fn a_query_watch_reports_a_disabled_entity_as_gone_and_an_enabled_one_as_new() {
    let mut f = Fixture::new();
    let a = f.healthy(1);
    let b = f.healthy(2);
    let started = f.ok(WATCH, r#"{"with":["test::Health"]}"#);
    assert_eq!(started.get("total"), Some(&json("2")));
    assert!(f.events().is_empty());

    set(&mut f, b, true);
    let events = f.events();
    assert_eq!(events.len(), 1);
    assert_eq!(
        events[0].get("removed"),
        Some(&Value::List(vec![Value::from_u64(id(b))]))
    );

    set(&mut f, b, false);
    let events = f.events();
    assert_eq!(events.len(), 1);
    let added = events[0].get("added").unwrap().as_list().unwrap();
    assert_eq!(added.len(), 1);
    assert_eq!(added[0].get("entity"), Some(&Value::from_u64(id(b))));
    let _ = a;
}

#[test]
fn a_query_watch_with_include_disabled_does_not_see_the_change() {
    let mut f = Fixture::new();
    let _a = f.healthy(1);
    let b = f.healthy(2);
    f.ok(
        WATCH,
        r#"{"with":["test::Health"],"include_disabled":true}"#,
    );
    set(&mut f, b, true);
    assert!(f.events().is_empty());
}

// ── discovery ─────────────────────────────────────────────────────────────

#[test]
fn discover_lists_the_new_method_and_the_new_query_parameter() {
    let mut f = Fixture::new();
    let document = f.ok("rpc.discover", "{}");
    let methods = document.get("methods").unwrap().as_list().unwrap();
    let find = |name: &str| {
        methods
            .iter()
            .find(|m| m.get("name") == Some(&Value::from(name)))
            .unwrap_or_else(|| panic!("{name} is not listed"))
    };
    let params = |m: &Value| -> Vec<(String, bool)> {
        m.get("params")
            .unwrap()
            .as_list()
            .unwrap()
            .iter()
            .map(|p| {
                (
                    p.get("name").unwrap().as_str().unwrap().to_string(),
                    p.get("required").and_then(Value::as_bool).unwrap_or(false),
                )
            })
            .collect()
    };
    assert_eq!(
        params(find(SET)),
        [("entity".to_string(), true), ("disabled".to_string(), true)]
    );
    assert!(params(find(QUERY)).contains(&("include_disabled".to_string(), false)));
    assert!(params(find(WATCH)).contains(&("include_disabled".to_string(), false)));
}
