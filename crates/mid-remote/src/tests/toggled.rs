// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "tests/"
// ============================================================================
//! Switching a component off over the wire: `world.set_component_enabled`,
//! how `world.query` (with and without `name`) and its watch treat an off
//! component, `include_toggled`, and the `off` list of `world.get_components`.

use mid_ecs::Entity;
use mid_reflect::Value;

use super::{id, json, Fixture, Health, Mood};
use crate::code;

const SET: &str = "world.set_component_enabled";
const QUERY: &str = "world.query";
const WATCH: &str = "world.query+watch";
const GET: &str = "world.get_components";

/// A fixture whose `Health` (Archetype Core) and `Mood` (Sparse Shell) can be
/// switched off.
fn fixture() -> Fixture {
    let mut f = Fixture::new();
    f.world.register_toggleable::<Health>().unwrap();
    f.world.register_toggleable::<Mood>().unwrap();
    f
}

fn set(f: &mut Fixture, e: Entity, component: &str, enabled: bool) -> Value {
    f.ok(
        SET,
        &format!(
            r#"{{"entity":{},"component":"{component}","enabled":{enabled}}}"#,
            id(e)
        ),
    )
}

fn found(result: &Value) -> Vec<u64> {
    let mut v: Vec<u64> = result
        .get("rows")
        .unwrap()
        .as_list()
        .unwrap()
        .iter()
        .map(|row| row.get("entity").unwrap().as_u64().unwrap())
        .collect();
    v.sort_unstable();
    v
}

fn sorted(mut v: Vec<u64>) -> Vec<u64> {
    v.sort_unstable();
    v
}

fn ids(f: &mut Fixture, extra: &str) -> Vec<u64> {
    found(&f.ok(QUERY, &format!(r#"{{"with":["test::Health"]{extra}}}"#)))
}

// ── world.set_component_enabled ───────────────────────────────────────────

#[test]
fn set_component_enabled_switches_and_says_whether_anything_changed() {
    let mut f = fixture();
    let e = f.healthy(1);
    let changed = |v: &Value| v.get("changed").and_then(Value::as_bool).unwrap();
    assert!(changed(&set(&mut f, e, "test::Health", false)));
    assert_eq!(f.world.is_component_enabled::<Health>(e), Some(false));
    assert!(
        !changed(&set(&mut f, e, "test::Health", false)),
        "already off: not an error, nothing changed"
    );
    assert!(changed(&set(&mut f, e, "test::Health", true)));
    assert_eq!(f.world.is_component_enabled::<Health>(e), Some(true));
    assert!(!changed(&set(&mut f, e, "test::Health", true)));
}

#[test]
fn set_component_enabled_works_on_a_sparse_shell_component_too() {
    let mut f = fixture();
    let e = f.world.spawn();
    f.world.insert(e, Mood(3));
    set(&mut f, e, "test::Mood", false);
    assert_eq!(f.world.is_component_enabled::<Mood>(e), Some(false));
    let seen = found(&f.ok(QUERY, r#"{"with":["test::Mood"]}"#));
    assert!(seen.is_empty(), "the query no longer sees it");
    let seen = found(&f.ok(
        QUERY,
        r#"{"with":["test::Mood"],"include_toggled":["test::Mood"]}"#,
    ));
    assert_eq!(seen, vec![id(e)]);
}

#[test]
fn set_component_enabled_says_why_it_refused() {
    let mut f = fixture();
    let e = f.healthy(1);
    let entity = id(e);
    let call = |f: &mut Fixture, component: &str, e: u64| {
        f.err(
            SET,
            &format!(r#"{{"entity":{e},"component":"{component}","enabled":false}}"#),
        )
    };

    assert_eq!(call(&mut f, "test::Nope", entity).code, code::UNKNOWN_TYPE);
    assert_eq!(call(&mut f, "test::Plain", entity).code, code::WRONG_KIND);
    let not_opted_in = call(&mut f, "test::Speed", entity);
    assert_eq!(not_opted_in.code, code::REFUSED);
    assert!(
        not_opted_in.message.contains("test::Speed"),
        "{}",
        not_opted_in.message
    );
    // Opted in, but this entity does not hold one.
    assert_eq!(call(&mut f, "test::Mood", entity).code, code::NOT_PRESENT);

    let gone = f.world.spawn();
    f.world.despawn(gone);
    let dead = call(&mut f, "test::Health", id(gone));
    assert_eq!(dead.code, code::ENTITY_NOT_ALIVE);
    assert_eq!(
        dead.data.unwrap().get("entity"),
        Some(&Value::from_u64(id(gone)))
    );
    assert_eq!(
        f.world.is_component_enabled::<Health>(e),
        Some(true),
        "every refusal changed nothing"
    );
}

#[test]
fn set_component_enabled_refuses_the_disabling_markers() {
    let mut f = fixture();
    let e = f.healthy(1);
    f.world.set_disabled(e, true);
    let error = f.err(
        SET,
        &format!(
            r#"{{"entity":{},"component":"mid_ecs::Disabled","enabled":false}}"#,
            id(e)
        ),
    );
    assert_eq!(error.code, code::REFUSED);
    assert!(f.world.is_disabled(e));
}

#[test]
fn set_component_enabled_checks_its_parameters() {
    let mut f = fixture();
    let e = f.healthy(1);
    let entity = id(e);
    for text in [r#""no""#, "0", "null", "[]"] {
        let error = f.err(
            SET,
            &format!(r#"{{"entity":{entity},"component":"test::Health","enabled":{text}}}"#),
        );
        assert_eq!(error.code, code::INVALID_PARAMS, "{text}");
        assert!(error.message.contains("enabled"), "{}", error.message);
    }
    for params in [
        r#"{"component":"test::Health","enabled":false}"#.to_string(),
        format!(r#"{{"entity":{entity},"enabled":false}}"#),
        format!(r#"{{"entity":{entity},"component":"test::Health"}}"#),
        format!(r#"{{"entity":{entity},"component":"test::Health","enabled":false,"x":1}}"#),
    ] {
        assert_eq!(f.code(SET, &params), code::INVALID_PARAMS, "{params}");
    }
    assert_eq!(f.world.is_component_enabled::<Health>(e), Some(true));
}

// ── queries ───────────────────────────────────────────────────────────────

#[test]
fn a_query_treats_an_off_component_as_absent_unless_include_toggled_names_it() {
    let mut f = fixture();
    let a = f.healthy(1);
    let b = f.healthy(2);
    let c = f.healthy(3);
    set(&mut f, b, "test::Health", false);
    assert_eq!(ids(&mut f, ""), sorted(vec![id(a), id(c)]));
    assert_eq!(
        ids(&mut f, r#","include_toggled":["test::Health"]"#),
        sorted(vec![id(a), id(b), id(c)])
    );
    assert_eq!(
        ids(&mut f, r#","include_toggled":[]"#),
        sorted(vec![id(a), id(c)])
    );
    // `total` follows what the query matches.
    let result = f.ok(QUERY, r#"{"with":["test::Health"]}"#);
    assert_eq!(result.get("total"), Some(&json("2")));
}

#[test]
fn without_matches_an_entity_whose_component_is_off() {
    let mut f = fixture();
    let a = f.healthy(1);
    let b = f.healthy(2);
    set(&mut f, b, "test::Health", false);
    let result = f.ok(QUERY, r#"{"without":["test::Health"]}"#);
    let seen = found(&result);
    assert!(seen.contains(&id(b)) && !seen.contains(&id(a)));
}

#[test]
fn select_and_has_read_an_off_component_as_absent_unless_lifted() {
    let mut f = fixture();
    let e = f.healthy(5);
    f.world.insert_static(e, super::Speed(2.0));
    set(&mut f, e, "test::Health", false);

    let row = |f: &mut Fixture, extra: &str| -> Value {
        let result = f.ok(
            QUERY,
            &format!(r#"{{"with":["test::Speed"],"select":["test::Health"],"has":["test::Health"]{extra}}}"#),
        );
        result.get("rows").unwrap().as_list().unwrap()[0].clone()
    };
    let plain = row(&mut f, "");
    assert_eq!(plain.get("components").unwrap().get("test::Health"), None);
    assert_eq!(
        plain.get("has").unwrap().get("test::Health"),
        Some(&Value::Bool(false))
    );
    let lifted = row(&mut f, r#","include_toggled":["test::Health"]"#);
    assert_eq!(
        lifted.get("components").unwrap().get("test::Health"),
        Some(&json(r#"{"current":5,"max":10}"#))
    );
    assert_eq!(
        lifted.get("has").unwrap().get("test::Health"),
        Some(&Value::Bool(true))
    );
}

#[test]
fn the_name_filter_treats_an_off_component_the_same_way() {
    let mut f = fixture();
    let e = f.named("hero", None);
    f.world.insert_static(
        e,
        Health {
            current: 8,
            max: 10,
        },
    );
    f.world.insert_static(e, super::Speed(1.0));
    set(&mut f, e, "test::Health", false);

    let row = |f: &mut Fixture, extra: &str| -> Value {
        let result = f.ok(
            QUERY,
            &format!(
                r#"{{"name":"hero","with":["test::Speed"],"select":["test::Health"],"has":["test::Health"]{extra}}}"#
            ),
        );
        assert_eq!(result.get("total"), Some(&json("1")));
        result.get("rows").unwrap().as_list().unwrap()[0].clone()
    };
    let plain = row(&mut f, "");
    assert_eq!(plain.get("components").unwrap().get("test::Health"), None);
    assert_eq!(
        plain.get("has").unwrap().get("test::Health"),
        Some(&Value::Bool(false))
    );
    let lifted = row(&mut f, r#","include_toggled":["test::Health"]"#);
    assert_eq!(
        lifted.get("components").unwrap().get("test::Health"),
        Some(&json(r#"{"current":8,"max":10}"#))
    );
    assert_eq!(
        lifted.get("has").unwrap().get("test::Health"),
        Some(&Value::Bool(true))
    );
    // A name filter that needs the off component finds nothing without the lift.
    let none = f.ok(QUERY, r#"{"name":"hero","with":["test::Health"]}"#);
    assert_eq!(none.get("total"), Some(&json("0")));
    let some = f.ok(
        QUERY,
        r#"{"name":"hero","with":["test::Health"],"include_toggled":["test::Health"]}"#,
    );
    assert_eq!(some.get("total"), Some(&json("1")));
}

#[test]
fn include_toggled_must_be_a_list_of_registered_component_names() {
    let mut f = fixture();
    f.healthy(1);
    for text in [r#""test::Health""#, "1", "null", r#"[1]"#] {
        let error = f.err(QUERY, &format!(r#"{{"include_toggled":{text}}}"#));
        assert_eq!(error.code, code::INVALID_PARAMS, "{text}");
        assert!(
            error.message.contains("include_toggled"),
            "{}",
            error.message
        );
    }
    assert_eq!(
        f.code(QUERY, r#"{"include_toggled":["test::Nope"]}"#),
        code::UNKNOWN_TYPE
    );
    assert_eq!(
        f.code(QUERY, r#"{"include_toggled":["test::Plain"]}"#),
        code::WRONG_KIND
    );
}

// ── direct access is not filtered ─────────────────────────────────────────

#[test]
fn get_components_reads_an_off_component_and_lists_it_under_off() {
    let mut f = fixture();
    let e = f.healthy(4);
    f.world.insert_static(e, super::Speed(2.0));
    let plain = f.ok(GET, &format!(r#"{{"entity":{}}}"#, id(e)));
    assert_eq!(plain.get("off"), None, "no key while nothing is off");

    set(&mut f, e, "test::Health", false);
    for params in [
        format!(r#"{{"entity":{}}}"#, id(e)),
        format!(
            r#"{{"entity":{},"components":["test::Health","test::Speed"]}}"#,
            id(e)
        ),
    ] {
        let result = f.ok(GET, &params);
        assert_eq!(
            result.get("components").unwrap().get("test::Health"),
            Some(&json(r#"{"current":4,"max":10}"#)),
            "still readable by handle, value kept"
        );
        assert_eq!(
            result.get("off"),
            Some(&json(r#"["test::Health"]"#)),
            "{params}"
        );
    }
    set(&mut f, e, "test::Health", true);
    let back = f.ok(GET, &format!(r#"{{"entity":{}}}"#, id(e)));
    assert_eq!(back.get("off"), None);
}

#[test]
fn list_components_still_names_an_off_component() {
    let mut f = fixture();
    let e = f.healthy(1);
    set(&mut f, e, "test::Health", false);
    let names = f.ok(
        "world.list_components",
        &format!(r#"{{"entity":{}}}"#, id(e)),
    );
    assert!(names
        .as_list()
        .unwrap()
        .contains(&Value::from("test::Health")));
}

#[test]
fn remove_components_removes_an_off_component_and_drops_the_off_state() {
    let mut f = fixture();
    let e = f.healthy(1);
    set(&mut f, e, "test::Health", false);
    let removed = f.ok(
        "world.remove_components",
        &format!(r#"{{"entity":{},"components":["test::Health"]}}"#, id(e)),
    );
    assert_eq!(removed.get("removed"), Some(&json(r#"["test::Health"]"#)));
    f.world.insert_static(e, Health { current: 9, max: 9 });
    assert_eq!(
        f.world.is_component_enabled::<Health>(e),
        Some(true),
        "a component put back after a removal starts on"
    );
    assert_eq!(ids(&mut f, ""), vec![id(e)]);
}

// ── watching ──────────────────────────────────────────────────────────────

#[test]
fn a_query_watch_reports_a_switched_off_component_as_a_row_that_left() {
    let mut f = fixture();
    let _a = f.healthy(1);
    let b = f.healthy(2);
    let started = f.ok(WATCH, r#"{"with":["test::Health"]}"#);
    assert_eq!(started.get("total"), Some(&json("2")));
    assert!(f.events().is_empty());

    set(&mut f, b, "test::Health", false);
    let events = f.events();
    assert_eq!(events.len(), 1);
    assert_eq!(
        events[0].get("removed"),
        Some(&Value::List(vec![Value::from_u64(id(b))]))
    );

    set(&mut f, b, "test::Health", true);
    let events = f.events();
    assert_eq!(events.len(), 1);
    let added = events[0].get("added").unwrap().as_list().unwrap();
    assert_eq!(added.len(), 1);
    assert_eq!(added[0].get("entity"), Some(&Value::from_u64(id(b))));
}

#[test]
fn a_query_watch_with_include_toggled_does_not_see_the_switch() {
    let mut f = fixture();
    let _a = f.healthy(1);
    let b = f.healthy(2);
    f.ok(
        WATCH,
        r#"{"with":["test::Health"],"include_toggled":["test::Health"]}"#,
    );
    set(&mut f, b, "test::Health", false);
    assert!(f.events().is_empty());
}

// ── discovery ─────────────────────────────────────────────────────────────

#[test]
fn discover_lists_the_new_method_and_the_new_query_parameter() {
    let mut f = fixture();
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
        [
            ("entity".to_string(), true),
            ("component".to_string(), true),
            ("enabled".to_string(), true)
        ]
    );
    assert!(params(find(QUERY)).contains(&("include_toggled".to_string(), false)));
    assert!(params(find(WATCH)).contains(&("include_toggled".to_string(), false)));
}
