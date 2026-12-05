//! Watches.

use mid_reflect::{TypeRegistry, Value};

use super::{id, json, Fixture, Health, Mood, Speed};
use crate::{code, MAX_WATCHES};

const ENTITY: &str = "world.get_components+watch";
const QUERY: &str = "world.query+watch";

fn entity(e: u64) -> String {
    format!(r#"{{"entity":{e}}}"#)
}

fn watch_number(result: &Value) -> u64 {
    result.get("watch").unwrap().as_u64().unwrap()
}

#[test]
fn an_entity_watch_starts_with_the_values_and_then_says_only_what_changed() {
    let mut f = Fixture::new();
    let e = f.healthy(5);
    f.world.insert(e, Mood(1));
    let started = f.ok(ENTITY, &entity(id(e)));
    assert_eq!(
        started,
        json(
            r#"{"watch":1,"components":{"test::Health":{"current":5,"max":10},"test::Mood":1},
                "missing":[]}"#
        )
    );
    assert_eq!(f.session.watch_count(), 1);
    assert!(f.events().is_empty());

    f.world.get_static_mut::<Health>(e).unwrap().current = 4;
    assert_eq!(
        f.events(),
        [json(
            r#"{"watch":1,"changed":{"test::Health":{"current":4,"max":10}},"removed":[]}"#
        )]
    );
    assert!(f.events().is_empty(), "a change is told once");

    f.world.remove::<Mood>(e);
    f.world.insert_static(e, Speed(1.0));
    assert_eq!(
        f.events(),
        [json(
            r#"{"watch":1,"changed":{"test::Speed":1.0},"removed":["test::Mood"]}"#
        )]
    );
}

#[test]
fn a_write_that_changes_nothing_is_not_an_event() {
    let mut f = Fixture::new();
    let e = f.healthy(5);
    f.ok(ENTITY, &entity(id(e)));
    f.world.get_static_mut::<Health>(e).unwrap().current = 5;
    assert!(f.events().is_empty());
}

#[test]
fn a_nan_that_stays_is_told_once() {
    let mut f = Fixture::new();
    let e = f.world.spawn();
    f.world.insert_static(e, Speed(1.0));
    f.ok(ENTITY, &entity(id(e)));
    f.ok(QUERY, r#"{"select":["test::Speed"]}"#);
    f.world.get_static_mut::<Speed>(e).unwrap().0 = f32::NAN;
    assert_eq!(f.events().len(), 2);
    assert!(f.events().is_empty());
    assert!(f.events().is_empty());
}

#[test]
fn a_watch_of_named_components_ignores_the_others() {
    let mut f = Fixture::new();
    let e = f.healthy(5);
    let started = f.ok(
        ENTITY,
        &format!(
            r#"{{"entity":{},"components":["test::Mood","test::Speed"]}}"#,
            id(e)
        ),
    );
    assert_eq!(
        started.get("missing"),
        Some(&json(r#"["test::Mood","test::Speed"]"#))
    );
    f.world.get_static_mut::<Health>(e).unwrap().current = 1;
    assert!(f.events().is_empty());
    f.world.insert(e, Mood(2));
    assert_eq!(
        f.events(),
        [json(
            r#"{"watch":1,"changed":{"test::Mood":2},"removed":[]}"#
        )]
    );
}

#[test]
fn despawning_the_entity_ends_its_watch() {
    let mut f = Fixture::new();
    let e = f.healthy(5);
    f.ok(ENTITY, &entity(id(e)));
    f.world.despawn(e);
    assert_eq!(f.events(), [json(r#"{"watch":1,"despawned":true}"#)]);
    assert_eq!(f.session.watch_count(), 0);
    assert!(f.events().is_empty());
}

#[test]
fn a_query_watch_reports_rows_that_came_changed_and_left() {
    let mut f = Fixture::new();
    let a = f.healthy(1);
    let b = f.healthy(2);
    let started = f.ok(
        QUERY,
        r#"{"with":["test::Health"],"select":["test::Health"],"has":["test::Mood"]}"#,
    );
    assert_eq!(started.get("watch"), Some(&json("1")));
    assert_eq!(started.get("total"), Some(&json("2")));
    assert_eq!(started.get("count"), Some(&json("2")));
    assert_eq!(started.get("rows").unwrap().as_list().unwrap().len(), 2);
    assert!(f.events().is_empty());

    let c = f.healthy(3);
    f.world.get_static_mut::<Health>(a).unwrap().current = 9;
    f.world.despawn(b);
    let row = |e, current: u32| {
        format!(
            r#"{{"entity":{},"components":{{"test::Health":{{"current":{current},"max":10}}}},
                "has":{{"test::Mood":false}}}}"#,
            id(e)
        )
    };
    assert_eq!(
        f.events(),
        [json(&format!(
            r#"{{"watch":1,"added":[{}],"changed":[{}],"removed":[{}]}}"#,
            row(c, 3),
            row(a, 9),
            id(b)
        ))]
    );
    assert!(f.events().is_empty());

    // Only presence changed.
    f.world.insert(a, Mood(1));
    let events = f.events();
    assert_eq!(events.len(), 1);
    let changed = events[0].get("changed").unwrap().as_list().unwrap();
    assert_eq!(changed[0].get("has"), Some(&json(r#"{"test::Mood":true}"#)));
}

#[test]
fn a_row_that_only_moves_between_tables_is_not_a_change() {
    let mut f = Fixture::new();
    let a = f.healthy(1);
    let _b = f.healthy(2);
    f.ok(
        QUERY,
        r#"{"with":["test::Health"],"select":["test::Health"]}"#,
    );
    f.world.insert_static(a, Speed(1.0));
    assert!(f.events().is_empty());
}

#[test]
fn a_watch_does_not_take_what_a_query_uses_to_follow_changes() {
    let mut f = Fixture::new();
    for params in [
        r#"{"added":[]}"#,
        r#"{"changed":[]}"#,
        r#"{"since":0}"#,
        r#"{"limit":1}"#,
        r#"{"offset":1}"#,
    ] {
        assert_eq!(f.code(QUERY, params), code::INVALID_PARAMS, "{params}");
    }
    assert_eq!(f.session.watch_count(), 0);
}

#[test]
fn a_watch_that_cannot_start_is_not_kept() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    assert_eq!(f.code(QUERY, r#"{"with":["nope"]}"#), code::UNKNOWN_TYPE);
    assert_eq!(
        f.code(
            ENTITY,
            &format!(r#"{{"entity":{},"components":["nope"]}}"#, id(e))
        ),
        code::UNKNOWN_TYPE
    );
    f.world.despawn(e);
    assert_eq!(f.code(ENTITY, &entity(id(e))), code::ENTITY_NOT_ALIVE);
    assert_eq!(f.session.watch_count(), 0);
}

#[test]
fn unwatch_stops_one_watch_and_numbers_are_not_reused() {
    let mut f = Fixture::new();
    let first = watch_number(&f.ok(QUERY, "{}"));
    let second = watch_number(&f.ok(QUERY, "{}"));
    assert_eq!((first, second), (1, 2));
    assert_eq!(
        f.ok("world.unwatch", r#"{"watch":1}"#),
        json(r#"{"removed":true}"#)
    );
    assert_eq!(
        f.ok("world.unwatch", r#"{"watch":1}"#),
        json(r#"{"removed":false}"#)
    );
    f.world.spawn();
    let events = f.events();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].get("watch"), Some(&json("2")));
    assert_eq!(watch_number(&f.ok(QUERY, "{}")), 3);
    assert_eq!(
        f.code("world.unwatch", r#"{"watch":-1}"#),
        code::INVALID_PARAMS
    );
    f.session.clear_watches();
    assert_eq!(f.session.watch_count(), 0);
}

#[test]
fn a_session_holds_only_so_many_watches() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    for _ in 0..MAX_WATCHES {
        f.ok(QUERY, "{}");
    }
    assert_eq!(f.code(QUERY, "{}"), code::WATCH_LIMIT);
    assert_eq!(f.code(ENTITY, &entity(id(e))), code::WATCH_LIMIT);
    assert_eq!(f.session.watch_count(), MAX_WATCHES);
    f.ok("world.unwatch", r#"{"watch":1}"#);
    f.ok(ENTITY, &entity(id(e)));
}

#[test]
fn a_watch_asked_for_without_an_id_is_not_started() {
    let mut f = Fixture::new();
    assert_eq!(
        f.raw(r#"{"jsonrpc":"2.0","method":"world.query+watch"}"#),
        None
    );
    assert_eq!(f.session.watch_count(), 0);
    // An id of null is still a request.
    assert!(f
        .raw(r#"{"jsonrpc":"2.0","id":null,"method":"world.query+watch"}"#)
        .is_some());
    assert_eq!(f.session.watch_count(), 1);
}

#[test]
fn a_watch_that_starts_to_fail_says_why_and_ends() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    f.ok(ENTITY, &entity(id(e)));
    f.ok(QUERY, r#"{"with":["test::Health"]}"#);
    // An empty registry reflects nothing, and knows no query's names.
    f.world.set_type_registry(TypeRegistry::new());
    let events = f.events();
    assert_eq!(events.len(), 2);
    assert_eq!(
        events[0],
        json(r#"{"watch":1,"changed":{},"removed":["test::Health"]}"#)
    );
    assert_eq!(
        events[1].get("error").unwrap().get("code"),
        Some(&Value::Int(code::UNKNOWN_TYPE))
    );
    assert_eq!(events[1].get("closed"), Some(&Value::Bool(true)));
    assert_eq!(events[1].get("watch"), Some(&json("2")));
    assert_eq!(f.session.watch_count(), 1);

    f.world.remove_resource::<TypeRegistry>();
    let events = f.events();
    assert_eq!(
        events[0].get("error").unwrap().get("code"),
        Some(&Value::Int(code::NO_REGISTRY))
    );
    assert_eq!(f.session.watch_count(), 0);
}
