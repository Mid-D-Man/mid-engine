//! Resources by name.

use mid_reflect::Value;

use super::{json, Fixed, Fixture, Score};
use crate::code;

fn named(name: &str) -> String {
    format!(r#"{{"resource":"{name}"}}"#)
}

#[test]
fn the_list_is_every_registered_resource_present_or_not() {
    let mut f = Fixture::new();
    assert_eq!(
        f.ok("world.list_resources", "{}"),
        json(r#"["test::Score","test::Fixed"]"#)
    );
}

#[test]
fn a_resource_can_be_inserted_read_changed_and_removed() {
    let mut f = Fixture::new();
    let score = named("test::Score");
    assert_eq!(f.code("world.get_resources", &score), code::NOT_PRESENT);

    let inserted = f.ok(
        "world.insert_resources",
        r#"{"resource":"test::Score","value":{"points":3}}"#,
    );
    assert_eq!(inserted, Value::Null);
    assert_eq!(
        f.ok("world.get_resources", &score),
        json(r#"{"value":{"points":3}}"#)
    );
    f.ok(
        "world.mutate_resources",
        r#"{"resource":"test::Score","path":"points","value":8}"#,
    );
    assert_eq!(f.world.get_resource::<Score>(), Some(&Score { points: 8 }));
    assert_eq!(
        f.ok("world.remove_resources", &score),
        json(r#"{"removed":true}"#)
    );
    assert_eq!(f.world.get_resource::<Score>(), None);
    assert_eq!(
        f.ok("world.remove_resources", &score),
        json(r#"{"removed":false}"#)
    );
}

#[test]
fn resource_errors_change_nothing() {
    let mut f = Fixture::new();
    f.world.insert_resource(Score { points: 1 });
    f.world.insert_resource(Fixed { v: 1 });
    for (method, params, expected) in [
        ("world.get_resources", named("nope"), code::UNKNOWN_TYPE),
        (
            "world.get_resources",
            named("test::Health"),
            code::WRONG_KIND,
        ),
        (
            "world.get_resources",
            r#"{"resource":1}"#.to_string(),
            code::INVALID_PARAMS,
        ),
        (
            "world.insert_resources",
            r#"{"resource":"test::Score","value":{"points":-1}}"#.to_string(),
            code::BAD_VALUE,
        ),
        (
            "world.insert_resources",
            r#"{"resource":"test::Score","value":null}"#.to_string(),
            code::BAD_VALUE,
        ),
        (
            "world.insert_resources",
            r#"{"resource":"test::Score"}"#.to_string(),
            code::INVALID_PARAMS,
        ),
        (
            "world.mutate_resources",
            r#"{"resource":"test::Score","path":"nope","value":2}"#.to_string(),
            code::BAD_VALUE,
        ),
        (
            "world.mutate_resources",
            r#"{"resource":"test::Score","path":2,"value":2}"#.to_string(),
            code::INVALID_PARAMS,
        ),
        (
            "world.remove_resources",
            named("test::Fixed"),
            code::REFUSED,
        ),
    ] {
        assert_eq!(f.code(method, &params), expected, "{method} {params}");
    }
    assert_eq!(f.world.get_resource::<Score>(), Some(&Score { points: 1 }));
    assert_eq!(f.world.get_resource::<Fixed>(), Some(&Fixed { v: 1 }));
}

#[test]
fn mutating_an_absent_resource_is_not_present() {
    let mut f = Fixture::new();
    assert_eq!(
        f.code(
            "world.mutate_resources",
            r#"{"resource":"test::Score","path":"points","value":2}"#
        ),
        code::NOT_PRESENT
    );
    assert_eq!(f.world.get_resource::<Score>(), None);
}
