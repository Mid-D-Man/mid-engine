// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "tests/framing.rs"
// ============================================================================
//! JSON-RPC itself, and `rpc.discover`.

use mid_reflect::Value;

use super::{failure, json, keys, Fixture};
use crate::code;

#[test]
fn text_that_is_not_json_is_a_parse_error_with_a_null_id() {
    let mut f = Fixture::new();
    for text in [
        "",
        "nonsense",
        "{\"jsonrpc\":\"2.0\",",
        "{} {}",
        "{\"a\":1,\"a\":2}",
    ] {
        let reply = f.raw(text).unwrap();
        assert_eq!(reply.get("id"), Some(&Value::Null), "{text}");
        assert_eq!(failure(&reply).code, code::PARSE_ERROR, "{text}");
    }
}

#[test]
fn a_request_nested_past_the_depth_limit_is_a_parse_error() {
    let mut f = Fixture::new();
    let text = "[".repeat(100_000);
    assert_eq!(failure(&f.raw(&text).unwrap()).code, code::PARSE_ERROR);
}

#[test]
fn invalid_requests_say_so_and_echo_an_id_only_when_it_is_one() {
    let mut f = Fixture::new();
    for (text, id) in [
        ("5", "null"),
        ("\"rpc.discover\"", "null"),
        ("{}", "null"),
        (r#"{"id":1,"method":"rpc.discover"}"#, "1"),
        (r#"{"jsonrpc":"1.0","id":1,"method":"rpc.discover"}"#, "1"),
        (
            r#"{"jsonrpc":2.0,"id":"a","method":"rpc.discover"}"#,
            "\"a\"",
        ),
        (r#"{"jsonrpc":"2.0","id":1}"#, "1"),
        (r#"{"jsonrpc":"2.0","id":1,"method":5}"#, "1"),
        (
            r#"{"jsonrpc":"2.0","id":1,"method":"rpc.discover","params":"x"}"#,
            "1",
        ),
        (
            r#"{"jsonrpc":"2.0","id":1,"method":"rpc.discover","params":null}"#,
            "1",
        ),
        (
            r#"{"jsonrpc":"2.0","id":true,"method":"rpc.discover"}"#,
            "null",
        ),
        (
            r#"{"jsonrpc":"2.0","id":[1],"method":"rpc.discover"}"#,
            "null",
        ),
        (
            r#"{"jsonrpc":"2.0","id":{},"method":"rpc.discover"}"#,
            "null",
        ),
        // An invalid request is answered even without an id.
        (r#"{"jsonrpc":"2.0","method":5}"#, "null"),
    ] {
        let reply = f.raw(text).unwrap_or_else(|| panic!("no reply to {text}"));
        assert_eq!(reply.get("id"), Some(&json(id)), "{text}");
        assert_eq!(failure(&reply).code, code::INVALID_REQUEST, "{text}");
    }
}

#[test]
fn every_kind_of_id_comes_back_as_it_was() {
    let mut f = Fixture::new();
    for id in [
        "0",
        "-3",
        "1.5",
        "18446744073709551615",
        "\"\"",
        "\"a-1\"",
        "null",
    ] {
        let reply = f
            .raw(&format!(
                r#"{{"jsonrpc":"2.0","id":{id},"method":"world.list_resources"}}"#
            ))
            .unwrap();
        assert_eq!(reply.get("id"), Some(&json(id)), "{id}");
        assert!(reply.get("result").is_some(), "{id}");
    }
}

#[test]
fn an_unknown_method_is_method_not_found() {
    let mut f = Fixture::new();
    for name in ["", "world", "world.explode", "World.query", "rpc.other"] {
        assert_eq!(f.code(name, "{}"), code::METHOD_NOT_FOUND, "{name}");
    }
}

#[test]
fn a_notification_runs_and_is_not_answered() {
    let mut f = Fixture::new();
    assert_eq!(
        f.raw(r#"{"jsonrpc":"2.0","method":"world.spawn_entity"}"#),
        None
    );
    assert_eq!(f.world.entity_count(), 1);
    for text in [
        r#"{"jsonrpc":"2.0","method":"world.explode"}"#,
        r#"{"jsonrpc":"2.0","method":"world.despawn_entity"}"#,
        r#"{"jsonrpc":"2.0","method":"world.despawn_entity","params":[1]}"#,
        r#"{"jsonrpc":"2.0","method":"world.despawn_entity","params":{"entity":1}}"#,
    ] {
        assert_eq!(f.raw(text), None, "{text}");
    }
}

#[test]
fn a_batch_is_answered_in_order_without_its_notifications() {
    let mut f = Fixture::new();
    let reply = f
        .raw(
            r#"[
                {"jsonrpc":"2.0","id":1,"method":"world.spawn_entity"},
                {"jsonrpc":"2.0","method":"world.spawn_entity"},
                7,
                {"jsonrpc":"2.0","id":2,"method":"world.nothing"},
                {"jsonrpc":"2.0","id":3,"method":"world.stats"}
            ]"#,
        )
        .unwrap();
    let replies = reply.as_list().unwrap();
    let ids: Vec<&Value> = replies.iter().map(|r| r.get("id").unwrap()).collect();
    assert_eq!(ids, [&json("1"), &Value::Null, &json("2"), &json("3")]);
    assert_eq!(failure(&replies[1]).code, code::INVALID_REQUEST);
    assert_eq!(failure(&replies[2]).code, code::METHOD_NOT_FOUND);
    // Requests run in order: the last one sees both spawns.
    let stats = replies[3].get("result").unwrap();
    assert_eq!(stats.get("entities"), Some(&json("2")));
}

#[test]
fn an_empty_batch_is_one_error_and_a_batch_of_notifications_nothing() {
    let mut f = Fixture::new();
    let reply = f.raw("[]").unwrap();
    assert_eq!(failure(&reply).code, code::INVALID_REQUEST);
    assert_eq!(
        f.raw(r#"[{"jsonrpc":"2.0","method":"world.spawn_entity"}]"#),
        None
    );
    assert_eq!(f.world.entity_count(), 1);
}

#[test]
fn parameters_are_named_strict_and_required_ones_checked() {
    let mut f = Fixture::new();
    for (method, params) in [
        ("world.despawn_entity", "[1]"),
        ("world.despawn_entity", "{}"),
        ("world.despawn_entity", r#"{"entity":1,"force":true}"#),
        ("world.spawn_entity", r#"{"component":{}}"#),
        ("rpc.discover", r#"{"verbose":true}"#),
    ] {
        assert_eq!(
            f.code(method, params),
            code::INVALID_PARAMS,
            "{method} {params}"
        );
    }
    assert_eq!(
        f.world.entity_count(),
        0,
        "a refused request must not have run"
    );
    // No `params` at all is the empty object.
    let reply = f
        .raw(r#"{"jsonrpc":"2.0","id":1,"method":"world.list_resources"}"#)
        .unwrap();
    assert!(reply.get("result").is_some());
}

#[test]
fn a_missing_parameter_is_said_before_anything_is_looked_up() {
    let mut f = Fixture::new();
    for (method, params) in [
        ("world.insert_resources", r#"{"resource":"nope"}"#),
        ("world.mutate_resources", r#"{"resource":"nope","path":""}"#),
        (
            "world.mutate_components",
            r#"{"entity":1,"component":"nope","path":""}"#,
        ),
        ("world.insert_components", r#"{"entity":1}"#),
    ] {
        assert_eq!(f.code(method, params), code::INVALID_PARAMS, "{method}");
    }
}

#[test]
fn an_array_is_refused_even_by_a_method_that_needs_nothing() {
    let mut f = Fixture::new();
    for params in ["[]", "[1]"] {
        for method in ["world.stats", "world.spawn_entity", "world.query"] {
            assert_eq!(
                f.code(method, params),
                code::INVALID_PARAMS,
                "{method} {params}"
            );
        }
    }
    assert_eq!(f.world.entity_count(), 0);
}

#[test]
fn error_messages_name_what_was_wrong() {
    let mut f = Fixture::new();
    let unknown = f.err("world.despawn_entity", r#"{"entity":1,"force":true}"#);
    assert!(unknown.message.contains("`force`"), "{}", unknown.message);
    let missing = f.err("world.despawn_entity", "{}");
    assert!(missing.message.contains("`entity`"), "{}", missing.message);
    assert!(missing.data.is_none());
}

const BASE_METHODS: [&str; 39] = [
    "rpc.discover",
    "registry.schema",
    "world.stats",
    "world.changed_tables",
    "world.query",
    "world.get_components",
    "world.list_components",
    "world.insert_components",
    "world.remove_components",
    "world.mutate_components",
    "world.set_component_enabled",
    "world.spawn_entity",
    "world.despawn_entity",
    "world.reparent_entities",
    "world.clone_entity",
    "world.set_disabled",
    "world.resolve_path",
    "world.entity_path",
    "world.capture_prefab",
    "world.add_prefab",
    "world.spawn_prefab",
    "world.set_prefab_recording",
    "world.list_prefabs",
    "world.get_prefab",
    "world.remove_prefab",
    "world.prefab_changes",
    "world.revert_prefab",
    "world.prefab_apply_targets",
    "world.apply_prefab",
    "world.unpack_prefab",
    "world.save_prefab_variant",
    "world.list_resources",
    "world.get_resources",
    "world.insert_resources",
    "world.remove_resources",
    "world.mutate_resources",
    "world.get_components+watch",
    "world.query+watch",
    "world.unwatch",
];

#[test]
fn discover_lists_exactly_the_methods_of_this_build_and_each_one_answers() {
    let mut f = Fixture::new();
    let document = f.ok("rpc.discover", "{}");
    assert_eq!(document.get("openrpc"), Some(&Value::from("1.3.2")));
    let info = document.get("info").unwrap();
    assert_eq!(info.get("title"), Some(&Value::from("mid-remote")));
    assert_eq!(
        info.get("version"),
        Some(&Value::from(env!("CARGO_PKG_VERSION")))
    );

    let methods = document.get("methods").unwrap().as_list().unwrap();
    let names: Vec<&str> = methods
        .iter()
        .map(|m| m.get("name").unwrap().as_str().unwrap())
        .collect();
    let mut expected = BASE_METHODS.to_vec();
    if cfg!(feature = "app") {
        expected.extend(["world.pause", "world.resume", "world.step"]);
    }
    assert_eq!(names, expected);

    for method in methods {
        let name = method.get("name").unwrap().as_str().unwrap().to_string();
        assert_eq!(
            keys(method),
            ["name", "summary", "paramStructure", "params", "result"]
        );
        // Whatever it makes of no parameters, it is there.
        let reply = f
            .raw(&format!(r#"{{"jsonrpc":"2.0","id":1,"method":"{name}"}}"#))
            .unwrap();
        if reply.get("error").is_some() {
            assert_ne!(failure(&reply).code, code::METHOD_NOT_FOUND, "{name}");
            assert_ne!(failure(&reply).code, code::INTERNAL_ERROR, "{name}");
        }
    }
}

#[test]
fn discover_says_which_parameters_are_required() {
    let mut f = Fixture::new();
    let document = f.ok("rpc.discover", "{}");
    let method = document
        .get("methods")
        .unwrap()
        .as_list()
        .unwrap()
        .iter()
        .find(|m| m.get("name") == Some(&Value::from("world.get_components")))
        .unwrap();
    assert_eq!(
        method.get("params").unwrap(),
        &json(
            r#"[{"name":"entity","required":true,"schema":{}},
                {"name":"components","required":false,"schema":{}},
                {"name":"strict","required":false,"schema":{}}]"#
        )
    );
}
