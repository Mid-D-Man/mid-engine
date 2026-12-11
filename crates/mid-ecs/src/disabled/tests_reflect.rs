// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-disabling.md, section "tests_reflect.rs"
// ============================================================================
//! Tests for `disabled.rs` that need the `reflect` feature: the two markers
//! as registered components (`Disabled` editable by name, `InheritedDisabled`
//! read-only), cloning and copying entities that carry them, and the
//! `include_disabled` key of the JSON query.

use mid_reflect::{impl_reflect_struct, Reflect, TypeRegistry, Value};

use super::*;
use crate::reflect::{register_component, register_core_components, ComponentReflectError};
use crate::reflect_clone::CloneOptions;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Hp {
    n: i32,
}
impl_reflect_struct!("test::Hp" => Hp { n: i32 });

const DISABLED: &str = "mid_ecs::Disabled";
const INHERITED: &str = "mid_ecs::InheritedDisabled";

fn registry() -> TypeRegistry {
    let mut r = TypeRegistry::new();
    register_core_components(&mut r).unwrap();
    register_component::<Hp>(&mut r).unwrap();
    r
}

fn world() -> World {
    let mut w = World::new();
    w.set_type_registry(registry());
    w.enable_hierarchy();
    w
}

fn marks(w: &World, e: Entity) -> (bool, bool) {
    (
        w.has_static::<Disabled>(e),
        w.has_static::<InheritedDisabled>(e),
    )
}

/// A parent with two children and a grandchild, all with `Hp`.
fn family(w: &mut World) -> [Entity; 4] {
    let parent = w.spawn();
    let a = w.spawn_child(parent).unwrap();
    let b = w.spawn_child(parent).unwrap();
    let grand = w.spawn_child(a).unwrap();
    for (i, e) in [parent, a, b, grand].into_iter().enumerate() {
        w.insert_static(e, Hp { n: i as i32 });
    }
    [parent, a, b, grand]
}

// ── by name ───────────────────────────────────────────────────────────────

#[test]
fn both_markers_are_registered_as_components() {
    let r = registry();
    for name in [DISABLED, INHERITED] {
        assert!(
            r.iter().any(|registration| registration.name() == name),
            "{name} is registered"
        );
    }
}

#[test]
fn disabled_is_inserted_and_removed_by_name_and_the_subtree_follows() {
    let mut w = world();
    let [parent, a, b, grand] = family(&mut w);
    let r = registry();
    let unit = Disabled.to_value();

    w.insert_reflected(&r, parent, DISABLED, &unit).unwrap();
    assert!(w.has_reflected(&r, parent, DISABLED).unwrap());
    assert!(!w.has_reflected(&r, parent, INHERITED).unwrap());
    for e in [a, b, grand] {
        assert_eq!(marks(&w, e), (false, true), "{e:?}");
        assert!(w.has_reflected(&r, e, INHERITED).unwrap());
    }

    assert!(w.remove_reflected(&r, parent, DISABLED).unwrap());
    assert!(
        !w.remove_reflected(&r, parent, DISABLED).unwrap(),
        "already gone"
    );
    for e in [parent, a, b, grand] {
        assert_eq!(marks(&w, e), (false, false), "{e:?}");
    }
}

#[test]
fn inserting_disabled_by_name_twice_changes_nothing() {
    let mut w = world();
    let e = w.spawn();
    let r = registry();
    let unit = Disabled.to_value();
    w.insert_reflected(&r, e, DISABLED, &unit).unwrap();
    w.insert_reflected(&r, e, DISABLED, &unit).unwrap();
    assert_eq!(marks(&w, e), (true, false));
}

#[test]
fn applying_disabled_needs_it_to_be_there() {
    let mut w = world();
    let e = w.spawn();
    let r = registry();
    let unit = Disabled.to_value();
    assert!(matches!(
        w.apply_reflected(&r, e, DISABLED, &unit),
        Err(ComponentReflectError::Missing { .. })
    ));
    w.set_disabled(e, true);
    w.apply_reflected(&r, e, DISABLED, &unit).unwrap();
}

#[test]
fn a_value_that_is_not_a_unit_struct_is_refused_and_changes_nothing() {
    let mut w = world();
    let e = w.spawn();
    let r = registry();
    assert!(w
        .insert_reflected(&r, e, DISABLED, &Value::Str("on".into()))
        .is_err());
    assert_eq!(marks(&w, e), (false, false));
}

#[test]
fn a_dead_entity_is_not_alive_for_either_marker() {
    let mut w = world();
    let e = w.spawn();
    w.despawn(e);
    let r = registry();
    assert!(matches!(
        w.insert_reflected(&r, e, DISABLED, &Disabled.to_value()),
        Err(ComponentReflectError::NotAlive(_))
    ));
}

#[test]
fn inherited_disabled_can_be_read_but_never_written() {
    let mut w = world();
    let [parent, a, _, _] = family(&mut w);
    w.set_disabled(parent, true);
    let r = registry();
    let unit = InheritedDisabled.to_value();

    assert_eq!(w.reflect_component(&r, a, INHERITED).unwrap(), unit);
    assert!(matches!(
        w.insert_reflected(&r, parent, INHERITED, &unit),
        Err(ComponentReflectError::Refused { .. })
    ));
    assert!(matches!(
        w.apply_reflected(&r, a, INHERITED, &unit),
        Err(ComponentReflectError::Refused { .. })
    ));
    assert!(matches!(
        w.remove_reflected(&r, a, INHERITED),
        Err(ComponentReflectError::Refused { .. })
    ));
    assert_eq!(marks(&w, a), (false, true), "refusing left it alone");
    assert_eq!(marks(&w, parent), (true, false));
}

#[test]
fn an_entity_reflection_lists_the_markers_it_carries() {
    let mut w = world();
    let [parent, a, b, _] = family(&mut w);
    w.set_disabled(parent, true);
    w.set_disabled(b, true);
    let r = registry();
    let names = |e: Entity| -> Vec<String> {
        let refl = w.reflect_entity(&r, e).unwrap();
        assert_eq!(refl.unreflected, 0, "both markers are registered");
        refl.components
            .into_iter()
            .map(|(n, _)| n)
            .filter(|n| n == DISABLED || n == INHERITED)
            .collect()
    };
    assert_eq!(names(parent), [DISABLED]);
    assert_eq!(names(a), [INHERITED]);
    assert_eq!(names(b), [DISABLED], "own marker, not both");
}

// ── clone and copy ────────────────────────────────────────────────────────

#[test]
fn cloning_a_disabled_entity_gives_a_disabled_copy() {
    let mut w = world();
    let [parent, ..] = family(&mut w);
    w.set_disabled(parent, true);
    let report = w.clone_entity(parent, &CloneOptions::new()).unwrap();
    assert!(report.is_complete(), "{:?}", report.skipped);
    let copy = report.copy_of(parent).unwrap();
    assert_eq!(marks(&w, copy), (true, false));
    assert_eq!(w.get_static::<Hp>(copy), Some(&Hp { n: 0 }));
}

#[test]
fn cloning_an_inherited_entity_does_not_copy_the_marker() {
    let mut w = world();
    let [parent, a, ..] = family(&mut w);
    w.set_disabled(parent, true);
    let report = w.clone_entity(a, &CloneOptions::new()).unwrap();
    assert!(
        report.is_complete(),
        "the engine-kept marker is rebuilt, not skipped: {:?}",
        report.skipped
    );
    let copy = report.copy_of(a).unwrap();
    assert_eq!(w.parent(copy), None, "a plain clone is a root");
    assert_eq!(marks(&w, copy), (false, false));
}

#[test]
fn the_engine_kept_marker_is_never_an_unregistered_component() {
    // A registry that holds no core components at all: the markers are not
    // registered, but the one the engine rebuilds is still accounted for.
    let mut w = World::new();
    let mut r = TypeRegistry::new();
    register_component::<Hp>(&mut r).unwrap();
    w.set_type_registry(r);
    w.enable_hierarchy();
    let [parent, a, ..] = family(&mut w);
    w.set_disabled(parent, true);
    assert!(w.has_static::<InheritedDisabled>(a));
    let report = w.clone_entity(a, &CloneOptions::new()).unwrap();
    assert!(report.is_complete(), "{:?}", report.skipped);
}

#[test]
fn the_marker_of_a_copy_comes_from_the_copys_new_parent() {
    let mut w = world();
    let [parent, a, ..] = family(&mut w);
    let enabled_home = w.spawn();
    let disabled_home = w.spawn();
    w.set_disabled(parent, true);
    w.set_disabled(disabled_home, true);

    let under = |w: &mut World, home| {
        let report = w.clone_entity(a, &CloneOptions::new().under(home)).unwrap();
        report.copy_of(a).unwrap()
    };
    let in_enabled = under(&mut w, enabled_home);
    let in_disabled = under(&mut w, disabled_home);
    assert_eq!(marks(&w, in_enabled), (false, false));
    assert_eq!(marks(&w, in_disabled), (false, true));
}

#[test]
fn cloning_a_subtree_keeps_the_shape_of_the_markers() {
    let mut w = world();
    let [parent, a, b, grand] = family(&mut w);
    w.set_disabled(a, true);
    let report = w
        .clone_entity(parent, &CloneOptions::new().with_subtree())
        .unwrap();
    assert!(report.is_complete(), "{:?}", report.skipped);
    let c = |e| report.copy_of(e).unwrap();
    assert_eq!(marks(&w, c(parent)), (false, false));
    assert_eq!(marks(&w, c(a)), (true, false), "a was disabled itself");
    assert_eq!(marks(&w, c(b)), (false, false));
    assert_eq!(marks(&w, c(grand)), (false, true), "below a, so inherited");
    let _ = (b, grand);
}

#[test]
fn copying_into_a_world_that_never_disabled_anything_brings_the_hooks_along() {
    let mut src = world();
    let [parent, a, _, grand] = family(&mut src);
    src.set_disabled(parent, true);

    let mut dst = world();
    assert!(!dst.disabling_enabled);
    let report = dst
        .copy_entities_from(&src, &[parent], &CloneOptions::new().with_subtree())
        .unwrap();
    assert!(report.is_complete(), "{:?}", report.skipped);
    let c = |e| report.copy_of(e).unwrap();
    assert!(
        dst.disabling_enabled,
        "Disabled arrived by name, which opts in"
    );
    assert_eq!(marks(&dst, c(parent)), (true, false));
    assert_eq!(marks(&dst, c(a)), (false, true));
    assert_eq!(marks(&dst, c(grand)), (false, true));
    assert_eq!(
        dst.query_static::<Hp>().count(),
        0,
        "all four are disabled there too"
    );
}

// ── the JSON query ────────────────────────────────────────────────────────

#[test]
fn a_json_query_skips_them_unless_include_disabled_is_true() {
    let mut w = world();
    let [parent, a, b, grand] = family(&mut w);
    w.set_disabled(a, true);
    let count = |w: &World, text: &str| -> u64 {
        let json = w.query_json(text).unwrap();
        let value = Value::from_json(&json).unwrap();
        value.get_path("total").unwrap().as_u64().unwrap()
    };
    let sel = r#""with":["test::Hp"]"#;
    assert_eq!(count(&w, &format!("{{{sel}}}")), 2, "parent and b");
    assert_eq!(
        count(&w, &format!("{{{sel},\"include_disabled\":false}}")),
        2
    );
    assert_eq!(
        count(&w, &format!("{{{sel},\"include_disabled\":true}}")),
        4
    );
    let _ = (parent, b, grand);
}

#[test]
fn a_json_query_naming_a_marker_lifts_that_markers_skip() {
    let mut w = world();
    let [parent, a, _, grand] = family(&mut w);
    w.set_disabled(a, true);
    let ids = |w: &World, text: &str| -> Vec<u64> {
        let json = w.query_json(text).unwrap();
        let value = Value::from_json(&json).unwrap();
        let mut v: Vec<u64> = value
            .get_path("rows")
            .unwrap()
            .as_list()
            .unwrap()
            .iter()
            .map(|row| row.get_path("entity").unwrap().as_u64().unwrap())
            .collect();
        v.sort_unstable();
        v
    };
    assert_eq!(
        ids(&w, r#"{"with":["mid_ecs::Disabled"]}"#),
        vec![a.as_ffi()]
    );
    assert_eq!(
        ids(&w, r#"{"with":["mid_ecs::InheritedDisabled"]}"#),
        vec![grand.as_ffi()]
    );
    let _ = parent;
}

#[test]
fn include_disabled_must_be_a_boolean() {
    let w = world();
    let err = w
        .query_json(r#"{"include_disabled":"yes"}"#)
        .unwrap_err()
        .to_string();
    assert!(err.contains("include_disabled"), "{err}");
    assert!(err.contains("true or false"), "{err}");
}

#[test]
fn the_unknown_key_message_lists_include_disabled() {
    let w = world();
    let err = w.query_json(r#"{"nope":1}"#).unwrap_err().to_string();
    assert!(err.contains("include_disabled"), "{err}");
}
