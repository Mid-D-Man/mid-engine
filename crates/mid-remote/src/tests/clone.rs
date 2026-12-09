// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "tests/"
// ============================================================================
//! `world.clone_entity` over the wire: what it copies, where the copy goes,
//! what it reports, and what it refuses.

use mid_ecs::reflect::register_component;
use mid_ecs::{Entity, World};
use mid_name::WorldNames;
use mid_reflect::{impl_reflect_newtype, Value};

use super::{id, keys, registry, Fixture, Health, Hidden, Locked, Mood};
use crate::code;
use crate::Session;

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

fn clone(f: &mut Fixture, params: &str) -> Value {
    f.ok("world.clone_entity", params)
}

fn copy_of(result: &Value) -> Entity {
    Entity::from_ffi(result.get("entity").unwrap().as_u64().unwrap())
}

fn skipped(result: &Value) -> &[Value] {
    result.get("skipped").unwrap().as_list().unwrap()
}

fn pairs(result: &Value) -> Vec<(u64, u64)> {
    result
        .get("copies")
        .unwrap()
        .as_list()
        .unwrap()
        .iter()
        .map(|p| {
            (
                p.get("from").unwrap().as_u64().unwrap(),
                p.get("to").unwrap().as_u64().unwrap(),
            )
        })
        .collect()
}

// ── the copy ────────────────────────────────────────────────────────────────

#[test]
fn a_clone_is_a_new_entity_with_the_same_components_and_the_result_says_so() {
    let mut f = fixture();
    let a = f.healthy(7);
    f.world.insert(a, Mood(3));
    let result = clone(&mut f, &format!(r#"{{"entity":{}}}"#, id(a)));

    assert_eq!(keys(&result), ["entity", "copies", "skipped"]);
    let copy = copy_of(&result);
    assert_ne!(copy, a);
    assert!(f.world.is_alive(copy));
    assert_eq!(f.current(copy), 7);
    assert_eq!(f.world.get::<Mood>(copy), Some(&Mood(3)));
    assert_eq!(pairs(&result), vec![(id(a), id(copy))]);
    assert!(skipped(&result).is_empty());
    assert_eq!(f.current(a), 7, "the original is as it was");
}

#[test]
fn the_default_is_one_entity_with_no_children_and_no_parent() {
    let mut f = fixture();
    let root = f.healthy(1);
    let kid = f.healthy(2);
    f.world.set_parent(kid, root).unwrap();
    let before = f.world.entity_count();

    let result = clone(&mut f, &format!(r#"{{"entity":{}}}"#, id(kid)));
    assert_eq!(f.world.parent(copy_of(&result)), None);
    let result = clone(&mut f, &format!(r#"{{"entity":{}}}"#, id(root)));
    assert!(f.world.children(copy_of(&result)).is_empty());
    assert_eq!(f.world.entity_count(), before + 2);
    assert_eq!(f.world.children(root), &[kid]);
}

#[test]
fn subtree_copies_everything_below_and_lists_every_pair_in_order() {
    let mut f = fixture();
    let root = f.healthy(0);
    let a = f.healthy(1);
    let b = f.healthy(2);
    let x = f.healthy(21);
    f.world.set_parent(a, root).unwrap();
    f.world.set_parent(b, root).unwrap();
    f.world.set_parent(x, b).unwrap();

    let result = clone(
        &mut f,
        &format!(r#"{{"entity":{},"subtree":true}}"#, id(root)),
    );
    let root2 = copy_of(&result);
    let kids: Vec<u32> = f
        .world
        .children(root2)
        .iter()
        .map(|k| f.current(*k))
        .collect();
    assert_eq!(kids, vec![1, 2]);
    let b2 = f.world.children(root2)[1];
    assert_eq!(f.current(f.world.children(b2)[0]), 21);

    let got = pairs(&result);
    assert_eq!(got.len(), 4);
    assert_eq!(got[0].0, id(root), "the entity asked for comes first");
    assert_eq!(got[0].1, id(root2));
    assert!(got.iter().all(|(from, to)| from != to));
}

#[test]
fn a_parent_makes_the_copy_its_last_child() {
    let mut f = fixture();
    let home = f.healthy(100);
    let first = f.healthy(101);
    f.world.set_parent(first, home).unwrap();
    let src = f.healthy(5);

    let result = clone(
        &mut f,
        &format!(r#"{{"entity":{},"parent":{}}}"#, id(src), id(home)),
    );
    let copy = copy_of(&result);
    assert_eq!(f.world.children(home), &[first, copy]);
    assert_eq!(f.world.parent(src), None);
}

#[test]
fn a_null_subtree_or_parent_counts_as_not_given() {
    let mut f = fixture();
    let a = f.healthy(1);
    let kid = f.healthy(2);
    f.world.set_parent(kid, a).unwrap();
    let result = clone(
        &mut f,
        &format!(r#"{{"entity":{},"subtree":null,"parent":null}}"#, id(a)),
    );
    let copy = copy_of(&result);
    assert!(f.world.children(copy).is_empty());
    assert_eq!(f.world.parent(copy), None);
}

#[test]
fn the_entity_and_the_parent_can_be_paths() {
    let mut f = fixture();
    let player = f.named("Player", None);
    let arm = f.named("Arm", Some(player));
    let enemy = f.named("Enemy", None);
    f.world.insert_static(
        arm,
        Health {
            current: 9,
            max: 10,
        },
    );

    let result = clone(&mut f, r#"{"entity":"Player/Arm","parent":["Enemy"]}"#);
    let copy = copy_of(&result);
    assert_eq!(f.world.parent(copy), Some(enemy));
    assert_eq!(f.current(copy), 9);
    assert_ne!(copy, arm);
}

// ── handles ─────────────────────────────────────────────────────────────────

#[test]
fn handles_between_the_copies_point_at_the_copies_and_others_are_kept() {
    let mut f = fixture();
    let root = f.healthy(0);
    let a = f.healthy(1);
    let outside = f.healthy(50);
    f.world.set_parent(a, root).unwrap();
    f.world.insert_static(root, Link(a));
    f.world.insert_static(a, Link(outside));

    let result = clone(
        &mut f,
        &format!(r#"{{"entity":{},"subtree":true}}"#, id(root)),
    );
    let root2 = copy_of(&result);
    let a2 = f.world.children(root2)[0];
    assert_eq!(f.world.get_static::<Link>(root2), Some(&Link(a2)));
    assert_eq!(f.world.get_static::<Link>(a2), Some(&Link(outside)));
    assert_eq!(f.world.get_static::<Link>(root), Some(&Link(a)), "original");
}

// ── what is left out ────────────────────────────────────────────────────────

#[test]
fn a_component_that_is_not_registered_is_left_out_and_reported() {
    let mut f = fixture();
    let a = f.healthy(4);
    f.world.insert_static(a, Hidden);
    let result = clone(&mut f, &format!(r#"{{"entity":{}}}"#, id(a)));
    let copy = copy_of(&result);
    assert_eq!(f.current(copy), 4);
    assert!(!f.world.has_static::<Hidden>(copy));
    let left_out = skipped(&result);
    assert_eq!(left_out.len(), 1);
    assert_eq!(left_out[0].get("entity").unwrap().as_u64(), Some(id(a)));
    assert_eq!(left_out[0].get("kind"), Some(&Value::from("unregistered")));
    assert_eq!(left_out[0].get("count").unwrap().as_u64(), Some(1));
    assert!(left_out[0].get("message").unwrap().as_str().is_some());
}

#[test]
fn a_component_that_refuses_to_be_set_is_reported_and_the_rest_is_copied() {
    let mut f = fixture();
    let a = f.healthy(4);
    f.world.insert_static(a, Locked(1));
    let result = clone(&mut f, &format!(r#"{{"entity":{}}}"#, id(a)));
    let copy = copy_of(&result);
    assert_eq!(f.current(copy), 4, "the rest came");
    assert!(!f.world.has_static::<Locked>(copy));
    let left_out = skipped(&result);
    assert_eq!(left_out.len(), 1);
    assert_eq!(left_out[0].get("kind"), Some(&Value::from("failed")));
    assert_eq!(
        left_out[0].get("component"),
        Some(&Value::from("test::Locked"))
    );
    assert!(left_out[0]
        .get("message")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("locked"));
}

// ── refusals ────────────────────────────────────────────────────────────────

#[test]
fn what_cannot_be_copied_is_refused_and_nothing_changes() {
    let mut f = fixture();
    let a = f.healthy(1);
    let gone = f.healthy(2);
    f.world.despawn(gone);
    f.named("Only", None);
    let before = f.world.entity_count();

    let err = f.err(
        "world.clone_entity",
        &format!(r#"{{"entity":{}}}"#, id(gone)),
    );
    assert_eq!(err.code, code::ENTITY_NOT_ALIVE);
    assert_eq!(
        err.data.unwrap().get("entity").unwrap().as_u64(),
        Some(id(gone))
    );
    assert_eq!(
        f.code(
            "world.clone_entity",
            &format!(r#"{{"entity":{},"parent":{}}}"#, id(a), id(gone))
        ),
        code::ENTITY_NOT_ALIVE
    );
    assert_eq!(
        f.code("world.clone_entity", r#"{"entity":"Nobody"}"#),
        code::PATH_NOT_FOUND
    );
    assert_eq!(
        f.code(
            "world.clone_entity",
            &format!(r#"{{"entity":{},"parent":"Nobody"}}"#, id(a))
        ),
        code::PATH_NOT_FOUND
    );
    assert_eq!(f.world.entity_count(), before);
}

#[test]
fn the_parameters_are_checked_by_name_and_by_kind() {
    let mut f = fixture();
    let a = f.healthy(1);
    let e = id(a);
    assert_eq!(f.code("world.clone_entity", "{}"), code::INVALID_PARAMS);
    for params in [
        format!(r#"{{"entity":{e},"children":true}}"#),
        format!(r#"{{"entity":{e},"subtree":1}}"#),
        format!(r#"{{"entity":{e},"subtree":"yes"}}"#),
        format!(r#"{{"entity":{e},"parent":true}}"#),
        r#"{"entity":-1}"#.to_string(),
        r#"{"entity":1.5}"#.to_string(),
    ] {
        assert_eq!(
            f.code("world.clone_entity", &params),
            code::INVALID_PARAMS,
            "{params}"
        );
    }
    assert_eq!(f.world.entity_count(), 1);
}

#[test]
fn a_world_with_no_registry_refuses() {
    let mut f = Fixture {
        world: World::new(),
        session: Session::new(),
    };
    let a = f.world.spawn();
    assert_eq!(
        f.code("world.clone_entity", &format!(r#"{{"entity":{}}}"#, id(a))),
        code::NO_REGISTRY
    );
    assert_eq!(f.world.entity_count(), 1);
}

#[test]
fn the_method_is_listed_by_discover_with_its_parameters() {
    let mut f = fixture();
    let found = f.ok("rpc.discover", "{}");
    let methods = found.get("methods").unwrap().as_list().unwrap();
    let m = methods
        .iter()
        .find(|m| m.get("name") == Some(&Value::from("world.clone_entity")))
        .expect("listed");
    let text = m.to_json();
    for p in ["entity", "subtree", "parent"] {
        assert!(text.contains(p), "{p} in {text}");
    }
}
