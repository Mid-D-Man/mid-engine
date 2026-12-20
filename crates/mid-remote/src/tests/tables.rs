// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-table-changes.md, section "API"
// ============================================================================
//! The table change stamps (gap 13) as a client sees them: the `structure` and
//! `columns` of each `world.stats` archetype, and `world.changed_tables`.

use mid_ecs::World;
use mid_reflect::Value;

use super::{json, keys, Fixture, Health, Nick};

/// `world.changed_tables` since `since`, as `(tick, tables)`.
#[track_caller]
fn changed(f: &mut Fixture, since: u32) -> (u64, Vec<Value>) {
    let result = f.ok("world.changed_tables", &format!(r#"{{"since":{since}}}"#));
    assert_eq!(keys(&result), ["tick", "since", "tables"]);
    assert_eq!(
        result.get("since").unwrap().as_u64(),
        Some(u64::from(since))
    );
    (
        result.get("tick").unwrap().as_u64().unwrap(),
        result.get("tables").unwrap().as_list().unwrap().to_vec(),
    )
}

fn names(table: &Value, key: &str) -> Vec<String> {
    table
        .get(key)
        .unwrap()
        .as_list()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap().to_string())
        .collect()
}

/// The tick a tracker reads after its look, with a new tick begun so that what
/// happens next is "after" it (the discipline `World::query_changed` has).
fn look_then_advance(f: &mut Fixture) -> u32 {
    let seen = f.world.change_tick().get();
    f.world.increment_change_tick();
    seen
}

#[test]
fn stats_list_the_structure_and_column_stamps_of_every_table() {
    let mut f = Fixture::new();
    f.healthy(1);
    f.world.increment_change_tick();
    f.world.increment_change_tick();

    let stats = f.ok("world.stats", "{}");
    let archetypes = stats.get("archetypes").unwrap().as_list().unwrap();
    let held = archetypes
        .iter()
        .find(|a| a.get("rows") == Some(&json("1")))
        .unwrap();
    assert_eq!(
        keys(held),
        ["id", "rows", "components", "structure", "columns"]
    );

    // The same numbers the Rust API holds for that table.
    let id = held.get("id").unwrap().as_u64().unwrap() as u32;
    let stamps = f
        .world
        .table_stamps(mid_ecs::ArchetypeId::from_u32(id))
        .unwrap();
    assert_eq!(
        held.get("structure").unwrap().as_u64(),
        Some(u64::from(stamps.structure.get()))
    );
    let columns = held.get("columns").unwrap().as_list().unwrap();
    assert_eq!(columns.len(), stamps.columns.len());
    let health = columns
        .iter()
        .find(|c| c.get("component") == Some(&Value::from("test::Health")))
        .expect("a column named by its registered name");
    assert_eq!(keys(health), ["component", "added", "changed"]);
    // Spawned at tick 1, and nothing has written it since.
    assert_eq!(health.get("added").unwrap().as_u64(), Some(1));
    assert_eq!(health.get("changed").unwrap().as_u64(), Some(1));
    assert_eq!(held.get("structure").unwrap().as_u64(), Some(1));
}

#[test]
fn a_table_nobody_touched_since_is_not_listed() {
    let mut f = Fixture::new();
    f.healthy(1);
    let seen = look_then_advance(&mut f);
    let (tick, tables) = changed(&mut f, seen);
    assert_eq!(tick, u64::from(f.world.change_tick().get()));
    assert!(tables.is_empty(), "{tables:?}");
}

#[test]
fn since_defaults_to_zero_and_null_counts_as_not_given() {
    let mut f = Fixture::new();
    f.healthy(1);
    f.world.increment_change_tick();
    let default = f.ok("world.changed_tables", "{}");
    let null = f.ok("world.changed_tables", r#"{"since":null}"#);
    let zero = f.ok("world.changed_tables", r#"{"since":0}"#);
    assert_eq!(default, zero);
    assert_eq!(null, zero);
    let tables = zero.get("tables").unwrap().as_list().unwrap();
    assert!(!tables.is_empty());
    // Everything that was ever spawned is new to a tracker that has seen
    // nothing, by name, in the table that holds it.
    let table = tables
        .iter()
        .find(|t| names(t, "changed").contains(&"test::Health".to_string()))
        .expect("the Health table is listed");
    assert_eq!(table.get("structure"), Some(&Value::Bool(true)));
    assert_eq!(names(table, "added"), ["test::Health"]);
}

#[test]
fn a_write_is_changed_but_not_added_and_moves_no_structure() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    f.healthy(2);
    let seen = look_then_advance(&mut f);

    f.world.get_static_mut::<Health>(e).unwrap().current = 99;

    let (_, tables) = changed(&mut f, seen);
    assert_eq!(tables.len(), 1, "{tables:?}");
    let table = &tables[0];
    assert_eq!(keys(table), ["id", "structure", "added", "changed"]);
    assert_eq!(table.get("structure"), Some(&Value::Bool(false)));
    assert_eq!(names(table, "added"), Vec::<String>::new());
    assert_eq!(names(table, "changed"), ["test::Health"]);
}

#[test]
fn a_spawn_is_added_and_changed_and_a_despawn_is_structure_only() {
    let mut f = Fixture::new();
    let first = f.healthy(1);
    let seen = look_then_advance(&mut f);

    f.healthy(2);
    let (_, tables) = changed(&mut f, seen);
    let table = tables
        .iter()
        .find(|t| names(t, "added").contains(&"test::Health".to_string()))
        .expect("the table the new entity entered");
    assert_eq!(table.get("structure"), Some(&Value::Bool(true)));
    assert!(names(table, "changed").contains(&"test::Health".to_string()));
    let id = table.get("id").unwrap().clone();

    let seen = look_then_advance(&mut f);
    assert!(f.world.despawn(first));
    let (_, tables) = changed(&mut f, seen);
    let table = tables
        .iter()
        .find(|t| t.get("id") == Some(&id))
        .expect("the table the despawned entity left");
    assert_eq!(table.get("structure"), Some(&Value::Bool(true)));
    assert_eq!(names(table, "added"), Vec::<String>::new());
    assert_eq!(names(table, "changed"), Vec::<String>::new());
}

#[test]
fn only_the_table_that_was_touched_is_listed() {
    let mut f = Fixture::new();
    let healthy = f.healthy(1);
    let nicked = f.world.spawn();
    f.world.insert_static(nicked, Nick { name: None });
    let seen = look_then_advance(&mut f);

    f.world.get_static_mut::<Health>(healthy).unwrap().max = 50;

    let (_, tables) = changed(&mut f, seen);
    assert_eq!(tables.len(), 1, "{tables:?}");
    assert_eq!(names(&tables[0], "changed"), ["test::Health"]);
}

#[test]
fn a_disable_shows_up_as_structure() {
    let mut f = Fixture::new();
    let e = f.healthy(1);
    let seen = look_then_advance(&mut f);
    f.ok(
        "world.set_disabled",
        &format!(r#"{{"entity":{},"disabled":true}}"#, e.as_ffi()),
    );
    let (_, tables) = changed(&mut f, seen);
    // The table that gained the disabled entity is listed even though queries
    // hide it by default: a tool asking which tables changed wants it.
    assert!(
        tables
            .iter()
            .any(|t| t.get("structure") == Some(&Value::Bool(true))),
        "{tables:?}"
    );
}

#[test]
fn since_is_checked_like_the_since_of_world_query() {
    let mut f = Fixture::new();
    let wrong = f.err("world.changed_tables", r#"{"since":"soon"}"#);
    assert!(wrong.message.contains("`since`"), "{}", wrong.message);
    assert!(
        wrong.message.contains("non-negative integer"),
        "{}",
        wrong.message
    );
    let negative = f.err("world.changed_tables", r#"{"since":-1}"#);
    assert!(negative.message.contains("`since`"), "{}", negative.message);
    let too_big = f.err("world.changed_tables", r#"{"since":4294967296}"#);
    assert!(
        too_big.message.contains("at most 4294967295"),
        "{}",
        too_big.message
    );
    // The largest tick is accepted. Ticks wrap, so on a world at tick 1 it is
    // two ticks ago and says nothing about emptiness.
    f.ok("world.changed_tables", r#"{"since":4294967295}"#);
    let unknown = f.err("world.changed_tables", r#"{"tick":1}"#);
    assert!(unknown.message.contains("`tick`"), "{}", unknown.message);
}

#[test]
fn it_needs_no_registry() {
    // Names fall back to the compiler's, exactly as in `world.stats`.
    let mut world = World::new();
    let e = world.spawn();
    world.insert_static(e, super::Hidden);
    world.increment_change_tick();
    let mut session = crate::Session::new();
    let request =
        r#"{"jsonrpc":"2.0","id":1,"method":"world.changed_tables","params":{"since":0}}"#;
    let reply = json(&session.handle(&mut world, request).unwrap());
    let tables = reply
        .get("result")
        .unwrap()
        .get("tables")
        .unwrap()
        .as_list()
        .unwrap();
    assert!(
        tables.iter().any(|t| names(t, "added")
            .iter()
            .any(|n| n.ends_with("tests::Hidden"))),
        "{}",
        reply.to_json()
    );
}
