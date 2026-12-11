// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-name.md, section "tests/lookup.rs"
// ============================================================================
//! Naming and path lookup against a real `World`: the two matching rules
//! (lowest index among roots, first in `Children` order among siblings), the
//! storage rule (naming never changes an archetype), and a seeded model test
//! that checks every lookup against a plain recursive version of the rules.

use mid_ecs::{Entity, World};
use mid_name::{EntityPath, Name, NameError, WorldNames};

fn path(text: &str) -> EntityPath {
    EntityPath::parse(text).unwrap()
}

fn parent(world: &mut World, child: Entity, parent: Entity) {
    world.set_parent(child, parent).unwrap();
}

// ── naming ──────────────────────────────────────────────────────────────────

#[test]
fn spawn_named_spawns_one_named_entity() {
    let mut world = World::new();
    let e = world.spawn_named("Player").unwrap();
    assert_eq!(world.entity_count(), 1);
    assert_eq!(world.name_of(e), Some("Player"));
}

#[test]
fn spawn_named_with_an_empty_name_spawns_nothing() {
    let mut world = World::new();
    assert_eq!(world.spawn_named(""), Err(NameError::Empty));
    assert_eq!(world.entity_count(), 0);
}

#[test]
fn set_name_replaces_and_remove_name_reports_whether_there_was_one() {
    let mut world = World::new();
    let e = world.spawn();
    assert_eq!(world.name_of(e), None);
    assert!(!world.remove_name(e));
    world.set_name(e, "Arm").unwrap();
    world.set_name(e, "Leg").unwrap();
    assert_eq!(world.name_of(e), Some("Leg"));
    assert!(world.remove_name(e));
    assert_eq!(world.name_of(e), None);
    assert!(!world.remove_name(e));
}

#[test]
fn set_name_checks_the_text_before_the_entity() {
    let mut world = World::new();
    let dead = world.spawn();
    world.despawn(dead);
    assert_eq!(world.set_name(dead, ""), Err(NameError::Empty));
    assert_eq!(world.set_name(dead, "x"), Err(NameError::NotAlive));
    let live = world.spawn_named("keep").unwrap();
    assert_eq!(world.set_name(live, ""), Err(NameError::Empty));
    assert_eq!(world.name_of(live), Some("keep"), "unchanged on error");
}

#[test]
fn a_dead_entity_has_no_name_and_a_reused_slot_does_not_inherit_it() {
    let mut world = World::new();
    let old = world.spawn_named("Old").unwrap();
    world.despawn(old);
    assert_eq!(world.name_of(old), None);
    let new = world.spawn();
    assert_eq!(new.index(), old.index(), "the slot is reused");
    assert_eq!(world.name_of(new), None);
    assert_eq!(world.name_of(old), None);
}

#[test]
fn naming_and_renaming_never_changes_an_archetype() {
    let mut world = World::new();
    let entities: Vec<Entity> = (0..50).map(|_| world.spawn()).collect();
    let before = world.stats().archetype_count();
    for (i, &e) in entities.iter().enumerate() {
        world.set_name(e, &format!("e{i}")).unwrap();
    }
    for &e in &entities {
        world.set_name(e, "renamed").unwrap();
    }
    for &e in entities.iter().step_by(2) {
        world.remove_name(e);
    }
    assert_eq!(world.stats().archetype_count(), before);
}

#[test]
fn a_name_is_a_shell_component_read_with_get_and_query() {
    let mut world = World::new();
    let a = world.spawn_named("A").unwrap();
    let b = world.spawn_named("B").unwrap();
    assert_eq!(world.get::<Name>(a).unwrap().as_str(), "A");
    let mut all: Vec<(u32, String)> = world
        .query::<Name>()
        .map(|(e, n)| (e.index(), n.as_str().to_string()))
        .collect();
    all.sort();
    assert_eq!(
        all,
        [(a.index(), "A".to_string()), (b.index(), "B".to_string())]
    );
}

// ── roots ───────────────────────────────────────────────────────────────────

#[test]
fn a_single_segment_finds_a_root() {
    let mut world = World::new();
    let e = world.spawn_named("Player").unwrap();
    assert_eq!(world.find_by_path(&path("Player")), Some(e));
    assert_eq!(world.find_by_path(&path("Other")), None);
}

#[test]
fn only_roots_match_the_first_segment() {
    let mut world = World::new();
    let player = world.spawn_named("Player").unwrap();
    let arm = world.spawn_named("Arm").unwrap();
    parent(&mut world, arm, player);
    assert_eq!(world.find_by_path(&path("Arm")), None, "Arm has a parent");
    assert_eq!(world.find_by_path(&path("Player/Arm")), Some(arm));
}

#[test]
fn among_equal_root_names_the_lowest_index_wins_whatever_the_naming_order() {
    let mut world = World::new();
    let e0 = world.spawn();
    let e1 = world.spawn();
    let e2 = world.spawn();
    // Named high index first, so a first-named rule and a lowest-index rule
    // disagree.
    world.set_name(e2, "X").unwrap();
    world.set_name(e1, "X").unwrap();
    assert_eq!(world.find_by_path(&path("X")), Some(e1));
    world.set_name(e0, "X").unwrap();
    assert_eq!(world.find_by_path(&path("X")), Some(e0));
    world.remove_name(e0);
    assert_eq!(world.find_by_path(&path("X")), Some(e1));
}

#[test]
fn a_parented_entity_stops_being_a_root_and_a_released_one_becomes_one() {
    let mut world = World::new();
    let e0 = world.spawn_named("X").unwrap();
    let e1 = world.spawn_named("X").unwrap();
    let holder = world.spawn_named("Holder").unwrap();
    assert_eq!(world.find_by_path(&path("X")), Some(e0));
    parent(&mut world, e0, holder);
    assert_eq!(world.find_by_path(&path("X")), Some(e1));
    assert_eq!(world.find_by_path(&path("Holder/X")), Some(e0));
    world.remove_parent(e0);
    assert_eq!(world.find_by_path(&path("X")), Some(e0));
}

#[test]
fn a_despawned_root_is_no_longer_found() {
    let mut world = World::new();
    let e0 = world.spawn_named("X").unwrap();
    let e1 = world.spawn_named("X").unwrap();
    world.despawn(e0);
    assert_eq!(world.find_by_path(&path("X")), Some(e1));
    world.despawn(e1);
    assert_eq!(world.find_by_path(&path("X")), None);
}

#[test]
fn names_are_case_and_whitespace_sensitive() {
    let mut world = World::new();
    let e = world.spawn_named("Player").unwrap();
    assert_eq!(world.find_by_path(&path("player")), None);
    assert_eq!(world.find_by_path(&path("Player ")), None);
    assert_eq!(world.find_by_path(&path("Player")), Some(e));
}

// ── children ────────────────────────────────────────────────────────────────

#[test]
fn among_equal_sibling_names_the_first_in_children_order_wins() {
    let mut world = World::new();
    let root = world.spawn_named("Root").unwrap();
    let a = world.spawn_named("Same").unwrap();
    let b = world.spawn_named("Same").unwrap();
    let c = world.spawn_named("Same").unwrap();
    // Attached in an order that is not index order.
    parent(&mut world, c, root);
    parent(&mut world, a, root);
    parent(&mut world, b, root);
    assert_eq!(world.children(root), [c, a, b]);
    assert_eq!(world.find_by_path(&path("Root/Same")), Some(c));
    world.despawn(c);
    assert_eq!(world.find_by_path(&path("Root/Same")), Some(a));
}

#[test]
fn an_unnamed_entity_in_the_middle_breaks_the_chain() {
    let mut world = World::new();
    let root = world.spawn_named("Root").unwrap();
    let middle = world.spawn();
    let leaf = world.spawn_named("Leaf").unwrap();
    parent(&mut world, middle, root);
    parent(&mut world, leaf, middle);
    assert_eq!(world.find_by_path(&path("Root/Leaf")), None);
    assert_eq!(world.path_of(leaf), None);
    world.set_name(middle, "Mid").unwrap();
    assert_eq!(world.find_by_path(&path("Root/Mid/Leaf")), Some(leaf));
    assert_eq!(world.path_of(leaf), Some(path("Root/Mid/Leaf")));
}

#[test]
fn a_deep_path_is_followed_segment_by_segment() {
    let mut world = World::new();
    let mut at = world.spawn_named("n0").unwrap();
    let root = at;
    for i in 1..200 {
        let child = world.spawn_named(&format!("n{i}")).unwrap();
        parent(&mut world, child, at);
        at = child;
    }
    let text: Vec<String> = (0..200).map(|i| format!("n{i}")).collect();
    let deep = EntityPath::from_segments(text).unwrap();
    assert_eq!(world.find_by_path(&deep), Some(at));
    assert_eq!(world.path_of(at), Some(deep));
    assert_eq!(world.find_by_path(&path("n0")), Some(root));
}

#[test]
fn a_move_changes_what_a_path_reaches() {
    let mut world = World::new();
    let left = world.spawn_named("Left").unwrap();
    let right = world.spawn_named("Right").unwrap();
    let hand = world.spawn_named("Hand").unwrap();
    parent(&mut world, hand, left);
    assert_eq!(world.find_by_path(&path("Left/Hand")), Some(hand));
    parent(&mut world, hand, right);
    assert_eq!(world.find_by_path(&path("Left/Hand")), None);
    assert_eq!(world.find_by_path(&path("Right/Hand")), Some(hand));
    assert_eq!(world.path_of(hand), Some(path("Right/Hand")));
}

#[test]
fn a_rename_changes_what_a_path_reaches() {
    let mut world = World::new();
    let root = world.spawn_named("Root").unwrap();
    let child = world.spawn_named("Old").unwrap();
    parent(&mut world, child, root);
    world.set_name(child, "New").unwrap();
    assert_eq!(world.find_by_path(&path("Root/Old")), None);
    assert_eq!(world.find_by_path(&path("Root/New")), Some(child));
}

// ── relative lookup ─────────────────────────────────────────────────────────

#[test]
fn find_child_by_path_starts_among_the_children_of_the_given_entity() {
    let mut world = World::new();
    let player = world.spawn_named("Player").unwrap();
    let arm = world.spawn_named("Arm").unwrap();
    let hand = world.spawn_named("Hand").unwrap();
    parent(&mut world, arm, player);
    parent(&mut world, hand, arm);
    assert_eq!(world.find_child_by_path(player, &path("Arm")), Some(arm));
    assert_eq!(
        world.find_child_by_path(player, &path("Arm/Hand")),
        Some(hand)
    );
    assert_eq!(world.find_child_by_path(arm, &path("Hand")), Some(hand));
    assert_eq!(world.find_child_by_path(player, &path("Player")), None);
    assert_eq!(world.find_child_by_path(arm, &path("Arm")), None);
}

#[test]
fn find_child_by_path_works_from_an_unnamed_parent() {
    let mut world = World::new();
    let anon = world.spawn();
    let kid = world.spawn_named("Kid").unwrap();
    parent(&mut world, kid, anon);
    assert_eq!(world.find_child_by_path(anon, &path("Kid")), Some(kid));
}

#[test]
fn find_child_by_path_from_a_dead_parent_finds_nothing() {
    let mut world = World::new();
    let player = world.spawn_named("Player").unwrap();
    let arm = world.spawn_named("Arm").unwrap();
    parent(&mut world, arm, player);
    let stale = player;
    // Despawning a parent despawns its children too, so two slots are freed
    // and the allocator hands them out last-freed first.
    world.despawn(player);
    assert_eq!(world.find_child_by_path(stale, &path("Arm")), None);

    // The old slot comes back as a different entity that has its own "Arm".
    let mut reused = None;
    for _ in 0..4 {
        let e = world.spawn_named("Player").unwrap();
        if e.index() == stale.index() {
            reused = Some(e);
            break;
        }
    }
    let reused = reused.expect("the freed slot is handed out again");
    let new_arm = world.spawn_named("Arm").unwrap();
    parent(&mut world, new_arm, reused);
    assert_eq!(
        world.find_child_by_path(reused, &path("Arm")),
        Some(new_arm)
    );
    assert_eq!(
        world.find_child_by_path(stale, &path("Arm")),
        None,
        "a stale handle does not see the new occupant's children"
    );
}

#[test]
fn despawning_a_parent_takes_its_named_children_out_of_every_lookup() {
    let mut world = World::new();
    let player = world.spawn_named("Player").unwrap();
    let arm = world.spawn_named("Arm").unwrap();
    parent(&mut world, arm, player);
    world.despawn(player);
    assert_eq!(world.find_by_path(&path("Player")), None);
    assert_eq!(world.find_by_path(&path("Arm")), None);
    assert_eq!(world.name_of(arm), None);
    assert_eq!(world.path_of(arm), None);
}

// ── path_of ─────────────────────────────────────────────────────────────────

#[test]
fn path_of_a_root_is_its_name_and_of_a_dead_entity_is_none() {
    let mut world = World::new();
    let e = world.spawn_named("Solo").unwrap();
    assert_eq!(world.path_of(e), Some(path("Solo")));
    world.despawn(e);
    assert_eq!(world.path_of(e), None);
}

#[test]
fn path_of_is_none_when_the_entity_itself_is_unnamed() {
    let mut world = World::new();
    let root = world.spawn_named("Root").unwrap();
    let anon = world.spawn();
    parent(&mut world, anon, root);
    assert_eq!(world.path_of(anon), None);
}

#[test]
fn duplicates_make_path_of_and_find_by_path_disagree_exactly_when_documented() {
    let mut world = World::new();
    let root = world.spawn_named("Root").unwrap();
    let first = world.spawn_named("Twin").unwrap();
    let second = world.spawn_named("Twin").unwrap();
    parent(&mut world, first, root);
    parent(&mut world, second, root);
    let p = world.path_of(second).unwrap();
    assert_eq!(p, path("Root/Twin"));
    assert_eq!(world.find_by_path(&p), Some(first), "the first match wins");
    assert_eq!(
        world.find_by_path(&world.path_of(first).unwrap()),
        Some(first)
    );
}

// ── the list form and '/' in names ──────────────────────────────────────────

#[test]
fn a_name_with_a_slash_is_reached_by_the_list_form_only() {
    let mut world = World::new();
    let root = world.spawn_named("a/b").unwrap();
    let child = world.spawn_named("c").unwrap();
    parent(&mut world, child, root);
    let listed = EntityPath::from_segments(["a/b", "c"]).unwrap();
    assert_eq!(world.find_by_path(&listed), Some(child));
    assert_eq!(world.path_of(child), Some(listed));
    assert_eq!(world.find_by_path(&path("a/b/c")), None);
    assert_eq!(world.find_by_path(&path("a/b")), None);
}

#[test]
fn names_that_look_like_path_syntax_are_ordinary_names() {
    let mut world = World::new();
    let root = world.spawn_named(".").unwrap();
    let child = world.spawn_named("..").unwrap();
    parent(&mut world, child, root);
    assert_eq!(world.find_by_path(&path("./..")), Some(child));
}

#[test]
fn a_long_name_and_a_non_ascii_name_are_found() {
    let mut world = World::new();
    let long = "x".repeat(10_000);
    let a = world.spawn_named(&long).unwrap();
    let b = world.spawn_named("名前/子").unwrap();
    assert_eq!(
        world.find_by_path(&EntityPath::from_segments([long.as_str()]).unwrap()),
        Some(a)
    );
    assert_eq!(
        world.find_by_path(&EntityPath::from_segments(["名前/子"]).unwrap()),
        Some(b)
    );
}

// ── a model of the rules, checked against the real thing ────────────────────

/// A small deterministic generator, so a failure names its seed.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// The rules written the slow way, from the documentation alone: scan
/// everything for the lowest-index root, then scan the children in order.
fn model_find(world: &World, entities: &[Entity], segments: &[String]) -> Option<Entity> {
    let name = |e: Entity| world.get::<Name>(e).map(|n| n.as_str().to_string());
    let mut roots: Vec<Entity> = entities
        .iter()
        .copied()
        .filter(|&e| world.is_alive(e) && world.parent(e).is_none())
        .filter(|&e| name(e).as_deref() == Some(segments[0].as_str()))
        .collect();
    roots.sort_by_key(|e| e.index());
    let mut at = *roots.first()?;
    for segment in &segments[1..] {
        at = world
            .children(at)
            .iter()
            .copied()
            .find(|&c| name(c).as_deref() == Some(segment.as_str()))?;
    }
    Some(at)
}

#[test]
fn every_lookup_agrees_with_the_model_on_random_forests() {
    const NAMES: [&str; 4] = ["a", "b", "c", "a/b"];
    for seed in 1..=200u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let mut world = World::new();
        let mut entities: Vec<Entity> = Vec::new();
        for _ in 0..(5 + rng.below(25)) {
            let e = world.spawn();
            // One in five is left unnamed.
            if rng.below(5) != 0 {
                world.set_name(e, NAMES[rng.below(NAMES.len())]).unwrap();
            }
            entities.push(e);
        }
        // Random parenting, refused moves (cycles) ignored, plus churn.
        for _ in 0..rng.below(40) {
            let child = entities[rng.below(entities.len())];
            let target = entities[rng.below(entities.len())];
            match rng.below(6) {
                0 => {
                    world.remove_parent(child);
                }
                1 => {
                    world.despawn(child);
                }
                2 => {
                    let _ = world.set_name(child, NAMES[rng.below(NAMES.len())]);
                }
                3 => {
                    world.remove_name(child);
                }
                _ => {
                    let _ = world.set_parent(child, target);
                }
            }
        }

        // Every path of one to four segments over the same alphabet.
        let mut checked = 0;
        for len in 1..=4usize {
            let mut counters = vec![0usize; len];
            loop {
                let segments: Vec<String> =
                    counters.iter().map(|&i| NAMES[i].to_string()).collect();
                let want = model_find(&world, &entities, &segments);
                let list = EntityPath::from_segments(segments.clone()).unwrap();
                assert_eq!(
                    world.find_by_path(&list),
                    want,
                    "seed {seed}, path {segments:?}"
                );
                if let Some(found) = want {
                    // The relative form from the root of that match agrees too.
                    let top = world.root_of(found);
                    let rest = EntityPath::from_segments(segments[1..].to_vec());
                    if let Ok(rest) = rest {
                        if world.find_by_path(&list) == Some(found)
                            && world.path_of(found).is_some()
                        {
                            let via_top = world.find_child_by_path(top, &rest);
                            assert_eq!(via_top, want, "seed {seed}, path {segments:?}");
                        }
                    } else {
                        assert_eq!(found, top, "seed {seed}: a one-segment match is a root");
                    }
                }
                checked += 1;
                // Next combination.
                let mut i = 0;
                while i < len {
                    counters[i] += 1;
                    if counters[i] < NAMES.len() {
                        break;
                    }
                    counters[i] = 0;
                    i += 1;
                }
                if i == len {
                    break;
                }
            }
        }
        assert_eq!(checked, 4 + 16 + 64 + 256);

        // path_of: the names of the chain, root first. The first match wins at
        // every level and there is no backtracking, so a twin higher up can
        // lead the path elsewhere, or nowhere. Two things always hold: what a
        // path does reach carries that same path, and a path whose every name
        // is unique at its level reaches the entity itself.
        for &e in &entities {
            if !world.is_alive(e) {
                assert_eq!(world.path_of(e), None, "seed {seed}");
                continue;
            }
            let chain: Vec<Entity> = std::iter::once(e).chain(world.ancestors(e)).collect();
            let names: Option<Vec<String>> = chain
                .iter()
                .map(|&x| world.name_of(x).map(str::to_string))
                .collect();
            match (world.path_of(e), names) {
                (None, None) => {}
                (Some(p), Some(mut names)) => {
                    names.reverse();
                    assert_eq!(p.segments(), names.as_slice(), "seed {seed}");
                    if let Some(found) = world.find_by_path(&p) {
                        assert_eq!(
                            world.path_of(found),
                            Some(p.clone()),
                            "seed {seed}: what a path reaches carries that path"
                        );
                    }
                    let unique = chain.iter().all(|&x| {
                        let siblings: Vec<Entity> = match world.parent(x) {
                            Some(up) => world.children(up).to_vec(),
                            None => entities
                                .iter()
                                .copied()
                                .filter(|&r| world.is_alive(r) && world.parent(r).is_none())
                                .collect(),
                        };
                        siblings
                            .iter()
                            .filter(|&&s| world.name_of(s) == world.name_of(x))
                            .count()
                            == 1
                    });
                    if unique {
                        assert_eq!(
                            world.find_by_path(&p),
                            Some(e),
                            "seed {seed}: unique names lead back to the entity"
                        );
                    }
                }
                (got, want) => panic!("seed {seed}: path_of {got:?} but names {want:?}"),
            }
        }
    }
}

// ── disabled entities ───────────────────────────────────────────────────────

#[test]
fn a_disabled_root_is_still_found_by_name_and_path() {
    let mut world = World::new();
    let root = world.spawn_named("Level").unwrap();
    let door = world.spawn_named("Door").unwrap();
    parent(&mut world, door, root);
    world.set_disabled(root, true);
    assert_eq!(world.find_by_path(&path("Level")), Some(root));
    assert_eq!(world.find_by_path(&path("Level/Door")), Some(door));
}

#[test]
fn a_disabled_child_is_still_found_below_an_enabled_root() {
    let mut world = World::new();
    let root = world.spawn_named("Level").unwrap();
    let door = world.spawn_named("Door").unwrap();
    parent(&mut world, door, root);
    world.set_disabled(door, true);
    assert_eq!(world.find_by_path(&path("Level/Door")), Some(door));
    assert_eq!(world.find_child_by_path(root, &path("Door")), Some(door));
}

#[test]
fn a_path_round_trips_through_a_disabled_ancestor() {
    let mut world = World::new();
    let a = world.spawn_named("A").unwrap();
    let b = world.spawn_named("B").unwrap();
    let c = world.spawn_named("C").unwrap();
    parent(&mut world, b, a);
    parent(&mut world, c, b);
    world.set_disabled(a, true);
    assert!(world.is_effectively_disabled(c));
    let p = world.path_of(c).unwrap();
    assert_eq!(p.to_string(), "A/B/C");
    assert_eq!(world.find_by_path(&p), Some(c));
}

#[test]
fn among_equal_root_names_the_lowest_index_wins_even_when_it_is_disabled() {
    let mut world = World::new();
    let first = world.spawn_named("Twin").unwrap();
    let second = world.spawn_named("Twin").unwrap();
    assert!(first.index() < second.index());
    world.set_disabled(first, true);
    assert_eq!(world.find_by_path(&path("Twin")), Some(first));
    world.set_disabled(first, false);
    world.set_disabled(second, true);
    assert_eq!(world.find_by_path(&path("Twin")), Some(first));
}

#[test]
fn a_plain_query_for_names_skips_a_disabled_entity() {
    // The lookups above go out of their way to include them; the ordinary
    // query does not, like every other query.
    let mut world = World::new();
    let on = world.spawn_named("On").unwrap();
    let off = world.spawn_named("Off").unwrap();
    world.set_disabled(off, true);
    let seen: Vec<Entity> = world.query::<Name>().map(|(e, _)| e).collect();
    assert_eq!(seen, vec![on]);
}
