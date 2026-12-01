// NOTICE: tests for the Shell-aware `With`/`Without` of `data_filter.rs`.
// Design and history: docs/mid-ecs.md, "Shell-aware With and Without".
//
// Five entities, A(0)..A(4), the same everywhere:
//   0: A, Mark (Archetype Core)
//   1: A
//   2: A, Tag  (Sparse Shell)
//   3: A, Mark (Core), Tag (Shell)
//   4: A, B, Tag (Shell)
// `Mark` lives in the Archetype Core, `Tag` and `Tag2` in the Sparse Shell,
// `Never` nowhere. (A component type uses one storage for its whole life
// in a world, `world.rs` panics otherwise, so no type is in both.)

use std::collections::{BTreeSet, HashMap};
use std::sync::Mutex;

use crate::batching::BatchingStrategy;
use crate::filter::{Or, With, Without};
use crate::query_data::{Changed, QueryEntityError};
use crate::system_param::{Query, SystemState};
use crate::tick::{ChangeTracker, Mut};
use crate::world::{Entity, World};

use super::DataFilter;

#[derive(Debug, Clone, Copy, PartialEq)]
struct A(u32);
#[derive(Debug, Clone, Copy, PartialEq)]
struct B(u32);
struct Mark;
struct Tag;
struct Tag2;
struct Never;

fn five() -> (World, [Entity; 5]) {
    let mut world = World::new();
    let e: [Entity; 5] = std::array::from_fn(|i| {
        let e = world.spawn();
        world.insert_static(e, A(i as u32));
        e
    });
    world.insert_static(e[0], Mark);
    world.insert_static(e[3], Mark);
    world.insert_static(e[4], B(40));
    world.insert(e[2], Tag);
    world.insert(e[3], Tag);
    world.insert(e[4], Tag);
    (world, e)
}

/// The `A` values `F` keeps, through `query_data_filtered`.
fn kept<F: DataFilter>(world: &World) -> BTreeSet<u32> {
    world.query_data_filtered::<&A, F>().map(|a| a.0).collect()
}

/// The `A` values `F` keeps, through the exclusive iterator.
fn kept_mut<F: DataFilter>(world: &mut World) -> BTreeSet<u32> {
    world
        .query_data_mut_filtered::<Mut<A>, F>()
        .map(|a| a.0)
        .collect()
}

fn set(values: &[u32]) -> BTreeSet<u32> {
    values.iter().copied().collect()
}

// ── the basic meaning ────────────────────────────────────────────────

#[test]
fn with_sees_a_shell_component_and_without_leaves_it_out() {
    let (mut world, _) = five();
    assert_eq!(kept::<With<Tag>>(&world), set(&[2, 3, 4]));
    assert_eq!(kept::<Without<Tag>>(&world), set(&[0, 1]));
    assert_eq!(kept_mut::<With<Tag>>(&mut world), set(&[2, 3, 4]));
    assert_eq!(kept_mut::<Without<Tag>>(&mut world), set(&[0, 1]));
}

#[test]
fn a_core_component_filters_as_it_always_did() {
    let (mut world, _) = five();
    assert_eq!(kept::<With<Mark>>(&world), set(&[0, 3]));
    assert_eq!(kept::<Without<Mark>>(&world), set(&[1, 2, 4]));
    assert_eq!(kept_mut::<With<Mark>>(&mut world), set(&[0, 3]));
    assert_eq!(kept_mut::<Without<Mark>>(&mut world), set(&[1, 2, 4]));
}

#[test]
fn a_type_nothing_holds_matches_as_it_always_did() {
    let (mut world, _) = five();
    assert_eq!(kept::<With<Never>>(&world), set(&[]));
    assert_eq!(kept::<Without<Never>>(&world), set(&[0, 1, 2, 3, 4]));
    assert_eq!(kept_mut::<With<Never>>(&mut world), set(&[]));
    assert_eq!(
        kept_mut::<Without<Never>>(&mut world),
        set(&[0, 1, 2, 3, 4])
    );
}

#[test]
fn the_raw_filters_still_see_the_archetype_core_only() {
    // `QueryFilter` (the `*_filtered` methods on `query_static*`) decides per
    // archetype and has no Shell to ask; the documented split.
    let (world, _) = five();
    assert_eq!(world.query_static_filtered::<A, With<Tag>>().count(), 0);
    assert_eq!(world.query_static_filtered::<A, Without<Tag>>().count(), 5);
    assert_eq!(world.query_data_filtered::<&A, With<Tag>>().count(), 3);
}

// ── combinations ─────────────────────────────────────────────────────

#[test]
fn shell_and_core_terms_combine_in_tuples() {
    let (mut world, _) = five();
    assert_eq!(kept::<(With<Tag>, With<Mark>)>(&world), set(&[3]));
    assert_eq!(kept::<(With<Tag>, Without<Mark>)>(&world), set(&[2, 4]));
    assert_eq!(kept::<(Without<Tag>, With<Mark>)>(&world), set(&[0]));
    assert_eq!(kept::<(Without<Tag>, Without<Mark>)>(&world), set(&[1]));
    assert_eq!(kept::<(With<Tag>, With<B>)>(&world), set(&[4]));
    assert_eq!(
        kept_mut::<(With<Tag>, Without<Mark>)>(&mut world),
        set(&[2, 4])
    );
}

#[test]
fn or_sees_the_shell() {
    let (mut world, _) = five();
    assert_eq!(
        kept::<Or<(With<Tag>, With<Mark>)>>(&world),
        set(&[0, 2, 3, 4])
    );
    assert_eq!(
        kept::<Or<(With<Tag>, Without<Mark>)>>(&world),
        set(&[1, 2, 3, 4])
    );
    assert_eq!(
        kept::<Or<(Without<Tag>, With<Mark>)>>(&world),
        set(&[0, 1, 3])
    );
    assert_eq!(
        kept::<Or<(Without<Tag>, Without<Mark>)>>(&world),
        set(&[0, 1, 2, 4])
    );
    assert_eq!(
        kept_mut::<Or<(With<Tag>, With<Mark>)>>(&mut world),
        set(&[0, 2, 3, 4])
    );
}

#[test]
fn a_shell_filter_beside_a_row_level_filter_keeps_both() {
    let (mut world, _) = five();
    let mut tracker = ChangeTracker::new();
    tracker.update(&world);
    world.increment_change_tick();
    // Write A on entities 0, 2 and 4 only.
    for mut a in world.query_data_mut_filtered::<Mut<A>, ()>() {
        if matches!(a.0, 0 | 2 | 4) {
            a.0 += 100;
        }
    }
    let both: BTreeSet<u32> = world
        .query_data_filtered_since::<&A, (Changed<A>, With<Tag>)>(&tracker)
        .map(|a| a.0)
        .collect();
    assert_eq!(both, set(&[102, 104]));
    let changed_without: BTreeSet<u32> = world
        .query_data_filtered_since::<&A, (Changed<A>, Without<Tag>)>(&tracker)
        .map(|a| a.0)
        .collect();
    assert_eq!(changed_without, set(&[100]));
}

// ── the Shell changing under the filter ──────────────────────────────

#[test]
fn removing_a_shell_component_takes_the_entity_out_of_with() {
    let (mut world, e) = five();
    world.remove::<Tag>(e[2]);
    assert_eq!(kept::<With<Tag>>(&world), set(&[3, 4]));
    assert_eq!(kept::<Without<Tag>>(&world), set(&[0, 1, 2]));
}

#[test]
fn once_nothing_holds_the_type_the_filter_is_archetype_only_again() {
    let (mut world, e) = five();
    for entity in [e[2], e[3], e[4]] {
        world.remove::<Tag>(entity);
    }
    assert_eq!(kept::<With<Tag>>(&world), set(&[]));
    assert_eq!(kept::<Without<Tag>>(&world), set(&[0, 1, 2, 3, 4]));
    // The type is still known to the Shell, now with an empty column.
    world.insert(e[1], Tag);
    assert_eq!(kept::<With<Tag>>(&world), set(&[1]));
}

#[test]
fn despawning_takes_the_entity_out_of_a_shell_filter() {
    let (mut world, e) = five();
    assert!(world.despawn(e[3]));
    assert_eq!(kept::<With<Tag>>(&world), set(&[2, 4]));
    assert_eq!(kept::<Without<Tag>>(&world), set(&[0, 1]));
}

#[test]
fn a_slot_reused_by_a_new_entity_does_not_inherit_the_shell_component() {
    let (mut world, e) = five();
    assert!(world.despawn(e[2]));
    let fresh = world.spawn();
    world.insert_static(fresh, A(9));
    assert_eq!(fresh.index(), e[2].index(), "the slot is reused");
    assert_eq!(kept::<With<Tag>>(&world), set(&[3, 4]));
    assert_eq!(kept::<Without<Tag>>(&world), set(&[0, 1, 9]));
}

#[test]
fn moving_between_archetypes_keeps_the_shell_component_and_the_row_mapping() {
    // Many rows in one archetype, a few tagged; entities in the middle
    // leave it (the last row swaps into the hole), and the filter must
    // still pair every row with its own entity.
    let mut world = World::new();
    let all: Vec<Entity> = (0..40)
        .map(|i| {
            let e = world.spawn();
            world.insert_static(e, A(i));
            e
        })
        .collect();
    for (i, &e) in all.iter().enumerate() {
        if i % 3 == 0 {
            world.insert(e, Tag);
        }
    }
    for &i in &[5usize, 6, 12, 13, 30, 39] {
        world.insert_static(all[i], B(0));
    }
    let want: BTreeSet<u32> = (0..40).filter(|i| i % 3 == 0).collect();
    assert_eq!(kept::<With<Tag>>(&world), want);
    let rest: BTreeSet<u32> = (0..40).filter(|i| i % 3 != 0).collect();
    assert_eq!(kept::<Without<Tag>>(&world), rest);
}

// ── the exclusive iterator writes only what the filter kept ──────────

#[test]
fn a_writing_query_touches_and_stamps_only_the_selected_rows() {
    let (mut world, _) = five();
    let mut tracker = ChangeTracker::new();
    tracker.update(&world);
    world.increment_change_tick();
    for mut a in world.query_data_mut_filtered::<Mut<A>, With<Tag>>() {
        a.0 += 100;
    }
    let all: BTreeSet<u32> = world.query_data::<&A>().map(|a| a.0).collect();
    assert_eq!(all, set(&[0, 1, 102, 103, 104]));
    // Only the rows written through `Mut` count as changed: the rows the
    // filter skipped were fetched and dropped without being stamped.
    let changed: BTreeSet<u32> = world
        .query_data_filtered_since::<&A, Changed<A>>(&tracker)
        .map(|a| a.0)
        .collect();
    assert_eq!(changed, set(&[102, 103, 104]));
}

// ── lookups and the system parameter ─────────────────────────────────

#[test]
fn the_query_parameter_sees_the_shell_for_iteration_and_by_entity() {
    let (mut world, e) = five();
    let mut state = SystemState::<Query<&A, With<Tag>>>::new(&mut world);
    let q = state.get(&mut world);
    let values: BTreeSet<u32> = q.iter().map(|a| a.0).collect();
    assert_eq!(values, set(&[2, 3, 4]));
    assert_eq!(q.count(), 3);
    assert!(!q.is_empty());
    assert!(q.contains(e[2]) && q.contains(e[3]) && q.contains(e[4]));
    assert!(!q.contains(e[0]) && !q.contains(e[1]));
    assert_eq!(q.get(e[3]).map(|a| a.0), Ok(3));
    assert!(matches!(
        q.get(e[0]),
        Err(QueryEntityError::QueryDoesNotMatch(_))
    ));
    assert!(matches!(
        q.get(e[1]),
        Err(QueryEntityError::QueryDoesNotMatch(_))
    ));
}

#[test]
fn a_negated_shell_filter_looks_up_by_entity_too() {
    let (mut world, e) = five();
    let mut state = SystemState::<Query<&A, Without<Tag>>>::new(&mut world);
    let q = state.get(&mut world);
    assert_eq!(q.count(), 2);
    assert!(q.contains(e[0]) && q.contains(e[1]));
    assert!(!q.contains(e[2]) && !q.contains(e[3]) && !q.contains(e[4]));
    assert_eq!(q.get(e[1]).map(|a| a.0), Ok(1));
    assert!(matches!(
        q.get(e[4]),
        Err(QueryEntityError::QueryDoesNotMatch(_))
    ));
}

#[test]
fn a_writing_lookup_honours_the_shell() {
    let (mut world, e) = five();
    let mut state = SystemState::<Query<Mut<A>, With<Tag>>>::new(&mut world);
    {
        let mut q = state.get(&mut world);
        if let Ok(mut a) = q.get_mut(e[2]) {
            a.0 += 100;
        }
        assert!(matches!(
            q.get_mut(e[1]).map(|a| a.0),
            Err(QueryEntityError::QueryDoesNotMatch(_))
        ));
    }
    assert_eq!(world.get_static::<A>(e[2]).map(|a| a.0), Some(102));
    assert_eq!(world.get_static::<A>(e[1]).map(|a| a.0), Some(1));
}

#[test]
fn single_finds_the_one_entity_the_shell_leaves() {
    let (mut world, _) = five();
    let mut state = SystemState::<Query<&A, (With<Tag>, With<B>)>>::new(&mut world);
    let q = state.get(&mut world);
    assert_eq!(q.single().map(|a| a.0).ok(), Some(4));
}

#[test]
fn with_and_without_of_one_type_stay_disjoint_for_parameter_conflicts() {
    // The promise `With<T>` beside `Without<T>` always made: two writers
    // of the same component in one system, accepted because no row is in
    // both. Shell membership does not change that, and the two writers
    // really do touch different rows.
    let (mut world, _) = five();
    let mut state =
        SystemState::<(Query<Mut<A>, With<Tag>>, Query<Mut<A>, Without<Tag>>)>::new(&mut world);
    {
        let (mut tagged, mut untagged) = state.get(&mut world);
        for mut a in tagged.iter_mut() {
            a.0 += 100;
        }
        for mut a in untagged.iter_mut() {
            a.0 += 1000;
        }
    }
    let all: BTreeSet<u32> = world.query_data::<&A>().map(|a| a.0).collect();
    assert_eq!(all, set(&[1000, 1001, 102, 103, 104]));
}

// ── parallel iteration ───────────────────────────────────────────────

#[test]
fn batches_cover_exactly_the_rows_the_shell_filter_keeps() {
    // Several archetypes, small fixed batches, so windows cut archetypes
    // mid-way; every third entity is tagged.
    let mut world = World::new();
    let mut expected = BTreeSet::new();
    for i in 0..300u32 {
        let e = world.spawn();
        world.insert_static(e, A(i));
        match i % 4 {
            0 => {}
            1 => {
                world.insert_static(e, B(0));
            }
            2 => {
                world.insert_static(e, Mark);
            }
            _ => {
                world.insert_static(e, B(0));
                world.insert_static(e, Mark);
            }
        }
        if i % 3 == 0 {
            world.insert(e, Tag);
            expected.insert(i);
        }
    }
    let mut state = SystemState::<Query<&A, With<Tag>>>::new(&mut world);
    let q = state.get(&mut world);
    let batches = q
        .par_iter()
        .batching_strategy(BatchingStrategy::fixed(7))
        .into_batches();
    assert!(batches.len() > 4, "the rows were cut into several windows");
    let mut seen = Vec::new();
    for batch in batches {
        seen.extend(batch.map(|a| a.0));
    }
    let unique: BTreeSet<u32> = seen.iter().copied().collect();
    assert_eq!(seen.len(), unique.len(), "no row twice");
    assert_eq!(unique, expected);
}

#[test]
fn for_each_on_the_pool_honours_the_shell() {
    let mut world = World::new();
    let mut expected = 0u64;
    for i in 0..2_000u32 {
        let e = world.spawn();
        world.insert_static(e, A(i));
        if i % 5 == 0 {
            world.insert(e, Tag);
            expected += i as u64;
        }
    }
    let mut state = SystemState::<Query<&A, With<Tag>>>::new(&mut world);
    let q = state.get(&mut world);
    let total = Mutex::new(0u64);
    q.par_iter()
        .batching_strategy(BatchingStrategy::fixed(64))
        .for_each(|a| *total.lock().unwrap() += a.0 as u64);
    assert_eq!(*total.lock().unwrap(), expected);
}

#[test]
fn a_writing_batch_honours_the_shell() {
    let mut world = World::new();
    for i in 0..500u32 {
        let e = world.spawn();
        world.insert_static(e, A(i));
        if i % 2 == 0 {
            world.insert(e, Tag);
        }
    }
    let mut state = SystemState::<Query<Mut<A>, With<Tag>>>::new(&mut world);
    {
        let mut q = state.get(&mut world);
        q.par_iter_mut()
            .batching_strategy(BatchingStrategy::fixed(16))
            .for_each(|mut a| a.0 += 1_000);
    }
    // Even originals were tagged and bumped; odd ones untouched.
    let bumped: BTreeSet<u32> = world
        .query_data::<&A>()
        .filter(|a| a.0 >= 1_000)
        .map(|a| a.0 - 1_000)
        .collect();
    let want: BTreeSet<u32> = (0..500).filter(|i| i % 2 == 0).collect();
    assert_eq!(bumped, want);
    assert_eq!(world.query_data::<&A>().count(), 500);
}

// ── a random history against a model ─────────────────────────────────

struct Lcg(u64);
impl Lcg {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n
    }
}

#[derive(Clone, Copy, Default)]
struct Row {
    mark: bool,
    tag: bool,
    tag2: bool,
    b: bool,
}

/// What a filter keeps, as a function of the model's row.
type Predicate = fn(&Row) -> bool;

/// How much of the random history actually reached the cases that matter.
#[derive(Default, Debug)]
struct Reached {
    shell_inserts: usize,
    shell_removes: usize,
    emptied_columns: usize,
    second_shell_type: usize,
    moves: usize,
    despawns: usize,
    checks_with_a_live_shell: usize,
    checks_with_a_dead_shell: usize,
}

fn run_history(seed: u64, reached: &mut Reached) {
    let mut rng = Lcg(seed);
    let mut world = World::new();
    let mut model: HashMap<Entity, Row> = HashMap::new();
    let mut order: Vec<Entity> = Vec::new();

    fn assert_matches(world: &mut World, model: &HashMap<Entity, Row>, reached: &mut Reached) {
        // (With<Tag>) and (Without<Tag>): the pure-Shell terms.
        let cases: [(&str, Predicate, fn(&mut World) -> Vec<Entity>); 8] = [
            (
                "With<Tag>",
                |r| r.tag,
                |w| w.query_data_filtered::<Entity, With<Tag>>().collect(),
            ),
            (
                "Without<Tag>",
                |r| !r.tag,
                |w| w.query_data_filtered::<Entity, Without<Tag>>().collect(),
            ),
            (
                "With<Mark>",
                |r| r.mark,
                |w| w.query_data_filtered::<Entity, With<Mark>>().collect(),
            ),
            (
                "Without<Mark>",
                |r| !r.mark,
                |w| w.query_data_filtered::<Entity, Without<Mark>>().collect(),
            ),
            (
                "(With<Tag>, Without<Mark>)",
                |r| r.tag && !r.mark,
                |w| {
                    w.query_data_filtered::<Entity, (With<Tag>, Without<Mark>)>()
                        .collect()
                },
            ),
            (
                "Or<(With<Tag>, With<B>)>",
                |r| r.tag || r.b,
                |w| {
                    w.query_data_filtered::<Entity, Or<(With<Tag>, With<B>)>>()
                        .collect()
                },
            ),
            (
                "(With<Tag>, Without<Tag2>)",
                |r| r.tag && !r.tag2,
                |w| {
                    w.query_data_filtered::<Entity, (With<Tag>, Without<Tag2>)>()
                        .collect()
                },
            ),
            (
                "Or<(With<Tag>, With<Tag2>)>",
                |r| r.tag || r.tag2,
                |w| {
                    w.query_data_filtered::<Entity, Or<(With<Tag>, With<Tag2>)>>()
                        .collect()
                },
            ),
        ];
        for (name, keeps, run) in cases {
            let mut got = run(world);
            got.sort_by_key(|e| (e.index(), e.generation()));
            let mut want: Vec<Entity> = model
                .iter()
                .filter(|(_, row)| keeps(row))
                .map(|(&e, _)| e)
                .collect();
            want.sort_by_key(|e| (e.index(), e.generation()));
            assert_eq!(got, want, "{name}");
        }
        // The exclusive iterator and the counting/lookup paths, for one
        // filter that mixes a Shell and a Core term.
        let mut via_mut: Vec<Entity> = world
            .query_data_mut_filtered::<(Entity, Mut<A>), (With<Tag>, Without<Mark>)>()
            .map(|(e, _)| e)
            .collect();
        via_mut.sort_by_key(|e| (e.index(), e.generation()));
        let mut want: Vec<Entity> = model
            .iter()
            .filter(|(_, r)| r.tag && !r.mark)
            .map(|(&e, _)| e)
            .collect();
        want.sort_by_key(|e| (e.index(), e.generation()));
        assert_eq!(via_mut, want, "mut (With<Tag>, Without<Mark>)");

        let mut state = SystemState::<Query<Entity, (With<Tag>, Without<Mark>)>>::new(world);
        let q = state.get(world);
        assert_eq!(q.count(), want.len(), "count");
        for (&e, row) in model {
            assert_eq!(
                q.contains(e),
                row.tag && !row.mark,
                "contains {e:?} {}",
                row.tag
            );
        }
        if model.values().any(|r| r.tag) {
            reached.checks_with_a_live_shell += 1;
        } else {
            reached.checks_with_a_dead_shell += 1;
        }
    }

    for step in 0..400 {
        match rng.below(10) {
            // spawn (common, so the population stays up)
            0..=2 => {
                let e = world.spawn();
                world.insert_static(e, A(step as u32));
                model.insert(e, Row::default());
                order.push(e);
            }
            // Shell Tag on or off
            3 | 4 if !order.is_empty() => {
                let e = order[rng.below(order.len())];
                let row = model.get_mut(&e).unwrap();
                if row.tag {
                    world.remove::<Tag>(e);
                    row.tag = false;
                    reached.shell_removes += 1;
                    if !model.values().any(|r| r.tag) {
                        reached.emptied_columns += 1;
                    }
                } else {
                    world.insert(e, Tag);
                    row.tag = true;
                    reached.shell_inserts += 1;
                }
            }
            // Core Mark on or off (an archetype move)
            5 if !order.is_empty() => {
                let e = order[rng.below(order.len())];
                let row = model.get_mut(&e).unwrap();
                if row.mark {
                    world.remove_static::<Mark>(e);
                    row.mark = false;
                } else {
                    world.insert_static(e, Mark);
                    row.mark = true;
                }
                reached.moves += 1;
            }
            // A second Shell type on or off
            6 if !order.is_empty() => {
                let e = order[rng.below(order.len())];
                let row = model.get_mut(&e).unwrap();
                if row.tag2 {
                    world.remove::<Tag2>(e);
                    row.tag2 = false;
                } else {
                    world.insert(e, Tag2);
                    row.tag2 = true;
                }
                if row.tag && row.tag2 {
                    reached.second_shell_type += 1;
                }
            }
            // B on or off (an archetype move that leaves the Shell alone)
            7 if !order.is_empty() => {
                let e = order[rng.below(order.len())];
                let row = model.get_mut(&e).unwrap();
                if row.b {
                    world.remove_static::<B>(e);
                    row.b = false;
                } else {
                    world.insert_static(e, B(0));
                    row.b = true;
                }
                reached.moves += 1;
            }
            // despawn
            8 | 9 if order.len() > 3 => {
                let at = rng.below(order.len());
                let e = order.swap_remove(at);
                assert!(world.despawn(e));
                model.remove(&e);
                reached.despawns += 1;
            }
            _ => {}
        }
        assert_matches(&mut world, &model, reached);
    }
}

#[test]
fn random_histories_match_a_model_for_every_shell_filter() {
    let mut reached = Reached::default();
    for seed in 0..8u64 {
        run_history(
            seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(7),
            &mut reached,
        );
    }
    // The history must reach what the filters are for.
    assert!(reached.shell_inserts > 300, "{reached:?}");
    assert!(reached.shell_removes > 150, "{reached:?}");
    assert!(reached.emptied_columns > 3, "{reached:?}");
    assert!(reached.second_shell_type > 20, "{reached:?}");
    assert!(reached.moves > 400, "{reached:?}");
    assert!(reached.despawns > 150, "{reached:?}");
    assert!(reached.checks_with_a_live_shell > 1_000, "{reached:?}");
    assert!(reached.checks_with_a_dead_shell > 20, "{reached:?}");
}
