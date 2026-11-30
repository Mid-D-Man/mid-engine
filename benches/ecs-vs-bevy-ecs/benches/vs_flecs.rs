// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/ecs-vs-bevy-ecs.md, section "vs_flecs.rs"
// ============================================================================

//! flecs variants of the groups in `vs_bevy_ecs.rs`.
//!
//! Every group here has the same name, the same entity count (`N`) and the
//! same data as its counterpart in `vs_bevy_ecs.rs`, and adds a `flecs_ecs`
//! variant to it. `scripts/bench_vs_bevy_ecs.py` merges the two raw outputs
//! into one table per group.
//!
//! Variants:
//! - `flecs_ecs`: the plain flecs Rust API for the operation, with cached
//!   queries.
//! - `flecs_ecs_batched`: the same operation with each entity's changes
//!   wrapped in `World::defer`, so flecs queues them and applies them when
//!   the closure ends. Only present where an operation changes more than one
//!   component.
//! - `flecs_ecs_uncached`: the same dense query on an uncached query, which
//!   is what `World::new_query` builds. Only present for
//!   `dense_query_iteration`.
//! - `flecs_ecs_query_per_parent`: `hierarchy_iterate_children` through one
//!   cached query per parent instead of `each_child`. Only present there.
//! - `flecs_ecs_with_world`: `spawn_single_component` with world creation and
//!   teardown inside the timed region, as the mid-ecs and bevy_ecs variants of
//!   that group are timed. Only present for `spawn_single_component`.
//!
//! The three `hierarchy_*` groups at the end of the file are flecs's side of
//! the parent-child groups in `vs_bevy_ecs.rs`.
//!
//! Run: `cargo bench -p ecs-vs-bevy-ecs --features flecs --bench vs_flecs`

use criterion::{black_box, criterion_group, criterion_main, BatchSize, Criterion};
use flecs_ecs::prelude::*;

const N: usize = 10_000;

#[derive(Component, Clone, Copy)]
#[allow(dead_code)]
struct FlecsPosition {
    x: f32,
    y: f32,
    z: f32,
}

#[derive(Component, Clone, Copy)]
#[allow(dead_code)]
struct FlecsVelocity {
    dx: f32,
    dy: f32,
    dz: f32,
}

// Zero-sized types are tags in flecs.
#[derive(Component)]
struct FlecsMarker;

#[derive(Component)]
struct FlecsFrozen;

const POS: FlecsPosition = FlecsPosition {
    x: 1.0,
    y: 2.0,
    z: 3.0,
};
const VEL: FlecsVelocity = FlecsVelocity {
    dx: 0.1,
    dy: 0.2,
    dz: 0.3,
};

/// A fresh world with the four component types already registered, so a
/// timed region never pays for component registration.
fn new_world() -> World {
    let world = World::new();
    world.component::<FlecsPosition>();
    world.component::<FlecsVelocity>();
    world.component::<FlecsMarker>();
    world.component::<FlecsFrozen>();
    world
}

fn spawn_entities(world: &World, count: usize) -> Vec<Entity> {
    (0..count)
        .map(|_| world.entity().set(POS).set(VEL).id())
        .collect()
}

/// Reads every `FlecsPosition` back through a fresh uncached query. Used by
/// the setup checks of the mutable groups.
fn position_sum(world: &World) -> f32 {
    let mut sum = 0.0f32;
    world
        .new_query::<&FlecsPosition>()
        .each(|pos| sum += pos.x);
    sum
}

// World creation and teardown cost, reported on its own. Every timed region
// below excludes it: `new_world` runs in the setup closure and each routine
// hands the world back so it is dropped outside the measurement.
fn bench_world_new_and_drop(c: &mut Criterion) {
    let mut g = c.benchmark_group("world_new_and_drop");

    g.bench_function("flecs_ecs", |b| {
        b.iter(|| black_box(new_world()));
    });

    g.finish();
}

fn bench_spawn(c: &mut Criterion) {
    let mut g = c.benchmark_group("spawn_n_entities_two_components");

    g.bench_function("flecs_ecs", |b| {
        b.iter_batched(
            new_world,
            |world| {
                for _ in 0..N {
                    world.entity().set(POS).set(VEL);
                }
                world
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

fn bench_spawn_bundle_direct(c: &mut Criterion) {
    let mut g = c.benchmark_group("spawn_bundle_direct");

    // flecs has no per-entity call that creates an entity with components in
    // one step, so the plain variant is the same loop as the group above.
    g.bench_function("flecs_ecs", |b| {
        b.iter_batched(
            new_world,
            |world| {
                for _ in 0..N {
                    world.entity().set(POS).set(VEL);
                }
                world
            },
            BatchSize::LargeInput,
        );
    });

    g.bench_function("flecs_ecs_batched", |b| {
        b.iter_batched(
            new_world,
            |world| {
                for _ in 0..N {
                    world.defer(|| {
                        world.entity().set(POS).set(VEL);
                    });
                }
                world
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

#[inline(never)]
fn flecs_spawn_single(world: &World, n: usize) {
    for _ in 0..n {
        world.entity().set(POS);
    }
}

#[inline(never)]
fn flecs_spawn_single_new_world(n: usize) -> World {
    let world = new_world();
    flecs_spawn_single(&world, n);
    world
}

fn bench_spawn_single_component(c: &mut Criterion) {
    let mut g = c.benchmark_group("spawn_single_component");

    g.bench_function("flecs_ecs", |b| {
        b.iter_batched(
            new_world,
            |world| {
                flecs_spawn_single(&world, N);
                world
            },
            BatchSize::LargeInput,
        );
    });

    g.bench_function("flecs_ecs_with_world", |b| {
        b.iter(|| black_box(flecs_spawn_single_new_world(N)));
    });

    g.finish();
}

fn bench_query_static_single_component(c: &mut Criterion) {
    let world = new_world();
    spawn_entities(&world, N);
    let query = world.query::<&FlecsPosition>().set_cached().build();

    let mut g = c.benchmark_group("query_static_single_component");

    g.bench_function("flecs_ecs", |b| {
        b.iter(|| {
            let mut sum = 0.0f32;
            query.each(|pos| sum += pos.x);
            black_box(sum);
        });
    });

    g.finish();
}

fn bench_dense_query_iteration(c: &mut Criterion) {
    let world = new_world();
    spawn_entities(&world, N);
    let cached = world
        .query::<(&FlecsPosition, &FlecsVelocity)>()
        .set_cached()
        .build();
    let uncached = world.new_query::<(&FlecsPosition, &FlecsVelocity)>();

    let mut g = c.benchmark_group("dense_query_iteration");

    g.bench_function("flecs_ecs", |b| {
        b.iter(|| {
            let mut sum = 0.0f32;
            cached.each(|(pos, vel)| sum += pos.x + vel.dx);
            black_box(sum);
        });
    });

    g.bench_function("flecs_ecs_uncached", |b| {
        b.iter(|| {
            let mut sum = 0.0f32;
            uncached.each(|(pos, vel)| sum += pos.x + vel.dx);
            black_box(sum);
        });
    });

    g.finish();
}

// Same three populations as the filtered group in `vs_bevy_ecs.rs`: the
// query visits the first `MARKED` entities only.
fn bench_filtered_query_iteration(c: &mut Criterion) {
    const MARKED: usize = N / 2;
    const PLAIN: usize = N / 4;
    const FROZEN: usize = N / 4;

    let world = new_world();
    for _ in 0..MARKED {
        world.entity().set(POS).set(VEL).add(FlecsMarker);
    }
    for _ in 0..PLAIN {
        world.entity().set(POS).set(VEL);
    }
    for _ in 0..FROZEN {
        world
            .entity()
            .set(POS)
            .set(VEL)
            .add(FlecsMarker)
            .add(FlecsFrozen);
    }
    let query = world
        .query::<(&FlecsPosition, &FlecsVelocity)>()
        .with(FlecsMarker)
        .without(FlecsFrozen)
        .set_cached()
        .build();

    assert_eq!(query.count(), MARKED as i32);

    let mut g = c.benchmark_group("filtered_query_iteration");

    g.bench_function("flecs_ecs", |b| {
        b.iter(|| {
            let mut sum = 0.0f32;
            query.each(|(pos, vel)| sum += pos.x + vel.dx);
            black_box(sum);
        });
    });

    g.finish();
}

// The mutable groups use `each_entity` so the item shape matches the other
// engines' mutable queries, which always carry the entity.
fn bench_mutable_query_single_component(c: &mut Criterion) {
    let world = new_world();
    for _ in 0..N {
        world.entity().set(POS);
    }
    let query = world.query::<&mut FlecsPosition>().set_cached().build();

    query.each_entity(|_, pos| pos.x += 1.0);
    let expected = 2.0 * N as f32;
    let sum = position_sum(&world);
    assert!((sum - expected).abs() < 1.0, "flecs_ecs wrote {sum}");

    let mut g = c.benchmark_group("mutable_query_single_component");

    g.bench_function("flecs_ecs", |b| {
        b.iter(|| {
            query.each_entity(|_, pos| pos.x += 1.0);
        });
    });

    g.finish();
}

fn bench_mutable_query_iteration(c: &mut Criterion) {
    let world = new_world();
    spawn_entities(&world, N);
    let query = world
        .query::<(&mut FlecsPosition, &FlecsVelocity)>()
        .set_cached()
        .build();

    query.each_entity(|_, (pos, vel)| pos.x += vel.dx);
    let expected = 1.1 * N as f32;
    let sum = position_sum(&world);
    assert!((sum - expected).abs() < 1.0, "flecs_ecs wrote {sum}");

    let mut g = c.benchmark_group("mutable_query_iteration");

    g.bench_function("flecs_ecs", |b| {
        b.iter(|| {
            query.each_entity(|_, (pos, vel)| pos.x += vel.dx);
        });
    });

    g.finish();
}

fn bench_structural_churn(c: &mut Criterion) {
    let mut g = c.benchmark_group("structural_churn_insert_remove");

    g.bench_function("flecs_ecs", |b| {
        b.iter_batched(
            || {
                let world = new_world();
                let entities: Vec<Entity> =
                    (0..N).map(|_| world.entity().set(POS).id()).collect();
                (world, entities)
            },
            |(world, entities)| {
                for &id in &entities {
                    world
                        .entity_from_id(id)
                        .add(FlecsMarker)
                        .remove(FlecsMarker::id());
                }
                (world, entities)
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

#[inline(never)]
fn flecs_insert_single(world: &World, entities: &[Entity]) {
    for &id in entities {
        world.entity_from_id(id).set(POS);
    }
}

fn bench_insert_single_component(c: &mut Criterion) {
    let mut g = c.benchmark_group("insert_single_component");

    g.bench_function("flecs_ecs", |b| {
        b.iter_batched(
            || {
                let world = new_world();
                let entities: Vec<Entity> = (0..N).map(|_| world.entity().id()).collect();
                (world, entities)
            },
            |(world, entities)| {
                flecs_insert_single(&world, &entities);
                (world, entities)
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

#[inline(never)]
fn flecs_remove_single(world: &World, entities: &[Entity]) {
    for &id in entities {
        world.entity_from_id(id).remove(FlecsPosition::id());
    }
}

fn bench_remove_single_component(c: &mut Criterion) {
    let mut g = c.benchmark_group("remove_single_component");

    g.bench_function("flecs_ecs", |b| {
        b.iter_batched(
            || {
                let world = new_world();
                let entities: Vec<Entity> =
                    (0..N).map(|_| world.entity().set(POS).id()).collect();
                (world, entities)
            },
            |(world, entities)| {
                flecs_remove_single(&world, &entities);
                (world, entities)
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

// `try_get` locks the entity's table for the length of the callback.
#[inline(never)]
fn flecs_get_random_access(world: &World, entities: &[Entity]) -> f32 {
    let mut sum = 0.0f32;
    for &id in entities {
        if let Some(x) = world.entity_from_id(id).try_get::<&FlecsPosition>(|pos| pos.x) {
            sum += x;
        }
    }
    sum
}

fn bench_get_component_random_access(c: &mut Criterion) {
    let world = new_world();
    let entities = spawn_entities(&world, N);

    let mut g = c.benchmark_group("get_component_random_access");

    g.bench_function("flecs_ecs", |b| {
        b.iter(|| black_box(flecs_get_random_access(&world, &entities)));
    });

    g.finish();
}

#[inline(never)]
fn flecs_insert_bundle_existing(world: &World, entities: &[Entity]) {
    for &id in entities {
        world.entity_from_id(id).set(POS).set(VEL);
    }
}

#[inline(never)]
fn flecs_insert_bundle_existing_batched(world: &World, entities: &[Entity]) {
    for &id in entities {
        world.defer(|| {
            world.entity_from_id(id).set(POS).set(VEL);
        });
    }
}

// Each entity starts with a `FlecsMarker` tag, as in `vs_bevy_ecs.rs`.
fn bench_insert_bundle_on_existing_entity(c: &mut Criterion) {
    let setup = || {
        let world = new_world();
        let entities: Vec<Entity> = (0..N).map(|_| world.entity().add(FlecsMarker).id()).collect();
        (world, entities)
    };

    let mut g = c.benchmark_group("insert_bundle_on_existing_entity");

    g.bench_function("flecs_ecs", |b| {
        b.iter_batched(
            setup,
            |(world, entities)| {
                flecs_insert_bundle_existing(&world, &entities);
                (world, entities)
            },
            BatchSize::LargeInput,
        );
    });

    g.bench_function("flecs_ecs_batched", |b| {
        b.iter_batched(
            setup,
            |(world, entities)| {
                flecs_insert_bundle_existing_batched(&world, &entities);
                (world, entities)
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

#[inline(never)]
fn flecs_remove_bundle(world: &World, entities: &[Entity]) {
    for &id in entities {
        world
            .entity_from_id(id)
            .remove(FlecsPosition::id())
            .remove(FlecsVelocity::id());
    }
}

#[inline(never)]
fn flecs_remove_bundle_batched(world: &World, entities: &[Entity]) {
    for &id in entities {
        world.defer(|| {
            world
                .entity_from_id(id)
                .remove(FlecsPosition::id())
                .remove(FlecsVelocity::id());
        });
    }
}

// Each entity starts with `[FlecsMarker, FlecsPosition, FlecsVelocity]` and
// ends on `[FlecsMarker]`.
fn bench_remove_bundle(c: &mut Criterion) {
    let setup = || {
        let world = new_world();
        let entities: Vec<Entity> = (0..N)
            .map(|_| world.entity().add(FlecsMarker).set(POS).set(VEL).id())
            .collect();
        (world, entities)
    };

    let mut g = c.benchmark_group("remove_bundle_two_components");

    g.bench_function("flecs_ecs", |b| {
        b.iter_batched(
            setup,
            |(world, entities)| {
                flecs_remove_bundle(&world, &entities);
                (world, entities)
            },
            BatchSize::LargeInput,
        );
    });

    g.bench_function("flecs_ecs_batched", |b| {
        b.iter_batched(
            setup,
            |(world, entities)| {
                flecs_remove_bundle_batched(&world, &entities);
                (world, entities)
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

// ── hierarchy groups ────────────────────────────────────────────────────
//
// Same tree and same three groups as the hierarchy section of
// `vs_bevy_ecs.rs`: `HIER_PARENTS` parents with `HIER_CHILDREN` children
// each, every child carrying one `FlecsPosition`. In flecs a child is an
// entity with a `ChildOf` pair, so each parent with children gets a table of
// its own: that fragmentation is part of what these groups measure.
// `flecs_ecs_batched` wraps each child's two changes (the component and the
// pair) in `World::defer`.

const HIER_PARENTS: usize = 100;
const HIER_CHILDREN: usize = N / HIER_PARENTS;

#[inline(never)]
fn flecs_hier_spawn_children(world: &World, parents: &[Entity]) {
    for &p in parents {
        for _ in 0..HIER_CHILDREN {
            world.entity().set(POS).child_of(p);
        }
    }
}

#[inline(never)]
fn flecs_hier_spawn_children_batched(world: &World, parents: &[Entity]) {
    for &p in parents {
        for _ in 0..HIER_CHILDREN {
            world.defer(|| {
                world.entity().set(POS).child_of(p);
            });
        }
    }
}

/// The parents spawned, no children.
fn flecs_hier_world() -> (World, Vec<Entity>) {
    let world = new_world();
    let parents = (0..HIER_PARENTS).map(|_| world.entity().id()).collect();
    (world, parents)
}

fn flecs_hier_tree() -> (World, Vec<Entity>) {
    let (world, parents) = flecs_hier_world();
    flecs_hier_spawn_children(&world, &parents);
    (world, parents)
}

fn bench_hierarchy_spawn_children(c: &mut Criterion) {
    let mut g = c.benchmark_group("hierarchy_spawn_children");

    g.bench_function("flecs_ecs", |b| {
        b.iter_batched(
            flecs_hier_world,
            |(world, parents)| {
                flecs_hier_spawn_children(&world, &parents);
                (world, parents)
            },
            BatchSize::LargeInput,
        );
    });

    g.bench_function("flecs_ecs_batched", |b| {
        b.iter_batched(
            flecs_hier_world,
            |(world, parents)| {
                flecs_hier_spawn_children_batched(&world, &parents);
                (world, parents)
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

#[inline(never)]
fn flecs_hier_sum(world: &World, parents: &[Entity]) -> f32 {
    let mut sum = 0.0f32;
    for &p in parents {
        world.entity_from_id(p).each_child(|child| {
            child.try_get::<&FlecsPosition>(|pos| sum += pos.x);
        });
    }
    sum
}

// The other idiom: one cached query per parent, matching the children by
// their `(ChildOf, parent)` pair and handing out `FlecsPosition`
// directly. The queries are built outside the timed region.
#[inline(never)]
fn flecs_hier_sum_queries(queries: &[Query<&FlecsPosition>]) -> f32 {
    let mut sum = 0.0f32;
    for query in queries {
        query.each(|pos| sum += pos.x);
    }
    sum
}

fn bench_hierarchy_iterate_children(c: &mut Criterion) {
    // Read-only, so one world is built outside the loop and reused.
    let mut g = c.benchmark_group("hierarchy_iterate_children");

    let (world, parents) = flecs_hier_tree();
    assert_eq!(flecs_hier_sum(&world, &parents), N as f32);
    g.bench_function("flecs_ecs", |b| {
        b.iter(|| black_box(flecs_hier_sum(&world, &parents)));
    });

    let queries: Vec<Query<&FlecsPosition>> = parents
        .iter()
        .map(|&p| {
            world
                .query::<&FlecsPosition>()
                .with((flecs::ChildOf::ID, p))
                .set_cached()
                .build()
        })
        .collect();
    assert_eq!(flecs_hier_sum_queries(&queries), N as f32);
    g.bench_function("flecs_ecs_query_per_parent", |b| {
        b.iter(|| black_box(flecs_hier_sum_queries(&queries)));
    });

    g.finish();
}

#[inline(never)]
fn flecs_hier_despawn(world: &World, parents: &[Entity]) {
    for &p in parents {
        world.entity_from_id(p).destruct();
    }
}

fn bench_hierarchy_despawn_parents(c: &mut Criterion) {
    let mut g = c.benchmark_group("hierarchy_despawn_parents");

    // Once, outside the timing: a destructed parent takes its children along.
    {
        let (world, parents) = flecs_hier_tree();
        let mut child = None;
        world
            .entity_from_id(parents[0])
            .each_child(|c| child = Some(c.id()));
        let child = child.expect("the first parent has children");
        flecs_hier_despawn(&world, &parents);
        assert!(!world.is_alive(child));
    }

    g.bench_function("flecs_ecs", |b| {
        b.iter_batched(
            flecs_hier_tree,
            |(world, parents)| {
                flecs_hier_despawn(&world, &parents);
                (world, parents)
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

criterion_group!(
    benches,
    bench_world_new_and_drop,
    bench_spawn,
    bench_spawn_bundle_direct,
    bench_spawn_single_component,
    bench_query_static_single_component,
    bench_dense_query_iteration,
    bench_filtered_query_iteration,
    bench_mutable_query_single_component,
    bench_mutable_query_iteration,
    bench_structural_churn,
    bench_insert_single_component,
    bench_remove_single_component,
    bench_get_component_random_access,
    bench_insert_bundle_on_existing_entity,
    bench_remove_bundle,
    bench_hierarchy_spawn_children,
    bench_hierarchy_iterate_children,
    bench_hierarchy_despawn_parents
);
criterion_main!(benches);
