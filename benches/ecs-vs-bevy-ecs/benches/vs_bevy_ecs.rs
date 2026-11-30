// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/ecs-vs-bevy-ecs.md, section "vs_bevy_ecs.rs"
// ============================================================================

//! Direct comparison of mid-ecs's storage engine against bevy_ecs's, on
//! equivalent real workloads.
//!
//! Run: `cargo bench -p ecs-vs-bevy-ecs --bench vs_bevy_ecs`
//! HTML report: `target/criterion/report/index.html`
//!
//! NOTE ON VERIFICATION: bevy_ecs 0.19.1 declares `rust-version =
//! "1.95.0"` (see this crate's own Cargo.toml). Real CI's
//! `dtolnay/rust-toolchain@stable` clears that; the sandbox this was
//! *written* in (apt's rustc-1.91) does not, so the mid-ecs half below
//! was compiled, run, and its numbers are real -- but the bevy_ecs half
//! could only be grounded by reading bevy_ecs's real source directly
//! (`world/mod.rs`, `world/entity_access/world_mut.rs`, `query/state.rs`
//! in `Mid-D-Man/bevy`) and was NOT locally compiled. Confirm this
//! actually builds on the next CI run before trusting bevy_ecs's numbers
//! specifically.
//!
//! WORKLOAD DESIGN: eleven groups now, not four -- the original four
//! (below) were a broad-workload overview; six more were added this
//! pass as single-op and multi-op comparisons, matching the
//! granularity `crates/mid-math/benches/vs_glam.rs` already uses (one
//! bench_function pair per concrete operation). See each new group's
//! own comment at its `fn bench_*` definition further down for what
//! it isolates and why. The four original groups:
//!
//! - `spawn`: raw entity + two-component creation throughput via
//!   `World::spawn()` then `World::insert_bundle(e, bundle)` -- still
//!   a real, legitimate call pattern (dynamic code that doesn't know
//!   the bundle at spawn time), and still not apples-to-apples against
//!   bevy's one-step `World::spawn(bundle)`; kept exactly as-is so this
//!   benchmark keeps measuring that path's real cost rather than
//!   hiding it. `spawn_bundle_direct` (below) is the apples-to-apples
//!   comparison: mid-ecs's own `World::spawn_bundle`, added once this
//!   gap was profiled (see `docs/mid-ecs.md`, "Direct bundle spawn").
//! - `filtered_query_iteration`: `With`/`Without` archetype filters,
//!   added with `World::query2_static_ref_filtered` -- see that group's
//!   own comment at `bench_filtered_query_iteration` below.
//! - `query_static_single_component`: one-component dense iteration,
//!   added after `dense_query_iteration`'s own fix (below) turned up a
//!   real, separate bug in the single-column path -- see
//!   `crates/mid-ecs/src/archetype.rs`'s `Iter1` doc comment. This
//!   group is the same-machine, same-run confirmation that fix holds
//!   up against `bevy_ecs` directly, not just against mid-ecs's own
//!   prior numbers in `crates/mid-ecs/benches/archetype_core.rs`.
//! - `dense_query_iteration`: the hottest, most common real operation
//!   (matches `GlobalTransform`'s own "hottest, most-iterated component"
//!   framing in docs/mid-ecs.md) -- iterate every entity's two
//!   components and touch both. **Real history worth keeping**: this
//!   group measured mid-ecs at ~18-21x slower than `bevy_ecs` across
//!   three real CI platforms (ubuntu/macos/arm) before a two-part fix
//!   (`crates/mid-ecs/src/archetype.rs`'s `Iter1`/`Iter2` doc comments
//!   have the full writeup) replaced a `flat_map`/`filter`/`zip`
//!   combinator-adaptor chain with a hand-written state machine shaped
//!   like `bevy_ecs`'s own `QueryIterationCursor::next` (real source
//!   read directly, `Mid-D-Man/bevy`, `query/iter.rs`). Zero `unsafe`
//!   added -- the combinator-chain overhead itself was the dominant
//!   cost, not bounds-checking. Same-crate internal bench (N=10,000):
//!   152.34µs -> 9.1605µs, landing within noise of `bevy_ecs`'s own
//!   9.3882µs from the CI run that first surfaced this gap. This group
//!   should confirm that holds on real CI, not just in the sandbox that
//!   found and fixed it.
//! - `raw_slice_ceiling`: no ECS abstraction at all -- two plain
//!   `Vec<Position>`/`Vec<Velocity>`, iterated with a bare `for i in
//!   0..len` loop, for both "engines" (bevy_ecs's own storage isn't
//!   involved either -- this is the same workload, not bevy-specific).
//!   Added alongside the `dense_query_iteration` fix specifically to
//!   answer the question that fix's own numbers raise: once mid-ecs and
//!   `bevy_ecs` are within noise of each other, are they *both* still
//!   paying some shared, engine-agnostic floor (allocation pattern,
//!   memory layout, whatever this specific runner's cache/branch
//!   predictor does with this exact loop shape), or has either one
//!   actually reached the real ceiling? A real interpretability anchor
//!   for every group above, not a claim about either engine on its own.
//! - `structural_churn`: repeated single-component insert+remove on
//!   already-populated entities, forcing an archetype migration each
//!   time. Directly tests the tradeoff docs/mid-ecs.md's own top-level
//!   doc comment calls out: mid-ecs's safe `Box<dyn Any>`-boxing move
//!   per migrated component vs. bevy's unsafe raw-pointer table move --
//!   a "no profiled need here" claim this benchmark can actually check.
//!   **Not yet investigated**: this group's ~2.9-4.3x gap (real CI,
//!   three platforms) is a separate operation from the two fixed above
//!   (structural migration, not dense iteration) and has had no
//!   equivalent root-cause pass yet -- next real target, not assumed to
//!   have the same cause as the query-iteration gap did.
//!
//! Two more groups were added later for the bulk mutable queries:
//! `mutable_query_single_component` and `mutable_query_iteration` (see
//! `bench_mutable_query_single_component`, and `docs/mid-ecs.md`, "Mutable
//! queries" and "Mutable-query benches").
//!
//! Three more cover the parent-child hierarchy: `hierarchy_spawn_children`,
//! `hierarchy_iterate_children` and `hierarchy_despawn_parents` (see the
//! comment above `bench_hierarchy_spawn_children`).

use bevy_ecs::hierarchy::{ChildOf as BevyChildOf, Children as BevyChildren};
use bevy_ecs::prelude::{Component, Entity as BevyEntity, World as BevyWorld};
use bevy_ecs::query::{With as BevyWith, Without as BevyWithout};
use criterion::{black_box, criterion_group, criterion_main, BatchSize, Criterion};
use mid_ecs::{ChildOf as MidChildOf, With as MidWith, Without as MidWithout, World as MidWorld};

const N: usize = 10_000;

// ── mid-ecs side ────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
struct Position {
    x: f32,
    y: f32,
    z: f32,
}

#[derive(Clone, Copy)]
struct Velocity {
    dx: f32,
    dy: f32,
    dz: f32,
}

struct Marker;

/// Second marker, used only by `filtered_query_iteration`.
struct Frozen;

// ── bevy_ecs side (separate types -- bevy's `Component` derive adds
// storage/registration machinery mid-ecs's plain structs don't carry,
// so these can't be the same types as above even though the shape is
// identical) ─────────────────────────────────────────────────────────

#[derive(Component, Clone, Copy)]
struct BevyPosition {
    x: f32,
    y: f32,
    z: f32,
}

#[derive(Component, Clone, Copy)]
struct BevyVelocity {
    dx: f32,
    dy: f32,
    dz: f32,
}

#[derive(Component)]
struct BevyMarker;

#[derive(Component)]
struct BevyFrozen;

fn bench_spawn(c: &mut Criterion) {
    let mut g = c.benchmark_group("spawn_n_entities_two_components");

    g.bench_function("mid-ecs", |b| {
        b.iter_batched(
            MidWorld::new,
            |mut world| {
                for _ in 0..N {
                    let e = world.spawn();
                    world.insert_bundle(
                        e,
                        (
                            Position {
                                x: 1.0,
                                y: 2.0,
                                z: 3.0,
                            },
                            Velocity {
                                dx: 0.1,
                                dy: 0.2,
                                dz: 0.3,
                            },
                        ),
                    );
                }
                black_box(world);
            },
            BatchSize::LargeInput,
        );
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter_batched(
            BevyWorld::new,
            |mut world| {
                for _ in 0..N {
                    world.spawn((
                        BevyPosition {
                            x: 1.0,
                            y: 2.0,
                            z: 3.0,
                        },
                        BevyVelocity {
                            dx: 0.1,
                            dy: 0.2,
                            dz: 0.3,
                        },
                    ));
                }
                black_box(world);
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

// Fair one-step comparison, added once `World::spawn_bundle` existed:
// bevy's `World::spawn(bundle)` places an entity directly into its
// final archetype in one call. `bench_spawn` above measures mid-ecs's
// `spawn()` + `insert_bundle()` -- a real, still-legitimate call
// pattern (dynamic code that doesn't know the bundle at spawn time),
// deliberately left as-is rather than "fixed" to hide that path's real
// cost. This group is the other, now-real comparison: mid-ecs's own
// direct `World::spawn_bundle`, which the note on `bench_spawn` used to
// say mid-ecs had no equivalent for.
fn bench_spawn_bundle_direct(c: &mut Criterion) {
    let mut g = c.benchmark_group("spawn_bundle_direct");

    g.bench_function("mid-ecs", |b| {
        b.iter_batched(
            MidWorld::new,
            |mut world| {
                for _ in 0..N {
                    world.spawn_bundle((
                        Position {
                            x: 1.0,
                            y: 2.0,
                            z: 3.0,
                        },
                        Velocity {
                            dx: 0.1,
                            dy: 0.2,
                            dz: 0.3,
                        },
                    ));
                }
                black_box(world);
            },
            BatchSize::LargeInput,
        );
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter_batched(
            BevyWorld::new,
            |mut world| {
                for _ in 0..N {
                    world.spawn((
                        BevyPosition {
                            x: 1.0,
                            y: 2.0,
                            z: 3.0,
                        },
                        BevyVelocity {
                            dx: 0.1,
                            dy: 0.2,
                            dz: 0.3,
                        },
                    ));
                }
                black_box(world);
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

fn bench_dense_query_iteration(c: &mut Criterion) {
    let mut mid_world = MidWorld::new();
    for _ in 0..N {
        let e = mid_world.spawn();
        mid_world.insert_bundle(
            e,
            (
                Position {
                    x: 1.0,
                    y: 2.0,
                    z: 3.0,
                },
                Velocity {
                    dx: 0.1,
                    dy: 0.2,
                    dz: 0.3,
                },
            ),
        );
    }

    let mut bevy_world = BevyWorld::new();
    bevy_world.spawn_batch((0..N).map(|_| {
        (
            BevyPosition {
                x: 1.0,
                y: 2.0,
                z: 3.0,
            },
            BevyVelocity {
                dx: 0.1,
                dy: 0.2,
                dz: 0.3,
            },
        )
    }));
    let mut bevy_query = bevy_world.query::<(&BevyPosition, &BevyVelocity)>();

    let mut g = c.benchmark_group("dense_query_iteration");

    g.bench_function("mid-ecs", |b| {
        b.iter(|| {
            let mut sum = 0.0f32;
            for (_, pos, vel) in mid_world.query2_static::<Position, Velocity>() {
                sum += pos.x + vel.dx;
            }
            black_box(sum);
        });
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter(|| {
            let mut sum = 0.0f32;
            for (pos, vel) in bevy_query.iter(&bevy_world) {
                sum += pos.x + vel.dx;
            }
            black_box(sum);
        });
    });

    g.finish();
}

/// `With`/`Without` archetype filters (`crates/mid-ecs/src/filter.rs`,
/// `docs/mid-ecs.md` "Query filters"), against bevy's
/// `Query<(&A, &B), (With<M>, Without<F>)>`.
///
/// Three populations, so *both* filter leaves do real work rather than
/// one being a no-op: 5,000 entities with `(Position, Velocity,
/// Marker)`, 2,500 with `(Position, Velocity)` (excluded by
/// `With<Marker>`), and 2,500 with `(Position, Velocity, Marker,
/// Frozen)` (excluded by `Without<Frozen>` even though `With<Marker>`
/// alone would keep them). The query visits exactly the first 5,000.
///
/// Uses `query2_static_ref_filtered`, the entity-free `(&A, &B)` shape,
/// because that is the item bevy's `Query<(&A, &B), _>` actually
/// yields -- the fair pairing (see `World::query2_static_ref`'s doc
/// comment). NOT directly comparable to `dense_query_iteration`'s
/// numbers: that group iterates all 10,000 rows through the
/// entity-carrying `query2_static`; this one visits 5,000 through the
/// entity-free variant.
///
/// What this group is *for*: the sandbox measured filtered iteration at
/// the same instruction count per row as unfiltered (~43 Ir/row either
/// way, callgrind), because the filter is spent building the matched
/// archetype list and the iterator never sees it. Real CI should show
/// this group's mid-ecs/bevy ratio landing at the same ratio
/// `dense_query_iteration` shows on each platform (~4x on x86_64, ~1.05-
/// 1.1x on macOS and aarch64 at build #30). A materially different
/// ratio would mean the filter is costing something the instruction
/// count didn't predict.
///
/// Setup sanity-checks both engines' row count outside the timed
/// closure, so a filter that silently matched the wrong set can't
/// produce a plausible-looking number.
fn bench_filtered_query_iteration(c: &mut Criterion) {
    const MARKED: usize = N / 2;
    const PLAIN: usize = N / 4;
    const FROZEN: usize = N / 4;

    let mut mid_world = MidWorld::new();
    let pos = Position {
        x: 1.0,
        y: 2.0,
        z: 3.0,
    };
    let vel = Velocity {
        dx: 0.1,
        dy: 0.2,
        dz: 0.3,
    };
    for _ in 0..MARKED {
        mid_world.spawn_bundle((pos, vel, Marker));
    }
    for _ in 0..PLAIN {
        mid_world.spawn_bundle((pos, vel));
    }
    for _ in 0..FROZEN {
        mid_world.spawn_bundle((pos, vel, Marker, Frozen));
    }

    let mut bevy_world = BevyWorld::new();
    let bpos = BevyPosition {
        x: 1.0,
        y: 2.0,
        z: 3.0,
    };
    let bvel = BevyVelocity {
        dx: 0.1,
        dy: 0.2,
        dz: 0.3,
    };
    bevy_world.spawn_batch((0..MARKED).map(|_| (bpos, bvel, BevyMarker)));
    bevy_world.spawn_batch((0..PLAIN).map(|_| (bpos, bvel)));
    bevy_world.spawn_batch((0..FROZEN).map(|_| (bpos, bvel, BevyMarker, BevyFrozen)));
    let mut bevy_query = bevy_world
        .query_filtered::<(&BevyPosition, &BevyVelocity), (BevyWith<BevyMarker>, BevyWithout<BevyFrozen>)>();

    assert_eq!(
        mid_world
            .query2_static_ref_filtered::<Position, Velocity, (MidWith<Marker>, MidWithout<Frozen>)>()
            .count(),
        MARKED
    );
    assert_eq!(bevy_query.iter(&bevy_world).count(), MARKED);

    let mut g = c.benchmark_group("filtered_query_iteration");

    g.bench_function("mid-ecs", |b| {
        b.iter(|| {
            let mut sum = 0.0f32;
            for (pos, vel) in mid_world
                .query2_static_ref_filtered::<Position, Velocity, (MidWith<Marker>, MidWithout<Frozen>)>()
            {
                sum += pos.x + vel.dx;
            }
            black_box(sum);
        });
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter(|| {
            let mut sum = 0.0f32;
            for (pos, vel) in bevy_query.iter(&bevy_world) {
                sum += pos.x + vel.dx;
            }
            black_box(sum);
        });
    });

    g.finish();
}

/// Bulk mutable queries (`World::query_static_mut`,
/// `World::query2_static_mut_ref`, `Mut<T>`; `docs/mid-ecs.md`, "Mutable
/// queries"), against bevy's `Query<(Entity, &mut A)>` and
/// `Query<(Entity, &mut A, &B)>`. Two groups:
/// `mutable_query_single_component` (one write per row) and
/// `mutable_query_iteration` (`pos.x += vel.dx`, the
/// `(&mut Position, &Velocity)` shape most per-frame updates are).
///
/// Both sides do the same work per row: write through a change-tracked
/// wrapper (mid-ecs's `Mut` stamps the row's `changed` tick on every
/// mutable dereference; bevy's `Mut` does the same), in a plain `for`
/// loop.
///
/// `Entity` is in bevy's query on purpose. mid-ecs's mutable queries
/// always yield the entity (there is no entity-free mutable form), so
/// bevy's tuple carries it too and both sides load the same item shape.
/// This differs from `filtered_query_iteration`, which pairs mid-ecs's
/// entity-free `query2_static_ref_filtered` with bevy's entity-free
/// query because that form exists for shared access.
///
/// Setup runs one write pass on each engine and checks the resulting sum,
/// outside the timed closure, so a query that silently wrote nothing (or
/// to the wrong rows) cannot produce a plausible-looking number.
fn bench_mutable_query_single_component(c: &mut Criterion) {
    let mut mid_world = MidWorld::new();
    for _ in 0..N {
        let e = mid_world.spawn();
        mid_world.insert_static(
            e,
            Position {
                x: 1.0,
                y: 2.0,
                z: 3.0,
            },
        );
    }

    let mut bevy_world = BevyWorld::new();
    bevy_world.spawn_batch((0..N).map(|_| BevyPosition {
        x: 1.0,
        y: 2.0,
        z: 3.0,
    }));
    let mut bevy_query = bevy_world.query::<(BevyEntity, &mut BevyPosition)>();

    for (_, mut pos) in mid_world.query_static_mut::<Position>() {
        pos.x += 1.0;
    }
    for (_, mut pos) in bevy_query.iter_mut(&mut bevy_world) {
        pos.x += 1.0;
    }
    let expected = 2.0 * N as f32;
    let mid_sum: f32 = mid_world.query_static::<Position>().map(|(_, p)| p.x).sum();
    let mut bevy_read = bevy_world.query::<&BevyPosition>();
    let bevy_sum: f32 = bevy_read.iter(&bevy_world).map(|p| p.x).sum();
    assert!((mid_sum - expected).abs() < 1.0, "mid-ecs wrote {mid_sum}");
    assert!(
        (bevy_sum - expected).abs() < 1.0,
        "bevy_ecs wrote {bevy_sum}"
    );

    let mut g = c.benchmark_group("mutable_query_single_component");

    g.bench_function("mid-ecs", |b| {
        b.iter(|| {
            for (_, mut pos) in mid_world.query_static_mut::<Position>() {
                pos.x += 1.0;
            }
        });
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter(|| {
            for (_, mut pos) in bevy_query.iter_mut(&mut bevy_world) {
                pos.x += 1.0;
            }
        });
    });

    g.finish();
}

/// See `bench_mutable_query_single_component` above for the shared design.
/// This is the `(&mut Position, &Velocity)` shape: `Position` written and
/// change-tracked, `Velocity` read-only and untouched.
fn bench_mutable_query_iteration(c: &mut Criterion) {
    let mut mid_world = MidWorld::new();
    for _ in 0..N {
        let e = mid_world.spawn();
        mid_world.insert_bundle(
            e,
            (
                Position {
                    x: 1.0,
                    y: 2.0,
                    z: 3.0,
                },
                Velocity {
                    dx: 0.1,
                    dy: 0.2,
                    dz: 0.3,
                },
            ),
        );
    }

    let mut bevy_world = BevyWorld::new();
    bevy_world.spawn_batch((0..N).map(|_| {
        (
            BevyPosition {
                x: 1.0,
                y: 2.0,
                z: 3.0,
            },
            BevyVelocity {
                dx: 0.1,
                dy: 0.2,
                dz: 0.3,
            },
        )
    }));
    let mut bevy_query = bevy_world.query::<(BevyEntity, &mut BevyPosition, &BevyVelocity)>();

    for (_, mut pos, vel) in mid_world.query2_static_mut_ref::<Position, Velocity>() {
        pos.x += vel.dx;
    }
    for (_, mut pos, vel) in bevy_query.iter_mut(&mut bevy_world) {
        pos.x += vel.dx;
    }
    let expected = 1.1 * N as f32;
    let mid_sum: f32 = mid_world.query_static::<Position>().map(|(_, p)| p.x).sum();
    let mut bevy_read = bevy_world.query::<&BevyPosition>();
    let bevy_sum: f32 = bevy_read.iter(&bevy_world).map(|p| p.x).sum();
    assert!((mid_sum - expected).abs() < 1.0, "mid-ecs wrote {mid_sum}");
    assert!(
        (bevy_sum - expected).abs() < 1.0,
        "bevy_ecs wrote {bevy_sum}"
    );

    let mut g = c.benchmark_group("mutable_query_iteration");

    g.bench_function("mid-ecs", |b| {
        b.iter(|| {
            for (_, mut pos, vel) in mid_world.query2_static_mut_ref::<Position, Velocity>() {
                pos.x += vel.dx;
            }
        });
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter(|| {
            for (_, mut pos, vel) in bevy_query.iter_mut(&mut bevy_world) {
                pos.x += vel.dx;
            }
        });
    });

    g.finish();
}

fn bench_query_static_single_component(c: &mut Criterion) {
    let mut mid_world = MidWorld::new();
    for _ in 0..N {
        let e = mid_world.spawn();
        mid_world.insert_bundle(
            e,
            (
                Position {
                    x: 1.0,
                    y: 2.0,
                    z: 3.0,
                },
                Velocity {
                    dx: 0.1,
                    dy: 0.2,
                    dz: 0.3,
                },
            ),
        );
    }

    let mut bevy_world = BevyWorld::new();
    bevy_world.spawn_batch((0..N).map(|_| {
        (
            BevyPosition {
                x: 1.0,
                y: 2.0,
                z: 3.0,
            },
            BevyVelocity {
                dx: 0.1,
                dy: 0.2,
                dz: 0.3,
            },
        )
    }));
    let mut bevy_query = bevy_world.query::<&BevyPosition>();

    let mut g = c.benchmark_group("query_static_single_component");

    g.bench_function("mid-ecs", |b| {
        b.iter(|| {
            let mut sum = 0.0f32;
            for (_, pos) in mid_world.query_static::<Position>() {
                sum += pos.x;
            }
            black_box(sum);
        });
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter(|| {
            let mut sum = 0.0f32;
            for pos in bevy_query.iter(&bevy_world) {
                sum += pos.x;
            }
            black_box(sum);
        });
    });

    g.finish();
}

fn bench_raw_slice_ceiling(c: &mut Criterion) {
    // No `World`, no `Entity`, no archetype/table lookup at all on
    // either side -- see this file's own header doc comment for why
    // this group exists. Same two arrays feed both "engines" below;
    // there's nothing engine-specific left to differ on.
    let positions: Vec<Position> = (0..N)
        .map(|_| Position {
            x: 1.0,
            y: 2.0,
            z: 3.0,
        })
        .collect();
    let velocities: Vec<Velocity> = (0..N)
        .map(|_| Velocity {
            dx: 0.1,
            dy: 0.2,
            dz: 0.3,
        })
        .collect();

    let mut g = c.benchmark_group("raw_slice_ceiling");

    g.bench_function("mid-ecs", |b| {
        b.iter(|| {
            let mut sum = 0.0f32;
            let len = positions.len();
            for i in 0..len {
                sum += positions[i].x + velocities[i].dx;
            }
            black_box(sum);
        });
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter(|| {
            let mut sum = 0.0f32;
            for (pos, vel) in positions.iter().zip(velocities.iter()) {
                sum += pos.x + vel.dx;
            }
            black_box(sum);
        });
    });

    g.finish();
}

fn bench_structural_churn(c: &mut Criterion) {
    let mut g = c.benchmark_group("structural_churn_insert_remove");

    g.bench_function("mid-ecs", |b| {
        b.iter_batched(
            || {
                let mut world = MidWorld::new();
                let entities: Vec<_> = (0..N)
                    .map(|_| {
                        let e = world.spawn();
                        world.insert_static(
                            e,
                            Position {
                                x: 0.0,
                                y: 0.0,
                                z: 0.0,
                            },
                        );
                        e
                    })
                    .collect();
                (world, entities)
            },
            |(mut world, entities)| {
                for e in &entities {
                    world.insert_static(*e, Marker);
                    world.remove_static::<Marker>(*e);
                }
                black_box(world);
            },
            BatchSize::LargeInput,
        );
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter_batched(
            || {
                let mut world = BevyWorld::new();
                let entities: Vec<_> = (0..N)
                    .map(|_| {
                        world
                            .spawn(BevyPosition {
                                x: 0.0,
                                y: 0.0,
                                z: 0.0,
                            })
                            .id()
                    })
                    .collect();
                (world, entities)
            },
            |(mut world, entities)| {
                for e in &entities {
                    world.entity_mut(*e).insert(BevyMarker);
                    world.entity_mut(*e).remove::<BevyMarker>();
                }
                black_box(world);
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

// ── Single-op comparisons ───────────────────────────────────────────────
// Everything above this line predates this pass: 5 broad workload
// buckets. These 6 below break specific operations out individually,
// one-to-one, the same granularity crates/mid-math/benches/vs_glam.rs
// already uses (one bench_function pair per concrete operation, not
// one pair per broad workload). Every loop here is wrapped in a
// #[inline(never)] free function, matching bevy_ecs's own convention
// confirmed by direct source read (benches/benches/bevy_ecs/iteration/
// in Mid-D-Man/bevy -- iter_simple.rs, iter_frag.rs,
// iter_simple_foreach.rs, iter_simple_contiguous.rs all wrap their loop
// in a #[inline(never)] fn run(&mut self), no exceptions found among
// the ones checked). Adopted unconditionally here, not because it's
// been confirmed to matter for mid-ecs (crates/mid-ecs/benches/
// archetype_core.rs's own real_query1/2_inline_never_wrapper arms are
// the actual test of that, still awaiting a real CI result) -- using
// bevy's own practice can only make this comparison fairer, never
// less fair, regardless of how that question resolves.

#[inline(never)]
fn mid_spawn_single(n: usize) -> MidWorld {
    let mut world = MidWorld::new();
    for _ in 0..n {
        let e = world.spawn();
        world.insert_static(
            e,
            Position { x: 1.0, y: 2.0, z: 3.0 },
        );
    }
    world
}

#[inline(never)]
fn bevy_spawn_single(n: usize) -> BevyWorld {
    let mut world = BevyWorld::new();
    for _ in 0..n {
        world.spawn(BevyPosition { x: 1.0, y: 2.0, z: 3.0 });
    }
    world
}

fn bench_spawn_single_component(c: &mut Criterion) {
    // Isolates spawn+single-insert from spawn+bundle-insert
    // (`spawn_n_entities_two_components` above): one component, not
    // two, so `insert_bundle`'s own Bundle-trait machinery never
    // enters the picture on the mid-ecs side. Same non-apples-to-
    // apples caveat as that group applies here too -- bevy's
    // `World::spawn(single_component)` is one step; mid-ecs's closest
    // equivalent is still `spawn()` then `insert_static()`, two steps.
    let mut g = c.benchmark_group("spawn_single_component");

    g.bench_function("mid-ecs", |b| {
        b.iter(|| black_box(mid_spawn_single(N)));
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter(|| black_box(bevy_spawn_single(N)));
    });

    g.finish();
}

#[inline(never)]
fn mid_insert_single(world: &mut MidWorld, entities: &[mid_ecs::world::Entity]) {
    for &e in entities {
        world.insert_static(e, Position { x: 1.0, y: 2.0, z: 3.0 });
    }
}

#[inline(never)]
fn bevy_insert_single(world: &mut BevyWorld, entities: &[bevy_ecs::prelude::Entity]) {
    for &e in entities {
        world.entity_mut(e).insert(BevyPosition { x: 1.0, y: 2.0, z: 3.0 });
    }
}

fn bench_insert_single_component(c: &mut Criterion) {
    // Single-component insert onto an already-spawned, otherwise-empty
    // entity -- the structural-migration cost alone, no spawn cost
    // mixed in, no bundle machinery on either side (bevy's own
    // `insert` takes `T: Bundle`, but a lone component satisfies that
    // via its blanket impl -- this is still the single-component path,
    // same as mid-ecs's `insert_static`).
    let mut g = c.benchmark_group("insert_single_component");

    g.bench_function("mid-ecs", |b| {
        b.iter_batched(
            || {
                let mut world = MidWorld::new();
                let entities: Vec<_> = (0..N).map(|_| world.spawn()).collect();
                (world, entities)
            },
            |(mut world, entities)| {
                mid_insert_single(&mut world, &entities);
                black_box(world);
            },
            BatchSize::LargeInput,
        );
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter_batched(
            || {
                let mut world = BevyWorld::new();
                let entities: Vec<_> = (0..N).map(|_| world.spawn_empty().id()).collect();
                (world, entities)
            },
            |(mut world, entities)| {
                bevy_insert_single(&mut world, &entities);
                black_box(world);
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

#[inline(never)]
fn mid_remove_single(world: &mut MidWorld, entities: &[mid_ecs::world::Entity]) {
    for &e in entities {
        world.remove_static::<Position>(e);
    }
}

#[inline(never)]
fn bevy_remove_single(world: &mut BevyWorld, entities: &[bevy_ecs::prelude::Entity]) {
    for &e in entities {
        world.entity_mut(e).remove::<BevyPosition>();
    }
}

fn bench_remove_single_component(c: &mut Criterion) {
    // Mirror of insert_single_component: each entity starts with
    // exactly one component and loses it, the single-component
    // structural migration back toward empty.
    let mut g = c.benchmark_group("remove_single_component");

    g.bench_function("mid-ecs", |b| {
        b.iter_batched(
            || {
                let mut world = MidWorld::new();
                let entities: Vec<_> = (0..N)
                    .map(|_| {
                        let e = world.spawn();
                        world.insert_static(e, Position { x: 1.0, y: 2.0, z: 3.0 });
                        e
                    })
                    .collect();
                (world, entities)
            },
            |(mut world, entities)| {
                mid_remove_single(&mut world, &entities);
                black_box(world);
            },
            BatchSize::LargeInput,
        );
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter_batched(
            || {
                let mut world = BevyWorld::new();
                let entities: Vec<_> = (0..N)
                    .map(|_| world.spawn(BevyPosition { x: 1.0, y: 2.0, z: 3.0 }).id())
                    .collect();
                (world, entities)
            },
            |(mut world, entities)| {
                bevy_remove_single(&mut world, &entities);
                black_box(world);
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

#[inline(never)]
fn mid_get_random_access(world: &MidWorld, entities: &[mid_ecs::world::Entity]) -> f32 {
    let mut sum = 0.0f32;
    for &e in entities {
        if let Some(pos) = world.get_static::<Position>(e) {
            sum += pos.x;
        }
    }
    sum
}

#[inline(never)]
fn bevy_get_random_access(world: &BevyWorld, entities: &[bevy_ecs::prelude::Entity]) -> f32 {
    let mut sum = 0.0f32;
    for &e in entities {
        if let Some(pos) = world.get::<BevyPosition>(e) {
            sum += pos.x;
        }
    }
    sum
}

fn bench_get_component_random_access(c: &mut Criterion) {
    // Deliberately different code path from every iteration group
    // above: N separate entity -> archetype -> column lookups by id,
    // not one contiguous archetype scan. Isolates per-lookup overhead
    // (mid-ecs's entity/archetype-location table vs bevy_ecs's own)
    // from anything about dense iteration specifically.
    let mut mid_world = MidWorld::new();
    let mid_entities: Vec<_> = (0..N)
        .map(|_| {
            let e = mid_world.spawn();
            mid_world.insert_bundle(
                e,
                (
                    Position { x: 1.0, y: 2.0, z: 3.0 },
                    Velocity { dx: 0.1, dy: 0.2, dz: 0.3 },
                ),
            );
            e
        })
        .collect();

    let mut bevy_world = BevyWorld::new();
    let bevy_entities: Vec<_> = (0..N)
        .map(|_| {
            bevy_world
                .spawn((
                    BevyPosition { x: 1.0, y: 2.0, z: 3.0 },
                    BevyVelocity { dx: 0.1, dy: 0.2, dz: 0.3 },
                ))
                .id()
        })
        .collect();

    let mut g = c.benchmark_group("get_component_random_access");

    g.bench_function("mid-ecs", |b| {
        b.iter(|| black_box(mid_get_random_access(&mid_world, &mid_entities)));
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter(|| black_box(bevy_get_random_access(&bevy_world, &bevy_entities)));
    });

    g.finish();
}

#[inline(never)]
fn mid_insert_bundle_existing(world: &mut MidWorld, entities: &[mid_ecs::world::Entity]) {
    for &e in entities {
        world.insert_bundle(
            e,
            (
                Position { x: 1.0, y: 2.0, z: 3.0 },
                Velocity { dx: 0.1, dy: 0.2, dz: 0.3 },
            ),
        );
    }
}

#[inline(never)]
fn bevy_insert_bundle_existing(world: &mut BevyWorld, entities: &[bevy_ecs::prelude::Entity]) {
    for &e in entities {
        world.entity_mut(e).insert((
            BevyPosition { x: 1.0, y: 2.0, z: 3.0 },
            BevyVelocity { dx: 0.1, dy: 0.2, dz: 0.3 },
        ));
    }
}

fn bench_insert_bundle_on_existing_entity(c: &mut Criterion) {
    // Multi-op counterpart to insert_single_component: a 2-component
    // bundle insert, but onto an entity that already carries an
    // unrelated component (Marker), not a bare freshly-spawned one.
    // Genuinely different from `spawn_n_entities_two_components`
    // above, which inserts the bundle immediately after spawning an
    // empty entity -- this measures the migration cost when there's
    // already real data on the entity to carry across archetypes.
    let mut g = c.benchmark_group("insert_bundle_on_existing_entity");

    g.bench_function("mid-ecs", |b| {
        b.iter_batched(
            || {
                let mut world = MidWorld::new();
                let entities: Vec<_> = (0..N)
                    .map(|_| {
                        let e = world.spawn();
                        world.insert_static(e, Marker);
                        e
                    })
                    .collect();
                (world, entities)
            },
            |(mut world, entities)| {
                mid_insert_bundle_existing(&mut world, &entities);
                black_box(world);
            },
            BatchSize::LargeInput,
        );
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter_batched(
            || {
                let mut world = BevyWorld::new();
                let entities: Vec<_> = (0..N).map(|_| world.spawn(BevyMarker).id()).collect();
                (world, entities)
            },
            |(mut world, entities)| {
                bevy_insert_bundle_existing(&mut world, &entities);
                black_box(world);
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

#[inline(never)]
fn mid_remove_bundle(world: &mut MidWorld, entities: &[mid_ecs::world::Entity]) {
    for &e in entities {
        world.remove_bundle::<(Position, Velocity)>(e);
    }
}

#[inline(never)]
fn bevy_remove_bundle(world: &mut BevyWorld, entities: &[bevy_ecs::prelude::Entity]) {
    for &e in entities {
        world.entity_mut(e).remove::<(BevyPosition, BevyVelocity)>();
    }
}

fn bench_remove_bundle(c: &mut Criterion) {
    // Mirror of insert_bundle_on_existing_entity: each entity starts
    // with [Marker, Position, Velocity] and loses the 2-component
    // bundle, landing back on [Marker] -- not the empty archetype,
    // so this is a genuine migration between two non-empty archetypes
    // on both sides, not a return to a degenerate base case.
    let mut g = c.benchmark_group("remove_bundle_two_components");

    g.bench_function("mid-ecs", |b| {
        b.iter_batched(
            || {
                let mut world = MidWorld::new();
                let entities: Vec<_> = (0..N)
                    .map(|_| {
                        let e = world.spawn();
                        world.insert_static(e, Marker);
                        world.insert_bundle(
                            e,
                            (
                                Position { x: 1.0, y: 2.0, z: 3.0 },
                                Velocity { dx: 0.1, dy: 0.2, dz: 0.3 },
                            ),
                        );
                        e
                    })
                    .collect();
                (world, entities)
            },
            |(mut world, entities)| {
                mid_remove_bundle(&mut world, &entities);
                black_box(world);
            },
            BatchSize::LargeInput,
        );
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter_batched(
            || {
                let mut world = BevyWorld::new();
                let entities: Vec<_> = (0..N)
                    .map(|_| {
                        world
                            .spawn((
                                BevyMarker,
                                BevyPosition { x: 1.0, y: 2.0, z: 3.0 },
                                BevyVelocity { dx: 0.1, dy: 0.2, dz: 0.3 },
                            ))
                            .id()
                    })
                    .collect();
                (world, entities)
            },
            |(mut world, entities)| {
                bevy_remove_bundle(&mut world, &entities);
                black_box(world);
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

// ── hierarchy groups ────────────────────────────────────────────────────
//
// Three groups over one tree shape: `HIER_PARENTS` parents with
// `HIER_CHILDREN` children each, `N` children in all, every child carrying
// one `Position`. The parents carry nothing else. The shape is many small
// families, which is what a scene graph looks like; one parent with `N`
// children is the other extreme and is not measured here.
//
// - `hierarchy_spawn_children`: spawn every child with its parent set.
// - `hierarchy_iterate_children`: parent to children, reading each child's
//   `Position`.
// - `hierarchy_despawn_parents`: despawn each parent, which despawns its
//   children too on all three engines (checked once before each group).
//
// mid-ecs and bevy_ecs both keep a `Children` list on the parent, kept in
// step by hooks, and take the child as `spawn(Position, ChildOf(parent))`.
// mid-ecs's hooks are off until `enable_hierarchy`, which the setup calls.

const HIER_PARENTS: usize = 100;
const HIER_CHILDREN: usize = N / HIER_PARENTS;

#[inline(never)]
fn mid_hier_spawn_children(world: &mut MidWorld, parents: &[mid_ecs::world::Entity]) {
    for &p in parents {
        for _ in 0..HIER_CHILDREN {
            world.spawn_bundle((Position { x: 1.0, y: 2.0, z: 3.0 }, MidChildOf(p)));
        }
    }
}

#[inline(never)]
fn bevy_hier_spawn_children(world: &mut BevyWorld, parents: &[BevyEntity]) {
    for &p in parents {
        for _ in 0..HIER_CHILDREN {
            world.spawn((BevyPosition { x: 1.0, y: 2.0, z: 3.0 }, BevyChildOf(p)));
        }
    }
}

/// A world with the hierarchy enabled and the parents spawned, no children.
fn mid_hier_world() -> (MidWorld, Vec<mid_ecs::world::Entity>) {
    let mut world = MidWorld::new();
    world.enable_hierarchy();
    let parents = (0..HIER_PARENTS).map(|_| world.spawn()).collect();
    (world, parents)
}

fn bevy_hier_world() -> (BevyWorld, Vec<BevyEntity>) {
    let mut world = BevyWorld::new();
    let parents = (0..HIER_PARENTS).map(|_| world.spawn_empty().id()).collect();
    (world, parents)
}

fn mid_hier_tree() -> (MidWorld, Vec<mid_ecs::world::Entity>) {
    let (mut world, parents) = mid_hier_world();
    mid_hier_spawn_children(&mut world, &parents);
    (world, parents)
}

fn bevy_hier_tree() -> (BevyWorld, Vec<BevyEntity>) {
    let (mut world, parents) = bevy_hier_world();
    bevy_hier_spawn_children(&mut world, &parents);
    (world, parents)
}

fn bench_hierarchy_spawn_children(c: &mut Criterion) {
    let mut g = c.benchmark_group("hierarchy_spawn_children");

    g.bench_function("mid-ecs", |b| {
        b.iter_batched(
            mid_hier_world,
            |(mut world, parents)| {
                mid_hier_spawn_children(&mut world, &parents);
                black_box((world, parents))
            },
            BatchSize::LargeInput,
        );
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter_batched(
            bevy_hier_world,
            |(mut world, parents)| {
                bevy_hier_spawn_children(&mut world, &parents);
                black_box((world, parents))
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

#[inline(never)]
fn mid_hier_sum(world: &MidWorld, parents: &[mid_ecs::world::Entity]) -> f32 {
    let mut sum = 0.0f32;
    for &p in parents {
        for &c in world.children(p) {
            if let Some(pos) = world.get_static::<Position>(c) {
                sum += pos.x;
            }
        }
    }
    sum
}

#[inline(never)]
fn bevy_hier_sum(world: &BevyWorld, parents: &[BevyEntity]) -> f32 {
    let mut sum = 0.0f32;
    for &p in parents {
        if let Some(children) = world.get::<BevyChildren>(p) {
            for &c in children.iter() {
                if let Some(pos) = world.get::<BevyPosition>(c) {
                    sum += pos.x;
                }
            }
        }
    }
    sum
}

fn bench_hierarchy_iterate_children(c: &mut Criterion) {
    // Read-only, so one world is built outside the loop and reused.
    let mut g = c.benchmark_group("hierarchy_iterate_children");
    let expected = N as f32;

    let (mid_world, mid_parents) = mid_hier_tree();
    assert_eq!(mid_hier_sum(&mid_world, &mid_parents), expected);
    g.bench_function("mid-ecs", |b| {
        b.iter(|| black_box(mid_hier_sum(&mid_world, &mid_parents)));
    });

    let (bevy_world, bevy_parents) = bevy_hier_tree();
    assert_eq!(bevy_hier_sum(&bevy_world, &bevy_parents), expected);
    g.bench_function("bevy_ecs", |b| {
        b.iter(|| black_box(bevy_hier_sum(&bevy_world, &bevy_parents)));
    });

    g.finish();
}

#[inline(never)]
fn mid_hier_despawn(world: &mut MidWorld, parents: &[mid_ecs::world::Entity]) {
    for &p in parents {
        world.despawn(p);
    }
}

#[inline(never)]
fn bevy_hier_despawn(world: &mut BevyWorld, parents: &[BevyEntity]) {
    for &p in parents {
        world.despawn(p);
    }
}

fn bench_hierarchy_despawn_parents(c: &mut Criterion) {
    let mut g = c.benchmark_group("hierarchy_despawn_parents");

    // Once, outside the timing: a despawned parent takes its children along.
    {
        let (mut world, parents) = mid_hier_tree();
        let child = world.children(parents[0])[0];
        mid_hier_despawn(&mut world, &parents);
        assert!(!world.is_alive(child));
    }
    {
        let (mut world, parents) = bevy_hier_tree();
        let child = world.get::<BevyChildren>(parents[0]).unwrap()[0];
        bevy_hier_despawn(&mut world, &parents);
        assert!(world.get_entity(child).is_err());
    }

    g.bench_function("mid-ecs", |b| {
        b.iter_batched(
            mid_hier_tree,
            |(mut world, parents)| {
                mid_hier_despawn(&mut world, &parents);
                black_box((world, parents))
            },
            BatchSize::LargeInput,
        );
    });

    g.bench_function("bevy_ecs", |b| {
        b.iter_batched(
            bevy_hier_tree,
            |(mut world, parents)| {
                bevy_hier_despawn(&mut world, &parents);
                black_box((world, parents))
            },
            BatchSize::LargeInput,
        );
    });

    g.finish();
}

criterion_group!(
    benches,
    bench_spawn,
    bench_spawn_bundle_direct,
    bench_spawn_single_component,
    bench_query_static_single_component,
    bench_dense_query_iteration,
    bench_filtered_query_iteration,
    bench_mutable_query_single_component,
    bench_mutable_query_iteration,
    bench_raw_slice_ceiling,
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
