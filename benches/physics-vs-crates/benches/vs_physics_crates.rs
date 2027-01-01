// benches/physics-vs-crates/benches/vs_physics_crates.rs
//! Criterion benchmark suite comparing Mid Engine's M0/M1 physics stack against
//! multiple published Rust crates on identical deterministic scenes:
//!
//! - `broadphase_dynamic_overlap/{mid_geom_bvh,parry3d_bvh,rstar_rtree}/{256,1024}`
//! - `rigid_body_step_stack/{mid_physics_tgs,mid_physics_pgs,rapier3d}/60`
//! - `rigid_body_step_shower/{mid_physics_tgs,mid_physics_pgs,rapier3d}/{64,256}`
//! - `narrowphase_manifold/{sphere_sphere,sphere_obb,obb_obb}/256`
//! - `joints_step/{mid_physics_chain,mid_physics_mixed,rapier3d_chain}/60`
//! - `ccd_bullet_sweep/{mid_physics_ccd,rapier3d_ccd}/60`
//! - `character_controller/{mid_physics,rapier3d}/60`
//!
//! IDs follow `group/variant/param` so `scripts/bench_physics_vs_crates.py`
//! parses and prints ratio tables cleanly.
//!
//! Run: `cargo bench -p physics-vs-crates --bench vs_physics_crates`

use criterion::{black_box, criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion};
use mid_geom::{DynamicBvh, AABB};
use mid_math::{Quat, Vec3};
use mid_physics::{
    generate_manifold, Collider, Joint, KinematicCharacterController, PgsSolver, PhysicsWorld,
    RigidBody, TgsSoftSolver,
};
use parry3d::bounding_volume::Aabb as ParryAabb;
use parry3d::math::Vector as ParryVec;
use parry3d::partitioning::{Bvh as ParryBvh, BvhBuildStrategy};
use rapier3d::control::{CharacterAutostep, CharacterLength, KinematicCharacterController as RapierCharacter};
use rapier3d::prelude::*;
use rstar::{RTree, RTreeObject, AABB as RStarAabb};

const FIXED_DT: f32 = 1.0 / 60.0;

/// Simple deterministic xorshift32 PRNG so every competitor sees the exact same inputs.
#[derive(Clone, Copy)]
struct Rng(u32);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    fn f32(&mut self) -> f32 {
        (self.next_u32() as f32) / (u32::MAX as f32)
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }
}

#[derive(Clone, Copy)]
struct BoxSpec {
    center: [f32; 3],
    half: [f32; 3],
}

fn gen_boxes(count: usize, seed: u32) -> Vec<BoxSpec> {
    let mut rng = Rng(seed);
    let mut out = Vec::with_capacity(count);
    let span = 25.0f32;
    for _ in 0..count {
        out.push(BoxSpec {
            center: [
                rng.range(-span, span),
                rng.range(0.0, span * 0.6),
                rng.range(-span, span),
            ],
            half: [
                rng.range(0.25, 0.9),
                rng.range(0.25, 0.9),
                rng.range(0.25, 0.9),
            ],
        });
    }
    out
}

#[derive(Clone, Copy)]
struct RStarItem {
    id: u32,
    env: RStarAabb<[f32; 3]>,
}

impl RTreeObject for RStarItem {
    type Envelope = RStarAabb<[f32; 3]>;

    fn envelope(&self) -> Self::Envelope {
        self.env
    }
}

// ── 1. Broadphase overlap queries ────────────────────────────────────────────

fn bench_broadphase(c: &mut Criterion) {
    let mut group = c.benchmark_group("broadphase_dynamic_overlap");

    for &n in &[256usize, 1024usize] {
        let specs = gen_boxes(n, 0xC0FFEEu32 ^ (n as u32));

        // mid-geom::DynamicBvh
        let mut mid_bvh = DynamicBvh::new();
        let mut proxies = Vec::with_capacity(n);
        for (i, s) in specs.iter().enumerate() {
            let aabb = AABB::from_center_half_extents(
                Vec3::new(s.center[0], s.center[1], s.center[2]),
                Vec3::new(s.half[0], s.half[1], s.half[2]),
            );
            proxies.push(mid_bvh.insert(aabb, i as u32));
        }
        let mut stack = Vec::with_capacity(64);
        let mut pairs = Vec::with_capacity(n * 2);

        group.bench_with_input(BenchmarkId::new("mid_geom_bvh", n), &n, |b, _| {
            b.iter(|| {
                mid_bvh.compute_overlap_pairs(&proxies, &mut stack, &mut pairs);
                black_box(pairs.len())
            });
        });

        // parry3d::partitioning::Bvh
        let parry_aabbs: Vec<ParryAabb> = specs
            .iter()
            .map(|s| {
                ParryAabb::new(
                    ParryVec::new(
                        s.center[0] - s.half[0],
                        s.center[1] - s.half[1],
                        s.center[2] - s.half[2],
                    ),
                    ParryVec::new(
                        s.center[0] + s.half[0],
                        s.center[1] + s.half[1],
                        s.center[2] + s.half[2],
                    ),
                )
            })
            .collect();
        let parry_bvh = ParryBvh::from_leaves(BvhBuildStrategy::Binned, &parry_aabbs);

        group.bench_with_input(BenchmarkId::new("parry3d_bvh", n), &n, |b, _| {
            let mut out = Vec::with_capacity(n * 2);
            b.iter(|| {
                out.clear();
                for (i, q) in parry_aabbs.iter().enumerate() {
                    let a_id = i as u32;
                    for j in parry_bvh.intersect_aabb(q) {
                        if a_id < j {
                            out.push((a_id, j));
                        }
                    }
                }
                black_box(out.len())
            });
        });

        // rstar::RTree
        let rstar_items: Vec<RStarItem> = specs
            .iter()
            .enumerate()
            .map(|(i, s)| RStarItem {
                id: i as u32,
                env: RStarAabb::from_corners(
                    [
                        s.center[0] - s.half[0],
                        s.center[1] - s.half[1],
                        s.center[2] - s.half[2],
                    ],
                    [
                        s.center[0] + s.half[0],
                        s.center[1] + s.half[1],
                        s.center[2] + s.half[2],
                    ],
                ),
            })
            .collect();
        let rtree = RTree::bulk_load(rstar_items.clone());

        group.bench_with_input(BenchmarkId::new("rstar_rtree", n), &n, |b, _| {
            let mut out = Vec::with_capacity(n * 2);
            b.iter(|| {
                out.clear();
                for item in &rstar_items {
                    for hit in rtree.locate_in_envelope_intersecting(&item.env) {
                        if item.id < hit.id {
                            out.push((item.id, hit.id));
                        }
                    }
                }
                black_box(out.len())
            });
        });
    }

    group.finish();
}

// ── 2. Rigid-body scene builders ─────────────────────────────────────────────

fn build_mid_stack() -> PhysicsWorld {
    let mut world = PhysicsWorld::new(Vec3::new(0.0, -9.81, 0.0));
    world.add_body(
        RigidBody::new_static(Vec3::new(0.0, -0.5, 0.0)),
        Collider::box_half(Vec3::new(20.0, 0.5, 20.0)),
    );
    for i in 0..6 {
        let mut b = RigidBody::new_dynamic(Vec3::new(0.0, 0.52 + i as f32 * 1.03, 0.0), 1.0);
        b.set_box_inertia(Vec3::splat(0.5));
        b.material.restitution = 0.05;
        b.material.friction = 0.6;
        world.add_body(b, Collider::box_half(Vec3::splat(0.5)));
    }
    let mut ball = RigidBody::new_dynamic(Vec3::new(-3.0, 4.5, 0.0), 1.2);
    ball.set_sphere_inertia(0.5);
    ball.linear_velocity = Vec3::new(2.2, 0.0, 0.0);
    world.add_body(ball, Collider::sphere(0.5));
    world
}

fn build_mid_shower(count: usize) -> PhysicsWorld {
    let mut world = PhysicsWorld::new(Vec3::new(0.0, -9.81, 0.0));
    world.reserve(count + 1);
    world.add_body(
        RigidBody::new_static(Vec3::new(0.0, -0.5, 0.0)),
        Collider::box_half(Vec3::new(30.0, 0.5, 30.0)),
    );
    let mut rng = Rng(0xA11CEu32 ^ count as u32);
    for i in 0..count {
        let pos = Vec3::new(
            rng.range(-10.0, 10.0),
            rng.range(1.2, 16.0),
            rng.range(-10.0, 10.0),
        );
        let mut body = RigidBody::new_dynamic(pos, 1.0);
        body.material.restitution = 0.35;
        if i % 2 == 0 {
            body.set_sphere_inertia(0.45);
            world.add_body(body, Collider::sphere(0.45));
        } else {
            body.set_box_inertia(Vec3::splat(0.42));
            world.add_body(body, Collider::box_half(Vec3::splat(0.42)));
        }
    }
    world
}

struct RapierWorld {
    gravity: Vector,
    params: IntegrationParameters,
    pipeline: PhysicsPipeline,
    islands: IslandManager,
    broad_phase: BroadPhaseBvh,
    narrow_phase: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    soft_bodies: SoftBodySet,
    ccd_solver: CCDSolver,
}

impl RapierWorld {
    fn new() -> Self {
        Self {
            gravity: Vector::new(0.0, -9.81, 0.0),
            params: IntegrationParameters {
                dt: FIXED_DT,
                ..Default::default()
            },
            pipeline: PhysicsPipeline::new(),
            islands: IslandManager::new(),
            broad_phase: BroadPhaseBvh::new(),
            narrow_phase: NarrowPhase::new(),
            bodies: RigidBodySet::new(),
            colliders: ColliderSet::new(),
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            soft_bodies: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
        }
    }

    fn step(&mut self) {
        self.pipeline.step(
            self.gravity,
            &self.params,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            &mut self.ccd_solver,
            &(),
            &(),
        );
    }
}

fn build_rapier_stack() -> RapierWorld {
    let mut rw = RapierWorld::new();
    let floor = rw
        .bodies
        .insert(RigidBodyBuilder::fixed().translation(Vector::new(0.0, -0.5, 0.0)));
    rw.colliders.insert_with_parent(
        ColliderBuilder::cuboid(20.0, 0.5, 20.0).friction(0.6),
        floor,
        &mut rw.bodies,
    );
    for i in 0..6 {
        let h = rw.bodies.insert(
            RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 0.52 + i as f32 * 1.03, 0.0)),
        );
        rw.colliders.insert_with_parent(
            ColliderBuilder::cuboid(0.5, 0.5, 0.5)
                .restitution(0.05)
                .friction(0.6),
            h,
            &mut rw.bodies,
        );
    }
    let ball = rw.bodies.insert(
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(-3.0, 4.5, 0.0))
            .linvel(Vector::new(2.2, 0.0, 0.0)),
    );
    rw.colliders
        .insert_with_parent(ColliderBuilder::ball(0.5), ball, &mut rw.bodies);
    rw
}

fn build_rapier_shower(count: usize) -> RapierWorld {
    let mut rw = RapierWorld::new();
    let floor = rw
        .bodies
        .insert(RigidBodyBuilder::fixed().translation(Vector::new(0.0, -0.5, 0.0)));
    rw.colliders.insert_with_parent(
        ColliderBuilder::cuboid(30.0, 0.5, 30.0),
        floor,
        &mut rw.bodies,
    );
    let mut rng = Rng(0xA11CEu32 ^ count as u32);
    for i in 0..count {
        let pos = Vector::new(
            rng.range(-10.0, 10.0),
            rng.range(1.2, 16.0),
            rng.range(-10.0, 10.0),
        );
        let h = rw.bodies.insert(RigidBodyBuilder::dynamic().translation(pos));
        let col = if i % 2 == 0 {
            ColliderBuilder::ball(0.45).restitution(0.35)
        } else {
            ColliderBuilder::cuboid(0.42, 0.42, 0.42).restitution(0.35)
        };
        rw.colliders.insert_with_parent(col, h, &mut rw.bodies);
    }
    rw
}

fn bench_stack(c: &mut Criterion) {
    let mut group = c.benchmark_group("rigid_body_step_stack");
    let ticks = 60usize;

    group.bench_with_input(BenchmarkId::new("mid_physics_tgs", ticks), &ticks, |b, &t| {
        b.iter_batched(
            || (build_mid_stack(), TgsSoftSolver::new()),
            |(mut w, mut s)| {
                for _ in 0..t {
                    w.step(FIXED_DT, &mut s);
                }
                black_box(w.bodies()[1].position.y)
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_with_input(BenchmarkId::new("mid_physics_pgs", ticks), &ticks, |b, &t| {
        b.iter_batched(
            || (build_mid_stack(), PgsSolver::new()),
            |(mut w, mut s)| {
                for _ in 0..t {
                    w.step(FIXED_DT, &mut s);
                }
                black_box(w.bodies()[1].position.y)
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_with_input(BenchmarkId::new("rapier3d", ticks), &ticks, |b, &t| {
        b.iter_batched(
            build_rapier_stack,
            |mut rw| {
                for _ in 0..t {
                    rw.step();
                }
                black_box(rw.bodies.len())
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

fn bench_shower(c: &mut Criterion) {
    let mut group = c.benchmark_group("rigid_body_step_shower");
    let ticks = 60usize;

    for &count in &[64usize, 256usize] {
        group.bench_with_input(BenchmarkId::new("mid_physics_tgs", count), &count, |b, &n| {
            b.iter_batched(
                || (build_mid_shower(n), TgsSoftSolver::new()),
                |(mut w, mut s)| {
                    for _ in 0..ticks {
                        w.step(FIXED_DT, &mut s);
                    }
                    black_box(w.stats().manifold_count)
                },
                BatchSize::SmallInput,
            );
        });

        group.bench_with_input(BenchmarkId::new("mid_physics_pgs", count), &count, |b, &n| {
            b.iter_batched(
                || (build_mid_shower(n), PgsSolver::new()),
                |(mut w, mut s)| {
                    for _ in 0..ticks {
                        w.step(FIXED_DT, &mut s);
                    }
                    black_box(w.stats().manifold_count)
                },
                BatchSize::SmallInput,
            );
        });

        group.bench_with_input(BenchmarkId::new("rapier3d", count), &count, |b, &n| {
            b.iter_batched(
                || build_rapier_shower(n),
                |mut rw| {
                    for _ in 0..ticks {
                        rw.step();
                    }
                    black_box(rw.bodies.len())
                },
                BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

// ── 3. Narrowphase manifold generation ───────────────────────────────────────

fn bench_narrowphase(c: &mut Criterion) {
    let mut group = c.benchmark_group("narrowphase_manifold");
    let count = 256usize;
    let s_col = Collider::sphere(0.6);
    let b_col = Collider::box_half(Vec3::splat(0.55));
    let rot_a = Quat::IDENTITY;
    let rot_b = Quat::new(0.0, 0.2588, 0.0, 0.9659).normalize();

    group.bench_with_input(BenchmarkId::new("sphere_sphere", count), &count, |b, &n| {
        b.iter(|| {
            let mut hits = 0u32;
            for i in 0..n {
                let dx = (i % 8) as f32 * 0.1;
                if generate_manifold(
                    0,
                    Vec3::ZERO,
                    rot_a,
                    &s_col,
                    1,
                    Vec3::new(dx, 0.7, 0.0),
                    rot_b,
                    &s_col,
                )
                .is_some()
                {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.bench_with_input(BenchmarkId::new("sphere_obb", count), &count, |b, &n| {
        b.iter(|| {
            let mut hits = 0u32;
            for i in 0..n {
                let dx = (i % 8) as f32 * 0.08;
                if generate_manifold(
                    0,
                    Vec3::new(dx, 0.85, 0.0),
                    rot_a,
                    &s_col,
                    1,
                    Vec3::ZERO,
                    rot_b,
                    &b_col,
                )
                .is_some()
                {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.bench_with_input(BenchmarkId::new("obb_obb", count), &count, |b, &n| {
        b.iter(|| {
            let mut hits = 0u32;
            for i in 0..n {
                let dx = (i % 8) as f32 * 0.06;
                if generate_manifold(
                    0,
                    Vec3::new(dx, 0.85, 0.0),
                    rot_a,
                    &b_col,
                    1,
                    Vec3::ZERO,
                    rot_b,
                    &b_col,
                )
                .is_some()
                {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.finish();
}


// ── 4. Joints step ───────────────────────────────────────────────────────────

fn build_mid_joint_chain() -> PhysicsWorld {
    let mut world = PhysicsWorld::new(Vec3::new(0.0, -9.81, 0.0));
    let mut prev = world.add_body_handle(
        RigidBody::new_static(Vec3::new(0.0, 10.0, 0.0)),
        Collider::sphere(0.2),
    );
    for i in 1..=8 {
        let mut b = RigidBody::new_dynamic(Vec3::new(i as f32 * 0.9, 10.0, 0.0), 1.0);
        b.set_box_inertia(Vec3::new(0.35, 0.15, 0.15));
        let cur = world.add_body_handle(b, Collider::box_half(Vec3::new(0.35, 0.15, 0.15)));
        let anchor_a = if i == 1 {
            Vec3::ZERO
        } else {
            Vec3::new(0.45, 0.0, 0.0)
        };
        world.add_joint(Joint::ball_socket(
            prev,
            cur,
            anchor_a,
            Vec3::new(-0.45, 0.0, 0.0),
        ));
        prev = cur;
    }
    world
}

fn build_mid_joint_mixed() -> PhysicsWorld {
    let mut world = PhysicsWorld::new(Vec3::new(0.0, -9.81, 0.0));
    let anchor = world.add_body_handle(
        RigidBody::new_static(Vec3::new(0.0, 8.0, 0.0)),
        Collider::box_half(Vec3::splat(0.3)),
    );

    let mut b_fixed = RigidBody::new_dynamic(Vec3::new(1.5, 8.0, 0.0), 1.0);
    b_fixed.set_box_inertia(Vec3::splat(0.3));
    let h_fixed = world.add_body_handle(b_fixed, Collider::box_half(Vec3::splat(0.3)));
    world.add_joint(Joint::fixed(
        anchor,
        h_fixed,
        Vec3::ZERO,
        Vec3::new(-1.5, 0.0, 0.0),
        Quat::IDENTITY,
        Quat::IDENTITY,
    ));

    let mut b_hinge = RigidBody::new_dynamic(Vec3::new(0.0, 8.0, 2.0), 1.0);
    b_hinge.set_box_inertia(Vec3::splat(0.3));
    let h_hinge = world.add_body_handle(b_hinge, Collider::box_half(Vec3::splat(0.3)));
    world.add_joint(Joint::hinge(
        anchor,
        h_hinge,
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::Z,
        Vec3::Z,
    ));

    let mut b_dist = RigidBody::new_dynamic(Vec3::new(-1.5, 6.5, 0.0), 1.0);
    b_dist.set_sphere_inertia(0.25);
    let h_dist = world.add_body_handle(b_dist, Collider::sphere(0.25));
    world.add_joint(Joint::distance(anchor, h_dist, Vec3::ZERO, Vec3::ZERO, 2.0));

    let mut b_slider = RigidBody::new_dynamic(Vec3::new(0.0, 6.0, -2.0), 1.0);
    b_slider.set_box_inertia(Vec3::splat(0.3));
    let h_slider = world.add_body_handle(b_slider, Collider::box_half(Vec3::splat(0.3)));
    world.add_joint(Joint::prismatic(
        anchor,
        h_slider,
        Vec3::new(0.0, 0.0, -2.0),
        Vec3::ZERO,
        Vec3::Y,
    ));

    world
}

fn build_rapier_joint_chain() -> RapierWorld {
    let mut rw = RapierWorld::new();
    let mut prev = rw
        .bodies
        .insert(RigidBodyBuilder::fixed().translation(Vector::new(0.0, 10.0, 0.0)));
    rw.colliders
        .insert_with_parent(ColliderBuilder::ball(0.2), prev, &mut rw.bodies);
    for i in 1..=8 {
        let cur = rw.bodies.insert(
            RigidBodyBuilder::dynamic().translation(Vector::new(i as f32 * 0.9, 10.0, 0.0)),
        );
        rw.colliders.insert_with_parent(
            ColliderBuilder::cuboid(0.35, 0.15, 0.15),
            cur,
            &mut rw.bodies,
        );
        let anchor1 = if i == 1 {
            Vector::new(0.0, 0.0, 0.0)
        } else {
            Vector::new(0.45, 0.0, 0.0)
        };
        let joint = SphericalJointBuilder::new()
            .local_anchor1(anchor1)
            .local_anchor2(Vector::new(-0.45, 0.0, 0.0));
        rw.impulse_joints.insert(prev, cur, joint, true);
        prev = cur;
    }
    rw
}

fn bench_joints(c: &mut Criterion) {
    let mut group = c.benchmark_group("joints_step");
    let ticks = 60usize;

    group.bench_with_input(BenchmarkId::new("mid_physics_chain", ticks), &ticks, |b, &t| {
        b.iter_batched(
            || (build_mid_joint_chain(), TgsSoftSolver::new()),
            |(mut w, mut s)| {
                for _ in 0..t {
                    w.step(FIXED_DT, &mut s);
                }
                black_box(w.bodies()[8].position.y)
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_with_input(BenchmarkId::new("mid_physics_mixed", ticks), &ticks, |b, &t| {
        b.iter_batched(
            || (build_mid_joint_mixed(), TgsSoftSolver::new()),
            |(mut w, mut s)| {
                for _ in 0..t {
                    w.step(FIXED_DT, &mut s);
                }
                black_box(w.alive_joint_count())
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_with_input(BenchmarkId::new("rapier3d_chain", ticks), &ticks, |b, &t| {
        b.iter_batched(
            build_rapier_joint_chain,
            |mut rw| {
                for _ in 0..t {
                    rw.step();
                }
                black_box(rw.impulse_joints.len())
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

// ── 5. Continuous Collision Detection (CCD) ──────────────────────────────────

fn build_mid_ccd_bullets() -> PhysicsWorld {
    let mut world = PhysicsWorld::new(Vec3::ZERO);
    for i in 0..8 {
        let z = i as f32 * 3.0;
        for side in [-2.5_f32, 2.5_f32] {
            let mut wall = RigidBody::new_static(Vec3::new(side, 0.0, z));
            wall.material.restitution = 1.0;
            wall.material.friction = 0.0;
            world.add_body(wall, Collider::box_half(Vec3::new(0.05, 1.5, 1.0)));
        }
        let mut bullet = RigidBody::new_dynamic(Vec3::new(0.0, 0.0, z), 1.0);
        bullet.set_sphere_inertia(0.1);
        bullet.linear_velocity = Vec3::new(180.0, 0.0, 0.0);
        bullet.linear_damping = 0.0;
        bullet.angular_damping = 0.0;
        bullet.material.restitution = 1.0;
        bullet.material.friction = 0.0;
        bullet.ccd_enabled = true;
        world.add_body(bullet, Collider::sphere(0.1));
    }
    world
}

fn build_rapier_ccd_bullets() -> RapierWorld {
    let mut rw = RapierWorld::new();
    rw.gravity = Vector::new(0.0, 0.0, 0.0);
    for i in 0..8 {
        let z = i as f32 * 3.0;
        for side in [-2.5_f32, 2.5_f32] {
            let wall = rw
                .bodies
                .insert(RigidBodyBuilder::fixed().translation(Vector::new(side, 0.0, z)));
            rw.colliders.insert_with_parent(
                ColliderBuilder::cuboid(0.05, 1.5, 1.0)
                    .restitution(1.0)
                    .friction(0.0),
                wall,
                &mut rw.bodies,
            );
        }
        let bullet = rw.bodies.insert(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(0.0, 0.0, z))
                .linvel(Vector::new(180.0, 0.0, 0.0))
                .linear_damping(0.0)
                .angular_damping(0.0)
                .ccd_enabled(true),
        );
        rw.colliders.insert_with_parent(
            ColliderBuilder::ball(0.1)
                .restitution(1.0)
                .friction(0.0),
            bullet,
            &mut rw.bodies,
        );
    }
    rw
}

fn bench_ccd(c: &mut Criterion) {
    let mut group = c.benchmark_group("ccd_bullet_sweep");
    let ticks = 60usize;

    group.bench_with_input(BenchmarkId::new("mid_physics_ccd", ticks), &ticks, |b, &t| {
        b.iter_batched(
            || (build_mid_ccd_bullets(), TgsSoftSolver::new()),
            |(mut w, mut s)| {
                let mut hits = 0u32;
                for _ in 0..t {
                    w.step(FIXED_DT, &mut s);
                    hits = hits.wrapping_add(w.last_ccd_hits());
                }
                black_box(hits)
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_with_input(BenchmarkId::new("rapier3d_ccd", ticks), &ticks, |b, &t| {
        b.iter_batched(
            build_rapier_ccd_bullets,
            |mut rw| {
                for _ in 0..t {
                    rw.step();
                }
                black_box(rw.bodies.len())
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}


// ── 6. Kinematic character controller ────────────────────────────────────────

fn build_mid_character_course() -> PhysicsWorld {
    let mut world = PhysicsWorld::new(Vec3::new(0.0, -9.81, 0.0));
    world.add_body(
        RigidBody::new_static(Vec3::new(0.0, -0.5, 0.0)),
        Collider::box_half(Vec3::new(25.0, 0.5, 25.0)),
    );
    // Three 0.25 m stairs along +X.
    for s in 0..3 {
        let h = (s + 1) as f32 * 0.25;
        world.add_body(
            RigidBody::new_static(Vec3::new(2.0 + s as f32 * 1.4, h * 0.5, 0.0)),
            Collider::box_half(Vec3::new(0.7, h * 0.5, 4.0)),
        );
    }
    // Side guide wall to slide against.
    world.add_body(
        RigidBody::new_static(Vec3::new(2.0, 2.0, 2.0)),
        Collider::box_half(Vec3::new(10.0, 2.0, 0.5)),
    );
    world
}

fn build_rapier_character_course() -> RapierWorld {
    let mut rw = RapierWorld::new();
    let floor = rw
        .bodies
        .insert(RigidBodyBuilder::fixed().translation(Vector::new(0.0, -0.5, 0.0)));
    rw.colliders.insert_with_parent(
        ColliderBuilder::cuboid(25.0, 0.5, 25.0),
        floor,
        &mut rw.bodies,
    );
    for s in 0..3 {
        let h = (s + 1) as f32 * 0.25;
        let step = rw.bodies.insert(
            RigidBodyBuilder::fixed().translation(Vector::new(2.0 + s as f32 * 1.4, h * 0.5, 0.0)),
        );
        rw.colliders.insert_with_parent(
            ColliderBuilder::cuboid(0.7, h * 0.5, 4.0),
            step,
            &mut rw.bodies,
        );
    }
    let wall = rw
        .bodies
        .insert(RigidBodyBuilder::fixed().translation(Vector::new(2.0, 2.0, 2.0)));
    rw.colliders.insert_with_parent(
        ColliderBuilder::cuboid(10.0, 2.0, 0.5),
        wall,
        &mut rw.bodies,
    );
    // Populate BroadPhaseBvh once before running queries.
    rw.step();
    rw
}

fn bench_character(c: &mut Criterion) {
    let mut group = c.benchmark_group("character_controller");
    let ticks = 60usize;

    group.bench_with_input(BenchmarkId::new("mid_physics", ticks), &ticks, |b, &t| {
        let world = build_mid_character_course();
        let cc = KinematicCharacterController::default();
        b.iter(|| {
            let mut pos = Vec3::new(0.0, 0.92, 0.0);
            for _ in 0..t {
                let res = cc.move_character(&world, pos, Vec3::new(0.08, -0.02, 0.03), None);
                pos = res.position;
            }
            black_box(pos.x + pos.y)
        });
    });

    group.bench_with_input(BenchmarkId::new("rapier3d", ticks), &ticks, |b, &t| {
        let rw = build_rapier_character_course();
        let cc = RapierCharacter {
            autostep: Some(CharacterAutostep {
                max_height: CharacterLength::Absolute(0.35),
                min_width: CharacterLength::Absolute(0.2),
                include_dynamic_bodies: true,
            }),
            ..Default::default()
        };
        let shape = rapier3d::parry::shape::Capsule::new_y(0.5, 0.4);
        b.iter(|| {
            let queries = rw.broad_phase.as_query_pipeline(
                rw.narrow_phase.query_dispatcher(),
                &rw.bodies,
                &rw.colliders,
                QueryFilter::default(),
            );
            let mut pos = Pose::from_translation(Vector::new(0.0, 0.92, 0.0));
            for _ in 0..t {
                let eff = cc.move_shape(
                    FIXED_DT,
                    &queries,
                    &shape,
                    &pos,
                    Vector::new(0.08, -0.02, 0.03),
                    |_| {},
                );
                pos.translation += eff.translation;
            }
            black_box(pos.translation.x + pos.translation.y)
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_broadphase,
    bench_stack,
    bench_shower,
    bench_narrowphase,
    bench_joints,
    bench_ccd,
    bench_character
);
criterion_main!(benches);
