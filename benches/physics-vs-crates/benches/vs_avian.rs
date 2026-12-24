// benches/physics-vs-crates/benches/vs_avian.rs
//! Optional headless `avian3d` benchmark (`--features avian`).
//!
//! Runs `PhysicsSchedule` directly inside a minimal Bevy `App` so Bevy's
//! rendering/window stack is never pulled in.
//!
//! Run: `cargo bench -p physics-vs-crates --features avian --bench vs_avian`

use avian3d::prelude::*;
use bevy::prelude::*;
use core::time::Duration;
use criterion::{black_box, criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion};

const FIXED_DT: Duration = Duration::from_nanos(16_666_667);

fn build_avian_stack() -> App {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, PhysicsPlugins::default()));
    app.world_mut().spawn((
        RigidBody::Static,
        Collider::cuboid(40.0, 1.0, 40.0),
        Transform::from_xyz(0.0, -0.5, 0.0),
    ));
    for i in 0..6 {
        app.world_mut().spawn((
            RigidBody::Dynamic,
            Collider::cuboid(1.0, 1.0, 1.0),
            Transform::from_xyz(0.0, 0.52 + i as f32 * 1.03, 0.0),
        ));
    }
    app.world_mut().spawn((
        RigidBody::Dynamic,
        Collider::sphere(0.5),
        Transform::from_xyz(-3.0, 4.5, 0.0),
        LinearVelocity(Vec3::new(2.2, 0.0, 0.0)),
    ));
    app
}

fn build_avian_shower(count: usize) -> App {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, PhysicsPlugins::default()));
    app.world_mut().spawn((
        RigidBody::Static,
        Collider::cuboid(60.0, 1.0, 60.0),
        Transform::from_xyz(0.0, -0.5, 0.0),
    ));
    let mut seed: u32 = 0xA11CEu32 ^ count as u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32) / (u32::MAX as f32)
    };
    for i in 0..count {
        let x = -10.0 + 20.0 * next();
        let y = 1.2 + 14.8 * next();
        let z = -10.0 + 20.0 * next();
        if i % 2 == 0 {
            app.world_mut().spawn((
                RigidBody::Dynamic,
                Collider::sphere(0.45),
                Transform::from_xyz(x, y, z),
            ));
        } else {
            app.world_mut().spawn((
                RigidBody::Dynamic,
                Collider::cuboid(0.84, 0.84, 0.84),
                Transform::from_xyz(x, y, z),
            ));
        }
    }
    app
}

fn bench_avian(c: &mut Criterion) {
    let mut g_stack = c.benchmark_group("avian_step_stack");
    let ticks = 60usize;
    g_stack.bench_with_input(BenchmarkId::new("avian3d", ticks), &ticks, |b, &t| {
        b.iter_batched(
            build_avian_stack,
            |mut app| {
                for _ in 0..t {
                    app.world_mut()
                        .resource_mut::<Time<Physics>>()
                        .advance_by(FIXED_DT);
                    app.world_mut().run_schedule(PhysicsSchedule);
                }
                black_box(app.world().entities().len())
            },
            BatchSize::SmallInput,
        );
    });
    g_stack.finish();

    let mut g_shower = c.benchmark_group("avian_step_shower");
    let count = 64usize;
    g_shower.bench_with_input(BenchmarkId::new("avian3d", count), &count, |b, &n| {
        b.iter_batched(
            || build_avian_shower(n),
            |mut app| {
                for _ in 0..ticks {
                    app.world_mut()
                        .resource_mut::<Time<Physics>>()
                        .advance_by(FIXED_DT);
                    app.world_mut().run_schedule(PhysicsSchedule);
                }
                black_box(app.world().entities().len())
            },
            BatchSize::SmallInput,
        );
    });
    g_shower.finish();
}

criterion_group!(benches, bench_avian);
criterion_main!(benches);
