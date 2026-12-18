// crates/mid-geom/benches/mesh.rs
// ============================================================================
// NOTICE: Full documentation, design decisions, and results for this file
// live in docs/mid-geom.md, section "benches/mesh.rs"
// ============================================================================
//! Criterion benchmarks for the mesh module: generating, triangulating, normals, GPU streams,
//! ray casts, copy-on-write cloning, and instance culling.
//!
//! Run: `cargo bench -p mid-geom --bench mesh`
//!
//! All inputs are built outside the timed loop from a fixed seed, so a run is repeatable and
//! the optimizer cannot fold a constant. Every mesh is a UV sphere of unit radius; the size of
//! a case is its triangle count, which is the last part of each id (`mesh_gpu_streams/.../16384`).
//!
//! GROUPS (ids are `group/variant/param`, `group/param` or `group/variant`;
//! `scripts/bench_mid_geom.py` reads all three):
//!
//! - `mesh_generate`: `cuboid`, and `uv_sphere/<tris>`.
//! - `mesh_triangulate/<tris>`: ear clipping of every face (all quads and triangles here, so
//!   this is the common case, not the n-gon worst case; `benches/mesh-vs-crates` has the n-gons).
//! - `mesh_normals`: `face`, `vertex` and `corner`, each `/<tris>`.
//! - `mesh_bounds/<tris>`.
//! - `mesh_gpu_streams/<tris>`: triangulate, de-duplicate vertices and flatten into streams.
//! - `mesh_clone`: `share/<tris>` (an Arc bump per column) and `edit/<tris>` (clone, then transform
//!   every vertex, which un-shares the positions).
//! - `mesh_raycast`: 256 rays per iteration against a triangulation made beforehand.
//!   `hit/<tris>` aims every ray at the sphere; `miss_box/<tris>` points every ray away from it
//!   (rejected by the bounding box); `mixed/<tris>` aims at random points within twice the
//!   radius, so some hit, some miss inside the box. `with_triangulate/<tris>` is ONE ray through
//!   `Mesh::raycast`, which triangulates first.
//!   `miss_box` is cheap per triangle but not constant: `raycast_with` works out the mesh's bounding
//!   box on every call (one pass over the vertices), so this group grows with the vertex count.
//! - `instances`: `visible/<n>`, `bounds/<n>`, `matrices_flat/<n>`, `clone_share/<n>` and
//!   `clone_edit/<n>`.

use criterion::{
    black_box, criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput,
};

use mid_geom::d3::mesh::primitives;
use mid_geom::{Frustum, Instances, Mesh, Ray3, RayCastOptions, AABB};
use mid_math::{Mat4, Vec3, FRAC_PI_4};

// ── Deterministic pseudo-random numbers (xorshift64, same as benches/geometry.rs) ──────────

struct Xorshift(u64);

impl Xorshift {
    const fn new() -> Self {
        Self(0x517c_c1b7_2722_0a95)
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// A float in `[lo, hi)`.
    #[inline(always)]
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        lo + unit * (hi - lo)
    }

    fn unit_vec(&mut self) -> Vec3 {
        loop {
            let v = Vec3::new(
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
            );
            let l = v.length();
            if l > 0.1 && l <= 1.0 {
                return v / l;
            }
        }
    }
}

/// `(segments, rings)` of the sphere sizes the groups sweep: about 220, 3.9 k, 16 k, 65 k triangles.
const SPHERES: [(u32, u32); 4] = [(16, 8), (64, 32), (128, 64), (256, 128)];
const INSTANCES: [usize; 3] = [1_000, 10_000, 100_000];
const RAYS: usize = 256;

struct Case {
    tris: usize,
    segments: u32,
    rings: u32,
    mesh: Mesh,
}

fn cases() -> Vec<Case> {
    SPHERES
        .iter()
        .map(|&(seg, rings)| {
            let mesh = primitives::uv_sphere(1.0, seg, rings);
            let tris = mesh.triangulate().len();
            Case {
                tris,
                segments: seg,
                rings,
                mesh,
            }
        })
        .collect()
}

fn bench_generate(c: &mut Criterion) {
    let mut g = c.benchmark_group("mesh_generate");
    g.bench_function("cuboid", |b| {
        b.iter(|| black_box(primitives::cuboid(black_box(Vec3::new(1.0, 2.0, 3.0)))))
    });
    for case in cases() {
        g.throughput(Throughput::Elements(case.tris as u64));
        g.bench_with_input(
            BenchmarkId::new("uv_sphere", case.tris),
            &(case.segments, case.rings),
            |b, &(s, r)| {
                b.iter(|| black_box(primitives::uv_sphere(1.0, black_box(s), black_box(r))))
            },
        );
    }
    g.finish();
}

fn bench_triangulate(c: &mut Criterion) {
    let mut g = c.benchmark_group("mesh_triangulate");
    for case in cases() {
        g.throughput(Throughput::Elements(case.tris as u64));
        g.bench_with_input(
            BenchmarkId::from_parameter(case.tris),
            &case.mesh,
            |b, m| b.iter(|| black_box(m.triangulate())),
        );
    }
    g.finish();
}

fn bench_normals(c: &mut Criterion) {
    let mut g = c.benchmark_group("mesh_normals");
    for case in cases() {
        g.throughput(Throughput::Elements(case.tris as u64));
        g.bench_with_input(BenchmarkId::new("face", case.tris), &case.mesh, |b, m| {
            b.iter(|| black_box(m.face_normals()))
        });
        g.bench_with_input(BenchmarkId::new("vertex", case.tris), &case.mesh, |b, m| {
            b.iter(|| black_box(m.vertex_normals()))
        });
        g.bench_with_input(BenchmarkId::new("corner", case.tris), &case.mesh, |b, m| {
            b.iter(|| black_box(m.corner_normals()))
        });
    }
    g.finish();
}

fn bench_bounds(c: &mut Criterion) {
    let mut g = c.benchmark_group("mesh_bounds");
    for case in cases() {
        g.throughput(Throughput::Elements(case.tris as u64));
        g.bench_with_input(
            BenchmarkId::from_parameter(case.tris),
            &case.mesh,
            |b, m| b.iter(|| black_box(m.bounds())),
        );
    }
    g.finish();
}

fn bench_gpu_streams(c: &mut Criterion) {
    let mut g = c.benchmark_group("mesh_gpu_streams");
    for case in cases() {
        g.throughput(Throughput::Elements(case.tris as u64));
        g.bench_with_input(
            BenchmarkId::from_parameter(case.tris),
            &case.mesh,
            |b, m| b.iter(|| black_box(m.gpu_streams())),
        );
    }
    g.finish();
}

fn bench_clone(c: &mut Criterion) {
    let mut g = c.benchmark_group("mesh_clone");
    let shift = Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0));
    for case in cases() {
        g.bench_with_input(BenchmarkId::new("share", case.tris), &case.mesh, |b, m| {
            b.iter(|| black_box(m.clone()))
        });
        g.throughput(Throughput::Elements(case.tris as u64));
        g.bench_with_input(BenchmarkId::new("edit", case.tris), &case.mesh, |b, m| {
            b.iter(|| {
                let mut copy = m.clone();
                copy.transform(black_box(&shift));
                black_box(copy)
            })
        });
    }
    g.finish();
}

/// `RAYS` rays: `aim` picks the point each one is aimed at, given the ray's origin.
fn rays(seed_offset: u64, aim: impl Fn(&mut Xorshift, Vec3) -> Vec3) -> Vec<Ray3> {
    let mut rng = Xorshift::new();
    for _ in 0..seed_offset {
        rng.next_u64();
    }
    (0..RAYS)
        .map(|_| {
            let origin = rng.unit_vec() * 6.0;
            let target = aim(&mut rng, origin);
            Ray3::new(origin, target - origin).expect("origin and target differ")
        })
        .collect()
}

fn bench_raycast(c: &mut Criterion) {
    let hit = rays(1, |r, _| r.unit_vec() * r.range(0.0, 0.6));
    let miss_box = rays(2, |r, o| o + o.normalize() * r.range(1.0, 4.0));
    let mixed = rays(3, |r, _| r.unit_vec() * r.range(0.0, 2.0));
    let options = RayCastOptions::default();

    let mut g = c.benchmark_group("mesh_raycast");
    for case in cases() {
        let tris = case.mesh.triangulate();
        // A bench that measures the wrong thing is worse than none: the three sets must behave
        // the way their names say before they are timed.
        let count = |set: &[Ray3]| {
            set.iter()
                .filter(|r| case.mesh.raycast_with(&tris, **r, options).is_some())
                .count()
        };
        assert_eq!(count(&hit), RAYS, "every `hit` ray must hit");
        assert_eq!(count(&miss_box), 0, "every `miss_box` ray must miss");
        let m = count(&mixed);
        assert!(
            m > RAYS / 10 && m < RAYS - RAYS / 10,
            "`mixed` should be a real mix, got {m}"
        );

        g.throughput(Throughput::Elements(RAYS as u64));
        for (name, set) in [("hit", &hit), ("miss_box", &miss_box), ("mixed", &mixed)] {
            g.bench_with_input(BenchmarkId::new(name, case.tris), set, |b, set| {
                b.iter(|| {
                    let mut hits = 0u32;
                    for r in set.iter() {
                        if case
                            .mesh
                            .raycast_with(&tris, black_box(*r), options)
                            .is_some()
                        {
                            hits += 1;
                        }
                    }
                    black_box(hits)
                })
            });
        }
        g.throughput(Throughput::Elements(1));
        g.bench_with_input(
            BenchmarkId::new("with_triangulate", case.tris),
            &hit[0],
            |b, r| b.iter(|| black_box(case.mesh.raycast(black_box(*r), options))),
        );
    }
    g.finish();
}

fn random_instances(n: usize) -> Instances {
    let mut rng = Xorshift::new();
    let mats = (0..n)
        .map(|_| {
            Mat4::from_translation(Vec3::new(
                rng.range(-100.0, 100.0),
                rng.range(-20.0, 20.0),
                rng.range(-100.0, 100.0),
            ))
        })
        .collect();
    Instances::from_transforms(mats)
}

fn bench_instances(c: &mut Criterion) {
    let local = AABB::new(Vec3::splat(-0.5), Vec3::splat(0.5));
    let view_proj = Mat4::perspective_rh(FRAC_PI_4 * 2.0, 16.0 / 9.0, 0.1, 150.0)
        * Mat4::look_at_rh(
            Vec3::new(0.0, 5.0, 120.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        );
    let frustum = Frustum::from_mat4(&view_proj);

    let mut g = c.benchmark_group("instances");
    for &n in &INSTANCES {
        let inst = random_instances(n);
        let seen = inst.visible(&local, &frustum).len();
        assert!(
            seen > n / 20 && seen < n - n / 20,
            "the view should see part of the field, saw {seen} of {n}"
        );

        g.throughput(Throughput::Elements(n as u64));
        g.bench_with_input(BenchmarkId::new("visible", n), &inst, |b, i| {
            b.iter(|| black_box(i.visible(black_box(&local), black_box(&frustum))))
        });
        g.bench_with_input(BenchmarkId::new("bounds", n), &inst, |b, i| {
            b.iter(|| black_box(i.bounds(black_box(&local))))
        });
        g.bench_with_input(BenchmarkId::new("matrices_flat", n), &inst, |b, i| {
            b.iter(|| black_box(i.matrices_flat()))
        });
        g.bench_with_input(BenchmarkId::new("clone_share", n), &inst, |b, i| {
            b.iter(|| black_box(i.clone()))
        });
        g.bench_with_input(BenchmarkId::new("clone_edit", n), &inst, |b, i| {
            b.iter_batched(
                || i.clone(),
                |mut copy| {
                    copy.set_transform(0, Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0)));
                    black_box(copy)
                },
                BatchSize::LargeInput,
            )
        });
    }
    g.finish();
}

criterion_group!(
    mesh,
    bench_generate,
    bench_triangulate,
    bench_normals,
    bench_bounds,
    bench_gpu_streams,
    bench_clone,
    bench_raycast,
    bench_instances
);
criterion_main!(mesh);
