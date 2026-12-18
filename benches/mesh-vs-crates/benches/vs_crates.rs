// benches/mesh-vs-crates/benches/vs_crates.rs
// ============================================================================
// NOTICE: Full documentation, design decisions, and results for this file
// live in docs/mid-geom.md, section "benches/mesh-vs-crates/benches/vs_crates.rs"
// ============================================================================
//! mid-geom's mesh code against other Rust crates that do the same job, on the same inputs, in
//! the same process.
//!
//! Run: `cargo bench -p mesh-vs-crates --bench vs_crates`
//!
//! Every runner is the one the crate's tests check (`src/lib.rs`), and each group re-checks at
//! setup that the libraries give the same answer, so a variant that quietly measures the wrong
//! thing fails instead of producing a number.
//!
//! GROUPS (ids are `group/variant/param`; `scripts/bench_mid_geom.py` reads them):
//!
//! - `tri_convex/<n>` and `tri_star/<n>`: triangulate one `n`-corner polygon (n = 16, 64, 256,
//!   1024). Variants: `mid_geom` (`triangulate_polygon`, allocates its result), `earcutr`
//!   (allocates its result), `earcut` (`earcut_slice` with the triangulator and the output list
//!   kept between calls, as that crate intends).
//! - `tri_hexagons/<count>`: triangulate 1000 small hexagons one after another. The same three
//!   variants; per-call cost matters more than the algorithm here.
//! - `ray_hit/<tris>` and `ray_miss/<tris>`: 256 rays against a UV sphere of `<tris>` triangles,
//!   after both libraries have built what they need. Variants: `mid_geom_brute` (tests every
//!   triangle) and `parry3d_bvh` (walks a bounding-volume hierarchy). `hit` rays all hit the
//!   sphere; `miss` rays all point away from it.
//! - `ray_build/<tris>`: what each library does before its first ray. `mid_geom_triangulate`
//!   (ear-clip the faces; the mesh itself is made already) and `parry3d_trimesh_new` (build the
//!   BVH from vertices and triangles). The break-even is the build cost divided by the per-ray
//!   saving.
//! - `ray_triangle/256`: 256 random triangle-and-ray pairs, one ray against one triangle each.
//!   Variants: `mid_geom` (`ray_triangle`, no culling) and `parry3d`.

use criterion::{
    black_box, criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput,
};

use mesh_vs_crates::*;

const SIZES: [usize; 4] = [16, 64, 256, 1024];
/// `(segments, rings)`: about 220, 3.9 k, 16 k and 65 k triangles.
const SPHERES: [(u32, u32); 4] = [(16, 8), (64, 32), (128, 64), (256, 128)];
const HEXAGONS: usize = 1000;

fn bench_polygon_group(c: &mut Criterion, name: &str, polygons: Vec<(usize, Vec<[f32; 3]>)>) {
    let mut g = c.benchmark_group(name);
    for (n, poly) in polygons {
        let flat = flat_xy(&poly);
        let xy = pairs_xy(&poly);
        let mut reuse = EarcutReuse::new();

        // Same answer from all three: the triangle count and the covered area.
        let want = polygon_area(&poly).abs();
        let tol = 1e-3 * want.max(1.0);
        let m = tri_mid_geom(&poly);
        assert_eq!(m.len(), n - 2, "{name}/{n}: mid-geom triangle count");
        let a = tri_earcutr(&flat);
        assert_eq!(a.len() / 3, n - 2, "{name}/{n}: earcutr triangle count");
        assert_eq!(
            reuse.run(&xy).len() / 3,
            n - 2,
            "{name}/{n}: earcut triangle count"
        );
        let area = |c: TriangulationCheck| c.area.abs();
        assert!(
            (area(check_triangulation(
                &poly,
                m.iter()
                    .map(|t| [t[0] as usize, t[1] as usize, t[2] as usize])
            )) - want)
                .abs()
                < tol
        );
        assert!((area(check_triangulation(&poly, chunk3(&a))) - want).abs() < tol);
        assert!((area(check_triangulation(&poly, chunk3(reuse.run(&xy)))) - want).abs() < tol);

        g.throughput(Throughput::Elements(n as u64));
        g.bench_with_input(BenchmarkId::new("mid_geom", n), &poly, |b, p| {
            b.iter(|| black_box(tri_mid_geom(black_box(p))))
        });
        g.bench_with_input(BenchmarkId::new("earcutr", n), &flat, |b, f| {
            b.iter(|| black_box(tri_earcutr(black_box(f))))
        });
        g.bench_with_input(BenchmarkId::new("earcut", n), &xy, |b, x| {
            b.iter(|| black_box(reuse.run(black_box(x)).len()))
        });
    }
    g.finish();
}

fn bench_triangulate(c: &mut Criterion) {
    bench_polygon_group(
        c,
        "tri_convex",
        SIZES.iter().map(|&n| (n, convex_polygon(n))).collect(),
    );
    bench_polygon_group(
        c,
        "tri_star",
        SIZES.iter().map(|&n| (n, star_polygon(n))).collect(),
    );

    // Many small polygons: the three variants walk the same list.
    let hexes = hexagons(HEXAGONS);
    let flats: Vec<Vec<f32>> = hexes.iter().map(|h| flat_xy(h)).collect();
    let pairs: Vec<Vec<[f32; 2]>> = hexes.iter().map(|h| pairs_xy(h)).collect();
    let mut reuse = EarcutReuse::new();
    for (h, (f, x)) in hexes.iter().zip(flats.iter().zip(&pairs)) {
        assert_eq!(tri_mid_geom(h).len(), 4);
        assert_eq!(tri_earcutr(f).len(), 12);
        assert_eq!(reuse.run(x).len(), 12);
    }

    let mut g = c.benchmark_group("tri_hexagons");
    g.throughput(Throughput::Elements(HEXAGONS as u64));
    g.bench_with_input(
        BenchmarkId::new("mid_geom", HEXAGONS),
        &hexes,
        |b, hexes| {
            b.iter(|| {
                let mut n = 0usize;
                for h in hexes {
                    n += tri_mid_geom(black_box(h)).len();
                }
                black_box(n)
            })
        },
    );
    g.bench_with_input(BenchmarkId::new("earcutr", HEXAGONS), &flats, |b, flats| {
        b.iter(|| {
            let mut n = 0usize;
            for f in flats {
                n += tri_earcutr(black_box(f)).len();
            }
            black_box(n)
        })
    });
    g.bench_with_input(BenchmarkId::new("earcut", HEXAGONS), &pairs, |b, pairs| {
        b.iter(|| {
            let mut n = 0usize;
            for x in pairs {
                n += reuse.run(black_box(x)).len();
            }
            black_box(n)
        })
    });
    g.finish();
}

/// One ray group: every sphere size, both libraries, one ray set.
fn ray_group(c: &mut Criterion, name: &str, set: &[RayPair], want_hits: usize) {
    let mut g = c.benchmark_group(name);
    for (segments, rings) in SPHERES {
        let pair = sphere_pair(segments, rings);
        // Same answer from both, ray for ray, before anything is timed.
        let mut hits = 0;
        for r in set {
            let (m, p) = (cast_mid(&pair, r), cast_parry(&pair, r));
            assert_eq!(m.is_some(), p.is_some(), "{name}: hit/miss must agree");
            if let (Some(a), Some(b)) = (m, p) {
                hits += 1;
                assert!((a - b).abs() < 1e-3, "{name}: t {a} vs {b}");
            }
        }
        assert_eq!(
            hits, want_hits,
            "{name}: the ray set must behave as its name says"
        );

        g.throughput(Throughput::Elements(RAYS as u64));
        g.bench_with_input(
            BenchmarkId::new("mid_geom_brute", pair.tris),
            set,
            |b, set| {
                b.iter(|| {
                    let mut n = 0u32;
                    for r in set {
                        if cast_mid(&pair, black_box(r)).is_some() {
                            n += 1;
                        }
                    }
                    black_box(n)
                })
            },
        );
        g.bench_with_input(BenchmarkId::new("parry3d_bvh", pair.tris), set, |b, set| {
            b.iter(|| {
                let mut n = 0u32;
                for r in set {
                    if cast_parry(&pair, black_box(r)).is_some() {
                        n += 1;
                    }
                }
                black_box(n)
            })
        });
    }
    g.finish();
}

fn bench_raycast(c: &mut Criterion) {
    ray_group(c, "ray_hit", &hit_rays(), RAYS);
    ray_group(c, "ray_miss", &miss_rays(), 0);

    let mut g = c.benchmark_group("ray_build");
    for (segments, rings) in SPHERES {
        let pair = sphere_pair(segments, rings);
        let vertices = mesh_vertices(&pair.mesh);
        let triangles = mesh_triangles(&pair.mesh, &pair.triangulation);
        g.throughput(Throughput::Elements(pair.tris as u64));
        g.bench_with_input(
            BenchmarkId::new("mid_geom_triangulate", pair.tris),
            &pair.mesh,
            |b, m| b.iter(|| black_box(m.triangulate())),
        );
        g.bench_with_input(
            BenchmarkId::new("parry3d_trimesh_new", pair.tris),
            &(vertices, triangles),
            |b, (v, t)| {
                b.iter_batched(
                    || (v.clone(), t.clone()),
                    |(v, t)| black_box(parry3d::shape::TriMesh::new(v, t).expect("valid mesh")),
                    BatchSize::LargeInput,
                )
            },
        );
    }
    g.finish();

    let tri_set = tri_rays();
    let mut hits = 0;
    for t in &tri_set {
        let (m, p) = (tri_mid(t), tri_parry(t));
        assert_eq!(m.is_some(), p.is_some(), "triangle hit/miss must agree");
        if let (Some(a), Some(b)) = (m, p) {
            hits += 1;
            assert!((a - b).abs() < 1e-3, "t {a} vs {b}");
        }
    }
    assert!(
        hits > RAYS / 4 && hits < RAYS - RAYS / 4,
        "the set should be a real mix, got {hits}"
    );

    let mut g = c.benchmark_group("ray_triangle");
    g.throughput(Throughput::Elements(RAYS as u64));
    g.bench_with_input(BenchmarkId::new("mid_geom", RAYS), &tri_set, |b, set| {
        b.iter(|| {
            let mut n = 0u32;
            for t in set.iter() {
                if tri_mid(black_box(t)).is_some() {
                    n += 1;
                }
            }
            black_box(n)
        })
    });
    g.bench_with_input(BenchmarkId::new("parry3d", RAYS), &tri_set, |b, set| {
        b.iter(|| {
            let mut n = 0u32;
            for t in set.iter() {
                if tri_parry(black_box(t)).is_some() {
                    n += 1;
                }
            }
            black_box(n)
        })
    });
    g.finish();
}

criterion_group!(vs_crates, bench_triangulate, bench_raycast);
criterion_main!(vs_crates);
