// crates/mid-geom/benches/ffi_mesh_overhead.rs
// ============================================================================
// NOTICE: Full documentation, design decisions, and results for this file
// live in docs/mid-geom.md, section "benches/ffi_mesh_overhead.rs"
// ============================================================================
//! Criterion benchmarks for the `extern "C"` mesh API in `ffi_mesh.rs`, measured against the
//! equivalent Rust-side call on the *same* mesh, in the same process.
//!
//! What this measures, and what it does not: each `ffi*` variant calls the `extern "C"` function
//! directly from Rust. That includes everything the function itself does (null checks,
//! `catch_unwind`, status-code plumbing, the copy into the caller's buffer) and excludes the ABI
//! crossing from a separately compiled C program, which is a real but separate cost. Inside one
//! binary the optimizer can see through the boundary in places a real C caller never allows, so
//! read the ratios as a lower bound on FFI overhead. (`mid-ecs` has the same note on its own
//! `ffi_overhead` bench.)
//!
//! Run: `cargo bench -p mid-geom --bench ffi_mesh_overhead`
//!
//! GROUPS (ids are `group/variant/param` where the group sweeps a size, or `group/variant` where
//! it doesn't; `scripts/bench_mid_geom.py` reads both):
//!
//! - `ffi_mesh_lifecycle/<tris>`: `rust_create` vs `ffi_create` (make a UV sphere and drop or
//!   free it), and `rust_clone` vs `ffi_clone` (an Arc bump per column, then drop or free).
//! - `ffi_mesh_copy_positions/<tris>`: `rust_copy` (one bulk copy of the flat positions into a buffer
//!   made beforehand),
//!   `ffi_fill_only` (one call with a big enough buffer), `ffi_count_then_fill` (the documented
//!   two-call idiom), `ffi_count_only`. The count calls do not grow with the mesh.
//! - `ffi_mesh_vertex_normals/<tris>`: `rust` (compute, return a Vec) vs `ffi` (compute, copy into
//!   the caller's buffer). The ffi side does the same work and adds one copy.
//! - `ffi_mesh_triangulate/<tris>`: `rust_cold` (ear clip every face), `ffi_cold` (a fresh handle
//!   each time, so its cache is empty; freed inside the timed call, as `rust_cold` drops its result) and `ffi_cached` (the handle's cache is warm; the work left
//!   is the copy-out). The gap between `ffi_cold` and `ffi_cached` is what the cache buys.
//! - `ffi_mesh_raycast_hit/<tris>` and `ffi_mesh_raycast_miss_box/<tris>`: 256 rays, `rust`
//!   (`raycast_with` on a triangulation made beforehand) vs `ffi` (`mid_mesh_raycast`, cache
//!   warm). `miss_box` rays are rejected by the bounding box; both sides work the box out per call
//!   (one pass over the vertices), so this group is mostly that pass plus the call, not a pure
//!   call-overhead measure.
//! - `ffi_mesh_gpu_streams/<tris>`: `rust` (make the streams, drop them) vs `ffi` (make the handle,
//!   read the view, free it), and `ffi_view_only` (read the view of a handle already made).
//! - `ffi_mesh_small_calls`: single tiny calls, `rust_vert_count` vs `ffi_vert_count`,
//!   `rust_version` vs `ffi_version`, `rust_bounds_cuboid` vs `ffi_bounds_cuboid`.
//! - `ffi_instances_visible/<n>`: `rust` (`Instances::visible`) vs `ffi_fill_only` (one call, buffer
//!   sized to the list) vs `ffi_count_then_fill` (two calls; the size query does the culling too,
//!   so this variant costs about twice the work).
//! - `ffi_instances_matrices/<n>`: `rust_flat` (`matrices_flat`, which allocates), `rust_flat_into`
//!   (the same loop into a buffer made beforehand) and `ffi_copy` (writes straight into the
//!   caller's buffer). `rust_flat_into` against `ffi_copy` is the call overhead; `rust_flat` is
//!   there to show what the allocation costs.
//!
//! Every group asserts, once at setup, that its variants compute the same answer, so a variant
//! that quietly measures the wrong thing fails instead of producing a number.

use std::ffi::c_void;
use std::ptr;

use criterion::{
    black_box, criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput,
};

use mid_geom::d3::mesh::primitives;
use mid_geom::ffi::{CRay3, CAABB};
use mid_geom::ffi_mesh::*;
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

/// `(segments, rings)`: about 220, 3.9 k and 16 k triangles. The 65 k sphere is left to
/// `benches/mesh.rs`; here the point is the call, not the size.
const SPHERES: [(u32, u32); 3] = [(16, 8), (64, 32), (128, 64)];
const INSTANCES: [usize; 3] = [1_000, 10_000, 100_000];
const RAYS: usize = 256;

// ── Owning wrappers, so a handle is freed when it goes out of scope (also after a panic) ────

struct M(*mut MidMesh);
impl M {
    fn from_mesh(m: Mesh) -> Self {
        M(MidMesh::from_mesh(m))
    }
    fn get(&self) -> &MidMesh {
        // SAFETY: made by `MidMesh::from_mesh` or `mid_mesh_clone`, freed only in `drop`.
        unsafe { &*self.0 }
    }
}
impl Drop for M {
    fn drop(&mut self) {
        // SAFETY: the pointer came from this crate's constructors and is freed once.
        unsafe { mid_mesh_free(self.0) }
    }
}

struct I(*mut MidInstances);
impl Drop for I {
    fn drop(&mut self) {
        // SAFETY: as for `M`.
        unsafe { mid_instances_free(self.0) }
    }
}

struct Case {
    tris: usize,
    segments: u32,
    rings: u32,
    mesh: Mesh,
}

fn cases() -> Vec<Case> {
    SPHERES
        .iter()
        .map(|&(segments, rings)| {
            let mesh = primitives::uv_sphere(1.0, segments, rings);
            Case {
                tris: mesh.triangulate().len(),
                segments,
                rings,
                mesh,
            }
        })
        .collect()
}

fn bench_lifecycle(c: &mut Criterion) {
    let mut g = c.benchmark_group("ffi_mesh_lifecycle");
    for case in cases() {
        let handle = M::from_mesh(case.mesh.clone());
        // The ffi constructor must build the same mesh the Rust one does.
        let fresh = M(mid_mesh_new_uv_sphere(1.0, case.segments, case.rings));
        assert_eq!(fresh.get().mesh().positions(), case.mesh.positions());
        assert_eq!(fresh.get().mesh().corner_verts(), case.mesh.corner_verts());
        drop(fresh);

        g.throughput(Throughput::Elements(case.tris as u64));
        g.bench_with_input(
            BenchmarkId::new("rust_create", case.tris),
            &(case.segments, case.rings),
            |b, &(s, r)| {
                b.iter(|| {
                    drop(black_box(primitives::uv_sphere(
                        1.0,
                        black_box(s),
                        black_box(r),
                    )))
                })
            },
        );
        g.bench_with_input(
            BenchmarkId::new("ffi_create", case.tris),
            &(case.segments, case.rings),
            |b, &(s, r)| {
                b.iter(|| {
                    let h = mid_mesh_new_uv_sphere(1.0, black_box(s), black_box(r));
                    // SAFETY: `h` is the handle just made.
                    unsafe { mid_mesh_free(black_box(h)) }
                })
            },
        );
        g.bench_with_input(
            BenchmarkId::new("rust_clone", case.tris),
            &case.mesh,
            |b, m| b.iter(|| drop(black_box(m.clone()))),
        );
        g.bench_with_input(BenchmarkId::new("ffi_clone", case.tris), &handle, |b, h| {
            b.iter(|| {
                // SAFETY: `h` is a live handle; the copy is freed at once.
                unsafe { mid_mesh_free(black_box(mid_mesh_clone(black_box(h.0)))) }
            })
        });
    }
    g.finish();
}

fn bench_copy_positions(c: &mut Criterion) {
    let mut g = c.benchmark_group("ffi_mesh_copy_positions");
    for case in cases() {
        let handle = M::from_mesh(case.mesh.clone());
        let n = case.mesh.vert_count();
        let mut buf = vec![0.0f32; n * 3];

        // Same answer from both sides.
        let mut count = 0usize;
        // SAFETY: `buf` has room for `n` vertices; `count` is a valid pointer.
        let status = unsafe { mid_mesh_copy_positions(handle.0, buf.as_mut_ptr(), n, &mut count) };
        assert_eq!((status, count), (0, n));
        let expect: Vec<f32> = case.mesh.positions().iter().flatten().copied().collect();
        assert_eq!(buf, expect);

        g.throughput(Throughput::Elements(n as u64));
        g.bench_with_input(
            BenchmarkId::new("rust_copy", case.tris),
            &case.mesh,
            |b, m| {
                // One bulk copy of the flat positions, the same shape of work as the ffi side.
                let positions = m.positions();
                // SAFETY: an array of `[f32; 3]` is `3 * len` consecutive floats with no padding.
                let flat = unsafe {
                    std::slice::from_raw_parts(
                        positions.as_ptr() as *const f32,
                        positions.len() * 3,
                    )
                };
                b.iter(|| {
                    buf.copy_from_slice(black_box(flat));
                    black_box(buf.as_ptr());
                })
            },
        );
        g.bench_with_input(
            BenchmarkId::new("ffi_fill_only", case.tris),
            &handle,
            |b, h| {
                b.iter(|| {
                    let mut count = 0usize;
                    // SAFETY: `buf` has room for `n` vertices; `count` is a valid pointer.
                    let s =
                        unsafe { mid_mesh_copy_positions(h.0, buf.as_mut_ptr(), n, &mut count) };
                    black_box((s, count))
                })
            },
        );
        g.bench_with_input(
            BenchmarkId::new("ffi_count_then_fill", case.tris),
            &handle,
            |b, h| {
                b.iter(|| {
                    let mut count = 0usize;
                    // SAFETY: a NULL buffer asks only for the count; then `buf` has room for it.
                    let s = unsafe {
                        mid_mesh_copy_positions(h.0, ptr::null_mut(), 0, &mut count);
                        mid_mesh_copy_positions(h.0, buf.as_mut_ptr(), count, &mut count)
                    };
                    black_box((s, count))
                })
            },
        );
        g.bench_with_input(
            BenchmarkId::new("ffi_count_only", case.tris),
            &handle,
            |b, h| {
                b.iter(|| {
                    let mut count = 0usize;
                    // SAFETY: a NULL buffer asks only for the count.
                    let s = unsafe { mid_mesh_copy_positions(h.0, ptr::null_mut(), 0, &mut count) };
                    black_box((s, count))
                })
            },
        );
    }
    g.finish();
}

fn bench_vertex_normals(c: &mut Criterion) {
    let mut g = c.benchmark_group("ffi_mesh_vertex_normals");
    for case in cases() {
        let handle = M::from_mesh(case.mesh.clone());
        let n = case.mesh.vert_count();
        let mut buf = vec![0.0f32; n * 3];

        let mut count = 0usize;
        // SAFETY: `buf` has room for `n` vertices; `count` is a valid pointer.
        let status =
            unsafe { mid_mesh_copy_vertex_normals(handle.0, buf.as_mut_ptr(), n, &mut count) };
        assert_eq!((status, count), (0, n));
        let expect: Vec<f32> = case
            .mesh
            .vertex_normals()
            .iter()
            .flatten()
            .copied()
            .collect();
        assert_eq!(buf, expect);

        g.throughput(Throughput::Elements(n as u64));
        g.bench_with_input(BenchmarkId::new("rust", case.tris), &case.mesh, |b, m| {
            b.iter(|| black_box(m.vertex_normals()))
        });
        g.bench_with_input(BenchmarkId::new("ffi", case.tris), &handle, |b, h| {
            b.iter(|| {
                let mut count = 0usize;
                // SAFETY: as in the setup above.
                let s =
                    unsafe { mid_mesh_copy_vertex_normals(h.0, buf.as_mut_ptr(), n, &mut count) };
                black_box((s, count))
            })
        });
    }
    g.finish();
}

/// Triangulates through the ffi call and returns the triangle count; the buffers are the caller's.
fn ffi_triangulate(h: &M, verts: &mut [u32], faces: &mut [u32]) -> usize {
    let mut count = 0usize;
    // SAFETY: both buffers have room for `faces.len()` triangles (3 and 1 entries each).
    let s = unsafe {
        mid_mesh_triangulate(
            h.0,
            verts.as_mut_ptr(),
            faces.as_mut_ptr(),
            faces.len(),
            &mut count,
        )
    };
    assert_eq!(s, 0);
    count
}

fn bench_triangulate(c: &mut Criterion) {
    let mut g = c.benchmark_group("ffi_mesh_triangulate");
    for case in cases() {
        let handle = M::from_mesh(case.mesh.clone());
        let tris = case.mesh.triangulate();
        let mut verts = vec![0u32; tris.len() * 3];
        let mut faces = vec![0u32; tris.len()];

        // Same triangles from both sides: the vertex indices, in order.
        assert_eq!(ffi_triangulate(&handle, &mut verts, &mut faces), tris.len());
        assert_eq!(verts, tris.vert_indices(&case.mesh));

        g.throughput(Throughput::Elements(case.tris as u64));
        g.bench_with_input(
            BenchmarkId::new("rust_cold", case.tris),
            &case.mesh,
            |b, m| b.iter(|| black_box(m.triangulate())),
        );
        // The handle already triangulated once in the setup above, so its cache is warm.
        g.bench_with_input(
            BenchmarkId::new("ffi_cached", case.tris),
            &handle,
            |b, h| b.iter(|| black_box(ffi_triangulate(h, &mut verts, &mut faces))),
        );
        // A clone has its own, empty cache, so each routine call pays for the ear clipping.
        g.bench_with_input(BenchmarkId::new("ffi_cold", case.tris), &handle, |b, h| {
            b.iter_batched(
                // SAFETY: `h` is a live handle.
                || M(unsafe { mid_mesh_clone(h.0) }),
                // The handle is freed inside the timed routine, like `rust_cold` drops its result,
                // so neither side leaves a pile of live results behind for the allocator.
                |fresh| black_box(ffi_triangulate(&fresh, &mut verts, &mut faces)),
                BatchSize::SmallInput,
            )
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

fn ffi_cast(h: &M, r: &CRay3) -> (i32, MidMeshHit) {
    let mut hit = MidMeshHit::default();
    // SAFETY: `h` is a live handle; `r` and `hit` are valid.
    let s = unsafe { mid_mesh_raycast(h.0, r, f32::INFINITY, false, &mut hit) };
    (s, hit)
}

fn bench_raycast(c: &mut Criterion) {
    let hit_set = rays(1, |r, _| r.unit_vec() * r.range(0.0, 0.6));
    let miss_set = rays(2, |r, o| o + o.normalize() * r.range(1.0, 4.0));
    let options = RayCastOptions::default();

    for (group, set, expect_hits) in [
        ("ffi_mesh_raycast_hit", &hit_set, RAYS),
        ("ffi_mesh_raycast_miss_box", &miss_set, 0),
    ] {
        let mut g = c.benchmark_group(group);
        let c_rays: Vec<CRay3> = set.iter().map(|r| CRay3::from(*r)).collect();
        for case in cases() {
            let handle = M::from_mesh(case.mesh.clone());
            let tris = case.mesh.triangulate();

            // Same hit or miss, and the same distance, ray for ray. (The ffi side normalises the
            // direction again, so `t` can differ in the last bits but not more.)
            let mut hits = 0;
            for (ray, cray) in set.iter().zip(&c_rays) {
                let rust = case.mesh.raycast_with(&tris, *ray, options);
                let (status, got) = ffi_cast(&handle, cray);
                assert_eq!(status == 1, rust.is_some(), "hit/miss must agree");
                if let Some(h) = rust {
                    hits += 1;
                    assert!((h.t - got.t).abs() < 1e-3, "t {} vs {}", h.t, got.t);
                }
            }
            assert_eq!(
                hits, expect_hits,
                "{group}: the ray set must behave as its name says"
            );

            g.throughput(Throughput::Elements(RAYS as u64));
            g.bench_with_input(BenchmarkId::new("rust", case.tris), set, |b, set| {
                b.iter(|| {
                    let mut n = 0u32;
                    for r in set.iter() {
                        if case
                            .mesh
                            .raycast_with(&tris, black_box(*r), options)
                            .is_some()
                        {
                            n += 1;
                        }
                    }
                    black_box(n)
                })
            });
            g.bench_with_input(BenchmarkId::new("ffi", case.tris), &c_rays, |b, rays| {
                b.iter(|| {
                    let mut n = 0u32;
                    let mut hit = MidMeshHit::default();
                    for r in rays.iter() {
                        // SAFETY: `handle` is live; `r` and `hit` are valid.
                        let s = unsafe {
                            mid_mesh_raycast(handle.0, black_box(r), f32::INFINITY, false, &mut hit)
                        };
                        if s == 1 {
                            n += 1;
                        }
                    }
                    black_box(n)
                })
            });
        }
        g.finish();
    }
}

fn gpu_view(streams: *const MidGpuStreams) -> MidGpuStreamsView {
    let mut view = MidGpuStreamsView {
        id: 0,
        version: 0,
        vertex_count: 0,
        index_count: 0,
        index_size: 0,
        _reserved: 0,
        positions: ptr::null(),
        normals: ptr::null(),
        uvs: ptr::null(),
        indices: ptr::null::<c_void>(),
    };
    // SAFETY: `streams` is a live handle; `view` is valid.
    let s = unsafe { mid_gpu_streams_view(streams, &mut view) };
    assert_eq!(s, 0);
    view
}

fn bench_gpu_streams(c: &mut Criterion) {
    let mut g = c.benchmark_group("ffi_mesh_gpu_streams");
    for case in cases() {
        let handle = M::from_mesh(case.mesh.clone());

        // Same streams: sizes, index width and the whole position stream.
        let rust = case.mesh.gpu_streams();
        let mut raw: *mut MidGpuStreams = ptr::null_mut();
        // SAFETY: `handle` is live and `raw` is a valid out pointer.
        assert_eq!(unsafe { mid_mesh_gpu_streams(handle.0, &mut raw) }, 0);
        let view = gpu_view(raw);
        assert_eq!(view.vertex_count, rust.vertex_count);
        assert_eq!(view.index_count, rust.indices.len());
        assert_eq!(view.index_size as usize, rust.indices.index_size());
        // SAFETY: the view points into the snapshot, which is alive until the free below, and
        // holds `vertex_count` positions of 3 floats.
        let positions =
            unsafe { std::slice::from_raw_parts(view.positions, view.vertex_count * 3) };
        assert_eq!(positions, &rust.positions[..]);
        // SAFETY: `raw` was made by `mid_mesh_gpu_streams` and is freed once.
        unsafe { mid_gpu_streams_free(raw) };

        g.throughput(Throughput::Elements(case.tris as u64));
        g.bench_with_input(BenchmarkId::new("rust", case.tris), &case.mesh, |b, m| {
            b.iter(|| drop(black_box(m.gpu_streams())))
        });
        g.bench_with_input(BenchmarkId::new("ffi", case.tris), &handle, |b, h| {
            b.iter(|| {
                let mut raw: *mut MidGpuStreams = ptr::null_mut();
                // SAFETY: `h` is live; `raw` is valid until freed on the next line.
                let (s, view) = unsafe {
                    let s = mid_mesh_gpu_streams(h.0, &mut raw);
                    let v = gpu_view(raw);
                    mid_gpu_streams_free(raw);
                    (s, v.vertex_count)
                };
                black_box((s, view))
            })
        });

        let mut raw: *mut MidGpuStreams = ptr::null_mut();
        // SAFETY: as above.
        assert_eq!(unsafe { mid_mesh_gpu_streams(handle.0, &mut raw) }, 0);
        g.bench_with_input(
            BenchmarkId::new("ffi_view_only", case.tris),
            &raw,
            |b, &raw| b.iter(|| black_box(gpu_view(black_box(raw)).vertex_count)),
        );
        // SAFETY: freed once, after its last use.
        unsafe { mid_gpu_streams_free(raw) };
    }
    g.finish();
}

fn bench_small_calls(c: &mut Criterion) {
    let mut g = c.benchmark_group("ffi_mesh_small_calls");
    let mesh = primitives::cuboid(Vec3::new(1.0, 2.0, 3.0));
    let handle = M::from_mesh(mesh.clone());

    // SAFETY (whole block): `handle` is live; the out pointers are valid.
    unsafe {
        assert_eq!(mid_mesh_vert_count(handle.0), mesh.vert_count());
        assert_eq!(mid_mesh_version(handle.0), mesh.version());
        let mut b = CAABB::from(AABB::new(Vec3::ZERO, Vec3::ZERO));
        assert_eq!(mid_mesh_bounds(handle.0, &mut b), 1);
        let want = mesh.bounds().expect("a cuboid has bounds");
        assert_eq!(b.min.x, want.min.x);
        assert_eq!(b.max.z, want.max.z);
    }

    g.bench_function("rust_vert_count", |b| {
        b.iter(|| black_box(black_box(&mesh).vert_count()))
    });
    g.bench_function("ffi_vert_count", |b| {
        // SAFETY: `handle` is live.
        b.iter(|| black_box(unsafe { mid_mesh_vert_count(black_box(handle.0)) }))
    });
    g.bench_function("rust_version", |b| {
        b.iter(|| black_box(black_box(&mesh).version()))
    });
    g.bench_function("ffi_version", |b| {
        // SAFETY: `handle` is live.
        b.iter(|| black_box(unsafe { mid_mesh_version(black_box(handle.0)) }))
    });
    g.bench_function("rust_bounds_cuboid", |b| {
        b.iter(|| black_box(black_box(&mesh).bounds()))
    });
    g.bench_function("ffi_bounds_cuboid", |b| {
        let mut out = CAABB::from(AABB::new(Vec3::ZERO, Vec3::ZERO));
        // SAFETY: `handle` is live; `out` is valid.
        b.iter(|| black_box(unsafe { mid_mesh_bounds(black_box(handle.0), &mut out) }))
    });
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
    let c_local = CAABB::from(local);
    let view_proj = Mat4::perspective_rh(FRAC_PI_4 * 2.0, 16.0 / 9.0, 0.1, 150.0)
        * Mat4::look_at_rh(
            Vec3::new(0.0, 5.0, 120.0),
            Vec3::ZERO,
            Vec3::new(0.0, 1.0, 0.0),
        );
    let frustum = Frustum::from_mat4(&view_proj);
    // One matrix as 16 floats, the way the C side passes it.
    let vp16 = Instances::from_transforms(vec![view_proj]).matrices_flat();

    let mut visible = c.benchmark_group("ffi_instances_visible");
    for &n in &INSTANCES {
        let inst = random_instances(n);
        let flat = inst.matrices_flat();
        let mut raw: *mut MidInstances = ptr::null_mut();
        // SAFETY: `flat` holds `n` matrices; `raw` is a valid out pointer.
        assert_eq!(
            unsafe { mid_instances_from_matrices(flat.as_ptr(), n, &mut raw) },
            0
        );
        let handle = I(raw);
        let mut buf = vec![0u32; n];

        let expect = inst.visible(&local, &frustum);
        assert!(
            expect.len() > n / 20 && expect.len() < n - n / 20,
            "the view should see part of the field"
        );
        let mut count = 0usize;
        // SAFETY: `buf` has room for `n` indices; the other pointers are valid.
        let s = unsafe {
            mid_instances_visible(
                handle.0,
                &c_local,
                vp16.as_ptr(),
                buf.as_mut_ptr(),
                n,
                &mut count,
            )
        };
        assert_eq!(s, 0);
        assert_eq!(
            &buf[..count],
            &expect[..],
            "the ffi cull must pick the same instances"
        );

        visible.throughput(Throughput::Elements(n as u64));
        visible.bench_with_input(BenchmarkId::new("rust", n), &inst, |b, i| {
            b.iter(|| black_box(i.visible(black_box(&local), black_box(&frustum))))
        });
        visible.bench_with_input(BenchmarkId::new("ffi_fill_only", n), &handle, |b, h| {
            b.iter(|| {
                let mut count = 0usize;
                // SAFETY: as in the setup above.
                let s = unsafe {
                    mid_instances_visible(
                        h.0,
                        &c_local,
                        vp16.as_ptr(),
                        buf.as_mut_ptr(),
                        n,
                        &mut count,
                    )
                };
                black_box((s, count))
            })
        });
        visible.bench_with_input(
            BenchmarkId::new("ffi_count_then_fill", n),
            &handle,
            |b, h| {
                b.iter(|| {
                    let mut count = 0usize;
                    // SAFETY: the NULL call only asks for the count; then `buf` has room for it.
                    let s = unsafe {
                        mid_instances_visible(
                            h.0,
                            &c_local,
                            vp16.as_ptr(),
                            ptr::null_mut(),
                            0,
                            &mut count,
                        );
                        mid_instances_visible(
                            h.0,
                            &c_local,
                            vp16.as_ptr(),
                            buf.as_mut_ptr(),
                            count,
                            &mut count,
                        )
                    };
                    black_box((s, count))
                })
            },
        );
    }
    visible.finish();

    let mut matrices = c.benchmark_group("ffi_instances_matrices");
    for &n in &INSTANCES {
        let inst = random_instances(n);
        let flat = inst.matrices_flat();
        let mut raw: *mut MidInstances = ptr::null_mut();
        // SAFETY: `flat` holds `n` matrices; `raw` is a valid out pointer.
        assert_eq!(
            unsafe { mid_instances_from_matrices(flat.as_ptr(), n, &mut raw) },
            0
        );
        let handle = I(raw);
        let mut buf = vec![0.0f32; n * 16];

        let mut count = 0usize;
        // SAFETY: `buf` has room for `n` matrices.
        let s = unsafe { mid_instances_copy_matrices(handle.0, buf.as_mut_ptr(), n, &mut count) };
        assert_eq!((s, count), (0, n));
        assert_eq!(buf, flat, "the ffi copy must equal matrices_flat");

        matrices.throughput(Throughput::Elements(n as u64));
        matrices.bench_with_input(BenchmarkId::new("rust_flat", n), &inst, |b, i| {
            b.iter(|| black_box(i.matrices_flat()))
        });
        // The same loop the ffi side runs, into a buffer made beforehand: no allocation.
        let mut into = vec![0.0f32; n * 16];
        matrices.bench_with_input(BenchmarkId::new("rust_flat_into", n), &inst, |b, i| {
            b.iter(|| {
                for (m, d) in i.transforms().iter().zip(into.chunks_exact_mut(16)) {
                    for (c, col) in [m.x_axis, m.y_axis, m.z_axis, m.w_axis]
                        .iter()
                        .zip(d.chunks_exact_mut(4))
                    {
                        col.copy_from_slice(&[c.x, c.y, c.z, c.w]);
                    }
                }
                black_box(into.as_ptr());
            })
        });
        assert_eq!(into.len(), flat.len());
        matrices.bench_with_input(BenchmarkId::new("ffi_copy", n), &handle, |b, h| {
            b.iter(|| {
                let mut count = 0usize;
                // SAFETY: as in the setup above.
                let s =
                    unsafe { mid_instances_copy_matrices(h.0, buf.as_mut_ptr(), n, &mut count) };
                black_box((s, count))
            })
        });
    }
    matrices.finish();
}

criterion_group!(
    ffi_mesh,
    bench_lifecycle,
    bench_copy_positions,
    bench_vertex_normals,
    bench_triangulate,
    bench_raycast,
    bench_gpu_streams,
    bench_small_calls,
    bench_instances
);
criterion_main!(ffi_mesh);
