# Vendored Source: `vendor/parry`

| Field | Value |
|---|---|
| Upstream URL | https://github.com/dimforge/parry |
| Requested Ref | `master` |
| Resolved Commit | `b3c3584ce9be9bf6edb821fd7548b817087131ff` |
| Source Subpath | `.` |
| Vendored At (UTC) | `2026-12-24T15:58:08Z` |
| Files Copied | 446 |
| `.rs` Files / Total Lines | 430 / 90,863 |
| `unsafe` Occurrences | 28 |
| Stripped `.yml`/`.yaml` | 0 |
| License Files Preserved | LICENSE |

## Detected Upstream `Cargo.toml` Metadata
- `version` = `0.31.1` (from `Cargo.toml`)
- `edition` = `2021` (from `Cargo.toml`)
- `license` = `Apache-2.0` (from `Cargo.toml`)

## `unsafe` Audit (first 40 occurrences)

```text
crates/parry3d/benches/common/macros.rs:30: unsafe {
crates/parry3d/benches/common/macros.rs:53: unsafe {
crates/parry3d/benches/common/macros.rs:73: unsafe {
src/partitioning/bvh/bvh_insert.rs:308: unsafe impl Sync for NodesPtr {}
src/partitioning/bvh/bvh_insert.rs:323: let wide = unsafe { &mut *nodes.0.add(wide_id) };
src/partitioning/bvh/bvh_refit.rs:18: unsafe impl Send for RefitPtrs {}
src/partitioning/bvh/bvh_refit.rs:20: unsafe impl Sync for RefitPtrs {}
src/partitioning/bvh/bvh_refit.rs:274: let target = unsafe { &mut *ptrs.target };
src/partitioning/bvh/bvh_refit.rs:295: let target = unsafe { &mut *ptrs.target };
src/partitioning/bvh/bvh_refit.rs:344: let target = unsafe { &mut *ptrs.target };
src/partitioning/bvh/bvh_refit.rs:345: let leaf_data = unsafe { &mut *ptrs.leaf_data };
src/partitioning/bvh/bvh_refit.rs:346: let parents = unsafe { &mut *ptrs.parents };
src/partitioning/bvh/bvh_refit.rs:369: let target = unsafe { &mut *ptrs.target };
src/partitioning/bvh/bvh_refit.rs:370: let leaf_data = unsafe { &mut *ptrs.leaf_data };
src/partitioning/bvh/bvh_refit.rs:393: let target = unsafe { &mut *ptrs.target };
src/partitioning/bvh/bvh_refit.rs:394: let leaf_data = unsafe { &mut *ptrs.leaf_data };
src/partitioning/bvh/bvh_refit.rs:420: let target = unsafe { &mut *ptrs.target };
src/partitioning/bvh/bvh_refit.rs:421: let parents = unsafe { &mut *ptrs.parents };
src/partitioning/bvh/bvh_tree.rs:431: /// - The `#[repr(C)]` ensures predictable layout for unsafe optimizations
src/partitioning/bvh/bvh_tree.rs:613: unsafe { core::mem::transmute(self) }
src/shape/polyline.rs:744: unsafe {
src/shape/segment.rs:214: unsafe { mem::transmute(arr) }
src/shape/tetrahedron.rs:356: unsafe { mem::transmute(arr) }
src/shape/triangle.rs:206: unsafe { mem::transmute(arr) }
src/shape/triangle.rs:212: unsafe { mem::transmute(self) }
src/shape/trimesh.rs:1241: unsafe {
src/utils/as_bytes.rs:17: unsafe {
src/utils/sorted_pair.rs:148: unsafe { mem::transmute(self) }
```

Note: Per Mid Engine guidelines, keep `unsafe` only where justified, document each block with `// SAFETY:`, and gate optional unsafe optimizations behind a Cargo feature with a safe fallback.
