# mid-geom

Geometry for the engine: shapes, intersection tests, raycasting, planes and
frustum culling, transforms, and polygon meshes. CPU data only; depends on
`mid-math`.

**Status:** shapes, raycasting and frustum culling are built. The mesh module
(`d3/mesh/`) is built and tested in a sandbox; its CI workflow has not run yet.
Full details are in `docs/mid-geom.md`.

## Meshes

A `Mesh` is stored the way Blender stores one: flat arrays of positions, edges,
face offsets and corner vertices, plus named attribute columns on the vertex,
edge, face and corner domains. Faces can be n-gons. Columns are shared
copy-on-write, so cloning a mesh copies nothing until one of them is written.

- **Normals** per face, vertex (angle-weighted) and corner (flat on `sharp_face`
  faces), **bounds**, **ear-clipping triangulation**, and **primitive
  generators**: grid, plane, cuboid, UV sphere, capsule, cylinder.
- **Ray against mesh**: Moller-Trumbore over every triangle, with back-face
  culling, a distance limit and barycentric coordinates in the hit.
- **`Instances`**: a transform list with per-instance attribute columns,
  frustum culling and a flat matrix stream, for drawing one mesh many times.
- **GPU streams**: `Mesh::gpu_streams()` gives positions, normals, uvs and a
  16-bit or 32-bit index list, merging corners that agree.
- **Id and version** on meshes and instance lists, so a renderer knows what to
  upload again.

Drawing is not here: the draw calls (a `DrawMesh` and `DrawMeshInstanced`
equivalent) belong to a future render crate, which reads these types.

```rust,ignore
use mid_geom::d3::mesh::primitives::uv_sphere;
use mid_geom::{Instances, RayCastOptions};

let sphere = uv_sphere(1.0, 32, 16);
let tris = sphere.triangulate();
let hit = sphere.raycast_with(&tris, ray, RayCastOptions::default());

let instances = Instances::from_transforms(transforms);
let visible = instances.visible(&sphere.bounds().unwrap(), &frustum);
```
