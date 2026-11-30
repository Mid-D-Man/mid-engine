# Goal: `mid-camera`, a camera layer on top of `mid-math`

Status: **on the list, not started** (Decision 20 in `docs/roadmap.md`). The maintainer noticed on 2026-11-28
that `mid-camera` was never built and asked for it as a separate package, the thing Cinemachine is for Unity,
using the camera code `mid-math` already has and adding its own convenience layer on top. Nothing is designed
yet; section 3 is a sketch to start the design from. Evidence tags: **[src]** read in this repository,
**[doc]** stated in a document of this repository, *reasoned* follows from what was read. Statements about
Cinemachine are from general knowledge of the package and were not checked against its source here.

## 1. What exists

`mid-math` has camera math and no camera object [src, `crates/mid-math/src/camera` and `f32/mat4_projection.rs`]:

| Piece | What it gives |
|---|---|
| `Mat4` view and projection | `look_at`, `look_to`, `perspective`, `ortho` and off-axis `frustum`, right and left handed, with the `_gl` depth-range variants |
| `projection.rs` | infinite and reversed-Z perspective, `perspective_decompose` (back to fov, aspect, near, far), `perspective_resize` |
| `frustum.rs` | `Frustum` from a view-projection matrix, tests of a point, a sphere and a box with a visibility result, the world corners, center and bounds of a frustum |
| `ray.rs` | `unproject`, `unproject_separate`, `picking_ray` |
| `csm.rs` | cascaded shadow map split depths and the corners of each sub-frustum |

So a program can build the matrices, cull and pick today. What it has to write itself is everything above that: a
camera that has a position, a target and settings, that follows something, that is blended with another camera,
that shakes, that stays inside an area.

The transform side is there too: `mid-ecs` has local and global transforms and a hierarchy
[doc, `docs/mid-ecs-transform.md`, `docs/mid-ecs-hierarchy.md`]. `mid-app` gives a schedule to run the
camera update in [doc, `docs/mid-app.md`].

Earlier decisions already leave room for it. `docs/roadmap.md` lists `mid-camera` as not started, and Decision 4
kept camera math inside `mid-math` until a crate on the other side of the boundary exists and a reason to split
appears [doc]. `mid-camera` is that crate. It does not move the math out of `mid-math`; it uses it.

## 2. What the Cinemachine shape is (general knowledge)

Cinemachine is a layer above Unity's plain `Camera`. Its parts, as far as the maintainer's comparison goes:

- **One real camera, many virtual ones.** A brain drives the one real camera from whichever virtual camera has the
  highest priority, and blends between virtual cameras when that changes, with a chosen curve and time.
- **Body and aim as separate behaviors.** How the camera moves (follow a target at an offset, orbit, ride a
  track, keep a third-person distance) and where it looks (look at a target, keep it framed at a screen position
  with a dead zone and a soft zone, aim with the mouse) are separate components, each with damping.
- **Targets and groups.** A camera follows one target, or the bounds of a group of them.
- **Noise and impulses.** Handheld-style noise, and shakes triggered by events with a direction and decay.
- **Constraints.** Keeping the camera inside a volume, and pulling it in front of things that block the view.
- **Selection logic.** A camera that picks among children by game state or by which has a clear shot.
- **Authoring.** Tracks and a timeline to cut and blend cameras in a sequence.

## 3. A sketch of `mid-camera` (proposal)

- **A separate crate that depends on `mid-math`,** and on nothing heavier for its core. The math of following,
  damping, framing, blending, noise and shake is plain functions on `Vec3`, `Quat` and `Mat4`, so it runs with no
  ECS, in the raylib-shaped use of `docs/goal-raylib-shape.md` (R0, a program that owns its loop) as well as in
  the editor.
- **An optional layer for `mid-ecs` and `mid-app`,** behind a feature: components for a camera, a virtual camera,
  a target and a brain, and a system that runs after transforms propagate. The core stays usable without it.
- **First pieces, in the order a game needs them:** a `Camera` value (projection kind, fov or size, near, far,
  aspect, viewport) that produces the matrices of `mid-math`; follow and look-at with damping; a brain with
  priority and blends; framing with a dead zone; orbit and free look; noise and impulse; a confiner and a simple
  obstruction pull-in. Tracks, group framing and a sequence timeline come after.
- **C API like the other crates.** Plain functions over plain structs, the same as the rest of the workspace,
  since every crate is meant to be FFI-compatible [doc, `README.md`].
- **The editor's viewport camera.** The orbit camera the editor already needs for the viewport (M3 of the engine
  app plan [doc, `docs/roadmap.md`]) is the first user and a first test of the design; whether it is rebuilt on
  `mid-camera` or stays separate is a question for then.

## 4. Questions for the maintainer

| # | Question, in plain words | Default taken here |
|---|---|---|
| 1 | Should the core of `mid-camera` work with no ECS at all, with the `mid-ecs` layer as an optional feature? | Yes |
| 2 | Is the editor's orbit camera the first piece, or does `mid-camera` start from the follow and blend pieces a game needs? | Start from the game pieces; the orbit camera is one behavior among them |
| 3 | Should camera shake and impulses be part of the first version? | Not in the first version |
| 4 | Where does `mid-camera` come in the build order, before or after the CPU backend and the raylib-shaped window layer? | After the UI slices already planned; no date |

## 5. What this does not change

`mid-math` keeps its camera math and its tests. The order of A1 to A12 is unchanged. Nothing here is built.

## Sources

Read for this document: `crates/mid-math/src/camera/*.rs`, `crates/mid-ecs/src/transform.rs` (existence only),
`docs/roadmap.md` (the crate table, Decision 4), `docs/mid-ecs-transform.md` and `docs/mid-ecs-hierarchy.md` by
name, and `docs/goal-raylib-shape.md`.
