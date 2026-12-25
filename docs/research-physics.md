# Physics research: mid-physics today, what to fix first, and the reference engines

## Overview

Written on 2026-12-24 against `mid-engine` at `6fae858`. The maintainer is building Mid Engine's own
physics engine, with Rapier, Avian and physx-rs as references. This document covers what `mid-physics`
does today, including defects found while writing it, what the references offer, and a check of a summary
about PhysX that the maintainer shared. Jiggle and soft tissue are in `docs/research-jiggle.md`;
`docs/mid-physics.md` already records that they stay out of gameplay physics.

Parts of this were run. `mid-math`, `mid-geom` and `mid-physics` were copied to a temporary workspace,
the optional `mint` dependency removed, and built with rustc 1.75.0. Tags: **[src]** read in source or a
manifest, **[doc]** stated by a project or author, **[run]** measured for this document, **[gap]** looked
for and not found.

## Method

| Source | Version | What was done |
|---|---|---|
| `Mid-D-Man/mid-engine` | `6fae858`, 2026-12-24 | `mid-physics`, `mid-geom`, `mid-parry` and benches read; physics run |
| `dimforge/rapier` | `475caa3` (0.36.1) | read |
| `avianphysics/avian` | `85e3875` (0.8.0) | read |
| `EmbarkStudios/physx-rs` | `d0d571e`, 2024-02-12 | read |
| `NVIDIA-Omniverse/PhysX` | `f87feb8` | presets, headers, ovphysx README |
| `jrouwe/JoltPhysics` | `84ee17c` | README, soft bodies |
| `godotengine/godot` | `01c7835` | default physics engine |

## Where mid-physics is

[src] A rigid-body core with sphere, box and capsule colliders, contact generation, two solvers behind a
`ContactSolver` trait, sleeping, and a `PhysicsWorld` that uses `mid_geom::DynamicBvh` for the broadphase.
It depends only on `mid-math` and `mid-geom`. Its 7 existing tests pass on 1.75 [run].

## Defects to fix first

Three new tests in `crates/mid-physics/tests/behaviour.rs` fail [run]. They are marked ignored so CI stays
green.

| Defect | What happens | Cause [src] |
|---|---|---|
| A box on a larger floor falls through it | a box on a floor 40 m wide ends at y = -105 after 5 s | `obb_obb_sat` puts its single contact point midway between a corner of each box. Here that is about 10 m away from the box in x and z. |
| Nothing bounces | a ball with restitution 0.8, released at y = 3, rises back only to y = 0.58 (rest is 0.50) | Both solvers recompute restitution from the current velocity on every iteration, so later iterations remove the bounce. |
| A stack of three never sleeps | woken 165 times in 60 s | `wake()` resets the timer whenever an awake body touches a sleeping one, so neighbours take turns. Connected bodies need to sleep together (islands). |

Found by reading, not yet tested [src]:

- **"TGS Soft" does not substep.** The substep loop never integrates positions or updates penetration, and
  the position step runs once with the full step. The soft-contact coefficients are computed for a quarter
  step but applied over a whole one. Today it behaves as PGS with soft constraints, so a TGS against PGS
  comparison does not mean much yet.
- **No warm starting.** Both solvers clear their accumulated impulses every step. Stacks need the previous
  step's impulses, matched by feature id.
- **Six of fifteen axes.** The box test checks face axes only, so boxes separated along an edge pair can
  report contact.
- **No removal.** Bodies cannot be removed, and ids are plain indices.

## The step benchmarks need to be run again

`docs/mid-parry.md` records that `mid-physics` beats `rapier3d` and `avian3d` on stacks and 64-body
showers. Running the benchmark's own scene builders [run]:

- Stack: 2 of 6 boxes are below the floor at tick 60, which is the length of the benchmark, and all 6 by
  tick 300.
- Showers of 64 and 256: every box has fallen through the floor by tick 300.

So those timings compare broken contacts with working ones and should not be used either way. The
broadphase benchmark is separate and unaffected. The Avian suite is also pinned to `avian3d` 0.2, well
behind the current 0.8 [src].

## Fixing the contacts

Proposal, two routes:

1. **Clipping in `mid-physics`.** Pick the face most aligned with the normal, clip the other box's nearest
   face against it, keep up to four points with stable feature ids, and add the nine edge axes. No new
   dependency.
2. **The vendored parry.** Its cuboid manifold code already does this. It needs the `glamx` to `mid-math`
   seam, and it raises the Rust floor: parry uses `Option::is_none_or` (Rust 1.82) in three places [src],
   and there may be newer features elsewhere.

Then, in order: warm starting; real substeps (integrate and refresh separations each substep, add a relax
pass, apply restitution once from the pre-solve velocity); islands and sleeping; handles and removal;
joints; continuous collision; a character controller.

Determinism: the integrator uses only arithmetic and square roots [src], which is a good start. Keep trig
and other math library calls out of the step, keep pair order stable, and treat a 32-bit NEON float path
as different math, since it flushes denormals.

## mid-parry

- parry 0.31.1 is vendored with `LICENSE` and `VENDOR_INFO.md` kept [src]. Apache-2.0 also asks that
  modified files say they were changed; start doing that with the `glamx` swap.
- Its BVH was measured 2.6 times faster than `DynamicBvh` at 256 bodies and 3.5 times at 1,024
  [doc, `docs/mid-parry.md`].
- Making it a workspace member brings the Rust floor question above with it.

## Reference engines

**Rapier** (study it most). Rust, Apache-2.0, 0.36.1, needs Rust 1.86 [src]. Version 0.36.0 (2026-09-24)
added soft bodies: ropes, cloth and volumes with volume preservation, shape matching and an experimental
FEM solver [src]. Best used as the behavior reference. Tests against it belong in a separate crate, outside
the 1.75 floor, as the existing `benches/physics-vs-crates` crate already does.

**Avian.** Physics written as Bevy ECS systems, 0.8.0 on Bevy 0.20 [src]. Contacts use an impulse-based
solver and joints use XPBD [src]. No soft bodies found [gap]. Useful for how physics maps onto components
and a substep schedule.

**physx-rs.** Rust bindings to PhysX 5.1. Last commit 2024-02-12; its README lists Rapier as the
alternative [src].

**PhysX 5**, underneath physx-rs [src]:

- Public build presets exist for Windows x64, Linux x64 and Linux ARM64 only. Nothing for Android, iOS or
  macOS.
- The CPU dispatcher runs the simulation step. Scene queries are safe to call from several threads but run
  on the thread that calls them.
- Soft bodies and cloth (deformable volumes and surfaces) run on the GPU only.

**Jolt.** C++, MIT, multicore, deterministic when configured for it, used in *Horizon Forbidden West*
[doc]; Godot's default for new 3D projects [src]. Builds for 32-bit ARM Android, without SIMD there [doc].
Its soft bodies have compliance, long range attachments and skinned constraints [src].

## The PhysX summary, checked

| Claim | Verdict |
|---|---|
| UnhobbleX patches old games and is not a library | True. It multithreads CPU PhysX in certain classic PC games. |
| PhysX 5 multithreads on any CPU without NVIDIA hardware | True for the simulation step. |
| It scales on Windows, Linux, macOS, mobile and consoles | Not backed by the public repository, which has Windows and Linux presets only. |
| Raycasts and character controllers scale with the dispatcher | No. They run on the calling thread. |
| GPU features are optional extras | True, but soft bodies and cloth are among them. |
| BSD-3, with Apache-2.0 on ovphysx | True. ovphysx is a pre-release USD simulation library, not a game runtime. |
| Jolt is MIT, multicore, deterministic, used in Godot | True. |

## Newer solvers to watch

Vertex Block Descent (2024) and Augmented VBD (2025) stay stable with large steps and very stiff
constraints [doc]. Published results run on GPUs, so they are not a first choice for the phone's CPU.

## Questions for the maintainer

1. Contacts: write clipping in `mid-physics`, or wire up parry's?
2. Does multiplayer need bit-exact results across platforms, or a server that decides with clients
   predicting?

## Sources

- [UnhobbleX](https://github.com/villevu/UnhobbleX)
- [Rapier](https://github.com/dimforge/rapier), [Avian](https://github.com/avianphysics/avian),
  [physx-rs](https://github.com/EmbarkStudios/physx-rs), [PhysX](https://github.com/NVIDIA-Omniverse/PhysX),
  [Jolt](https://github.com/jrouwe/JoltPhysics)
- [Vertex Block Descent](https://arxiv.org/html/2403.06321v3)
- [Augmented Vertex Block Descent](https://graphics.cs.utah.edu/research/projects/avbd)
