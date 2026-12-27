# Physics research: mid-physics today and the reference engines

## Overview

First written on 2026-12-24 against `mid-engine` at `6fae858`, updated on 2026-12-27 against `55f8335` (`mid-physics` unchanged since `e11de20`).
The maintainer is building Mid Engine's own physics engine, with Rapier, Avian and physx-rs as references.
This document covers what `mid-physics` does today, what still goes wrong, what the references offer, and a
check of a summary about PhysX that the maintainer shared. Jiggle and soft tissue are in
`docs/research-jiggle.md`; they stay out of gameplay physics.

Parts of this were run. `mid-math`, `mid-geom` and `mid-physics` were copied to a temporary workspace, the
optional `mint` dependency removed, and built with rustc 1.75.0. Tags: **[src]** read in source or a
manifest, **[doc]** stated by a project or author, **[run]** measured for this document, **[gap]** looked
for and not found.

## Method

| Source | Version | What was done |
|---|---|---|
| `Mid-D-Man/mid-engine` | `55f8335`, 2026-12-27 | `mid-physics` v3 built and tested; `mid-parry` and benches read |
| `erincatto/box2d` | main, 2026-12-26 | default contact settings |
| `dimforge/rapier` | `475caa3` (0.36.1) | read |
| `avianphysics/avian` | `85e3875` (0.8.0) | read |
| `EmbarkStudios/physx-rs` | `d0d571e`, 2024-02-12 | read |
| `NVIDIA-Omniverse/PhysX` | `f87feb8` | presets, headers, ovphysx README |
| `jrouwe/JoltPhysics` | `84ee17c` | README, soft bodies |
| `godotengine/godot` | `01c7835` | default physics engine |

## Where mid-physics is

[src] Version 3 (see `docs/mid-physics.md`): sphere, box and capsule colliders; a 15-axis box test with face
clipping that gives up to four contact points; two solvers behind a `ContactSolver` trait, where TGS Soft
takes real substeps and both warm start; sleep islands; and a `PhysicsWorld` with `mid_geom::DynamicBvh` as
its broadphase. It depends only on `mid-math` and `mid-geom`. All its tests pass on 1.75 [run]. `mid-editor` now runs it
with `TgsSoftSolver` and default settings [src, `mid-editor/src/physics.rs`].

The defects found at `6fae858` are fixed: boxes falling through larger floors, no bounce, stacks that never
slept, TGS Soft without substeps, and no warm starting. Checks after the fixes [run]:

| Check | Result |
|---|---|
| A box on a floor 40 m wide | rests at the right height |
| A ball with restitution 0.8 | bounces with both solvers |
| A stack of three | falls asleep |
| Two boxes edge to edge | no contact 2 cm apart, contact when overlapping |
| A tilted box dropped from 3 m | settles flat and sleeps |
| A capsule lying on the floor | rests and sleeps |
| Benchmark stack and shower scenes | nothing falls through the floor |

## Still open: tall towers

Unit boxes stacked on the floor, 10 s, TGS Soft [run]:

| Setting | 10 boxes | 15 boxes |
|---|---|---|
| Default: 4 substeps, damping ratio 1 | drifts 5 m | collapses |
| Damping ratio 10 | stands, 4 cm drift, asleep by 20 s | collapses |
| 8 substeps, 16 iterations | drifts 20 cm | drifts 1.1 m |
| Damping ratio 10 and 8 substeps | stands, 7 cm drift | stands, 2 cm drift |

Box2D uses a contact damping ratio of 10 at 30 Hz [src, `types.c`]; `mid-physics` uses 1. Raising the
default to 10 passes every test, including a new ten-box tower test. PGS loses a ten-box tower at either
setting, so TGS Soft is the solver to ship.

## Benchmarks

The earlier result that `mid-physics` beats `rapier3d` and `avian3d` was measured while boxes fell through
the floor, so it should not be used. Run `bench-vs-physics-crates` again. Correct contacts carry up to four
points per pair, so expect higher timings than before. The broadphase benchmark is unaffected. The Avian
suite is pinned to `avian3d` 0.2, well behind the current 0.8 [src].

## mid-parry

- parry 0.31.1 is vendored with `LICENSE` and `VENDOR_INFO.md`, and modified files carry change notices, as
  Apache-2.0 asks [src].
- The standard library calls newer than 1.75 that a search turns up are replaced [src]. parry itself has
  not been built on 1.75 for this document [gap].
- Its BVH was measured 2.6 times faster than `DynamicBvh` at 256 bodies and 3.5 times at 1,024
  [doc, `docs/mid-parry.md`].

## What comes next

Proposal, in order: body handles and removal, joints, continuous collision, a character controller.

Determinism: the maintainer chose server authority with client prediction [doc, `docs/mid-physics.md`].
Identical runs on one machine are already bit-identical [run].

## Reference engines

**Rapier** (study it most). Rust, Apache-2.0, 0.36.1, needs Rust 1.86 [src]. Version 0.36.0 (2026-09-24)
added soft bodies: ropes, cloth and volumes with volume preservation, shape matching and an experimental
FEM solver [src]. Best used as the behavior reference. Tests against it belong in a separate crate, outside
the 1.75 floor, as `benches/physics-vs-crates` already is.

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

## Question for the maintainer

How tall do stacks need to be in play? That decides between 4 and 8 substeps, which matters on the A13.

## Sources

- [Box2D default contact settings](https://raw.githubusercontent.com/erincatto/box2d/main/src/types.c)
- [UnhobbleX](https://github.com/villevu/UnhobbleX)
- [Rapier](https://github.com/dimforge/rapier), [Avian](https://github.com/avianphysics/avian),
  [physx-rs](https://github.com/EmbarkStudios/physx-rs), [PhysX](https://github.com/NVIDIA-Omniverse/PhysX),
  [Jolt](https://github.com/jrouwe/JoltPhysics)
- [Vertex Block Descent](https://arxiv.org/html/2403.06321v3)
- [Augmented Vertex Block Descent](https://graphics.cs.utah.edu/research/projects/avbd)
