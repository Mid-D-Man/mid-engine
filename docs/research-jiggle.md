# Jiggle physics research: secondary motion, soft tissue and neural deformers

## Overview

Written on 2026-12-24. The maintainer has a working package, AllThingsJiggle
(`MidManStudio/unity-chem-sim`), and wants it much broader: soft tissue, muscle, cloth and hair, for 2D,
2.5D and 3D stylized games. 3D muscle and soft-tissue bulge comes first.

Direction agreed in discussion: grow the shared Rust core, `jiggle_core`, and have both Unity and Mid
Engine use it. `docs/mid-physics.md` already records that it runs on the client only, outside
deterministic gameplay physics. The crate still lives in `unity-chem-sim`.

This document reads the package, runs its Rust core, checks two technique summaries the maintainer shared,
and covers neural deformers, including where training data comes from and how to train in Rust. Tags:
**[src]** read in source, **[doc]** stated by a project or author, **[run]** measured for this document,
**[gap]** looked for and not found.

## Method

| Source | Version | What was read |
|---|---|---|
| `unity-chem-sim` | `ba8343d`, 2026-12-24 (jiggle unchanged since `735409e`) | AllThingsJiggle 0.6.1, its docs, `rust_lib/jiggle_core` |
| `midman-ai` | `53fd487`, 2026-12-23 | tensor, nn and optim crates, train workflow |
| `JoltPhysics` | `84ee17c` | soft bodies |
| Web | read 2026-12-23 and 24 | see Sources |

Run: `jiggle_core` was copied to a temporary directory, its benches removed from the manifest, and tested
with `cargo test --release` on rustc 1.75.0. All tests passed [run]. The harness below used it unchanged.

## What exists

[src]

- Bone chains with Verlet integration, a pull toward the animated pose, angle limits, drag, gravity, a
  root spring and two-way mass coupling.
- Colliders (sphere, capsule, box, plane, inside sphere), body colliders fitted from a humanoid, force
  fields and impulses.
- Level of detail by distance and camera, sleeping, presets (hair, tail, ear, chest, horn, wing).
- A lattice that deforms unskinned meshes.
- Three backends over the same buffers (Burst jobs, Rust over a C ABI, managed C#) with parity tests.
- `jiggle_core` has no dependencies, builds on Rust 1.75 and exposes a C ABI, so it already meets Mid
  Engine's crate rules.

The package README says nothing has run inside Unity yet [doc]. The maintainer's 2010 MacBook cannot run
the editor: Unity 2022.3 needs a Metal-capable GPU on macOS [doc].

## Finding: stiffness changes with the step rate

Setup [run]: a chain of three 0.15 m bones with preset values copied from `JigglePresets.cs`, angle-limit
softening 0.3 for all three, no colliders, 8 s per run. Sag is how far the tip rests from the pose. Swing
is the largest distance while the anchor sways 0.15 m for 2 s.

| Preset | Measure (m) | 60 Hz | 30 Hz | 30 Hz with rescale |
|---|---|---|---|---|
| hair | sag | 0.153 | 0.158 | 0.153 |
| hair | swing | 0.181 | 0.183 | 0.175 |
| tail | sag | 0.275 | 0.388 | 0.320 |
| tail | swing | 0.359 | 0.466 | 0.418 |
| chest | sag | 0.023 | 0.091 | 0.047 |
| chest | swing | 0.181 | 0.251 | 0.239 |

Why: the pull toward the pose is a position correction applied once per step inside Verlet integration.
For one free bone the resting sag is `g dt^2 (1 - k) / k`, where `k` is the per-step stiffness, so twice
the step length is about four times the sag. Hair hides this because its angle limit caps the droop. The
chest shows it in full.

The default fixed 60 Hz step behaves the same at any frame rate. The problem appears when the step rate is
lowered, which is the obvious saving on a phone or for distant characters.

The rescale used, applied to each per-step value (angle, length and root):

```text
r  = (60 / hz)^2
k' = r * k / (1 - k + r * k)
```

This is XPBD compliance with unit weight. It fixes a free bone. It only halved the chest's extra sag
because the coupling pass is also per step. XPBD compliance on both passes is the proper fix.

## Gaps for soft tissue, in order

1. The Unity layer has never run. GameCI in GitHub Actions can run it without a local editor.
2. Only rotations are written, so bones never move or stretch on screen. A chest can swing but not bounce
   or squash. Add translation, with a scale of `s` along the bone and `1 / sqrt(s)` across it to keep
   volume.
3. The lattice handles unskinned meshes only, so skinned characters get no soft tissue.
4. The lattice is a tree of particles rooted at its middle control point, with nothing preserving volume
   [src]. Lattice shape matching (FastLSM, Rivers and James, 2007) on the same grid would fix both.
5. The step-rate finding above.
6. Chains do not collide with each other [gap].
7. Lattices test no colliders [doc].
8. No muscle activation.

## Design for skinned soft tissue

Proposal. Each frame:

1. Animation pose.
2. Muscle activation: joint angles drive morph weights and helper bone scale.
3. Soft solve in bone space with a shape-matched lattice or an XPBD cage. Each particle may move at most a
   painted distance from its skinned position, and a backstop sphere stops it sinking into the body (the
   idea behind Jolt's skinned constraint). Capsules collide.
4. Offsets applied to bind-pose vertices, before skinning.
5. Skinning, then drawing.

Applying offsets before skinning makes them rotate with the body, and keeps a learned corrector from
having to learn every orientation.

Cloth and hair use XPBD strands and grids with long range attachments, with Cosserat rods for hair later.
2D and 2.5D use cages and lattices driven by a few points; Spine's physics constraints and the VRM spring
bone specification are worth reading (not read here).

## Techniques

| Technique | Gives | Notes |
|---|---|---|
| Spring bones | bounce on bone-driven parts | exists |
| Volume-preserving stretch | meatier bounce | small change |
| Shape matching, FastLSM | stable soft volume | cheap and stable |
| XPBD with many small substeps | cloth and soft bodies | stiffness does not depend on step rate |
| VBD, Augmented VBD | very stiff or coupled bodies | published results run on GPUs |
| Complementary dynamics | adds only motion the rig cannot make | the skinning-eigenmode version runs in real time without training |
| SDF or capsule colliders | cheap contact | blended or warped SDFs are not exact distances |
| Pose-space correctives | bulge on flex | no lag, so no jiggle |

## The two summaries, checked

| Claim | Verdict |
|---|---|
| SDFs give exact distances, so collision is free | Not after smooth blending or warping. |
| Soft bodies are slow because of thousands of vertices | Simulate a coarse cage and let the render mesh follow. |
| Pose-space deformation gets 80% of the way | No basis for the figure, and it gives bulge without lag. |
| Add the learned offsets on top of skinning | Apply them before skinning, in bind space. |
| Different materials need different solvers | Agreed. |
| Bone jiggle needs volume preservation | Agreed; this package cannot do it yet. |
| XPBD stiffness does not depend on step rate | Agreed, and it is the fix above. |
| Learned deformers correct a classical solve rather than replace it | Agreed. |

## Neural deformers

Two different things share the name.

**Pose to shape.** Unreal's ML Deformer Neural Morph Model takes bone rotations and animation curves and
outputs morph target weights on the CPU [doc]. Epic recommends at least 3,000 and preferably 7,500 training
frames. With no velocity input it learns bulge, not jiggle.

**State to state.** Subspace Neural Physics (Holden and others, 2019) compresses the mesh with PCA and
predicts the next state from previous ones and outside objects, 300 to 5,000 times faster than
conventional simulation [doc]. This one produces jiggle.

Size: 60 inputs, two layers of 128 and 64 outputs is about 33,000 parameters. A 30 million budget is far
above what either kind needs.

## Training data

A motion dataset does not contain the deformation of a particular character. The targets come from
simulating that character's own mesh; the motion data only supplies poses.

| Motion source | Licence | Usable for a commercial game |
|---|---|---|
| [CMU motion capture](http://mocap.cs.cmu.edu/), [BVH conversion](https://github.com/Shriinivas/cmubvh/blob/main/READMEFIRST.txt) | free for research and commercial use; do not resell the data itself | yes |
| [100STYLE](https://ianxmason.github.io/100style) | CC BY 4.0, credit the author | yes |
| Own animations and procedural motion | the maintainer's | yes |
| [LaFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) | CC BY-NC-ND 4.0 | no |
| [AMASS](https://amass.is.tue.mpg.de/license.html), [Dyna](https://dyna.is.tue.mpg.de/license.html) and the SMPL family | non-commercial; training networks for commercial use is forbidden | no |
| Mixamo | [Adobe's terms](https://wwwimages2.adobe.com/content/dam/cc/en/legal/servicetou/Mixamo-Addl-Terms-en_US-20210623.pdf) forbid using it to train machine learning | no |

Licences were checked on 2026-12-24. Check them again before shipping. Some re-packaged copies of CMU add
non-commercial terms, so take the original or the BVH conversion linked above.

## Training in Rust, without Python

1. Motion: BVH files from CMU or 100STYLE (plain text, easy to parse), plus procedural motion: random
   joint targets within limits, sudden starts and stops, drops and hits.
2. Retarget to the character's skeleton.
3. Simulate offline at high quality, with many substeps and a finer cage. The network can only be as good
   as this simulation.
4. Record per frame the joint rotations in 6D form (which has no quaternion sign flips), their changes,
   and the mesh offsets in bind space.
5. Compress the offsets to 32 to 128 numbers with PCA (power iteration is enough) or a linear autoencoder,
   which spans the same subspace.
6. Hold out whole clips for testing, not random frames.
7. Train with `midman-ai`: `midman-tensor` has matrix products, broadcasting add, SiLU, subtraction and
   mean, which is enough for an MLP with a squared-error loss; `midman-optim` has AdamW;
   `midman-checkpoint` writes safetensors [src].
8. Run it in `jiggle_core`: a forward pass and a basis product with no dependencies. Clamp inputs, and fall
   back to plain skinning on NaN.

Machines: `midman-ai` checks for AVX at run time and falls back to scalar code [src], so the 2010 MacBook
can train, only slower. Its train workflow allows 6 hours per job [src], which should be plenty at this
size, and the dataset can be generated in CI too.

Size of the data: 7,500 frames at 60 fps is about two minutes of motion. Raw offsets for a 3,000-vertex
region come to about 270 MB; compressed to 64 numbers per frame, about 2 MB.

Limits: one model per character and rig, weak outside the motion it saw, and collisions still need a
classical pass afterwards.

## Order of work

Proposal.

1. Run the Unity layer in CI.
2. Translation and volume-preserving scale output.
3. Step-rate-independent stiffness and coupling.
4. Shape-matched lattice on skinned meshes, in bind space, with painted distance and backstop.
5. Muscle activation.
6. A neural corrector, last.

## Questions for the maintainer

1. Where should the first soft-tissue character be tested: the Unity Jiggle Lab, or a Mid Engine scene
   once meshes load?
2. Do 2D and 2.5D need their own milestone, or do they follow 3D soft tissue?

## Sources

- [Unity 2022.3 system requirements](https://docs.unity3d.com/2022.3/Documentation/Manual/system-requirements.html)
- [Unreal ML Deformer framework](https://dev.epicgames.com/documentation/en-us/unreal-engine/ml-deformer-framework-in-unreal-engine)
- [Ubisoft La Forge on data-driven physics](https://montreal.ubisoft.com/en/ubisoft-la-forge-produces-a-data-driven-physics-simulation-based-on-machine-learning/)
  and the [Subspace Neural Physics paper](https://www.theorangeduck.com/media/uploads/other_stuff/deep-cloth-paper.pdf)
- [Fast Complementary Dynamics via Skinning Eigenmodes](https://www.arxiv.org/abs/2303.11886)
- [Augmented Vertex Block Descent](https://graphics.cs.utah.edu/research/projects/avbd)
- [Smooth minimum and SDF bounds, Inigo Quilez](https://iquilezles.org/articles/smin)
- Dataset licences are linked in the table above.
