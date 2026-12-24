# Rendering research: a pluggable pipeline that holds a stylized look on a Galaxy A13

## Overview

Research and proposal for Mid Engine's renderer, written on 2026-12-24. Nothing here is decided. It feeds
Decision 12, step 2 (`docs/roadmap.md`) and A11 (`docs/mid-ui-roadmap.md`).

The maintainer's goals:

1. Not tied to one art direction: 2D, 2.5D and 3D, toon or physically based.
2. Users can plug in their own pipeline.
3. Able to carry a character look like *Silver Palace*'s.
4. Fast on weak hardware, with the maintainer's Galaxy A13 4G as the reference.

Short answer: the character look appears to be within reach on the A13. *Silver Palace* the game is not,
and the reason is its world technology and content budget more than its toon shading. That is reasoning,
not a measurement.

This is reading, not measuring. Nothing was built, run or benchmarked for this document. Tags:
**[src]** read in source or a manifest, **[doc]** stated by the project, vendor or author, **[report]**
press, talk write-up or community post, **[gap]** looked for and not found.

## Method

| Source | Version | What was read |
|---|---|---|
| `Mid-D-Man/mid-engine` | `a6fe59b`, 2026-12-23 | roadmap, mid-ui-roadmap A11, mid-editor timings, mid-geom, research-ui-text |
| `bevyengine/bevy` (0.20.0-dev) | `10bb771`, 2026-12-22 | render schedules, post processing, `GpuArrayBuffer` |
| `godotengine/godot` (4.9-dev) | `01c7835`, 2026-12-21 | mobile renderer, stencil outline preset, spring bones |
| `wgpu` | 31.0 | `TextureUsages`, crate index |
| `rust-lang/rust` | master | the two 32-bit ARM Android target specs |
| Web | read 2026-12-23 and 24 | see Sources |

Not read: any technical talk or source from the *Silver Palace* studio (none was found), the Zhihu
rendering breakdown (the site blocks automated access), and the slides of the Endfield talk.

## The target device

| Item | Value |
|---|---|
| Chip | Exynos 850 [doc, `docs/mid-engine-app.md`] |
| CPU | 8 x Cortex-A55, no large cores [report] |
| GPU | Mali-G52 with one core [doc], listed near 820 MHz [report, listings vary] |
| Screen | 1080 x 2408 [doc] |
| Userspace | 32-bit, `armeabi-v7a` only [doc] |

A cycle budget is the GPU clock divided by pixels per second. At 820 MHz:

| 3D resolution | 30 fps | 60 fps |
|---|---|---|
| 1080 x 2408 (native) | about 10 cycles per pixel | about 5 |
| 720 x 1605 | about 24 | about 12 |

Vertices, fragments, overdraw and post-processing all share that one core. Proposal: the low tier draws
3D at 720 wide, UI at native resolution, at 30 fps.

## The reference games

### Silver Palace

- Released 2026-12-14 on PC, PS5, iOS and Android, built on Unreal Engine 5 [report].
- Uses Nanite for detailed architecture and MegaLights for many shadowed lights [report, the producer at
  the launch showcase].
- Faces use SDF toon shadows; fabric, metal and props use physically based materials [report, a developer
  interview as covered by 17173 on 2026-12-21].
- In the second beta one player measured about 50 fps at 2K, balanced settings, on an RTX 4070 Super. A
  community unpack counted about 425,000 polygons for one 5-star character, including a carriage and other
  parts [report].

### Arknights: Endfield, the closer blueprint

From write-ups of a Unite Seoul 2026 talk by Hypergryph's senior tech director [report]:

- Unity underneath, with an own ECS, an own C++ render pipeline and render graph, and a Vulkan-like
  device abstraction.
- Each pass declares what it reads and writes, which cuts barriers and lets temporary targets share memory.
- One culling pass serves every view. Occlusion is tested on the CPU against a low-resolution depth buffer.
- The core render loop moved to C++ partly because of cross-language binding overhead.

Character budgets: 80,000 to 100,000 polygons on PC and console, 40,000 to 50,000 on mobile, with up to
four characters on screen [report].

### Stylized character technique

- A painted face shadow map compared against the light direction replaces N dot L on faces, which avoids
  broken shadows around the nose and eyes. This is standard practice in anime-style games.
- *Guilty Gear Xrd* offsets the shading threshold with a vertex color channel, so artists control where
  shadows fall [doc, Motomura]. Faces there have their own light, and characters are about 40,000 polygons
  without relying on normal maps [report].

## What Bevy and Godot teach

Bevy:

- The node render graph is gone. `RenderGraph` is a schedule label and each camera runs `Core3d`, `Core2d`
  or a custom schedule [src, `bevy_render/src/renderer/mod.rs`]. A custom pipeline is a custom schedule.
- Post effects mostly run as separate full-screen passes through `post_process_write` [src]. On a
  tile-based GPU each one reads and writes the whole frame in memory.
- `GpuArrayBuffer` falls back to uniform buffers where storage buffers are not available [src]. Old GPUs
  need the same fallback.

Godot:

- The mobile renderer merges opaque, sky, transparent and tonemap work into one pass with Vulkan
  subpasses, and gives that up when screen or depth textures are read, when glow or other post effects are
  on, when drawing at half size, or when a compositor effect hooks in [src, `render_forward_mobile.cpp`].
- The stencil outline preset is an inverted hull built with `grow` [src, `material.cpp`].
- `SpringBoneSimulator3D` is a reference for secondary-motion parameters [src].

Lesson (reasoning): a plug-in that does not say what it reads and writes forces the renderer to assume the
worst.

Arm adds a nuance: subpasses save memory bandwidth but do not necessarily make shading faster, and Mali
parts older than the G710, which includes the G52, have extra limits on tile memory access [doc].

## GPU layer: wgpu

- wgpu 31 needs Rust 1.87 [src]. Core crates hold a 1.75 floor, so wgpu belongs in a backend crate one
  layer up.
- `TextureUsages::TRANSIENT_ATTACHMENT` exists [src], so 4x MSAA can resolve inside the pass with no
  multisample buffer stored.
- Input attachments are not supported and the request is open [doc, issue #10148]. No on-tile deferred
  shading, so the low tier is forward.
- WGSL has no `mediump`. 16-bit float math needs the optional `shader-f16` feature; whether the A13 driver
  exposes it is unchecked [gap].
- Decision 12 lists wgpu as the worst fit for an entry-level GPU. The canvas app (egui with wgpu on
  Vulkan) runs on the phone [doc, Decision 14], but 3D cost there is unmeasured.

Arm's mobile guidance [doc]: load only what is needed, store only what is read later, never store
multisample data, and merge the 3D and UI passes where possible.

## Proposed architecture

Proposal only.

```mermaid
flowchart TD
  W[mid-ecs world] -->|extract| S[Render snapshot: flat, sorted draw lists]
  S --> P[Pipeline plug-in: declares passes]
  M[Shading models: anime, PBR, unlit, user] --> P
  P --> G[Frame graph: zero-dependency crate]
  G --> T[Backend trait]
  T --> V[wgpu backend]
  T --> R[Recording backend for tests]
  T --> K[Raw Vulkan, later if measured]
```

1. **Plug-in boundary per pass, never per draw.** A plug-in describes passes and which draw list each one
   consumes, and the engine records the draws. This keeps the C ABI cheap.
2. **Frame graph in plain Rust.** Passes declare attachments with load and store intent, reads and writes.
   The graph orders passes, picks load and store operations, marks transient targets, drops unused passes
   and reuses memory. With the recording backend it can be tested on 1.75 with no GPU, which matters
   because the old MacBook's GPU is a dead end (`docs/dev-setup.md`).
3. **Art direction lives in shading models.** A material names a WGSL shading module, so a toon face and a
   physically based coat draw in the same pass.
4. **Tiers are built-in pipelines over the same materials.** Low (A13): forward, one directional light and
   a few others, 4x MSAA, no post chain. Mid: forward+, bloom, depth-based rim light. High: later.
5. **UI and 2D are passes** fed by the existing paint list, with the CPU painter as the reference, as A11
   plans.
6. **One sort key** packs pipeline, material, mesh and depth, so batching falls out of a single sort.

## Character rendering on the low tier

Costs are reasoning until measured.

- Face shadow map plus a ramp texture: a couple of texture reads.
- Shading threshold painted per vertex.
- A separate key light for characters.
- Inverted-hull outlines with painted width, faded out with distance. They roughly double vertex work on
  characters. They need smoothed normals as an extra attribute, because `Mesh::gpu_streams` splits
  vertices where normals differ [src] and the hull would tear at hard edges.
- 4x MSAA in a transient target and tonemapping in the forward shader. The only later pass is upscale
  plus UI.
- Hair and lashes opaque where possible.
- Try CPU skinning: there are eight CPU cores against one GPU core, and vertex-shader skinning runs again
  for the outline and shadow passes. Measure both.
- Start at 15,000 to 20,000 triangles per character and let measurements move it.

Most of the look is authored data, so a model importer has to keep custom normals, vertex colors, a second
UV set, skin weights and morph targets.

## What mid-engine has and lacks

Has [src]: a draw-list viewport with a top-down 2D view; a paint list with a CPU rasterizer and painter;
`mid-geom` meshes, `Instances` with frustum culling, GPU-ready position, normal and UV streams, and ids
and versions for upload caching.

Measured on the phone by the project [doc, `docs/mid-editor.md`]: 5,000 cubes zoomed out run at 8.9 fps
(112.0 ms per frame, of which the core takes 7.91 ms). The limit is the host's draw submission through
raylib, not the core.

Lacks: a GPU backend (deliberately deferred), materials, textures, model loading, skinning (no joints or
weights in `mid-geom` or `mid-anim` [src]), morph targets, and streams for tangents, outline normals and
vertex colors.

## Cheap checks worth doing

- **NEON.** The APK workflow builds `armv7-linux-androideabi`, which has no NEON;
  `thumbv7neon-linux-androideabi` has it [src]. `docs/research-ui-text.md` already lists this option.
  `scripts/build_editor_android.sh` reads `EDITOR_RUST_TRIPLE` and adds a missing target, so trying it is
  one `env:` line in `.github/workflows/editor-android.yml`. The gain is unmeasured. Integer code such as
  `mid-raster` blending is the likely winner; float code is not auto-vectorized on 32-bit NEON.
- **Shader budgets in CI.** Arm's Mali Offline Compiler is a free command-line tool that takes Vulkan
  SPIR-V and targets the Mali-G52 [doc]. A workflow can compile WGSL with `naga` and fail a build whose
  shader exceeds its cycle budget.

## First milestone (proposed)

One static character on the A13 with a face shadow map, ramp shading, outline and 4x MSAA, 3D at 720 wide,
with frame time shown in the Console panel. Static because skinning does not exist yet.

## Gaps, ranked

1. No GPU backend.
2. No material, texture or model import path.
3. No skinning or morph targets.
4. Nothing 3D measured on the A13's GPU.
5. Driver support for `shader-f16` and transient targets unchecked.

## Questions for the maintainer

1. Should Decision 12 step 2 be triggered now, with the milestone above as its first step?
2. Is wgpu accepted as the first backend, confined to its own crate?
3. Which model format comes first? glTF can carry everything in the art data list.

## Sources

- [RPG Site: Silver Palace launch](https://www.rpgsite.net/news/21683-fantasy-adventure-action-rpg-silver-palace-launches-on-december-14)
- [Game8: launch showcase, Nanite and MegaLights](https://game8.co/articles/latest/silver-palace-showcase-previews-house-of-greed-horror-mode-and-new-5-star-character-bunsen)
- [SMZDM: second beta performance and polygon count](https://post.smzdm.com/p/axk60zz9/)
- [Zhihu: Silver Palace rendering breakdown, not read](https://zhuanlan.zhihu.com/p/2063768280813265644)
- [Inven Global: the Endfield talk at Unite Seoul 2026](https://www.invenglobal.com/articles/24006/the-know-how-behind-arknights-endfield-seamlessly-implementing-fields-and-factories-with-unity)
- [AUTOMATON: Endfield character budgets](https://automaton-media.com/en/news/arknights-endfield-devs-heavily-modified-unity-to-accommodate-the-games-100000-polygon-characters-models-and-massive-factory-systems/)
- [Motomura: the Guilty Gear Xrd art style](https://www.ggxrd.com/Motomura_Junya_GuiltyGearXrd.pdf)
- [GAME Watch: the Guilty Gear Xrd talk](https://game.watch.impress.co.jp/docs/news/20150307_691725.html)
- [Arm: Vulkan best practices for mobile, Vulkanised 2025](https://www.vulkan.org/user/pages/09.events/vulkanised-2025/T18-Pete-Harris-Arm-MobileBestPractices.pdf)
- [Arm: Vulkan subpasses, the good, the bad and the ugly](https://developer.arm.com/community/arm-community-blogs/b/mobile-graphics-and-gaming-blog/posts/vulkan-subpasses-the-good-the-bad-and-the-ugly)
- [Arm: Mali Offline Compiler user guide](https://documentation-service.arm.com/static/674866c827eda361ad4dc590)
- [wgpu issue #10148: input attachments](https://github.com/gfx-rs/wgpu/issues/10148)
