# mid-editor: the editor core, its C API and the Android host

## Overview

This is the first runnable part of the engine app (`docs/mid-engine-app.md`): an editor shell with a
3D viewport, a 2D view, edit and play modes, a hierarchy, an inspector, a project panel and a
console, built to run on an Android phone and to be tested without one.

It has four parts:

- **`crates/mid-editor`**, the core. Safe Rust (`#![forbid(unsafe_code)]`), no windowing and no
  renderer. It holds the scene as a real `mid-ecs` world, lays the screen out with `mid-ui`,
  projects the world's boxes on the CPU with `mid-math`, turns touch events into taps, drags and
  pinches, and produces one flat paint list per frame.
- **`crates/mid-editor-ffi`**, a C API over the core (`include/mid_editor.h`), documented in
  `docs/mid-editor-ffi.md`. It is the only unsafe code, and every entry point catches panics.
- **`apps/editor-android`**, the host: a C file that opens a raylib window, feeds touches to the
  core, and paints the core's list. It is the same host on a desktop (for the self-test) and on
  Android.
- **`scripts/build_editor_android.sh` and `.github/workflows/editor-android.yml`**, which build the
  APK with no Gradle and no Java, the way the maintainer's other repositories already do.

**Status.** The first version of the app was built, packaged by the workflow and run on the
maintainer's phone (a Galaxy A13 4G, 60 fps with 12 cubes). Since then the core was connected to a
real world (see "`world.rs`"); that change is built and tested in the sandbox only, so the phone
has not seen it. See "Verification status".

### How to get the app

1. In the repository on GitHub, open **Actions**, pick **Editor Android APK**, press **Run workflow**.
2. When the run ends, open it and download the artifact **mid-editor-armv7-debug-apk** from the
   bottom of the page. It is a zip with `mid-editor-armv7-debug.apk` inside.
3. Install the APK on the phone (the browser or file manager needs "install unknown apps" once).
4. Later runs are signed with the same key, so they update the installed app in place. Run **Make
   editor signing key** once to keep that key in the repository secrets. Until then it is only in the
   Actions cache; if GitHub drops the cache, the next APK has a new key and the old app has to be
   uninstalled first, which deletes its prefabs.

The same workflow runs the Rust tests (host, scalar math backend, 32-bit x86) and the desktop
self-test first, and attaches the self-test's screenshots as **editor-host-selftest-screenshots**.
Set `run_tests` to `off` to go straight to the APK.

### What the app shows

- A top bar with **Edit** and **Play**, and **3D** and **2D**. Since 2026-12-20 every region is a rounded card on a near-black
  window with a gap between them, in the colors of the flecs explorer ("The look", under `editor.rs`), and a status bar runs along
  the bottom: a tag with the entity count, the version, and a tag saying whether the editor is editing or playing.
- The viewport. 3D: a perspective grid and twelve colored wireframe cubes; one finger orbits, two
  fingers zoom and pan, a tap selects a cube (yellow outline). 2D: an orthographic view of the same
  scene along one axis, from the top to begin with. The axis gizmo in the top right corner shows which
  way the view faces and changes it. Frame statistics sit in the corner.
- A tab strip and a panel: **Hierarchy** (the world's entity tree, children indented under their
  parent; tap a row to select; drag up or down in the panel to scroll), **Inspector** (the selected
  entity's name and number, then each of its components and their fields, read through reflection,
  and a **Disable** or **Enable** button; drag to scroll), **Project** (the widgets the editor is built with, the prefabs and the scene), **Console** (frame time, the time the core itself
  spent, paint item count, screen size, the last touch, the log, and chips that change the scene to
  12, 200, 1000 or 5000 cubes).
- **Prefabs** (2026-12-27, `docs/mid-prefab.md`). **Make prefab** in the hierarchy's add menu keeps
  the selected entity and everything below it, named after it, and shows the Project tab's **PREFABS**
  list. A tap on a row places a copy in front of the camera; **Child**, shown while something is
  selected, places one under it; **Copy** puts its `.mdix` text on the clipboard; **Delete** asks
  first, naming the prefabs that need it, then removes the prefab and its file. Placed copies stay.
  When the selection holds placed prefabs, **Make prefab** asks whether to keep the links or copy
  everything in.
- **Placed prefabs.** The inspector of one starts with a line naming the prefab and how much was
  changed. A component that differs from what was spawned is marked **changed**, and a tap on the mark
  offers to revert or apply that component. The **Prefab** button offers **Revert entity**, **Apply
  entity**, **Revert all**, **Apply all**, **Save as variant**, **Unpack** and **Unpack completely**.
  Apply asks where to write when there is more than one place: the prefab, a nested one, or the base
  of a variant.
- **Scene** (the Project tab's **SCENE** view). **Save scene** writes everything in the world to
  `scenes/main.scene.mdix` in the editor's project, and the editor opens that scene from then on.
  **Load saved** asks, then goes back to it. **Copy text** puts the scene on the clipboard. Nothing is
  saved by itself, and nothing is saved or loaded while playing.
- **Play** runs the world's systems, which make the cubes bob and turn, and children move with
  their parent; **Edit** puts the world back as it was and holds still.
- **Disable** (gap 6, 2026-12-11) hides the selected cube and everything below it from the viewport and
  from play; the rows stay in the hierarchy, dimmed, and the inspector's button then says **Enable**.
  A cube that is disabled only through its parent also shows **Disable** (it can be disabled itself)
  and lists the engine's `InheritedDisabled` among its components.
- **Component checkboxes** (gap 6b, 2026-12-14). On the line of a component that can be switched off, the
  inspector draws a checkbox at the right end; a tap switches that component off or on for the selected
  entity and logs it (`Bob off on Cube.001`). The component stays in the list, with its text dimmed
  while it is off, and queries stop seeing it: switching a cube's `BoxShape` off removes the box from
  the viewport, switching its `Bob` off stops play from moving it. In the demo scene `Bob` and
  `BoxShape` can be switched (`docs/mid-ecs-toggle.md`); the other components have no checkbox.

The 5000-cube chip is the bench that was missing: it shows what the CPU-projected viewport costs on
the phone (`docs/mid-engine-app.md`, "The viewport").

## Decisions

All proposals, for the maintainer to confirm or change.

- **A C host with raylib 6.0 and a Rust core behind a C API,** not `raylib-rs`, not a WebView, and
  not `cargo-apk`. It is the pipeline `Tower-of-Babylon` and `TerminalViscosity` already use, so
  the same NDK, the same `aapt` packaging and the same debug-key habit apply. It also matches the
  engine's FFI-first mandate.
- **`armeabi-v7a` only.** The maintainer's repositories record that this phone installs 32-bit ARM
  APKs (`Tower-of-Babylon/docs/android.md`). `midnote`, a Tauri app, already installs and runs on the
  phone, which is the evidence that the chain works. Every Rust crate in the editor path therefore
  has to be right on 32-bit, and the workflow tests on 32-bit x86 for that reason.
- **Portrait only.** raylib 6.0's Android backend does nothing on `APP_CMD_CONFIG_CHANGED`
  (`src/platforms/rcore_android.c`), so a rotation would leave the window size stale. The core lays
  out landscape too (tested); the host cannot follow a rotation yet.
- **`InitWindow(0, 0)`.** In raylib 6.0 a width and height of 0 means the display's own resolution,
  with no letterbox bars. The editor draws at native pixels.
- **A highp shader on OpenGL ES 2.** raylib's default ES2 shaders are `mediump`. On this phone's
  GPU that put geometry a pixel or two off (`Tower-of-Babylon/docs/phone-rendering.md`). The host
  loads raylib's default shaders with only the precision changed, as that game does.
- **Units follow the screen.** One UI unit is the short side divided by 411, so a unit is about one
  Android dp on this phone. Buttons are 40 units and rows 48, in line with the 48 dp guidance.
- **DejaVu Sans is bundled** for text, with its license (`apps/editor-android/assets/fonts`). The
  host measures text for the core through a callback, which is the text seam of
  `docs/roadmap.md`, Decision 11.
- **The scene is a `mid-ecs` world.** `EditorWorld` owns a `mid-app` `App` with `TransformPlugin`, so
  the hierarchy, the transform composition and the schedule are the engine's own, not a copy. The
  core's own code stays safe Rust; the dependencies are `mid-ecs` (feature `reflect`), `mid-app` and
  `mid-reflect`. The cost is that the editor path now includes the ECS on 32-bit ARM, which the
  `mid-ecs 32-bit` workflow checks and which the phone has not run.
- **Three editor components and a name.** `BoxShape` (half size and outline color) and `Bob` (the
  play animation) live in the editor, registered as `mid_editor::*`. The name an entity shows is
  `mid_name::Name` from `crates/mid-name` (`docs/mid-name.md`), a Sparse Shell component; it
  replaced an editor-only `Name` stand-in.
- **Selection is an `Entity`.** It is cleared when the entity dies, and an inspector never draws a
  dead one.
- **The hierarchy is always fully expanded,** roots in the order they were created, each followed by
  its children in the order of its `Children`. It scrolls in whole rows. There are no folds yet.
- **The inspector reads through reflection and does not edit.** Every registered component an
  entity holds becomes a header line and one line per field; a struct of plain numbers (a vector, a
  quaternion) is one line; an entity reference shows as the entity's name; a color shows as hex.
  The two derived transforms (`GlobalTransform`, `GlobalTransformLWC`) show as one line with their
  position, because their matrices are large, read only and would fill the few rows a phone panel
  has. Components that are not registered are counted on a last line. Editing waits for E1.
- **Play keeps a snapshot, and Edit restores it.** Entering play records every registered component
  of every entity except the two transform results (recomputed afterwards). Leaving play puts back
  each value, removes components play added, despawns entities play spawned, then re-attaches
  parents child by child in each parent's original order, after detaching every parent first so a
  half-restored tree cannot look like a cycle. A component that a restored value pulls in as a
  requirement, and that the entity did not have when play began, is taken off again
  (`docs/mid-ecs-required-components.md`).
- **An entity that play despawned comes back under a new handle** (gap 7,
  `docs/mid-ecs-reflect.md`, "Entity remapping and cloning"). Despawning takes the whole subtree,
  so a snapshot entity can be lost without play having despawned it itself (play hung it under an
  entity it then despawned); all of them come back. The restore spawns a replacement for each, with
  the old handle mapped to the new in an `EntityMap` (`Outside::Keep`), then remaps every entity
  handle in the snapshot's values (`EntitySchema` finds them: `ChildOf`, `Children`, a link from a
  live entity to a revived one, a link between revived ones) before writing any value. An entity
  that had the derived transforms gets them back (their values are recomputed by the next
  refresh). The new handles are matched to the old in index order, so the hierarchy panel's root
  order is kept whenever the freed slots are reused. `RestoreReport::revived` lists
  `(old, new)` and `new_id_of(old)` reads it.
- **A component whose handles cannot be remapped is left alone.** It keeps the value play left it
  and is counted as failed; it is neither written from the snapshot nor taken off as if play had
  added it.
- **The selection follows.** While playing, a selection whose entity died is kept (Edit mode still
  clears it at the next frame); leaving play moves it to the revived entity. A selection on
  something play spawned has nothing to follow and is cleared by the next frame.
- **Roots are listed by entity index,** not by the whole handle. The generation is in the high
  bits, so an entity brought back after play would otherwise land after every older root. This is
  also how `propagate_transforms` and the path lookup order roots.
- **Design direction.** The maintainer sent a screenshot of the flecs explorer and asked for that
  combined with the Unity editor. What it shows, and where this editor stands:

  | In the flecs explorer | Here |
  |---|---|
  | An entity tree with a dropdown and a search field | The tree is there; no search, no dropdown |
  | A selected entity with its name and number | The inspector title, `name  #n` |
  | Components grouped by module, each group folding | Components listed flat, with no module groups or folds |
  | Editable numeric fields per component | Read-only text; the writes are the Disable/Enable button and the component checkboxes (gap 6) |
  | An Add Component button | Not built |
  | A Disable button on the selected entity | Built, in the inspector (gap 6, 2026-12-11) |
  | A left icon rail for tools (entities, query, charts, tables) | Not built |
  | A status bar with tags at both ends and the version between | Built (2026-12-20): the entity count at the left, the version in the middle, `editing` or `playing` at the right |
  | Rounded cards with a gap between them on a darker window | Built (2026-12-20), with the flecs palette sampled from the screenshot |
  | A selected row as a dark blue pill, a colored dot before each entity | Built (2026-12-20): a blue pill, and a dot that is green, white when selected, grey when disabled |
  | Values in dark rounded fields, numbers in green | Built (2026-12-20), read-only |

  The Unity half (scene and game views, play controls, component foldouts) points the same way:
  folds, editing and a rail are the next steps for the panels, and they wait for `mid-ui` to have
  text, events and widgets (roadmap U1 to U3) rather than being hand-drawn here.
- **The world is right handed with y up** (x right, y up, z towards the viewer from the front). This is what `mid-geom`,
  `mid-physics`'s gravity and `look_at_rh` assume, and what Godot and Bevy use; Unity has the same x and y with z the other way
  round (left handed). It is not a setting.
- **Which plane the 2D view shows is a setting of the view** (2026-12-28), changed on the gizmo: top (x and z, the default),
  front (x and y, what Unity, Godot and Bevy mean by 2D) and the other four. Nothing outside the viewport depends on it. Whether
  front should become the default is open. There are no 2D nodes yet.
- **No Gradle, no Java.** `android:hasCode="false"`, a `NativeActivity`, and the APK assembled with
  `aapt`, `zipalign` and `apksigner`.

## Modules

The C API (`crates/mid-editor-ffi` and its header) is in `docs/mid-editor-ffi.md`.

### `lib.rs`

**What it does:** the crate documentation, the module list (`camera`, `components`, `editor`,
`input`, `inspect`, `paint`, `scene`, `stats`, `text`, `viewport`, `world`) and the re-exports
(`Editor`, `Mode`, `Tab`, `Phase`, `PaintItem`, `PaintList`, `TextMeasure`, `FixedWidth`). It
forbids `unsafe`.

**Tests:** through the other modules.

### `paint.rs`

**What it does:** the paint list. `PaintItem` is a 36-byte `repr(C)` record: a kind (rectangle, clip
push, clip pop, line, text), a color as `0xRRGGBBAA`, four coordinates, one extra number (radius,
width or text size) and a range into a text pool. `PaintList` holds the items and the pool, with
`rect`, `push_clip`, `pop_clip`, `line` and `text`, and `text_of` to read a text item back.

**Decisions:** a flat list with no pointers, so a C host reads it directly. A text item holds a
range into one pool, so the list needs no per-item allocation.

**Tests:** 5 unit tests, including the layout the C header declares.

### `text.rs`

**What it does:** `TextMeasure`, the trait a host fills in, `FixedWidth` for tests, and `fit`, which
shortens text with `...` to fit a width.

**Tests:** 4 unit tests.

### `stats.rs`

**What it does:** a rolling window over the last 60 frame times (average, worst, frames per second)
and a moving average of the core's own cost per frame.

**Decisions:** bad values (NaN, negative, infinite) are ignored, and a pause is recorded as at most a
second, so one stall does not wreck the display.

**Tests:** 5 unit tests.

### `scene.rs`

**What it does:** the demo scene. `spawn_demo(world, n)` spawns `n` cubes on a square grid, 2.5
units apart, each with a name, a local and a composed transform, a `BoxShape` and a `Bob`. The first
cubes form a small hierarchy: `Cube.001` and `Cube.002` hang under `Cube`, and `Cube.003` under
`Cube.002`, so the tree and the composition have something to show. A child's local position is its
grid position minus its parent's, so building the hierarchy moves nothing. `PALETTE` and `EDGES`
(the twelve edges of a box, as pairs of corner indices) are here too.

**Decisions:** the cube palette must never contain the selection color (see "Fixes and Problems").
Only the first four cubes are nested, so the 200, 1000 and 5000 cube scenes cost what a flat scene
does apart from the world itself. A bundle holds Archetype Core components only and `mid_name::Name`
is a Sparse Shell one, so each cube is spawned as a bundle and then named with `set_name`.

**Tests:** 7 unit tests: the grid, the names, the nesting, small counts, composition onto the grid,
the palette and the edges.

### `components.rs`

**What it does:** `Rgba`, `BoxShape` and `Bob`, with their reflection, and `registry()`, which
returns a registry that knows the engine's components (`register_core_components`), `mid_name::Name`
(`register_name`) and these.

**Decisions:** the names are `mid_editor::BoxShape` and so on, so a scene file written later does
not clash with other crates. The entity name is not defined here: it is `mid_name::Name`, whose
wire value is `{"name": "Cube"}`; the inspector still shows it on one line, because it shows a
struct of up to four primitive fields inline. `Rgba` is its own type so the inspector can show a color as hex without
guessing from a number.

**Tests:** 2 unit tests: every component is registered with type data, and each round-trips through
a value.

### `world.rs`

**What it does:** `EditorWorld`, the world the editor shows. It owns the `App`, the registry, the
boxes to draw, the hierarchy rows and the play-mode snapshot.
- `Drawable` is one box read from the world: the entity, its composed transform, its half size, its
  half extents in world units, and its color. `center`, `radius` and `corners` serve the viewport.
- `refresh` composes transforms and rebuilds the boxes and the root list only when the world's table
  stamps say something they read changed (gap 13, `docs/mid-ecs-table-changes.md`): the transforms
  when a row entered or left a table or a local, link or global column was stamped, the rows when a
  row entered or left, the boxes when that happened or `GlobalTransform` or `BoxShape` was stamped.
  Two `ChangeTracker`s remember where each piece was last built. `world_mut` is a plain borrow now:
  borrowing the world and changing nothing, or changing a component no piece reads, redoes nothing.
  `exit_play` still rebuilds everything.
- `hierarchy_rows(first, count)` walks the tree in order without building a full list, so a window
  of a 5000-entity scene is cheap to ask for.
- `enter_play`, `step(dt)` and `exit_play` run play mode. `step` runs one `App` update, which moves
  every `Bob` entity and composes transforms. `exit_play` returns a `RestoreReport` (restored,
  removed, revived as `(old, new)` pairs, failed).
- `inspect(entity)` gives the inspector rows.
- `set_disabled(entity, bool)`, `is_disabled` and `is_effectively_disabled` (gap 6, `docs/mid-ecs-disabling.md`)
  go through `world_mut`, so the next `refresh` rebuilds the boxes. `HierarchyRow::disabled` is the
  effective state, so a child of a disabled entity is dimmed too.
- `set_component_enabled(entity, type_id, bool)` switches one component (the `Result<bool,
  ToggleError>` of the world, through `world_mut`, so the next `refresh` rebuilds the boxes),
  `component_name(type_id)` names it for the log, and `inspect` gives a component's header row a
  `Toggle { type_id, on }` when its type is toggleable (gap 6b, `docs/mid-ecs-toggle.md`). The demo
  registers `Bob` and `BoxShape` as toggleable.

**Decisions:** those under "Decisions" above. A comparison of a prefab instance with what was
spawned is kept and reused, because every redraw of the inspector asks for it and it takes about
2 ms for 512 nodes. Anything that may change the world throws it away, and play throws it away four
times a second rather than every frame. Also: a mismatch of handles is possible because every
`World` allocates entity numbers from zero, so an `Entity` from one world can equal one in another;
nothing here mixes worlds, and the viewport tests use handles with a number the demo does not use.
For disabling (2026-12-11): the boxes come from a query, so a disabled entity and its subtree are not
drawn, and play's systems do not move them; the hierarchy rows come from the tree walk, so they stay.
`find` includes disabled entities (a name is an identity, and a lookup that stopped working on a
disabled entity would also stop it being found to enable). The play snapshot keeps `Disabled` and
leaves `InheritedDisabled` out (the hooks put it back as the parents are linked, so it is recomputed
and never stored); a disabled parent that play despawned comes back disabled with its child.
For toggling (2026-12-14): the boxes come from a query, so an entity whose `BoxShape` is off is not
drawn and its row stays; `Bob` off stops play moving it. The play snapshot records which components
were off (`Saved.off`) and restores the switches after the values, so an exit from play puts a
component back off even when play changed its value, and even when play removed it (the revived
component is switched off again).

**Tests:** 37 unit tests (44 with the seven for disabling; 51 with the seven for toggling: a `BoxShape` switched off hiding the box and keeping the row and the value, only the two demo components being toggleable, an inspector line saying whether its component is on, play not moving a cube whose `Bob` is off, and leaving play putting the switches back in three cases: unchanged, a value play changed, a component play removed. The seven for disabling: the box hidden and the row kept; a row's flag
through itself and through an ancestor; `find` on a disabled entity; play not moving it; leaving play
restoring the state, with the inherited one recomputed; a disabled parent despawned in play coming back
disabled with its child; the inherited marker not part of a snapshot): rows, paging, tree order, drawables and their scale, play, restore in each
of its cases (values, spawned entities, added and removed components, a reparented tree), the
snapshot being taken once, and the inspector's rows. For the revived entities (gap 7): a child, a
whole subtree in child order, the children under the new parent handle, a link from a live entity,
links among revived ones, a link to an entity that never died, a child taken down with a spawned
parent, spawned entities going while despawned ones return, the derived transforms an entity had
and no others, a revived entity drawn where it was, roots despawned one after the other and a
snapshot taken in another order, roots listed by slot, `new_id_of`, and a component that cannot be
remapped for a live and for a revived entity.

### `level.rs`

**What it does:** `LevelFile`, the scene file as the editor knows it: its text, whether it could be
read, and the writes and copies the host is asked for.

**Decisions:**
- The same arrangement as the shelf: the core does no I/O, keeps the text, and queues requests.
  Loading needs no trip to the host.
- A save writes the scene and then `project.mdix` naming it as the start scene, so the folder is a
  project `mid_storage::ProjectRoot` can open. The scene goes first so that the project never names a
  missing file. The editor does not read `project.mdix` back.
- One scene, `scenes/main.scene.mdix`. Choosing among scenes waits for a file list and text entry.

**Tests:** in the file.

### `editor/scene_view.rs`

**What it does:** the host's `load_scene` and `leave_scene_file`; saving, loading and copying; the
**SCENE** view.

**Decisions:**
- A loaded scene replaces the world with a new one, so nothing of the old world is left behind. On an
  error the world is as it was.
- What a save writes is read back first, and not written unless it has as many entities. DixScript can
  answer a text it does not like with success and no data, and this is the only saved copy.
- A file that could not be read is not replaced without asking.
- Nothing is saved while playing: the world then holds where play has moved things.
- A scene with a component the registry does not know is not saved, since loading it would lose it.
- A scene keeps the marks of placed prefabs, so a loaded one can still be reverted and applied.
- Loading closes an open menu, whose items name entities of the world that was replaced.

**Limits:**
- In a release build on an x86-64 server, reading the text back and loading each took about 0.25 s for
  1,000 cubes (528 KiB) and 2 s for 5,000 (2.6 MiB). The phone will be several times slower, and the
  editor does not draw while it works. A scene that large is opened at start, before the first frame.
- Android limits one clipboard write to under 1 MiB of its two-byte text, so **Copy text** fails for
  large scenes, and the console says so.

**Tests:** in the file.

### `prefabs.rs`

**What it does:** `Shelf`, the editor's prefabs and the file each is kept in, and the queue of
`HostRequest`s (write a file, remove a file, copy text). The prefabs are held in a
`mid_prefab::PrefabLibrary`.

**Decisions:**
- The editor core does no I/O. The host does the files and the clipboard, so another host changes
  nothing here.
- The shelf is not part of the world, so resetting the scene or leaving play keeps the prefabs.
- Its library records what it spawns, which the engine's default does not: the editor reverts and
  applies.
- Files are `<name>.prefab.mdix`. Characters a file system may refuse are replaced, and names are
  compared without regard to case.
- A file that could not be read is never written over. A second file with a taken prefab name or
  asset ID, or one that would make a prefab contain itself, is left alone too.
- Every change to the library goes through `keep`, `remove` or `edit`, which write and remove exactly
  the files whose prefabs differ afterwards. A failed change restores the library.
- Reading writes back only what reading completed: a file without an asset ID, and one that names
  another prefab without its ID. A file keeps its form, `.mdix` or JSON, until the prefab is changed
  from the editor, which writes `.mdix`.
- A new prefab whose file name is taken by something else gets a numbered one.

**Tests:** in the file, and `tests/prefabs.rs`.

### `editor/prefab_view.rs`

**What it does:** the editor's side of prefabs: making, placing, copying, deleting, the list on the
Project tab, the menus of a placed one (revert, apply, save as variant, unpack), and the calls a host
makes (`load_prefab`, `leave_prefab_file`, `next_request`).

**Decisions:**
- Its own file, to keep changes to `editor.rs` small.
- Apply writes at once when there is one place to write, and asks when there are more.
- A variant is saved under the prefab's name made free (`Cube.001`), and the list scrolls to it.
  There is no text entry to name it.
- A prefab placed under an entity goes 1.5 units above it, so that it does not sit inside it.

**Tests:** `tests/prefabs.rs` taps the screens.

`spawn_prefab` places a copy where new entities go, gives its root a free name if another entity has
it, and rebuilds the physics bodies, so that a copy placed during play falls like any other.

### `inspect.rs`

**What it does:** `rows(world, registry, entity)` reads an entity through `World::reflect_entity` and
turns each component into `Row`s: a header line, then the fields at one more level of indent. It
follows the registered type information (`Kind`, `Ty`), so a new component shows up with no code
here. On an entity of a prefab instance the first line names the prefab, with the number of changes
and added entities on the root, and components that differ from what was spawned carry their type in
`Row::changed`. `PrefabMember` and `PrefabInstance` themselves are not listed. A value is one line when it is a number, text, a boolean, a list of such, an entity, a color,
or a struct of at most four plain numbers; anything else gets a line of its own and its fields
below it, to a depth of six.

**Tests:** 12 unit tests: dead entities, headers and fields, parents shown by name, children listed,
vectors on one line, nested structs, a derived transform on one line, colors, an unregistered
component counted, a dead reference shown as `dead`, long lists cut with a count, and the depth
bound.

**Editable numbers** (2026-12-24). A `Row` now names its component and lists the numbers in it that
can be written back (`Number`: path, value, range). A float, or a struct of at most four floats, is
editable, one box per number. Read only: quaternions (changing one part alone leaves it not a
rotation), derived transforms (they are rewritten from others), integers, colors, names, entities,
booleans and lists. Ranges are plus or minus 1e9, so that no typed value becomes an infinite `f32`;
`BoxShape.half` stops at 0. `EditorWorld::set_number` writes through `World::set_reflected_path`; a
component that is switched off takes the value and stays off.

### `hot.rs`

**What it does:** `Hot<K>`, the nodes the pointer can land on: a `mid-ui` tree of its own, apart from
the layout tree, with absolutely placed nodes. Each frame the editor declares a node per button, row
and field under a key saying what it is; a key keeps its node id while it is declared, which is what
lets `UiState` hold a press, a drag and the focus across a repaint. Nodes not declared again are
removed. The keypad is added to the same tree, over the foot of the viewport, and its frame takes
presses so that a tap between two keys neither reaches what is under it nor drops the focus.

**Primitives** (2026-12-25). `SphereShape` (radius) and `CapsuleShape` (radius, half height, along the entity's up axis) sit
beside `BoxShape`: reflected, so the inspector edits their sizes, and toggleable. A `Drawable` says which `Kind` it is. Round
shapes are drawn as circles and lines (fewer sides when small) and as filled circles in the 2D view. The add menu lists cube,
sphere, capsule and empty, at the top level or as a child. In play they are bodies (`physics.rs`).

**Picking** casts a ray from the camera through the finger at every shape, in the shape's own space, with `mid-geom`'s `Ray3`
(AABB, sphere, capsule), so turned and stretched shapes are hit exactly; the nearest wins. Only when no ray hits is a shape
within the touch slop of the finger taken, which is what picks things a few pixels across. This replaced "anything whose
bounding circle holds the finger". It found a bug: `docs/mid-geom.md`, "Fixes and Problems".

**The widget gallery** is the Project tab: a play speed slider (0 to 2, `Slider`), a ground grid switch (`Toggle`), a progress
bar that fills over two seconds on **Run** and a bar for work of unknown length (`progress_fill`, `progress_sweep`), and
**Reset scene...**, which asks in a `Dialog` before putting the demo back. The slider's touch area reaches half a knob past each
end of its track. Six rows of 37 units fit the A13's panel over the navigation bar.

**Opening, closing, adding and deleting** (2026-12-25). A row with children has a mark (down when open, right when closed); tapping
it hides or shows the subtree and selects nothing. `EditorWorld` keeps the closed set and counts only shown rows
(`entity_count` is what the status bar says). The **+** button opens a menu (`mid_ui::Menu`): a new cube or empty entity at the top
level (at the orbit target), a child of the selection, or delete the selection with its subtree. New cubes have no `Bob`, so they
do not animate in play; names are the first free of `Cube`, `Cube.001`, and so on. An added or picked entity is opened up to and
scrolled into sight. Changes made while playing are undone on leaving play, like every other.

### `physics.rs`

**What it does:** play mode's physics, on `mid-physics` (2026-12-26). A shape added at the top level gets a `PhysicsBody`
(mass 1, bounce 0.3), so it falls and collides in play; unticked, it is a fixed obstacle. There is a fixed ground under the grid.
Child shapes are not bodies: they ride with their parent. The demo's cubes, which `Bob` moves, are not solid (`mid-physics` does
not move a static body). Steps are 1/60 s, at most 8 a frame; play speed scales the time. A scene edit in play (add, delete,
toggle, disable, a typed number) rebuilds the bodies before the next step, keeping each one's velocity. Leaving play drops them
and the snapshot puts the transforms back. Mass is held to at least 0.01 before `RigidBody::new_dynamic`, which asserts on a mass
that is not above zero.

**Fixes and problems:** the first cut wrote the new transform with `World::insert_static`, which only adds a component: on an
entity that holds one it does nothing and returns `false`, so nothing moved. A held component is changed through
`get_static_mut`.

### `editor/interact.rs`

**What it does:** acts on the events of `UiState`: scrolls the panel, performs button actions, and
runs the one open `NumberField`. A tap on a box opens it and the keypad. A sideways drag on a box
scrubs it (50 UI units for a change of one) and writes on every move; an upright drag scrolls. What
was typed is taken on **Done**, on a tap on anything that takes neither a press nor the focus, before
any button, tab or row acts, and before a resize. A tap outside an open menu closes it, and a tap on
a button records where it is, so that a menu opens beside it. **Esc** and a line that is not a number leave the
value alone. A field whose entity dies is forgotten.

**Fixes and problems:**
- The first cut gave the drag to the list node alone, so a drag starting on the panel's title no
  longer scrolled. The panel node now takes the drag and the list under it only clips.
- A tap on blank space in a scroll area did not drop the focus, because the area takes drags. Fixed
  in `mid-ui` (`docs/mid-ui-input.md`, decision 7).

### `camera.rs`

**What it does:** the cameras. `Orbit` (yaw, pitch, distance, target) turns, zooms and pans along the
ground. `Ortho` is the 2D camera, which looks along an axis; `axis_view` gives the screen's right and up for each of the six
ends, and a 3D camera snapped with `Orbit::look_from` agrees with it. A view straight up or down stops 0.001 rad short of the
pole, where the camera still knows which way is up. `Perspective` projects a world point or line to the screen,
cutting a line at the near plane. `Area` is a screen rectangle.

**Decisions:** the view matrix comes from `mid-math`'s `Mat4::look_at_rh` and `transform_point`.
`transform_point` exists on every `mid-math` backend (scalar, SSE2, NEON, `coresimd`);
`transform_point3` exists only on the scalar one, so the code uses the first.

**Tests:** 11 unit tests.

### `viewport.rs`

**What it does:** `Viewport` holds the view (3D or 2D) and both cameras. `paint` draws the grid, the
boxes and the selection into a paint list; `pick` finds the nearest box under a touch and returns
its `Entity`; `drag` and `pinch` move the active camera. It reads `Drawable`s from the world, so a
box is drawn with its full composed transform (scale and turn included); the 2D view draws each box
as an axis-aligned rectangle of its world extents, and a capsule seen from the side with round ends.

**The axis gizmo** (2026-12-28, after the one in `mxross-canvas`): `mid_ui::AxisGizmo` places a ball for each end of each axis as
the camera sees them; solid unless behind the middle, a ring then. A tap on a ball looks from that end, again from the other
(`Viewport::look_from`); in 3D a drag on it turns the camera. The editor paints it in the viewport's corner and takes its touches,
so nothing behind it is picked.

**Decisions:**
- Cubes behind the camera, past 300 units or off screen are skipped, and a cube smaller than a few
  pixels is drawn as a dot, so a large scene stays cheap.
- Picking uses a touch radius of 20 units at least, so a finger can hit a small cube.

**Tests:** 14 unit tests, including a scaled box picked by its scaled extent.

### `input.rs`

**What it does:** `Tracker` turns raw pointer events (down, move, up, cancel, with an id) into
gestures: `Tap`, `Drag` (with where it started), `Pinch` (a ratio and the midpoint's movement) and
`DragEnd`.

**Decisions:**
- A touch is a tap when it lifts within 0.6 seconds and has not moved past the slop (10 units).
- Two fingers down means no tap, and lifting one of two never becomes a tap or a new drag.
- At most five pointers are tracked. `clear` forgets them all, for a host that loses track.

**Tests:** 10 unit tests.

### `editor.rs`

**What it does:** `Editor`, the whole core. It builds the `mid-ui` tree for portrait or landscape,
paints the top bar, viewport, tab strip, panel and status bar, declares what can be touched (`hot.rs`),
and splits the touches: a pointer that went down on the UI belongs to `mid-ui`'s `UiState`
(`editor/interact.rs`), every other one to the `Tracker`, where a tap in the viewport picks, a drag
that began there orbits or pans and a pinch zooms. `frame` advances time, steps the world in play mode (or refreshes it in edit mode) and
rebuilds the paint list, and times its own work. Switching to Play snapshots the world; switching
to Edit restores it and logs what was restored. The inspector of a selected entity ends in a button
(`Action::ToggleDisabled`) that reads **Disable** or **Enable** from the entity's own marker; a row
of a disabled entity, and its title in the inspector, are drawn in a dimmer text color
(`DISABLED_TEXT`).

**The look** (2026-12-20). Asked for "more like this, with our own UI" after a screenshot of the flecs explorer, so the palette is
sampled from that screenshot (window `#16191d`, cards `#25292d`, buttons `#33383e`, value fields `#1c1e21`, selected row `#12336a`,
text `#e3e9ed`, dim text `#8e999f`, tags `#3e6852`, dots `#65b787` and `#dcdee3`, numbers in a field a light green) and the shapes
are what it shows, built on `mid-ui`'s own `Style` (padding, gap, radius), not on anything of flecs'.
- **Cards with a gap.** The root of the `mid-ui` tree has padding and a gap of 6 units and each region has a radius of 10, so the
  window color shows between them. `Areas` gains `status`, and the regions are no longer edge to edge: the two layout tests now say
  the gap instead.
- **The tab strip is a row of plain dim labels and one blue pill** (the tab showing), like the selected row, in place of four buttons.
- **A dot before each entity,** 8 units across: green when on, white on the selected row, grey when disabled (itself or through an
  ancestor, the rows that are already dimmed). The name starts after it, so children are still indented by their depth.
- **Values sit in dark fields, and a number is green.** An inspector line's value is drawn in a `FIELD` rectangle; a text that is
  only digits and the characters between them (`2.50  0.00  0.00`, `pos -1.25  0.50  -3.75`) is the green `VALUE`, any other (a name)
  `TEXT`, and a disabled component's value is dimmed. A box with a bar under it can be changed (2026-12-24).
- **A status bar, with no card of its own.** The tags are in the editor core, not set by the host, and are the same on every target and
  in every build (the 2D golden scene has to be bit-identical on wasm32 and native). The entity count is the number of hierarchy rows.
  The text of the version stays an item of its own, `v` and the version, as the tests and hosts look for it.
- **What was not copied.** The left icon rail (the tab strip does that job), the search field, folds, a trash icon and an Add Component
  button: nothing behind them is built, and a button that does nothing would be worse than none. The inspector title stays one text,
  `name  #n`, because the tests and the dimming rule find it by that text.
- **The phone's navigation bar** (fixed 2026-12-25). It covered the status bar and the foot of the panel on the A13. raylib asks
  for a full screen window (`AWINDOW_FLAG_FULLSCREEN`), which runs under the bar; the target SDK is 34, so this is not Android 15's
  edge to edge. The host now reads the window's own insets (`View.getRootWindowInsets`, through JNI) every half second, scales them
  to raylib's pixels and passes them to `mid_editor_set_insets`; the editor lays out inside them. They are zero on an edge the window
  does not run under, so nothing is inset twice. The Console logs what was read.

**Decisions:**
- All text is ASCII, because the bundled font is loaded with the ASCII set.
- A drag keeps controlling the viewport after the finger leaves it.
- One menu can be open at a time, the hierarchy's add menu or a list of choices about a prefab, and
  doing anything closes it.
- `cancel_pointers` exists because a lost touch-up would otherwise leave a phantom finger.
- The panel scrolls by pixels with a `ScrollState`: rows are clipped, a flick coasts, a touch on a
  coasting list stops it and presses nothing, and a bar at the right edge replaces the old
  "+ N more" line. Dragging in the viewport still orbits and a drag in the panel never does.
  Changing tab, or changing the cube count, puts the scroll back at the top.
- A button lights the moment a finger is on it; a row waits 0.1 s, so that rows do not flash at the
  start of every scroll. The delay is the widget's choice, not `UiState`'s.
- While the keypad is up the viewport's two text lines are not written: the CPU path draws all text
  after all shapes, and they would show through the keys.
- Buttons, tabs and rows act on release with no time limit. The 0.6 s tap limit is now only the
  viewport's.
- Changing the cube count while playing builds the new world already playing, so Edit still
  restores it.
- A selection whose entity died is cleared at the next frame in Edit mode only. In Play it is kept,
  so that leaving play can move it to the entity's replacement (`world.rs`). The log line after a
  restore adds `(N revived, N removed, N failed)` only when one of them is not zero.

**Tests:** since 2026-12-20, 8 integration tests for the look (`tests/editor.rs`, last in the file): the regions are cards of radius 10 on the window color, the status bar's three parts and where they stand, the status bar taking no taps, a dot on every row in its color (green, white when selected, grey for the rows that are dimmed), the selected row's pill standing in 6 units from the card edge, one blue pill in the tab strip and dim text on the others, and values in dark fields with numbers green and names not. The two layout tests (portrait, landscape) check the gaps and the status bar; the dimmed-title test has the new grey. 12 unit tests (5 for the selection and the log line across a restore, 4 for the component checkboxes: a checkbox on each line of a component that can be switched and on no other, a tap switching it and logging it, the box leaving the viewport when a `BoxShape` is switched off, and a tap on a dead entity or a component it lacks doing nothing), and `tests/editor.rs`, 41 tests through the public interface (the last eight are for disabling: the button toggling and reading back, a disabled cube and its children not drawn while the list keeps them, dimmed rows, a child that is disabled only through its parent offering **Disable** and naming `InheritedDisabled`, a disabled root's subtree not moving in play, play restoring the state, the toggle on a cube disabled only through its parent, and the dimmed inspector title): the layouts, every tab,
selection from the hierarchy and from the viewport, orbit, pinch, 2D, play and edit, the cube-count
chips, the statistics, text that must fit the screen at several sizes, indentation, scrolling to the
end and back, selecting after a scroll, the inspector's components and scroll, play and restore with
the selection kept, and a randomized run (400 events and frames at five screen sizes) checking every
paint value is finite, clips are balanced and text is valid. Three unit tests in `editor.rs` cover a
selection whose entity dies, which the public interface cannot cause.

### `apps/editor-android/main.c`

**What it does:** the host. It opens a raylib window (`InitWindow(0, 0)` on Android), loads the font
and, on OpenGL ES 2, the highp shader, creates the editor with a measure callback, and each frame
turns raylib's touch points into down, move and up events, calls `mid_editor_frame`, and paints the
list: rounded rectangles, scissor clips, thick lines and text. It has two painters. The GPU path is
raylib's own drawing and the default. The CPU path hands the whole list to the CPU paint backend
(`docs/mid-paint-cpu-ffi.md`), which draws the shapes into an RGBA8 framebuffer; the host uploads that
to a texture and draws it over the window. Since 2026-12-06 the backend draws the text too, through a text
handle that holds the bundled DejaVu Sans (`mid_cpu_render_text`), and the editor lays text out with the
backend's own measure (`mid_cpu_text_measure`) while the CPU path is on; if the backend's text scene does not
hash to its pinned value the host draws the text itself as before. Since 2026-12-19 the fonts of that handle come from
`assets/fonts/fonts.mdix` (the three DejaVu fonts, regular first), read with `mid_cpu_text_load_fonts`; the host answers the library's
requests for font bytes with raylib's `LoadFileData`, which on Android reads the APK, and falls back to the one DejaVu Sans when the
file gives no font. The console says `cpu text: 3 of 3 fonts from assets/fonts/fonts.mdix`, or what was left out. With `-DEDITOR_SELFTEST` the host instead runs a scripted session on a desktop, tapping by
label, and writes screenshots.

**Decisions:**
- The host is thin on purpose. It owns no editor state; the core decides everything.
- **Three fingers down at once switch the paint backend** on the phone (`B` on a desktop), so one
  installed APK can be timed on both paths in the same session. The touches in progress are forgotten
  with `mid_editor_cancel_pointers` and the rest of that touch is ignored until every finger is up, so
  the switch does not orbit the camera. The GPU path stays the default, so nothing that worked changes.
  The gesture is the only run-time switch, and a phone can claim a multi-finger touch for itself (some
  Samsung settings do), so a build can instead start on the CPU path: the workflow input
  `paint_backend` (`EDITOR_DEFAULT_BACKEND=cpu` for the script, `-DEDITOR_DEFAULT_BACKEND_CPU` for the
  host). The gesture still switches back.
- **The backend's own scene runs at startup.** The host draws the 64 by 48 scene of the C API and
  compares the bytes with the hash pinned in `mid_paint_cpu.h` (FNV-1a 64, `0xa4f2d86c3ef10871`), then
  writes `cpu selftest: hash ok` or `cpu selftest DIFFERS` to the console. On the phone this is the
  first run of the backend on 32-bit ARM: a match says it draws the bytes x86_64 and wasm32 draw.
- **The backend's text scene runs at startup too (2026-12-06).** After the shapes scene the host reads the font
  file, makes a text handle, adds the font as font 0 and draws the 200 by 80 text scene of the C API, comparing
  the bytes with the hash pinned in `mid_paint_cpu.h` (`0x8a00c6cb0efa4c91`). It writes `cpu text selftest: hash
  ok (..), 38 glyphs`, or `cpu text selftest DIFFERS: ..` or a line saying the font could not be read or was
  refused. Only a match turns the backend's text on (`g_text_ok`); otherwise the host draws its own text as it
  did, so a phone whose result differs shows the line and still shows text. On the phone this is the first run
  of the text path on 32-bit ARM; on wasm32 and x86_64 it gives the same bytes.
- **Timing goes to the console, not to a file.** Every four seconds one line: on the CPU path the mean
  render, the worst render, the mean texture upload, the mean time to issue the text (0 while the backend draws
  it, since the render includes it), the frame rate, the item count and, with the backend's text, the glyph
  count (`cpu paint 41.2 (max 48.0) up 6.0 text 0.0 ms | 11.0 fps, 2481 items, 600 glyphs`); on the
  GPU path the mean frame and the frame rate (`gpu frame 17.2 ms | 58.1 fps, 2481 items`). The console
  keeps the newest 40 lines, so the lines are one per window and short. The upload number is the call
  that hands the pixels to the driver; a driver may finish the copy later, so the frame rate is the
  honest total and the upload is a lower bound.
- **One timing by kind, once per switch.** The first time the CPU path meets a frame of more than 100 items after a
  switch, the host also renders that list four times, or five with the backend's text (clear only, plain rectangles,
  rounded rectangles, lines, text, each with the clips) and writes `cpu split ms: clear .. rect .. rrect .. line ..
  text ..` to the console, after a warm-up render (and, for text, a warm-up for the glyph cache, which makes its
  masks on first use),
  so the phone can say where its time goes. The frame stalls for those renders (about a second at 5,000 cubes). The
  scripted self-test fails unless that line was written exactly once in a CPU session.
- **Text is in the framebuffer when the backend's text is on, and on top of the texture when it is not.** With the
  backend's text on, text is drawn in paint order under the same clips as the shapes, so a shape that comes later in the
  list covers it, which the old host-drawn text could not do. Without it (the self-test not matched, the font not read)
  the host draws the text after the texture with the same clips, as before, and a text item that a later shape should
  cover is drawn above it.
- **The measure follows the backend.** The callback given to `mid_editor_new` asks `mid_cpu_text_measure` while the CPU
  path is on and the backend's text is in use, and raylib's `MeasureTextEx` otherwise. The editor measures again every
  frame, so switching with three fingers needs no reset, and on the CPU path the width a line is laid out at is the
  width the backend draws it at, to the last bit. Text laid out for the GPU path (raylib's atlas font) and for the CPU
  path (`mid-text`) differs by the kerning and the rounding raylib does, so the two paths can place a label a pixel or
  two differently.
- **A rendered item that cannot be read counts as a bad frame.** With the backend's text on, a frame whose report has a
  dropped text item or a skipped glyph item adds to the bad-frame count that fails the scripted CPU session.
- **Any failure puts the host back on the GPU path** and says why in the console: a render that
  returns a code other than `MID_CPU_OK`, a framebuffer or texture that cannot be made, a backend
  whose interface version is not the one the host was built for.
- The framebuffer is the size of the window and is made again when the window changes size; the
  texture uses the nearest filter, since it is shown pixel for pixel.
- Touch is derived from the set of points raylib reports each frame (a new id is a down, a changed
  position a move, a vanished id an up).
- The self-test taps by reading the paint list for a label, so it exercises the text pool through
  the C ABI too.

**Tests:** compiled with `-Wall -Wextra` for the desktop and `-Werror=implicit-function-declaration`
for Android; run through `scripts/editor_host_selftest.sh`, which runs the whole scripted session on
each paint path. The self-test fails if the backend's own scene does not hash to the pinned value, if
a CPU session fell back to the GPU path, drew fewer than 50 frames with the backend or met a render
error, an unknown kind or a bad shape, or if a GPU session touched the backend.

### `apps/editor-android/prefab_files.h`

**What it does:** where the prefab files and the project are, reading them at start, writing and
removing them, and the clipboard.

**Decisions:**
- Android: `<internal data path>/prefabs`, private to the app, so no permission is needed. Desktop:
  `EDITOR_PREFABS`, or `./prefabs`.
- A write goes to a temporary file, is synced and renamed over the old one.
- The project is `<internal data path>/project` (desktop: `EDITOR_PROJECT`, or `./project`). A path in
  it that is absolute or has a `..` part is refused here as well as in the core.
- The console says how long the scene took to read at start.
- POSIX calls, not `fopen`, which raylib wraps on Android.
- raylib has no clipboard on Android, so the text goes through `ClipboardManager` by JNI.

**Limits:**
- Uninstalling the app deletes the prefabs and the scene. An update keeps them only if it is signed
  with the same key (see "`.github/workflows/make-editor-key.yml`").
- Not run on a phone yet.

**Tests:** the host self-test, on the desktop branch.

### `apps/editor-android/AndroidManifest.xml`

**What it does:** a `NativeActivity` with `android:hasCode="false"`, library name `main`, portrait,
OpenGL ES 2, no permissions. The script fills in the SDK levels and the version.

**Tests:** the script check reads the built APK with `aapt dump badging`.

### `scripts/build_editor_android.sh`

**What it does:** five stages, each runnable alone: `raylib` (raylib 6.0 from source for Android
armv7), `editor` (`cargo rustc` of `mid-editor-ffi` with the `paint-cpu` feature as a static library
for `armv7-linux-androideabi`, then the check of `mid_editor.h` and the check of `mid_paint_cpu.h`
against the library's symbols), `compile` (the host to an object file), `link`
(`libmain.so`, then checks that it exports `ANativeActivity_onCreate`, the editor core and the CPU
backend, needs only phone libraries, and is a 32-bit ARM ELF file) and `package` (manifest, assets, `aapt`,
`zipalign`, a signature).

**Decisions:**
- It follows `Tower-of-Babylon/scripts/build_android.sh`: NDK r26d, API 29, build-tools 34.0.0, and
  the lessons recorded there (the Rust stage runs as a child process so a failure names its line;
  `llvm-nm`'s exit status is ignored because the NDK's is older than rustc's LLVM and complains
  about the bitcode in Rust static libraries).
- The Rust stage resolves the whole workspace with a fresh lockfile, because the repository commits
  none. The editor crates have no outside dependencies, so there is nothing to pin.
- **One Rust static library.** The CPU backend is bundled into `libmid_editor_ffi.a` by a cargo
  feature, not linked as a second archive: two Rust static libraries each carry the standard
  library's symbols, and the link would collide. The header check is one function used twice, with the
  prefix (`mid_editor_`, `mid_cpu_`) and the header's name as arguments, so each header is held to its
  own symbols in both directions.
- `EDITOR_DEFAULT_BACKEND` (`gpu`, the default, or `cpu`; anything else stops the compile stage) picks the
  painter the app starts on. The compile stage prints the choice, and the run summary repeats it.
- `EDITOR_SKIP_ELF_CHECK` and `EDITOR_EXTRA_NEEDED_OK` exist only for the script's own test, and
  `EDITOR_CPU_HEADER` (like `EDITOR_HEADER`) lets that test point the check at a doctored header.
- **Signing.** With `EDITOR_KEYSTORE_B64` and `EDITOR_KEYSTORE_PASSWORD` set, the keystore is decoded
  to a temporary file (removed on exit) and used. One of the two without the other, text that is not
  base64 or a wrong password stops the script: falling back to another key would build an APK that
  cannot be installed over the app. With neither set it uses `build/editor-android/debug.keystore`,
  makes one if there is none, and warns in both cases. The password reaches `apksigner` through the
  environment, not the command line. The certificate's SHA-256 is printed and put on the run summary.

**Tests:** `scripts/tests/editor_android_script_check.sh`. `shellcheck` 0.12 reports only SC2336 (`cp -r`,
line unchanged by this).

### `.github/workflows/make-editor-key.yml`

**What it does:** run once by hand. Stores the editor's signing key in the secrets `EDITOR_KEYSTORE_B64`
and `EDITOR_KEYSTORE_PASSWORD`. It needs the temporary secret `SECRETS_ADMIN_PAT` (a fine-grained token
for this repository, Secrets: read and write), because the workflow token cannot write secrets. The
approach is `Mid-D-Man/MidNote`'s `make-signing-key.yml`.

**Decisions:**
- `source=cached` (the default) takes the keystore out of the Actions cache and keeps its key pair and
  certificate, so the installed app updates in place. If the cache is gone it stops and changes nothing.
- The stored copy gets a random password. The old one is the word `android`, and GitHub masks every
  occurrence of a secret's value in a job's log, so a secret holding that word would blank it in paths,
  target names and the SDK location.
- Existing secrets are not overwritten without `replace_secrets=yes`.

**Limits:**
- The key pair itself has been in the Actions cache of a public repository under the password
  `android`, and a workflow run from a pull request can read the default branch's caches. That is
  acceptable for an app installed by its author only. Before handing the APK to other people, run with
  `source=new` and `replace_secrets=yes`.
- A secret cannot be read back from GitHub. If it is lost, the key is lost.

**Tests:** its script was run in a sandbox against a stand-in `gh` (cache miss, no token, the success
path with the certificate compared, existing secrets, `source=new`); `actionlint` passes. Not yet run
on GitHub.

### `scripts/editor_host_selftest.sh`

**What it does:** builds raylib for the desktop, the Rust library with the CPU backend and the real
host, runs the scripted session under Xvfb with Mesa's software renderer, and checks that fourteen
screenshots were written: the initial state, a hierarchy selection, the inspector, the console, 1000
cubes, the 2D view, play mode, an orbited camera, the three prefab screens and the three scene screens.
It gives each session a prefab directory with a good file and a broken one, and fails if the broken one
changed, and an empty project directory, and fails if no project was saved there. The session saves the
scene, adds a cube, loads the scene back, and opens a second editor on the saved file as a start does. It runs the session twice, with raylib painting
(`shots/`) and with the CPU backend painting (`shots-cpu/`, `EDITOR_BACKEND=cpu`).

**Decisions:** the screenshots are the review artifact. They show what the host actually drew, which
a passing test does not. Two sets let a reviewer put the same frame from the two paths side by side.
The host also echoes its console lines to stderr in this build, so the CI log shows the selftest hash
and the timing lines.

**Tests:** it is the test. `shellcheck` is clean.

### `scripts/tests/editor_android_script_check.sh`

**What it does:** runs the build script against a stand-in NDK (the host's `gcc` behind the NDK's
compiler names, ignoring the Android-only link flags), a tiny library standing in for raylib's
entry point, a Rust stage built for the host's own triple, and the real `aapt`, `zipalign` and
`apksigner`. It checks the success path (the APK exists, its package, version, SDK levels,
launcher activity, native code, the font at the path the host opens, a valid signature, the same key
on a second run, version defaults, the backend inside `libmain.so`, both headers agreeing with the
library, the default paint backend named in the log), the signing key (the secret keystore giving the
local key's certificate, nothing secret in the log or left on disk, a new key warned about) and the
failures (no NDK, no SDK, a missing tool,
an unknown stage, an unknown default backend, a header function the library lacks and the reverse for
each of the two headers, a library the phone does not have, code that is not 32-bit ARM, half a
secret, a bad one, a wrong password): 52 checks.

The stand-in NDK has its own `android_native_app_glue.h` (the fields the host reads) over the JDK's
`jni.h`, so it needs a JDK with headers.

**Tests:** it is the test.

## Verification status

The look, 2026-12-20, sandbox, rustc 1.100.1 from conda-forge (the apt toolchain is 1.75, which cannot build `mid-editor`), x86_64:
`mid-editor` 133 unit and 48 integration tests, `mid-ui`, `mid-paint-cpu` (golden scenes with new pins, below) and `mid-editor-ffi` with `paint-cpu`
pass; clippy has one warning in `inspect.rs` that was there before. The editor was drawn through the CPU backend with the bundled DejaVu
Sans and the images looked at (portrait in the hierarchy, inspector and console tabs, and landscape). Not run: the phone, the desktop
self-test, wasm32. The golden scenes now tap by label (`tap_label` in `scenes.rs`), and their pinned hashes and signatures were re-set from
this run; whether the 2D scene is still byte-identical under wasm32 is for CI's `tools/wasm-hash` to say.

Earlier, sandbox, rustc 1.97.1, x86_64.

- `mid-editor`: 127 tests (94 unit, 33 integration), `mid-editor-ffi` 8 and `mid-ui` 62, all passing
  with the default and the scalar `mid-math` backend. `mid-ecs` passes 1,240 tests (1,276 with
  `reflect`, including the two new `World::entities` tests), `mid-app` 49.
- **Entity restore, 2026-12-08 (gap 7).** `mid-editor` 148 tests (115 unit, 33 integration), all
  passing; before, 94 unit. Mutation testing of the restore, the selection and the root order: 25
  hand-made mutants (the two index sorts, the remap skipped or its result discarded, a failed remap
  not counted or not left alone, the extras list inverted, the lost list inverted, the restored
  count, the derived transforms put on every entity or on none, the parent and entity read through
  the old handle, the selection not following, a dead selection cleared in Play, the log line, roots
  sorted by the whole handle). 19 were caught by the first tests; two more (the two index sorts)
  needed a test where slots are handed back in the other order and a snapshot taken in another
  order; one (a check in the removal pass) was redundant and was removed. Three still survive and
  are equivalent: `remove_parent` on a handle that is already dead, writing the identity
  derived transform onto an entity that is refreshed straight after, and skipping the
  "does this component hold handles" test (it only saves a copy). Clippy is clean for the crate.
  Exit play was not timed again: the remap runs only when an entity was revived, but the snapshot
  now also records two flags per entity.
- Mutation checks over the new code: 20 hand-made mutants (restore skipping its detach pass, extras
  not despawned, added components kept, paging that never counts, children reversed, extents
  ignoring scale, corners ignoring the transform, play entered twice, the panel not scrolling, scroll
  kept across tabs, a count change not entering play, a dead selection kept, play that never steps,
  Edit that does not restore, selecting a dead entity, an inspector drawing one, a wrong dead-entity
  label, a derived transform expanded, and picking by the unscaled extent). All are caught. The first run missed four, which got
  tests; one more (an unclamped scroll value) cannot be seen from outside and was left.
- Cost, measured in the sandbox in release mode on x86_64, not on the phone, with the default
  camera, so only cubes in view cost anything to draw (milliseconds per call):

  | Cubes | Edit frame, old / new | Play frame, old / new | Enter play | Exit play |
  |---|---|---|---|---|
  | 200 | 0.009 / 0.009 | 0.011 / 0.028 | 0.56 | 0.27 |
  | 1000 | 0.023 / 0.023 | 0.031 / 0.114 | 2.5 | 1.9 |
  | 5000 | 0.082 / 0.083 | 0.116 / 0.616 | 12.5 | 10.8 |

  "Old" is the flat scene. The edit frame is unchanged because the boxes are cached. A play frame
  costs more, mainly the schedule, the transform composition and the rebuild of the box list; the
  phone's earlier numbers say the host's drawing, not the core, was what limited it. Entering and
  leaving play at 5000 cubes is a one-time pause that will be several times longer on the phone.
  Each of those timings includes two frames of the tap that triggers them.
- **On the phone, the earlier flat-scene version** (Galaxy A13 4G, screen reported as 1080 by 2338,
  one unit 2.63 pixels, shader line `highp ES2`): the first workflow run built an APK that installed
  and ran, and tap, drag and pinch worked. Measured from the maintainer's screenshots, in 3D play
  mode:

  | Scene | fps | Frame ms | Core ms | Paint items |
  |---|---|---|---|---|
  | 12 cubes (also in edit) | 60 | 16.7 | 0.23 | 213 |
  | 200 | 58.8 | 17.0 | 0.54 | 2,457 |
  | 1000 | 37.1 | 26.9 | 1.59 | 11,877 |
  | 5000, zoomed out | 8.9 | 112.0 | 7.91 | 56,073 |
  | 5000, zoomed in | 55.8 | 17.9 | 1.5 | 5,175 |
  | 5000 in 2D | 11.3 | 88.5 | 1.39 | 25,123 |

  The core costs about 0.14 microseconds per paint item; the rest of the frame is the host drawing,
  about 2 microseconds per item (3.5 in 2D, with five items per cube). So raylib's line and
  rectangle submission is the limit, not the projection and not the ECS. The usual fixes, when they
  are needed: batch the lines into one vertex buffer, merge distant cubes, or the GPU backend step
  (`docs/roadmap.md`, Decision 12).
- The desktop self-test ran again against the world-backed core (raylib 6.0 on a software renderer,
  the real C host and header, eight screenshots written, three looked at: the hierarchy with
  indentation and a selection, the inspector, and play mode at 1000 cubes with turning boxes). The
  script check of the Android packaging was not rerun; the host and the C API did not change.
- **The CPU backend in the host (2026-11-30), sandbox, x86_64:** the desktop self-test ran both
  sessions with the real C host, the real library with `paint-cpu` and raylib 6.0 on a software
  renderer. The GPU session drew no frame with the backend; the CPU session drew all 97 frames with it,
  no render error, no unknown kind, no bad shape, and the backend's own scene hashed to
  `0xa4f2d86c3ef10871` in both. All 16 screenshots were written and two pairs were looked at (the first
  frame, and 1000 cubes in play mode, orbited): the same editor, the same layout and text, the same
  cubes. Pixel difference between the two paths, mean absolute difference per channel and the share of
  pixels differing by more than 16 levels: 0.9 and 1.5 percent in the static panels, 4.7 and 9.5 percent
  at 1000 cubes in the console view, 7.0 and 9.7 percent in play mode. They are two rasterizers:
  raylib draws hard lines and the backend draws anti-aliased ones, which also makes the PNGs of the CPU
  session two to three times larger. Timing in this sandbox is a software renderer and a PC core and says
  nothing about the phone (`cpu paint` 3 to 6 ms for 232 to 3,101 items at 540 by 1204).
  `scripts/tests/editor_android_script_check.sh` ran against the new script, 38 checks, none failing
  (the success path, the new checks that `libmain.so` holds the backend and that both headers agree
  with the library, the default backend, and the new failure paths). `mid-editor-ffi` has 3 more tests with the feature on (11 in all): the backend
  is in the library, the editor's own paint list renders through it with the pointer cast a C host
  makes (every text item skipped and counted, nothing unknown, nothing bad), and two renders of one
  frame are the same bytes.
- **Disabling, 2026-12-11 (gap 6).** `mid-editor` 163 tests (122 unit, 41 integration), all passing
  (before, 115 and 33), `mid-editor-ffi` 8, `mid-paint-cpu` 57, `mid-name` 75 and `mid-app` 64 with
  all features. The editor's golden scene "selected" changed (the inspector has a button), and its hash
  and signature were pinned again; the 3D golden scenes are now held to their signature on every
  platform (`docs/mid-paint-cpu.md`). Mutation testing of the editor's part, 8 hand-made mutants: `find` without
  `IncludeDisabled` (E1), `DERIVED` without `InheritedDisabled` (E2), the row flag read from the entity's own marker
  instead of the effective state (E3), `set_disabled` writing to the world without marking the boxes stale (E4),
  the button reading the effective state (E5), the dimmed row (E6), the dimmed title (E7) and the liveness
  check before the toggle (E8). Five were caught by the first tests. E5 and E7 survived and got tests (a cube
  disabled only through its parent keeps **Disable**; the title is dimmed) and are now caught. E8
  survives and is defensive: the selected entity is alive whenever the button is drawn. Clippy reports what it
  reports on main; `rustfmt` is clean on the files that were clean.
  [sandbox only; no phone, no CI run]
- **Toggling, 2026-12-14 (gap 6b).** `mid-editor` 174 tests (133 unit, 41 integration), all passing
  (before, 122 and 41); `mid-editor-ffi` 8, `mid-paint-cpu` 69 (68 tests and a doctest) and `mid-app`
  64 are unchanged. The golden scenes are unchanged, hash and signature: in the pinned "selected"
  scene the inspector shows the first screenful of the selected cube, and the lines with a checkbox
  (`Bob`, `BoxShape`) are below it. A scrolled copy of that scene, rendered once in a temporary test
  that was removed, draws the checkbox. Mutation testing of the editor's part, 4 hand-made mutants
  (the play restore forgetting the switches, the capture recording the components that are on, a tap
  that does not flip, an inspector box that shows "on" for an off component): all caught. Clippy
  reports what it reports on main; `rustfmt` is clean on the changed lines. [sandbox only; no phone,
  no CI run]
- **Table changes, 2026-12-20 (gap 13).** `mid-editor` 184 tests (143 unit, 41 integration), all
  passing (before, 133 and 41); `mid-editor-ffi` 8 and `mid-app` 64 are unchanged, and `mid-paint-cpu`
  passes with 80 tests and a doctest (it grew on `origin/main`, not in this gap). The ten new tests are in
  `world.rs`: nine for what a refresh redoes and one random-edit run of 30 seeds of 160 steps that
  compares the view after each refresh with a forced full rebuild. Mutation testing of the editor's
  part, 9 runs: 6 caught; the 3 that survive (`ChildOf`, `Children`, and both, removed from the
  transform check) are equivalent, because the Core never overwrites, so a reparent is also a structure
  change (`docs/mid-ecs-table-changes.md`, choice 14). The golden scenes are unchanged. `rustfmt` is clean
  on the changed lines and clippy found nothing in them. [sandbox only; no phone, no CI run]
- **The CPU path on the phone (2026-12-01 and 2026-12-02):** the APK built, installed and ran twice, the CPU path drew
  frames, its picture matches raylib's, the 32-bit ARM build drew the backend's own scene to the pinned hash, the
  three-finger switch worked, and the split line was written [phone]. Its speed is in `docs/mid-paint-cpu.md`, section
  "On the phone": 3 to 7 times slower than raylib's drawing, depending on the view, and about 9 times slower than the
  sandbox on every part.
- **The world-backed editor on the phone (2026-12-01 and 2026-12-02):** the editor core, which includes `mid-ecs`,
  built and linked for 32-bit ARM in the APK workflow and ran on the phone in Edit mode, with the Console panel, the
  tab bar, the 3D view and the cube buttons working, and raylib's drawing at 17 ms (the 60 fps cap) at 12 cubes and at
  1,000 cubes and 19 to 25 ms at 9,773 items [phone].
- **Not verified:** the other panels' looks on the screen; the 32-bit x86 job of `editor-android.yml`; frame time on
  the phone in play mode at 1000 and 5000 cubes (the screenshots are Edit mode).

**Touch scrolling and number fields** (2026-12-24, rustc 1.100.1 from conda-forge, on main `a6fe59b`): `mid-editor`,
`mid-ui`, `mid-editor-ffi` and `mid-paint-cpu` pass, 529 tests. New: 17 integration tests in `tests/editor.rs` (one replacing the "+ N more" test)
(typing, Done, Esc, commit on tapping elsewhere, scrubbing, ranges, read-only values, play restoring a typed value,
rotation, the keypad's place, orbit with a finger on the UI, catching a coasting list, the row's delayed press,
pixel scrolling, random touches), 3 unit tests in `editor.rs`, 1 in `inspect.rs`, 1 in `mid-ui`. Mutants by hand:
11, 10 caught; the survivor was a second commit on a viewport tap that the input layer already does, and was
removed. The host self-test ran on Xvfb on both paint paths with no bad CPU frames, built without
`paint-cpu-mdix` and with the font-list call stubbed, so it drew with the one fallback font. The 2D golden scene is
identical under wasm32. Not run on CI or the phone.

**Insets, hierarchy controls and the add menu** (2026-12-25, on main `eb06187`): `mid-editor`, `mid-ui` and
`mid-editor-ffi` pass 467 tests, `mid-paint-cpu` its own. Three golden scenes re-pinned (default, play, 2D; the 2D one is
identical under wasm32). Mutants by hand: 5, all caught. The host self-test passed on both paint paths, built with
`paint-cpu-mdix` (DixScript 1.0.0 from crates.io), loading 3 of 3 fonts. The Android branch of `main.c` was only type checked,
against a JDK `jni.h` and a stub of the glue header: the inset query has not run anywhere yet.

**Widgets and primitives** (2026-12-25, on main `e11de20`): `mid-editor`, `mid-ui`, `mid-geom`, `mid-editor-ffi` and
`mid-paint-cpu` pass, 832 tests; golden scenes unchanged. Mutants by hand: 3, all caught. `cargo check` of the editor library
for `armv7-linux-androideabi` with `paint-cpu-mdix` passes, and the host self-test passes on both paint paths with DixScript
loading the fonts. Not run on CI or the phone.

**Play mode physics** (2026-12-26, on main `0c1aac1`): 6 new tests (`world.rs`: falling and coming to rest for each shape
and going back, a fixed obstacle and deleting it mid play, switching a body or entity off mid play, editing a body in play,
a child shape; `tests/editor.rs`: Play and Edit by tapping). `cargo check` of the editor library for `armv7-linux-androideabi`
with `paint-cpu-mdix` passes. The host self-test was not re-run here (no paint change in its scenes). Not run on CI or the phone.

**Prefabs** (2026-12-27, on main `b72935c`, which needed a local fix of a `mid-math` compile error):
`mid-editor` passes 265 tests with `mdix`, `mid-editor-ffi` 12 with `paint-cpu-mdix`. The host self-test
passes on both paint paths. The Android branch of the host was only type checked, against a stub of the
glue header. Not run on CI or the phone.

**Axis gizmo** (2026-12-28, on main `8b7456a`, beside the prefab work): `mid-editor`, `mid-ui`, `mid-editor-ffi` and
`mid-paint-cpu` pass, 609 tests; all seven golden scenes re-pinned because the gizmo is in every viewport, the 2D one identical
under wasm32 in node. Not run on CI or the phone, and the host self-test was not re-run here.

**Nested prefabs and variants** (2027-01-01, on main `9f830d0`): `mid-editor` passes 300 tests with
`mdix`, `mid-editor-ffi` 14 with `paint-cpu-mdix`. The host self-test passed on both paint paths.
The Android host did not change. Not run on CI or the phone.

## CI and Workflows

- `.github/workflows/editor-android.yml`, run by hand from the Actions tab. Jobs: `rust-tests` (host,
  scalar backend, 32-bit x86), `host-selftest` (the desktop session, screenshots kept), and `apk`
  (Java 17, the Android SDK with build-tools 34.0.0 and platform 34, NDK r26d, Rust with the armv7
  target, the debug-key cache while there is no signing secret, then `scripts/build_editor_android.sh`
  in two steps; the APK and the logs are kept). Only the second step, `package`, is given the signing
  secrets, so the cargo build scripts and raylib's makefile do not see them.
  The version name is `0.1.<run number>` and the version code is the run number.
- `.github/workflows/make-editor-key.yml`, run once by hand (see its section above).
- The `rust-tests` job tests `mid-editor-ffi` with `paint-cpu` on the host, with the scalar backend and
  on 32-bit x86, and has one more step that runs the backend crates (`mid-raster`, `mid-paint-cpu`,
  `mid-paint-cpu-ffi`) on 32-bit x86, so a pointer-width mistake in the rasterizer shows before the
  phone does. That step is `continue-on-error` because no 32-bit run of the backend has been seen
  yet and its failure must not stop the APK; once it has passed, the flag comes off. The host-selftest
  job keeps both screenshot sets, and the `apk` cache key covers the backend crates. The run form has a
  new choice, `paint_backend` (`gpu` or `cpu`), which is the painter the installed app starts on.
- `scripts/tests/editor_android_script_check.sh` is not in the workflow; it needs a raylib source
  directory for its headers and the Ubuntu packaging tools, and is run by hand.

## Not built yet

- The CPU path's open parts: text drawn by the backend (it is on top of the texture today), a texture
  update of only the rectangles that changed (the whole frame is uploaded each time), the backend on a
  second core, and the same switch for the web host. What it costs on the phone is the next number.
- Editing the world: undo and redo, gizmos, renaming and other text entry, reparenting by drag. Numbers are edited, and entities
  added and deleted; there is no undo for either yet.
- A search field, component groups, an Add Component button and a tool rail (see "Design direction"), and shared widgets in
  `mid-ui` (a button, a field, a tab, a pill) in place of the editor drawing them itself (`docs/mid-ui-status.md`,
  "Widgets"). The keypad, menu, slider, switch, progress bar and dialog are there.
- A black band about 70 pixels high above the top bar on the A13 (the camera notch's row is not drawn). Portrait only, because
  raylib 6.0's Android backend ignores a configuration change.
- Components for something other than cubes.
- More than one scene, new and rename, and a project's name and settings.
- Naming a variant, renaming a prefab, bringing placed prefabs up to date when their prefab
  changes, and importing or exporting prefab files other than by the clipboard.
- Rotation (a patch to raylib's Android backend, or a different native glue).
- Textures and lighting (the GPU backend step, `docs/roadmap.md`, Decision 12).

## Fixes and Problems

### `scene.rs`

- **A cube color matched the selection color.** The fourth palette color was the same yellow as the
  selection outline, so that cube would have looked selected all the time. A unit test that counted
  selection-colored lines caught it. The palette now has an orange there, and a test checks that no
  palette color equals the selection color.

### `viewport.rs` and `world.rs`

- **Handles from two worlds collide.** The first test of a selection that is not among the boxes
  used `World::new().spawn()` for a stranger. That handle is the same as the demo world's first
  cube, because every world numbers its entities from zero, so the cube was drawn as selected and the
  test failed. The test now takes a handle with a number the demo does not use.
- **A test premise about the panel.** Three of the first integration tests for scrolling assumed
  twelve rows fit the panel, that `Name` is the first inspector row, and that a cube count chip does
  not step the world. On the phone-sized screen about five rows fit, `LocalTransform` comes first,
  and a new world already plays when the chip is tapped. The code was right and the tests were
  changed.

### `camera.rs`

- **`Mat4::transform_point3` is on one backend only.** The first version used it and compiled on
  the scalar backend alone. `transform_point` exists on all four, so the code uses that. This is the
  kind of difference 32-bit ARM would have exposed on the first CI run.

### `input.rs`

- **A pointer that never lifts.** A test that left two fingers down made the next tap do nothing,
  because the tracker still had a second finger. A real host can lose a touch-up too, so the tracker
  has `clear` and the core and the C API have `cancel_pointers`.

### `scripts/build_editor_android.sh`

- **The library check refused the host's libraries.** The script's own test linked against the PC's
  `libm.so.6`, which the phone-library whitelist rightly rejects. A test-only override
  (`EDITOR_EXTRA_NEEDED_OK`) was added, and the failure path is still tested with a library that is
  not on the list.
- **The Rust stage's child process printed "done".** It reported an APK path before any APK existed.
  Only the parent reports now.

### `scripts/tests/editor_android_script_check.sh`

- **The compile stage failed on the stand-in NDK.** The host began to include the NDK's app glue and
  call Java, and the test, which is not run by the workflow, had no such header. It has a stand-in now.
