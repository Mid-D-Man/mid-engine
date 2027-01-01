# mid-editor-ffi: the C API of the editor core

## Overview

`mid-editor-ffi` exposes `mid-editor` (`docs/mid-editor.md`) to C. It is a `staticlib` (and an `rlib`
for its own tests), declared in `include/mid_editor.h`. It exists so that the core can stay safe
Rust: this crate is the only place with `unsafe`, and it has no `[lints]` table for that reason, like
the other FFI crates in the workspace.

With the `paint-cpu` feature the same static library also carries the CPU paint backend's C ABI
(`mid_cpu_render` and the other `mid_cpu_*` functions of `docs/mid-paint-cpu-ffi.md`). A host links one
Rust static library, because two of them each carry the standard library's symbols and the link
collides, so the backend rides in this one. The feature is off by default: the editor's own tests and
any host that paints with its own drawing do not carry it. The `paint-cpu-mdix` feature is `paint-cpu` and the `mdix` feature of
`mid-paint-cpu-ffi`: it adds `mid_cpu_text_load_fonts`, which reads a `.mdix` fonts file for the host, and pulls in DixScript
(rustc 1.85). The Android build and the desktop self-test use it.

A host creates an editor with `mid_editor_new`, feeds it `mid_editor_pointer` events and
`mid_editor_resize`, calls `mid_editor_frame` once per frame, reads the paint list with
`mid_editor_paint_items` and `mid_editor_paint_text`, and frees it with `mid_editor_free`. The Android
host (`apps/editor-android/main.c`) is the user of this API.

## Modules

### `lib.rs`

**What it does:** the C API. `mid_editor_new` takes the screen size and a text-measure callback;
`mid_editor_resize`, `mid_editor_pointer`, `mid_editor_cancel_pointers` and `mid_editor_frame` feed
the core; `mid_editor_paint_items` and `mid_editor_paint_text` expose the list; `mid_editor_set_version`
and `mid_editor_log` pass text in; `mid_editor_panic_count` and `mid_editor_version` report.

**Decisions:**
- Every entry point runs its body in `catch_unwind` and counts a panic instead of letting it cross
  into C. A caught panic is also written to the console log.
- Every function accepts NULL and does nothing. A bad phase, a non-UTF-8 string or a bad size is
  ignored, never a crash.
- A measure callback that returns a non-finite or negative width falls back to an estimate.
- **`pub use mid_paint_cpu_ffi` under the `paint-cpu` feature** is what makes rustc link that crate, and
  with it the five `mid_cpu_*` functions it exports, into this crate's static library. An unused
  dependency is not linked, so the line is the mechanism and wraps nothing. Checked with `nm`: the
  archive has the five symbols with the feature and none without, 45 KB more on 17.8 MB before the
  link strips it (sandbox, host target, release).

**Tests:** `tests/paint_cpu.rs`, built only with the feature (3 tests): the backend is in the library and
speaks interface version 1; the editor's own paint list, through the pointer a C host passes (the
editor's item cast to the backend's, 36 bytes each), renders with every text item skipped and counted,
nothing unknown and nothing bad, and most of the screen differs from the clear color; two renders of one
frame are the same bytes. Besides that, 3 unit tests and `tests/ffi.rs` (5 tests): a full session through the C API, NULL and bad
input everywhere, the version string, and two checks that read `include/mid_editor.h` against the
source (every declared function is exported and the reverse; the enum values and the item layout match).

**Prefabs:** `mid_editor_load_prefab` takes in a prefab file the host holds, and
`mid_editor_next_request` hands out what the editor wants done (write, remove, copy). The strings of a
`MidRequest` stay valid until the next call of that function or `mid_editor_free`. Reading `.mdix`
needs the `paint-cpu-mdix` feature; without it only JSON prefab files are read. Loading a file can
itself ask for a write: a prefab without an asset ID is given one, and the file is written back.

### `include/mid_editor.h`

**What it does:** the hand-written header. It declares the opaque editor type, the phase and paint
kind constants, the 36-byte `MidPaintItem`, the measure callback type and every function.

**The two paint headers coexist (2026-11-30).** `mid_paint_cpu.h` declares the same item type and the
same five kinds, as `#define`s where this header has an `enum`, and the two did not compile together:
`redefinition of 'struct MidPaintItem'` (checked with gcc on the headers as they were). Each header now
skips the shared declarations when the other has been included, `#ifndef MID_PAINT_CPU_H` here and
`#ifndef MID_EDITOR_H` there, so a host that uses both includes them in either order. The lines
`MID_PAINT_RECT = 0` and the others stay in this file for `tests/ffi.rs`, which reads them.

**Decisions:** the build script checks the header against the built library's symbols in both
directions, so a function cannot be added on one side and forgotten on the other.

**Tests:** the header tests in `tests/ffi.rs`, and the script check.

**Scene files (2026-12-31).** `MID_REQUEST_SAVE` carries a path inside the project, unlike the other
requests' plain file names. `mid_editor_load_scene` is called at start when `MID_EDITOR_SCENE_PATH`
exists, with NULL text if the host cannot read it.

## Verification status

- 8 tests (3 unit, 5 integration) pass on rustc 1.97.1 and 1.75.0, on the default and the scalar
  `mid-math` backend. `clippy --no-deps --all-targets` and `rustfmt` are clean. With `paint-cpu`, 11
  (3 more), on rustc 1.97.1 only, on both math backends, with clippy `--no-deps --all-targets` clean
  (2026-11-30); rustfmt is not installed in the sandbox and 1.75 was not tried.
- Both headers compile together in both include orders and alone, with `-Wall -Wextra -pedantic` under
  `gnu99`, `c99` and `c11` (gcc; clang is not installed in the sandbox).
- The real C host drives it through the header in the desktop self-test (`docs/mid-editor.md`).
- Not verified: the library built for `armv7-linux-androideabi` and linked into `libmain.so`.

- **Prefabs** (2026-12-27, rustc 1.100): 9 tests pass, 12 with `paint-cpu-mdix`.

## CI and Workflows

Tested by the `rust-tests` job of `.github/workflows/editor-android.yml` (host, scalar backend and
32-bit x86), and built for armv7 by its `apk` job.

## Fixes and Problems

None recorded for this crate. The build script's header check (`scripts/build_editor_android.sh`)
guards against the header and the library drifting apart.
