#!/usr/bin/env bash
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/mid-editor.md, section "scripts/editor_host_selftest.sh"
# ============================================================================
# Builds the editor's C host for a desktop, runs a scripted session on a software renderer (Xvfb and Mesa), and saves screenshots.
# It exercises the real host: the real C file, the real Rust static library (the editor core and the CPU paint backend in one archive)
# through their C headers, and raylib 6.0 (its desktop backend). The session runs twice, once with raylib painting the editor and once
# with the CPU backend painting it (EDITOR_BACKEND=cpu), into shots/ and shots-cpu/.
# What it cannot show is the phone: OpenGL ES 2 with the highp shader, touch input, the NDK link and the APK.
#
# Needs: a C compiler, make, cargo, git, xvfb-run, and the X11 and GL development packages (libx11-dev libxrandr-dev libxinerama-dev
# libxcursor-dev libxi-dev libgl-dev) plus libgl1-mesa-dri for the software renderer.
# Output: build/editor-selftest/shots/*.png and shots-cpu/*.png. Exit 0 when both sessions ran and every expected screenshot was written.
set -euo pipefail
set -E
trap 'printf "error: %s stopped at line %s: %s\n" "$(basename "$0")" "$LINENO" "$BASH_COMMAND" >&2' ERR

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

RAYLIB_TAG="${EDITOR_RAYLIB_TAG:-6.0}"
OUT="${EDITOR_SELFTEST_OUT:-$root/build/editor-selftest}"
RAYLIB_DIR="${EDITOR_RAYLIB_DIR:-$OUT/raylib}"
HOST="$root/apps/editor-android"
FFI="$root/crates/mid-editor-ffi"
CPU_FFI="$root/crates/mid-paint-cpu-ffi"
SHOTS="$OUT/shots"
SHOTS_CPU="$OUT/shots-cpu"
EXPECTED=(01_initial 02_hierarchy_selected 03_inspector 04_console 05_console_1000_cubes 06_view_2d 07_play_mode 08_orbited
    09_prefabs 10_prefab_placed 11_delete_asks 12_scene_saved 13_load_asks 14_scene_loaded)

log() { printf '\n== %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

for tool in cc make cargo git xvfb-run; do command -v "$tool" >/dev/null 2>&1 || die "$tool not found"; done
mkdir -p "$OUT" "$SHOTS" "$SHOTS_CPU"
rm -f "$SHOTS"/*.png "$SHOTS_CPU"/*.png

log "raylib $RAYLIB_TAG for the desktop"
if [ ! -d "$RAYLIB_DIR/src" ]; then
    git clone --depth 1 --branch "$RAYLIB_TAG" https://github.com/raysan5/raylib.git "$RAYLIB_DIR"
fi
if [ ! -f "$RAYLIB_DIR/src/libraylib.a" ]; then
    make -C "$RAYLIB_DIR/src" PLATFORM=PLATFORM_DESKTOP RAYLIB_LIBTYPE=STATIC -j"$(nproc)"
fi
[ -f "$RAYLIB_DIR/src/libraylib.a" ] || die "raylib did not produce libraylib.a"

log "the Rust core, the CPU paint backend and its .mdix fonts reader (mid-editor-ffi with paint-cpu-mdix, release)"
cargo build --release -p mid-editor-ffi --features paint-cpu-mdix
LIB="${CARGO_TARGET_DIR:-$root/target}/release/libmid_editor_ffi.a"
[ -f "$LIB" ] || die "$LIB is missing"

log "the C host with -Wall -Wextra"
cc -std=gnu99 -O1 -Wall -Wextra -Wno-unused-parameter -DPLATFORM_DESKTOP -DEDITOR_SELFTEST -DEDITOR_VERSION='"selftest"' \
    -I"$RAYLIB_DIR/src" -I"$FFI/include" -I"$CPU_FFI/include" "$HOST/main.c" "$LIB" "$RAYLIB_DIR/src/libraylib.a" \
    -lGL -lm -lpthread -ldl -lrt -lX11 -o "$OUT/editor-host-selftest"

# One scripted session, with the editor painted by the backend named in $1 (gpu or cpu), screenshots into $2.
run_session() {
    local backend="$1" dir="$2" missing="" s prefabs="$OUT/prefabs-$1" project="$OUT/project-$1"
    log "the scripted session on a software renderer, painted by the $backend path"
    # The prefab files the host finds at start: one the editor can read, written by hand, and one that is no prefab.
    rm -rf "$prefabs" "$project"
    mkdir -p "$prefabs"
    printf '%s\n' '// Brought to u by MidManStudio' '@CONFIG(' '  version -> "1.0.0"' '  features -> "data"' ')' '' '@DATA(' \
        '  name = "Seed"' '' '  nodes::' '    { id = "Seed", components = [] }' ')' >"$prefabs/Seed.prefab.mdix"
    printf 'not a prefab {\n' >"$prefabs/Broken.prefab.mdix"
    (
        cd "$HOST"
        EDITOR_BACKEND="$backend" EDITOR_SHOTS="$dir" EDITOR_PREFABS="$prefabs" EDITOR_PROJECT="$project" LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a -s "-screen 0 1024x1400x24" "$OUT/editor-host-selftest"
    ) 2>&1 | tail -40
    [ "$(cat "$prefabs/Broken.prefab.mdix")" = 'not a prefab {' ] || die "$backend session: the editor changed a file it could not read"
    [ -s "$project/scenes/main.scene.mdix" ] && [ -s "$project/project.mdix" ] || die "$backend session: no project was saved"
    for s in "${EXPECTED[@]}"; do
        if [ ! -s "$dir/$s.png" ]; then missing="$missing $s"; fi
    done
    [ -z "$missing" ] || die "$backend session: screenshots missing:$missing"
    ls -la "$dir"
}

run_session gpu "$SHOTS"
run_session cpu "$SHOTS_CPU"
echo "self-test passed: ${#EXPECTED[@]} screenshots from each of the two paint paths, in $SHOTS and $SHOTS_CPU"
