/* ============================================================================
 * NOTICE: Full documentation, design decisions, and fix history for this file
 * live in docs/mid-editor-ffi.md, section "include/mid_editor.h"
 * ============================================================================
 * C API of the Mid Engine editor core (crate mid-editor-ffi).
 *
 * Written by hand. scripts/build_editor_android.sh checks that every function
 * declared here is exported by the library, and that every exported function
 * is declared here.
 *
 * Threading: a MidEditor is used from one thread. Every function is safe to
 * call with a NULL editor and does nothing.
 *
 * The editor does no I/O. It asks its host to keep and delete prefab files and
 * to set the clipboard (mid_editor_next_request), and the host hands it the
 * files it holds (mid_editor_load_prefab).
 */
#ifndef MID_EDITOR_H
#define MID_EDITOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MidEditor MidEditor;

/* Pointer phases for mid_editor_pointer. */
enum { MID_PHASE_DOWN = 0, MID_PHASE_MOVE = 1, MID_PHASE_UP = 2, MID_PHASE_CANCEL = 3 };

/* The item type and its kinds are also declared by mid_paint_cpu.h, the CPU paint backend's header, with the same layout and the same
 * values. A host that includes both, in either order, gets one declaration: whichever comes second skips its own. */
#ifndef MID_PAINT_CPU_H

/* Paint item kinds. */
enum {
    MID_PAINT_RECT = 0,       /* a,b = x,y   c,d = w,h    extra = corner radius        */
    MID_PAINT_PUSH_CLIP = 1,  /* a,b = x,y   c,d = w,h                                 */
    MID_PAINT_POP_CLIP = 2,   /* nothing                                               */
    MID_PAINT_LINE = 3,       /* a,b = start c,d = end    extra = width                */
    MID_PAINT_TEXT = 4        /* a,b = x,y (top-left)     extra = size, text in pool   */
};

/* One shape. 36 bytes. color is 0xRRGGBBAA. */
typedef struct MidPaintItem {
    uint32_t kind;
    uint32_t color;
    float a, b, c, d;
    float extra;
    uint32_t text_start; /* byte offset into the text pool */
    uint32_t text_len;   /* length in bytes */
} MidPaintItem;

#endif /* MID_PAINT_CPU_H */

/* Returns the width in pixels of UTF-8 text (not NUL-terminated) drawn `size`
 * pixels tall. Called while a frame is being built. */
typedef float (*MidTextMeasureFn)(void *user, const char *text, size_t len, float size);

/* Creates an editor for a screen of width by height pixels. Returns NULL if
 * measure is NULL or creation failed. Release it with mid_editor_free. */
MidEditor *mid_editor_new(float width, float height, MidTextMeasureFn measure, void *user);

/* Releases an editor. NULL is allowed. */
void mid_editor_free(MidEditor *editor);

/* The screen changed size. Sizes that are not positive and finite are ignored. */
void mid_editor_resize(MidEditor *editor, float width, float height);

/* How much of each edge of the screen the system draws over (navigation bar, status bar, notch), in pixels: the editor lays everything out
   inside the rest. Negative and non-finite values count as none; no edge takes more than a quarter of its side. */
void mid_editor_set_insets(MidEditor *editor, float left, float top, float right, float bottom);

/* One pointer event. phase is a MID_PHASE_* value; others are ignored. */
void mid_editor_pointer(MidEditor *editor, int32_t phase, int32_t id, float x, float y);

/* Forget every touch in progress (app paused, or touches lost). */
void mid_editor_cancel_pointers(MidEditor *editor);

/* Advance one frame of dt seconds and build the paint list. */
void mid_editor_frame(MidEditor *editor, float dt);

/* The paint list built by the last mid_editor_frame. The pointer and the text
 * pool stay valid until the next call to mid_editor_frame or mid_editor_free. */
const MidPaintItem *mid_editor_paint_items(const MidEditor *editor, size_t *count);
const char *mid_editor_paint_text(const MidEditor *editor, size_t *len);

/* The version text shown in the top bar (kept to 24 characters). */
void mid_editor_set_version(MidEditor *editor, const char *utf8, size_t len);

/* Adds a line to the console log. */
void mid_editor_log(MidEditor *editor, const char *utf8, size_t len);

/* Request kinds. */
enum {
    MID_REQUEST_WRITE = 1,  /* keep text in the prefab file, replacing what is there */
    MID_REQUEST_REMOVE = 2, /* delete the prefab file */
    MID_REQUEST_COPY = 3,   /* put text on the clipboard */
    MID_REQUEST_SAVE = 4    /* keep text in the project file, replacing what is there */
};

/* Where in the project folder the editor's scene is. At start, a host that has this file hands it to mid_editor_load_scene. */
#define MID_EDITOR_SCENE_PATH "scenes/main.scene.mdix"

/* One thing the editor asks of its host. Both strings are UTF-8 with a NUL after the len bytes. file is a plain name, never a path, except for
 * a save, where it is a path relative to the project folder with '/' between parts that may not exist yet. It is empty for a copy; text is
 * empty for a removal. */
typedef struct MidRequest {
    int32_t kind;
    const char *file;
    size_t file_len;
    const char *text;
    size_t text_len;
} MidRequest;

/* Takes the oldest request the host has not taken: returns 1 and fills *out, or returns 0 (also when out is NULL, and then nothing is taken).
 * Call it after each frame until it returns 0, and do the requests in order. The strings stay valid until the next call of this function or
 * mid_editor_free. */
int32_t mid_editor_next_request(MidEditor *editor, MidRequest *out);

/* Hands the editor a prefab file the host holds; call it for each .mdix file at start. file is its plain name. Returns 1 if it was read and 0 if
 * not: the console says why, and the editor never writes over that file. For a file the host itself cannot read, pass text = NULL, so that the
 * editor leaves it alone too. Reading .mdix needs the library built with mdix support; without it only JSON files are read.
 * Loading can ask for files to be written: a file from before prefabs had IDs is given one. Take the requests after loading too. */
int32_t mid_editor_load_prefab(MidEditor *editor, const char *file, size_t file_len, const char *text, size_t text_len);

/* Hands the editor the scene file the host holds (MID_EDITOR_SCENE_PATH), at start; do not call it if there is none. Returns 1 if the world now
 * shows it and 0 if not: the console says why, and the editor asks before writing over that file. For a file the host itself cannot read,
 * pass text = NULL. Reading it needs the library built with mdix support. */
int32_t mid_editor_load_scene(MidEditor *editor, const char *text, size_t text_len);

/* How many panics were caught inside the library since the editor was
 * created. Nonzero means something is wrong and the log has the details. */
uint32_t mid_editor_panic_count(const MidEditor *editor);

/* The library version as a NUL-terminated string. Never NULL. */
const char *mid_editor_version(void);

#ifdef __cplusplus
}
#endif

#endif /* MID_EDITOR_H */
