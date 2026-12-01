/* mid_paint_cpu.h -- C interface of the CPU paint backend (mid-paint-cpu-ffi).
 *
 * One call draws a whole paint list into an RGBA8 pixel buffer the host owns.
 * The rules are in docs/mid-paint-cpu.md and docs/mid-ui-contracts.md section 2.
 * The same functions are the wasm export when the crate is built for
 * wasm32-unknown-unknown; there the host fills the module's memory through
 * mid_cpu_alloc.
 */
#ifndef MID_PAINT_CPU_H
#define MID_PAINT_CPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The version of this interface; it changes when a function or struct does. */
#define MID_CPU_ABI_VERSION 1u

/* Return codes. */
#define MID_CPU_OK            0  /* the call succeeded */
#define MID_CPU_BAD_ARGUMENT  1  /* a null pointer or an impossible count */
#define MID_CPU_BAD_SURFACE   2  /* the buffer does not fit width, height, stride */
#define MID_CPU_PANIC         3  /* a panic was caught inside the call */

/* Flags of mid_cpu_render. */
#define MID_CPU_FLAG_LINEAR    1u  /* blend in linear light instead of sRGB */
#define MID_CPU_FLAG_NO_CLEAR  2u  /* draw over the buffer instead of clearing it */

/* Kinds of MidPaintItem. The first five and the item type itself are also declared by mid_editor.h, with the same values and layout.
 * A host that includes both headers, in either order, gets one declaration: whichever comes second skips its own. */
#ifndef MID_EDITOR_H
#define MID_PAINT_RECT       0u  /* a, b = x, y; c, d = width, height; extra = corner radius */
#define MID_PAINT_PUSH_CLIP  1u  /* a, b = x, y; c, d = width, height; extra = 0 */
#define MID_PAINT_POP_CLIP   2u
#define MID_PAINT_LINE       3u  /* a, b = start; c, d = end; extra = width */
#define MID_PAINT_TEXT       4u  /* skipped and counted: the host draws its own text */
#endif
#define MID_PAINT_GLYPHS     5u  /* skipped and counted until a glyph rasterizer exists */
#define MID_PAINT_CUSTOM     6u  /* a, b, c, d = rectangle; text_start = slot id; reported, not drawn */

#ifndef MID_EDITOR_H
/* One shape: 36 bytes, colors 0xRRGGBBAA. Same layout as the editor's paint list. */
typedef struct MidPaintItem {
    uint32_t kind;
    uint32_t color;
    float a, b, c, d;
    float extra;
    uint32_t text_start;
    uint32_t text_len;
} MidPaintItem;
#endif

/* One glyph of a run, as an offset from the run origin. */
typedef struct MidGlyphPos {
    uint32_t glyph;
    float x, y;
} MidGlyphPos;

/* What a render did. */
typedef struct MidCpuReport {
    uint32_t drawn;            /* rectangles, lines, clip pushes and pops */
    uint32_t skipped_text;
    uint32_t skipped_glyphs;
    uint32_t skipped_unknown;  /* kinds this backend does not know */
    uint32_t ignored_pops;     /* pops with no clip open */
    uint32_t closed_clips;     /* clips closed at the end */
    uint32_t skipped_shapes;   /* shapes with a bad value that drew nothing */
    uint32_t slot_count;       /* custom rectangles in the list, even if slots was short */
} MidCpuReport;

/* A rectangle the host fills itself, with the clip in force, in pixels. */
typedef struct MidCpuSlot {
    uint32_t id;
    float x, y, w, h;
    int32_t clip_x0, clip_y0, clip_x1, clip_y1;  /* x1 and y1 exclusive */
} MidCpuSlot;

uint32_t mid_cpu_abi_version(void);

/* Draws a paint list into pixels (RGBA8, bytes R, G, B, A, rows `stride` bytes
 * apart, `pixels_len` bytes long). Unless MID_CPU_FLAG_NO_CLEAR is set the buffer
 * is first cleared to clear_rgba (0xRRGGBBAA). Custom rectangles go to `slots`
 * (at most slot_cap); report->slot_count is the total. glyphs, slots and report
 * may be NULL when unused; items may be NULL when item_count is 0. The regions
 * must not overlap. Returns a MID_CPU_* code and never unwinds into the caller. */
int32_t mid_cpu_render(const MidPaintItem *items, size_t item_count,
                       const MidGlyphPos *glyphs, size_t glyph_count,
                       uint8_t *pixels, size_t pixels_len,
                       uint32_t width, uint32_t height, size_t stride,
                       uint32_t clear_rgba, uint32_t flags,
                       MidCpuSlot *slots, size_t slot_cap,
                       MidCpuReport *report);

/* Zeroed memory for a host without an allocator of its own (JavaScript filling
 * wasm memory). NULL for size 0. Free with mid_cpu_free and the same size. */
uint8_t *mid_cpu_alloc(size_t size);
void mid_cpu_free(uint8_t *ptr, size_t size);

/* The self-test scene: 11 items to render into a 64 x 48 buffer cleared to
 * 0x101830FF. The pixels' FNV-1a 64 hash is 0xa4f2d86c3ef10871 on every target.
 * Returns the item count and writes at most `cap` items to `out` (NULL allowed). */
#define MID_CPU_SELFTEST_WIDTH  64u
#define MID_CPU_SELFTEST_HEIGHT 48u
#define MID_CPU_SELFTEST_CLEAR  0x101830FFu
size_t mid_cpu_selftest_items(MidPaintItem *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* MID_PAINT_CPU_H */
