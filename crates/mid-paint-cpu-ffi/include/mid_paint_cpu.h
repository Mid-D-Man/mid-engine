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
#define MID_CPU_ABI_VERSION 3u  /* 2 added the text handle and mid_cpu_render_text; 3 added mid_cpu_text_load_fonts (a build with the mdix feature); the earlier calls are unchanged */

/* Return codes. */
#define MID_CPU_OK            0  /* the call succeeded */
#define MID_CPU_BAD_ARGUMENT  1  /* a null pointer or an impossible count */
#define MID_CPU_BAD_SURFACE   2  /* the buffer does not fit width, height, stride */
#define MID_CPU_PANIC         3  /* a panic was caught inside the call */
#define MID_CPU_BAD_FONT      4  /* mid_cpu_text_add_font: the bytes are not a font (TrueType outlines only) */
#define MID_CPU_BAD_FONTS_SOURCE 5  /* mid_cpu_text_load_fonts: the text is not UTF-8, or DixScript would not read it */
#define MID_CPU_NO_FONTS      6  /* mid_cpu_text_load_fonts: no font in the file could be loaded; the handle is as it was */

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
#define MID_PAINT_TEXT       4u  /* top left (a, b), extra = height in pixels from the top of the font's ascent to the bottom of its descent
                                  * (a font size as raylib reads it), text_start and text_len = UTF-8 bytes of the text pool.
                                  * mid_cpu_render skips and counts it; mid_cpu_render_text draws it */
#endif
#define MID_PAINT_GLYPHS     5u  /* a, b = baseline origin; c = font index; extra = em size in pixels (not a height); text_start and text_len = a range
                                  * of the glyph pool. mid_cpu_render skips and counts it; mid_cpu_render_text draws it */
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

/* What mid_cpu_render_text did: the fields of MidCpuReport in the same order, then the text fields. A separate struct,
 * so that a host built for version 1 still passes the size it was built with to mid_cpu_render. */
typedef struct MidCpuTextReport {
    uint32_t drawn;            /* a text item that became a glyph item counts once */
    uint32_t skipped_text;     /* always 0 here: text items are lowered first */
    uint32_t skipped_glyphs;   /* glyph items whose font, size, origin or glyph range could not be read */
    uint32_t skipped_unknown;
    uint32_t ignored_pops;
    uint32_t closed_clips;
    uint32_t skipped_shapes;
    uint32_t slot_count;
    uint32_t glyphs;           /* glyphs blended, or with nothing to blend (a space) */
    uint32_t left_out_glyphs;  /* entries of drawn runs not drawn: a bad position (not finite, or beyond 100,000 px) or a mask too big */
    uint32_t dropped_text;     /* text items not drawn: not UTF-8, range outside the pool, size or origin not finite and positive, or no such font */
} MidCpuTextReport;

/* What the glyph cache of a handle has done and holds. */
typedef struct MidCpuTextStats {
    uint64_t hits, misses, clears, uncached;
    uint64_t cache_bytes, cache_entries;
} MidCpuTextStats;

/* Fonts and the glyph cache, for drawing text. Opaque. One thread at a time. */
typedef struct MidCpuText MidCpuText;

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

/* ---- Text (since version 2) ----------------------------------------------------------------------------------------
 * A handle holds fonts and a cache of glyph masks. Make one, add the fonts, draw with mid_cpu_render_text as often as
 * wanted, free it. Masks are made on first use and kept within the byte budget (cache_bytes, 0 for the default 4 MiB);
 * when the next mask does not fit the cache is emptied. A cache changes only how long a picture takes. */
MidCpuText *mid_cpu_text_new(size_t cache_bytes);          /* NULL only if a panic was caught */
void mid_cpu_text_free(MidCpuText *text);                  /* NULL is allowed */

/* Adds a TrueType font (bytes are copied) and writes its id to out_id (NULL allowed): ids are 0, 1, 2... in order added.
 * MID_CPU_BAD_FONT when the bytes are not a font; OpenType with CFF outlines is not accepted. A collection gives its first font. */
int32_t mid_cpu_text_add_font(MidCpuText *text, const uint8_t *bytes, size_t len, uint32_t *out_id);

/* Sets the fonts to try, in order, for a character `font` lacks: `count` ids of fonts added with mid_cpu_text_add_font (0 clears the list).
 * A font's own fallbacks are tried before the next one, each font once, so a list may name the font itself or a font that names this one.
 * An id of no font is skipped when the search meets it, so a fallback may be named before it is added. MID_CPU_BAD_ARGUMENT if `font` is
 * not a font of the handle. All fonts of a text are drawn at one em size; a text's line height is that of its own font. */
int32_t mid_cpu_text_set_fallbacks(MidCpuText *text, uint32_t font, const uint32_t *ids, size_t count);
/* The general fallbacks: tried after a text's font and its own fallbacks, for any character still missing (0 clears them). */
int32_t mid_cpu_text_set_general_fallbacks(MidCpuText *text, const uint32_t *ids, size_t count);

/* ---- Fonts from a .mdix file (since version 3; only in a build with the `mdix` feature) --------------------------------
 * The host's way to the bytes of a font. `name` is the path as written in the file (a plain file name beside it, no `..`, no absolute path;
 * such a path is never asked for) or the block id of a `source_raw`, NUL-terminated. Return a pointer to the bytes and write their count to
 * *out_len, or return NULL for "no bytes". The bytes are copied before the next call, so they need to stay valid only until the callback is
 * called again or mid_cpu_text_load_fonts returns: a host that reads each file into one buffer may free it at the next call and after the load. */
typedef const uint8_t *(*MidCpuFontBytes)(void *user, const char *name, size_t *out_len);

/* What a load did. `listed`: definitions read from the file's fonts list. `loaded`: fonts now in the handle. `events`: lines of message.
 * `messages_len`: bytes of the whole message text (lines joined with '\n'), which can exceed the room given. */
typedef struct MidCpuFontsReport {
    uint32_t listed;
    uint32_t loaded;
    uint32_t events;
    size_t messages_len;
} MidCpuFontsReport;

/* Reads the fonts:: list of the .mdix text `source` (UTF-8, not NUL-terminated) and loads each font with the bytes `bytes` gives (asked once for
 * each definition, in the order of the file). When at least one font loads they replace EVERY font of the handle: ids start again at 0 in the
 * order of the file (the first font that loads is 0), the fallback lists and general fallbacks the file gave are set, and the glyph cache is
 * emptied. What was left out comes back as lines in out_messages (messages_cap bytes, NUL-terminated, cut at a character boundary; NULL or 0 for
 * none) and as counts in out_report (NULL allowed): a bad record, a path outside the file's directory, a font the host had no bytes for, bytes
 * that are not a font. MID_CPU_OK when at least one font loaded; MID_CPU_BAD_FONTS_SOURCE when the text is not UTF-8 or DixScript refused it;
 * MID_CPU_NO_FONTS when nothing loaded; MID_CPU_BAD_ARGUMENT for a NULL handle, callback or source (with a length above 0). On every code but
 * MID_CPU_OK the handle is as it was, and the report and messages are still written, so a host can go on with the fonts it had. */
int32_t mid_cpu_text_load_fonts(MidCpuText *text, const uint8_t *source, size_t source_len,
                                MidCpuFontBytes bytes, void *user,
                                MidCpuFontsReport *out_report, uint8_t *out_messages, size_t messages_cap);

int32_t mid_cpu_text_clear_cache(MidCpuText *text);
int32_t mid_cpu_text_stats(const MidCpuText *text, MidCpuTextStats *out);

/* The width in pixels of `len` bytes of UTF-8 text as a text item `size` pixels tall (see MID_PAINT_TEXT) in font `font`: its widest line, only a newline breaking lines. It
 * is the width mid_cpu_render_text draws a text item of the same bytes, size and font at, to the last bit, so a host that lays text out
 * with this and draws it with that has no mismatch. A font the handle lacks measures half an em a character, `size` being the em; a size that is not finite
 * and positive measures 0. Bytes that are not UTF-8 give MID_CPU_BAD_ARGUMENT and leave *out_width alone. */
int32_t mid_cpu_text_measure(const MidCpuText *text, const uint8_t *bytes, size_t len, float size, uint32_t font, float *out_width);

/* mid_cpu_render, and the text drawn. Each text item (kind 4) is shaped in font default_font with its top left at (a, b) and
 * extra pixels tall; the first baseline is b plus the font's ascent at the em that height makes, and a newline starts a line one line
 * height lower. Glyph items (kind 5) read their entries from `glyphs`, the font index from c. text_pool may be NULL when
 * text_pool_len is 0. A text item that cannot be drawn is dropped and counted in report->dropped_text. */
int32_t mid_cpu_render_text(MidCpuText *text,
                            const MidPaintItem *items, size_t item_count,
                            const uint8_t *text_pool, size_t text_pool_len,
                            uint32_t default_font,
                            const MidGlyphPos *glyphs, size_t glyph_count,
                            uint8_t *pixels, size_t pixels_len,
                            uint32_t width, uint32_t height, size_t stride,
                            uint32_t clear_rgba, uint32_t flags,
                            MidCpuSlot *slots, size_t slot_cap,
                            MidCpuTextReport *report);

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

/* The text self-test scene: 3 items (a rounded panel and two text items) and a 39 byte text pool, to render with
 * mid_cpu_render_text, font 0 being apps/editor-android/assets/fonts/DejaVuSans.ttf, into a 200 x 80 buffer cleared to
 * 0x101830FF. The pixels' FNV-1a 64 hash is 0x8a00c6cb0efa4c91 (pinned on x86_64; the phone and wasm compare). Another
 * font gives another hash. Each returns the count or length and writes at most `cap` (NULL allowed). */
#define MID_CPU_SELFTEST_TEXT_WIDTH  200u
#define MID_CPU_SELFTEST_TEXT_HEIGHT 80u
#define MID_CPU_SELFTEST_TEXT_CLEAR  0x101830FFu
#define MID_CPU_SELFTEST_TEXT_HASH   0x8a00c6cb0efa4c91ULL
size_t mid_cpu_selftest_text_items(MidPaintItem *out, size_t cap);
size_t mid_cpu_selftest_text_pool(uint8_t *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* MID_PAINT_CPU_H */
