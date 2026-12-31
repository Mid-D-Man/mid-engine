/* ============================================================================
 * NOTICE: Full documentation, design decisions, and fix history for this file
 * live in docs/mid-editor.md, section "apps/editor-android/main.c"
 * ============================================================================
 * The native host of the Mid Engine editor: a raylib window, the touch points,
 * a font, and two painters for the core's paint list: raylib's own drawing (the
 * GPU path) and the CPU backend (crates/mid-paint-cpu-ffi, include/mid_paint_cpu.h)
 * into a texture, shapes and text both when the backend's text self-test passes.
 * Everything the editor does lives in the Rust core
 * (crates/mid-editor) behind include/mid_editor.h. What the core asks of its host about prefab files and the clipboard is prefab_files.h.
 *
 * Built two ways: for Android by scripts/build_editor_android.sh (-DPLATFORM_ANDROID
 * -DGRAPHICS_API_OPENGL_ES2), and for a desktop self-test by
 * scripts/editor_host_selftest.sh (-DEDITOR_SELFTEST), which runs a scripted
 * session on a software renderer and saves screenshots.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "raylib.h"
#include "mid_editor.h"
#include "mid_paint_cpu.h"
#if defined(PLATFORM_ANDROID)
#include <android_native_app_glue.h>
struct android_app *GetAndroidApp(void); /* raylib's Android backend defines it */
#endif

#ifndef EDITOR_VERSION
#define EDITOR_VERSION "dev"
#endif

#define FONT_PATH "assets/fonts/DejaVuSans.ttf"       /* the one font the host falls back to when the fonts file gives none */
#define FONTS_MDIX_PATH "assets/fonts/fonts.mdix"     /* the fonts the CPU path draws with, by id; its sources are file names beside it */
#define FONTS_DIR "assets/fonts/"
#define FONT_LOAD_SIZE 64
#define MAX_TOUCH 10
#define MAX_CLIPS 8
#define TEXT_BUF 512
#define CPU_CLEAR 0x1B1B1FFFu /* the dark gray the GPU path clears to, as 0xRRGGBBAA */
#define CPU_SELFTEST_HASH 0xa4f2d86c3ef10871ULL /* the pinned hash of the backend's own scene, see mid_paint_cpu.h */
/* Which painter a build starts on: the GPU path unless built with -DEDITOR_DEFAULT_BACKEND_CPU (scripts/build_editor_android.sh does when
 * EDITOR_DEFAULT_BACKEND=cpu). Three fingers down still switch at run time. */
#if defined(EDITOR_DEFAULT_BACKEND_CPU)
#define DEFAULT_BACKEND_IS_CPU 1
#else
#define DEFAULT_BACKEND_IS_CPU 0
#endif

#ifndef STATS_WINDOW_S
#define STATS_WINDOW_S 4.0 /* seconds of frames behind each timing line in the console */
#endif

#if defined(GRAPHICS_API_OPENGL_ES2)
/* raylib's default ES2 shaders with only the precision changed. Its vertex shader is mediump, which on this phone's GPU has about
 * three decimal digits: screen coordinates past 1000 land a pixel or two off. The game in the Tower of Babylon repository hit the same
 * thing (docs/phone-rendering.md there); this is the same fix. */
static const char *const VS_HIGHP =
    "#version 100                       \n"
    "precision highp float;             \n"
    "attribute vec3 vertexPosition;     \n"
    "attribute vec2 vertexTexCoord;     \n"
    "attribute vec4 vertexColor;        \n"
    "varying vec2 fragTexCoord;         \n"
    "varying vec4 fragColor;            \n"
    "uniform mat4 mvp;                  \n"
    "void main()                        \n"
    "{                                  \n"
    "    fragTexCoord = vertexTexCoord; \n"
    "    fragColor = vertexColor;       \n"
    "    gl_Position = mvp*vec4(vertexPosition, 1.0); \n"
    "}                                  \n";

static const char *const FS_HIGHP =
    "#version 100                       \n"
    "#ifdef GL_FRAGMENT_PRECISION_HIGH  \n"
    "precision highp float;             \n"
    "#else                              \n"
    "precision mediump float;           \n"
    "#endif                             \n"
    "varying vec2 fragTexCoord;         \n"
    "varying vec4 fragColor;            \n"
    "uniform sampler2D texture0;        \n"
    "uniform vec4 colDiffuse;           \n"
    "void main()                        \n"
    "{                                  \n"
    "    vec4 texelColor = texture2D(texture0, fragTexCoord); \n"
    "    gl_FragColor = texelColor*colDiffuse*fragColor;      \n"
    "}                                  \n";
#endif

static Font g_font;
static int g_font_ok = 0;

enum { BACKEND_GPU = 0, BACKEND_CPU = 1 };
static int g_backend = BACKEND_GPU;
static MidCpuText *g_text = NULL; /* the CPU backend's fonts and glyph cache */
static int g_text_ok = 0;         /* the handle holds the font and the backend's own text scene drew the pinned bytes: the CPU path draws and measures its text itself */

static Color color_of(uint32_t c) {
    Color out = { (unsigned char)((c >> 24) & 255), (unsigned char)((c >> 16) & 255), (unsigned char)((c >> 8) & 255), (unsigned char)(c & 255) };
    return out;
}

/* Copies UTF-8 bytes into a NUL-terminated buffer, cutting at the buffer's size. */
static void to_c_string(char *dst, size_t cap, const char *src, size_t len) {
    size_t n = len < cap - 1 ? len : cap - 1;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

/* The editor lays text out with this. On the CPU path the backend's own measure answers, so the width a line is laid out at is the width the
 * backend draws it at; on the GPU path raylib's does, as raylib draws it. The editor measures again every frame, so a switch needs no reset. */
static float measure_cb(void *user, const char *text, size_t len, float size) {
    char buf[TEXT_BUF];
    (void)user;
    if (g_backend == BACKEND_CPU && g_text_ok) {
        float w = 0.0f;
        if (mid_cpu_text_measure(g_text, (const uint8_t *)text, len, size, 0u, &w) == MID_CPU_OK) return w;
    }
    to_c_string(buf, sizeof buf, text, len);
    return MeasureTextEx(g_font, buf, size, 0.0f).x;
}

static void load_font(void) {
    g_font = LoadFontEx(FONT_PATH, FONT_LOAD_SIZE, NULL, 0);
    g_font_ok = g_font.texture.id != 0 && g_font.glyphCount > 0 && g_font.texture.id != GetFontDefault().texture.id;
    if (g_font_ok) {
        SetTextureFilter(g_font.texture, TEXTURE_FILTER_BILINEAR);
    } else {
        g_font = GetFontDefault();
    }
}

static void apply_clip(Rectangle r) {
    BeginScissorMode((int)floorf(r.x), (int)floorf(r.y), (int)ceilf(r.width) + 1, (int)ceilf(r.height) + 1);
}

/* Draws the paint list with raylib. With shapes = 0 only the text is drawn (clips still apply): what the CPU path needs on top of its texture
 * when the backend's text is not in use (g_text_ok is 0), because then the backend skips text items and the host draws them. */
static void draw_paint(const MidEditor *ed, int shapes) {
    size_t n = 0, pool_len = 0;
    const MidPaintItem *items = mid_editor_paint_items(ed, &n);
    const char *pool = mid_editor_paint_text(ed, &pool_len);
    Rectangle clips[MAX_CLIPS];
    int depth = 0;
    char buf[TEXT_BUF];
    size_t i;

    for (i = 0; i < n; i++) {
        const MidPaintItem *it = &items[i];
        switch (it->kind) {
        case MID_PAINT_RECT: {
            Rectangle r = { it->a, it->b, it->c, it->d };
            if (!shapes) break;
            if (it->extra > 0.5f && r.width > 0.0f && r.height > 0.0f) {
                float m = r.width < r.height ? r.width : r.height;
                float roundness = it->extra * 2.0f / m;
                DrawRectangleRounded(r, roundness > 1.0f ? 1.0f : roundness, 6, color_of(it->color));
            } else {
                DrawRectangleRec(r, color_of(it->color));
            }
            break;
        }
        case MID_PAINT_PUSH_CLIP: {
            Rectangle r = { it->a, it->b, it->c, it->d };
            if (depth < MAX_CLIPS) clips[depth] = r;
            depth++;
            apply_clip(r);
            break;
        }
        case MID_PAINT_POP_CLIP:
            if (depth > 0) depth--;
            EndScissorMode();
            if (depth > 0 && depth <= MAX_CLIPS) apply_clip(clips[depth - 1]);
            break;
        case MID_PAINT_LINE: {
            Vector2 p0 = { it->a, it->b }, p1 = { it->c, it->d };
            if (!shapes) break;
            DrawLineEx(p0, p1, it->extra, color_of(it->color));
            break;
        }
        case MID_PAINT_TEXT: {
            Vector2 at = { it->a, it->b };
            if ((size_t)it->text_start + it->text_len <= pool_len) {
                to_c_string(buf, sizeof buf, pool + it->text_start, it->text_len);
                DrawTextEx(g_font, buf, at, it->extra, 0.0f, color_of(it->color));
            }
            break;
        }
        default:
            break;
        }
    }
    while (depth > 0) { depth--; EndScissorMode(); }
}

/* ---- the CPU painter: the backend draws the list into a framebuffer and a texture shows it; the host draws the text only if the backend's text is out of use ---- */
static int g_cpu_ok = 0;      /* the backend's interface version is the one this host was built for */
static int g_cpu_hash_ok = 0; /* and its own scene drew the pinned bytes */
static uint8_t *g_fb = NULL;  /* RGBA8, g_fb_w by g_fb_h, rows g_fb_w * 4 bytes apart */
static Texture2D g_fb_tex;
static int g_fb_w = 0, g_fb_h = 0;

/* What the frames of the current window cost, in milliseconds, and the last render's report. */
typedef struct {
    double start;
    int frames;
    double frame_sum, paint_sum, paint_max, upload_sum, text_sum;
    size_t items;
    MidCpuReport rep;
    uint32_t glyphs, dropped_text; /* of the last render with text */
} Stats;
static Stats g_stats;
static int g_split_pending = 0;         /* the next busy CPU frame also gets timed by kind of shape, once per switch to the CPU path */
static unsigned g_split_done = 0;       /* how many such timings were written, for the self-test */
static unsigned g_cpu_frames_total = 0; /* frames the CPU path drew since start, for the self-test */
static unsigned g_cpu_bad_total = 0;    /* of those, frames whose render failed or reported an unknown or bad shape */

static uint64_t fnv1a64(const uint8_t *p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    while (n--) {
        h ^= *p++;
        h *= 0x100000001b3ULL;
    }
    return h;
}

static void host_log(MidEditor *ed, const char *line) {
    mid_editor_log(ed, line, strlen(line));
#if defined(EDITOR_SELFTEST)
    fprintf(stderr, "host log: %s\n", line); /* so the CI log shows what the console shows */
#endif
}

#include "prefab_files.h"

static size_t paint_count(const MidEditor *ed) {
    size_t n = 0;
    (void)mid_editor_paint_items(ed, &n);
    return n;
}

static void fb_release(void) {
    if (g_fb != NULL) {
        UnloadTexture(g_fb_tex);
        free(g_fb);
    }
    g_fb = NULL;
    g_fb_w = g_fb_h = 0;
}

/* Makes the framebuffer and its texture w by h. Returns 1 when they exist at that size. */
static int fb_ensure(int w, int h) {
    Image img;
    if (w <= 0 || h <= 0) return 0;
    if (g_fb != NULL && w == g_fb_w && h == g_fb_h) return 1;
    fb_release();
    g_fb = (uint8_t *)calloc((size_t)w * (size_t)h, 4u);
    if (g_fb == NULL) return 0;
    img.data = g_fb;
    img.width = w;
    img.height = h;
    img.mipmaps = 1;
    img.format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8;
    g_fb_tex = LoadTextureFromImage(img); /* copies the pixels to the GPU; the host keeps its own buffer */
    if (g_fb_tex.id == 0) {
        free(g_fb);
        g_fb = NULL;
        return 0;
    }
    SetTextureFilter(g_fb_tex, TEXTURE_FILTER_POINT); /* the texture is shown 1:1, a filter would only blur it */
    g_fb_w = w;
    g_fb_h = h;
    return 1;
}

/* Draws the backend's own scene and compares the bytes with the hash pinned in its header: the same bytes on every target, so a match
 * on the phone says the 32-bit ARM build draws what x86_64 and wasm draw. Writes a console line and returns 1 when the backend is usable. */
static int cpu_selftest(char *line, size_t cap) {
    MidPaintItem items[16];
    static uint8_t px[MID_CPU_SELFTEST_WIDTH * MID_CPU_SELFTEST_HEIGHT * 4u];
    MidCpuReport rep;
    int32_t rc;
    uint64_t h;
    size_t n;
    if (mid_cpu_abi_version() != MID_CPU_ABI_VERSION) {
        snprintf(line, cap, "cpu backend: interface %u, host built for %u", (unsigned)mid_cpu_abi_version(), (unsigned)MID_CPU_ABI_VERSION);
        return 0;
    }
    n = mid_cpu_selftest_items(items, 16);
    rc = mid_cpu_render(items, n, NULL, 0, px, sizeof px, MID_CPU_SELFTEST_WIDTH, MID_CPU_SELFTEST_HEIGHT, MID_CPU_SELFTEST_WIDTH * 4u,
                        MID_CPU_SELFTEST_CLEAR, 0, NULL, 0, &rep);
    h = fnv1a64(px, sizeof px);
    if (rc == MID_CPU_OK && h == CPU_SELFTEST_HASH) {
        g_cpu_hash_ok = 1;
        snprintf(line, cap, "cpu selftest: hash ok (%016llx)", (unsigned long long)h);
    } else {
        snprintf(line, cap, "cpu selftest DIFFERS: rc %d, hash %016llx", (int)rc, (unsigned long long)h);
    }
    return 1;
}

/* The one buffer font_bytes_cb hands out. mid_cpu_text_load_fonts copies the bytes before it asks again, so the buffer is freed at the next call
 * and once the load is over. */
static unsigned char *g_font_buf = NULL;

static void font_buf_free(void) {
    if (g_font_buf != NULL) {
        UnloadFileData(g_font_buf);
        g_font_buf = NULL;
    }
}

/* The library asks for the bytes of each font the fonts file names, with the path as written in it (a plain file name, or a path below the
 * file's directory; a path that leaves it is never asked for). On Android raylib reads from the APK's assets, which is the only way to them. */
static const uint8_t *font_bytes_cb(void *user, const char *name, size_t *out_len) {
    char path[256];
    int size = 0;
    (void)user;
    font_buf_free();
    if (snprintf(path, sizeof path, FONTS_DIR "%s", name) >= (int)sizeof path) return NULL;
    g_font_buf = LoadFileData(path, &size);
    if (g_font_buf == NULL || size <= 0) {
        font_buf_free();
        return NULL;
    }
    *out_len = (size_t)size;
    return g_font_buf;
}

/* Reads assets/fonts/fonts.mdix into the empty handle g_text. Returns 1 when at least one font loaded; otherwise writes why to `line` and
 * leaves the handle empty. What the library left out (a font whose file is missing, say) is part of the line. */
static int cpu_text_fonts_from_mdix(char *line, size_t cap) {
    unsigned char *src;
    int size = 0;
    uint8_t msg[256];
    MidCpuFontsReport rep;
    int32_t rc;
    size_t i;
    src = LoadFileData(FONTS_MDIX_PATH, &size);
    if (src == NULL || size <= 0) {
        snprintf(line, cap, "could not read %s", FONTS_MDIX_PATH);
        return 0;
    }
    memset(&rep, 0, sizeof rep);
    msg[0] = 0;
    rc = mid_cpu_text_load_fonts(g_text, src, (size_t)size, font_bytes_cb, NULL, &rep, msg, sizeof msg);
    font_buf_free();
    UnloadFileData(src);
    for (i = 0; msg[i] != 0; i++) {
        if (msg[i] == '\n') msg[i] = '|';
    }
    if (rc == MID_CPU_OK) {
        snprintf(line, cap, "%u of %u fonts from %s%s%s", (unsigned)rep.loaded, (unsigned)rep.listed, FONTS_MDIX_PATH, rep.events > 0u ? ": " : "",
                 rep.events > 0u ? (const char *)msg : "");
        return 1;
    }
    snprintf(line, cap, "%s gave no fonts (code %d): %s", FONTS_MDIX_PATH, (int)rc, (const char *)msg);
    return 0;
}

/* Makes the text handle and puts the fonts in it: the ones fonts.mdix lists, or, when that gives none, the one DejaVu Sans as before. Writes a
 * console line and returns 1 when the handle holds a font. */
static int cpu_text_load(char *line, size_t cap) {
    char why[128];
    unsigned char *data;
    int size = 0;
    uint32_t id = 0;
    int32_t rc;
    g_text = mid_cpu_text_new(0);
    if (g_text == NULL) {
        snprintf(line, cap, "cpu text: no handle, the host draws its own text");
        return 0;
    }
    if (cpu_text_fonts_from_mdix(why, sizeof why)) {
        snprintf(line, cap, "cpu text: %s", why);
        return 1;
    }
    data = LoadFileData(FONT_PATH, &size);
    if (data == NULL || size <= 0) {
        snprintf(line, cap, "cpu text: %s, and could not read %s: the host draws its own text", why, FONT_PATH);
        return 0;
    }
    rc = mid_cpu_text_add_font(g_text, data, (size_t)size, &id);
    UnloadFileData(data);
    if (rc != MID_CPU_OK || id != 0u) {
        snprintf(line, cap, "cpu text: %s, and %s was refused (code %d): the host draws its own text", why, FONT_PATH, (int)rc);
        return 0;
    }
    snprintf(line, cap, "cpu text: %s; using %s alone", why, FONT_PATH);
    return 1;
}

/* Draws the backend's text scene with the fonts of g_text: the same bytes on every target when font 0 is the bundled DejaVu Sans, whose hash is
 * pinned in the header. Only a match turns the backend's text on; otherwise the host keeps drawing its own and says why. */
static int cpu_text_selftest(char *line, size_t cap) {
    MidPaintItem items[16];
    uint8_t pool[64];
    static uint8_t px[MID_CPU_SELFTEST_TEXT_WIDTH * MID_CPU_SELFTEST_TEXT_HEIGHT * 4u];
    MidCpuTextReport rep;
    int32_t rc;
    uint64_t h;
    size_t n, pool_len;
    n = mid_cpu_selftest_text_items(items, 16);
    pool_len = mid_cpu_selftest_text_pool(pool, sizeof pool);
    rc = mid_cpu_render_text(g_text, items, n, pool, pool_len, 0u, NULL, 0, px, sizeof px, MID_CPU_SELFTEST_TEXT_WIDTH, MID_CPU_SELFTEST_TEXT_HEIGHT,
                             MID_CPU_SELFTEST_TEXT_WIDTH * 4u, MID_CPU_SELFTEST_TEXT_CLEAR, 0, NULL, 0, &rep);
    h = fnv1a64(px, sizeof px);
    if (rc == MID_CPU_OK && h == MID_CPU_SELFTEST_TEXT_HASH) {
        snprintf(line, cap, "cpu text selftest: hash ok (%016llx), %u glyphs", (unsigned long long)h, (unsigned)rep.glyphs);
        return 1;
    }
    snprintf(line, cap, "cpu text selftest DIFFERS: rc %d, hash %016llx, %u glyphs, %u dropped; the host draws its own text", (int)rc,
             (unsigned long long)h, (unsigned)rep.glyphs, (unsigned)rep.dropped_text);
    return 0;
}

static void stats_reset(void) {
    memset(&g_stats, 0, sizeof g_stats);
    g_stats.start = GetTime();
}

/* Adds one frame to the window; when the window is over, writes one console line and starts the next. */
static void stats_frame(MidEditor *ed, double frame_s) {
    char line[128];
    double now = GetTime();
    g_stats.frames++;
    g_stats.frame_sum += frame_s * 1000.0;
    if (now - g_stats.start < STATS_WINDOW_S || g_stats.frames < 2) return;
    {
        double n = (double)g_stats.frames, frame_ms = g_stats.frame_sum / n;
        double fps = frame_ms > 0.0 ? 1000.0 / frame_ms : 0.0;
        if (g_backend == BACKEND_CPU) {
            snprintf(line, sizeof line, "cpu paint %.1f (max %.1f) up %.1f text %.1f ms | %.1f fps, %u items, %u glyphs", g_stats.paint_sum / n,
                     g_stats.paint_max, g_stats.upload_sum / n, g_stats.text_sum / n, fps, (unsigned)g_stats.items, (unsigned)g_stats.glyphs);
        } else {
            snprintf(line, sizeof line, "gpu frame %.1f ms | %.1f fps, %u items", frame_ms, fps, (unsigned)g_stats.items);
        }
        host_log(ed, line);
        if (g_backend == BACKEND_CPU && (g_stats.rep.skipped_unknown != 0 || g_stats.rep.skipped_shapes != 0 || g_stats.dropped_text != 0)) {
            snprintf(line, sizeof line, "cpu: %u unknown, %u bad shapes skipped, %u text items dropped", (unsigned)g_stats.rep.skipped_unknown,
                     (unsigned)g_stats.rep.skipped_shapes, (unsigned)g_stats.dropped_text);
            host_log(ed, line);
        }
    }
    stats_reset();
}

static void set_backend(MidEditor *ed, int want) {
    char line[96];
    if (want == BACKEND_CPU) {
        if (!g_cpu_ok) {
            host_log(ed, "cpu backend is not available");
            return;
        }
        if (!fb_ensure(GetScreenWidth(), GetScreenHeight())) {
            host_log(ed, "cpu framebuffer failed, staying on gpu");
            return;
        }
    }
    g_backend = want;
    g_split_pending = want == BACKEND_CPU;
    stats_reset();
    snprintf(line, sizeof line, "paint: %s (three fingers down: %s)", want == BACKEND_CPU ? "cpu" : "gpu", want == BACKEND_CPU ? "gpu" : "cpu");
    host_log(ed, line);
}

/* Times one render of the items of `keep`'s kinds (clips always kept, so the clip stack stays balanced), in milliseconds. `n_in` items go in,
 * `scratch` has room for all of them. */
static double time_subset(const MidPaintItem *items, size_t n_in, MidPaintItem *scratch, int want_kind, int rounded, const uint8_t *pool, size_t pool_len) {
    size_t n = 0, i;
    double t0;
    MidCpuReport rep;
    MidCpuTextReport trep;
    for (i = 0; i < n_in; i++) {
        uint32_t k = items[i].kind;
        if (k == MID_PAINT_PUSH_CLIP || k == MID_PAINT_POP_CLIP) {
            scratch[n++] = items[i];
        } else if ((int)k == want_kind && (k != MID_PAINT_RECT || (items[i].extra > 0.5f) == (rounded != 0))) {
            scratch[n++] = items[i];
        }
    }
    t0 = GetTime();
    if (want_kind == MID_PAINT_TEXT) {
        (void)mid_cpu_render_text(g_text, scratch, n, pool, pool_len, 0u, NULL, 0, g_fb, (size_t)g_fb_w * (size_t)g_fb_h * 4u, (uint32_t)g_fb_w,
                                  (uint32_t)g_fb_h, (size_t)g_fb_w * 4u, CPU_CLEAR, 0, NULL, 0, &trep);
    } else {
        (void)mid_cpu_render(scratch, n, NULL, 0, g_fb, (size_t)g_fb_w * (size_t)g_fb_h * 4u, (uint32_t)g_fb_w, (uint32_t)g_fb_h,
                             (size_t)g_fb_w * 4u, CPU_CLEAR, 0, NULL, 0, &rep);
    }
    return (GetTime() - t0) * 1000.0;
}

/* Once per switch to the CPU path, renders the current list four more times, each with one kind of shape, and writes one console line:
 * what clearing costs, what the plain rectangles cost, the rounded ones and the lines. The frame stalls for the length of those renders. This
 * is how the phone says where its time goes, which a PC cannot say for it. */
static void cpu_split(MidEditor *ed, const MidPaintItem *items, size_t n) {
    MidPaintItem *scratch = (MidPaintItem *)malloc((n + 1u) * sizeof *scratch);
    char line[160];
    double clear_ms, rect_ms, rrect_ms, line_ms, text_ms = 0.0;
    size_t pool_len = 0;
    const uint8_t *pool = (const uint8_t *)mid_editor_paint_text(ed, &pool_len);
    if (scratch == NULL) return;
    (void)time_subset(items, n, scratch, -1, 0, pool, pool_len); /* a warm-up: the first touch of a fresh framebuffer is page faults, not painting */
    clear_ms = time_subset(items, n, scratch, -1, 0, pool, pool_len);
    rect_ms = time_subset(items, n, scratch, MID_PAINT_RECT, 0, pool, pool_len);
    rrect_ms = time_subset(items, n, scratch, MID_PAINT_RECT, 1, pool, pool_len);
    line_ms = time_subset(items, n, scratch, MID_PAINT_LINE, 0, pool, pool_len);
    if (g_text_ok) {
        (void)time_subset(items, n, scratch, MID_PAINT_TEXT, 0, pool, pool_len); /* a warm-up for the glyph cache: masks are made on first use */
        text_ms = time_subset(items, n, scratch, MID_PAINT_TEXT, 0, pool, pool_len);
    }
    free(scratch);
    if (g_text_ok) {
        snprintf(line, sizeof line, "cpu split ms: clear %.1f rect %.1f rrect %.1f line %.1f text %.1f (each with clear)", clear_ms, rect_ms, rrect_ms,
                 line_ms, text_ms);
    } else {
        snprintf(line, sizeof line, "cpu split ms: clear %.1f rect %.1f rrect %.1f line %.1f (each with clear)", clear_ms, rect_ms, rrect_ms, line_ms);
    }
    host_log(ed, line);
    g_split_done++;
}

/* Renders the paint list into the framebuffer and uploads it, timing both. On failure the host goes back to the GPU path. */
static void cpu_paint(MidEditor *ed) {
    size_t n = 0;
    const MidPaintItem *items = mid_editor_paint_items(ed, &n);
    double t0, t1, t2;
    int32_t rc;
    char line[96];
    if (!fb_ensure(GetScreenWidth(), GetScreenHeight())) {
        host_log(ed, "cpu framebuffer failed, back on gpu");
        g_cpu_bad_total++;
        set_backend(ed, BACKEND_GPU);
        return;
    }
    if (g_split_pending && n > 100) {
        g_split_pending = 0;
        cpu_split(ed, items, n);
    }
    t0 = GetTime();
    if (g_text_ok) {
        size_t pool_len = 0;
        const uint8_t *pool = (const uint8_t *)mid_editor_paint_text(ed, &pool_len);
        MidCpuTextReport trep;
        rc = mid_cpu_render_text(g_text, items, n, pool, pool_len, 0u, NULL, 0, g_fb, (size_t)g_fb_w * (size_t)g_fb_h * 4u, (uint32_t)g_fb_w,
                                 (uint32_t)g_fb_h, (size_t)g_fb_w * 4u, CPU_CLEAR, 0, NULL, 0, &trep);
        memcpy(&g_stats.rep, &trep, sizeof g_stats.rep); /* the first eight fields of MidCpuTextReport are those of MidCpuReport, in the same order */
        g_stats.glyphs = trep.glyphs;
        g_stats.dropped_text = trep.dropped_text;
        if (trep.dropped_text != 0 || trep.skipped_glyphs != 0) g_cpu_bad_total++;
    } else {
        rc = mid_cpu_render(items, n, NULL, 0, g_fb, (size_t)g_fb_w * (size_t)g_fb_h * 4u, (uint32_t)g_fb_w, (uint32_t)g_fb_h,
                            (size_t)g_fb_w * 4u, CPU_CLEAR, 0, NULL, 0, &g_stats.rep);
    }
    t1 = GetTime();
    g_cpu_frames_total++;
    if (rc != MID_CPU_OK) {
        snprintf(line, sizeof line, "cpu render failed (code %d), back on gpu", (int)rc);
        host_log(ed, line);
        g_cpu_bad_total++;
        set_backend(ed, BACKEND_GPU);
        return;
    }
    if (g_stats.rep.skipped_unknown != 0 || g_stats.rep.skipped_shapes != 0) g_cpu_bad_total++;
    UpdateTexture(g_fb_tex, g_fb);
    t2 = GetTime();
    g_stats.paint_sum += (t1 - t0) * 1000.0;
    if ((t1 - t0) * 1000.0 > g_stats.paint_max) g_stats.paint_max = (t1 - t0) * 1000.0;
    g_stats.upload_sum += (t2 - t1) * 1000.0;
}

/* ---- touch: raylib reports the points that are down; the core wants down, move, up --------------------------------------------------- */
typedef struct { int id; Vector2 pos; } TouchRec;
static TouchRec g_prev[MAX_TOUCH];
static int g_prev_n = 0;

static int find_touch(const TouchRec *list, int n, int id) {
    int i;
    for (i = 0; i < n; i++) if (list[i].id == id) return i;
    return -1;
}

/* Three fingers down at once switch the paint backend and are not the editor's: the touches in progress are forgotten, and the rest of
 * that touch is ignored until every finger is up. */
static int g_three_down = 0;

static void pump_touch(MidEditor *ed) {
    TouchRec cur[MAX_TOUCH];
    int n = GetTouchPointCount(), i;
    if (n > MAX_TOUCH) n = MAX_TOUCH;
    if (g_three_down) {
        if (n == 0) g_three_down = 0;
        g_prev_n = 0;
        return;
    }
    if (n >= 3 && g_prev_n < 3) {
        g_three_down = 1;
        mid_editor_cancel_pointers(ed);
        set_backend(ed, g_backend == BACKEND_CPU ? BACKEND_GPU : BACKEND_CPU);
        g_prev_n = 0;
        return;
    }
    for (i = 0; i < n; i++) {
        cur[i].id = GetTouchPointId(i);
        cur[i].pos = GetTouchPosition(i);
    }
    for (i = 0; i < n; i++) {
        int was = find_touch(g_prev, g_prev_n, cur[i].id);
        if (was < 0) {
            mid_editor_pointer(ed, MID_PHASE_DOWN, cur[i].id, cur[i].pos.x, cur[i].pos.y);
        } else if (g_prev[was].pos.x != cur[i].pos.x || g_prev[was].pos.y != cur[i].pos.y) {
            mid_editor_pointer(ed, MID_PHASE_MOVE, cur[i].id, cur[i].pos.x, cur[i].pos.y);
        }
    }
    for (i = 0; i < g_prev_n; i++) {
        if (find_touch(cur, n, g_prev[i].id) < 0) {
            mid_editor_pointer(ed, MID_PHASE_UP, g_prev[i].id, g_prev[i].pos.x, g_prev[i].pos.y);
        }
    }
    memcpy(g_prev, cur, sizeof(TouchRec) * (size_t)n);
    g_prev_n = n;
}

#if defined(EDITOR_SELFTEST)
#include "rlgl.h"
/* ---- the desktop self-test: a scripted session that taps by label and saves screenshots ----------------------------------------------- */
static int g_selftest_failed = 0;
static int g_selftest_cpu = 0; /* the session runs on the CPU path (EDITOR_BACKEND=cpu) */

static int find_label(const MidEditor *ed, const char *label, float *x, float *y) {
    size_t n = 0, pool_len = 0, i, want = strlen(label);
    const MidPaintItem *items = mid_editor_paint_items(ed, &n);
    const char *pool = mid_editor_paint_text(ed, &pool_len);
    for (i = 0; i < n; i++) {
        if (items[i].kind == MID_PAINT_TEXT && items[i].text_len == want && (size_t)items[i].text_start + want <= pool_len &&
            memcmp(pool + items[i].text_start, label, want) == 0) {
            *x = items[i].a + 4.0f;
            *y = items[i].b + items[i].extra * 0.5f;
            return 1;
        }
    }
    return 0;
}

static void tap_label(MidEditor *ed, const char *label) {
    float x, y;
    if (!find_label(ed, label, &x, &y)) {
        fprintf(stderr, "selftest: no text \"%s\" on screen\n", label);
        g_selftest_failed = 1;
        return;
    }
    mid_editor_pointer(ed, MID_PHASE_DOWN, 0, x, y);
    mid_editor_pointer(ed, MID_PHASE_UP, 0, x, y);
}

/* The one painted last, which is the one on top: a dialog's button over a row's. */
static void tap_last_label(MidEditor *ed, const char *label) {
    size_t n = 0, pool_len = 0, i, want = strlen(label);
    const MidPaintItem *items = mid_editor_paint_items(ed, &n);
    const char *pool = mid_editor_paint_text(ed, &pool_len);
    for (i = n; i > 0; i--) {
        const MidPaintItem *it = &items[i - 1];
        if (it->kind == MID_PAINT_TEXT && it->text_len == want && (size_t)it->text_start + want <= pool_len &&
            memcmp(pool + it->text_start, label, want) == 0) {
            float x = it->a + 4.0f, y = it->b + it->extra * 0.5f;
            mid_editor_pointer(ed, MID_PHASE_DOWN, 0, x, y);
            mid_editor_pointer(ed, MID_PHASE_UP, 0, x, y);
            return;
        }
    }
    fprintf(stderr, "selftest: no text \"%s\" on screen\n", label);
    g_selftest_failed = 1;
}

static void expect(int true_, const char *what) {
    if (!true_) {
        fprintf(stderr, "selftest: %s\n", what);
        g_selftest_failed = 1;
    }
}

/* Whether the prefab file `name` is there. */
static int prefab_there(const char *name) {
    char path[1400];
    return prefab_path(path, sizeof path, name) && access(path, F_OK) == 0;
}

/* Whether the project file `rel` is there. */
static int project_there(const char *rel) {
    char path[1400];
    return project_path(path, sizeof path, rel) && access(path, F_OK) == 0;
}

/* The status bar's "<n> entities", or an empty string. */
static void entity_label(const MidEditor *ed, char *out, size_t cap) {
    size_t n = 0, pool_len = 0, i;
    const MidPaintItem *items = mid_editor_paint_items(ed, &n);
    const char *pool = mid_editor_paint_text(ed, &pool_len);
    const char *end = " entities";
    size_t tail = strlen(end);
    out[0] = '\0';
    for (i = 0; i < n; i++) {
        size_t len = items[i].text_len;
        if (items[i].kind == MID_PAINT_TEXT && len > tail && len < cap && (size_t)items[i].text_start + len <= pool_len &&
            memcmp(pool + items[i].text_start + len - tail, end, tail) == 0) {
            memcpy(out, pool + items[i].text_start, len);
            out[len] = '\0';
        }
    }
}

static void shot(const char *name) {
    const char *dir = getenv("EDITOR_SHOTS");
    char path[512];
    Image img;
    snprintf(path, sizeof path, "%s/%s.png", dir ? dir : ".", name);
    rlDrawRenderBatchActive(); /* the shot is taken before EndDrawing: draw what raylib has batched so far, or the framebuffer texture is not in it yet */
    img = LoadImageFromScreen();
    if (!ExportImage(img, path)) { fprintf(stderr, "selftest: could not write %s\n", path); g_selftest_failed = 1; }
    UnloadImage(img);
}

/* Returns 1 when the script is over. Called once per frame, after the frame was built and painted, so a label found now is on screen. */
static int selftest_tick(MidEditor *ed, int frame) {
    static char saved_count[64];
    float w = (float)GetScreenWidth(), h = (float)GetScreenHeight();
    switch (frame) {
    case 3:  shot("01_initial"); break;
    case 5:  tap_label(ed, "Cube.002"); break;
    case 8:  shot("02_hierarchy_selected"); break;
    case 10: tap_label(ed, "Inspector"); break;
    case 13: shot("03_inspector"); break;
    case 15: tap_label(ed, "Console"); break;
    case 18: shot("04_console"); break;
    case 20: tap_label(ed, "1000"); break;
    case 40: shot("05_console_1000_cubes"); break;
    case 42: tap_label(ed, "2D"); break;
    case 45: shot("06_view_2d"); break;
    case 47: tap_label(ed, "3D"); break;
    case 48: tap_label(ed, "Play"); break;
    case 80: shot("07_play_mode"); break;
    case 82: mid_editor_pointer(ed, MID_PHASE_DOWN, 0, w * 0.3f, h * 0.2f); break;
    case 83: case 84: case 85: case 86: case 87:
        mid_editor_pointer(ed, MID_PHASE_MOVE, 0, w * 0.3f + (float)(frame - 82) * 60.0f, h * 0.2f + (float)(frame - 82) * 10.0f);
        break;
    case 88: mid_editor_pointer(ed, MID_PHASE_UP, 0, w * 0.3f + 360.0f, h * 0.2f + 60.0f); break;
    case 95: shot("08_orbited"); break;
    /* Prefabs. The script put Seed.prefab.mdix and a file that is none where the host looks. */
    case 96: tap_label(ed, "Edit"); break;
    case 98: tap_label(ed, "Hierarchy"); break;
    case 100: tap_label(ed, "Cube"); break;
    case 102: tap_label(ed, "+"); break;
    case 104: tap_label(ed, "Make prefab"); break;
    case 108:
        shot("09_prefabs");
        expect(prefab_there("Cube.prefab.mdix"), "Make prefab wrote no Cube.prefab.mdix");
        expect(find_label(ed, "Seed", &w, &h), "the prefab file on disk is not listed");
        break;
    case 110: tap_label(ed, "Cube"); break;
    case 115: shot("10_prefab_placed"); break;
    case 117: tap_label(ed, "Copy"); break;
    case 120: {
        const char *clip = GetClipboardText();
        expect(clip != NULL && strstr(clip, "name = \"Cube\"") != NULL, "Copy did not put the prefab on the clipboard");
        break;
    }
    case 122: tap_label(ed, "Delete"); break;
    case 125: shot("11_delete_asks"); break;
    case 127: tap_last_label(ed, "Delete"); break;
    case 130:
        expect(!prefab_there("Cube.prefab.mdix"), "Delete left Cube.prefab.mdix");
        expect(prefab_there("Seed.prefab.mdix"), "Seed.prefab.mdix is gone");
        break;
    /* The scene: save, change the world, load it back, and open a second editor on the saved file as a start does. */
    case 131: tap_label(ed, "SCENE"); break;
    case 133: tap_label(ed, "Save scene"); break;
    case 135:
        shot("12_scene_saved");
        entity_label(ed, saved_count, sizeof saved_count);
        expect(saved_count[0] != '\0', "no entity count on screen");
        expect(project_there(MID_EDITOR_SCENE_PATH), "Save scene wrote no scene file");
        expect(project_there("project.mdix"), "Save scene wrote no project.mdix");
        break;
    case 136: tap_label(ed, "Hierarchy"); break;
    case 138: tap_label(ed, "+"); break;
    case 140: tap_label(ed, "New cube"); break;
    case 143: {
        char now[64];
        entity_label(ed, now, sizeof now);
        expect(strcmp(now, saved_count) != 0, "New cube added nothing");
        tap_label(ed, "Project");
        break;
    }
    case 145: tap_label(ed, "Load saved"); break;
    case 147: shot("13_load_asks"); break;
    case 148: tap_last_label(ed, "Load"); break;
    case 151: {
        char now[64];
        MidEditor *next;
        shot("14_scene_loaded");
        entity_label(ed, now, sizeof now);
        expect(strcmp(now, saved_count) == 0, "Load saved did not put the saved scene back");
        next = mid_editor_new((float)GetScreenWidth(), (float)GetScreenHeight(), measure_cb, NULL);
        expect(next != NULL, "a second editor could not be made");
        if (next != NULL) {
            project_scene_load(next);
            mid_editor_frame(next, 0.016f);
            entity_label(next, now, sizeof now);
            expect(strcmp(now, saved_count) == 0, "a new editor did not open the saved scene");
            mid_editor_free(next);
        }
        break;
    }
    case 152: return 1;
    default: break;
    }
    return 0;
}
#endif

#if defined(PLATFORM_ANDROID)
/* One int from a no-argument method of an object; 0 if it has none. */
static int java_int(JNIEnv *env, jobject obj, const char *name) {
    jmethodID id = (*env)->GetMethodID(env, (*env)->GetObjectClass(env, obj), name, "()I");
    if (id == NULL) {
        (*env)->ExceptionClear(env);
        return 0;
    }
    return (int)(*env)->CallIntMethod(env, obj, id);
}

/* The object a no-argument method returns; NULL if there is no such method or it threw. */
static jobject java_object(JNIEnv *env, jobject obj, const char *name, const char *signature) {
    jmethodID id;
    jobject out;
    if (obj == NULL) return NULL;
    id = (*env)->GetMethodID(env, (*env)->GetObjectClass(env, obj), name, signature);
    if (id == NULL) {
        (*env)->ExceptionClear(env);
        return NULL;
    }
    out = (*env)->CallObjectMethod(env, obj, id);
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
        return NULL;
    }
    return out;
}

/* How much of each edge of the window the system bars cover, as left, top, right, bottom in the pixels raylib draws in. raylib asks for a
   full screen window, which on the A13 runs under the navigation bar. The numbers come from the window's own insets
   (View.getRootWindowInsets, API 23), which are zero on an edge the window does not run under. Returns 0 while there are none to read. */
static int window_insets(float out[4]) {
    struct android_app *app = GetAndroidApp();
    JavaVM *vm = app->activity->vm;
    JNIEnv *env = NULL;
    jobject window, decor, insets;
    int attached = 0, ok = 0;

    if ((*vm)->GetEnv(vm, (void **)&env, JNI_VERSION_1_6) != JNI_OK) {
        if ((*vm)->AttachCurrentThread(vm, &env, NULL) != JNI_OK) return 0;
        attached = 1;
    }
    if ((*env)->PushLocalFrame(env, 16) == 0) {
        window = java_object(env, app->activity->clazz, "getWindow", "()Landroid/view/Window;");
        decor = java_object(env, window, "getDecorView", "()Landroid/view/View;");
        insets = java_object(env, decor, "getRootWindowInsets", "()Landroid/view/WindowInsets;");
        if (insets != NULL) {
            /* The window's pixels, which are raylib's unless it scales the surface. */
            int w = java_int(env, decor, "getWidth"), h = java_int(env, decor, "getHeight");
            if (w > 0 && h > 0) {
                float sx = (float)GetScreenWidth() / (float)w, sy = (float)GetScreenHeight() / (float)h;
                out[0] = sx * (float)java_int(env, insets, "getSystemWindowInsetLeft");
                out[1] = sy * (float)java_int(env, insets, "getSystemWindowInsetTop");
                out[2] = sx * (float)java_int(env, insets, "getSystemWindowInsetRight");
                out[3] = sy * (float)java_int(env, insets, "getSystemWindowInsetBottom");
                ok = 1;
            }
        }
        (*env)->PopLocalFrame(env, NULL);
    }
    if (attached) (*vm)->DetachCurrentThread(vm);
    return ok;
}

/* Keeps the editor clear of the system bars. They are read every half second: they are not there before the first layout, and they change
   when the user switches between buttons and gestures. */
static void update_insets(MidEditor *ed) {
    static float seen[4] = { -1.0f, -1.0f, -1.0f, -1.0f }; /* so that the first reading is logged, even all zeros */
    static unsigned tick;
    float now[4];
    char line[96];
    if (tick++ % 30 != 0 || !window_insets(now)) return;
    if (memcmp(now, seen, sizeof now) == 0) return;
    memcpy(seen, now, sizeof now);
    mid_editor_set_insets(ed, now[0], now[1], now[2], now[3]);
    snprintf(line, sizeof line, "insets: left %.0f top %.0f right %.0f bottom %.0f", now[0], now[1], now[2], now[3]);
    host_log(ed, line);
}
#endif

int main(void) {
    MidEditor *ed;
    int w, h, last_w, last_h;
    char info[160];
#if defined(EDITOR_SELFTEST)
    int frame = 0;
#endif
#if defined(GRAPHICS_API_OPENGL_ES2)
    Shader shader;
    int shader_ok;
#endif

    SetConfigFlags(FLAG_VSYNC_HINT);
#if defined(PLATFORM_ANDROID)
    InitWindow(0, 0, "Mid Editor"); /* 0 by 0: raylib 6.0 uses the display's own resolution, with no letterbox bars */
#else
    InitWindow(540, 1204, "Mid Editor");
#endif
    SetTargetFPS(60);

    load_font();
#if defined(GRAPHICS_API_OPENGL_ES2)
    shader = LoadShaderFromMemory(VS_HIGHP, FS_HIGHP);
    shader_ok = shader.id != 0;
#endif

    w = last_w = GetScreenWidth();
    h = last_h = GetScreenHeight();
    ed = mid_editor_new((float)w, (float)h, measure_cb, NULL);
    if (ed == NULL) {
        TraceLog(LOG_ERROR, "mid_editor_new failed");
        CloseWindow();
        return 1;
    }
    mid_editor_set_version(ed, EDITOR_VERSION, strlen(EDITOR_VERSION));
    snprintf(info, sizeof info, "host: %dx%d, font %s, core %s", w, h, g_font_ok ? "DejaVu Sans" : "raylib default", mid_editor_version());
    mid_editor_log(ed, info, strlen(info));
#if defined(GRAPHICS_API_OPENGL_ES2)
    snprintf(info, sizeof info, "shader: %s", shader_ok ? "highp ES2" : "raylib default (mediump)");
    mid_editor_log(ed, info, strlen(info));
#endif

    g_cpu_ok = cpu_selftest(info, sizeof info);
    host_log(ed, info);
    if (g_cpu_ok) {
        int fonts_ok = cpu_text_load(info, sizeof info);
        host_log(ed, info);
        if (fonts_ok) {
            g_text_ok = cpu_text_selftest(info, sizeof info);
            host_log(ed, info);
        }
    }
    prefab_dir_init();
    prefab_files_load(ed);
    project_scene_load(ed);
#if defined(EDITOR_SELFTEST)
    {
        const char *want = getenv("EDITOR_BACKEND");
        g_selftest_cpu = want != NULL && strcmp(want, "cpu") == 0;
    }
    set_backend(ed, g_selftest_cpu ? BACKEND_CPU : BACKEND_GPU);
#else
    set_backend(ed, DEFAULT_BACKEND_IS_CPU ? BACKEND_CPU : BACKEND_GPU);
#endif

    while (!WindowShouldClose()) {
        double text_t0 = 0.0;
        w = GetScreenWidth();
        h = GetScreenHeight();
        if (w != last_w || h != last_h) {
            mid_editor_resize(ed, (float)w, (float)h);
            last_w = w;
            last_h = h;
        }
#if defined(PLATFORM_ANDROID)
        update_insets(ed);
#endif
#if !defined(EDITOR_SELFTEST)
        pump_touch(ed);
#if defined(PLATFORM_DESKTOP)
        if (IsKeyPressed(KEY_B)) set_backend(ed, g_backend == BACKEND_CPU ? BACKEND_GPU : BACKEND_CPU);
#endif
#endif
        mid_editor_frame(ed, GetFrameTime());
        prefab_requests(ed);
        g_stats.items = paint_count(ed);
        if (g_backend == BACKEND_CPU) cpu_paint(ed); /* before the frame is opened, so the render is not inside the draw calls */

        BeginDrawing();
        ClearBackground((Color){ 0x1B, 0x1B, 0x1F, 0xFF });
#if defined(GRAPHICS_API_OPENGL_ES2)
        if (shader_ok) BeginShaderMode(shader);
#endif
        if (g_backend == BACKEND_CPU) {
            DrawTexture(g_fb_tex, 0, 0, WHITE);
            if (!g_text_ok) {
                text_t0 = GetTime();
                draw_paint(ed, 0);
                g_stats.text_sum += (GetTime() - text_t0) * 1000.0;
            }
        } else {
            draw_paint(ed, 1);
        }
#if defined(GRAPHICS_API_OPENGL_ES2)
        if (shader_ok) EndShaderMode();
#endif
#if defined(EDITOR_SELFTEST)
        if (selftest_tick(ed, frame++)) { EndDrawing(); break; }
#endif
        EndDrawing();
        stats_frame(ed, (double)GetFrameTime());
    }

#if defined(EDITOR_SELFTEST)
    /* The backend's own scene must hash to the pinned value; a session on the CPU path must have stayed there, drawn every frame with the
     * backend and never met an unknown kind, a bad shape or a failed render; a session on the GPU path must not have touched it. */
    if (!g_cpu_hash_ok) { fprintf(stderr, "selftest: the cpu backend's own scene does not hash to the pinned value\n"); g_selftest_failed = 1; }
    if (!g_text_ok) { fprintf(stderr, "selftest: the cpu backend's text scene does not hash to the pinned value\n"); g_selftest_failed = 1; }
    if (g_selftest_cpu && g_split_done != 1) { fprintf(stderr, "selftest: the cpu split was written %u times, not once\n", g_split_done); g_selftest_failed = 1; }
    if (g_selftest_cpu && (g_backend != BACKEND_CPU || g_cpu_frames_total < 50 || g_cpu_bad_total != 0)) {
        fprintf(stderr, "selftest: cpu path: backend %d, %u frames, %u bad\n", g_backend, g_cpu_frames_total, g_cpu_bad_total);
        g_selftest_failed = 1;
    }
    if (!g_selftest_cpu && g_cpu_frames_total != 0) { fprintf(stderr, "selftest: the gpu session used the cpu path\n"); g_selftest_failed = 1; }
    fprintf(stderr, "selftest: backend %s, cpu frames %u, bad %u\n", g_backend == BACKEND_CPU ? "cpu" : "gpu", g_cpu_frames_total, g_cpu_bad_total);
#endif
    if (mid_editor_panic_count(ed) != 0) TraceLog(LOG_ERROR, "the editor core caught %u panic(s)", mid_editor_panic_count(ed));
    mid_editor_free(ed);
    fb_release();
    if (g_text != NULL) mid_cpu_text_free(g_text);
    if (g_font_ok) UnloadFont(g_font);
#if defined(GRAPHICS_API_OPENGL_ES2)
    if (shader_ok) UnloadShader(shader);
#endif
    CloseWindow();
#if defined(EDITOR_SELFTEST)
    return g_selftest_failed;
#else
    return 0;
#endif
}
