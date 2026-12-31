/* ============================================================================
 * NOTICE: Full documentation, design decisions, and fix history for this file
 * live in docs/mid-editor.md, section "apps/editor-android/prefab_files.h"
 * ============================================================================
 * Where the host keeps the editor's prefab files and its project (the scene), and the clipboard. The editor core does no I/O: it queues requests
 * (mid_editor_next_request) and takes the files back (mid_editor_load_prefab, mid_editor_load_scene). To keep them somewhere else, this is the
 * file to change.
 * Included once, by main.c, after host_log.
 *
 * Android: <internal data path>/prefabs and <internal data path>/project, private to the app. Desktop: the directories in EDITOR_PREFABS and
 * EDITOR_PROJECT, or ./prefabs and ./project.
 *
 * Plain POSIX calls rather than fopen: raylib wraps fopen on Android, to read the APK's assets and to move writes under its own path.
 */
#ifndef MID_EDITOR_PREFAB_FILES_H
#define MID_EDITOR_PREFAB_FILES_H

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

/* A file larger than this is left alone: it is not one the editor made. 5000 cubes make a scene of about 3 MiB. */
#define PREFAB_MAX_BYTES (1024 * 1024)
#define SCENE_MAX_BYTES (16 * 1024 * 1024)

static char g_prefab_dir[1024];
static char g_project_dir[1024];

static void prefab_dir_init(void) {
#if defined(PLATFORM_ANDROID)
    snprintf(g_prefab_dir, sizeof g_prefab_dir, "%s/prefabs", GetAndroidApp()->activity->internalDataPath);
    snprintf(g_project_dir, sizeof g_project_dir, "%s/project", GetAndroidApp()->activity->internalDataPath);
#else
    const char *dir = getenv("EDITOR_PREFABS"), *project = getenv("EDITOR_PROJECT");
    snprintf(g_prefab_dir, sizeof g_prefab_dir, "%s", dir != NULL && dir[0] != '\0' ? dir : "prefabs");
    snprintf(g_project_dir, sizeof g_project_dir, "%s", project != NULL && project[0] != '\0' ? project : "project");
#endif
}

/* The path of the prefab file `name`. Returns 0 for anything but a plain, visible file name that fits. */
static int prefab_path(char *out, size_t cap, const char *name) {
    int n;
    if (name[0] == '\0' || name[0] == '.' || strchr(name, '/') != NULL) return 0;
    n = snprintf(out, cap, "%s/%s", g_prefab_dir, name);
    return n > 0 && (size_t)n < cap;
}

/* The bytes of the file at `path` and their count, to be freed; NULL if it is not a regular file, is over `max` bytes or cannot be read. */
static char *prefab_read(const char *path, size_t max, size_t *len) {
    struct stat st;
    char *data = NULL;
    size_t got = 0, size;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0 && (size_t)st.st_size <= max) {
        size = (size_t)st.st_size;
        data = (char *)malloc(size + 1u);
        while (data != NULL && got < size) {
            ssize_t n = read(fd, data + got, size - got);
            if (n > 0) got += (size_t)n;
            else if (n == 0) break;
            else if (errno != EINTR) { free(data); data = NULL; }
        }
    }
    close(fd);
    if (data != NULL) *len = got;
    return data;
}

static int prefab_is_file_name(const char *name) {
    size_t n = strlen(name);
    return name[0] != '.' && n > 5 && strcmp(name + n - 5, ".mdix") == 0;
}

static int prefab_by_name(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

/* Hands the editor every prefab file, in name order. One that cannot be read is named to it all the same, so that it is never written over. */
static void prefab_files_load(MidEditor *ed) {
    DIR *dir = opendir(g_prefab_dir);
    struct dirent *entry;
    char **names = NULL, path[1400], line[256];
    size_t count = 0, room = 0, i;
    if (dir == NULL) {
        if (errno != ENOENT) {
            snprintf(line, sizeof line, "prefabs: cannot open %.160s: %s", g_prefab_dir, strerror(errno));
            host_log(ed, line);
        }
        return;
    }
    while ((entry = readdir(dir)) != NULL) {
        char *copy;
        if (!prefab_is_file_name(entry->d_name)) continue;
        if (count == room) {
            char **more = (char **)realloc(names, (room + 32u) * sizeof *names);
            if (more == NULL) break;
            names = more;
            room += 32u;
        }
        copy = strdup(entry->d_name);
        if (copy == NULL) break;
        names[count++] = copy;
    }
    closedir(dir);
    if (count > 1) qsort(names, count, sizeof *names, prefab_by_name);
    for (i = 0; i < count; i++) {
        size_t len = 0;
        char *text = prefab_path(path, sizeof path, names[i]) ? prefab_read(path, PREFAB_MAX_BYTES, &len) : NULL;
        (void)mid_editor_load_prefab(ed, names[i], strlen(names[i]), text, len);
        free(text);
        free(names[i]);
    }
    free(names);
}

static int prefab_write_all(int fd, const char *data, size_t len) {
    while (len > 0) {
        ssize_t n = write(fd, data, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        data += n;
        len -= (size_t)n;
    }
    return 1;
}

/* Writes `tmp`, syncs it and renames it over `path`, so that `path` is never left half written. */
static int file_replace(const char *tmp, const char *path, const char *text, size_t len) {
    int fd, ok;
    fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return 0;
    ok = prefab_write_all(fd, text, len) && fsync(fd) == 0;
    ok = close(fd) == 0 && ok;
    ok = ok && rename(tmp, path) == 0;
    if (!ok) (void)unlink(tmp);
    return ok;
}

static int prefab_file_write(const char *name, const char *text, size_t len) {
    char path[1400], tmp[1400];
    if (!prefab_path(path, sizeof path, name)) return 0;
    if (mkdir(g_prefab_dir, 0700) != 0 && errno != EEXIST) return 0;
    snprintf(tmp, sizeof tmp, "%s/.write.tmp", g_prefab_dir);
    return file_replace(tmp, path, text, len);
}

/* The path of `rel` in the project. Returns 0 for one that is empty, absolute, has a backslash or a "." or ".." part, or does not fit. */
static int project_path(char *out, size_t cap, const char *rel) {
    const char *part = rel;
    int n;
    if (strchr(rel, '\\') != NULL) return 0;
    for (;;) {
        size_t size = strcspn(part, "/");
        if (size == 0 || (size == 1 && part[0] == '.') || (size == 2 && part[0] == '.' && part[1] == '.')) return 0;
        if (part[size] == '\0') break;
        part += size + 1;
    }
    n = snprintf(out, cap, "%s/%s", g_project_dir, rel);
    return n > 0 && (size_t)n < cap;
}

/* Writes a file of the project, making the folders on the way. */
static int project_file_write(const char *rel, const char *text, size_t len) {
    char path[1400], tmp[1408];
    char *slash;
    if (!project_path(path, sizeof path, rel)) return 0;
    if (mkdir(g_project_dir, 0700) != 0 && errno != EEXIST) return 0;
    for (slash = strchr(path + strlen(g_project_dir) + 1, '/'); slash != NULL; slash = strchr(slash + 1, '/')) {
        int made;
        *slash = '\0';
        made = mkdir(path, 0700) == 0 || errno == EEXIST;
        *slash = '/';
        if (!made) return 0;
    }
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    return file_replace(tmp, path, text, len);
}

/* Hands the editor the saved scene, if there is one. One that cannot be read is named to it all the same, so that it asks before replacing it. */
static void project_scene_load(MidEditor *ed) {
    char path[1400], line[128];
    char *text;
    size_t len = 0;
    double from;
    if (!project_path(path, sizeof path, MID_EDITOR_SCENE_PATH)) return;
    if (access(path, F_OK) != 0 && errno == ENOENT) return;
    from = GetTime();
    text = prefab_read(path, SCENE_MAX_BYTES, &len);
    if (mid_editor_load_scene(ed, text, len)) {
        snprintf(line, sizeof line, "scene: %u bytes read in %.0f ms", (unsigned)len, (GetTime() - from) * 1000.0);
        host_log(ed, line);
    }
    free(text);
}

static int prefab_file_remove(const char *name) {
    char path[1400];
    if (!prefab_path(path, sizeof path, name)) return 0;
    return unlink(path) == 0 || errno == ENOENT;
}

/* Puts UTF-8 text on the clipboard. raylib's Android backend has none, so there it goes through ClipboardManager. Returns 1 if it did. */
static int clipboard_set(const char *text, size_t len) {
#if defined(PLATFORM_ANDROID)
    struct android_app *app = GetAndroidApp();
    JavaVM *vm = app->activity->vm;
    JNIEnv *env = NULL;
    int attached = 0, ok = 0;

    if ((*vm)->GetEnv(vm, (void **)&env, JNI_VERSION_1_6) != JNI_OK) {
        if ((*vm)->AttachCurrentThread(vm, &env, NULL) != JNI_OK) return 0;
        attached = 1;
    }
    if ((*env)->PushLocalFrame(env, 16) == 0) {
        /* Each step runs only if the one before gave something and threw nothing. */
#define OK(x) ((x) != NULL && !(*env)->ExceptionCheck(env))
        jobject activity = app->activity->clazz, manager, string, clip;
        jclass activity_class, string_class, clip_class;
        jmethodID get_service, from_bytes, plain_text, set_clip;
        jstring service, charset, label;
        jbyteArray bytes;

        activity_class = (*env)->GetObjectClass(env, activity);
        if (OK(activity_class) &&
            OK(get_service = (*env)->GetMethodID(env, activity_class, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;")) &&
            OK(service = (*env)->NewStringUTF(env, "clipboard")) &&
            OK(manager = (*env)->CallObjectMethod(env, activity, get_service, service)) &&
            /* From bytes, not NewStringUTF: Java's modified UTF-8 is not UTF-8 above U+FFFF. */
            OK(string_class = (*env)->FindClass(env, "java/lang/String")) &&
            OK(from_bytes = (*env)->GetMethodID(env, string_class, "<init>", "([BLjava/lang/String;)V")) &&
            OK(bytes = (*env)->NewByteArray(env, (jsize)len))) {
            (*env)->SetByteArrayRegion(env, bytes, 0, (jsize)len, (const jbyte *)text);
            if (OK(charset = (*env)->NewStringUTF(env, "UTF-8")) &&
                OK(string = (*env)->NewObject(env, string_class, from_bytes, bytes, charset)) &&
                OK(clip_class = (*env)->FindClass(env, "android/content/ClipData")) &&
                OK(plain_text = (*env)->GetStaticMethodID(env, clip_class, "newPlainText",
                                                          "(Ljava/lang/CharSequence;Ljava/lang/CharSequence;)Landroid/content/ClipData;")) &&
                OK(label = (*env)->NewStringUTF(env, "prefab")) &&
                OK(clip = (*env)->CallStaticObjectMethod(env, clip_class, plain_text, label, string)) &&
                OK(set_clip = (*env)->GetMethodID(env, (*env)->GetObjectClass(env, manager), "setPrimaryClip", "(Landroid/content/ClipData;)V"))) {
                (*env)->CallVoidMethod(env, manager, set_clip, clip);
                ok = !(*env)->ExceptionCheck(env);
            }
        }
#undef OK
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        (*env)->PopLocalFrame(env, NULL);
    }
    if (attached) (*vm)->DetachCurrentThread(vm);
    return ok;
#else
    (void)len;
    SetClipboardText(text); /* the text has a NUL after it */
    return 1;
#endif
}

/* Does what the editor has asked for, in order. Called once a frame. */
static void prefab_requests(MidEditor *ed) {
    MidRequest r;
    char line[256];
    while (mid_editor_next_request(ed, &r)) {
        const char *failed = NULL;
        switch (r.kind) {
        case MID_REQUEST_WRITE:
            if (!prefab_file_write(r.file, r.text, r.text_len)) failed = "write";
            break;
        case MID_REQUEST_REMOVE:
            if (!prefab_file_remove(r.file)) failed = "delete";
            break;
        case MID_REQUEST_SAVE:
            if (!project_file_write(r.file, r.text, r.text_len)) failed = "save";
            break;
        case MID_REQUEST_COPY:
            if (!clipboard_set(r.text, r.text_len)) failed = "copy";
            break;
        default:
            break;
        }
        if (failed != NULL) {
            snprintf(line, sizeof line, "files: could not %s %s", failed, r.file);
            host_log(ed, line);
        }
    }
}

#endif /* MID_EDITOR_PREFAB_FILES_H */
