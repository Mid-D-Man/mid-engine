#!/usr/bin/env bash
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/mid-editor.md, section "scripts/tests/editor_android_script_check.sh"
# ============================================================================
# Runs scripts/build_editor_android.sh against a stand-in NDK and a stand-in SDK, so its own logic is exercised without Android: the host's
# gcc answers to the NDK's compiler names (and ignores the Android-only link flags), a tiny library stands in for raylib, the Rust stage builds
# for the host's own triple, and the packaging stage uses the real aapt, zipalign and apksigner (the Ubuntu builds, apt packages aapt zipalign
# apksigner and android-sdk-platform-23). It checks the script's success path and the ways it is meant to fail.
# What it cannot check: the real NDK, raylib's Android build, the ARM link, or anything on a phone.
# Needs: gcc, nm, readelf, ar, cargo, a JDK with its headers (keytool, jni.h), unzip, and the packages above.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
script="$root/scripts/build_editor_android.sh"
raylib_headers="${EDITOR_CHECK_RAYLIB_SRC:-}"
if [ -z "$raylib_headers" ] || [ ! -f "$raylib_headers/raylib.h" ]; then
    echo "set EDITOR_CHECK_RAYLIB_SRC to a raylib src directory (for raylib.h)" >&2
    exit 2
fi

unset EDITOR_KEYSTORE_B64 EDITOR_KEYSTORE_PASSWORD
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
pass=0
fail=0
ok() { pass=$((pass + 1)); printf 'ok    %s\n' "$1"; }
bad() { fail=$((fail + 1)); printf 'FAIL  %s\n' "$1"; }
check() { local name="$1"; shift; if "$@" >/dev/null 2>&1; then ok "$name"; else bad "$name"; fi; }

# ---- the stand-ins -------------------------------------------------------------------------------------------------------------------------
ndk="$work/ndk"
bin="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin"
mkdir -p "$bin"
cat > "$bin/armv7a-linux-androideabi29-clang" <<'WRAP'
#!/usr/bin/env bash
# gcc, minus the flags only Android's linker knows, plus whatever FAKE_LINK_EXTRA adds.
args=()
for a in "$@"; do
    case "$a" in
        -Wl,--no-undefined|-Wl,--wrap=fopen|-Wl,--warn-shared-textrel|-llog|-landroid|-lEGL|-lGLESv2|-lOpenSLES) ;;
        *) args+=("$a") ;;
    esac
done
# shellcheck disable=SC2086
exec gcc "${args[@]}" ${FAKE_LINK_EXTRA:-}
WRAP
chmod +x "$bin/armv7a-linux-androideabi29-clang"
ln -s "$(command -v nm)" "$bin/llvm-nm"
ln -s "$(command -v readelf)" "$bin/llvm-readelf"
ln -s "$(command -v ar)" "$bin/llvm-ar"

# The host includes the NDK's app glue on Android, and calls Java through it. The stand-in header has only the fields the host reads, over the
# JDK's jni.h.
glue="$ndk/sources/android/native_app_glue"
jni="$(dirname "$(dirname "$(readlink -f "$(command -v keytool)")")")/include"
if [ ! -f "$jni/jni.h" ]; then
    echo "no jni.h under $jni (install a JDK, not only a JRE)" >&2
    exit 2
fi
mkdir -p "$glue"
cp "$jni/jni.h" "$jni/linux/jni_md.h" "$glue/"
cat > "$glue/android_native_app_glue.h" <<'GLUE'
#include "jni.h"
typedef struct ANativeActivity { JavaVM *vm; jobject clazz; const char *internalDataPath; } ANativeActivity;
struct android_app { ANativeActivity *activity; };
GLUE

sdk="$work/sdk"
mkdir -p "$sdk/build-tools/34.0.0" "$sdk/platforms/android-34"
for t in aapt zipalign apksigner; do ln -s "$(readlink -f "$(command -v "$t")")" "$sdk/build-tools/34.0.0/$t"; done
ln -s /usr/lib/android-sdk/platforms/android-23/android.jar "$sdk/platforms/android-34/android.jar"

# A raylib directory with the real headers and a library that defines only the entry point the link insists on.
fake_raylib() {
    local out="$1"
    mkdir -p "$out/raylib/src"
    cp "$raylib_headers/raylib.h" "$out/raylib/src/"
    printf 'void ANativeActivity_onCreate(void *a, void *b, unsigned long c) { (void)a; (void)b; (void)c; }\n' > "$work/entry.c"
    gcc -c -fPIC "$work/entry.c" -o "$work/entry.o"
    ar rcs "$out/raylib/src/libraylib.a" "$work/entry.o"
}

host_libs="libm.so.6 libc.so.6 ld-linux-x86-64.so.2 libgcc_s.so.1"

run() {  # run <out dir> <stage...>   (extra environment comes from the caller)
    local out="$1"; shift
    ANDROID_NDK_HOME="$ndk" ANDROID_HOME="$sdk" EDITOR_OUT="$out" EDITOR_RUST_TRIPLE=x86_64-unknown-linux-gnu \
        EDITOR_SKIP_ELF_CHECK=1 EDITOR_VERSION_CODE=7 EDITOR_VERSION_NAME=9.8.7 EDITOR_EXTRA_NEEDED_OK="$host_libs" \
        bash "$script" "$@"
}

out="$work/out"
fake_raylib "$out"

fails() {  # fails <message fragment> <command...>: the command must exit nonzero and say the fragment
    local frag="$1"; shift
    local log="$work/fail.log"
    if "$@" > "$log" 2>&1; then return 1; fi
    grep -q -- "$frag" "$log"
}

# ---- the success path ----------------------------------------------------------------------------------------------------------------------
if run "$out" editor compile link package > "$work/run1.log" 2>&1; then ok "editor, compile, link and package run to the end"; else bad "the stages ran to the end"; tail -20 "$work/run1.log"; fi
apk="$out/mid-editor-armv7-debug.apk"
check "the APK exists" test -s "$apk"
badging="$work/badging.txt"
aapt dump badging "$apk" > "$badging" 2>&1 || true
check "package name is com.midmanstudio.mideditor" grep -q "package: name='com.midmanstudio.mideditor'" "$badging"
check "version code and name are filled in" grep -q "versionCode='7' versionName='9.8.7'" "$badging"
check "min and target SDK are filled in" grep -q "sdkVersion:'29'" "$badging"
check "target SDK 34" grep -q "targetSdkVersion:'34'" "$badging"
check "the launcher activity is NativeActivity" grep -q "launchable-activity: name='android.app.NativeActivity'" "$badging"
check "the native code is armeabi-v7a" grep -q "native-code: 'armeabi-v7a'" "$badging"
check "the manifest asks for OpenGL ES 2" grep -q "0x20000" "$badging"
check "the manifest asks for no permission" bash -c "! grep -q 'uses-permission' '$badging'"
listing="$work/listing.txt"
unzip -l "$apk" > "$listing"
check "the APK holds lib/armeabi-v7a/libmain.so" grep -q "lib/armeabi-v7a/libmain.so" "$listing"
check "the font is at assets/assets/fonts/DejaVuSans.ttf, so the host's path works" grep -q "assets/assets/fonts/DejaVuSans.ttf" "$listing"
check "the font's license ships with it" grep -q "assets/assets/fonts/DejaVu-LICENSE.txt" "$listing"
check "the APK signature verifies" bash -c "apksigner verify '$apk'"
dyn="$(nm -D --defined-only "$out/stage/lib/armeabi-v7a/libmain.so")"
check "libmain.so exports ANativeActivity_onCreate" grep -q "ANativeActivity_onCreate" <<<"$dyn"
check "libmain.so contains the editor core" grep -q "mid_editor_new" <<<"$dyn"
check "libmain.so contains the CPU paint backend" grep -q "mid_cpu_render" <<<"$dyn"
check "the log names the matching header" grep -q "mid_editor.h and the library agree" "$work/run1.log"
check "the log names the matching CPU header" grep -q "mid_paint_cpu.h and the library agree" "$work/run1.log"

check "the log names the default paint backend" grep -q "default paint backend: gpu" "$work/run1.log"
EDITOR_DEFAULT_BACKEND=cpu run "$out" compile > "$work/run_cpu.log" 2>&1 || true
check "EDITOR_DEFAULT_BACKEND=cpu compiles and says so" grep -q "default paint backend: cpu" "$work/run_cpu.log"
check "the host's object is built with the CPU default" grep -q "EDITOR_DEFAULT_BACKEND_CPU" "$work/run_cpu.log"

# ---- a second run keeps the signing key ----------------------------------------------------------------------------------------------------
cert1="$(apksigner verify --print-certs "$apk" 2>/dev/null | grep -m1 'SHA-256' || true)"
run "$out" package > "$work/run2.log" 2>&1 || true
cert2="$(apksigner verify --print-certs "$apk" 2>/dev/null | grep -m1 'SHA-256' || true)"
check "a second run reuses the debug keystore" grep -q "using the existing debug keystore" "$work/run2.log"
check "and signs with the same certificate" test -n "$cert1" -a "$cert1" = "$cert2"

# ---- the key from the repository secrets -----------------------------------------------------------------------------------------------
# What .github/workflows/make-editor-key.yml stores: the same key pair under another password. The local keystore is moved away, so only the
# secret can give the same certificate.
export SECRET_PW="s3cret-$RANDOM$RANDOM$RANDOM"
keytool -importkeystore -noprompt -srckeystore "$out/debug.keystore" -srcstorepass android -srcalias mideditordebug -srckeypass android \
    -destkeystore "$work/secret.p12" -deststoretype PKCS12 -deststorepass:env SECRET_PW -destkeypass:env SECRET_PW > "$work/import.log" 2>&1
secret_b64="$(base64 -w0 "$work/secret.p12")"
mv "$out/debug.keystore" "$work/local.keystore"
mkdir -p "$work/tmp"
with_secret() {  # with_secret <base64> <password>: the package stage as the workflow runs it
    EDITOR_KEYSTORE_B64="$1" EDITOR_KEYSTORE_PASSWORD="$2" TMPDIR="$work/tmp" run "$out" package
}
with_secret "$secret_b64" "$SECRET_PW" > "$work/run_secret.log" 2>&1 || true
cert3="$(apksigner verify --print-certs "$apk" 2>/dev/null | grep 'SHA-256' || true)"
check "the secret keystore is used" grep -q "using the signing key from the repository secrets" "$work/run_secret.log"
check "it gives the same certificate as the local key it was made from" test -n "$cert3" -a "$cert1" = "$cert3"
check "the log prints the certificate" grep -q "signing certificate SHA-256: ${cert1##* }" "$work/run_secret.log"
check "the password is not in the log" bash -c "! grep -qF '$SECRET_PW' '$work/run_secret.log'"
check "no local keystore is made when the secret is set" test ! -e "$out/debug.keystore"
check "the decoded keystore is removed" test -z "$(ls -A "$work/tmp")"
check "only one of the two secrets is an error" fails "only one of EDITOR_KEYSTORE_B64" with_secret "$secret_b64" ""
check "only the password is an error too" fails "only one of EDITOR_KEYSTORE_B64" with_secret "" "$SECRET_PW"
check "a secret that is not base64 is an error" fails "is not valid base64" with_secret "***" "$SECRET_PW"
check "a wrong password is an error" fails "apksigner could not sign" with_secret "$secret_b64" "wrong-password"
check "and leaves no APK signed with another key" test ! -e "$apk"
check "and makes no key of its own" test ! -e "$out/debug.keystore"
check "and leaves no decoded keystore" test -z "$(ls -A "$work/tmp")"
mv "$work/local.keystore" "$out/debug.keystore"
# With no key anywhere the script still makes one, and says what that costs.
mv "$out/debug.keystore" "$work/local.keystore"
run "$out" package > "$work/run_new.log" 2>&1 || true
check "a new key is warned about" grep -q "warning: made a NEW signing key" "$work/run_new.log"
mv "$work/local.keystore" "$out/debug.keystore"

# ---- defaults ------------------------------------------------------------------------------------------------------------------------------
ANDROID_NDK_HOME="$ndk" ANDROID_HOME="$sdk" EDITOR_OUT="$out" EDITOR_EXTRA_NEEDED_OK="$host_libs" bash "$script" package > "$work/run3.log" 2>&1 || true
if aapt dump badging "$apk" 2>/dev/null | grep -q "versionCode='1' versionName='0.1.0'"; then ok "version defaults are 1 and 0.1.0"; else bad "version defaults are 1 and 0.1.0"; fi

# ---- the ways it is meant to fail ----------------------------------------------------------------------------------------------------------
check "no NDK is an error that says so" fails "ANDROID_NDK_HOME is not set" env -u ANDROID_NDK_HOME -u NDK_HOME bash "$script" compile
check "no SDK is an error that says so" fails "ANDROID_HOME is not set" env -u ANDROID_HOME -u ANDROID_SDK_ROOT ANDROID_NDK_HOME="$ndk" bash "$script" package
mkdir -p "$work/nosdk"
check "a missing build tool is named" fails "missing" env ANDROID_NDK_HOME="$ndk" ANDROID_HOME="$work/nosdk" EDITOR_OUT="$out" bash "$script" package
check "an unknown stage is refused" fails "unknown stage 'wibble'" run "$out" wibble
check "link before the editor stage says so" fails "not built yet" run "$work/empty" link
mkdir -p "$work/noheaders/raylib/src"
check "compile without raylib.h says so" fails "raylib.h not found" run "$work/noheaders" compile
check "an unknown default paint backend is refused" fails "EDITOR_DEFAULT_BACKEND must be gpu or cpu" env EDITOR_DEFAULT_BACKEND=wibble bash -c "ANDROID_NDK_HOME='$ndk' ANDROID_HOME='$sdk' EDITOR_OUT='$out' bash '$script' compile"

# A header that declares a function the library lacks, and a library function the header lacks.
sed 's|mid_editor_version(void);|mid_editor_version(void);\nvoid mid_editor_missing_one(void);|' "$root/crates/mid-editor-ffi/include/mid_editor.h" > "$work/header_extra.h"
check "a header function the library lacks is caught" fails "lacks functions that mid_editor.h declares: mid_editor_missing_one" env EDITOR_HEADER="$work/header_extra.h" EDITOR_TARGET_DIR="$work/tgt1" bash -c "ANDROID_NDK_HOME='$ndk' ANDROID_HOME='$sdk' EDITOR_OUT='$work/o2' EDITOR_RUST_TRIPLE=x86_64-unknown-linux-gnu bash '$script' editor"
grep -v 'mid_editor_log' "$root/crates/mid-editor-ffi/include/mid_editor.h" > "$work/header_short.h"
check "a library function the header lacks is caught" fails "exports functions that mid_editor.h does not declare: mid_editor_log" env EDITOR_HEADER="$work/header_short.h" EDITOR_TARGET_DIR="$work/tgt1" bash -c "ANDROID_NDK_HOME='$ndk' ANDROID_HOME='$sdk' EDITOR_OUT='$work/o3' EDITOR_RUST_TRIPLE=x86_64-unknown-linux-gnu bash '$script' editor"

# The same two checks for the CPU backend's header.
sed 's|uint32_t mid_cpu_abi_version(void);|uint32_t mid_cpu_abi_version(void);\nvoid mid_cpu_missing_one(void);|' "$root/crates/mid-paint-cpu-ffi/include/mid_paint_cpu.h" > "$work/cpu_header_extra.h"
check "a CPU header function the library lacks is caught" fails "lacks functions that mid_paint_cpu.h declares: mid_cpu_missing_one" env EDITOR_CPU_HEADER="$work/cpu_header_extra.h" EDITOR_TARGET_DIR="$work/tgt1" bash -c "ANDROID_NDK_HOME='$ndk' ANDROID_HOME='$sdk' EDITOR_OUT='$work/o4' EDITOR_RUST_TRIPLE=x86_64-unknown-linux-gnu bash '$script' editor"
grep -v 'mid_cpu_alloc' "$root/crates/mid-paint-cpu-ffi/include/mid_paint_cpu.h" > "$work/cpu_header_short.h"
check "a library function the CPU header lacks is caught" fails "exports functions that mid_paint_cpu.h does not declare: mid_cpu_alloc" env EDITOR_CPU_HEADER="$work/cpu_header_short.h" EDITOR_TARGET_DIR="$work/tgt1" bash -c "ANDROID_NDK_HOME='$ndk' ANDROID_HOME='$sdk' EDITOR_OUT='$work/o5' EDITOR_RUST_TRIPLE=x86_64-unknown-linux-gnu bash '$script' editor"

# A link that pulls in a library the phone does not have.
check "a library the phone lacks is refused" fails "needs libraries the phone does not have" env FAKE_LINK_EXTRA="-Wl,--no-as-needed -lcrypt" bash -c "ANDROID_NDK_HOME='$ndk' ANDROID_HOME='$sdk' EDITOR_OUT='$out' EDITOR_RUST_TRIPLE=x86_64-unknown-linux-gnu EDITOR_SKIP_ELF_CHECK=1 EDITOR_EXTRA_NEEDED_OK='$host_libs' bash '$script' link"

# Code for another architecture must not be packaged (here: the x86-64 library the stand-in toolchain makes).
check "a library that is not 32-bit ARM is refused" fails "is not a 32-bit ELF file" env ANDROID_NDK_HOME="$ndk" ANDROID_HOME="$sdk" EDITOR_OUT="$out" EDITOR_RUST_TRIPLE=x86_64-unknown-linux-gnu EDITOR_EXTRA_NEEDED_OK="$host_libs" bash "$script" link

echo
echo "$pass passed, $fail failed"
[ "$fail" -eq 0 ]
