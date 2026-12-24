#!/usr/bin/env bash
# tools/macos/build_gpu_native.sh: builds the native GPU process for Apple Silicon (arm64):
# out/gpu-arm64/bb-gpu and its libbbgpu.dylib (docs/macos-native-gpu.md). The game runs with it
# by default once it is built (BB_NATIVE_GPU=0: in one process); the x86-64 build is unaffected.
#   BB_ARCH=arm64 bash tools/macos/setup_deps.sh     # once: native libraries into deps-arm64
#   bash tools/macos/build_gpu_native.sh             # out/gpu-arm64/bb-gpu
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
DEPS=${BB_DEPS_ARM64:-$PWD/deps-arm64}
[[ -f $DEPS/env.sh ]] || { echo "STOP: $DEPS/env.sh missing; run: BB_ARCH=arm64 bash tools/macos/setup_deps.sh" >&2; exit 1; }
# shellcheck disable=SC1091
source "$DEPS/env.sh"
BREW_PREFIX=$( (command -v brew >/dev/null && brew --prefix) || echo /opt/homebrew)
export PATH="$BREW_PREFIX/bin:$PATH"
JOBS=$(sysctl -n hw.ncpu)
mkdir -p out
# update.sh's record of what out/ was built from: no longer true from here on.
rm -f out/.bb-built
# ccache (from setup_deps.sh): files compiled before, on any branch, come from its cache in
# ~/Library/Caches/ccache, at most 10 GB (oldest out first). BB_CCACHE=0: off.
# The compiler is checked by its version output: Apple's /usr/bin/clang is a stub that a
# Command Line Tools update leaves as it is. Clear the cache (ccache -C) after building code you
# do not trust: what it compiled could be served to later builds.
LAUNCHER=()
if [[ ${BB_CCACHE:-1} != 0 ]] && ccache=$(command -v ccache); then
    export CCACHE_MAXSIZE=${CCACHE_MAXSIZE:-10G} CCACHE_COMPILERCHECK=${CCACHE_COMPILERCHECK:-'%compiler% -v'}
    LAUNCHER=(-DCMAKE_C_COMPILER_LAUNCHER="$ccache" -DCMAKE_CXX_COMPILER_LAUNCHER="$ccache")
else
    LAUNCHER=(-UCMAKE_C_COMPILER_LAUNCHER -UCMAKE_CXX_COMPILER_LAUNCHER)
fi

if [[ ! -f gpu/third_party/fsr-vulkan/CMakeLists.txt || ! -f gpu/third_party/imgui/imgui.h ]]; then
    git submodule update --init --recursive
fi
# This port's FSR-Vulkan changes (gpu/patches/fsr-vulkan), applied in name order to the
# submodule's working tree. A mark in the submodule's git directory records the patch set the
# tree was patched with: a tree patched by another set (a branch switch, an update; issue #124
# upstream) is reset and patched again, and a clean tree (update.sh resets it) is patched.
fsr=gpu/third_party/fsr-vulkan
fsr_set=$(cat gpu/patches/fsr-vulkan/*.patch | shasum -a 256 | cut -d' ' -f1)
fsr_mark="$(git -C "$fsr" rev-parse --absolute-git-dir)/bbport-patches"
if [[ $(cat "$fsr_mark" 2>/dev/null) != "$fsr_set" ]] || git -C "$fsr" diff --quiet; then
    if ! git -C "$fsr" diff --quiet || [[ -n $(git -C "$fsr" ls-files --others --exclude-standard) ]]; then
        echo 'FSR-Vulkan: patched by another version of the port; resetting it and patching again'
        git -C "$fsr" checkout -q -- . && git -C "$fsr" clean -qfd
    fi
    rm -f "$fsr_mark"
    for patch in gpu/patches/fsr-vulkan/*.patch; do
        git -C "$fsr" apply "$PWD/$patch" ||
            { echo "STOP: $patch does not apply to FSR-Vulkan" >&2; exit 1; }
    done
    echo "$fsr_set" > "$fsr_mark"
fi

echo "=== GPU library (arm64)"
# BB_NET=OFF: the online module runs in the game process (x86-64 build), never in bb-gpu.
cmake -S gpu -B out/gpu-arm64 -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_SYSTEM_NAME=Darwin -DCMAKE_SYSTEM_PROCESSOR=arm64 \
    -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOSX_DEPLOYMENT_TARGET" \
    -DCMAKE_PREFIX_PATH="$DEPS;$BREW_PREFIX" -DBB_LTO="${BB_LTO:-ON}" -DBB_PGO=off -DBB_NET=OFF \
    -DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON "${LAUNCHER[@]}" \
    > out/gpu-arm64-configure.log 2>&1 ||
    { tail -40 out/gpu-arm64-configure.log >&2; echo "STOP: configure failed (out/gpu-arm64-configure.log)" >&2; exit 1; }
if ! ninja -C out/gpu-arm64 -k 0 -j "$JOBS" bbgpu bb-gpu > out/gpu-arm64-build.log 2>&1; then
    grep -A1 -E ': (fatal )?error:' out/gpu-arm64-build.log | grep -v '^--$' | awk '!seen[$0]++' > out/gpu-arm64-errors.txt
    # The linker's own messages (duplicate or undefined symbols): the lines that name them.
    grep -B1 -A6 -E '^ld: |^duplicate symbol|^Undefined symbols' out/gpu-arm64-build.log | grep -v '^--$' | head -120 >> out/gpu-arm64-errors.txt || true
    head -80 out/gpu-arm64-errors.txt >&2
    echo "STOP: arm64 GPU library build failed: $(grep -cE ': (fatal )?error:' out/gpu-arm64-errors.txt) distinct errors" \
         "(all in out/gpu-arm64-errors.txt, full log out/gpu-arm64-build.log)" >&2
    exit 1
fi
# The library takes the runtime's functions from the executable at load time (flat namespace):
# one missing there would stop bb-gpu before main.
missing=$(comm -23 \
    <(nm -m out/gpu-arm64/libbbgpu.dylib | sed -n 's/.* \(_[^ ]*\) (dynamically looked up).*/\1/p' | sort -u) \
    <(nm -gU out/gpu-arm64/bb-gpu | awk '{print $3}' | sort -u))
if [[ -n $missing ]]; then
    echo "error: bb-gpu does not provide what libbbgpu imports from it:" $missing > out/gpu-arm64-errors.txt
    echo "STOP: bb-gpu does not provide what libbbgpu imports from it:" $missing >&2
    exit 1
fi
echo "Built: out/gpu-arm64/bb-gpu ($(lipo -archs out/gpu-arm64/bb-gpu)) and libbbgpu.dylib"
