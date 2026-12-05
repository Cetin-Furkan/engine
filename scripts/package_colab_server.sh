#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

OUT_TAR="${1:-build/sim_server_colab.tar.gz}"
STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGE_DIR"' EXIT

PKG_ROOT="$STAGE_DIR/sim_server_colab"
mkdir -p "$PKG_ROOT"

# Ensure release SPVs exist (zero slangc required on Colab!)
if [ ! -f build/release/gen_granbox/gran_nsa_integrate.comp.spv ] || \
   [ ! -f build/release/gen_concrete/pd_nsa_force.comp.spv ] || \
   [ ! -f build/release/gen_concrete_rve/rve_reduce_global.comp.spv ]; then
    echo "[package_colab] Building release SPVs first..."
    make -j4 MODE=release sim_server
fi

copy_rel() {
    local rel="$1"
    mkdir -p "$PKG_ROOT/$(dirname "$rel")"
    cp -a "$rel" "$PKG_ROOT/$rel"
}

# 1. Engine Vulkan headers (pure C23 declarations only — zero src/vulkan/*.c!)
for f in \
    include/vulkan/bda.h \
    include/vulkan/core.h \
    include/vulkan/device.h \
    include/vulkan/pipe.h \
    include/vulkan/types.h; do
    copy_rel "$f"
done

# 2. Bundled Khronos Vulkan C headers (so Ubuntu 22.04/24.04 compiles cleanly without libvulkan-dev)
mkdir -p "$PKG_ROOT/include_vk/vulkan" "$PKG_ROOT/include_vk/vk_video"
for h in vk_platform.h vulkan.h vulkan_core.h; do
    if [ ! -f "/usr/include/vulkan/$h" ]; then
        echo "[package_colab] ERROR: missing /usr/include/vulkan/$h" >&2
        exit 1
    fi
    cp -a "/usr/include/vulkan/$h" "$PKG_ROOT/include_vk/vulkan/$h"
done
if [ -d /usr/include/vk_video ]; then
    cp -a /usr/include/vk_video/*.h "$PKG_ROOT/include_vk/vk_video/"
fi

# 3. Pure-C23 headless sim_server + 3 physics backends (zero GUI/WSI/Wayland/poll/epoll/liburing)
for f in \
    examples/sim_net/uring_io.h \
    examples/sim_net/uring_io.c \
    examples/sim_net/sim_codec.h \
    examples/sim_net/sim_codec.c \
    examples/sim_net/sim_proto.h \
    examples/sim_net/sim_proto.c \
    examples/sim_net/sim_client.h \
    examples/sim_net/sim_server.h \
    examples/sim_net/sim_server.c \
    examples/sim_net/sim_server_main.c \
    examples/sim_net/headless_vk.c \
    examples/granbox/granbox.h \
    examples/granbox/gpu/archetypes.c \
    examples/granbox/gpu/box_sim.h \
    examples/granbox/gpu/box_sim.c \
    examples/granbox/gpu/gran_net_backend.h \
    examples/granbox/gpu/gran_net_backend.c \
    examples/concrete/concrete.h \
    examples/concrete/mesostructure/mesostructure.h \
    examples/concrete/mesostructure/materials.c \
    examples/concrete/mesostructure/gravel_gen.c \
    examples/concrete/mesostructure/sand_matrix.c \
    examples/concrete/sim/concrete_engram.h \
    examples/concrete/sim/concrete_engram.c \
    examples/concrete/sim/gpu_sim.h \
    examples/concrete/sim/gpu_sim.c \
    examples/concrete/sim/concrete_net_backend.h \
    examples/concrete/sim/concrete_net_backend.c \
    examples/concrete_rve/concrete_rve.h \
    examples/concrete_rve/rve_gpu_types.h \
    examples/concrete_rve/rve_spec.h \
    examples/concrete_rve/sim/rve_meso.h \
    examples/concrete_rve/sim/rve_meso.c \
    examples/concrete_rve/sim/rve_gpu.h \
    examples/concrete_rve/sim/rve_gpu.c \
    examples/concrete_rve/sim/rve_net_backend.h \
    examples/concrete_rve/sim/rve_net_backend.c; do
    copy_rel "$f"
done

# 4. Precompiled SPIR-V 1.6 compute shaders (embedded via C23 #embed at compile time)
mkdir -p "$PKG_ROOT/spv/granbox" "$PKG_ROOT/spv/concrete" "$PKG_ROOT/spv/concrete_rve"

for spv in \
    gran_gen_seed.comp.spv gran_gen_mesh.comp.spv \
    gran_grid_clear.comp.spv gran_dem_step.comp.spv \
    gran_ds_grid_clear.comp.spv gran_ds_grid_count.comp.spv \
    gran_ds_grid_prefix.comp.spv gran_ds_grid_scatter.comp.spv \
    gran_dsa_index.comp.spv gran_dsa_sym_pairs.comp.spv \
    gran_dsa_edge_prefix.comp.spv gran_dsa_narrowphase.comp.spv \
    gran_dsa_integrate.comp.spv \
    gran_mla_cull.comp.spv gran_mla_step_fast.comp.spv \
    gran_mla_overflow.comp.spv gran_mla_step.comp.spv \
    gran_nsa_compress.comp.spv gran_nsa_pairs.comp.spv \
    gran_nsa_narrowphase.comp.spv gran_nsa_integrate.comp.spv; do
    cp -a "build/release/gen_granbox/$spv" "$PKG_ROOT/spv/granbox/$spv"
done

for spv in \
    pd_dilatation.comp.spv pd_force.comp.spv pd_integrate.comp.spv \
    pd_mla_dilatation.comp.spv pd_mla_force.comp.spv \
    pd_nsa_cmp_engram.comp.spv pd_nsa_dilatation.comp.spv pd_nsa_force.comp.spv; do
    cp -a "build/release/gen_concrete/$spv" "$PKG_ROOT/spv/concrete/$spv"
done

for spv in \
    rve_gen_seed.comp.spv rve_gen_mesh.comp.spv \
    rve_grid_clear.comp.spv rve_grid_insert.comp.spv \
    rve_dilatation.comp.spv rve_itz_eval.comp.spv \
    rve_binder_force.comp.spv rve_grain_step.comp.spv \
    rve_integrate.comp.spv rve_reduce_boxes.comp.spv \
    rve_reduce_global.comp.spv; do
    cp -a "build/release/gen_concrete_rve/$spv" "$PKG_ROOT/spv/concrete_rve/$spv"
done

# 5. Standalone Colab / Cloud GPU build script (pure C23, auto-detects C23 compiler + NVIDIA Vulkan ICD)
cat <<'EOF' > "$PKG_ROOT/build_colab.sh"
#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

NO_INSTALL=0
for arg in "$@"; do
    case "$arg" in
        --no-install) NO_INSTALL=1 ;;
        -h|--help)
            echo "Usage: ./build_colab.sh [--no-install]"
            echo "  Builds pure-C23 headless Vulkan 1.3+ sim_server natively for Colab / Linux GPU servers."
            echo "  Optional env: CC=clang-19 or CC=gcc-15"
            exit 0
            ;;
    esac
done

run_root() {
    if [ "$(id -u)" -eq 0 ]; then
        "$@"
    elif command -v sudo >/dev/null 2>&1; then
        sudo "$@"
    else
        return 1
    fi
}

probe_c23_embed() {
    local cc="$1"
    command -v "$cc" >/dev/null 2>&1 || return 1
    local tdir
    tdir="$(mktemp -d)"
    printf '\x01\x02\x03\x04' > "$tdir/blob.bin"
    cat <<'PROBE' > "$tdir/t.c"
#include <stdint.h>
enum : uint32_t { K = 4u };
static const uint8_t b[] = {
#embed "blob.bin"
};
int main(void) {
    bool ok = (b[0] == 1u);
    void *p = nullptr;
    return (ok && p == nullptr && sizeof(b) == K) ? 0 : 1;
}
PROBE
    if "$cc" -std=c23 --embed-dir="$tdir" "$tdir/t.c" -o "$tdir/t" >/dev/null 2>&1; then
        rm -rf "$tdir"
        return 0
    fi
    rm -rf "$tdir"
    return 1
}

find_c23_compiler() {
    local cand
    for cand in "${CC:-}" gcc gcc-16 gcc-15 clang clang-21 clang-20 clang-19; do
        [ -n "$cand" ] || continue
        if probe_c23_embed "$cand"; then
            echo "$cand"
            return 0
        fi
    done
    return 1
}

install_clang19_ubuntu() {
    echo "[build_colab] No ISO C23 (#embed) compiler found. Installing clang-19..."
    if ! command -v apt-get >/dev/null 2>&1; then
        echo "[build_colab] ERROR: apt-get not available; install gcc-15+ or clang-19+ and re-run with CC=..." >&2
        exit 1
    fi
    run_root apt-get update -qq
    if apt-cache show clang-19 >/dev/null 2>&1; then
        run_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq clang-19
        return 0
    fi
    # Ubuntu 22.04 (Jammy) on Google Colab: add official LLVM 19 apt repo
    local codename
    codename="$(. /etc/os-release 2>/dev/null && echo "${VERSION_CODENAME:-jammy}" || echo jammy)"
    run_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ca-certificates curl gnupg lsb-release
    curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key | run_root gpg --dearmor --yes -o /usr/share/keyrings/llvm-archive-keyring.gpg
    echo "deb [signed-by=/usr/share/keyrings/llvm-archive-keyring.gpg] http://apt.llvm.org/${codename}/ llvm-toolchain-${codename}-19 main" \
        | run_root tee /etc/apt/sources.list.d/llvm-19.list >/dev/null
    run_root apt-get update -qq
    run_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq clang-19
}

CHOSEN_CC=""
if CHOSEN_CC="$(find_c23_compiler)"; then
    echo "[build_colab] Using C23 compiler: $CHOSEN_CC ($("$CHOSEN_CC" --version | head -n 1))"
else
    if [ "$NO_INSTALL" -eq 1 ]; then
        echo "[build_colab] ERROR: No ISO C23 (#embed) compiler found (need gcc-15+ or clang-19+)." >&2
        exit 1
    fi
    install_clang19_ubuntu
    CHOSEN_CC="$(find_c23_compiler)" || {
        echo "[build_colab] ERROR: clang-19 install finished but C23 probe failed." >&2
        exit 1
    }
    echo "[build_colab] Installed C23 compiler: $CHOSEN_CC ($("$CHOSEN_CC" --version | head -n 1))"
fi

# Locate libvulkan.so.1 (install tiny libvulkan1 package on Colab if missing)
find_libvulkan() {
    local lib
    lib="$(ldconfig -p 2>/dev/null | awk '/libvulkan\.so\.1/{print $NF; exit}')"
    if [ -n "$lib" ] && [ -f "$lib" ]; then
        echo "$lib"
        return 0
    fi
    for p in /usr/lib/x86_64-linux-gnu/libvulkan.so.1 /usr/lib64/libvulkan.so.1 /usr/lib/libvulkan.so.1; do
        if [ -f "$p" ]; then
            echo "$p"
            return 0
        fi
    done
    return 1
}

VK_LIB=""
if ! VK_LIB="$(find_libvulkan)"; then
    if [ "$NO_INSTALL" -eq 0 ] && command -v apt-get >/dev/null 2>&1; then
        echo "[build_colab] Installing libvulkan1..."
        run_root apt-get update -qq
        run_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libvulkan1
        VK_LIB="$(find_libvulkan)" || true
    fi
fi
if [ -z "$VK_LIB" ]; then
    echo "[build_colab] ERROR: libvulkan.so.1 not found. Install libvulkan1 and re-run." >&2
    exit 1
fi
echo "[build_colab] Using Vulkan loader: $VK_LIB"

# Configure NVIDIA Vulkan ICD JSON when an NVIDIA GPU is active (Colab / cloud containers)
setup_nvidia_icd() {
    rm -f "$DIR/nvidia_icd.json"
    if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
        return 0
    fi
    local nv_so=""
    for cand in \
        /usr/lib64-nvidia/libEGL_nvidia.so.0 \
        /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0 \
        /usr/local/nvidia/lib64/libEGL_nvidia.so.0 \
        /usr/lib/libEGL_nvidia.so.0 \
        /usr/lib64-nvidia/libGLX_nvidia.so.0 \
        /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0 \
        /usr/local/nvidia/lib64/libGLX_nvidia.so.0 \
        /usr/lib/libGLX_nvidia.so.0; do
        if [ -f "$cand" ]; then
            nv_so="$cand"
            break
        fi
    done
    if [ -z "$nv_so" ]; then
        nv_so="$(ldconfig -p 2>/dev/null | awk '/libEGL_nvidia\.so\.0/{print $NF; exit}' || true)"
    fi
    if [ -z "$nv_so" ]; then
        nv_so="$(ldconfig -p 2>/dev/null | awk '/libGLX_nvidia\.so\.0/{print $NF; exit}' || true)"
    fi
    if [ -n "$nv_so" ] && [ -f "$nv_so" ]; then
        cat <<ICD > "$DIR/nvidia_icd.json"
{
    "file_format_version": "1.0.1",
    "ICD": {
        "library_path": "$nv_so",
        "api_version": "1.3.275"
    }
}
ICD
        echo "[build_colab] Active NVIDIA GPU detected -> generated $DIR/nvidia_icd.json ($nv_so)"
    else
        echo "[build_colab] WARNING: nvidia-smi sees an NVIDIA GPU, but libGLX_nvidia.so.0 was not found!"
        echo "[build_colab]          Colab's container may have mounted CUDA-only (compute,utility) without the NVIDIA Vulkan ICD."
        echo "[build_colab]          Check: ls -la /usr/lib64-nvidia /usr/lib/x86_64-linux-gnu/*nvidia*"
    fi
}
setup_nvidia_icd

# Compile pure-C23 sim_server cleanly (zero GUI/WSI/Wayland/liburing/poll/epoll)
OBJ_DIR="$DIR/.obj"
rm -rf "$OBJ_DIR"
mkdir -p "$OBJ_DIR"

COMMON_FLAGS=(
    -std=c23 -D_GNU_SOURCE -O3 -DNDEBUG -march=x86-64
    -DENGINE_RELEASE=1
    -Wall -Wextra -Wunused-function -Werror=unused-function -Wmissing-declarations
    -ffunction-sections -fdata-sections
    -I"$DIR/include" -I"$DIR/include_vk" -I"$DIR/examples"
)

PIDS=()
compile_obj() {
    local src="$1"
    shift
    local out="$OBJ_DIR/$(echo "$src" | tr '/.' '__').o"
    "$CHOSEN_CC" "${COMMON_FLAGS[@]}" "$@" -c "$DIR/$src" -o "$out" &
    PIDS+=($!)
}

echo "[build_colab] Compiling 18 pure-C23 translation units..."
compile_obj examples/sim_net/sim_server_main.c
compile_obj examples/sim_net/uring_io.c
compile_obj examples/sim_net/sim_codec.c
compile_obj examples/sim_net/sim_proto.c
compile_obj examples/sim_net/sim_server.c
compile_obj examples/sim_net/headless_vk.c
compile_obj examples/granbox/gpu/archetypes.c -I"$DIR/examples/granbox"
compile_obj examples/granbox/gpu/box_sim.c -I"$DIR/examples/granbox" --embed-dir="$DIR/spv/granbox"
compile_obj examples/granbox/gpu/gran_net_backend.c -I"$DIR/examples/granbox"
compile_obj examples/concrete/mesostructure/materials.c -I"$DIR/examples/concrete"
compile_obj examples/concrete/mesostructure/gravel_gen.c -I"$DIR/examples/concrete"
compile_obj examples/concrete/mesostructure/sand_matrix.c -I"$DIR/examples/concrete"
compile_obj examples/concrete/sim/concrete_engram.c -I"$DIR/examples/concrete"
compile_obj examples/concrete/sim/gpu_sim.c -I"$DIR/examples/concrete" --embed-dir="$DIR/spv/concrete"
compile_obj examples/concrete/sim/concrete_net_backend.c -I"$DIR/examples/concrete"
compile_obj examples/concrete_rve/sim/rve_meso.c -I"$DIR/examples/concrete_rve"
compile_obj examples/concrete_rve/sim/rve_gpu.c -I"$DIR/examples/concrete_rve" --embed-dir="$DIR/spv/concrete_rve"
compile_obj examples/concrete_rve/sim/rve_net_backend.c -I"$DIR/examples/concrete_rve"

for pid in "${PIDS[@]}"; do
    wait "$pid"
done

"$CHOSEN_CC" -std=c23 -O3 -Wl,--gc-sections -o "$DIR/sim_server" "$OBJ_DIR"/*.o "$VK_LIB" -lm
rm -rf "$OBJ_DIR"

echo "[build_colab] Built $DIR/sim_server ($(du -h "$DIR/sim_server" | awk '{print $1}'))"
if command -v readelf >/dev/null 2>&1; then
    echo "[build_colab] Dynamic dependencies:"
    readelf -d "$DIR/sim_server" | grep NEEDED | sed 's/^/  /'
fi
"$DIR/sim_server" --help
echo ""
echo "[build_colab] Ready! Start the server on Colab with:"
echo "  ./run_colab.sh --port=7777"
EOF
chmod +x "$PKG_ROOT/build_colab.sh"

# 6. Helper runner that auto-exports NVIDIA Vulkan ICD on Colab
cat <<'EOF' > "$PKG_ROOT/run_colab.sh"
#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -x "$DIR/sim_server" ]; then
    echo "[run_colab] sim_server not built yet — running ./build_colab.sh..."
    "$DIR/build_colab.sh"
fi

if [ -d /usr/lib64-nvidia ]; then
    export LD_LIBRARY_PATH="/usr/lib64-nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [ -f "$DIR/nvidia_icd.json" ] && [ -z "${VK_ICD_FILENAMES:-}" ] && [ -z "${VK_DRIVER_FILES:-}" ]; then
    export VK_ICD_FILENAMES="$DIR/nvidia_icd.json"
    export VK_DRIVER_FILES="$DIR/nvidia_icd.json"
fi

exec "$DIR/sim_server" --bind=127.0.0.1 "$@"
EOF
chmod +x "$PKG_ROOT/run_colab.sh"

mkdir -p "$(dirname "$OUT_TAR")"
tar -C "$STAGE_DIR" -czf "$OUT_TAR" sim_server_colab
echo "[package_colab] Created $OUT_TAR ($(du -h "$OUT_TAR" | awk '{print $1}'))"
