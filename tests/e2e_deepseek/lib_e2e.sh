#!/usr/bin/env bash
# Shared helper library for DeepSeek Multi-Scale Physics E2E Test Suite.
# Zero modifications to root Makefile, src/, include/, or examples/.

E2E_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$E2E_DIR/../.." && pwd)"
E2E_BUILD_DIR="${E2E_BUILD_DIR:-$REPO_ROOT/build/e2e_deepseek}"
E2E_ASSERT="${E2E_ASSERT:-$E2E_BUILD_DIR/e2e_assert}"

E2E_MODE="${E2E_MODE:-debug}"
E2E_LOG_DIR="${E2E_LOG_DIR:-}"
E2E_KEEP_LOGS="${E2E_KEEP_LOGS:-0}"

# Test registry arrays (populated by tier*_register)
declare -a E2E_REG_IDS=()
declare -a E2E_REG_TIERS=()
declare -a E2E_REG_FEATS=()
declare -a E2E_REG_DESCS=()
declare -a E2E_REG_FUNCS=()

# Execution counters & per-test state
E2E_PASS=0
E2E_FAIL=0
E2E_MISSING=0
E2E_CUR_TID=""
E2E_CUR_STATUS=""
E2E_CUR_REASON=""

# Capability probe cache: key="<bin_path>:<req_caps>" -> "OK" | "<missing_reason>"
declare -A E2E_PROBE_CACHE=()

e2e_reg() {
    local tid="$1"
    local tier="$2"
    local feats="$3"
    local desc="$4"
    local func="$5"
    E2E_REG_IDS+=("$tid")
    E2E_REG_TIERS+=("$tier")
    E2E_REG_FEATS+=("$feats")
    E2E_REG_DESCS+=("$desc")
    E2E_REG_FUNCS+=("$func")
}

e2e_bin_dir() {
    if [[ -n "${E2E_BIN_DIR_OVERRIDE:-}" ]]; then
        printf '%s\n' "$E2E_BIN_DIR_OVERRIDE"
    else
        printf '%s/build/%s/bin\n' "$REPO_ROOT" "$E2E_MODE"
    fi
}

e2e_debug_bin_dir() {
    if [[ -n "${E2E_BIN_DIR_OVERRIDE:-}" ]]; then
        printf '%s\n' "$E2E_BIN_DIR_OVERRIDE"
    else
        printf '%s/build/debug/bin\n' "$REPO_ROOT"
    fi
}

e2e_gen_root() {
    if [[ -n "${E2E_GEN_DIR_OVERRIDE:-}" ]]; then
        printf '%s\n' "$E2E_GEN_DIR_OVERRIDE"
    else
        printf '%s/build/%s\n' "$REPO_ROOT" "$E2E_MODE"
    fi
}

e2e_doc_path() {
    if [[ -n "${E2E_DOC_OVERRIDE:-}" ]]; then
        printf '%s\n' "$E2E_DOC_OVERRIDE"
    else
        printf '%s/docs/DEEPSEEK_PHYSICS_LAB_NOTEBOOK.md\n' "$REPO_ROOT"
    fi
}

e2e_target_root() {
    if [[ -n "${E2E_TARGET_ROOT_OVERRIDE:-}" ]]; then
        printf '%s\n' "$E2E_TARGET_ROOT_OVERRIDE"
    else
        printf '%s\n' "$REPO_ROOT"
    fi
}

e2e_unit_test_bin() {
    local name="$1"
    if [[ -n "${E2E_BIN_DIR_OVERRIDE:-}" ]]; then
        printf '%s/%s\n' "$E2E_BIN_DIR_OVERRIDE" "$name"
    else
        printf '%s/build/%s\n' "$REPO_ROOT" "$name"
    fi
}

e2e_bench_bin() {
    local bdir
    bdir="$(e2e_bin_dir)"
    if [[ -x "$bdir/bench_deepseek_physics" ]]; then
        printf '%s/bench_deepseek_physics\n' "$bdir"
    elif [[ -z "${E2E_BIN_DIR_OVERRIDE:-}" && -x "$REPO_ROOT/build/bench_deepseek_physics" ]]; then
        printf '%s/build/bench_deepseek_physics\n' "$REPO_ROOT"
    else
        printf '%s/bench_deepseek_physics\n' "$bdir"
    fi
}

e2e_fail() {
    E2E_CUR_STATUS="FAIL"
    E2E_CUR_REASON="$1"
    return 1
}

e2e_missing() {
    E2E_CUR_STATUS="MISSING_TARGET"
    E2E_CUR_REASON="$1"
    return 2
}

e2e_setup_vk_env() {
    if [[ -z "${VK_LAYER_PATH:-}" && -d "/usr/local/share/vulkan/explicit_layer.d" && -d "/usr/share/vulkan/explicit_layer.d" ]]; then
        export VK_LAYER_PATH="/usr/local/share/vulkan/explicit_layer.d"
    fi
}

e2e_mode_timeout() {
    local rel_s="$1"
    local dbg_s="$2"
    if [[ "$E2E_MODE" == "debug" ]]; then
        printf '%s\n' "$dbg_s"
    else
        printf '%s\n' "$rel_s"
    fi
}

# Probe binary existence and headless --help capabilities to avoid hanging Wayland GUIs
e2e_probe_bin() {
    local name="$1"
    local custom_dir="${2:-}"
    local extra_flags="${3:-}"
    local bdir
    if [[ -n "$custom_dir" ]]; then
        bdir="$custom_dir"
    else
        bdir="$(e2e_bin_dir)"
    fi

    local bin_path="$bdir/$name"
    if [[ "$name" == "bench_deepseek_physics" && -z "$custom_dir" ]]; then
        bin_path="$(e2e_bench_bin)"
    fi

    local cache_key="${bin_path}|${extra_flags}"
    if [[ -n "${E2E_PROBE_CACHE[$cache_key]:-}" ]]; then
        local cached="${E2E_PROBE_CACHE[$cache_key]}"
        if [[ "$cached" == "OK" ]]; then
            return 0
        fi
        e2e_missing "$cached"
        return 2
    fi

    if [[ ! -x "$bin_path" ]]; then
        local msg="binary missing or not executable: $bin_path"
        E2E_PROBE_CACHE["$cache_key"]="$msg"
        e2e_missing "$msg"
        return 2
    fi

    if [[ "$name" == "engine" || "$name" == "bench_deepseek_physics" ]]; then
        E2E_PROBE_CACHE["$cache_key"]="OK"
        return 0
    fi

    local help_out=""
    local rc=0
    help_out="$(timeout 3s env WAYLAND_DISPLAY="" "$bin_path" --help 2>&1)" || rc=$?
    if [[ "$rc" -ne 0 ]]; then
        local msg="$bin_path --help failed headless (rc=$rc; may require M1-M3 CLI update)"
        E2E_PROBE_CACHE["$cache_key"]="$msg"
        e2e_missing "$msg"
        return 2
    fi

    local req_flags=""
    case "$name" in
        concrete_rve) req_flags="--level --bench" ;;
        granbox)      req_flags="--solver --bodies --bench" ;;
        concrete)     req_flags="--solver --grid --bench" ;;
    esac

    local flag=""
    for flag in $req_flags $extra_flags; do
        if [[ "$help_out" != *"$flag"* ]]; then
            local msg="$bin_path lacks required CLI flag '$flag' in --help"
            E2E_PROBE_CACHE["$cache_key"]="$msg"
            e2e_missing "$msg"
            return 2
        fi
    done

    E2E_PROBE_CACHE["$cache_key"]="OK"
    return 0
}

# Run a command headless with timeout, saving stdout and stderr to log files.
# Usage: e2e_run <timeout_s> <out_log> <err_log> <cmd...>
# Returns exact command exit code (124 on timeout, >=128 on signal).
e2e_run() {
    local tsec="$1"
    local out_log="$2"
    local err_log="$3"
    shift 3
    e2e_setup_vk_env
    local rc=0
    timeout "${tsec}s" env WAYLAND_DISPLAY="" "$@" >"$out_log" 2>"$err_log" || rc=$?
    return "$rc"
}

# Same as e2e_run but preserves WAYLAND_DISPLAY if set (for engine/WLS/make test)
e2e_run_env() {
    local tsec="$1"
    local out_log="$2"
    local err_log="$3"
    shift 3
    e2e_setup_vk_env
    local rc=0
    timeout "${tsec}s" "$@" >"$out_log" 2>"$err_log" || rc=$?
    return "$rc"
}

# Assert rc == 0 (clean non-signal success)
e2e_expect_ok() {
    local rc="$1"
    local label="$2"
    local err_log="${3:-}"
    if [[ "$rc" -eq 124 ]]; then
        e2e_fail "$label timed out (rc=124)"
        return 1
    fi
    if [[ "$rc" -ge 128 ]]; then
        e2e_fail "$label terminated by signal (rc=$rc)"
        return 1
    fi
    if [[ "$rc" -ne 0 ]]; then
        local tail_msg=""
        if [[ -n "$err_log" && -s "$err_log" ]]; then
            tail_msg=" ($(head -n 3 "$err_log" | tr '\n' ' '))"
        fi
        e2e_fail "$label exited $rc${tail_msg}"
        return 1
    fi
    return 0
}

# Assert rc != 0 && rc < 128 && rc != 124 (clean error exit, no timeout/signal crash)
e2e_expect_clean_err() {
    local rc="$1"
    local label="$2"
    local err_log="${3:-}"
    if [[ "$rc" -eq 124 ]]; then
        e2e_fail "$label timed out (rc=124)"
        return 1
    fi
    if [[ "$rc" -ge 128 ]]; then
        e2e_fail "$label crashed with signal (rc=$rc)"
        return 1
    fi
    if [[ "$rc" -eq 0 ]]; then
        e2e_fail "$label unexpectedly exited 0 on invalid input"
        return 1
    fi
    if [[ -n "$err_log" && ! -s "$err_log" ]]; then
        e2e_fail "$label exited $rc without diagnostic stderr message"
        return 1
    fi
    return 0
}

# Assert rc < 128 && rc != 124 (allows either 0 or clean diagnostic non-zero, rejects timeouts/signals)
e2e_expect_no_crash() {
    local rc="$1"
    local label="$2"
    if [[ "$rc" -eq 124 ]]; then
        e2e_fail "$label timed out (rc=124)"
        return 1
    fi
    if [[ "$rc" -ge 128 ]]; then
        e2e_fail "$label crashed with signal (rc=$rc)"
        return 1
    fi
    return 0
}

# Run e2e_assert and fail test on non-zero
e2e_assert_run() {
    local label="$1"
    shift
    local out=""
    local rc=0
    out="$("$E2E_ASSERT" "$@" 2>&1)" || rc=$?
    if [[ "$rc" -ne 0 ]]; then
        e2e_fail "$label: ${out//$'\n'/ ; }"
        return 1
    fi
    return 0
}

# Run a debug binary with ENGINE_SYNCVAL=1 ENGINE_GPUAV=1 and verify 0 validation errors
e2e_run_debug_vk_check() {
    local label="$1"
    local out_log="$2"
    local err_log="$3"
    shift 3
    e2e_setup_vk_env
    local rc=0
    timeout 90s env WAYLAND_DISPLAY="" ENGINE_SYNCVAL=1 ENGINE_GPUAV=1 "$@" >"$out_log" 2>"$err_log" || rc=$?
    e2e_expect_ok "$rc" "$label" "$err_log" || return 1

    local combined="$E2E_LOG_DIR/${E2E_CUR_TID}_${label}_vkcomb.log"
    cat "$out_log" "$err_log" >"$combined"

    if ! grep -q "SyncVal=on" "$combined" || ! grep -q "GPU-AV=on" "$combined"; then
        e2e_fail "$label did not report SyncVal=on and GPU-AV=on in debug mode"
        return 1
    fi
    if grep -qE "\[Vulkan Error\]|Validation Error:|VUID-|SYNC-HAZARD-|GPUAV-" "$combined"; then
        local hit
        hit="$(grep -m1 -E "\[Vulkan Error\]|Validation Error:|VUID-|SYNC-HAZARD-|GPUAV-" "$combined")"
        e2e_fail "$label Vulkan validation issue: $hit"
        return 1
    fi
    local clean_warns=""
    clean_warns="$(sed -E $'s/\x1b\\[[0-9;]*m//g' "$combined" \
        | grep -F "[Vulkan Warn]" \
        | grep -vE "^\[Vulkan Warn\] \(VALIDATION-SETTINGS\): vkCreateInstance\(\): Both GPU Assisted Validation and Normal Core Check Validation are enabled" \
        | grep -vE "^\[Vulkan Warn\] \(WARNING-Setting-Limit-Adjusted\): vkCreateDevice\(\): Warning that validation is adjusting settings:" \
        | grep -vE "^\[Vulkan Warn\] Two roles share one VkQueue\. Concurrent submits on those roles must be externally synchronized\.$" \
        || true)"
    if [[ -n "$clean_warns" ]]; then
        local hit
        hit="$(printf '%s\n' "$clean_warns" | head -n 1)"
        e2e_fail "$label Vulkan validation warning: $hit"
        return 1
    fi
    return 0
}

# Validate all .spv modules in a gen directory with bare spirv-val --target-env vulkan1.4
e2e_validate_spv_dir() {
    local dir="$1"
    local allow_missing="${2:-0}"
    if [[ ! -d "$dir" ]]; then
        if [[ "$allow_missing" -eq 1 ]]; then
            e2e_missing "SPIR-V directory missing: $dir"
            return 2
        fi
        e2e_fail "SPIR-V directory missing: $dir"
        return 1
    fi
    local count=0
    local spv=""
    shopt -s nullglob
    local files=("$dir"/*.spv)
    shopt -u nullglob
    for spv in "${files[@]}"; do
        count=$((count + 1))
        local vout=""
        local rc=0
        vout="$(timeout 10s spirv-val --target-env vulkan1.4 "$spv" 2>&1)" || rc=$?
        if [[ "$rc" -ne 0 ]]; then
            e2e_fail "spirv-val failed on $spv: ${vout//$'\n'/ ; }"
            return 1
        fi
    done
    if [[ "$count" -eq 0 ]]; then
        if [[ "$allow_missing" -eq 1 ]]; then
            e2e_missing "zero .spv files in $dir"
            return 2
        fi
        e2e_fail "zero .spv files in $dir"
        return 1
    fi
    return 0
}
