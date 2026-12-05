#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# shellcheck source=lib_e2e.sh
source "$SCRIPT_DIR/lib_e2e.sh"
# shellcheck source=tier1_features.sh
source "$SCRIPT_DIR/tier1_features.sh"
# shellcheck source=tier2_boundaries.sh
source "$SCRIPT_DIR/tier2_boundaries.sh"
# shellcheck source=tier3_pairwise.sh
source "$SCRIPT_DIR/tier3_pairwise.sh"
# shellcheck source=tier4_scenarios.sh
source "$SCRIPT_DIR/tier4_scenarios.sh"

E2E_TIER="all"
E2E_SELF_TEST=0
E2E_LIST=0
E2E_FILTER=""
E2E_OUT_DIR="$REPO_ROOT/build/e2e_deepseek/logs"

usage() {
    cat <<'EOF'
Usage: run_e2e.sh [options]
Options:
  --tier=1|2|3|4|all    Select test tier (default: all)
  --mode=debug|release  Target build mode (default: debug)
  --self-test           Run self-verification of E2E harness (exits 0 pre-M1..M4)
  --list                List matching tests with tier, features & description
  --keep-logs           Keep per-test logs under --out-dir/<timestamp>/
  --out-dir=<path>      Log directory base (default: build/e2e_deepseek/logs)
  --filter=<pattern>    Extended regex filter on "<ID> <description>"
  --help, -h            Show this help message
EOF
}

parse_args() {
    local arg=""
    for arg in "$@"; do
        case "$arg" in
            --tier=*)
                E2E_TIER="${arg#--tier=}"
                case "$E2E_TIER" in
                    1|2|3|4|all) ;;
                    *)
                        echo "Error: invalid --tier='$E2E_TIER' (expected 1|2|3|4|all)" >&2
                        exit 2
                        ;;
                esac
                ;;
            --mode=*)
                E2E_MODE="${arg#--mode=}"
                case "$E2E_MODE" in
                    debug|release) ;;
                    *)
                        echo "Error: invalid --mode='$E2E_MODE' (expected debug|release)" >&2
                        exit 2
                        ;;
                esac
                ;;
            --self-test)
                E2E_SELF_TEST=1
                ;;
            --list)
                E2E_LIST=1
                ;;
            --keep-logs)
                E2E_KEEP_LOGS=1
                ;;
            --out-dir=*)
                E2E_OUT_DIR="${arg#--out-dir=}"
                if [[ -z "$E2E_OUT_DIR" ]]; then
                    echo "Error: --out-dir requires a non-empty path" >&2
                    exit 2
                fi
                ;;
            --filter=*)
                E2E_FILTER="${arg#--filter=}"
                if [[ -n "$E2E_FILTER" ]]; then
                    local re_rc=0
                    [[ "" =~ $E2E_FILTER ]] 2>/dev/null || re_rc=$?
                    if [[ "$re_rc" -eq 2 ]]; then
                        echo "Error: invalid --filter regular expression '$E2E_FILTER'" >&2
                        exit 2
                    fi
                fi
                ;;
            --help|-h)
                usage
                exit 0
                ;;
            *)
                echo "Error: unknown option '$arg'" >&2
                usage >&2
                exit 2
                ;;
        esac
    done
}

register_selected_tiers() {
    E2E_REG_IDS=()
    E2E_REG_TIERS=()
    E2E_REG_FEATS=()
    E2E_REG_DESCS=()
    E2E_REG_FUNCS=()

    if [[ "$E2E_TIER" == "all" || "$E2E_TIER" == "1" ]]; then
        tier1_register
    fi
    if [[ "$E2E_TIER" == "all" || "$E2E_TIER" == "2" ]]; then
        tier2_register
    fi
    if [[ "$E2E_TIER" == "all" || "$E2E_TIER" == "3" ]]; then
        tier3_register
    fi
    if [[ "$E2E_TIER" == "all" || "$E2E_TIER" == "4" ]]; then
        tier4_register
    fi
}

collect_matching_indices() {
    local -n out_arr="$1"
    out_arr=()
    local total="${#E2E_REG_IDS[@]}"
    local idx=0
    for ((idx = 0; idx < total; idx++)); do
        local line="${E2E_REG_IDS[$idx]} ${E2E_REG_DESCS[$idx]}"
        if [[ -n "$E2E_FILTER" ]]; then
            if [[ "$line" =~ $E2E_FILTER ]]; then
                out_arr+=("$idx")
            fi
        else
            out_arr+=("$idx")
        fi
    done
}

run_self_test() {
    echo "=== E2E Harness Self-Test ==="
    local st_tmp=""
    st_tmp="$(mktemp -d /tmp/e2e_deepseek_selftest.XXXXXX)"
    trap 'rm -rf "$st_tmp"' RETURN

    # 1. bash -n syntax check on all .sh scripts
    local shf=""
    for shf in "$SCRIPT_DIR"/*.sh; do
        if ! bash -n "$shf"; then
            echo "[FAIL] self-test 1/7: bash -n failed on $shf" >&2
            return 1
        fi
    done
    echo "[PASS] self-test 1/7: bash -n syntax clean across all .sh scripts"

    # 2. Makefile.e2e clean all zero-warning build
    local mk_out="$st_tmp/make.out"
    if ! make -f "$SCRIPT_DIR/Makefile.e2e" clean all >"$mk_out" 2>&1; then
        cat "$mk_out" >&2
        echo "[FAIL] self-test 2/7: Makefile.e2e clean all failed" >&2
        return 1
    fi
    if grep -qi "warning:" "$mk_out"; then
        cat "$mk_out" >&2
        echo "[FAIL] self-test 2/7: compiler warning detected in Makefile.e2e" >&2
        return 1
    fi
    echo "[PASS] self-test 2/7: Makefile.e2e clean all succeeded with 0 warnings"

    # 3. e2e_assert --self-test (18/18)
    if ! "$E2E_ASSERT" --self-test; then
        echo "[FAIL] self-test 3/7: e2e_assert --self-test failed" >&2
        return 1
    fi
    echo "[PASS] self-test 3/7: e2e_assert --self-test 18/18 passed"

    # 4. --list & --filter checks (including invalid regex check)
    local list_out="$st_tmp/list.out"
    if ! "$SCRIPT_DIR/run_e2e.sh" --list >"$list_out" 2>&1; then
        echo "[FAIL] self-test 4/7: --list failed" >&2
        return 1
    fi
    local list_cnt=0
    list_cnt="$(grep -c '^T[1-4]-' "$list_out" || true)"
    if [[ "$list_cnt" -ne 89 ]]; then
        echo "[FAIL] self-test 4/7: expected 89 tests in --list, got $list_cnt" >&2
        return 1
    fi
    if ! "$SCRIPT_DIR/run_e2e.sh" --list --filter=T3-01 | grep -q '^T3-01'; then
        echo "[FAIL] self-test 4/7: --list --filter=T3-01 did not match T3-01" >&2
        return 1
    fi
    local empty_rc=0
    "$SCRIPT_DIR/run_e2e.sh" --list --filter=__nonexistent_pattern__ >/dev/null 2>&1 || empty_rc=$?
    if [[ "$empty_rc" -ne 2 ]]; then
        echo "[FAIL] self-test 4/7: empty --filter exited $empty_rc (expected 2)" >&2
        return 1
    fi
    local badre_err="$st_tmp/badre.err"
    local badre_rc=0
    "$SCRIPT_DIR/run_e2e.sh" --list --filter='[unclosed' >/dev/null 2>"$badre_err" || badre_rc=$?
    if [[ "$badre_rc" -ne 2 || "$(wc -l <"$badre_err")" -ne 1 ]]; then
        echo "[FAIL] self-test 4/7: invalid regex --filter exited $badre_rc with $(wc -l <"$badre_err") stderr lines" >&2
        return 1
    fi
    echo "[PASS] self-test 4/7: --list (89 tests) and --filter semantics verified"

    # 5. Missing-target clean failure simulation across ALL 89 tests
    mkdir -p "$st_tmp/empty_bin" "$st_tmp/empty_gen" "$st_tmp/empty_root"
    local sim_out="$st_tmp/sim.out"
    local sim_rc=0
    E2E_BIN_DIR_OVERRIDE="$st_tmp/empty_bin" \
    E2E_GEN_DIR_OVERRIDE="$st_tmp/empty_gen" \
    E2E_DOC_OVERRIDE="$st_tmp/missing_notebook.md" \
    E2E_TARGET_ROOT_OVERRIDE="$st_tmp/empty_root" \
    E2E_ASSERT="$E2E_ASSERT" \
    "$SCRIPT_DIR/run_e2e.sh" --tier=all >"$sim_out" 2>&1 || sim_rc=$?
    if [[ "$sim_rc" -eq 0 ]]; then
        cat "$sim_out" >&2
        echo "[FAIL] self-test 5/7: missing-target simulation unexpectedly exited 0" >&2
        return 1
    fi
    if ! grep -q '^\[MISSING_TARGET\]' "$sim_out"; then
        cat "$sim_out" >&2
        echo "[FAIL] self-test 5/7: missing-target simulation emitted no [MISSING_TARGET] lines" >&2
        return 1
    fi
    if grep -qiE "unbound variable|syntax error|command not found|segmentation fault" "$sim_out"; then
        cat "$sim_out" >&2
        echo "[FAIL] self-test 5/7: shell/runtime error detected in missing-target simulation" >&2
        return 1
    fi
    echo "[PASS] self-test 5/7: missing-target simulation exited $sim_rc cleanly with [MISSING_TARGET]"

    # 6. Timeout rc=124 rejection, relative --out-dir across cd, and adversarial CLI edge cases
    local rc124_check=0
    (
        # shellcheck source=lib_e2e.sh
        source "$SCRIPT_DIR/lib_e2e.sh"
        local to_rc=0
        e2e_run 1 "$st_tmp/to.out" "$st_tmp/to.err" bash -c 'echo hung >&2; sleep 5' || to_rc=$?
        [[ "$to_rc" -eq 124 ]] || exit 11
        ! e2e_expect_clean_err "$to_rc" "timeout_probe" "$st_tmp/to.err" || exit 12
        [[ "$E2E_CUR_REASON" == *"timed out (rc=124)"* ]] || exit 13
        ! e2e_expect_no_crash "$to_rc" "timeout_probe" || exit 14
        [[ "$E2E_CUR_REASON" == *"timed out (rc=124)"* ]] || exit 15
        ! e2e_expect_ok "$to_rc" "timeout_probe" "$st_tmp/to.err" || exit 16
        [[ "$E2E_CUR_REASON" == *"timed out (rc=124)"* ]] || exit 17
    ) || rc124_check=$?
    if [[ "$rc124_check" -ne 0 ]]; then
        echo "[FAIL] self-test 6/7: rc=124 timeout rejection check failed (code=$rc124_check)" >&2
        return 1
    fi

    mkdir -p "$st_tmp/mock_bin"
    printf '#!/usr/bin/env bash\nexit 0\n' >"$st_tmp/mock_bin/test_platform_truth"
    chmod +x "$st_tmp/mock_bin/test_platform_truth"
    local rel_out="$st_tmp/rel.out"
    if ! (cd "$st_tmp" && E2E_BIN_DIR_OVERRIDE="$st_tmp/mock_bin" E2E_ASSERT="$E2E_ASSERT" \
            "$SCRIPT_DIR/run_e2e.sh" --tier=2 --filter=T2-F8-03 --keep-logs --out-dir=rel_logs >"$rel_out" 2>&1); then
        cat "$rel_out" >&2
        echo "[FAIL] self-test 6/7: relative --out-dir with --keep-logs failed on T2-F8-03" >&2
        return 1
    fi
    if ! grep -q '^\[PASS\] T2-F8-03' "$rel_out"; then
        cat "$rel_out" >&2
        echo "[FAIL] self-test 6/7: relative --out-dir T2-F8-03 did not PASS" >&2
        return 1
    fi

    # Adversarial e2e_assert CLI edge checks
    local cli_rc=0
    printf '{"a": [1, 2,' | "$E2E_ASSERT" check --stdin --finite-all >/dev/null 2>&1 || cli_rc=$?
    [[ "$cli_rc" -eq 1 ]] || { echo "[FAIL] self-test 6/7: truncated JSON returned $cli_rc" >&2; return 1; }
    cli_rc=0
    printf '{"a": "  NaN  ", "b": 1}\n' | "$E2E_ASSERT" check --stdin --finite-all >/dev/null 2>&1 || cli_rc=$?
    [[ "$cli_rc" -eq 1 ]] || { echo "[FAIL] self-test 6/7: padded NaN JSON returned $cli_rc" >&2; return 1; }
    cli_rc=0
    printf 'a=1\n' | "$E2E_ASSERT" check --stdin --min-rows=a:1e30 >/dev/null 2>&1 || cli_rc=$?
    [[ "$cli_rc" -eq 2 ]] || { echo "[FAIL] self-test 6/7: --min-rows=1e30 returned $cli_rc" >&2; return 1; }
    echo "[PASS] self-test 6/7: timeout rc=124, relative --out-dir, and CLI edge cases verified"

    # 7. Zero C99 bool header, zero banned tag, gmpack unstaged, & test_platform_truth isolation
    if ! make -f "$SCRIPT_DIR/Makefile.e2e" check-c23; then
        echo "[FAIL] self-test 7/7: check-c23 failed" >&2
        return 1
    fi
    if [[ -d "$REPO_ROOT/.git" ]]; then
        if git -C "$REPO_ROOT" diff --cached --name-only 2>/dev/null | grep -q "baklan_besparmak.gmpack"; then
            echo "[FAIL] self-test 7/7: baklan_besparmak.gmpack is staged" >&2
            return 1
        fi
    fi
    if [[ ! -x "$E2E_BUILD_DIR/e2e_assert" ]]; then
        echo "[FAIL] self-test 7/7: expected isolated binary $E2E_BUILD_DIR/e2e_assert" >&2
        return 1
    fi
    echo "[PASS] self-test 7/7: C23 purity, gmpack unstaged, and build/e2e_deepseek isolation verified"
    echo "=== E2E Self-Test: 7/7 PASSED ==="
    return 0
}

main() {
    parse_args "$@"

    if [[ "$E2E_SELF_TEST" -eq 1 ]]; then
        run_self_test
        exit $?
    fi

    register_selected_tiers
    local -a selected=()
    collect_matching_indices selected

    if [[ "${#selected[@]}" -eq 0 ]]; then
        echo "Error: --filter='$E2E_FILTER' matched 0 tests (tier=$E2E_TIER)" >&2
        exit 2
    fi

    if [[ "$E2E_LIST" -eq 1 ]]; then
        printf '%-10s %-4s %-16s %s\n' "ID" "TIER" "FEATURES" "DESCRIPTION"
        local idx=0
        for idx in "${selected[@]}"; do
            printf '%-10s %-4s %-16s %s\n' \
                "${E2E_REG_IDS[$idx]}" "T${E2E_REG_TIERS[$idx]}" "${E2E_REG_FEATS[$idx]}" "${E2E_REG_DESCS[$idx]}"
        done
        exit 0
    fi

    # Ensure e2e_assert is built
    if [[ ! -x "$E2E_ASSERT" ]]; then
        if ! make -f "$SCRIPT_DIR/Makefile.e2e" all >/dev/null; then
            echo "Error: failed to build e2e_assert via Makefile.e2e" >&2
            exit 1
        fi
    fi

    if [[ "$E2E_KEEP_LOGS" -eq 1 ]]; then
        mkdir -p "$E2E_OUT_DIR"
        E2E_OUT_DIR="$(cd "$E2E_OUT_DIR" && pwd)"
        local ts=""
        ts="$(date -u +%Y%m%dT%H%M%SZ)"
        E2E_LOG_DIR="$E2E_OUT_DIR/$ts"
        mkdir -p "$E2E_LOG_DIR"
    else
        E2E_LOG_DIR="$(mktemp -d /tmp/e2e_deepseek_run.XXXXXX)"
        trap 'rm -rf "$E2E_LOG_DIR"' EXIT
    fi

    e2e_setup_vk_env

    local idx=0
    for idx in "${selected[@]}"; do
        E2E_CUR_TID="${E2E_REG_IDS[$idx]}"
        local desc="${E2E_REG_DESCS[$idx]}"
        local func="${E2E_REG_FUNCS[$idx]}"
        E2E_CUR_STATUS=""
        E2E_CUR_REASON=""

        local rc=0
        "$func" || rc=$?

        if [[ "$E2E_CUR_STATUS" == "MISSING_TARGET" || "$rc" -eq 2 ]]; then
            E2E_MISSING=$((E2E_MISSING + 1))
            printf '[MISSING_TARGET] %s: %s\n' "$E2E_CUR_TID" "${E2E_CUR_REASON:-target unavailable}"
        elif [[ "$E2E_CUR_STATUS" == "FAIL" || "$rc" -ne 0 ]]; then
            E2E_FAIL=$((E2E_FAIL + 1))
            printf '[FAIL] %s: %s\n' "$E2E_CUR_TID" "${E2E_CUR_REASON:-check failed (rc=$rc)}"
        else
            E2E_PASS=$((E2E_PASS + 1))
            printf '[PASS] %s: %s\n' "$E2E_CUR_TID" "$desc"
        fi
    done

    local total=$((E2E_PASS + E2E_FAIL + E2E_MISSING))
    local summary="Summary: MODE=$E2E_MODE TIER=$E2E_TIER PASS=$E2E_PASS FAIL=$E2E_FAIL MISSING_TARGET=$E2E_MISSING TOTAL=$total"
    printf '%s\n' "$summary"
    if [[ "$E2E_KEEP_LOGS" -eq 1 ]]; then
        printf '%s\n' "$summary" >"$E2E_LOG_DIR/summary.txt"
        printf 'Logs saved to: %s\n' "$E2E_LOG_DIR"
    fi

    if [[ "$E2E_PASS" -gt 0 && "$E2E_FAIL" -eq 0 && "$E2E_MISSING" -eq 0 ]]; then
        exit 0
    fi
    exit 1
}

main "$@"
