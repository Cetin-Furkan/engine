#!/usr/bin/env bash
# Tier 2: Boundary & Corner Cases Matrix (36 opaque-box E2E tests: T2-F3-01 .. T2-F8-06)

tier2_register() {
    e2e_reg "T2-F3-01" "2" "F3" "Level-0 min grain count & 1 step (--sand=1 --stone=1 --bench=1)" "run_T2_F3_01"
    e2e_reg "T2-F3-02" "2" "F3" "Level-0 zero-step boundary (--bench=0)" "run_T2_F3_02"
    e2e_reg "T2-F3-03" "2" "F3" "Level-0 extreme weak binder + weak ITZ under direct shear" "run_T2_F3_03"
    e2e_reg "T2-F3-04" "2" "F3" "Level-0 extreme powerful binder + strong ITZ under hydrostatic load" "run_T2_F3_04"
    e2e_reg "T2-F3-05" "2" "F3" "Level-0 invalid CLI inputs rejected cleanly without crash" "run_T2_F3_05"
    e2e_reg "T2-F3-06" "2" "F3" "Level-0 6-DOF quaternion & energy boundedness under minimal load" "run_T2_F3_06"

    e2e_reg "T2-F4-01" "2" "F4" "Level-1 degenerate 1x1x1 composed grid" "run_T2_F4_01"
    e2e_reg "T2-F4-02" "2" "F4" "Level-1 asymmetric non-cubic grid (2x3x2)" "run_T2_F4_02"
    e2e_reg "T2-F4-03" "2" "F4" "Level-1 step boundaries (--bench=0, --bench=1)" "run_T2_F4_03"
    e2e_reg "T2-F4-04" "2" "F4" "Level-1 invalid grids (0x0x0, -2x2x2, bad) rejected cleanly" "run_T2_F4_04"
    e2e_reg "T2-F4-05" "2" "F4" "Level-1 extreme weak/weak/shear stability" "run_T2_F4_05"
    e2e_reg "T2-F4-06" "2" "F4" "Level-1 unwritable --export path handled cleanly" "run_T2_F4_06"

    e2e_reg "T2-F5-01" "2" "F5" "granbox sub-warp body counts (--bodies=1, --bodies=2 across 4 solvers)" "run_T2_F5_01"
    e2e_reg "T2-F5-02" "2" "F5" "granbox prime/non-aligned body counts (--bodies=17, --bodies=503)" "run_T2_F5_02"
    e2e_reg "T2-F5-03" "2" "F5" "granbox max scale stress (--bodies=16384 on dsa|mla|nsa)" "run_T2_F5_03"
    e2e_reg "T2-F5-04" "2" "F5" "granbox bench step boundaries (--bench=0, --bench=1)" "run_T2_F5_04"
    e2e_reg "T2-F5-05" "2" "F5" "granbox invalid CLI flags rejected cleanly without crash" "run_T2_F5_05"
    e2e_reg "T2-F5-06" "2" "F5" "granbox Newton 3rd law & non-negativity conservation gate" "run_T2_F5_06"

    e2e_reg "T2-F6-01" "2" "F6" "concrete minimum grid boundary (--grid=8 across 3 solvers)" "run_T2_F6_01"
    e2e_reg "T2-F6-02" "2" "F6" "concrete macro 64^3 capacity boundary (262,144 particles)" "run_T2_F6_02"
    e2e_reg "T2-F6-03" "2" "F6" "concrete odd non-multiple grid (--grid=25) clean handling" "run_T2_F6_03"
    e2e_reg "T2-F6-04" "2" "F6" "concrete bench step boundaries (--bench=0, --bench=1)" "run_T2_F6_04"
    e2e_reg "T2-F6-05" "2" "F6" "concrete invalid CLI flags rejected cleanly without crash" "run_T2_F6_05"
    e2e_reg "T2-F6-06" "2" "F6" "concrete high-contrast crush energy & damage clamping" "run_T2_F6_06"

    e2e_reg "T2-F7-01" "2" "F7" "bench_deepseek_physics invalid flag handling" "run_T2_F7_01"
    e2e_reg "T2-F7-02" "2" "F7" "bench_deepseek_physics finite & non-negative bounds" "run_T2_F7_02"
    e2e_reg "T2-F7-03" "2" "F7" "Lab Notebook zero stub rows, empty cells, or FIXME/XXX" "run_T2_F7_03"
    e2e_reg "T2-F7-04" "2" "F7" "Lab Notebook zero forbidden tag & minimum substantive size" "run_T2_F7_04"
    e2e_reg "T2-F7-05" "2" "F7" "Lab Notebook failed hypotheses include quantitative empirical evidence" "run_T2_F7_05"
    e2e_reg "T2-F7-06" "2" "F7" "M1-M3 unit test binaries execution (concrete_rve, granbox_deepseek, concrete_deepseek)" "run_T2_F7_06"

    e2e_reg "T2-F8-01" "2" "F8" "E2E C23 helper e2e_assert --self-test gate (18/18)" "run_T2_F8_01"
    e2e_reg "T2-F8-02" "2" "F8" "E2E harness strict C23 -Werror build & purity check" "run_T2_F8_02"
    e2e_reg "T2-F8-03" "2" "F8" "test_platform_truth exact invariants check" "run_T2_F8_03"
    e2e_reg "T2-F8-04" "2" "F8" "Core engine --world=0 --bench=15 non-regression" "run_T2_F8_04"
    e2e_reg "T2-F8-05" "2" "F8" "--help clean exit without Wayland compositor" "run_T2_F8_05"
    e2e_reg "T2-F8-06" "2" "F8" "Unset WAYLAND_DISPLAY headless --bench=10 compute check" "run_T2_F8_06"
}

# --- F3 Boundaries ---

run_T2_F3_01() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 30 "$out" "$err" "$bin" --level=0 --sand=1 --stone=1 --binder=standard --load=uniaxial_comp --bench=1 || rc=$?
    e2e_expect_ok "$rc" "concrete_rve min grain 1 step" "$err" || return 1
    e2e_assert_run "min grain finite" check --file="$out" --finite-all --eq=sand_count:1 --eq=stone_count:1 || return 1
}

run_T2_F3_02() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 30 "$out" "$err" "$bin" --level=0 --bench=0 || rc=$?
    e2e_expect_no_crash "$rc" "concrete_rve --bench=0" || return 1
    if [[ "$rc" -eq 0 ]]; then
        e2e_assert_run "bench=0 finite" check --file="$out" --finite-all || return 1
    fi
}

run_T2_F3_03() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 45 "$out" "$err" "$bin" --level=0 --binder=weak --adhesion-sand=weak --adhesion-stone=weak --load=direct_shear --bench=300 || rc=$?
    e2e_expect_ok "$rc" "concrete_rve weak/weak shear" "$err" || return 1
    e2e_assert_run "weak/weak bounds" check --file="$out" --finite-all \
        --ge=binder_damage_frac:0 --le=binder_damage_frac:1 \
        --ge=itz_sand_debond_frac:0 --le=itz_sand_debond_frac:1 \
        --ge=itz_stone_debond_frac:0 --le=itz_stone_debond_frac:1 || return 1
}

run_T2_F3_04() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 45 "$out" "$err" "$bin" --level=0 --binder=powerful --adhesion-sand=strong --adhesion-stone=strong --load=hydrostatic --bench=300 || rc=$?
    e2e_expect_ok "$rc" "concrete_rve powerful hydrostatic" "$err" || return 1
    e2e_assert_run "powerful hydrostatic bounds" check --file="$out" --finite-all \
        --le=dilatation:0 --le=binder_damage_frac:0.5 || return 1
}

run_T2_F3_05() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local cases=("--level=0 --sand=-1 --bench=5" "--level=0 --load=bogus --bench=5" "--level=0 --binder=ultra --bench=5")
    local idx=0
    local c=""
    for c in "${cases[@]}"; do
        idx=$((idx + 1))
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${idx}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${idx}.err"
        local rc=0
        # shellcheck disable=SC2086
        e2e_run 20 "$out" "$err" "$bin" $c || rc=$?
        e2e_expect_clean_err "$rc" "concrete_rve invalid ($c)" "$err" || return 1
    done
}

run_T2_F3_06() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local csv="$E2E_LOG_DIR/${E2E_CUR_TID}_q.csv"
    local rc=0
    e2e_run 30 "$out" "$err" "$bin" --level=0 --load=uniaxial_comp --bench=10 --export="$csv" || rc=$?
    e2e_expect_ok "$rc" "concrete_rve quat check" "$err" || return 1
    e2e_assert_run "quat export finite" check --file="$csv" --finite-all || return 1
    e2e_assert_run "quat unit norm" physics --file="$csv" --quat-keys=qx,qy,qz,qw --tol=1e-3 || return 1
}

# --- F4 Boundaries ---

run_T2_F4_01() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 30 "$out" "$err" "$bin" --level=1 --grid=1x1x1 --solver=exact --bench=50 || rc=$?
    e2e_expect_ok "$rc" "L1 1x1x1" "$err" || return 1
    e2e_assert_run "L1 1x1x1 box_count=1" check --file="$out" --finite-all --eq=box_count:1 || return 1
}

run_T2_F4_02() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run "$(e2e_mode_timeout 60 150)" "$out" "$err" "$bin" --level=1 --grid=2x3x2 --solver=exact --bench=50 || rc=$?
    e2e_expect_ok "$rc" "L1 2x3x2" "$err" || return 1
    e2e_assert_run "L1 2x3x2 box_count=12" check --file="$out" --finite-all --eq=box_count:12 || return 1
}

run_T2_F4_03() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local out1="$E2E_LOG_DIR/${E2E_CUR_TID}_1.out"
    local err1="$E2E_LOG_DIR/${E2E_CUR_TID}_1.err"
    local out0="$E2E_LOG_DIR/${E2E_CUR_TID}_0.out"
    local err0="$E2E_LOG_DIR/${E2E_CUR_TID}_0.err"
    local rc=0
    e2e_run 45 "$out1" "$err1" "$bin" --level=1 --grid=2x2x2 --solver=exact --bench=1 || rc=$?
    e2e_expect_ok "$rc" "L1 bench=1" "$err1" || return 1
    e2e_assert_run "L1 bench=1 finite" check --file="$out1" --finite-all || return 1
    rc=0
    e2e_run 30 "$out0" "$err0" "$bin" --level=1 --grid=2x2x2 --solver=exact --bench=0 || rc=$?
    e2e_expect_no_crash "$rc" "L1 bench=0" || return 1
}

run_T2_F4_04() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local g=""
    for g in 0x0x0 -2x2x2 bad; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${g}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${g}.err"
        local rc=0
        e2e_run 20 "$out" "$err" "$bin" --level=1 --grid="$g" --solver=exact --bench=5 || rc=$?
        e2e_expect_clean_err "$rc" "L1 invalid grid=$g" "$err" || return 1
    done
}

run_T2_F4_05() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run "$(e2e_mode_timeout 60 180)" "$out" "$err" "$bin" --level=1 --grid=2x2x2 --solver=exact --binder=weak --adhesion-sand=weak --adhesion-stone=weak --load=direct_shear --bench=150 || rc=$?
    e2e_expect_ok "$rc" "L1 weak/weak shear" "$err" || return 1
    e2e_assert_run "L1 weak/weak bounds" check --file="$out" --finite-all \
        --ge=binder_damage_frac:0 --le=binder_damage_frac:1 \
        --ge=itz_sand_debond_frac:0 --le=itz_sand_debond_frac:1 \
        --ge=itz_stone_debond_frac:0 --le=itz_stone_debond_frac:1 || return 1
}

run_T2_F4_06() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 20 "$out" "$err" "$bin" --level=1 --grid=2x2x2 --bench=5 --export=/nonexistent_e2e_dir/out.csv || rc=$?
    e2e_expect_clean_err "$rc" "L1 unwritable export" "$err" || return 1
}

# --- F5 Boundaries ---

run_T2_F5_01() {
    e2e_probe_bin granbox || return $?
    local bin="$(e2e_bin_dir)/granbox"
    local s=""
    local n=""
    for s in exact dsa mla nsa; do
        for n in 1 2; do
            local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}_${n}.out"
            local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}_${n}.err"
            local rc=0
            e2e_run 45 "$out" "$err" "$bin" --solver="$s" --bodies="$n" --bench=20 || rc=$?
            e2e_expect_ok "$rc" "granbox $s bodies=$n" "$err" || return 1
            e2e_assert_run "granbox $s bodies=$n finite" check --file="$out" --finite-all --eq=bodies:"$n" || return 1
        done
    done
}

run_T2_F5_02() {
    e2e_probe_bin granbox || return $?
    local bin="$(e2e_bin_dir)/granbox"
    local s=""
    local n=""
    for s in dsa mla nsa; do
        for n in 17 503; do
            local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}_${n}.out"
            local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}_${n}.err"
            local rc=0
            e2e_run 45 "$out" "$err" "$bin" --solver="$s" --bodies="$n" --bench=20 || rc=$?
            e2e_expect_ok "$rc" "granbox $s bodies=$n" "$err" || return 1
            e2e_assert_run "granbox $s bodies=$n finite" check --file="$out" --finite-all --eq=bodies:"$n" || return 1
        done
    done
}

run_T2_F5_03() {
    e2e_probe_bin granbox || return $?
    local bin="$(e2e_bin_dir)/granbox"
    local s=""
    for s in dsa mla nsa; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.err"
        local rc=0
        e2e_run 90 "$out" "$err" "$bin" --solver="$s" --bodies=16384 --bench=20 || rc=$?
        e2e_expect_ok "$rc" "granbox $s bodies=16384" "$err" || return 1
        e2e_assert_run "granbox $s 16384 bounds" check --file="$out" --finite-all \
            --eq=bodies:16384 --le=vram_bytes:1073741824 || return 1
        e2e_assert_run "granbox $s 16384 momentum" physics --file="$out" --momentum-res=momentum_residual --tol=0.05 || return 1
    done
}

run_T2_F5_04() {
    e2e_probe_bin granbox || return $?
    local bin="$(e2e_bin_dir)/granbox"
    local out1="$E2E_LOG_DIR/${E2E_CUR_TID}_1.out"
    local err1="$E2E_LOG_DIR/${E2E_CUR_TID}_1.err"
    local out0="$E2E_LOG_DIR/${E2E_CUR_TID}_0.out"
    local err0="$E2E_LOG_DIR/${E2E_CUR_TID}_0.err"
    local rc=0
    e2e_run 45 "$out1" "$err1" "$bin" --solver=dsa --bodies=500 --bench=1 || rc=$?
    e2e_expect_ok "$rc" "granbox bench=1" "$err1" || return 1
    e2e_assert_run "granbox bench=1 finite" check --file="$out1" --finite-all || return 1
    rc=0
    e2e_run 30 "$out0" "$err0" "$bin" --solver=dsa --bodies=500 --bench=0 || rc=$?
    e2e_expect_no_crash "$rc" "granbox bench=0" || return 1
}

run_T2_F5_05() {
    e2e_probe_bin granbox || return $?
    local bin="$(e2e_bin_dir)/granbox"
    local cases=("--solver=bad --bodies=500 --bench=5" "--solver=dsa --bodies=0 --bench=5" "--solver=dsa --bodies=-5 --bench=5" "--solver=dsa --bodies=500 --bench=-1")
    local idx=0
    local c=""
    for c in "${cases[@]}"; do
        idx=$((idx + 1))
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${idx}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${idx}.err"
        local rc=0
        # shellcheck disable=SC2086
        e2e_run 20 "$out" "$err" "$bin" $c || rc=$?
        e2e_expect_clean_err "$rc" "granbox invalid ($c)" "$err" || return 1
    done
}

run_T2_F5_06() {
    e2e_probe_bin granbox || return $?
    local bin="$(e2e_bin_dir)/granbox"
    local s=""
    for s in exact dsa mla nsa; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.err"
        local rc=0
        e2e_run 60 "$out" "$err" "$bin" --solver="$s" --bodies=500 --bench=200 || rc=$?
        e2e_expect_ok "$rc" "granbox conservation $s" "$err" || return 1
        e2e_assert_run "granbox $s non-negative" check --file="$out" --finite-all \
            --gt=vram_bytes:0 --ge=ms_per_step:0 --ge=gpu_ns_step:0 --ge=energy:0 || return 1
        e2e_assert_run "granbox $s momentum" physics --file="$out" --momentum-res=momentum_residual --tol=1e-2 || return 1
    done
}

# --- F6 Boundaries ---

run_T2_F6_01() {
    e2e_probe_bin concrete || return $?
    local bin="$(e2e_bin_dir)/concrete"
    local s=""
    for s in exact mla_quant engram_nsa; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.err"
        local rc=0
        e2e_run 45 "$out" "$err" "$bin" --solver="$s" --grid=8 --bench=30 || rc=$?
        e2e_expect_ok "$rc" "concrete $s grid=8" "$err" || return 1
        e2e_assert_run "concrete $s grid=8 finite" check --file="$out" --finite-all --eq=grid_n:8 || return 1
    done
}

run_T2_F6_02() {
    e2e_probe_bin concrete || return $?
    local bin="$(e2e_bin_dir)/concrete"
    local s=""
    for s in mla_quant engram_nsa; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.err"
        local rc=0
        e2e_run 90 "$out" "$err" "$bin" --solver="$s" --grid=64 --bench=15 || rc=$?
        e2e_expect_no_crash "$rc" "concrete $s grid=64" || return 1
        if [[ "$rc" -eq 0 ]]; then
            e2e_assert_run "concrete $s grid=64 bounds" check --file="$out" --finite-all \
                --le=total_vram_bytes:2147483648 --gt=bond_vram_bytes:0 || return 1
        elif [[ ! -s "$err" ]]; then
            e2e_fail "concrete $s grid=64 failed (rc=$rc) without diagnostic stderr"
            return 1
        fi
    done
}

run_T2_F6_03() {
    e2e_probe_bin concrete || return $?
    local bin="$(e2e_bin_dir)/concrete"
    local s=""
    for s in mla_quant engram_nsa; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.err"
        local rc=0
        e2e_run 45 "$out" "$err" "$bin" --solver="$s" --grid=25 --bench=20 || rc=$?
        e2e_expect_no_crash "$rc" "concrete $s grid=25" || return 1
        if [[ "$rc" -eq 0 ]]; then
            e2e_assert_run "concrete $s grid=25 finite" check --file="$out" --finite-all || return 1
        fi
    done
}

run_T2_F6_04() {
    e2e_probe_bin concrete || return $?
    local bin="$(e2e_bin_dir)/concrete"
    local out1="$E2E_LOG_DIR/${E2E_CUR_TID}_1.out"
    local err1="$E2E_LOG_DIR/${E2E_CUR_TID}_1.err"
    local out0="$E2E_LOG_DIR/${E2E_CUR_TID}_0.out"
    local err0="$E2E_LOG_DIR/${E2E_CUR_TID}_0.err"
    local rc=0
    e2e_run 45 "$out1" "$err1" "$bin" --solver=mla_quant --grid=24 --bench=1 || rc=$?
    e2e_expect_ok "$rc" "concrete bench=1" "$err1" || return 1
    e2e_assert_run "concrete bench=1 finite" check --file="$out1" --finite-all || return 1
    rc=0
    e2e_run 30 "$out0" "$err0" "$bin" --solver=mla_quant --grid=24 --bench=0 || rc=$?
    e2e_expect_no_crash "$rc" "concrete bench=0" || return 1
}

run_T2_F6_05() {
    e2e_probe_bin concrete || return $?
    local bin="$(e2e_bin_dir)/concrete"
    local cases=("--solver=foo --grid=24 --bench=5" "--solver=exact --grid=0 --bench=5" "--solver=exact --grid=-8 --bench=5" "--solver=exact --grid=24 --bench=-3")
    local idx=0
    local c=""
    for c in "${cases[@]}"; do
        idx=$((idx + 1))
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${idx}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${idx}.err"
        local rc=0
        # shellcheck disable=SC2086
        e2e_run 20 "$out" "$err" "$bin" $c || rc=$?
        e2e_expect_clean_err "$rc" "concrete invalid ($c)" "$err" || return 1
    done
}

run_T2_F6_06() {
    e2e_probe_bin concrete || return $?
    local bin="$(e2e_bin_dir)/concrete"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 60 "$out" "$err" "$bin" --solver=engram_nsa --load=crush --preset=contrast --grid=24 --bench=200 || rc=$?
    e2e_expect_ok "$rc" "concrete crush contrast engram_nsa" "$err" || return 1
    e2e_assert_run "concrete crush clamping" check --file="$out" --finite-all \
        --ge=crack_frac:0 --le=crack_frac:1 --gt=peak_stress_pa:0 --ge=p_wave_arrival_us:0 --ge=gpu_ms_step:0 || return 1
}

# --- F7 Boundaries ---

run_T2_F7_01() {
    e2e_probe_bin bench_deepseek_physics || return $?
    local bin="$(e2e_bench_bin)"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 30 "$out" "$err" "$bin" --invalid-e2e-flag || rc=$?
    e2e_expect_no_crash "$rc" "bench_deepseek_physics invalid flag" || return 1
}

run_T2_F7_02() {
    e2e_probe_bin bench_deepseek_physics || return $?
    local bin="$(e2e_bench_bin)"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 120 "$out" "$err" "$bin" || rc=$?
    e2e_expect_ok "$rc" "bench_deepseek_physics" "$err" || return 1
    e2e_assert_run "bench_deepseek_physics finite" check --file="$out" --finite-all || return 1
}

run_T2_F7_03() {
    local doc="$(e2e_doc_path)"
    if [[ ! -f "$doc" ]]; then
        e2e_missing "Lab Notebook missing: $doc"
        return 2
    fi
    e2e_assert_run "Lab Notebook no stubs/empty cells" doc-audit --doc="$doc" \
        --forbid-ci=FIXME --forbid-ci=XXX --reject-empty-cells || return 1
}

run_T2_F7_04() {
    local doc="$(e2e_doc_path)"
    if [[ ! -f "$doc" ]]; then
        e2e_missing "Lab Notebook missing: $doc"
        return 2
    fi
    local ban='che''ri'
    e2e_assert_run "Lab Notebook size & zero forbidden tag" doc-audit --doc="$doc" \
        --forbid-ci="$ban" --min-bytes=4096 || return 1
}

run_T2_F7_05() {
    local doc="$(e2e_doc_path)"
    if [[ ! -f "$doc" ]]; then
        e2e_missing "Lab Notebook missing: $doc"
        return 2
    fi
    e2e_assert_run "Lab Notebook failed hypothesis evidence" doc-audit --doc="$doc" \
        --require-numeric-near=Rejected || return 1
}

run_T2_F7_06() {
    local names=(test_concrete_rve test_granbox_deepseek test_concrete_deepseek)
    local n=""
    for n in "${names[@]}"; do
        local tbin="$(e2e_unit_test_bin "$n")"
        if [[ ! -x "$tbin" ]]; then
            e2e_missing "M1-M3 unit test binary missing: $tbin"
            return 2
        fi
    done
    for n in "${names[@]}"; do
        local tbin="$(e2e_unit_test_bin "$n")"
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${n}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${n}.err"
        local rc=0
        e2e_run 360 "$out" "$err" "$tbin" || rc=$?
        e2e_expect_ok "$rc" "$n" "$err" || return 1
    done
}

# --- F8 Boundaries ---

run_T2_F8_01() {
    if [[ ! -x "$E2E_ASSERT" ]]; then
        e2e_missing "e2e_assert not built: $E2E_ASSERT"
        return 2
    fi
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 20 "$out" "$err" "$E2E_ASSERT" --self-test || rc=$?
    e2e_expect_ok "$rc" "e2e_assert --self-test" "$err" || return 1
}

run_T2_F8_02() {
    local troot="$(e2e_target_root)"
    if [[ ! -f "$troot/tests/e2e_deepseek/Makefile.e2e" ]]; then
        e2e_missing "Makefile.e2e missing under $troot/tests/e2e_deepseek"
        return 2
    fi
    local iso_build="$E2E_LOG_DIR/${E2E_CUR_TID}_iso_build"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 30 "$out" "$err" make -f "$troot/tests/e2e_deepseek/Makefile.e2e" E2E_BUILD_DIR="$iso_build" clean all check-c23 || rc=$?
    rm -rf "$iso_build"
    e2e_expect_ok "$rc" "Makefile.e2e clean all check-c23" "$err" || return 1
    if grep -qi "warning:" "$out" "$err"; then
        e2e_fail "compiler warning in Makefile.e2e build"
        return 1
    fi
}

run_T2_F8_03() {
    local tbin="$(e2e_unit_test_bin "test_platform_truth")"
    if [[ ! -x "$tbin" ]]; then
        e2e_missing "test_platform_truth binary missing: $tbin (run make test first)"
        return 2
    fi
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    (cd "$REPO_ROOT" && e2e_run_env 300 "$out" "$err" "$tbin") || rc=$?
    e2e_expect_ok "$rc" "test_platform_truth" "$err" || return 1
}

run_T2_F8_04() {
    e2e_probe_bin engine || return $?
    local bin="$(e2e_bin_dir)/engine"
    if [[ -z "${WAYLAND_DISPLAY:-}" ]]; then
        e2e_missing "WAYLAND_DISPLAY unset for engine windowed bench"
        return 2
    fi
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run_env 30 "$out" "$err" "$bin" --world=0 --bench=15 || rc=$?
    e2e_expect_ok "$rc" "engine --world=0 --bench=15" "$err" || return 1
}

run_T2_F8_05() {
    local bdir="$(e2e_bin_dir)"
    local t=""
    for t in concrete_rve granbox concrete; do
        e2e_probe_bin "$t" "$bdir" || return $?
    done
    for t in concrete_rve granbox concrete; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${t}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${t}.err"
        local rc=0
        e2e_run 10 "$out" "$err" "$bdir/$t" --help || rc=$?
        e2e_expect_ok "$rc" "$t --help headless" "$err" || return 1
    done
}

run_T2_F8_06() {
    local bdir="$(e2e_bin_dir)"
    local t=""
    for t in concrete_rve granbox concrete; do
        e2e_probe_bin "$t" "$bdir" || return $?
    done
    for t in concrete_rve granbox concrete; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${t}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${t}.err"
        local rc=0
        e2e_run 45 "$out" "$err" "$bdir/$t" --bench=10 || rc=$?
        e2e_expect_ok "$rc" "$t --bench=10 headless" "$err" || return 1
        e2e_assert_run "$t --bench=10 finite" check --file="$out" --finite-all || return 1
    done
}
