#!/usr/bin/env bash
# Tier 1: Feature Coverage Matrix (36 opaque-box E2E tests: T1-F3-01 .. T1-F8-06)

tier1_register() {
    e2e_reg "T1-F3-01" "1" "F3" "Nominal Level-0 micro-RVE baseline" "run_T1_F3_01"
    e2e_reg "T1-F3-02" "1" "F3" "Level-0 binder strength parametric ordering (weak < standard < powerful)" "run_T1_F3_02"
    e2e_reg "T1-F3-03" "1" "F3" "Level-0 sand ITZ adhesion sensitivity (weak vs strong)" "run_T1_F3_03"
    e2e_reg "T1-F3-04" "1" "F3" "Level-0 stone ITZ adhesion sensitivity (weak vs strong)" "run_T1_F3_04"
    e2e_reg "T1-F3-05" "1" "F3" "Level-0 all 4 load modes (uniaxial_comp, triaxial, direct_shear, hydrostatic)" "run_T1_F3_05"
    e2e_reg "T1-F3-06" "1" "F3" "Level-0 trajectory & 6-DOF quaternion export" "run_T1_F3_06"

    e2e_reg "T1-F4-01" "1" "F4" "Level-1 2x2x2 composed exact baseline" "run_T1_F4_01"
    e2e_reg "T1-F4-02" "1" "F4" "Level-1 3x3x3 composed exact baseline" "run_T1_F4_02"
    e2e_reg "T1-F4-03" "1" "F4" "Level-1 force-chain anisotropy & axial load transfer equilibrium" "run_T1_F4_03"
    e2e_reg "T1-F4-04" "1" "F4" "Level-1 cohesive vs adhesive failure separation" "run_T1_F4_04"
    e2e_reg "T1-F4-05" "1" "F4" "Level-1 trajectory/Engram CSV export" "run_T1_F4_05"
    e2e_reg "T1-F4-06" "1" "F4" "Level-1 exact ground-truth seed determinism" "run_T1_F4_06"

    e2e_reg "T1-F5-01" "1" "F5" "granbox exact baseline (500 bodies)" "run_T1_F5_01"
    e2e_reg "T1-F5-02" "1" "F5" "granbox DSA-DEM fidelity & momentum conservation" "run_T1_F5_02"
    e2e_reg "T1-F5-03" "1" "F5" "granbox MLA-Shape + SE(3) VRAM reduction & fidelity" "run_T1_F5_03"
    e2e_reg "T1-F5-04" "1" "F5" "granbox NSA-DEM 3-branch fidelity" "run_T1_F5_04"
    e2e_reg "T1-F5-05" "1" "F5" "granbox scaled 4096 bodies across dsa|mla|nsa" "run_T1_F5_05"
    e2e_reg "T1-F5-06" "1" "F5" "granbox legacy flag compatibility with DeepSeek solver" "run_T1_F5_06"

    e2e_reg "T1-F6-01" "1" "F6" "concrete exact 24^3 baseline" "run_T1_F6_01"
    e2e_reg "T1-F6-02" "1" "F6" "concrete mla_quant bond VRAM compression & fidelity" "run_T1_F6_02"
    e2e_reg "T1-F6-03" "1" "F6" "concrete engram_nsa speed/VRAM & fidelity" "run_T1_F6_03"
    e2e_reg "T1-F6-04" "1" "F6" "concrete macro 48^3 scaling (mla_quant, engram_nsa)" "run_T1_F6_04"
    e2e_reg "T1-F6-05" "1" "F6" "concrete_rve Level-1 meta vs exact accuracy & VRAM" "run_T1_F6_05"
    e2e_reg "T1-F6-06" "1" "F6" "concrete legacy crush + contrast + mla_quant" "run_T1_F6_06"

    e2e_reg "T1-F7-01" "1" "F7" "bench_deepseek_physics harness runs cleanly" "run_T1_F7_01"
    e2e_reg "T1-F7-02" "1" "F7" "Lab Notebook DeepSeek synthesis terms audit" "run_T1_F7_02"
    e2e_reg "T1-F7-03" "1" "F7" "Lab Notebook invented DEM & concrete algorithms reasoning" "run_T1_F7_03"
    e2e_reg "T1-F7-04" "1" "F7" "Lab Notebook failed/rejected hypotheses documentation" "run_T1_F7_04"
    e2e_reg "T1-F7-05" "1" "F7" "Lab Notebook real benchmark tables audit" "run_T1_F7_05"
    e2e_reg "T1-F7-06" "1" "F7" "Lab Notebook zero placeholders & Iris Xe telemetry traceability" "run_T1_F7_06"

    e2e_reg "T1-F8-01" "1" "F8" "Zero C99 bool header across include/ src/ examples/ tests/" "run_T1_F8_01"
    e2e_reg "T1-F8-02" "1" "F8" "Zero forbidden legacy pointer tag across repo tree" "run_T1_F8_02"
    e2e_reg "T1-F8-03" "1" "F8" "Zero-warning Debug & Release builds + dead-code gate" "run_T1_F8_03"
    e2e_reg "T1-F8-04" "1" "F8" "Bare spirv-val --target-env vulkan1.4 on new SPIR-V modules" "run_T1_F8_04"
    e2e_reg "T1-F8-05" "1" "F8" "Debug SyncVal + GPU-AV zero validation errors" "run_T1_F8_05"
    e2e_reg "T1-F8-06" "1" "F8" "make test + test_platform_truth + gmpack unstaged gate" "run_T1_F8_06"
}

# --- F3: Level 0 Micro-RVE ---

run_T1_F3_01() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 45 "$out" "$err" "$bin" --level=0 --sand=6 --stone=1 --binder=standard --adhesion-sand=strong --adhesion-stone=strong --load=uniaxial_comp --bench=200 || rc=$?
    e2e_expect_ok "$rc" "concrete_rve L0 baseline" "$err" || return 1
    e2e_assert_run "L0 metrics" check --file="$out" --finite-all \
        --eq=sand_count:6 --eq=stone_count:1 --gt=peak_stress_pa:0 \
        --ge=binder_damage_frac:0 --le=binder_damage_frac:1 \
        --ge=itz_sand_debond_frac:0 --le=itz_sand_debond_frac:1 \
        --ge=itz_stone_debond_frac:0 --le=itz_stone_debond_frac:1 || return 1
}

run_T1_F3_02() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local b=""
    for b in weak standard powerful; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${b}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${b}.err"
        local rc=0
        e2e_run 45 "$out" "$err" "$bin" --level=0 --sand=6 --stone=1 --binder="$b" --load=uniaxial_comp --seed=1 --bench=200 || rc=$?
        e2e_expect_ok "$rc" "concrete_rve binder=$b" "$err" || return 1
        e2e_assert_run "finite binder=$b" check --file="$out" --finite-all --gt=peak_stress_pa:0 --gt=effective_stiffness_pa:0 || return 1
    done
    e2e_assert_run "weak < standard" compare --ref="$E2E_LOG_DIR/${E2E_CUR_TID}_weak.out" --cand="$E2E_LOG_DIR/${E2E_CUR_TID}_standard.out" \
        --order=peak_stress_pa:gt || return 1
    e2e_assert_run "standard < powerful" compare --ref="$E2E_LOG_DIR/${E2E_CUR_TID}_standard.out" --cand="$E2E_LOG_DIR/${E2E_CUR_TID}_powerful.out" \
        --order=peak_stress_pa:gt || return 1
    e2e_assert_run "stiffness weak < powerful" compare --ref="$E2E_LOG_DIR/${E2E_CUR_TID}_weak.out" --cand="$E2E_LOG_DIR/${E2E_CUR_TID}_powerful.out" \
        --order=effective_stiffness_pa:gt || return 1
}

run_T1_F3_03() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local a=""
    for a in weak strong; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${a}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${a}.err"
        local rc=0
        e2e_run 45 "$out" "$err" "$bin" --level=0 --binder=standard --adhesion-sand="$a" --adhesion-stone=strong --load=uniaxial_comp --seed=1 --bench=200 || rc=$?
        e2e_expect_ok "$rc" "concrete_rve adhesion-sand=$a" "$err" || return 1
        e2e_assert_run "finite adh-sand=$a" check --file="$out" --finite-all --require=itz_sand_debond_frac --require=peak_stress_pa || return 1
    done
    local wout="$E2E_LOG_DIR/${E2E_CUR_TID}_weak.out"
    local sout="$E2E_LOG_DIR/${E2E_CUR_TID}_strong.out"
    if ! "$E2E_ASSERT" compare --ref="$sout" --cand="$wout" --order=itz_sand_debond_frac:gt >/dev/null 2>&1; then
        e2e_assert_run "weak adhesion reduces peak_stress" compare --ref="$sout" --cand="$wout" --order=peak_stress_pa:lt || return 1
    fi
}

run_T1_F3_04() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local a=""
    for a in weak strong; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${a}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${a}.err"
        local rc=0
        e2e_run 45 "$out" "$err" "$bin" --level=0 --binder=standard --adhesion-sand=strong --adhesion-stone="$a" --load=uniaxial_comp --seed=1 --bench=200 || rc=$?
        e2e_expect_ok "$rc" "concrete_rve adhesion-stone=$a" "$err" || return 1
        e2e_assert_run "finite adh-stone=$a" check --file="$out" --finite-all --require=itz_stone_debond_frac --require=peak_stress_pa || return 1
    done
    local wout="$E2E_LOG_DIR/${E2E_CUR_TID}_weak.out"
    local sout="$E2E_LOG_DIR/${E2E_CUR_TID}_strong.out"
    e2e_assert_run "stone ITZ debond weak > strong" compare --ref="$sout" --cand="$wout" --order=itz_stone_debond_frac:gt || return 1
    e2e_assert_run "stone ITZ peak stress weak < strong" compare --ref="$sout" --cand="$wout" --order=peak_stress_pa:lt || return 1
}

run_T1_F3_05() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local m=""
    for m in uniaxial_comp triaxial direct_shear hydrostatic; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${m}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${m}.err"
        local rc=0
        e2e_run 45 "$out" "$err" "$bin" --level=0 --binder=standard --load="$m" --bench=150 || rc=$?
        e2e_expect_ok "$rc" "concrete_rve load=$m" "$err" || return 1
        e2e_assert_run "finite load=$m" check --file="$out" --finite-all || return 1
    done
    if ! "$E2E_ASSERT" check --file="$E2E_LOG_DIR/${E2E_CUR_TID}_direct_shear.out" --gt=shear_stress_pa:0 >/dev/null 2>&1; then
        e2e_assert_run "direct_shear nonzero shear" check --file="$E2E_LOG_DIR/${E2E_CUR_TID}_direct_shear.out" --lt=shear_stress_pa:0 || return 1
    fi
    e2e_assert_run "hydrostatic compaction" check --file="$E2E_LOG_DIR/${E2E_CUR_TID}_hydrostatic.out" --lt=dilatation:0 || return 1
    e2e_assert_run "triaxial >= uniaxial" compare --ref="$E2E_LOG_DIR/${E2E_CUR_TID}_uniaxial_comp.out" \
        --cand="$E2E_LOG_DIR/${E2E_CUR_TID}_triaxial.out" --order=peak_stress_pa:ge || return 1
}

run_T1_F3_06() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local csv="$E2E_LOG_DIR/${E2E_CUR_TID}_rve_l0.csv"
    local rc=0
    e2e_run 45 "$out" "$err" "$bin" --level=0 --sand=6 --stone=1 --load=direct_shear --bench=150 --export="$csv" || rc=$?
    e2e_expect_ok "$rc" "concrete_rve L0 export" "$err" || return 1
    if [[ ! -s "$csv" ]]; then
        e2e_fail "export file empty or missing: $csv"
        return 1
    fi
    e2e_assert_run "L0 export checks" check --file="$csv" --finite-all \
        --require=effective_stiffness_pa --require=force_chain_anisotropy --require=binder_damage_frac || return 1
    e2e_assert_run "L0 quat unit norm" physics --file="$csv" --quat-keys=qx,qy,qz,qw --tol=1e-3 || return 1
}

# --- F4: Level 1 Composed Exact ---

run_T1_F4_01() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run "$(e2e_mode_timeout 60 180)" "$out" "$err" "$bin" --level=1 --grid=2x2x2 --solver=exact --load=uniaxial_comp --bench=150 || rc=$?
    e2e_expect_ok "$rc" "concrete_rve L1 2x2x2" "$err" || return 1
    e2e_assert_run "L1 2x2x2 metrics" check --file="$out" --finite-all \
        --eq=box_count:8 --ge=sand_count:8 --ge=stone_count:8 --gt=peak_stress_pa:0 --ge=force_chain_anisotropy:0 || return 1
}

run_T1_F4_02() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run "$(e2e_mode_timeout 90 300)" "$out" "$err" "$bin" --level=1 --grid=3x3x3 --solver=exact --load=uniaxial_comp --bench=100 || rc=$?
    e2e_expect_ok "$rc" "concrete_rve L1 3x3x3" "$err" || return 1
    e2e_assert_run "L1 3x3x3 metrics" check --file="$out" --finite-all \
        --eq=box_count:27 --ge=stone_count:27 --gt=peak_stress_pa:0 || return 1
}

run_T1_F4_03() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run "$(e2e_mode_timeout 90 480)" "$out" "$err" "$bin" --level=1 --grid=2x2x2 --solver=exact --load=uniaxial_comp --bench=2400 || rc=$?
    e2e_expect_ok "$rc" "concrete_rve L1 equilibrium" "$err" || return 1
    e2e_assert_run "L1 force transfer" check --file="$out" --finite-all \
        --gt=force_chain_anisotropy:0 --gt=top_force_n:0 --gt=bot_force_n:0 || return 1
    e2e_assert_run "L1 top/bot balance" physics --file="$out" --balance-pair=top_force_n:bot_force_n --tol=0.15 || return 1
}

run_T1_F4_04() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local wout="$E2E_LOG_DIR/${E2E_CUR_TID}_weakb.out"
    local werr="$E2E_LOG_DIR/${E2E_CUR_TID}_weakb.err"
    local aout="$E2E_LOG_DIR/${E2E_CUR_TID}_weaka.out"
    local aerr="$E2E_LOG_DIR/${E2E_CUR_TID}_weaka.err"
    local tlim
    tlim="$(e2e_mode_timeout 60 240)"
    local rc=0
    e2e_run "$tlim" "$wout" "$werr" "$bin" --level=1 --grid=2x2x2 --solver=exact --binder=weak --adhesion-sand=strong --adhesion-stone=strong --load=uniaxial_comp --bench=600 || rc=$?
    e2e_expect_ok "$rc" "L1 weak binder" "$werr" || return 1
    e2e_run "$tlim" "$aout" "$aerr" "$bin" --level=1 --grid=2x2x2 --solver=exact --binder=powerful --adhesion-sand=weak --adhesion-stone=weak --load=uniaxial_comp --bench=600 || rc=$?
    e2e_expect_ok "$rc" "L1 weak ITZ" "$aerr" || return 1
    e2e_assert_run "finite weakb" check --file="$wout" --finite-all || return 1
    e2e_assert_run "finite weaka" check --file="$aout" --finite-all || return 1
    e2e_assert_run "cohesive damage weakb > weaka" compare --ref="$aout" --cand="$wout" --order=binder_damage_frac:gt || return 1
    e2e_assert_run "adhesive ITZ weaka > weakb" compare --ref="$wout" --cand="$aout" --order=itz_stone_debond_frac:gt || return 1
}

run_T1_F4_05() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local csv="$E2E_LOG_DIR/${E2E_CUR_TID}_engram_l1.csv"
    local rc=0
    e2e_run "$(e2e_mode_timeout 60 180)" "$out" "$err" "$bin" --level=1 --grid=2x2x2 --solver=exact --load=triaxial --bench=120 --export="$csv" || rc=$?
    e2e_expect_ok "$rc" "L1 csv export" "$err" || return 1
    e2e_assert_run "L1 csv rows & columns" check --file="$csv" --finite-all \
        --min-rows=peak_stress_pa:10 --require=dilatation --require=binder_damage_frac || return 1
}

run_T1_F4_06() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local o1="$E2E_LOG_DIR/${E2E_CUR_TID}_r1.out"
    local e1="$E2E_LOG_DIR/${E2E_CUR_TID}_r1.err"
    local o2="$E2E_LOG_DIR/${E2E_CUR_TID}_r2.out"
    local e2="$E2E_LOG_DIR/${E2E_CUR_TID}_r2.err"
    local tlim
    tlim="$(e2e_mode_timeout 60 150)"
    local rc=0
    e2e_run "$tlim" "$o1" "$e1" "$bin" --level=1 --grid=2x2x2 --solver=exact --seed=42 --bench=80 || rc=$?
    e2e_expect_ok "$rc" "L1 seed=42 run1" "$e1" || return 1
    e2e_run "$tlim" "$o2" "$e2" "$bin" --level=1 --grid=2x2x2 --solver=exact --seed=42 --bench=80 || rc=$?
    e2e_expect_ok "$rc" "L1 seed=42 run2" "$e2" || return 1
    e2e_assert_run "L1 seed determinism" compare --ref="$o1" --cand="$o2" \
        --l2-keys=peak_stress_pa,effective_stiffness_pa,binder_damage_frac --max-l2-rel=1e-5 || return 1
}

# --- F5: granbox DeepSeek DEM ---

run_T1_F5_01() {
    e2e_probe_bin granbox || return $?
    local bin="$(e2e_bin_dir)/granbox"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 60 "$out" "$err" "$bin" --solver=exact --bodies=500 --bench=120 || rc=$?
    e2e_expect_ok "$rc" "granbox exact 500" "$err" || return 1
    e2e_assert_run "granbox exact bounds" check --file="$out" --finite-all \
        --eq=bodies:500 --gt=vram_bytes:0 --gt=ms_per_step:0 --gt=gpu_ns_step:0 \
        --ge=contact_count:0 --ge=energy:0 --approx=l2_error:0:1e-9 || return 1
    e2e_assert_run "granbox exact momentum" physics --file="$out" --momentum-res=momentum_residual --tol=1e-2 || return 1
}

run_T1_F5_02() {
    e2e_probe_bin granbox || return $?
    local bin="$(e2e_bin_dir)/granbox"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 60 "$out" "$err" "$bin" --solver=dsa --bodies=500 --bench=120 || rc=$?
    e2e_expect_ok "$rc" "granbox dsa 500" "$err" || return 1
    e2e_assert_run "granbox dsa bounds" check --file="$out" --finite-all \
        --le=l2_error:0.05 --gt=contact_count:0 --gt=vram_bytes:0 || return 1
    e2e_assert_run "granbox dsa momentum" physics --file="$out" --momentum-res=momentum_residual --tol=1e-2 || return 1
}

run_T1_F5_03() {
    e2e_probe_bin granbox || return $?
    local bin="$(e2e_bin_dir)/granbox"
    local ref="$E2E_LOG_DIR/${E2E_CUR_TID}_ref.out"
    local ref_e="$E2E_LOG_DIR/${E2E_CUR_TID}_ref.err"
    local cand="$E2E_LOG_DIR/${E2E_CUR_TID}_mla.out"
    local cand_e="$E2E_LOG_DIR/${E2E_CUR_TID}_mla.err"
    local rc=0
    e2e_run 60 "$ref" "$ref_e" "$bin" --solver=exact --bodies=500 --bench=120 || rc=$?
    e2e_expect_ok "$rc" "granbox exact ref" "$ref_e" || return 1
    e2e_run 60 "$cand" "$cand_e" "$bin" --solver=mla --bodies=500 --bench=120 || rc=$?
    e2e_expect_ok "$rc" "granbox mla" "$cand_e" || return 1
    e2e_assert_run "granbox mla bounds" check --file="$cand" --finite-all --le=l2_error:0.05 || return 1
    e2e_assert_run "granbox mla momentum" physics --file="$cand" --momentum-res=momentum_residual --tol=1e-2 || return 1
    e2e_assert_run "granbox mla vram <= 0.80x" compare --ref="$ref" --cand="$cand" --vram-key=vram_bytes --max-vram-ratio=0.80 || return 1
}

run_T1_F5_04() {
    e2e_probe_bin granbox || return $?
    local bin="$(e2e_bin_dir)/granbox"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 60 "$out" "$err" "$bin" --solver=nsa --bodies=500 --bench=120 || rc=$?
    e2e_expect_ok "$rc" "granbox nsa 500" "$err" || return 1
    e2e_assert_run "granbox nsa bounds" check --file="$out" --finite-all --le=l2_error:0.05 --ge=energy:0 || return 1
    e2e_assert_run "granbox nsa momentum" physics --file="$out" --momentum-res=momentum_residual --tol=1e-2 || return 1
}

run_T1_F5_05() {
    e2e_probe_bin granbox || return $?
    local bin="$(e2e_bin_dir)/granbox"
    local s=""
    for s in dsa mla nsa; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.err"
        local rc=0
        e2e_run 60 "$out" "$err" "$bin" --solver="$s" --bodies=4096 --bench=60 || rc=$?
        e2e_expect_ok "$rc" "granbox $s 4096" "$err" || return 1
        e2e_assert_run "granbox $s 4096 bounds" check --file="$out" --finite-all \
            --eq=bodies:4096 --le=vram_bytes:536870912 --lt=ms_per_step:50.0 || return 1
        e2e_assert_run "granbox $s 4096 momentum" physics --file="$out" --momentum-res=momentum_residual --tol=1e-2 || return 1
    done
}

run_T1_F5_06() {
    e2e_probe_bin granbox || return $?
    local bin="$(e2e_bin_dir)/granbox"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 60 "$out" "$err" "$bin" --solver=dsa --drop=staged --seed=7 --substeps=4 --bodies=500 --bench=60 || rc=$?
    e2e_expect_ok "$rc" "granbox legacy flags" "$err" || return 1
    e2e_assert_run "granbox legacy metrics" check --file="$out" --finite-all --eq=bodies:500 --gt=vram_bytes:0 || return 1
    e2e_assert_run "granbox legacy momentum" physics --file="$out" --momentum-res=momentum_residual --tol=1e-2 || return 1
}

# --- F6: concrete & concrete_rve DeepSeek Meta-Solvers ---

run_T1_F6_01() {
    e2e_probe_bin concrete || return $?
    local bin="$(e2e_bin_dir)/concrete"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 60 "$out" "$err" "$bin" --solver=exact --grid=24 --bench=120 || rc=$?
    e2e_expect_ok "$rc" "concrete exact 24" "$err" || return 1
    e2e_assert_run "concrete exact bounds" check --file="$out" --finite-all \
        --eq=grid_n:24 --gt=bond_vram_bytes:0 --gt=total_vram_bytes:0 --gt=gpu_ms_step:0 \
        --gt=p_wave_arrival_us:0 --gt=peak_stress_pa:0 --ge=crack_frac:0 --le=crack_frac:1 \
        --approx=l2_disp_error:0:1e-9 --approx=l2_stress_error:0:1e-9 || return 1
}

run_T1_F6_02() {
    e2e_probe_bin concrete || return $?
    local bin="$(e2e_bin_dir)/concrete"
    local ref="$E2E_LOG_DIR/${E2E_CUR_TID}_ref.out"
    local ref_e="$E2E_LOG_DIR/${E2E_CUR_TID}_ref.err"
    local cand="$E2E_LOG_DIR/${E2E_CUR_TID}_mla.out"
    local cand_e="$E2E_LOG_DIR/${E2E_CUR_TID}_mla.err"
    local rc=0
    e2e_run 60 "$ref" "$ref_e" "$bin" --solver=exact --grid=24 --bench=120 || rc=$?
    e2e_expect_ok "$rc" "concrete exact ref" "$ref_e" || return 1
    e2e_run 60 "$cand" "$cand_e" "$bin" --solver=mla_quant --grid=24 --bench=120 || rc=$?
    e2e_expect_ok "$rc" "concrete mla_quant" "$cand_e" || return 1
    e2e_assert_run "concrete mla_quant bounds" check --file="$cand" --finite-all --le=l2_disp_error:0.05 --le=l2_stress_error:0.08 || return 1
    e2e_assert_run "concrete mla_quant bond VRAM <= 0.50x" compare --ref="$ref" --cand="$cand" \
        --vram-key=bond_vram_bytes --max-vram-ratio=0.50 --within-rel=p_wave_arrival_us:0.10 || return 1
}

run_T1_F6_03() {
    e2e_probe_bin concrete || return $?
    local bin="$(e2e_bin_dir)/concrete"
    local ref="$E2E_LOG_DIR/${E2E_CUR_TID}_ref.out"
    local ref_e="$E2E_LOG_DIR/${E2E_CUR_TID}_ref.err"
    local cand="$E2E_LOG_DIR/${E2E_CUR_TID}_nsa.out"
    local cand_e="$E2E_LOG_DIR/${E2E_CUR_TID}_nsa.err"
    local rc=0
    e2e_run 60 "$ref" "$ref_e" "$bin" --solver=exact --grid=24 --bench=120 || rc=$?
    e2e_expect_ok "$rc" "concrete exact ref" "$ref_e" || return 1
    e2e_run 60 "$cand" "$cand_e" "$bin" --solver=engram_nsa --grid=24 --bench=120 || rc=$?
    e2e_expect_ok "$rc" "concrete engram_nsa" "$cand_e" || return 1
    e2e_assert_run "concrete engram_nsa fidelity" check --file="$cand" --finite-all --le=l2_disp_error:0.06 --le=l2_stress_error:0.10 || return 1
    if ! "$E2E_ASSERT" compare --ref="$ref" --cand="$cand" --order=gpu_ms_step:lt >/dev/null 2>&1; then
        e2e_assert_run "concrete engram_nsa reduced VRAM vs exact" compare --ref="$ref" --cand="$cand" --order=total_vram_bytes:lt || return 1
    fi
}

run_T1_F6_04() {
    e2e_probe_bin concrete || return $?
    local bin="$(e2e_bin_dir)/concrete"
    local s=""
    for s in mla_quant engram_nsa; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.err"
        local rc=0
        e2e_run 90 "$out" "$err" "$bin" --solver="$s" --grid=48 --bench=40 || rc=$?
        e2e_expect_ok "$rc" "concrete $s grid=48" "$err" || return 1
        e2e_assert_run "concrete $s 48^3 bounds" check --file="$out" --finite-all \
            --eq=grid_n:48 --le=total_vram_bytes:536870912 --gt=peak_stress_pa:0 --gt=gpu_ms_step:0 || return 1
    done
}

run_T1_F6_05() {
    e2e_probe_bin concrete_rve "" "--solver mla_quant engram_nsa" || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local ref="$E2E_LOG_DIR/${E2E_CUR_TID}_ref.out"
    local ref_e="$E2E_LOG_DIR/${E2E_CUR_TID}_ref.err"
    local rc=0
    e2e_run 60 "$ref" "$ref_e" "$bin" --level=1 --grid=2x2x2 --solver=exact --load=uniaxial_comp --bench=120 || rc=$?
    e2e_expect_ok "$rc" "concrete_rve L1 exact" "$ref_e" || return 1

    local s=""
    for s in mla_quant engram_nsa; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.err"
        rc=0
        e2e_run 60 "$out" "$err" "$bin" --level=1 --grid=2x2x2 --solver="$s" --load=uniaxial_comp --bench=120 || rc=$?
        e2e_expect_ok "$rc" "concrete_rve L1 $s" "$err" || return 1
        e2e_assert_run "concrete_rve $s fidelity" check --file="$out" --finite-all --le=l2_stress_error:0.08 --le=l2_disp_error:0.08 || return 1
        e2e_assert_run "concrete_rve $s vram <= 0.80x" compare --ref="$ref" --cand="$out" --vram-key=vram_bytes --max-vram-ratio=0.80 || return 1
    done
}

run_T1_F6_06() {
    e2e_probe_bin concrete || return $?
    local bin="$(e2e_bin_dir)/concrete"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 60 "$out" "$err" "$bin" --solver=mla_quant --load=crush --preset=contrast --substeps=8 --grid=24 --bench=120 || rc=$?
    e2e_expect_ok "$rc" "concrete crush contrast mla_quant" "$err" || return 1
    e2e_assert_run "concrete crush damage" check --file="$out" --finite-all --gt=crack_frac:0 --le=crack_frac:1 --gt=peak_stress_pa:0 || return 1
}

# --- F7: Empirical Benchmarks & Lab Notebook ---

run_T1_F7_01() {
    e2e_probe_bin bench_deepseek_physics || return $?
    local bin="$(e2e_bench_bin)"
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}.err"
    local rc=0
    e2e_run 120 "$out" "$err" "$bin" || rc=$?
    e2e_expect_ok "$rc" "bench_deepseek_physics" "$err" || return 1
    e2e_assert_run "bench_deepseek_physics output finite" check --file="$out" --finite-all || return 1
}

run_T1_F7_02() {
    local doc="$(e2e_doc_path)"
    if [[ ! -f "$doc" ]]; then
        e2e_missing "Lab Notebook missing: $doc"
        return 2
    fi
    e2e_assert_run "Lab Notebook DeepSeek terms" doc-audit --doc="$doc" \
        --require-term=MLA --require-term=Decoupled --require-term="Matrix Absorption" \
        --require-term=NSA --require-term=DSA --require-term="Lightning Indexer" \
        --require-term=quantiz --require-term=FP32 --require-term=Engram || return 1
}

run_T1_F7_03() {
    local doc="$(e2e_doc_path)"
    if [[ ! -f "$doc" ]]; then
        e2e_missing "Lab Notebook missing: $doc"
        return 2
    fi
    e2e_assert_run "Lab Notebook algorithms & multi-scale reasoning" doc-audit --doc="$doc" \
        --require-term="Level 0" --require-term="Level 1" --require-term="Level 2" \
        --require-term=granbox --require-term=concrete --require-term=RVE || return 1
}

run_T1_F7_04() {
    local doc="$(e2e_doc_path)"
    if [[ ! -f "$doc" ]]; then
        e2e_missing "Lab Notebook missing: $doc"
        return 2
    fi
    e2e_assert_run "Lab Notebook failed/rejected hypotheses" doc-audit --doc="$doc" \
        --require-term=Failed --require-term=Rejected --require-numeric-near=Failed || return 1
}

run_T1_F7_05() {
    local doc="$(e2e_doc_path)"
    if [[ ! -f "$doc" ]]; then
        e2e_missing "Lab Notebook missing: $doc"
        return 2
    fi
    e2e_assert_run "Lab Notebook benchmark tables" doc-audit --doc="$doc" \
        --min-tables=2 --min-table-rows=6 --require-term=VRAM --require-term=L2 || return 1
}

run_T1_F7_06() {
    local doc="$(e2e_doc_path)"
    if [[ ! -f "$doc" ]]; then
        e2e_missing "Lab Notebook missing: $doc"
        return 2
    fi
    e2e_assert_run "Lab Notebook no placeholders & Iris Xe telemetry" doc-audit --doc="$doc" \
        --forbid-ci=TODO --forbid-ci=TBD --forbid-ci=PLACEHOLDER \
        --require-term="Iris" --require-term="VkQueryPool" || return 1
}

# --- F8: C23, Vulkan 1.4, spirv-val, SyncVal/GPU-AV & make test Gates ---

run_T1_F8_01() {
    local troot="$(e2e_target_root)"
    local dirs=()
    local d=""
    for d in include src examples tests; do
        if [[ -d "$troot/$d" ]]; then
            dirs+=("$troot/$d")
        fi
    done
    if [[ "${#dirs[@]}" -eq 0 ]]; then
        e2e_missing "no source directories found under $troot"
        return 2
    fi
    local pat='std''bool\.h'
    local hits=""
    hits="$(grep -rnE "$pat" "${dirs[@]}" 2>/dev/null || true)"
    if [[ -n "$hits" ]]; then
        e2e_fail "forbidden C99 bool header found: $(printf '%s' "$hits" | head -n 1)"
        return 1
    fi
}

run_T1_F8_02() {
    local troot="$(e2e_target_root)"
    local ban='che''ri'
    local targets=()
    local p=""
    for p in README.md pointers.md TERRAIN_BACKEND_ARCHITECTURE.md doc docs include src examples tests; do
        if [[ -e "$troot/$p" ]]; then
            targets+=("--doc=$troot/$p")
        fi
    done
    if [[ "${#targets[@]}" -eq 0 ]]; then
        e2e_missing "no repo paths found under $troot"
        return 2
    fi
    e2e_assert_run "zero forbidden word across repo" doc-audit "${targets[@]}" \
        --exclude=test_platform_truth.c --exclude=baklan_besparmak.gmpack \
        --allow-missing --forbid-ci="$ban" || return 1
}

run_T1_F8_03() {
    local troot="$(e2e_target_root)"
    if [[ ! -f "$troot/Makefile" ]]; then
        e2e_missing "Makefile not found under $troot"
        return 2
    fi
    if ! grep -q "concrete_rve" "$troot/Makefile"; then
        e2e_missing "Makefile does not yet wire concrete_rve target (M1)"
        return 2
    fi
    local m=""
    for m in debug release; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${m}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${m}.err"
        local rc=0
        e2e_run_env 300 "$out" "$err" make -j4 -C "$troot" MODE="$m" all concrete_rve granbox concrete || rc=$?
        e2e_expect_ok "$rc" "make MODE=$m" "$err" || return 1
        if grep -qi "warning:" "$out" "$err"; then
            e2e_fail "compiler warning detected in MODE=$m build"
            return 1
        fi
    done
}

run_T1_F8_04() {
    local gen_root="$(e2e_gen_root)"
    local found_any=0
    local missing_dirs=""
    local d=""
    for d in gen_granbox gen_concrete gen_concrete_rve; do
        if [[ -d "$gen_root/$d" ]]; then
            found_any=1
            e2e_validate_spv_dir "$gen_root/$d" 0 || return $?
        else
            missing_dirs="${missing_dirs} $d"
        fi
    done
    if [[ "$found_any" -eq 0 || -n "$missing_dirs" ]]; then
        e2e_missing "SPIR-V module directory missing under $gen_root:${missing_dirs}"
        return 2
    fi
}

run_T1_F8_05() {
    local dbdir="$(e2e_debug_bin_dir)"
    local t=""
    for t in concrete_rve granbox concrete; do
        e2e_probe_bin "$t" "$dbdir" || return $?
    done
    for t in concrete_rve granbox concrete; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${t}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${t}.err"
        e2e_run_debug_vk_check "debug_${t}" "$out" "$err" "$dbdir/$t" --bench=10 || return 1
    done
}

run_T1_F8_06() {
    local troot="$(e2e_target_root)"
    if [[ ! -f "$troot/Makefile" ]]; then
        e2e_missing "Makefile not found under $troot"
        return 2
    fi
    if [[ -d "$troot/.git" ]]; then
        local staged=""
        staged="$(git -C "$troot" diff --cached --name-only 2>/dev/null || true)"
        if printf '%s\n' "$staged" | grep -q "baklan_besparmak.gmpack"; then
            e2e_fail "baklan_besparmak.gmpack is staged in git index"
            return 1
        fi
    fi
    local out="$E2E_LOG_DIR/${E2E_CUR_TID}_maketest.out"
    local err="$E2E_LOG_DIR/${E2E_CUR_TID}_maketest.err"
    local rc=0
    e2e_run_env 720 "$out" "$err" make -C "$troot" test || rc=$?
    e2e_expect_ok "$rc" "make test" "$err" || return 1
    if ! grep -q "test_platform_truth" "$out" "$err"; then
        e2e_fail "make test output did not include test_platform_truth"
        return 1
    fi
}
