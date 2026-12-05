#!/usr/bin/env bash
# Tier 3: Pairwise Cross-Feature Matrix (10 opaque-box E2E tests: T3-01 .. T3-10)

tier3_register() {
    e2e_reg "T3-01" "3" "F5,F7" "granbox solvers (dsa,mla,nsa) x accuracy & speedup vs exact (N=500,1000)" "run_T3_01"
    e2e_reg "T3-02" "3" "F5,F8" "granbox solvers x per-body VRAM budget (N=500 vs N=4096)" "run_T3_02"
    e2e_reg "T3-03" "3" "F6,F7" "concrete solvers (mla_quant,engram_nsa) x accuracy & speedup vs exact (grid=24, pulse)" "run_T3_03"
    e2e_reg "T3-04" "3" "F6,F8" "concrete grid scaling (24,32,48) x bond VRAM reduction" "run_T3_04"
    e2e_reg "T3-05" "3" "F3,F4,F6" "concrete_rve Level-1 (2x2x2) exact vs meta solver accuracy & speedup" "run_T3_05"
    e2e_reg "T3-06" "3" "F3" "concrete_rve Level-0 binder strength x ITZ adhesion monotonicity matrix" "run_T3_06"
    e2e_reg "T3-07" "3" "F3,F4" "concrete_rve Level-0 ITZ adhesion x load mode (uniaxial,triaxial,direct_shear)" "run_T3_07"
    e2e_reg "T3-08" "3" "F5,F6,F8" "Iris Xe TrueUMA scaling x memory ceiling (granbox 500->8192, concrete 24->64)" "run_T3_08"
    e2e_reg "T3-09" "3" "F5,F6,F8" "Hardware GPU timestamps (VkQueryPool) x workload scaling" "run_T3_09"
    e2e_reg "T3-10" "3" "F3,F4,F5,F6,F8" "Debug Core + SyncVal + GPU-AV zero-error invariant across all kernels" "run_T3_10"
}

run_T3_01() {
    e2e_probe_bin granbox || return $?
    local bin="$(e2e_bin_dir)/granbox"
    local n=""
    for n in 500 1000; do
        local ref="$E2E_LOG_DIR/${E2E_CUR_TID}_exact_${n}.out"
        local ref_e="$E2E_LOG_DIR/${E2E_CUR_TID}_exact_${n}.err"
        local tlim
        tlim="$(e2e_mode_timeout 60 150)"
        local rc=0
        e2e_run "$tlim" "$ref" "$ref_e" "$bin" --solver=exact --bodies="$n" --bench=120 --seed=1 || rc=$?
        e2e_expect_ok "$rc" "granbox exact N=$n" "$ref_e" || return 1
        e2e_assert_run "exact N=$n finite" check --file="$ref" --finite-all --gt=gpu_ns_step:0 || return 1

        local s=""
        for s in dsa mla nsa; do
            local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}_${n}.out"
            local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}_${n}.err"
            rc=0
            e2e_run "$tlim" "$out" "$err" "$bin" --solver="$s" --bodies="$n" --bench=120 --seed=1 || rc=$?
            e2e_expect_ok "$rc" "granbox $s N=$n" "$err" || return 1
            e2e_assert_run "$s N=$n metrics" check --file="$out" --finite-all \
                --le=l2_error:0.10 --gt=contact_count:0 --gt=gpu_ns_step:0 || return 1
            e2e_assert_run "$s N=$n momentum" physics --file="$out" --momentum-res=momentum_residual --tol=1e-2 || return 1
            if [[ "$E2E_MODE" == "release" ]]; then
                local min_sp="1.0"
                if [[ "$n" -eq 1000 ]]; then
                    min_sp="1.25"
                fi
                e2e_assert_run "$s N=$n release speedup >= $min_sp" compare --ref="$ref" --cand="$out" \
                    --speedup-key=gpu_ns_step --min-speedup="$min_sp" || return 1
            fi
        done
    done
}

run_T3_02() {
    e2e_probe_bin granbox || return $?
    local bin="$(e2e_bin_dir)/granbox"
    local s=""
    local n=""
    for s in exact dsa mla nsa; do
        for n in 500 4096; do
            local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}_${n}.out"
            local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}_${n}.err"
            local rc=0
            e2e_run "$(e2e_mode_timeout 90 180)" "$out" "$err" "$bin" --solver="$s" --bodies="$n" --bench=30 || rc=$?
            e2e_expect_ok "$rc" "granbox $s N=$n" "$err" || return 1
            e2e_assert_run "$s N=$n vram" check --file="$out" --finite-all --gt=vram_bytes:0 --gt=gpu_ns_step:0 || return 1
        done
    done
    # Verify mla total VRAM at 4096 < 0.85 * exact VRAM at 4096 and < 256 MiB across DeepSeek solvers
    local ex4k="$E2E_LOG_DIR/${E2E_CUR_TID}_exact_4096.out"
    local mla4k="$E2E_LOG_DIR/${E2E_CUR_TID}_mla_4096.out"
    e2e_assert_run "mla 4096 vram <= 0.85x exact" compare --ref="$ex4k" --cand="$mla4k" \
        --vram-key=vram_bytes --max-vram-ratio=0.85 || return 1
    for s in dsa mla nsa; do
        local c4k="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}_4096.out"
        e2e_assert_run "$s 4096 < 256 MiB" check --file="$c4k" --le=vram_bytes:268435456 || return 1
        if [[ "$E2E_MODE" == "release" ]]; then
            e2e_assert_run "$s 4096 >= 2.0x speedup" compare --ref="$ex4k" --cand="$c4k" \
                --speedup-key=gpu_ns_step --min-speedup=2.0 || return 1
        fi
    done
}

run_T3_03() {
    e2e_probe_bin concrete || return $?
    local bin="$(e2e_bin_dir)/concrete"
    local ref="$E2E_LOG_DIR/${E2E_CUR_TID}_exact.out"
    local ref_e="$E2E_LOG_DIR/${E2E_CUR_TID}_exact.err"
    local tlim
    tlim="$(e2e_mode_timeout 60 240)"
    local rc=0
    e2e_run "$tlim" "$ref" "$ref_e" "$bin" --solver=exact --grid=24 --load=pulse --bench=250 || rc=$?
    e2e_expect_ok "$rc" "concrete exact pulse" "$ref_e" || return 1
    e2e_assert_run "concrete exact pulse bounds" check --file="$ref" --finite-all \
        --ge=p_wave_arrival_us:20 --le=p_wave_arrival_us:80 --gt=gpu_ms_step:0 || return 1

    local s=""
    for s in mla_quant engram_nsa; do
        local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.out"
        local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}.err"
        rc=0
        e2e_run "$tlim" "$out" "$err" "$bin" --solver="$s" --grid=24 --load=pulse --bench=250 || rc=$?
        e2e_expect_ok "$rc" "concrete $s pulse" "$err" || return 1
        local max_d="0.08"
        if [[ "$s" == "engram_nsa" ]]; then
            max_d="0.12"
        fi
        e2e_assert_run "concrete $s pulse accuracy" check --file="$out" --finite-all \
            --le=l2_disp_error:"$max_d" --le=l2_stress_error:0.12 --gt=gpu_ms_step:0 || return 1
        e2e_assert_run "concrete $s p-wave within 10%" compare --ref="$ref" --cand="$out" --within-rel=p_wave_arrival_us:0.10 || return 1
        if [[ "$E2E_MODE" == "release" ]]; then
            e2e_assert_run "concrete $s release speedup >= 1.2x" compare --ref="$ref" --cand="$out" \
                --speedup-key=gpu_ms_step --min-speedup=1.2 || return 1
        fi
    done
}

run_T3_04() {
    e2e_probe_bin concrete || return $?
    local bin="$(e2e_bin_dir)/concrete"
    local tlim
    tlim="$(e2e_mode_timeout 90 300)"
    local g=""
    for g in 24 32 48; do
        local ref="$E2E_LOG_DIR/${E2E_CUR_TID}_exact_${g}.out"
        local ref_e="$E2E_LOG_DIR/${E2E_CUR_TID}_exact_${g}.err"
        local rc=0
        e2e_run "$tlim" "$ref" "$ref_e" "$bin" --solver=exact --grid="$g" --bench=60 || rc=$?
        e2e_expect_ok "$rc" "concrete exact grid=$g" "$ref_e" || return 1
        e2e_assert_run "exact grid=$g vram" check --file="$ref" --finite-all --gt=bond_vram_bytes:0 || return 1

        local mla="$E2E_LOG_DIR/${E2E_CUR_TID}_mla_${g}.out"
        local mla_e="$E2E_LOG_DIR/${E2E_CUR_TID}_mla_${g}.err"
        rc=0
        e2e_run "$tlim" "$mla" "$mla_e" "$bin" --solver=mla_quant --grid="$g" --bench=60 || rc=$?
        e2e_expect_ok "$rc" "concrete mla_quant grid=$g" "$mla_e" || return 1
        e2e_assert_run "mla_quant grid=$g bond VRAM <= 0.55x" compare --ref="$ref" --cand="$mla" \
            --vram-key=bond_vram_bytes --max-vram-ratio=0.55 || return 1

        local nsa="$E2E_LOG_DIR/${E2E_CUR_TID}_nsa_${g}.out"
        local nsa_e="$E2E_LOG_DIR/${E2E_CUR_TID}_nsa_${g}.err"
        rc=0
        e2e_run "$tlim" "$nsa" "$nsa_e" "$bin" --solver=engram_nsa --grid="$g" --bench=60 || rc=$?
        e2e_expect_ok "$rc" "concrete engram_nsa grid=$g" "$nsa_e" || return 1
        e2e_assert_run "engram_nsa grid=$g bond VRAM <= 0.65x" compare --ref="$ref" --cand="$nsa" \
            --vram-key=bond_vram_bytes --max-vram-ratio=0.65 || return 1

        if [[ "$g" -eq 48 ]]; then
            e2e_assert_run "mla_quant 48 total < 512 MiB" check --file="$mla" --le=total_vram_bytes:536870912 || return 1
            e2e_assert_run "engram_nsa 48 total < 512 MiB" check --file="$nsa" --le=total_vram_bytes:536870912 || return 1
        fi
    done
}

run_T3_05() {
    e2e_probe_bin concrete_rve "" "--solver meta" || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local ref="$E2E_LOG_DIR/${E2E_CUR_TID}_exact.out"
    local ref_e="$E2E_LOG_DIR/${E2E_CUR_TID}_exact.err"
    local cand="$E2E_LOG_DIR/${E2E_CUR_TID}_meta.out"
    local cand_e="$E2E_LOG_DIR/${E2E_CUR_TID}_meta.err"
    local tlim
    tlim="$(e2e_mode_timeout 60 180)"
    local rc=0
    e2e_run "$tlim" "$ref" "$ref_e" "$bin" --level=1 --grid=2x2x2 --solver=exact --load=uniaxial_comp --bench=120 || rc=$?
    e2e_expect_ok "$rc" "concrete_rve L1 exact" "$ref_e" || return 1
    e2e_run "$tlim" "$cand" "$cand_e" "$bin" --level=1 --grid=2x2x2 --solver=meta --load=uniaxial_comp --bench=120 || rc=$?
    e2e_expect_ok "$rc" "concrete_rve L1 meta" "$cand_e" || return 1
    e2e_assert_run "L1 meta fidelity" check --file="$cand" --finite-all \
        --le=l2_stress_error:0.12 --gt=vram_bytes:0 || return 1
    e2e_assert_run "L1 meta peak stress within 10% & VRAM reduced" compare --ref="$ref" --cand="$cand" \
        --within-rel=peak_stress_pa:0.10 --order=vram_bytes:lt || return 1
    if [[ "$E2E_MODE" == "release" ]]; then
        e2e_assert_run "L1 meta speedup" compare --ref="$ref" --cand="$cand" --order=gpu_ns_step:lt || return 1
    fi
}

run_T3_06() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local tlim
    tlim="$(e2e_mode_timeout 60 120)"
    local b=""
    local a=""
    for a in weak strong; do
        for b in weak standard powerful; do
            local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${b}_${a}.out"
            local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${b}_${a}.err"
            local rc=0
            e2e_run "$tlim" "$out" "$err" "$bin" --level=0 --binder="$b" --adhesion-sand="$a" --adhesion-stone="$a" --load=uniaxial_comp --seed=1 --bench=300 || rc=$?
            e2e_expect_ok "$rc" "L0 binder=$b adh=$a" "$err" || return 1
            e2e_assert_run "L0 $b/$a finite" check --file="$out" --finite-all --gt=peak_stress_pa:0 || return 1
        done
        e2e_assert_run "adh=$a: weak < standard" compare --ref="$E2E_LOG_DIR/${E2E_CUR_TID}_weak_${a}.out" \
            --cand="$E2E_LOG_DIR/${E2E_CUR_TID}_standard_${a}.out" --order=peak_stress_pa:gt || return 1
        e2e_assert_run "adh=$a: standard < powerful" compare --ref="$E2E_LOG_DIR/${E2E_CUR_TID}_standard_${a}.out" \
            --cand="$E2E_LOG_DIR/${E2E_CUR_TID}_powerful_${a}.out" --order=peak_stress_pa:gt || return 1
    done
    for b in weak standard powerful; do
        e2e_assert_run "binder=$b: strong adh > weak adh" compare --ref="$E2E_LOG_DIR/${E2E_CUR_TID}_${b}_weak.out" \
            --cand="$E2E_LOG_DIR/${E2E_CUR_TID}_${b}_strong.out" --order=peak_stress_pa:gt || return 1
    done
}

run_T3_07() {
    e2e_probe_bin concrete_rve || return $?
    local bin="$(e2e_bin_dir)/concrete_rve"
    local tlim
    tlim="$(e2e_mode_timeout 60 120)"
    local m=""
    local a=""
    for m in uniaxial_comp triaxial direct_shear; do
        for a in weak strong; do
            local out="$E2E_LOG_DIR/${E2E_CUR_TID}_${m}_${a}.out"
            local err="$E2E_LOG_DIR/${E2E_CUR_TID}_${m}_${a}.err"
            local rc=0
            e2e_run "$tlim" "$out" "$err" "$bin" --level=0 --binder=standard --adhesion-sand="$a" --adhesion-stone="$a" --load="$m" --seed=1 --bench=300 || rc=$?
            e2e_expect_ok "$rc" "L0 mode=$m adh=$a" "$err" || return 1
            e2e_assert_run "L0 $m/$a finite" check --file="$out" --finite-all --gt=peak_stress_pa:0 || return 1
        done
        e2e_assert_run "$m: strong > weak peak_stress" compare --ref="$E2E_LOG_DIR/${E2E_CUR_TID}_${m}_weak.out" \
            --cand="$E2E_LOG_DIR/${E2E_CUR_TID}_${m}_strong.out" --order=peak_stress_pa:gt || return 1
    done
    for a in weak strong; do
        e2e_assert_run "adh=$a: triaxial > uniaxial" compare --ref="$E2E_LOG_DIR/${E2E_CUR_TID}_uniaxial_comp_${a}.out" \
            --cand="$E2E_LOG_DIR/${E2E_CUR_TID}_triaxial_${a}.out" --order=peak_stress_pa:gt || return 1
    done
}

run_T3_08() {
    e2e_probe_bin granbox || return $?
    e2e_probe_bin concrete || return $?
    local gbin="$(e2e_bin_dir)/granbox"
    local cbin="$(e2e_bin_dir)/concrete"

    local g500="$E2E_LOG_DIR/${E2E_CUR_TID}_g500.out"
    local g500_e="$E2E_LOG_DIR/${E2E_CUR_TID}_g500.err"
    local g8k="$E2E_LOG_DIR/${E2E_CUR_TID}_g8192.out"
    local g8k_e="$E2E_LOG_DIR/${E2E_CUR_TID}_g8192.err"
    local tlim_sm
    local tlim_lg
    tlim_sm="$(e2e_mode_timeout 60 120)"
    tlim_lg="$(e2e_mode_timeout 120 240)"
    local rc=0
    e2e_run "$tlim_sm" "$g500" "$g500_e" "$gbin" --solver=nsa --bodies=500 --bench=20 || rc=$?
    e2e_expect_ok "$rc" "granbox nsa 500" "$g500_e" || return 1
    e2e_run "$tlim_lg" "$g8k" "$g8k_e" "$gbin" --solver=nsa --bodies=8192 --bench=20 || rc=$?
    e2e_expect_ok "$rc" "granbox nsa 8192" "$g8k_e" || return 1
    e2e_assert_run "granbox 500 VkQueryPool active" check --file="$g500" --finite-all --gt=gpu_ns_step:0 || return 1
    e2e_assert_run "granbox 8192 TrueUMA < 1.5 GiB" check --file="$g8k" --finite-all --le=vram_bytes:1610612736 --gt=gpu_ns_step:0 || return 1
    if [[ "$E2E_MODE" == "release" ]]; then
        e2e_assert_run "granbox step scaling 8192 > 500" compare --ref="$g500" --cand="$g8k" --order=gpu_ns_step:gt || return 1
    fi

    local c24="$E2E_LOG_DIR/${E2E_CUR_TID}_c24.out"
    local c24_e="$E2E_LOG_DIR/${E2E_CUR_TID}_c24.err"
    local c64="$E2E_LOG_DIR/${E2E_CUR_TID}_c64.out"
    local c64_e="$E2E_LOG_DIR/${E2E_CUR_TID}_c64.err"
    e2e_run "$tlim_sm" "$c24" "$c24_e" "$cbin" --solver=engram_nsa --grid=24 --bench=20 || rc=$?
    e2e_expect_ok "$rc" "concrete engram_nsa 24" "$c24_e" || return 1
    e2e_run "$tlim_lg" "$c64" "$c64_e" "$cbin" --solver=engram_nsa --grid=64 --bench=20 || rc=$?
    e2e_expect_ok "$rc" "concrete engram_nsa 64" "$c64_e" || return 1
    e2e_assert_run "concrete 24 VkQueryPool active" check --file="$c24" --finite-all --gt=gpu_ms_step:0 || return 1
    e2e_assert_run "concrete 64 TrueUMA < 1.5 GiB" check --file="$c64" --finite-all --le=total_vram_bytes:1610612736 --gt=gpu_ms_step:0 || return 1
    if [[ "$E2E_MODE" == "release" ]]; then
        e2e_assert_run "concrete step scaling 64 > 24" compare --ref="$c24" --cand="$c64" --order=gpu_ms_step:gt || return 1
    fi
}

run_T3_09() {
    e2e_probe_bin granbox || return $?
    e2e_probe_bin concrete || return $?
    e2e_probe_bin concrete_rve || return $?
    local gbin="$(e2e_bin_dir)/granbox"
    local cbin="$(e2e_bin_dir)/concrete"
    local rbin="$(e2e_bin_dir)/concrete_rve"

    local g1="$E2E_LOG_DIR/${E2E_CUR_TID}_g500.out"
    local g2="$E2E_LOG_DIR/${E2E_CUR_TID}_g2048.out"
    local c1="$E2E_LOG_DIR/${E2E_CUR_TID}_c24.out"
    local c2="$E2E_LOG_DIR/${E2E_CUR_TID}_c48.out"
    local r1="$E2E_LOG_DIR/${E2E_CUR_TID}_rve.out"
    local t45
    local t60
    local t90
    t45="$(e2e_mode_timeout 45 120)"
    t60="$(e2e_mode_timeout 60 150)"
    t90="$(e2e_mode_timeout 90 240)"
    local rc=0

    e2e_run "$t45" "$g1" "${g1}.err" "$gbin" --solver=dsa --bodies=500 --bench=30 || rc=$?
    e2e_expect_ok "$rc" "granbox 500 timer" "${g1}.err" || return 1
    e2e_run "$t60" "$g2" "${g2}.err" "$gbin" --solver=dsa --bodies=2048 --bench=30 || rc=$?
    e2e_expect_ok "$rc" "granbox 2048 timer" "${g2}.err" || return 1
    e2e_assert_run "granbox 500 gpu_ns_step > 0" check --file="$g1" --finite-all --gt=gpu_ns_step:0 || return 1
    e2e_assert_run "granbox 2048 gpu_ns_step > 0" check --file="$g2" --finite-all --gt=gpu_ns_step:0 || return 1
    if [[ "$E2E_MODE" == "release" ]]; then
        e2e_assert_run "granbox gpu_ns_step scaling" compare --ref="$g1" --cand="$g2" --order=gpu_ns_step:gt || return 1
    fi

    e2e_run "$t45" "$c1" "${c1}.err" "$cbin" --solver=mla_quant --grid=24 --bench=30 || rc=$?
    e2e_expect_ok "$rc" "concrete 24 timer" "${c1}.err" || return 1
    e2e_run "$t90" "$c2" "${c2}.err" "$cbin" --solver=mla_quant --grid=48 --bench=30 || rc=$?
    e2e_expect_ok "$rc" "concrete 48 timer" "${c2}.err" || return 1
    e2e_assert_run "concrete 24 gpu_ms_step > 0" check --file="$c1" --finite-all --gt=gpu_ms_step:0 || return 1
    e2e_assert_run "concrete 48 gpu_ms_step > 0" check --file="$c2" --finite-all --gt=gpu_ms_step:0 || return 1
    if [[ "$E2E_MODE" == "release" ]]; then
        e2e_assert_run "concrete gpu_ms_step scaling" compare --ref="$c1" --cand="$c2" --order=gpu_ms_step:gt || return 1
    fi

    e2e_run "$t60" "$r1" "${r1}.err" "$rbin" --level=1 --grid=2x2x2 --bench=30 || rc=$?
    e2e_expect_ok "$rc" "concrete_rve timer" "${r1}.err" || return 1
    e2e_assert_run "concrete_rve positive gpu_ns_step" check --file="$r1" --finite-all --gt=gpu_ns_step:0 || return 1
}

run_T3_10() {
    local dbdir="$(e2e_debug_bin_dir)"
    e2e_probe_bin concrete_rve "$dbdir" "--solver meta" || return $?
    local t=""
    for t in granbox concrete; do
        e2e_probe_bin "$t" "$dbdir" || return $?
    done

    e2e_run_debug_vk_check "rve_L0_exact" "$E2E_LOG_DIR/${E2E_CUR_TID}_r0.out" "$E2E_LOG_DIR/${E2E_CUR_TID}_r0.err" \
        "$dbdir/concrete_rve" --level=0 --bench=15 || return 1
    e2e_run_debug_vk_check "rve_L1_meta" "$E2E_LOG_DIR/${E2E_CUR_TID}_r1m.out" "$E2E_LOG_DIR/${E2E_CUR_TID}_r1m.err" \
        "$dbdir/concrete_rve" --level=1 --grid=2x2x2 --solver=meta --bench=15 || return 1

    local s=""
    for s in exact dsa mla nsa; do
        e2e_run_debug_vk_check "granbox_${s}" "$E2E_LOG_DIR/${E2E_CUR_TID}_g_${s}.out" "$E2E_LOG_DIR/${E2E_CUR_TID}_g_${s}.err" \
            "$dbdir/granbox" --solver="$s" --bodies=500 --bench=15 || return 1
    done
    for s in exact mla_quant engram_nsa; do
        e2e_run_debug_vk_check "concrete_${s}" "$E2E_LOG_DIR/${E2E_CUR_TID}_c_${s}.out" "$E2E_LOG_DIR/${E2E_CUR_TID}_c_${s}.err" \
            "$dbdir/concrete" --solver="$s" --grid=24 --bench=15 || return 1
    done
}
