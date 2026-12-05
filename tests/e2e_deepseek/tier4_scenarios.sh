#!/usr/bin/env bash
# Tier 4: Real-World Application Scenarios (7 opaque-box E2E tests: T4-01 .. T4-07)

tier4_register() {
    e2e_reg "T4-01" "4" "F3,F6" "Uniaxial concrete crushing & crack localization (concrete + concrete_rve)" "run_T4_01"
    e2e_reg "T4-02" "4" "F3,F4" "Triaxial sand-stone-binder ITZ debonding & force-chain transfer (L0 -> L1)" "run_T4_02"
    e2e_reg "T4-03" "4" "F5" "Scaled 4096-grain granbox packing, settlement & 40 Hz shake-table compaction" "run_T4_03"
    e2e_reg "T4-04" "4" "F4,F6" "Level 1 -> Level 2 macro concrete P-wave arrival & fracture propagation (48^3+)" "run_T4_04"
    e2e_reg "T4-05" "4" "F7" "Full reproducible benchmark & Lab Notebook consistency audit" "run_T4_05"
    e2e_reg "T4-06" "4" "F8" "Full SPIR-V 1.6/Vulkan 1.4, C23, symbol purity, gmpack & make test gate" "run_T4_06"
    e2e_reg "T4-07" "4" "F3,F4,F6" "Cross-scale concrete_rve Level 0 -> Level 1 -> Level 2 calibration pipeline" "run_T4_07"
}

run_T4_01() {
    e2e_probe_bin concrete "" "--target-kn" || return $?
    e2e_probe_bin concrete_rve || return $?
    local cbin="$(e2e_bin_dir)/concrete"
    local rbin="$(e2e_bin_dir)/concrete_rve"
    local tconc
    local trve
    tconc="$(e2e_mode_timeout 90 300)"
    trve="$(e2e_mode_timeout 60 150)"

    local p=""
    for p in std uhpc; do
        local extra_kn=()
        if [[ "$p" == "uhpc" ]]; then
            extra_kn=("--target-kn=4400")
        fi
        local ex="$E2E_LOG_DIR/${E2E_CUR_TID}_c_exact_${p}.out"
        local rc=0
        e2e_run "$tconc" "$ex" "${ex}.err" "$cbin" --solver=exact --load=crush --preset="$p" "${extra_kn[@]}" --grid=24 --bench=400 || rc=$?
        e2e_expect_ok "$rc" "concrete exact crush $p" "${ex}.err" || return 1
        e2e_assert_run "concrete exact $p crush bounds" check --file="$ex" --finite-all --gt=crack_frac:0.01 --gt=peak_stress_pa:0 || return 1

        local s=""
        for s in mla_quant engram_nsa; do
            local cand="$E2E_LOG_DIR/${E2E_CUR_TID}_c_${s}_${p}.out"
            rc=0
            e2e_run "$tconc" "$cand" "${cand}.err" "$cbin" --solver="$s" --load=crush --preset="$p" "${extra_kn[@]}" --grid=24 --bench=400 || rc=$?
            e2e_expect_ok "$rc" "concrete $s crush $p" "${cand}.err" || return 1
            e2e_assert_run "concrete $s $p crush bounds" check --file="$cand" --finite-all --gt=crack_frac:0.01 || return 1
            e2e_assert_run "concrete $s vs exact ($p)" compare --ref="$ex" --cand="$cand" \
                --within-rel=peak_stress_pa:0.12 --within-abs=crack_frac:0.10 || return 1
        done
    done

    e2e_assert_run "uhpc > std peak_stress" compare \
        --ref="$E2E_LOG_DIR/${E2E_CUR_TID}_c_exact_std.out" \
        --cand="$E2E_LOG_DIR/${E2E_CUR_TID}_c_exact_uhpc.out" \
        --order=peak_stress_pa:gt || return 1

    local rw="$E2E_LOG_DIR/${E2E_CUR_TID}_rve_weak.out"
    local rp="$E2E_LOG_DIR/${E2E_CUR_TID}_rve_pow.out"
    local rc=0
    e2e_run "$trve" "$rw" "${rw}.err" "$rbin" --level=0 --binder=weak --load=uniaxial_comp --bench=200 || rc=$?
    e2e_expect_ok "$rc" "concrete_rve weak" "${rw}.err" || return 1
    e2e_run "$trve" "$rp" "${rp}.err" "$rbin" --level=0 --binder=powerful --load=uniaxial_comp --bench=200 || rc=$?
    e2e_expect_ok "$rc" "concrete_rve powerful" "${rp}.err" || return 1
    e2e_assert_run "RVE binder powerful > weak" compare --ref="$rw" --cand="$rp" --order=peak_stress_pa:gt || return 1
}

run_T4_02() {
    e2e_probe_bin concrete_rve || return $?
    local rbin="$(e2e_bin_dir)/concrete_rve"

    local l0_uni="$E2E_LOG_DIR/${E2E_CUR_TID}_l0_uni.out"
    local l0_tri="$E2E_LOG_DIR/${E2E_CUR_TID}_l0_tri.out"
    local l0_weak="$E2E_LOG_DIR/${E2E_CUR_TID}_l0_weak_itz.out"
    local l1_ex="$E2E_LOG_DIR/${E2E_CUR_TID}_l1_exact.out"
    local l1_meta="$E2E_LOG_DIR/${E2E_CUR_TID}_l1_meta.out"
    local rc=0

    e2e_run 60 "$l0_uni" "${l0_uni}.err" "$rbin" --level=0 --binder=standard --adhesion-sand=strong --adhesion-stone=strong --load=uniaxial_comp --bench=200 || rc=$?
    e2e_expect_ok "$rc" "L0 uniaxial" "${l0_uni}.err" || return 1
    e2e_run 60 "$l0_tri" "${l0_tri}.err" "$rbin" --level=0 --binder=standard --adhesion-sand=strong --adhesion-stone=strong --load=triaxial --bench=200 || rc=$?
    e2e_expect_ok "$rc" "L0 triaxial" "${l0_tri}.err" || return 1
    e2e_assert_run "triaxial confinement increases peak_stress" compare --ref="$l0_uni" --cand="$l0_tri" --order=peak_stress_pa:gt || return 1

    e2e_run 60 "$l0_weak" "${l0_weak}.err" "$rbin" --level=0 --binder=powerful --adhesion-sand=weak --adhesion-stone=weak --load=uniaxial_comp --bench=200 || rc=$?
    e2e_expect_ok "$rc" "L0 weak ITZ" "${l0_weak}.err" || return 1
    e2e_assert_run "weak ITZ preferential debonding" check --file="$l0_weak" --finite-all \
        --require=binder_damage_frac --gt=itz_stone_debond_frac:0 \
        --key-gt=itz_stone_debond_frac:binder_damage_frac || return 1

    local t180
    t180="$(e2e_mode_timeout 60 180)"
    e2e_probe_bin concrete_rve "" "--solver meta" || return $?
    e2e_run "$t180" "$l1_ex" "${l1_ex}.err" "$rbin" --level=1 --grid=2x2x2 --solver=exact --load=triaxial --bench=150 || rc=$?
    e2e_expect_ok "$rc" "L1 triaxial exact" "${l1_ex}.err" || return 1
    e2e_run "$t180" "$l1_meta" "${l1_meta}.err" "$rbin" --level=1 --grid=2x2x2 --solver=meta --load=triaxial --bench=150 || rc=$?
    e2e_expect_ok "$rc" "L1 triaxial meta" "${l1_meta}.err" || return 1
    e2e_assert_run "L1 force-chain anisotropy > 0" check --file="$l1_ex" --finite-all --gt=force_chain_anisotropy:0 || return 1
    e2e_assert_run "L1 meta consistent within 12%" compare --ref="$l1_ex" --cand="$l1_meta" --within-rel=peak_stress_pa:0.12 || return 1
}

run_T4_03() {
    e2e_probe_bin granbox || return $?
    local gbin="$(e2e_bin_dir)/granbox"
    local t300
    t300="$(e2e_mode_timeout 120 300)"
    local s=""
    for s in dsa mla nsa; do
        local st="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}_static.out"
        local vb="$E2E_LOG_DIR/${E2E_CUR_TID}_${s}_vibe.out"
        local rc=0
        e2e_run "$t300" "$st" "${st}.err" "$gbin" --solver="$s" --bodies=4096 --drop=staged --bench=240 || rc=$?
        e2e_expect_ok "$rc" "granbox $s 4096 static" "${st}.err" || return 1
        e2e_assert_run "granbox $s 4096 static bounds" check --file="$st" --finite-all --eq=bodies:4096 --ge=energy:0 --gt=contact_count:0 || return 1
        e2e_assert_run "granbox $s 4096 static momentum" physics --file="$st" --momentum-res=momentum_residual --tol=0.05 || return 1

        e2e_run "$t300" "$vb" "${vb}.err" "$gbin" --solver="$s" --bodies=4096 --drop=staged --vibe --bench=240 || rc=$?
        e2e_expect_ok "$rc" "granbox $s 4096 vibe" "${vb}.err" || return 1
        e2e_assert_run "granbox $s 4096 vibe bounds" check --file="$vb" --finite-all --eq=bodies:4096 --gt=contact_count:0 || return 1
        e2e_assert_run "granbox $s 4096 vibe momentum" physics --file="$vb" --momentum-res=momentum_residual --tol=0.05 || return 1
    done
}

run_T4_04() {
    e2e_probe_bin concrete || return $?
    e2e_probe_bin concrete_rve "" "--solver meta" || return $?
    local cbin="$(e2e_bin_dir)/concrete"
    local rbin="$(e2e_bin_dir)/concrete_rve"

    local tconc
    local trve
    tconc="$(e2e_mode_timeout 120 300)"
    trve="$(e2e_mode_timeout 90 180)"
    local s=""
    for s in mla_quant engram_nsa; do
        local p_out="$E2E_LOG_DIR/${E2E_CUR_TID}_pulse_${s}.out"
        local c_out="$E2E_LOG_DIR/${E2E_CUR_TID}_crush_${s}.out"
        local rc=0
        e2e_run "$tconc" "$p_out" "${p_out}.err" "$cbin" --solver="$s" --grid=48 --load=pulse --bench=300 || rc=$?
        e2e_expect_ok "$rc" "concrete 48 pulse $s" "${p_out}.err" || return 1
        e2e_assert_run "concrete 48 pulse $s arrival" check --file="$p_out" --finite-all \
            --ge=p_wave_arrival_us:25 --le=p_wave_arrival_us:75 --le=total_vram_bytes:536870912 || return 1

        e2e_run "$tconc" "$c_out" "${c_out}.err" "$cbin" --solver="$s" --grid=48 --load=crush --bench=300 || rc=$?
        e2e_expect_ok "$rc" "concrete 48 crush $s" "${c_out}.err" || return 1
        e2e_assert_run "concrete 48 crush $s damage" check --file="$c_out" --finite-all --gt=crack_frac:0.005 || return 1
    done

    local r_l1="$E2E_LOG_DIR/${E2E_CUR_TID}_rve_l1.out"
    local r_l2="$E2E_LOG_DIR/${E2E_CUR_TID}_rve_l2.out"
    local rc=0
    e2e_run "$trve" "$r_l1" "${r_l1}.err" "$rbin" --level=1 --grid=2x2x2 --solver=exact --bench=60 || rc=$?
    e2e_expect_ok "$rc" "concrete_rve L1" "${r_l1}.err" || return 1
    e2e_run "$trve" "$r_l2" "${r_l2}.err" "$rbin" --level=2 --solver=meta --bench=60 || rc=$?
    e2e_expect_ok "$rc" "concrete_rve L2" "${r_l2}.err" || return 1
    e2e_assert_run "concrete_rve L2 finite" check --file="$r_l2" --finite-all --gt=peak_stress_pa:0 --gt=vram_bytes:0 || return 1
}

run_T4_05() {
    local doc="$(e2e_doc_path)"
    if [[ ! -f "$doc" ]]; then
        e2e_missing "Lab Notebook missing: $doc"
        return 2
    fi
    e2e_probe_bin bench_deepseek_physics || return $?
    local bbin="$(e2e_bench_bin)"

    e2e_assert_run "Lab Notebook substantive audit" doc-audit --doc="$doc" \
        --min-bytes=5120 --min-tables=2 --min-table-rows=6 \
        --require-term=MLA --require-term=NSA --require-term=DSA --require-term=Engram \
        --require-term=Failed --require-term=Rejected \
        --forbid-ci=TODO --forbid-ci=TBD --forbid-ci=PLACEHOLDER --reject-empty-cells || return 1

    local bout="$E2E_LOG_DIR/${E2E_CUR_TID}_bench.out"
    local berr="$E2E_LOG_DIR/${E2E_CUR_TID}_bench.err"
    local rc=0
    e2e_run 120 "$bout" "$berr" "$bbin" || rc=$?
    e2e_expect_ok "$rc" "bench_deepseek_physics" "$berr" || return 1
    e2e_assert_run "bench_deepseek_physics finite" check --file="$bout" --finite-all || return 1
}

run_T4_06() {
    local troot="$(e2e_target_root)"
    local gen_root="$(e2e_gen_root)"
    local d=""
    for d in gen_granbox gen_concrete gen_minimal gen_concrete_rve; do
        if [[ ! -d "$gen_root/$d" ]]; then
            e2e_missing "SPIR-V directory missing: $gen_root/$d"
            return 2
        fi
        e2e_validate_spv_dir "$gen_root/$d" 0 || return $?
    done
    for d in gen_aggregates gen_sand; do
        if [[ -d "$gen_root/$d" ]]; then
            shopt -s nullglob
            local opt_spvs=("$gen_root/$d"/*.spv)
            shopt -u nullglob
            if [[ "${#opt_spvs[@]}" -gt 0 ]]; then
                e2e_validate_spv_dir "$gen_root/$d" 0 || return $?
            fi
        fi
    done

    # Check zero C99 bool header and zero forbidden pointer tag across repo
    local pat='std''bool\.h'
    local ban='che''ri'
    local hits=""
    hits="$(grep -rnE "$pat" "$troot/include" "$troot/src" "$troot/examples" "$troot/tests" 2>/dev/null || true)"
    if [[ -n "$hits" ]]; then
        e2e_fail "forbidden C99 bool header found: $(printf '%s' "$hits" | head -n 1)"
        return 1
    fi
    e2e_assert_run "zero forbidden word repo-wide" doc-audit \
        --doc="$troot/README.md" --doc="$troot/pointers.md" --doc="$troot/TERRAIN_BACKEND_ARCHITECTURE.md" \
        --doc="$troot/doc" --doc="$troot/docs" --doc="$troot/include" --doc="$troot/src" \
        --doc="$troot/examples" --doc="$troot/tests" \
        --exclude=test_platform_truth.c --exclude=baklan_besparmak.gmpack \
        --allow-missing --forbid-ci="$ban" || return 1

    # Verify gmpack unstaged and run make test
    if [[ -d "$troot/.git" ]]; then
        local staged=""
        staged="$(git -C "$troot" diff --cached --name-only 2>/dev/null || true)"
        if printf '%s\n' "$staged" | grep -q "baklan_besparmak.gmpack"; then
            e2e_fail "baklan_besparmak.gmpack is staged"
            return 1
        fi
    fi
    local tout="$E2E_LOG_DIR/${E2E_CUR_TID}_maketest.out"
    local terr="$E2E_LOG_DIR/${E2E_CUR_TID}_maketest.err"
    local rc=0
    e2e_run_env 720 "$tout" "$terr" make -C "$troot" test || rc=$?
    e2e_expect_ok "$rc" "make test" "$terr" || return 1
}

run_T4_07() {
    e2e_probe_bin concrete_rve "" "--solver meta" || return $?
    local rbin="$(e2e_bin_dir)/concrete_rve"
    local engram="$E2E_LOG_DIR/${E2E_CUR_TID}_l0.engram"
    local o0="$E2E_LOG_DIR/${E2E_CUR_TID}_l0.out"
    local o1_ex="$E2E_LOG_DIR/${E2E_CUR_TID}_l1_exact.out"
    local o1_meta="$E2E_LOG_DIR/${E2E_CUR_TID}_l1_meta.out"
    local o2="$E2E_LOG_DIR/${E2E_CUR_TID}_l2_meta.out"
    local rc=0

    e2e_run 60 "$o0" "${o0}.err" "$rbin" --level=0 --binder=standard --load=uniaxial_comp --bench=150 --export-engram="$engram" || rc=$?
    e2e_expect_ok "$rc" "L0 export-engram" "${o0}.err" || return 1
    if [[ ! -s "$engram" ]]; then
        e2e_fail "exported Engram artifact empty or missing: $engram"
        return 1
    fi

    local t180
    t180="$(e2e_mode_timeout 90 180)"
    e2e_run "$t180" "$o1_ex" "${o1_ex}.err" "$rbin" --level=1 --grid=2x2x2 --solver=exact --load=uniaxial_comp --bench=120 || rc=$?
    e2e_expect_ok "$rc" "L1 exact" "${o1_ex}.err" || return 1
    e2e_run "$t180" "$o1_meta" "${o1_meta}.err" "$rbin" --level=1 --grid=2x2x2 --solver=meta --engram="$engram" --load=uniaxial_comp --bench=120 || rc=$?
    e2e_expect_ok "$rc" "L1 calibrated meta" "${o1_meta}.err" || return 1
    e2e_assert_run "L1 calibrated meta within 10%" compare --ref="$o1_ex" --cand="$o1_meta" --within-rel=peak_stress_pa:0.10 || return 1

    e2e_run "$t180" "$o2" "${o2}.err" "$rbin" --level=2 --solver=meta --engram="$engram" --load=uniaxial_comp --bench=120 || rc=$?
    e2e_expect_ok "$rc" "L2 calibrated meta" "${o2}.err" || return 1
    e2e_assert_run "L2 calibrated meta finite" check --file="$o2" --finite-all --gt=peak_stress_pa:0 || return 1
}
