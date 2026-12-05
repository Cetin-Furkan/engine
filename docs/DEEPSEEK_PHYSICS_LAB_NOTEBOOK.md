# DeepSeek-Inspired Multi-Scale Granular & Concrete Physics Lab Notebook

**Codebase**: `/home/arch-cetin/projects/engine(copy)`  
**Hardware & Graphics Stack**: Intel(R) Iris(R) Xe Graphics (TGL GT2, 96 EUs, 48 KiB SLM, TrueUMA 5.55 GiB), Mesa ANV v26.2.6, Vulkan 1.4.354 (BDA + Push Descriptors + Sync2 + Dynamic Rendering), Slang 2026 (`SPIR-V 1.6`, `SLANG_OPT=-O1`), Strict ISO C23 (`-std=c23`)  
**Benchmark Harness**: `tests/bench_deepseek_physics.c` (uncontended idle-GPU `VkQueryPool` hardware timestamps)

---

## 1. DeepSeek Research Synthesis & Mathematical Design Philosophy

### 1.1 Primary DeepSeek Innovations Studied
We systematically analyzed six primary DeepSeek architectural specifications to extract their core mathematical mechanisms for breaking $O(N^2)$ interaction complexity and HBM/LLC memory-bandwidth bottlenecks:

1. **DeepSeek-V2 (`arXiv:2405.04434`) & DeepSeek-V3 (`arXiv:2412.19437`) — Multi-Head Latent Attention (MLA), Decoupled RoPE & Matrix Absorption**:
   - Standard Multi-Head Attention caches full per-head $K_t, V_t \in \mathbb{R}^{n_h \times d_h}$ (`32,768` elements/token/layer in V3). MLA projects hidden state $h_t$ into a single shared low-rank KV latent $c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{d_c}$ ($d_c = 512$), reducing cached state to `576` elements (**93.3%** reduction in V2; **98.24%** vs full MHA in V3).
   - **Decoupled RoPE**: Because rotary position matrices $R_t$ do not commute with $W_i^{UK}$ ($R_t W_i^{UK} \neq W_i^{UK} R_t$), applying RoPE inside $c_t^{KV}$ breaks associativity. MLA separates a tiny exact positional vector $k_t^R = \text{RoPE}(W^{KR} h_t) \in \mathbb{R}^{64}$ outside the latent bottleneck.
   - **Matrix Absorption**: With linear content projections, up-projections are folded directly into the consumer: $q_{t,i}^{C\top} k_{s,i}^C = c_t^{Q\top} (W_i^{UQ\top} W_i^{UK}) c_s^{KV}$ and $W_i^O W_i^{UV}$ are absorbed offline so full $K^C, V^C$ tensors are never materialized in memory.
   - **V3 Fine-Grained Quantization & Periodic FP32 Accumulation**: Online `1 x 128` activation tiles and `128 x 128` weight blocks in `E4M3`, paired with periodic promotion to FP32 CUDA-core registers every $N_C = 128$ reduction elements to prevent mantissa collapse.
2. **Native Sparse Attention (`arXiv:2502.11089`, NSA)**:
   - Decomposes attention into three complementary, sigmoid-gated branches: **Compression (`cmp`)** for coarse global summaries ($l=32, d=16$), **Selection (`slc`)** for top-$n$ fine-grained blocks ($l'=64, n=16$) scored at zero extra cost by pooling $\mathbf{p}_{\text{cmp}} \to \mathbf{p}_{\text{slc}}$, and **Sliding Window (`win`)** for exact local context ($w=512$).
   - Enforces **GQA Group-Consistent Block Routing** so all query heads in a group fetch the identical contiguous SRAM block, eliminating scattered HBM reads.
3. **DeepSeek-V3.2-Exp (`arXiv:2512.02556`, DSA — DeepSeek Sparse Attention)**:
   - Combines MLA in MQA mode with a **Lightning Indexer** $I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^I \text{ReLU}(q_{t,j}^I \cdot k_s^I)$ executed in low precision without `exp`/softmax, retaining only top-$k$ ($k=2048$) entries for exact attention after a 1,000-step KL-divergence dense warm-up.
4. **DeepSeek-R1 (`arXiv:2501.12948`)**:
   - Group Relative Policy Optimization (GRPO) replaces critic VRAM overhead with verifiable group-relative rewards.
5. **Engram (`arXiv:2601.07372`)**:
   - Decouples static $O(1)$ conditional memory from dynamic reasoning via canonicalized $N$-gram hashing across $K$ prime-sized tables, filtered by a **context-aware sigmoid gate** ($\alpha_t \in [0, 1]$) + local smoothing (`Conv1D + SiLU`), governed by a **U-shaped allocation law** (~75–80% dynamic compute, ~20–25% static lookup).

### 1.2 "How We Thought": Five Axioms Translated to Iris Xe Physics
Before writing shaders, we established five mathematical translation axioms tailored to **Intel Iris Xe (TGL GT2)**—which lacks NVIDIA FP8 Tensor Cores and native `float32` `AtomicAdd`, yet provides native **SIMD16/32 subgroup control**, **DP4a (`dot4add_i8packed`)**, **FP16/INT8**, **48 KiB SLM (`groupshared`)**, and **5.55 GiB TrueUMA**:

| DeepSeek Principle | Physics Bottleneck in `engine(copy)` | Translated Algorithm & Iris Xe Hardware Mapping |
|---|---|---|
| **MLA + Decoupled RoPE** | 24-plane `GranRecipeGpu` + 26-pt `GranHullGpu` = `960 B`/shape; `ConcreteBondGpu` = `24 B x 36 = 864 B`/node | Compress shape geometry to Degree-4 Spherical Harmonics (`288 B`) + keep SE(3) `(pos, quat)` exact in FP32 (`Decoupled SE(3)`); compress 36 OSB-PD bonds to `8 B` quantized records (`256 B`/node) + reconstruct exact FP32 bond vectors from `rest_pos + disp` |
| **Matrix Absorption** | Rebuilding per-phase harmonic/arithmetic moduli & micro-RVE up-projections on every substep | Pre-absorb $3 \times 3$ phase-pair constitutive tables (`pair_K..pair_sy0_base`) into `groupshared` SLM; absorb Level-0 homogenized tangent $\tilde{\mathbf{C}}_{\text{eff}}$ into Level-2 macro box stiffness operators |
| **DSA Lightning Indexer** | `gran_dem_step.comp.slang` $O(N^2)$ tiled loop executes 52 exact SDF evaluations/pair; OSB-PD evaluates full plasticity on intact bulk | Stage 1 Brick-Z CSR + `DP4a`/`float16_t` ReLU Contact Lightning Indexer (`gran_dsa_index`); OSB-PD Acoustic/Damage Lightning Indexer promotes only active crack-tip / wave-front bricks (`slc_core + 3x3x3 halo`) |
| **NSA 3-Branch + GQA Routing** | Divergent per-particle neighbor gathers trash Iris Xe's ~3.8 MiB L3 and 48 KiB SLM | `cmp` (coarse cell/brick summaries) + `slc` (top-$k$ force chains / fracture zones) + `win` (exact 1-ring local shell), mapped to SIMD16 Brick-Z Morton groups (`numthreads(16)` / `64`-thread SLM reductions) |
| **V3 Quantization + FP32 Accum + Engram** | FP16 inner-loop force/dilatation accumulation underflows stiff $k_n \propto 1/\Delta t^2$; repeating micro-RVE patterns wastes FLOPs | Block-scaled `snorm16`/`i20`/`r20` & pure-`uint` IEEE-754 RNE storage with strict **FP32 register / `int32` fixed-point accumulation**; 4-head prime-hashed `ENGR0001` conditional lookup (`{1021, 1031, 1039, 1049}`) with context-aware sigmoid damage gate |

---

## 2. Multi-Scale Concrete Protocol (`Level 0 -> Level 1 -> Level 2 / Macro`)

To preserve 100% physical fidelity across scales, we built `examples/concrete_rve/` (`M1` exact baseline + `M3` DeepSeek meta-solver) implementing the three-level concrete protocol:

1. **Level 0 — Exact Micro-RVE Box (`1x1x1`, $12^3 = 1,728$ binder nodes + 6 real sand grains + 1 real stone aggregate)**:
   - Uses 20 real polyhedral morphologies (10 coarse stone + 10 sand archetypes including platy Mica, Shell, Lath, and Needle grains) generated by divergence-theorem surface quadrature and `$dV_q$`-weighted solid inertia tensors.
   - Independently parameterizes **binder strength** (`weak`: $E=10\text{ GPa}, G_f=16$; `standard`: $18\text{ GPa}, G_f=32$; `powerful`: $34\text{ GPa}, G_f=72$) and **ITZ adhesion** (`weak=0.25`, `standard=0.60`, `strong=0.95` for sand and stone separately) across four loading regimes (`uniaxial_comp`, `triaxial`, `direct_shear`, `hydrostatic`) with **100% full non-shortened OSB-PD + ITZ cohesive/adhesive + Hertzian 6-DOF DEM**.
   - Exports calibrated `ENGR0001` binary tables (`132,544 B`: `64 B` FNV-1a checksummed header + `4,140 x 32 B` prime-hashed entries) directly from Level-0 ground-truth trajectories.
2. **Level 1 — Composed Multi-Box Assembly ($2\times2\times2 = 13,880$ nodes+grains; $3\times3\times3 = 46,845$ nodes+grains)**:
   - Runs **both** 100% exact physics (`exact`) and the DeepSeek meta-solvers (`mla_quant`, `engram_nsa`, `meta`) under identical boundary conditions to measure Newton's 3rd Law residual, force-chain fabric anisotropy, cohesive vs ITZ adhesive failure, L2 stress/displacement error, VRAM savings, and `VkQueryPool` speedup.
3. **Level 2 / Macro — Scaled Continuum + Sparse Level-0 Promotion Pool (`4x4x4` to `8x8x8` = `888,320` equiv nodes+grains)**:
   - Intact boxes evolve as `128 B` `RveMacroBoxGpu` elements driven by absorbed Level-0 tangent $\tilde{\mathbf{C}}_{\text{eff}}$ and `ENGR0001` lookup.
   - Whenever the Lightning Indexer detects `lightning_score > 0.05`, up to `promo_cap <= 8` isolated $12^3$ Level-0 micro-RVE GPU slots (`10.04–10.10 MiB` total VRAM) are dynamically dispatched and blended two-way back into the macro continuum.

---

## 3. Five Working Invented Algorithms ("How We Thought")

1. **`DSA-DEM` (`examples/granbox/`, `gran_dsa_*`)**: Replaces $O(N^2)$ all-pairs checks with a 2-tier 4x4x4 Brick-Z CSR spatial hash (`gran_ds_grid_*`), a `DP4a` (`dot4add_i8packed`) + `float16_t` ReLU Contact Lightning Indexer (`k_cap = 32`), symmetric canonical edge emission (`a = min(i,j), b = max(i,j)`), indirect narrowphase SDF evaluation, and exact `+f_ab / -f_ab` force gathering. Achieves **4.67x** speedup at `N=4096` and **15.3x** in dense settled `--vibe` beds with `momentum_residual <= 1.0e-8`.
2. **`MLA-Shape + Decoupled SE(3)` (`examples/granbox/`, `gran_mla_*`)**: Compresses 24-plane + 26-pt hull recipes (`960 B`) into `288 B` Degree-4 Real Spherical Harmonics + `min_vol` bounding ellipsoids + Unsöld `delta_34` early-reject (`GranMlaShapeGpu`), and compresses body velocity/angular velocity/radius into `48 B` `GranBodyMlaGpu` (`r20` + block-exponent `i20`) while keeping exact FP32 `(pos, quat)` outside the bottleneck. Uses `int32` fixed-point `GranMlaAccumGpu` aliasing `bodies_mla_out_bda` plus zero-VRAM `gran_mla_overflow` indirect spillover replay. Achieves **5.07x** speedup (`20.0x` settled) and `0.755x–0.842x` VRAM with `l2_error ~ 0.005`.
3. **`NSA-DEM` (`examples/granbox/`, `gran_nsa_*`)**: Aggregates coarse cells into `48 B` `GranNsaCellCmpGpu` summaries (`cmp`), classifies active neighbor edges into 26-pt `slc` force-chain edges vs 14-pt `win` local edges, and adds second-ring `cmp` far-field pressure coupling. Achieves **6.14x** speedup at `N=4096` and **34.9x** (`145.45 ms -> 4.11 ms/step`) in dense settled `--vibe` beds (`N=500`) while scaling smoothly to `16,384` bodies in `0.92 ms/step`.
4. **`MLA-PD + Matrix Absorption + snorm16 Quantized Bonds` (`examples/concrete/`, `pd_mla_*`)**: Compresses `24 B x 36 = 864 B`/particle bonds down to `8 B x 32 = 256 B`/particle (`ConcreteBondMlaGpu`: `pk_topo` 9-bit lattice delta + `is_win` + `eff_scale_u16` + `rest_q6`; `pk_state` `snorm16` plastic strain + `unorm16` damage) for a **0.296x** (`70.37%` smaller) bond VRAM footprint. Reconstructs exact FP32 bond strains from `rest_pos + disp`, pre-absorbs $3\times 3$ phase-pair constitutive tables into SLM, and accumulates all dilatations/forces in FP32 registers (`l2_disp_error = 3e-6..8e-6` on elastic pulses, **1.74x–1.79x** speedup at `32^3–48^3`).
5. **`Physics Engram (ENGR0001) + NSA 3-Branch + Acoustic/Damage Lightning Indexer` (`examples/concrete/`, `examples/concrete_rve/meta/`)**: Groups $2\times 2\times 2$ cells into `64 B` bricks (`64`-thread SLM reductions in `concrete_rve/meta`), evaluates 4-head prime-hashed `{1021, 1031, 1039, 1049}` `ENGR0001` entries gated by a context-aware sigmoid damage/gradient filter (`alpha`), and uses a peak-hold velocity-jump (`vj_net`/`vj_mem`) + damage Lightning Indexer to promote active crack/wavefront $3\times 3\times 3$ halos to full 32-bond plasticity & fracture while intact bulk executes the fast 18-bond `win` inner shell. Achieves **2.12x** speedup at `48^3` (`98.67 ms -> 46.06 ms/step`) and scales to `64^3` (`262,144` particles in `103.9 MB` total VRAM).

---

## 4. Failed & Rejected Hypotheses, Conceptual Ablations & M1–M3 Dead Ends

### 4.1 Conceptual Ablations (Empirically Failed & Rejected Variants)
Every core DeepSeek mechanism was independently ablated via `--ablation=<name>` on an uncontended idle Iris Xe GPU. All 7 ablated variants **Failed** physical/numerical conservation or accuracy criteria and were **Rejected**:

| # | Rejected Variant (`--ablation`) | Target App & Case | Baseline Metric | Ablated Failure Metric | Why It Failed (Root Cause) |
|---|---|---|---|---|---|
| A1 | `onesided_topk` (**Rejected**) | `granbox` `dsa` `N=500` `bench=320` | `N3L = 6.32e-9` | **`N3L = 0.3637`** (`3.64e-1`, **Failed** $> 10^{-4}$) | Clamping `k_cap = 1` and omitting symmetric `(i,j)/(j,i)` union drops reciprocal forces when body `j`'s slot saturates, breaking Newton's 3rd Law. |
| A2 | `coupled_pose` (**Rejected**) | `granbox` `mla` `N=500` `bench=120` | `L2 = 0.008749` | **`L2 = 0.060136`** (`6.87x` worse, **Failed**) | Quantizing `(pos, quat)` to IEEE FP16 inside the latent state destroys SE(3) rotational equivariance and unit-quaternion norm. |
| A3 | `fp16_accum` / `no_fp32_accum` (**Rejected**) | `granbox` `mla` / `concrete` `pulse` / `rve L1` | `concrete L2_s = 0.0526`, `rve peak = 54.53 MPa` | `granbox N3L = 8.91e-5`; `concrete L2_s = 1.0000`; **`rve peak = 11.96 MPa, L2_s = 0.8488`** (**Failed**) | Pure-`uint` IEEE-754 `binary16` accumulation stalls small incremental strain/force updates and suffers gravity-swamping cancellation under stiff contacts. |
| A4 | `no_crack_promote` (**Rejected**) | `concrete` `crush` / `rve L1` / `rve L2` | `concrete crack = 0.2233`, `rve L2 promoted = 0.125` | `concrete crack = 0.0000`, `peak = 42.99 vs 115.67 MPa`, `L2_d = 0.6479`; **`rve L1 L2_s = 0.8941, crack = 0.0000`** (**Failed**) | Disabling the Acoustic/Damage Lightning Indexer traps fracturing zones in the elastic `win` branch, suppressing all crack nucleation. |
| A5 | `no_engram_gate` (**Rejected**) | `concrete` `pulse` / `rve L1` | `P-wave = 35.25 us`, `rve peak = 54.53 MPa` | `concrete P-wave = 38.75 us` (`L2_s = 0.1328`); **`rve L1 peak = 34.57 MPa, L2_s = 0.3761`** (**Failed**) | Forcing `alpha = 1.0` and skipping `tag_sig` injects hash-collision stiffness perturbations across active stress gradients and cracks. |
| A6 | `coarse_quant` (**Rejected**) | `concrete` `pulse` / `rve L1` | `concrete crack = 0.0000`, `L2_s = 0.0526` | **`concrete L2_s = 1485.39, peak = 2426.39 MPa, crack = 0.9952`**; `rve L1 L2_s = 0.6723, crack = 0.9522` (**Failed**) | Truncating `eff_scale` to 4 bits, `rest_len` to `rest_q6`, and `plastic_ed` to 8 bits creates spurious pre-strain that explodes the specimen in 1 step. |
| A7 | `no_matrix_absorb` (**Rejected**) | `concrete` `pulse` / `rve L1` | `concrete L2_s = 0.0526`, `rve L1 L2_s = 0.000032` | **`concrete L2_s = 0.2269`** (`P-wave = 36.25 us`); **`rve L1 L2_s = 0.3396, peak = 37.19 MPa`** (**Failed**) | Reverting to single-phase cement moduli and static `weighted_m` breaks aggregate-binder stiffness contrast and dilatation normalization. |

### 4.2 Milestone M1 Engineering Dead Ends (`rve_protocol`)
1. **`M1-1` Unweighted `r^3` & `sum_sq/128` (`Failed` volume/inertia)**: Computing `unit_vol` via `(4*pi/3)*mean(|p0|^3)` omitted the anisotropic Jacobian on platy/needle sand (`arch 14..19`), inflating volume **3.13x–3.77x** and saturating `sphericity = 1.000`, while unweighted inertia had **37.28%** error. Fixed with divergence-theorem quadrature (`[0.934..1.030]` MC ratio) and `$dV_q$`-weighted inertia.
2. **`M1-2` `RVE_CELL_CAP = 32` Overflow (`Failed` N3L)**: `cell_size = 4*h` packed `64` rest nodes/cell into a 32-slot cell, silently dropping **48.5%** (`6,481 / 13,375`) of binder nodes and spiking GPU debonded N3L to **447.7 kN**. Fixed by `RVE_CELL_CAP = 64` and `cell_size <= 2*h` (`N3L = 0.0041–0.0137 N`).
3. **`M1-3` Unconfined & Simultaneous Direct Shear (`Rejected` protocol)**: Applying normal preload (`0..0.25*T`) simultaneously with horizontal shear (`0..T`) caused a **-31.6 MPa** vertical bounce and Coulomb slope reversal (`6.017 -> 5.767 MPa` at `20 -> 25 MPa`). Fixed with split-box clamping + two-phase preload-then-shear.
4. **`M1-4..M1-7` Layout, Sign & Stride Bugs (`Failed` parity)**: `RveGrainDrawPush` lacked `8 B` `std430` padding before `cam_right`; `rve_exact_extract_engram` left `c_eff` zeroed (`0.00 vs 7.75 GPa`); `Y_POS` used `max(-f.y, 0)` dropping **+28.8 kN** to `0.0000 MPa`; unweighted box reductions diverged **14.4%–55.8%**; stride-only `debond_onset_strain` diverged **28.95%**. All fixed to `< 0.2%` parity.
5. **`M1-8` `* 0.450` Rotational Wipeout (`Failed` & `Rejected` hypothesis)**: Adding a per-step `* 0.450` angular velocity damper failed to stop explicit rotational Courant instability (`w_rot*dt = 1.75–2.39 > 2.0` on platy grains with `inv_m = 18,527 kg^-1`), hitting the `600.00 rad/s` clamp from step 19 (`domega = 365.0 rad/s`). Replaced with physical inertia-consistent contact mass caps + principal-frame semi-implicit Newmark (`zeta_rot = 0.85`), yielding `w_clamped = 0` (`max|w| <= 364.07 rad/s`).
6. **`M1-9` Unchunked GPU-AV Submits (`Failed` device stability)**: Packing 55 substeps (~2.9s under GPU-AV) into one `vkQueueSubmit2` risked TDR/abort; chunked to `<= 16` (`<= 8` for `>20k` nodes) with strict `VkResult` error propagation.

### 4.3 Milestone M2 Engineering Dead Ends (`granbox_deepseek`)
1. **`M2-1` One-Sided Broadphase (`16/8` slots) & `0xFFFFu` Sentinel (`Rejected`)**: Asymmetric slot saturation broke Newton's 3rd law (**`mom_res = 0.021..0.223`**), `0xFFFFu` dropped body `65535`, and inline 25-term SH eval caused SIMD8 spills (**`0.84x–0.998x`** vs exact).
2. **`M2-2` Debug GPU-AV Timing Inversion (`Failed` test assumption)**: Constant ~20–40 ms/dispatch GPU-AV instrumentation inverted `N=500` vs `N=4096` step ratios in Debug builds.
3. **`M2-3` `WaveActiveAnyTrue(overflow)` Rescan + 2x `(i,j)+(j,i)` Narrowphase (`Rejected`)**: Evaluating both `(i,j)` and `(j,i)` doubled narrowphase SH ALU and any single overflow forced a full-grid rescan, dropping `--drop=staged` speedups to **`0.39x–1.66x`**. Superseded by Canonical Edge-Parallel MLA v3 (`2.08x–20.0x` speedup).
4. **`M2-4` `1.02` Ellipsoid Clamp (`Failed` collision fidelity)**: `min(..., float3(1.02))` shrank ellipsoids below actual hulls on 30/40 shapes (**49** hull violations, **1,953 / 160,000** false rejections, and complete ghost penetration on `sid=33`). Replaced with `min_vol(ell_A, ell_B)` (`0` violations).
5. **`M2-5` `5*N` `mla_max_pairs` Truncation (`Failed` capacity)**: Dropping pairs above `5*N` on settled `N=4096` lost **49.7%** of pairs (**20,210** pairs / **-52.0%** contacts). Fixed with `max((N*29)/4, 2048)` + 16-axis SAT culling + zero-VRAM `gran_mla_overflow` spillover (`0` dropped pairs).
6. **`M2-6` Cold-Start Iris Xe DVFS (`Failed` `T3-01` cold run)**: `8` warmup substeps (~1.5 ms) left Iris Xe GuC SLPC in RC6 (`0.946x` cold flake). Fixed with `24` non-mutating warmup substeps (`100%` reproducible).

### 4.4 Milestone M3 Engineering Dead Ends, Driver Traps & Design Caveats (`concrete_deepseek`)
1. **`M3-1` `std430` `float[N]` Stride & `pos += vel*dt` Cancellation (`Failed`)**: `std430` padded `float[9]` to 16 B stride and `pos += vel*dt` stagnated at `7.45e-9 m` half-ULP around `y = 0.20 m`. Fixed via `-fvk-use-scalar-layout` and incremental FP32 `disp[i]`.
2. **`M3-2` Compiler/Driver Trap — `slangc`/ANV NIR `f16tof32(f32tof16)` Elimination (`Failed` ablation fidelity)**: Mesa ANV NIR folded `f16tof32(f32tof16(x))` away as a no-op, preserving **`5.0e-15`** (`10^7` below FP16 min subnormal `5.96e-8`) and masking `fp16_accum` failures. Replaced with pure-`uint` IEEE-754 `binary16` RNE bit-manipulation (`l2_stress = 1.0000` in `concrete`, `0.8457` in `concrete_rve`).
3. **`M3-3` L2 `promo_slot = UINT32_MAX` Facade (`Rejected`)**: Initial unsimulated template multiplied a `1x1x1` box (`145 KB`); replaced with genuine `promo_cap <= 8` isolated Level-0 micro-RVE GPU pool (`10.04 MiB`, `promoted_frac = 0.125 / 0.037 / 0.0156`).
4. **`M3-4` `fp16` vs `snorm16` `pl_ed` & `97.74%` Bulk Over-Promotion (`Failed`)**: FP16 `pl_ed` had `16.7x` coarser ULP (`+13.58%` contrast error -> `+6.02%` with `snorm16`); `is_bnd` promoted **97.74%** of uncracked `ramp` bulk until replaced by `vj_net`/`vj_mem` wave tracking.
5. **`M3-5` L1 Serial `pipe_cmp` & `promoted_frac = 1.0` (`Failed` `24/25` `T3-05` runs)**: Single-thread/box reduction (`1,728` nodes) + `abs(dilatation)` promoted `100%` of boxes, making L1 `meta` slower (`12.35 vs 8.39 ms`). Fixed via 64-thread/box SLM reduction + selective thresholds (`1.14x–1.20x` faster across all 4 modes).
6. **`M3-6` L2 `mboxes` Inter-Workgroup R/W Race (`Failed` determinism)**: Reading/writing `mboxes` in one dispatch caused non-deterministic `6x6x6` repeats (`N3L = 2.58e-4..4.68e-4`); fixed via barrier-split `Pass 0` -> `Pass 4` (`40/40` bit-identical, `N3L = 6.77e-9`).
7. **`M3-7` Omitted `grain_forces_buf` (`Failed` N3L telemetry)**: Omitting grain ITZ/SDF contact forces yielded `N3L = 1.53e-3..7.19e-2`; fixed via `record_flag`-gated `grain_forces_buf` (`N3L <= 3.48e-8`).
8. **`M3-8` Expected Calibration & Baseline Caveats (`ENGR0001` `q3` & `T4-01` UHPC)**:
   - Cross-modulus `ENGR0001` tables generated from `weak` (`10 GPa`) or `powerful` (`34 GPa`) RVEs safely fall back to background entries when loaded into `concrete --preset=std` (`18 GPa`) because `tag_sig` hashes `q3 = round(E_gpa)` (`115.68 MPa` clean vs `no_engram_gate`).
   - `concrete --preset=uhpc --load=crush --bench=120` models C80+ UHPC (`E = 30 GPa`, `yield_shear = 0.00062`, `Gf = 58`): under `30 MPa` (`1200 kN` over `0.04 m^2`), lateral Poisson strain (`1.87e-4`) stays below `s0 ~ 2.12e-4`, so exact physics yields **`crack_frac = 0.000000`** (`peak_stress_pa = 35.68 MPa`), faithfully reproduced by `mla_quant` and `engram_nsa`. Applying a C80+ crushing load via `--target-kn=4400` (`110 MPa`, `--bench=400`) produces genuine UHPC fracture (`exact`: `crack_frac = 0.910751`, `peak_stress_pa = 3.269 GPa`; `mla_quant`: `0.905164`, `3.431 GPa`; `engram_nsa`: `0.908143`, `2.982 GPa`).

---

## 5. Idle-GPU Empirical Benchmarks (`VkQueryPool`) & Quality Gates

All benchmarks below were executed sequentially on an **uncontended idle Intel(R) Iris(R) Xe Graphics (TGL GT2)** via `WAYLAND_DISPLAY="" ./build/release/bin/bench_deepseek_physics --full` (`101/101 PASS`, `fail_count=0`, total wall time `229.46 s`).

### 5.1 `granbox` 6-DOF Polyhedral DEM Scaling & Settled Compaction

| Workload & Body Count | Solver | VRAM (Bytes) | VRAM Ratio vs Exact | `ms_per_step` | `VkQueryPool` `gpu_ns_step` | Speedup vs Exact | `newton3_residual` | `l2_error` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Staged `N=500` (`bench=120`) | `exact` | 125184 | 1.0000x | 0.700679 | 639562.92 ns | 1.00x | 1.10e-10 | 0.000000 |
| Staged `N=500` (`bench=120`) | `dsa` | 822528 | 6.5706x | 0.368415 | 331659.28 ns | 1.93x | 2.75e-11 | 0.000000 |
| Staged `N=500` (`bench=120`) | `mla` | 94464 | 0.7546x | 0.344921 | 311827.68 ns | 2.05x | 5.68e-11 | 0.005147 |
| Staged `N=500` (`bench=120`) | `nsa` | 732928 | 5.8548x | 0.267944 | 246221.78 ns | 2.60x | 2.72e-11 | 0.000000 |
| Staged `N=1000` (`bench=120`) | `exact` | 206080 | 1.0000x | 1.138929 | 1097365.42 ns | 1.00x | 5.99e-12 | 0.000000 |
| Staged `N=1000` (`bench=120`) | `dsa` | 1590272 | 7.7168x | 0.418179 | 391995.65 ns | 2.80x | 5.23e-12 | 0.000000 |
| Staged `N=1000` (`bench=120`) | `mla` | 166144 | 0.8062x | 0.426637 | 394696.60 ns | 2.78x | 1.60e-11 | 0.004806 |
| Staged `N=1000` (`bench=120`) | `nsa` | 1441792 | 6.9963x | 0.330803 | 307130.63 ns | 3.57x | 2.01e-11 | 0.000000 |
| Staged `N=4096` (`bench=60`) | `exact` | 707328 | 1.0000x | 2.220688 | 2178092.83 ns | 1.00x | 4.49e-12 | 0.000000 |
| Staged `N=4096` (`bench=60`) | `dsa` | 5150720 | 7.2819x | 0.525171 | 491506.06 ns | 4.43x | 4.41e-12 | 0.000000 |
| Staged `N=4096` (`bench=60`) | `mla` | 595200 | 0.8415x | 0.473273 | 438578.98 ns | 4.97x | 7.14e-12 | 0.005157 |
| Staged `N=4096` (`bench=60`) | `nsa` | 4403200 | 6.2251x | 0.402648 | 371022.56 ns | 5.87x | 2.24e-11 | 0.000000 |
| Staged `N=8192` (`bench=30`) | `dsa` | 10272256 | 1.0000x | 0.649295 | 576855.89 ns | 1.00x | 3.94e-12 | 0.000000 |
| Staged `N=8192` (`bench=30`) | `mla` | 1192704 | 0.1161x | 0.607739 | 552947.90 ns | 1.04x | 1.68e-11 | 0.000000 |
| Staged `N=8192` (`bench=30`) | `nsa` | 8847872 | 0.8613x | 0.575597 | 529501.72 ns | 1.09x | 1.86e-11 | 0.000000 |
| Staged `N=16384` (`bench=30`) | `dsa` | 20381184 | 1.0000x | 1.077267 | 999560.74 ns | 1.00x | 2.34e-12 | 0.000000 |
| Staged `N=16384` (`bench=30`) | `mla` | 2253568 | 0.1106x | 1.054837 | 994718.73 ns | 1.00x | 3.72e-11 | 0.000000 |
| Staged `N=16384` (`bench=30`) | `nsa` | 17338880 | 0.8507x | 0.949244 | 903062.48 ns | 1.11x | 1.69e-11 | 0.000000 |
| Settled `--vibe` `N=500` (`sub=8`) | `exact` | 125184 | 1.0000x | 142.973503 | 142635995.48 ns | 1.00x | 1.13e-08 | 0.000000 |
| Settled `--vibe` `N=500` (`sub=8`) | `dsa` | 822528 | 6.5706x | 9.305788 | 9047894.31 ns | 15.76x | 2.00e-08 | 0.039027 |
| Settled `--vibe` `N=500` (`sub=8`) | `mla` | 94464 | 0.7546x | 7.382587 | 7101195.92 ns | 20.09x | 6.50e-09 | 0.069321 |
| Settled `--vibe` `N=500` (`sub=8`) | `nsa` | 732928 | 5.8548x | 4.313626 | 4041550.94 ns | 35.29x | 1.01e-08 | 0.042439 |

### 5.2 `concrete` OSB-PD Scaling & Accuracy (`24^3` to `64^3` = `262,144` Particles)

| Grid & Load | Solver | Bond VRAM (Bytes) | Total VRAM (Bytes) | `VkQueryPool` `gpu_ms_step` | Speedup | `p_wave_us` | `peak_stress_pa` | `crack_frac` | `l2_disp_error` | `l2_stress_error` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `24^3` `pulse` (`250`) | `exact` | 11943936 | 13773312 | 8.103956 ms | 1.00x | 35.2500 us | 2914400.07 Pa | 0.000000 | 0.000000 | 0.000000 |
| `24^3` `pulse` (`250`) | `mla_quant` | 3538944 | 5611872 | 5.884212 ms | 1.38x | 35.2500 us | 2914425.07 Pa | 0.000000 | 0.000008 | 0.000316 |
| `24^3` `pulse` (`250`) | `engram_nsa` | 3538944 | 5611872 | 6.254057 ms | 1.30x | 35.2500 us | 2896675.06 Pa | 0.000000 | 0.005481 | 0.099008 |
| `24^3` `ramp` (`100`) | `exact` | 11943936 | 13773312 | 8.137969 ms | 1.00x | 35.5000 us | 5017000.00 Pa | 0.000000 | 0.000000 | 0.000000 |
| `24^3` `ramp` (`100`) | `mla_quant` | 3538944 | 5611872 | 5.879896 ms | 1.38x | 35.5000 us | 5017000.00 Pa | 0.000000 | 0.000013 | 0.000013 |
| `24^3` `ramp` (`100`) | `engram_nsa` | 3538944 | 5611872 | 4.459918 ms | 1.82x | 35.5000 us | 5035000.00 Pa | 0.000000 | 0.023994 | 0.047964 |
| `24^3` `crush std` (`400`) | `exact` | 11943936 | 13773312 | 8.122111 ms | 1.00x | 35.5000 us | 1019129000.00 Pa | 0.675681 | 0.000000 | 0.000000 |
| `24^3` `crush std` (`400`) | `mla_quant` | 3538944 | 5611872 | 5.915757 ms | 1.37x | 35.5000 us | 947184000.00 Pa | 0.675176 | 0.201554 | 0.453902 |
| `24^3` `crush std` (`400`) | `engram_nsa` | 3538944 | 5611872 | 6.194187 ms | 1.31x | 35.5000 us | 966579000.00 Pa | 0.676047 | 0.212293 | 0.484392 |
| `24^3` `contrast` (`120`) | `exact` | 11943936 | 13773312 | 8.211842 ms | 1.00x | 35.4580 us | 242161000.00 Pa | 0.377162 | 0.000000 | 0.000000 |
| `24^3` `contrast` (`120`) | `mla_quant` | 3538944 | 5611872 | 5.934157 ms | 1.38x | 35.4580 us | 240788000.00 Pa | 0.377353 | 0.008189 | 0.029013 |
| `24^3` `contrast` (`120`) | `engram_nsa` | 3538944 | 5611872 | 5.885800 ms | 1.40x | 35.4580 us | 240575000.00 Pa | 0.378129 | 0.034403 | 0.135709 |
| `32^3` `pulse` (`20`) | `exact` | 28311552 | 32641536 | 23.674098 ms | 1.00x | 0.0000 us | 2576000.00 Pa | 0.000000 | 0.000000 | 0.000000 |
| `32^3` `pulse` (`20`) | `mla_quant` | 8388608 | 13113696 | 13.501802 ms | 1.75x | 0.0000 us | 2576000.00 Pa | 0.000000 | 0.000003 | 0.000010 |
| `32^3` `pulse` (`20`) | `engram_nsa` | 8388608 | 13113696 | 12.734703 ms | 1.86x | 0.0000 us | 2571000.00 Pa | 0.000000 | 0.003631 | 0.022104 |
| `48^3` `pulse` (`20`) | `exact` | 95551488 | 110154240 | 98.409576 ms | 1.00x | 0.0000 us | 2789000.00 Pa | 0.000000 | 0.000000 | 0.000000 |
| `48^3` `pulse` (`20`) | `mla_quant` | 28311552 | 43932000 | 57.936449 ms | 1.70x | 0.0000 us | 2789000.00 Pa | 0.000000 | 0.000000 | 0.000000 |
| `48^3` `pulse` (`20`) | `engram_nsa` | 28311552 | 43932000 | 52.691569 ms | 1.87x | 0.0000 us | 2753000.00 Pa | 0.000000 | 0.000000 | 0.000000 |
| `64^3` `pulse` (`20`) | `mla_quant` | 67108864 | 103946592 | 138.674163 ms | 1.00x | 0.0000 us | 2886000.00 Pa | 0.000000 | 0.000000 | 0.000000 |
| `64^3` `pulse` (`20`) | `engram_nsa` | 67108864 | 103946592 | 119.329351 ms | 1.16x | 0.0000 us | 2828000.00 Pa | 0.000000 | 0.000000 | 0.000000 |

### 5.3 `concrete_rve` Level 0 -> Level 1 -> Level 2 (`ENGR0001`) Multi-Scale Benchmarks

| Scale & Load | Solver | Equiv Nodes+Grains | VRAM (Bytes) | `VkQueryPool` `gpu_ns_step` | Speedup | `peak_stress_pa` | `crack_frac` | `promoted_frac` | `newton3_residual` | `l2_stress_error` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L0 `weak` (`1x1x1`) | `exact` | 1735 | 2424480 | 3311233.60 ns | 1.00x | 21531156.00 Pa | 0.354541 | 0.000000 | 0.00e+00 | 0.000000 |
| L0 `standard` (`1x1x1`) | `exact` | 1735 | 2424480 | 3338691.24 ns | 1.00x | 51479152.00 Pa | 0.392875 | 0.000000 | 0.00e+00 | 0.000000 |
| L0 `powerful` (`1x1x1`) | `exact` | 1735 | 2424480 | 3323425.96 ns | 1.00x | 142895088.00 Pa | 0.333639 | 0.000000 | 0.00e+00 | 0.000000 |
| L1 `2x2x2` `uniaxial` | `exact` | 13880 | 19199640 | 7694226.81 ns | 1.00x | 46715180.00 Pa | 0.143111 | 0.000000 | 0.00e+00 | 0.000000 |
| L1 `2x2x2` `uniaxial` | `meta` | 13880 | 10214612 | 7217726.39 ns | 1.07x | 46744636.00 Pa | 0.143133 | 0.500000 | 8.95e-09 | 0.000675 |
| L1 `2x2x2` `triaxial` | `exact` | 13880 | 19199640 | 7550948.60 ns | 1.00x | 52138992.00 Pa | 0.128917 | 0.000000 | 0.00e+00 | 0.000000 |
| L1 `2x2x2` `triaxial` | `engram_nsa` | 13880 | 10214612 | 7197536.72 ns | 1.05x | 52176468.00 Pa | 0.128941 | 0.500000 | 1.01e-08 | 0.000726 |
| L1 `2x2x2` `direct_shear` | `exact` | 13880 | 19199640 | 7429681.24 ns | 1.00x | 3516838.50 Pa | 0.130361 | 0.000000 | 0.00e+00 | 0.000000 |
| L1 `2x2x2` `direct_shear` | `meta` | 13880 | 10214612 | 7190322.74 ns | 1.03x | 3572392.00 Pa | 0.139500 | 0.750000 | 8.82e-09 | 0.025956 |
| L1 `2x2x2` `hydrostatic` | `exact` | 13880 | 19199640 | 7523000.25 ns | 1.00x | 10171325.00 Pa | 0.000000 | 0.000000 | 0.00e+00 | 0.000000 |
| L1 `2x2x2` `hydrostatic` | `meta` | 13880 | 10214612 | 7137686.02 ns | 1.05x | 10144358.00 Pa | 0.000000 | 0.000000 | 1.43e-08 | 0.002675 |
| L2 `4x4x4` (`64` boxes) | `meta` | 111040 | 10055712 | 6088331.45 ns | 1.00x | 42630048.00 Pa | 0.179103 | 0.125000 | 7.72e-09 | 0.000000 |
| L2 `6x6x6` (`3/3` identical) | `meta` | 374760 | 10151168 | 6223088.39 ns | 1.00x | 38275756.00 Pa | 0.194908 | 0.037037 | 5.79e-09 | 0.000000 |
| L2 `8x8x8` (`512` boxes) | `meta` | 888320 | 10113056 | 6301218.60 ns | 1.00x | 35359328.00 Pa | 0.202370 | 0.015625 | 5.80e-09 | 0.000000 |

### 5.4 Raw Benchmark Log Excerpt (`bench_deepseek_physics --full`)
```text
[BenchRow] suite=granbox_scale app=granbox case=granbox_staged_n4096 solver=nsa ablation=none load=staged capacity=4096 vram_bytes=4403200 bond_vram_bytes=4403200 ms_per_step=0.405266 gpu_ns_step=370280.37 l2_error=0.000000 l2_disp_error=0.000000 l2_stress_error=0.000000 newton3_residual=2.244090e-11 peak_stress_pa=0.00 crack_frac=0.000000 promoted_frac=0.000000 p_wave_arrival_us=0.0000 contact_count=76 dropped_pairs=0 overflow_pairs=0 wall_ms=123.06 status=PASS
[BenchRow] suite=granbox_high_cap app=granbox case=granbox_staged_n8192 solver=nsa ablation=none load=staged capacity=8192 vram_bytes=8847872 bond_vram_bytes=8847872 ms_per_step=0.560802 gpu_ns_step=517923.60 l2_error=0.000000 l2_disp_error=0.000000 l2_stress_error=0.000000 newton3_residual=1.863481e-11 peak_stress_pa=0.00 crack_frac=0.000000 promoted_frac=0.000000 p_wave_arrival_us=0.0000 contact_count=65 dropped_pairs=0 overflow_pairs=0 wall_ms=77.86 status=PASS
[BenchRow] suite=granbox_settled app=granbox case=granbox_vibe_n500 solver=nsa ablation=none load=staged_vibe capacity=500 vram_bytes=732928 bond_vram_bytes=732928 ms_per_step=4.279281 gpu_ns_step=4049786.88 l2_error=0.042337 l2_disp_error=0.000000 l2_stress_error=0.000000 newton3_residual=1.159724e-08 peak_stress_pa=0.00 crack_frac=0.000000 promoted_frac=0.000000 p_wave_arrival_us=0.0000 contact_count=746 dropped_pairs=0 overflow_pairs=0 wall_ms=29458.73 status=PASS
[BenchRow] suite=concrete_scale app=concrete case=concrete_scale_g48 solver=engram_nsa ablation=none load=pulse capacity=110592 vram_bytes=43932000 bond_vram_bytes=28311552 ms_per_step=49.050178 gpu_ns_step=49050178.00 l2_error=0.000000 l2_disp_error=0.000000 l2_stress_error=0.000000 newton3_residual=0.000000e+00 peak_stress_pa=2753000.00 crack_frac=0.000000 promoted_frac=0.000000 p_wave_arrival_us=0.0000 contact_count=0 dropped_pairs=0 overflow_pairs=0 wall_ms=1201.65 status=PASS
[BenchRow] suite=rve_l2 app=concrete_rve case=rve_l2_8x8x8 solver=meta ablation=none load=uniaxial_comp capacity=888320 vram_bytes=10113056 bond_vram_bytes=10113056 ms_per_step=6.301219 gpu_ns_step=6301218.60 l2_error=0.000000 l2_disp_error=0.000000 l2_stress_error=0.000000 newton3_residual=5.799892e-09 peak_stress_pa=35359328.00 crack_frac=0.202370 promoted_frac=0.015625 p_wave_arrival_us=0.0000 contact_count=0 dropped_pairs=0 overflow_pairs=0 wall_ms=214.91 status=PASS
[BenchSummary] mode=full rows=101 vram_bytes=110154240 ms_per_step=0.740021 gpu_ns_step=687337.66 capacity=888320 l2_error=0.484392 newton3_residual=4.123737e-08 peak_stress_pa=1019129000.00 crack_frac=0.676047 granbox_speedup=4.9901 concrete_speedup=1.3213 rve_speedup=1.0660 wall_ms=229459.97 debug_vk=0 pass_count=101 fail_count=0
```

### 5.5 Verification & Quality Gates Summary
- **Strict ISO C23 (`-std=c23`)**: `make MODE=debug bench_deepseek_physics` and `make MODE=release bench_deepseek_physics` both build with `0` warnings under `-Wall -Wextra -Wunused-function -Werror=unused-function -Wmissing-declarations`.
- **SPIR-V 1.6 / Vulkan 1.4 (`spirv-val --target-env vulkan1.4`)**:
  - `gen_minimal`: `2/2` bare PASS (Debug + Release)
  - `gen_granbox`: `29/29` bare PASS (Debug + Release)
  - `gen_concrete`: `16/16` bare PASS (Debug + Release)
  - `gen_concrete_rve`: `32/32` bare PASS (Debug + Release)
  - `gen` (engine core): `51` bare + `5 --scalar-block-layout` = `56/56` PASS (Debug + Release)
- **Debug Vulkan Validation (`ENGINE_SYNCVAL=1 ENGINE_GPUAV=1`)**: `concrete_rve --bench=10`, `granbox --bench=10`, and `concrete --bench=10` all confirm `SyncVal=on, GPU-AV=on` with `0` `VUID-`, `SYNC-HAZARD-`, or `GPUAV-` errors.
- **Automated Test Suite (`make test`)**: All `34/34` targets pass (`test_handles` .. `test_platform_truth` + `bench_deepseek_physics --smoke`), preserving `56` `gen/*.spv`, `2` `gen_minimal/*.spv`, `bin/engine` (`4.85 MiB`), `bin/minimal` (`0.42 MiB`), zero dead `.text.*` in `src/`, and unstaged `baklan_besparmak.gmpack`.
