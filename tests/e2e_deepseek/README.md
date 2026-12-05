# DeepSeek Multi-Scale Physics E2E Test Suite (`tests/e2e_deepseek/`)

Self-contained, opaque-box E2E verification suite covering Features **F3–F8** across **89 tests** (Tiers 1–4) with zero edits to root `Makefile`, `src/`, `include/`, or `examples/`.

## Directory Layout

- `Makefile.e2e` — standalone strict ISO C23 build (`-std=c23 -Wall -Wextra -Werror -Wunused-function -Wmissing-declarations -Wconversion -Wshadow`) compiling `e2e_assert.c` into `build/e2e_deepseek/e2e_assert`.
- `e2e_assert.c` — zero-dependency C23 metric parser (JSON/JSONL, CSV trajectories, KV logs), finiteness/NaN/Inf detector, numeric bounds, L2 scalar/series error, Newton's 3rd law, momentum residual, quaternion unit-norm, energy bound, VRAM/speedup ratios, Markdown `doc-audit`, and 18 built-in `--self-test` unit tests.
- `lib_e2e.sh` — shared runner helpers (`PASS`/`FAIL`/`MISSING_TARGET` accounting, headless `--help` capability probing, `timeout` guards, `VK_LAYER_PATH` + `ENGINE_SYNCVAL=1 ENGINE_GPUAV=1` validation checks, `spirv-val --target-env vulkan1.4` audits).
- `tier1_features.sh` — 36 Tier 1 Feature Coverage tests (`T1-F3-01` .. `T1-F8-06`).
- `tier2_boundaries.sh` — 36 Tier 2 Boundary & Corner Cases (`T2-F3-01` .. `T2-F8-06`).
- `tier3_pairwise.sh` — 10 Tier 3 Pairwise Cross-Feature Matrix tests (`T3-01` .. `T3-10`).
- `tier4_scenarios.sh` — 7 Tier 4 Real-World Application Scenarios (`T4-01` .. `T4-07`).
- `run_e2e.sh` — primary CLI runner (`chmod +x`).

## Usage

### 1. Harness Self-Test (runs cleanly before M1–M4 binaries exist)
```bash
./tests/e2e_deepseek/run_e2e.sh --self-test
```

### 2. List All 89 Tests
```bash
./tests/e2e_deepseek/run_e2e.sh --list
./tests/e2e_deepseek/run_e2e.sh --list --tier=3
./tests/e2e_deepseek/run_e2e.sh --list --filter=T1-F8-0
```

### 3. Run Full E2E Suite
```bash
./tests/e2e_deepseek/run_e2e.sh --mode=debug --tier=all
./tests/e2e_deepseek/run_e2e.sh --mode=release --tier=3 --keep-logs
./tests/e2e_deepseek/run_e2e.sh --tier=1 --filter=T1-F8-0
```

### 4. Standalone C23 Helper Build & Check
```bash
make -f tests/e2e_deepseek/Makefile.e2e clean all
make -f tests/e2e_deepseek/Makefile.e2e self-test
```

## CLI Contract

- `--tier=1|2|3|4|all` (default: `all`)
- `--mode=debug|release` (default: `debug`)
- `--self-test` — verifies shell syntax, zero-warning C23 build, 18/18 unit tests, `--list`/`--filter`, missing-target diagnostics, timeout/relative-dir/CLI edge cases, and C23/repo hygiene.
- `--list` — prints matching test IDs, tiers, feature tags, and descriptions.
- `--keep-logs` — saves per-test logs and `summary.txt` under `--out-dir=<path>/<timestamp>/` (default: `build/e2e_deepseek/logs`).
- `--filter=<pattern>` — ERE regex filter; exits `2` if 0 tests match.
- Unknown flags exit `2`. Full E2E exits `0` iff `PASS > 0 && FAIL == 0 && MISSING_TARGET == 0`.
