# Amazon Ergo: Opt-In `DSPARK_ROWS_SKIP_NO_SPEC`, Slim `T<=512` FP8 CTE & Deferred KV-Fetch Livelock Fix (1-Hour AgentX C16 & C24)

> **Internal and unofficial (`C16` & `C24` 1-hour validation; not a 6-point headline curve promotion).**

- **Date**: 2026-12-28
- **Hardware / SDK**: 1× `trn2.48xlarge` (16 Trainium2 chips, `TP=64, DCP=8, LNC=2`, `24.00 GiB` HBM/logical core), vLLM `0.32.0`, `vllm-neuron` `0.32.0.1.4.0`, Neuron SDK `2.34`
- **Model**: `Amazon-FMR/Ergo` (`MXFP4 → FP8 e5m2` routed experts, `VLLM_NEURON_ERGO_FP32_REDUCE=all`) + native BF16 `Amazon-FMR/Ergo-dspark` (`K=7`, `32,768` shipped window, `ring_slots=24`, `draft_kv_dtype=bfloat16`, real lossless acceptance)
- **Base / Measured commit**: Built directly on `Covex-Code/covex-neuron` `main` `a7b82de` (PR #59); measured on `trn2.48xlarge` at byte-identical commit `84d695a`. Every new optimization flag is **default-OFF**, preserving upstream `main` behavior identically when unset.
- **Sanitized raw exports**:
  - **C16**: [`2026-12-28-ergo-skip-nospec-livelock-c16-c24/c16/profile_export.jsonl`](2026-12-28-ergo-skip-nospec-livelock-c16-c24/c16/profile_export.jsonl) (`388` records: `353/0` profiling OK/err, `12/23` warmup OK/err; reproduces exact scores via `python3 -I benchmarks/agentx/score.py benchmarks/results/2026-12-28-ergo-skip-nospec-livelock-c16-c24/c16 --chips 16`)
  - **C24**: [`2026-12-28-ergo-skip-nospec-livelock-c16-c24/c24/profile_export.jsonl`](2026-12-28-ergo-skip-nospec-livelock-c16-c24/c24/profile_export.jsonl) (`396` records: `345/0` profiling OK/err, `14/37` warmup OK/err; reproduces exact scores via `python3 -I benchmarks/agentx/score.py benchmarks/results/2026-12-28-ergo-skip-nospec-livelock-c16-c24/c24 --chips 16`)

## Changes Validated in This PR

1. **Slim FP8 CTE `T<=512` (`max_block_tiles=2`) & flat-prefill HBM spill warning** (`contrib/models/ergo/src/moe.py`, `model.py`):
   - Cuts `512`-token sub-chunk prefill NEFF DMA-ring spill and warns when `VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT=1` is combined with large decode grids (where `PREFILL_GLOBAL_FLAT=1` adds `~1.15–1.55 GiB` DMA-ring spill per logical core on `2048` prefill).
2. **Opt-in `VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC=1` (default `0`) & warmup/precompile hygiene** (`vllm_neuron/envs.py`, `dspark_rows_runner.py`, `neuron_model_runner.py`, `neuron_worker.py`, `dflash.py`, `inductor_cache.py`):
   - Reclaims `~100–155 MiB` HBM per `(batch, ctx)` decode target by skipping redundant `no_spec` decode NEFF compilation/loading when `VLLM_NEURON_DSPARK_ROWS` is active, routing 0-draft decode steps through the smallest compiled verify-row graph (`rows=32`), while fixing duplicate `no_spec` capture/warmup and `guard_filter_fn` cache key separation (`dflash.py`, `neuron_model_runner.py`).
   - Together with `VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT=0`, this fits the full **5-target sparse decode grid** `[[8,65536],[8,262144],[8,524288],[24,262144],[24,524288]]` + `VERIFY_BLOCK_ROWS=1` + `VERIFY_BLOCK_SWA=1` + `num_speculative_tokens=7` comfortably inside `24.00 GiB/core` at `--gpu-memory-utilization 0.80` (`0` OOMs across 2 full 1-hour runs).
3. **Deferred KV-fetch + `running_holdback` infinite empty-step livelock fix** (`vllm_neuron/vllm/core/scheduler.py`):
   - Fixes a production livelock where `cap_deferred_admission` lowered `max_num_active_reqs` to `<= len(kv_holding_waiting)` (`0 + 1 >= 1`), causing `NeuronScheduler.schedule()` to spin 0-token steps indefinitely while hiding running decodes (`_failed_kv_allocation is None`).
   - Stage 1 retries with `max_num_active_reqs` widened by `len(kv_holding_waiting)` (keeping `max_num_running_reqs <= max_prefills_per_batch`); Stage 2 falls back cleanly to held-back decodes if a prefill step still schedules 0 tokens with no KV work.

## 1-Hour AgentX C16 & C24 Results (512K context, scored with `benchmarks/agentx/score.py --chips 16`)

| Metric | PR #59 C24 Ref (2026-12-25) | This PR C16 (2026-12-28) | This PR C24 (2026-12-28) | C24 vs PR #59 | C24 vs Dec 20 D-Stack (`6.283`) |
|---|---:|---:|---:|---:|---:|
| **P90 decode interactivity (`1000 / P90 ITL`)** | 10.398 tok/s/u | **12.885 tok/s/u** | **12.701 tok/s/u** | **+22.1%** | **+102.1%** |
| **Mean decode interactivity** | 14.16 tok/s/u | **17.02 tok/s/u** | **16.74 tok/s/u** | **+18.2%** | — |
| **ITL p50 / p90** | 70.07 / 96.17 ms | **59.08 / 77.61 ms** | **59.31 / 78.73 ms** | **−15.4% / −18.1%** | **−52.3% / −50.5%** |
| **Total throughput (incl. cached input)** | 862.7 tok/s/chip | **865.8 tok/s/chip** | 813.5 tok/s/chip | −5.7% *(see caveats)* | −2.9% |
| **Output throughput** | 5.449 tok/s/chip | 3.984 tok/s/chip | 5.200 tok/s/chip | −4.6% | −0.6% |
| **TTFT p50 / p90** | 64.26 / 237.63 s | 73.43 / 291.19 s | 70.16 / 314.62 s | +9.2% / +32.4% | +24.6% / +17.3% |
| **E2E p50 / p90** | 115.17 / 307.03 s | 104.03 / 353.86 s | 113.86 / 410.78 s | −1.1% / +33.8% | −11.1% / −6.5% |
| **P90 E2E-normalized interactivity** | 0.717 tok/s/u | 0.611 tok/s/u | 0.429 tok/s/u | −40.2% *(see caveats)* | −29.0% |
| **Mean input / output tokens** | 129,093 / 821 | 141,622 / 655 | 135,633 / 873 | +5.1% / +6.3% | +16.4% / +19.3% |
| **Profiling window / OK / Errors** | 3,614.1 s / 384 / 0 | **3,625.5 s / 353 / 0** | **3,618.1 s / 345 / 0** | **0 profiling errors** | **0 profiling errors** |
| **Warmup OK / Errors** | 15 / 36 | 12 / 23 | 14 / 37 | Warmup-only (`InvalidInferenceResultError`) | Warmup-only |

### Server Telemetry Highlights (from live `trn2.48xlarge` log)
- **DSpark real lossless acceptance (`K=7`, `32,768` window, BF16 draft KV, `meets_shipped_window=true`)**:
  - **C16**: mean acceptance length **`3.509`** (`p50 = 3.380`, `p90 = 4.470`, `59.4%` accepted/drafted across `351` intervals).
  - **C24**: mean acceptance length **`3.533`** (`p50 = 3.310`, `p90 = 4.850`, `58.0%` accepted/drafted across `358` intervals).
- **ITL clamping under `DECODE_TARGET_MS=80`**:
  - **C16**: `p50 = 59.08 ms`, `p90 = 77.61 ms`, `p95 = 80.80 ms`, `max = 96.78 ms` across 353 profiled requests.
  - **C24**: `p50 = 59.31 ms`, `p90 = 78.73 ms`, `p95 = 84.41 ms`, `max = 100.53 ms` across 345 profiled requests.
- **Prefix cache**: C16 `53.0%` HBM / `89.0%` Host RAM (`96.3%` theoretical); C24 `49.6%` HBM / `91.8%` Host RAM (`96.8%` theoretical). Zero OOMs and zero scheduler livelocks across both 1-hour runs.

## Correctness, Verification & Caveats

- **Off-device CPU / NKI-sim unit & regression suites**: All new targeted test suites (`contrib/models/ergo/test/unit/test_hbm_fixes_ac.py`, `test/unit/vllm/test_dspark_rows_skip_no_spec_and_precompile.py`, `test/unit/core/test_scheduler_deferred_livelock.py`) plus existing Ergo, DSpark, scheduler, and `inductor_cache` switch tests pass 100%.
- **GSM8K device accuracy parity**: **Pending** on this exact configuration (previous `VERIFY_BLOCK_ROWS=1` GSM8K on `main` was `94.62%` in PR #55).
- **Disclosure / why all new flags remain default-OFF**:
  1. This is a **separate-instance** comparison against the published Dec 25 PR #59 C24 reference (`DECODE_TARGET_MS=100`, `VERIFY_BLOCK_ROWS=0`, `VERIFY_BLOCK_SWA=0`), whereas this run used `DECODE_TARGET_MS=80` + `VERIFY_BLOCK_ROWS=1` + `VERIFY_BLOCK_SWA=1` + `K=7` + 5-target decode grid to maximize P90 decode interactivity (`10.398 → 12.701 tok/s/u`, `+22.1%`).
  2. Tightening `DECODE_TARGET_MS` from `100 → 80 ms` and running `PREFILL_GLOBAL_FLAT=0` traded `-5.7%` total throughput (`862.7 → 813.5 tok/s/chip`) and higher P90 TTFT (`237.63 → 314.62 s`) on C24 for `+22.1%` P90 decode speed; accordingly, the `<= 2% no-regression` box is intentionally unchecked.
  3. `TORCH_CACHING_PRECOMPILE=1` still triggers a `libtorch_neuronx_lite` input-count mismatch (`Expected 1522 inputs after mutations, got 1544`) on Ergo verify graphs and remains `0` in production launches; the `guard_filter_fn` fix in this PR removes one duplicate-capture collision while leaving `TORCH_CACHING_PRECOMPILE=0` as the safe default.
