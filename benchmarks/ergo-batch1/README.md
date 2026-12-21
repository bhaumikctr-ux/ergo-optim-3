# Ergo Batch 1 (P90 `tok/s/user`) — 512K Benchmark & GSM8K Parity Runbook

These scripts provide reproducible, same-instance A/B evaluation for the four Batch 1
opt-in Ergo optimizations ported onto upstream `Covex-Code/covex-neuron` (vLLM `0.32.0`,
`vllm-neuron 0.32.0.1.3.0`, Neuron SDK `2.34`) on `trn2.48xlarge` (`TP=64, DCP=8, LNC=2`).

## 1. Optimization Profiles & Opt-In Flags

All four flags default to upstream behavior (`baseline`). Each profile resets all four
flags first so no stale environment variable can silently couple independent optimizations,
and isolates `VLLM_CACHE_ROOT="${ERGO_CACHE_BASE}/${PROFILE}"`.

| Profile | `TKG_DGE` | `TKG_NBUF` | `FUSED_POST_FFN` | `FUSED_ROUTER` | `MOE_PREFILL_BLOCK` |
|---|---|---|---|---|---|
| `baseline` | `auto` | `6` | `0` | `0` | `256` |
| `dge_hw2` | **`hw2`** | `6` | `0` | `0` | `256` |
| `k1b_post_ffn` | `auto` | `6` | **`1`** | `0` | `256` |
| `k1_fused_router` | `auto` | `6` | `0` | **`1`** | `256` |
| `k4_cte_b128` | `auto` | `6` | `0` | `0` | **`auto`** (`128` for `T<=4096`) |
| `k4_cte_b128_force` | `auto` | `6` | `0` | `0` | **`128`** |
| `batch1_all` | **`hw2`** | `6` | **`1`** | **`1`** | **`auto`** |

Full environment variable names have the `VLLM_NEURON_ERGO_` prefix.

## 2. Launching the 512K Server (`trn2.48xlarge`)

Context length is pinned to **512K (`524288`)** everywhere — both `serve_ergo_512k.sh`
(`--max-model-len 524288`) and the client scripts (`--max-context-length 524288`), which
also query `/v1/models` at runtime and abort if `max_model_len != 524288`.

```bash
export ERGO_MODEL_PATH=/nvme/ergo
export ERGO_TOKENIZER_PATH=/nvme/ergo-tok
export VLLM_NEURON_ERGO_SHARD_CACHE=/nvme/ergo-shards

# Terminal 1 — baseline (upstream defaults, 512K)
bash benchmarks/ergo-batch1/serve_ergo_512k.sh --profile baseline

# Or a single optimization / full Batch 1:
bash benchmarks/ergo-batch1/serve_ergo_512k.sh --profile dge_hw2
bash benchmarks/ergo-batch1/serve_ergo_512k.sh --profile k1b_post_ffn
bash benchmarks/ergo-batch1/serve_ergo_512k.sh --profile k1_fused_router
bash benchmarks/ergo-batch1/serve_ergo_512k.sh --profile k4_cte_b128
bash benchmarks/ergo-batch1/serve_ergo_512k.sh --profile batch1_all
```

Dry-run verification (no Neuron device required):
```bash
bash benchmarks/ergo-batch1/serve_ergo_512k.sh --profile batch1_all --dry-run
```

## 3. AgentX C1 & C16 (+ C4 Regression Check) at 512K

The PR reviewer requested **C1 and C16 at 512K context** with raw `profile_export.jsonl`
files preserved. Because the earlier PR #27 branch showed an approximately **16.3% C4
regression**, pass `--include-c4` (runs `C1, C4, C16`) whenever evaluating decode changes so
any C4 movement is measured and reported transparently.

```bash
# Terminal 2 — run C1 and C16 (add --include-c4 to also measure C4):
bash benchmarks/ergo-batch1/run_agentx_c1_c16.sh \
  --profile baseline \
  --include-c4 \
  --url http://127.0.0.1:8000 \
  --tokenizer /nvme/ergo-tok

# Repeat with the candidate server running (same instance, identical workload):
bash benchmarks/ergo-batch1/run_agentx_c1_c16.sh \
  --profile batch1_all \
  --include-c4 \
  --url http://127.0.0.1:8000 \
  --tokenizer /nvme/ergo-tok
```

### Raw Artifact Locations

Every run preserves raw files tagged by commit SHA, profile, and concurrency:

```text
artifacts/ergo-batch1/agentx/<commit_short>/<profile>/
  c1/
    profile_export.jsonl    # Raw AgentX export (attach/link in PR; do not replace with screenshots)
    run_meta.json           # Exact commit SHA, verified 512K max_model_len, active env flags, timestamps
    score.txt               # Output of `python3 -I benchmarks/agentx/score.py <dir> --chips 16`
    agentx_client.log
  c4/   (when --include-c4 is used)
  c16/
```

## 4. GSM8K Accuracy-Parity Check (Reasoning Off)

Run against the same 512K server for both `baseline` and candidate profiles:

```bash
# Full 1,319-question GSM8K test split (add --limit 200 for a quick sanity pass):
bash benchmarks/ergo-batch1/run_gsm8k_parity.sh --profile baseline --url http://127.0.0.1:8000
bash benchmarks/ergo-batch1/run_gsm8k_parity.sh --profile batch1_all --url http://127.0.0.1:8000

# Compare baseline vs candidate parity:
COMMIT=$(git rev-parse --short HEAD)
python3 benchmarks/ergo-batch1/eval_gsm8k_openai.py --compare \
  "artifacts/ergo-batch1/gsm8k/${COMMIT}/baseline/summary.json" \
  "artifacts/ergo-batch1/gsm8k/${COMMIT}/batch1_all/summary.json"
```

Optional long-context greedy continuation gate (uses upstream tools):
```bash
python3 contrib/models/ergo/tools/golden_record.py \
  --url http://127.0.0.1:8000 --model ergo --out "artifacts/ergo-batch1/golden_baseline.jsonl" \
  --commit "$(git rev-parse HEAD)" --meta profile=baseline --new-tokens 128

python3 contrib/models/ergo/tools/golden_gate.py \
  --url http://127.0.0.1:8000 --model ergo --golden "artifacts/ergo-batch1/golden_baseline.jsonl"
```
