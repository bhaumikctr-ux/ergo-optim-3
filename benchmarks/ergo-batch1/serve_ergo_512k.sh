#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Launch Amazon Ergo on vLLM 0.32 (vllm-neuron 0.32.0.1.3.0, trn2.48xlarge) at 512K context
# for Batch 1 optimization A/B benchmarks (baseline vs individual flags vs combined).
set -euo pipefail

PROFILE="baseline"
MODEL_PATH="${ERGO_MODEL_PATH:-/nvme/ergo}"
TOKENIZER_PATH="${ERGO_TOKENIZER_PATH:-/nvme/ergo-tok}"
SERVED_MODEL_NAME="${ERGO_SERVED_MODEL_NAME:-ergo}"
PORT="${ERGO_PORT:-8000}"
MAX_MODEL_LEN="${ERGO_MAX_MODEL_LEN:-524288}"
MAX_NUM_SEQS="${ERGO_MAX_NUM_SEQS:-32}"
MAX_NUM_BATCHED_TOKENS="${ERGO_MAX_NUM_BATCHED_TOKENS:-2048}"
GPU_MEM_UTIL="${ERGO_GPU_MEM_UTIL:-0.82}"
CACHE_BASE="${ERGO_CACHE_BASE:-/nvme/vllm-cache-batch1}"
SHARD_CACHE="${VLLM_NEURON_ERGO_SHARD_CACHE:-}"
DRY_RUN=0
ALLOW_NON_512K=0

usage() {
  cat <<'EOF'
Usage: serve_ergo_512k.sh [OPTIONS]

Profiles (--profile):
  baseline           All Batch 1 flags explicitly at upstream defaults (control)
  dge_hw2            VLLM_NEURON_ERGO_TKG_DGE=hw2 only
  k1b_post_ffn       VLLM_NEURON_ERGO_FUSED_POST_FFN=1 only
  k1_fused_router    VLLM_NEURON_ERGO_FUSED_ROUTER=1 only
  k4_cte_b128        VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK=auto (128 for T<=4096) only
  k4_cte_b128_force  VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK=128 only
  batch1_all         All 4 Batch 1 optimizations enabled together

Options:
  --profile NAME        Optimization profile (default: baseline)
  --model PATH          Ergo checkpoint path (default: $ERGO_MODEL_PATH or /nvme/ergo)
  --tokenizer PATH      Patched fast tokenizer path (default: $ERGO_TOKENIZER_PATH or /nvme/ergo-tok)
  --port PORT           Server port (default: 8000)
  --max-model-len N     Context length (default: 524288; 512K required for PR evidence)
  --gmu FLOAT           --gpu-memory-utilization (default: 0.82 for vLLM 0.32)
  --cache-base DIR      Base directory for per-profile VLLM_CACHE_ROOT
  --dry-run             Print resolved environment and command without executing
  --allow-non-512k      Allow non-524288 max_model_len (not for PR benchmarks)
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    --tokenizer) TOKENIZER_PATH="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --gmu) GPU_MEM_UTIL="$2"; shift 2 ;;
    --cache-base) CACHE_BASE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --allow-non-512k) ALLOW_NON_512K=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$MAX_MODEL_LEN" != "524288" && "$ALLOW_NON_512K" != "1" ]]; then
  echo "ERROR: PR benchmarks require 512K context (--max-model-len 524288), got ${MAX_MODEL_LEN}." >&2
  echo "       Pass --allow-non-512k only for non-PR diagnostics." >&2
  exit 2
fi

# Reset all 4 Batch 1 opt-in flags to their upstream defaults first so no stale
# shell exports leak across profiles.
export VLLM_NEURON_ERGO_TKG_DGE="auto"
export VLLM_NEURON_ERGO_TKG_NBUF="6"
export VLLM_NEURON_ERGO_FUSED_POST_FFN="0"
export VLLM_NEURON_ERGO_FUSED_ROUTER="0"
export VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK="256"

case "$PROFILE" in
  baseline)
    ;;
  dge_hw2)
    export VLLM_NEURON_ERGO_TKG_DGE="hw2"
    ;;
  k1b_post_ffn)
    export VLLM_NEURON_ERGO_FUSED_POST_FFN="1"
    ;;
  k1_fused_router)
    export VLLM_NEURON_ERGO_FUSED_ROUTER="1"
    ;;
  k4_cte_b128)
    export VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK="auto"
    ;;
  k4_cte_b128_force)
    export VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK="128"
    ;;
  batch1_all)
    export VLLM_NEURON_ERGO_TKG_DGE="hw2"
    export VLLM_NEURON_ERGO_FUSED_POST_FFN="1"
    export VLLM_NEURON_ERGO_FUSED_ROUTER="1"
    export VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK="auto"
    ;;
  *)
    echo "ERROR: unknown profile '${PROFILE}'" >&2
    usage >&2
    exit 2
    ;;
esac

# Mandatory Neuron SDK 2.34 / vLLM 0.32 environment for Ergo on trn2.48xlarge.
export NEURON_SKIP_EFA_AFFINITY=1
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-7200}"
export NEURON_LIBTORCH_COMPILATION_TIMEOUT="${NEURON_LIBTORCH_COMPILATION_TIMEOUT:-14400}"
export VLLM_SERVER_DEV_MODE=1
export VLLM_CACHE_ROOT="${CACHE_BASE}/${PROFILE}"

if [[ -n "$SHARD_CACHE" ]]; then
  export VLLM_NEURON_ERGO_SHARD_CACHE="$SHARD_CACHE"
fi

ADDITIONAL_CONFIG='{
  "neuron_config": {
    "on_device_sampling_config": {},
    "num_batched_tokens_buckets": [2048],
    "kv_segment_size_buckets": [2048],
    "num_seqs_buckets": [1, 2, 4, 8, 16, 32],
    "decode_context_length_buckets": [65536, 262144],
    "kv_cache_overcommit": true
  }
}'
ADDITIONAL_CONFIG_COMPACT="$(printf '%s' "$ADDITIONAL_CONFIG" | tr -d '\n' | sed -E 's/[[:space:]]+/ /g')"

CMD=(
  vllm serve "$MODEL_PATH"
  --tokenizer "$TOKENIZER_PATH"
  --served-model-name "$SERVED_MODEL_NAME"
  --tensor-parallel-size 64
  --decode-context-parallel-size 8
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --max-num-seqs "$MAX_NUM_SEQS"
  --enable-chunked-prefill
  --enable-prefix-caching
  --kv-cache-dtype auto
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --additional-config "$ADDITIONAL_CONFIG_COMPACT"
  --port "$PORT"
)

echo "=== Ergo Batch 1 Server Config ==="
echo "PROFILE=${PROFILE}"
echo "MAX_MODEL_LEN=${MAX_MODEL_LEN}"
echo "VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT}"
echo "NEURON_LOGICAL_NC_CONFIG=${NEURON_LOGICAL_NC_CONFIG}"
echo "VLLM_NEURON_ERGO_TKG_DGE=${VLLM_NEURON_ERGO_TKG_DGE}"
echo "VLLM_NEURON_ERGO_TKG_NBUF=${VLLM_NEURON_ERGO_TKG_NBUF}"
echo "VLLM_NEURON_ERGO_FUSED_POST_FFN=${VLLM_NEURON_ERGO_FUSED_POST_FFN}"
echo "VLLM_NEURON_ERGO_FUSED_ROUTER=${VLLM_NEURON_ERGO_FUSED_ROUTER}"
echo "VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK=${VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK}"
echo "COMMAND:"
printf '  '
printf '%q ' "${CMD[@]}"
echo

if [[ "$DRY_RUN" == "1" ]]; then
  exit 0
fi

mkdir -p "$VLLM_CACHE_ROOT"
exec "${CMD[@]}"
