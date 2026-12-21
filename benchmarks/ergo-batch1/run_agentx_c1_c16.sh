#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run 512K AgentX C1 / C16 (and optional C4) benchmarks against a live Ergo vLLM 0.32 server,
# verify runtime max_model_len == 524288 from /v1/models, preserve raw profile_export.jsonl
# tagged by commit/profile/concurrency, and score with benchmarks/agentx/score.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PROFILE=""
SERVER_URL="${ERGO_SERVER_URL:-http://127.0.0.1:8000}"
SERVED_MODEL="${ERGO_SERVED_MODEL_NAME:-ergo}"
TOKENIZER_PATH="${ERGO_TOKENIZER_PATH:-/nvme/ergo-tok}"
DATASET="${AGENTX_DATASET:-semianalysis_cc_traces_weka_062126}"
MAX_CONTEXT_LENGTH="${AGENTX_MAX_CONTEXT_LENGTH:-524288}"
CONCURRENCIES="${AGENTX_CONCURRENCIES:-1 16}"
WARMUP_PER_LANE="${AGENTX_WARMUP_PER_LANE:-1}"
CLIENT_CPUS="${AGENTX_CLIENT_CPUS:-144-191}"
CHIPS="${AGENTX_CHIPS:-16}"
OUT_ROOT="${AGENTX_OUT_ROOT:-${REPO_ROOT}/artifacts/ergo-batch1/agentx}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: run_agentx_c1_c16.sh --profile NAME [OPTIONS]

Options:
  --profile NAME           Profile label (e.g. baseline, dge_hw2, k1b_post_ffn,
                           k1_fused_router, k4_cte_b128, batch1_all) [REQUIRED]
  --url URL                Live server URL (default: http://127.0.0.1:8000)
  --model NAME             Served model name (default: ergo)
  --tokenizer PATH         Patched fast tokenizer path (default: /nvme/ergo-tok)
  --concurrencies "LIST"   Space-separated concurrencies (default: "1 16")
  --include-c4             Shorthand for --concurrencies "1 4 16" (tracks PR #27 C4 regression)
  --warmup-per-lane N      --warmup-requests-per-lane value (default: 1)
  --out-root DIR           Root directory for raw profile_export.jsonl artifacts
  --dry-run                Print planned commands and artifact paths without calling server
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --url) SERVER_URL="$2"; shift 2 ;;
    --model) SERVED_MODEL="$2"; shift 2 ;;
    --tokenizer) TOKENIZER_PATH="$2"; shift 2 ;;
    --concurrencies) CONCURRENCIES="$2"; shift 2 ;;
    --include-c4) CONCURRENCIES="1 4 16"; shift ;;
    --warmup-per-lane) WARMUP_PER_LANE="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$PROFILE" ]]; then
  echo "ERROR: --profile is required." >&2
  usage >&2
  exit 2
fi

if [[ "$MAX_CONTEXT_LENGTH" != "524288" ]]; then
  echo "ERROR: PR benchmarks require 512K context (AGENTX_MAX_CONTEXT_LENGTH=524288), got ${MAX_CONTEXT_LENGTH}." >&2
  exit 2
fi

COMMIT_SHA="$(git -C "$REPO_ROOT" rev-parse HEAD)"
COMMIT_SHORT="$(git -C "$REPO_ROOT" rev-parse --short HEAD)"
BRANCH_NAME="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD)"
DIRTY_FLAG="$(git -C "$REPO_ROOT" status --porcelain | wc -l | tr -d ' ')"

BASE_OUT="${OUT_ROOT}/${COMMIT_SHORT}/${PROFILE}"

echo "=== AgentX 512K Benchmark Plan ==="
echo "COMMIT=${COMMIT_SHA} (branch=${BRANCH_NAME}, dirty_files=${DIRTY_FLAG})"
echo "PROFILE=${PROFILE}"
echo "SERVER_URL=${SERVER_URL}  MODEL=${SERVED_MODEL}"
echo "MAX_CONTEXT_LENGTH=${MAX_CONTEXT_LENGTH}"
echo "CONCURRENCIES=${CONCURRENCIES}"
echo "OUT_DIR=${BASE_OUT}"

verify_server_512k() {
  python3 - "$SERVER_URL" "$SERVED_MODEL" "$MAX_CONTEXT_LENGTH" <<'PY'
import json
import sys
import urllib.request

url, model_name, expected = sys.argv[1].rstrip("/"), sys.argv[2], int(sys.argv[3])
with urllib.request.urlopen(f"{url}/v1/models", timeout=30) as resp:
    payload = json.loads(resp.read().decode("utf-8"))
models = payload.get("data", [])
match = next((m for m in models if m.get("id") == model_name), None)
if match is None:
    ids = [m.get("id") for m in models]
    raise SystemExit(f"ERROR: model {model_name!r} not found in /v1/models: {ids}")
actual = match.get("max_model_len")
if actual != expected:
    raise SystemExit(
        f"ERROR: live server /v1/models reports max_model_len={actual}, expected {expected} (512K)!"
    )
print(f"VERIFIED /v1/models: id={model_name} max_model_len={actual}")
PY
}

if [[ "$DRY_RUN" != "1" ]]; then
  verify_server_512k
fi

for C in $CONCURRENCIES; do
  RUN_DIR="${BASE_OUT}/c${C}"
  RAW_DIR="${RUN_DIR}/raw_artifacts"
  AGENTX_CMD=(
    taskset -c "$CLIENT_CPUS" agentx profile
    --url "$SERVER_URL"
    --endpoint /v1/chat/completions
    --model "$SERVED_MODEL"
    --tokenizer "$TOKENIZER_PATH"
    --max-context-length "$MAX_CONTEXT_LENGTH"
    --concurrency "$C"
    --warmup-requests-per-lane "$WARMUP_PER_LANE"
    --public-dataset "$DATASET"
    --output-artifact-dir "$RAW_DIR"
  )

  echo ""
  echo "--- Concurrency C${C} -> ${RUN_DIR} ---"
  printf '  '
  printf '%q ' "${AGENTX_CMD[@]}"
  echo
  echo "  Expected raw export: ${RUN_DIR}/profile_export.jsonl"
  echo "  Score command: python3 -I ${REPO_ROOT}/benchmarks/agentx/score.py ${RUN_DIR} --chips ${CHIPS} --label ${PROFILE}-c${C}"

  if [[ "$DRY_RUN" == "1" ]]; then
    continue
  fi

  mkdir -p "$RAW_DIR"

  # Reset server prefix cache between concurrency points so runs are independent.
  curl -fsS -X POST "${SERVER_URL%/}/reset_prefix_cache" >/dev/null

  START_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  "${AGENTX_CMD[@]}" 2>&1 | tee "${RUN_DIR}/agentx_client.log"
  END_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

  # Locate and preserve raw profile_export.jsonl at a deterministic top-level path.
  FOUND_EXPORT="$(find "$RAW_DIR" -name 'profile_export.jsonl' -type f | head -n 1 || true)"
  if [[ -z "$FOUND_EXPORT" || ! -s "$FOUND_EXPORT" ]]; then
    echo "ERROR: raw profile_export.jsonl not found under ${RAW_DIR}" >&2
    exit 1
  fi
  cp -f "$FOUND_EXPORT" "${RUN_DIR}/profile_export.jsonl"

  # Record full provenance metadata alongside raw profile_export.jsonl.
  python3 - "$RUN_DIR/run_meta.json" "$COMMIT_SHA" "$BRANCH_NAME" "$DIRTY_FLAG" "$PROFILE" "$C" \
    "$SERVER_URL" "$SERVED_MODEL" "$MAX_CONTEXT_LENGTH" "$DATASET" "$WARMUP_PER_LANE" \
    "$START_UTC" "$END_UTC" "$FOUND_EXPORT" <<'PY'
import json
import os
import sys

(
    out_path, commit_sha, branch, dirty, profile, conc, server_url, model,
    max_ctx, dataset, warmup, start_utc, end_utc, raw_src,
) = sys.argv[1:]
neuron_env = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("VLLM_NEURON_", "NEURON_"))}
meta = {
    "commit_sha": commit_sha,
    "branch": branch,
    "dirty_files": int(dirty),
    "profile": profile,
    "concurrency": int(conc),
    "server_url": server_url,
    "served_model": model,
    "verified_max_model_len": int(max_ctx),
    "client_max_context_length": int(max_ctx),
    "dataset": dataset,
    "warmup_requests_per_lane": int(warmup),
    "started_utc": start_utc,
    "finished_utc": end_utc,
    "raw_profile_export_source": raw_src,
    "raw_profile_export_path": "profile_export.jsonl",
    "client_neuron_env": neuron_env,
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
    f.write("\n")
PY

  python3 -I "${REPO_ROOT}/benchmarks/agentx/score.py" "${RUN_DIR}" --chips "$CHIPS" --label "${PROFILE}-c${C}" \
    | tee "${RUN_DIR}/score.txt"
done
