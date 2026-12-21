#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run reproducible GSM8K (reasoning-off) accuracy parity against a live 512K Ergo server.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PROFILE=""
SERVER_URL="${ERGO_SERVER_URL:-http://127.0.0.1:8000}"
SERVED_MODEL="${ERGO_SERVED_MODEL_NAME:-ergo}"
LIMIT="${GSM8K_LIMIT:-}"
CONCURRENCY="${GSM8K_CONCURRENCY:-16}"
DATASET_JSONL="${GSM8K_DATASET_JSONL:-}"
OUT_ROOT="${GSM8K_OUT_ROOT:-${REPO_ROOT}/artifacts/ergo-batch1/gsm8k}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: run_gsm8k_parity.sh --profile NAME [OPTIONS]

Options:
  --profile NAME          Profile label (e.g. baseline, dge_hw2, batch1_all) [REQUIRED]
  --url URL               Live server URL (default: http://127.0.0.1:8000)
  --model NAME            Served model name (default: ergo)
  --limit N               Quick subset size (omit for full 1,319 GSM8K test split)
  --concurrency N         Concurrent requests (default: 16)
  --dataset-jsonl PATH    Optional local GSM8K JSONL (else loads openai/gsm8k via datasets)
  --out-root DIR          Output root directory
  --dry-run               Print planned command without executing
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --url) SERVER_URL="$2"; shift 2 ;;
    --model) SERVED_MODEL="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    --dataset-jsonl) DATASET_JSONL="$2"; shift 2 ;;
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

COMMIT_SHORT="$(git -C "$REPO_ROOT" rev-parse --short HEAD)"
OUT_DIR="${OUT_ROOT}/${COMMIT_SHORT}/${PROFILE}"

CMD=(
  python3 "${SCRIPT_DIR}/eval_gsm8k_openai.py"
  --url "$SERVER_URL"
  --model "$SERVED_MODEL"
  --profile "$PROFILE"
  --concurrency "$CONCURRENCY"
  --expect-max-model-len 524288
  --out-dir "$OUT_DIR"
)
if [[ -n "$LIMIT" ]]; then
  CMD+=(--limit "$LIMIT")
fi
if [[ -n "$DATASET_JSONL" ]]; then
  CMD+=(--dataset-jsonl "$DATASET_JSONL")
fi

echo "=== GSM8K 512K Parity Run ==="
echo "OUT_DIR=${OUT_DIR}"
printf '  '
printf '%q ' "${CMD[@]}"
echo

if [[ "$DRY_RUN" == "1" ]]; then
  exit 0
fi

exec "${CMD[@]}"
