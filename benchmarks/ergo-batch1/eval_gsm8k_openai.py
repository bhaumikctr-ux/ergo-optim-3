#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproducible GSM8K accuracy-parity evaluator (reasoning off) against an OpenAI-compatible vLLM server.

Uses the same prompt instruction and ``#### <number>`` answer extractor as
``contrib/models/ergo/test/integration/test_model.py``, verifies the live server's
``max_model_len`` via ``/v1/models``, and records both per-question predictions and
a summary JSON suitable for baseline-vs-candidate parity checks.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

GSM8K_INSTRUCTION = (
    "Solve the problem. Write the final answer as a number on the last line, in the form: #### <number>"
)


def extract_final_number(text: str) -> str | None:
    matches = re.findall(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not matches:
        return None
    val = matches[-1].replace(",", "").strip()
    try:
        f = float(val)
        return str(int(f)) if f.is_integer() else str(f)
    except ValueError:
        return val


def load_gsm8k(dataset_jsonl: str | None, limit: int | None) -> list[dict]:
    rows: list[dict] = []
    if dataset_jsonl:
        with open(dataset_jsonl, encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                ans = obj.get("gold") or extract_final_number(obj.get("answer", ""))
                rows.append({"id": idx, "question": obj["question"], "gold": ans})
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise SystemExit(
                "ERROR: install `datasets` or pass --dataset-jsonl <path> containing GSM8K test questions."
            ) from exc
        ds = load_dataset("openai/gsm8k", "main", split="test")
        for idx, obj in enumerate(ds):
            rows.append(
                {
                    "id": idx,
                    "question": obj["question"],
                    "gold": extract_final_number(obj["answer"]),
                }
            )
    if limit is not None and limit > 0:
        rows = rows[:limit]
    return rows


def verify_server_model(url: str, model_name: str, expected_max_len: int | None) -> int | None:
    req = urllib.request.Request(f"{url.rstrip('/')}/v1/models", method="GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    models = payload.get("data", [])
    match = next((m for m in models if m.get("id") == model_name), None)
    if match is None:
        raise SystemExit(f"ERROR: model {model_name!r} not in /v1/models: {[m.get('id') for m in models]}")
    actual = match.get("max_model_len")
    if expected_max_len is not None and actual != expected_max_len:
        raise SystemExit(
            f"ERROR: server /v1/models reports max_model_len={actual}, expected {expected_max_len}"
        )
    return actual


def eval_one(url: str, model: str, row: dict, max_tokens: int, timeout: int) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": f"{row['question']}\n\n{GSM8K_INSTRUCTION}"}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        choice = out["choices"][0]
        text = (choice["message"].get("content") or "").strip()
        finish_reason = choice.get("finish_reason")
        pred = extract_final_number(text)
        return {
            "id": row["id"],
            "gold": row["gold"],
            "pred": pred,
            "correct": (pred is not None and pred == row["gold"]),
            "finish_reason": finish_reason,
            "truncated": finish_reason == "length",
            "error": None,
            "latency_s": round(dt, 4),
            "text": text,
        }
    except Exception as exc:
        dt = time.perf_counter() - t0
        return {
            "id": row["id"],
            "gold": row["gold"],
            "pred": None,
            "correct": False,
            "finish_reason": None,
            "truncated": False,
            "error": f"{type(exc).__name__}: {exc}",
            "latency_s": round(dt, 4),
            "text": "",
        }


def compare_runs(base_path: str, cand_path: str) -> int:
    with open(base_path, encoding="utf-8") as f:
        base = json.load(f)
    with open(cand_path, encoding="utf-8") as f:
        cand = json.load(f)
    if base["total"] != cand["total"]:
        print(f"WARNING: sample counts differ: baseline={base['total']} vs candidate={cand['total']}")
    delta_pp = (cand["accuracy"] - base["accuracy"]) * 100.0
    print("=== GSM8K Accuracy Parity Comparison ===")
    print(
        f"Baseline ({base.get('profile')} @ {base.get('commit_sha', '?')[:8]}): "
        f"{base['correct']}/{base['total']} ({base['accuracy'] * 100:.2f}%, err={base['errors']}, trunc={base['truncations']})"
    )
    print(
        f"Candidate ({cand.get('profile')} @ {cand.get('commit_sha', '?')[:8]}): "
        f"{cand['correct']}/{cand['total']} ({cand['accuracy'] * 100:.2f}%, err={cand['errors']}, trunc={cand['truncations']})"
    )
    print(f"Delta: {delta_pp:+.2f} pp ({cand['correct'] - base['correct']:+d} questions)")

    base_preds_path = Path(base_path).with_name("predictions.jsonl")
    cand_preds_path = Path(cand_path).with_name("predictions.jsonl")
    if base_preds_path.exists() and cand_preds_path.exists():
        b_rows = {r["id"]: r for r in (json.loads(l) for l in base_preds_path.read_text(encoding="utf-8").splitlines() if l.strip())}
        c_rows = {r["id"]: r for r in (json.loads(l) for l in cand_preds_path.read_text(encoding="utf-8").splitlines() if l.strip())}
        shared = sorted(set(b_rows) & set(c_rows))
        gained = sum(1 for i in shared if not b_rows[i]["correct"] and c_rows[i]["correct"])
        lost = sum(1 for i in shared if b_rows[i]["correct"] and not c_rows[i]["correct"])
        exact = sum(1 for i in shared if b_rows[i]["text"] == c_rows[i]["text"])
        print(f"Shared {len(shared)}: gained={gained}, lost={lost}, exact_text_match={exact}/{len(shared)}")
    return 0


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description="GSM8K reasoning-off accuracy parity evaluator for Ergo.")
    ap.add_argument("--compare", nargs=2, metavar=("BASE_SUMMARY", "CAND_SUMMARY"), help="Compare two summary.json files")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="OpenAI-compatible vLLM server URL")
    ap.add_argument("--model", default="ergo", help="Served model name")
    ap.add_argument("--profile", default="unknown", help="Optimization profile label")
    ap.add_argument("--dataset-jsonl", default=None, help="Optional local GSM8K JSONL (question + answer/gold)")
    ap.add_argument("--limit", type=int, default=None, help="Evaluate only the first N questions (default: all 1,319)")
    ap.add_argument("--concurrency", type=int, default=16, help="Concurrent HTTP requests (default: 16)")
    ap.add_argument("--max-tokens", type=int, default=1024, help="Max generation tokens per question")
    ap.add_argument("--timeout", type=int, default=300, help="Per-request HTTP timeout in seconds")
    ap.add_argument("--expect-max-model-len", type=int, default=524288, help="Verify /v1/models max_model_len (0 to skip)")
    ap.add_argument("--out-dir", default="artifacts/ergo-batch1/gsm8k/run", help="Output directory")
    args = ap.parse_args()

    if args.compare:
        return compare_runs(args.compare[0], args.compare[1])

    expected_len = args.expect_max_model_len if args.expect_max_model_len > 0 else None
    actual_len = verify_server_model(args.url, args.model, expected_len)
    rows = load_gsm8k(args.dataset_jsonl, args.limit)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(eval_one, args.url, args.model, r, args.max_tokens, args.timeout) for r in rows]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    elapsed = time.perf_counter() - t0
    results.sort(key=lambda r: r["id"])

    preds_file = out_dir / "predictions.jsonl"
    with preds_file.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    errors = sum(1 for r in results if r["error"] is not None)
    truncations = sum(1 for r in results if r["truncated"])
    summary = {
        "commit_sha": git_head(),
        "profile": args.profile,
        "server_url": args.url,
        "served_model": args.model,
        "verified_max_model_len": actual_len,
        "reasoning": False,
        "total": total,
        "correct": correct,
        "accuracy": (correct / total) if total else 0.0,
        "errors": errors,
        "truncations": truncations,
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "wall_time_s": round(elapsed, 2),
        "neuron_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith(("VLLM_NEURON_", "NEURON_"))},
    }
    summary_file = out_dir / "summary.json"
    summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"GSM8K ({args.profile}, max_model_len={actual_len}): "
        f"{correct}/{total} ({summary['accuracy'] * 100:.2f}%), "
        f"errors={errors}, truncations={truncations}, wall={elapsed:.1f}s -> {summary_file}"
    )
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
