# SPDX-License-Identifier: Apache-2.0
"""Rigorous unit + adversarial property tests for Opt 2:
Context- & P90-aware DSpark Row Planner v2 (`VLLM_NEURON_DSPARK_ROWS_PLANNER_V2`)
and useless small-row NEFF pruning (`VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ`).
"""

from __future__ import annotations

import math
import random
from types import SimpleNamespace

import numpy as np
import pytest

from vllm_neuron.vllm.core.scheduler import NeuronScheduler
from vllm_neuron.vllm.inductor_cache import build_fingerprint_inputs
from vllm_neuron.vllm.spec_decode import dspark_rows
from vllm_neuron.vllm.worker.dspark_rows_runner import DSparkRowsRunnerMixin


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeRowsRunner(DSparkRowsRunnerMixin):
    def __init__(self, buckets, max_num_seqs, k=7, rows_cfg=(32, 64, 128)):
        self._rows_k_val = k
        self._rows_cfg_val = tuple(rows_cfg)
        self.neuron_config = SimpleNamespace(num_seqs_buckets=list(buckets))
        self.vllm_config = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
            speculative_config=SimpleNamespace(method="dspark", num_speculative_tokens=k),
            additional_config={
                "neuron_config": {
                    "num_seqs_buckets": list(buckets),
                }
            },
        )
        self._rows_step = None

    def _rows_graphs_cfg(self) -> tuple[int, ...]:
        return self._rows_cfg_val

    def _rows_k(self) -> int:
        return self._rows_k_val


def _make_fake_scheduler(
    *,
    num_seqs_buckets=(8, 16),
    rows_graphs=(32, 64, 128),
    num_spec_tokens=7,
    decode_ctx_buckets=(65536, 262144),
    decode_grid_buckets=None,
    max_model_len=524288,
):
    sched = NeuronScheduler.__new__(NeuronScheduler)
    sched.num_seqs_buckets = list(num_seqs_buckets)
    sched._rows_graphs = tuple(rows_graphs)
    sched.num_spec_tokens = num_spec_tokens
    sched.max_model_len = max_model_len
    sched._decode_ctx_buckets = tuple(sorted(decode_ctx_buckets))
    grid_map = {}
    for pair in decode_grid_buckets or ():
        b_i, c_i = int(pair[0]), int(pair[1])
        grid_map[b_i] = tuple(sorted(set(grid_map.get(b_i, ())) | {c_i}))
    sched._decode_grid_ctx_by_bucket = grid_map
    sched._rows_clock = 0
    sched.rows_stats = {"spec_steps": 0, "plain_steps": 0, "plain_rows": 0}
    sched._rows_cut = []
    sched._rows_graph_time_ema = {}
    sched._pending_step_rows_graph = {}
    sched._last_planned_rows_graph = None
    sched.running = []
    sched._clock = lambda: 100.0
    sched._is_prefill_request = lambda r: False
    return sched


def _make_req(req_id: str, computed: int, drafts: int = 7, out_toks: int = 20, conf=None, acc_ema=None):
    r = SimpleNamespace(
        request_id=req_id,
        num_computed_tokens=computed,
        num_output_tokens=out_toks,
        spec_token_ids=list(range(1, drafts + 1)),
        _dspark_conf=conf,
        _dspark_acc_ema=acc_ema,
        _dspark_decode_started_at=98.0,
    )
    return r


# ---------------------------------------------------------------------------
# 1. Default-OFF & Env Parsing Tests
# ---------------------------------------------------------------------------


def test_opt2_flags_default_off_and_validation(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_DSPARK_ROWS_PLANNER_V2", raising=False)
    monkeypatch.delenv("VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ", raising=False)
    assert dspark_rows.is_planner_v2_enabled() is False
    assert dspark_rows.rows_min_per_req() == 0

    for truthy in ("1", "true", "TRUE", "yes", "on", "2"):
        assert dspark_rows.is_planner_v2_enabled({"VLLM_NEURON_DSPARK_ROWS_PLANNER_V2": truthy}) is True
    for falsy in ("", "0", "false", "no", "off", "garbage"):
        assert dspark_rows.is_planner_v2_enabled({"VLLM_NEURON_DSPARK_ROWS_PLANNER_V2": falsy}) is False

    assert dspark_rows.rows_min_per_req({"VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ": ""}) == 0
    assert dspark_rows.rows_min_per_req({"VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ": "3"}) == 3
    assert dspark_rows.rows_min_per_req({"VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ": "999"}) == dspark_rows.MAX_ROWS

    with pytest.raises(ValueError):
        dspark_rows.rows_min_per_req({"VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ": "-1"})
    with pytest.raises(ValueError):
        dspark_rows.rows_min_per_req({"VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ": "abc"})


def test_default_off_preserves_exact_legacy_reachable_and_plans():
    graphs = (32, 64, 128)
    buckets = (1, 2, 4, 8, 16, 32)
    assert dspark_rows.reachable_graphs(7, graphs, buckets, 32) == [
        (1, 32),
        (2, 32),
        (4, 32),
        (8, 32),
        (8, 64),
        (16, 32),
        (16, 64),
        (16, 128),
        (32, 64),
        (32, 128),
    ]
    # Legacy confidence planner returns None when all eff_caps == 0
    plan = dspark_rows.plan_step_confidence(
        [7] * 8,
        [[0.05] * 7] * 8,
        7,
        graphs,
        (8, 16),
        min_prob=0.15,
        planner_v2=False,
        min_drafts_per_req=0,
    )
    assert plan is None


# ---------------------------------------------------------------------------
# 2. Useless Small-Row NEFF Pruning
# ---------------------------------------------------------------------------


def test_min_per_req_prunes_b12_and_b16_32row_neffs():
    # With B=[8, 12, 16], rows=(32, 64, 128), K=7, share_pad=True, min_per_req=3:
    # (12, 32) and (16, 32) are deadweight K=1 NEFFs and must be pruned!
    pairs_off = dspark_rows.reachable_graphs(7, (32, 64, 128), (8, 12, 16), 16, share_pad_row=True, min_drafts_per_req=0)
    assert (12, 32) in pairs_off
    assert (16, 32) in pairs_off

    pairs_on = dspark_rows.reachable_graphs(7, (32, 64, 128), (8, 12, 16), 16, share_pad_row=True, min_drafts_per_req=3)
    assert (12, 32) not in pairs_on
    assert (16, 32) not in pairs_on
    assert pairs_on == [(8, 32), (8, 64), (12, 64), (12, 128), (16, 64), (16, 128)]

    # With B=[8, 16]: (16, 32) is pruned, (8, 32) stays for B=8!
    pairs_b8_16 = dspark_rows.reachable_graphs(7, (32, 64, 128), (8, 16), 16, share_pad_row=True, min_drafts_per_req=3)
    assert pairs_b8_16 == [(8, 32), (8, 64), (16, 64), (16, 128)]


# ---------------------------------------------------------------------------
# 3. Exhaustive Reachability Closure Property Test (Adversarial)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("buckets", [(8, 16), (8, 12, 16), (8, 24), (1, 4, 8, 16), (16,), (24,)])
@pytest.mark.parametrize("graphs", [(32, 64), (32, 64, 128)])
@pytest.mark.parametrize("k", [1, 3, 7])
@pytest.mark.parametrize("share_pad", [False, True])
@pytest.mark.parametrize("min_per_req", [0, 1, 2, 3, 4, 7])
def test_exhaustive_reachability_closure_and_runner_parity(
    monkeypatch, buckets, graphs, k, share_pad, min_per_req
):
    """CRITICAL INVARIANT: Every (padded_reqs, graph_rows) selected by plan_step,
    plan_step_confidence (v1 & v2), AND DSparkRowsRunnerMixin._rows_plan_step MUST be in
    reachable_graphs(...), AND the runner MUST dispatch the EXACT same graph_rows planned by
    the scheduler (zero uncompiled NEFF dispatch and zero EMA misattribution).
    """
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", ",".join(str(g) for g in graphs))
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SHARE_PAD", "1" if share_pad else "0")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ", str(min_per_req))
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC", "1")

    max_n = max(buckets)
    reachable = set(
        dspark_rows.reachable_graphs(
            k, graphs, buckets, max_n, share_pad_row=share_pad, min_drafts_per_req=min_per_req
        )
    )
    runner = _FakeRowsRunner(buckets=buckets, max_num_seqs=max_n, k=k, rows_cfg=graphs)
    assert set(runner._rows_graph_pairs(buckets, max_n)) == reachable

    rng = random.Random((buckets, graphs, k, share_pad, min_per_req).__hash__() & 0xFFFFFFFF)
    # Sample representative n values across every bucket boundary
    sample_ns = sorted(
        set(
            [1, max_n]
            + [b for b in buckets if 1 <= b <= max_n]
            + [b + 1 for b in buckets if 1 <= b + 1 <= max_n]
            + [b - 1 for b in buckets if 1 <= b - 1 <= max_n]
        )
    )

    for n in sample_ns:
        padded = dspark_rows.padded_requests(n, buckets)
        avail_cases = [
            [1] + [0] * (n - 1),
            [1] * n,
            [min(2, k)] * n,
            [k] * n,
            [rng.randint(0, k) for _ in range(n)],
        ]
        conf_cases = [
            [None] * n,
            [[0.05] * k for _ in range(n)],
            [[0.55] * k for _ in range(n)],
            [[0.95] * k for _ in range(n)],
            [[float("nan"), 0.8] + [0.4] * max(0, k - 2) for _ in range(n)],
        ]
        for avail in avail_cases:
            # (a) plan_step
            p_std = dspark_rows.plan_step(
                avail, k, graphs, buckets, share_pad_row=share_pad, min_drafts_per_req=min_per_req
            )
            if p_std is not None:
                assert (p_std.padded_reqs, p_std.graph_rows) in reachable
                actual = np.asarray([1 + d for d in p_std.drafts], dtype=np.int64)
                layout = runner._rows_plan_step(actual, p_std.padded_reqs, True, False, is_decode=True)
                assert layout is not None
                assert layout.graph_rows == p_std.graph_rows
                assert (layout.padded_reqs, layout.graph_rows) in reachable

            # (b) plan_step_confidence (both v1 and v2)
            for pv2 in (False, True):
                for confs in conf_cases:
                    p_conf = dspark_rows.plan_step_confidence(
                        avail,
                        confs,
                        k,
                        graphs,
                        buckets,
                        min_prob=0.18,
                        share_pad_row=share_pad,
                        planner_v2=pv2,
                        min_drafts_per_req=min_per_req,
                    )
                    if p_conf is not None:
                        assert (p_conf.padded_reqs, p_conf.graph_rows) in reachable
                        actual = np.asarray([1 + d for d in p_conf.drafts], dtype=np.int64)
                        layout = runner._rows_plan_step(
                            actual, p_conf.padded_reqs, True, False, is_decode=True
                        )
                        assert layout is not None
                        assert (layout.padded_reqs, layout.graph_rows) in reachable
                        if pv2:
                            # Under planner_v2, runner MUST match planned graph_rows identically
                            assert layout.graph_rows == p_conf.graph_rows

        # (c) 0-draft decode step under DSPARK_ROWS_SKIP_NO_SPEC=1 must also land in reachable!
        if runner._rows_graphs_for_bucket(padded):
            zero_actual = np.ones(n, dtype=np.int64)
            layout0 = runner._rows_plan_step(zero_actual, padded, False, False, is_decode=True)
            assert layout0 is not None
            assert (layout0.padded_reqs, layout0.graph_rows) in reachable


# ---------------------------------------------------------------------------
# 4. Planner v2 Algorithmic Behavior Tests
# ---------------------------------------------------------------------------


def test_planner_v2_zero_waste_slack_fill_strictly_improves_expected_tokens():
    # n=8, padded=8, graphs=(32, 64), K=7.
    # Suppose confidence head gives [0.7, 0.4, 0.3, 0.3, 0.3, 0.3, 0.3]:
    # S = [0.70, 0.28, 0.084, 0.0252, ...]. With min_prob=0.18, eff_caps=[2]*8 -> only 16 drafts (24 rows).
    # Legacy leaves 32 - 24 = 8 already-paid rows empty!
    # Planner v2 fills those 8 paid rows with extra drafts (zero extra latency!).
    confs = [[0.7, 0.4, 0.3, 0.3, 0.3, 0.3, 0.3]] * 8
    p_v1 = dspark_rows.plan_step_confidence(
        [7] * 8, confs, 7, (32, 64), (8,), min_prob=0.18, planner_v2=False
    )
    p_v2 = dspark_rows.plan_step_confidence(
        [7] * 8, confs, 7, (32, 64), (8,), min_prob=0.18, planner_v2=True
    )
    assert p_v1 is not None and p_v2 is not None
    assert p_v1.graph_rows == 32
    assert sum(p_v1.drafts) == 16  # 8 paid rows wasted
    assert p_v2.graph_rows == 32
    assert sum(p_v2.drafts) == 24  # all 24 paid draft rows utilized!


def test_planner_v2_unblocks_rows_128_when_eff_caps_fit_in_64():
    # n=16, padded=16, graphs=(64, 128), K=7.
    # S_0=0.80, S_1=0.64, S_2=0.512, S_3=0.179 (< 0.18), S_4=0.17, S_5=0.16, S_6=0.15
    # eff_caps = [3]*16 (sum=48 -> fits in 64-row graph: 16 + 48 = 64).
    # Legacy hits `if all(drafts[i] >= eff_caps[i]): break` at g=64 and NEVER evaluates g=128!
    # Planner v2 evaluates g=128; if g=128 is only 6% slower (e.g. 0.212s vs 0.200s) and yields
    # +0.65 expected tokens/req (+22%), v2 MUST choose g=128!
    c_vec = [0.80, 0.80, 0.80, 0.35, 0.95, 0.95, 0.95]
    confs = [c_vec] * 16
    costs = {64: 0.200, 128: 0.212}

    p_v1 = dspark_rows.plan_step_confidence(
        [7] * 16, confs, 7, (32, 64, 128), (8, 16), graph_costs=costs, min_prob=0.18, planner_v2=False
    )
    p_v2 = dspark_rows.plan_step_confidence(
        [7] * 16, confs, 7, (32, 64, 128), (8, 16), graph_costs=costs, min_prob=0.18, planner_v2=True
    )
    assert p_v1 is not None and p_v1.graph_rows == 64
    assert p_v2 is not None and p_v2.graph_rows == 128
    assert p_v2.drafts == (7,) * 16


def test_planner_v2_survives_transient_low_confidence_dip():
    # All requests momentarily report c_0 = 0.05 < min_prob=0.18.
    # Legacy returns None (dropping to plain decode); v2 never returns None while sum(caps) > 0.
    confs = [[0.05] * 7] * 12
    p_v1 = dspark_rows.plan_step_confidence(
        [7] * 12, confs, 7, (32, 64, 128), (8, 12, 16), min_prob=0.18, planner_v2=False
    )
    p_v2 = dspark_rows.plan_step_confidence(
        [7] * 12, confs, 7, (32, 64, 128), (8, 12, 16), min_prob=0.18, planner_v2=True, min_drafts_per_req=3
    )
    assert p_v1 is None
    assert p_v2 is not None
    assert p_v2.graph_rows >= 64
    assert sum(p_v2.drafts) > 0


def test_planner_v2_context_bucketed_ema_isolation_in_scheduler(monkeypatch):
    """524K measured EMA for (16, 128) must NOT poison 262K decisions, and grid-specific
    context buckets must map (16, len=30K) -> ctx_bucket=262144 when decode_grid_buckets omits (16, 65K).
    """
    monkeypatch.setenv("VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE", "1")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_PLANNER_V2", "1")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ", "3")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SHARE_PAD", "1")

    sched = _make_fake_scheduler(
        num_seqs_buckets=(8, 16),
        rows_graphs=(32, 64, 128),
        decode_ctx_buckets=(65536, 262144),
        decode_grid_buckets=[[8, 65536], [8, 262144], [8, 524288], [16, 262144], [16, 524288]],
        max_model_len=524288,
    )
    # Seed 524K with a steep cost for rows=128 (so 524K prefers rows=64),
    # and seed 262K with a flat cost for rows=128 (so 262K prefers rows=128).
    sched._rows_graph_time_ema = {
        (16, 64, 524288): 0.250,
        (16, 128, 524288): 0.500,  # 2x slower at 524K -> pick 64
        (16, 64, 262144): 0.200,
        (16, 128, 262144): 0.210,  # +5% at 262K -> pick 128
    }

    # Case A: 16 requests at len=30K -> grid bucket for B=16 maps to 262144 -> MUST pick 128!
    sched.running = [_make_req(f"r{i}", computed=30_000, conf=[0.85] * 7) for i in range(16)]
    sched._share_verify_rows()
    assert sched._last_planned_rows_graph == (16, 128, 262144)
    assert all(len(r.spec_token_ids) == 7 for r in sched.running)

    # Case B: 16 requests with one at len=400K -> maps to 524288 -> MUST pick 64!
    sched.running = [_make_req(f"r{i}", computed=400_000 if i == 0 else 30_000, conf=[0.85] * 7) for i in range(16)]
    sched._share_verify_rows()
    assert sched._last_planned_rows_graph == (16, 64, 524288)
    assert sum(len(r.spec_token_ids) for r in sched.running) == 48  # 64 - 16


# ---------------------------------------------------------------------------
# 5. Compile Cache Fingerprint Tests
# ---------------------------------------------------------------------------


def test_inductor_cache_fingerprint_min_per_req_vs_planner_v2(monkeypatch):
    cfg = SimpleNamespace(
        compute_hash=lambda: "fakehash",
        model_config=SimpleNamespace(model="ergo", revision="main", dtype="bfloat16", max_model_len=524288),
        parallel_config=SimpleNamespace(tensor_parallel_size=64, decode_context_parallel_size=8),
        cache_config=SimpleNamespace(block_size=256, cache_dtype="fp8_e4m3", gpu_memory_utilization=0.72),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=2048),
        speculative_config=SimpleNamespace(method="dspark", model="ergo-dspark", num_speculative_tokens=7),
        additional_config={"neuron_config": {}},
        kv_transfer_config=None,
    )
    ncfg = SimpleNamespace(
        num_seqs_buckets=[8, 16],
        num_batched_tokens_buckets=[2048],
        decode_context_length_buckets=[65536, 262144],
        kv_segment_size_buckets=[2048],
    )
    monkeypatch.delenv("VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ", raising=False)
    monkeypatch.delenv("VLLM_NEURON_DSPARK_ROWS_PLANNER_V2", raising=False)
    base = build_fingerprint_inputs(cfg, ncfg)
    assert "VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ" not in base.get("model_switches", {})

    # Host-only PLANNER_V2 must NOT change compile-cache fingerprint!
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_PLANNER_V2", "1")
    with_v2 = build_fingerprint_inputs(cfg, ncfg)
    assert with_v2 == base

    # Graph-pruning MIN_PER_REQ=3 MUST change compile-cache fingerprint!
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ", "3")
    with_min = build_fingerprint_inputs(cfg, ncfg)
    assert with_min["model_switches"]["VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ"] == "3"
