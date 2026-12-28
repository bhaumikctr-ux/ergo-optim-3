# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Optimization 1: Opportunity-Yielding, Per-Request Projected-ITL
Interleave + Risk-Gated Adaptive Prefill Sub-Chunking
(``VLLM_NEURON_INTERLEAVE_ITL_GUARD``).

Verifies:
1. Default-OFF invariants: env flags default off, and ``_interleave_decode_should_end`` /
   ``_interleave_prefill_chunk_cap`` / ``_prefill_chunk_budget`` are bit-identical to upstream.
2. Option validation (bad booleans, invalid OSL/max_steps/min_concurrency, non-DCP-aligned
   subchunk tokens) and control-file hot reload.
3. Opportunity-yielding when all mature decodes comfortably absorb a full prefill chunk.
4. Risk-deferring up to ``interleave_max_decode_steps`` when any young decode (OSL <= guard_osl)
   would cross ``decode_target_s`` (plus ``ttft_guard_on`` and ``min_decode_concurrency`` overrides).
5. P25 acceptance-length sizing (mixed high/low acceptance batch uses P25, not arithmetic mean).
6. Risk-gated adaptive prefill sub-chunking: caps budget to a compiled DCP-aligned smaller bucket
   only when a held-back young decode is at risk, preserves DSpark drafting-slot restoration,
   warns once and falls back to full chunk if no smaller compiled bucket exists, and disables
   under ``_pack > 1``.
7. Per-bucket prefill EMA tracking in ``_note_step_scheduled`` / ``_note_step_done``.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

import vllm_neuron.envs as envs
from vllm_neuron.vllm.core.scheduler import NeuronScheduler


def _base_options(**overrides):
    opts = {
        "prefill_chunks_per_decode_step": 1,
        "decode_steps_per_prefill": 1,
        "decode_target_ms": 120.0,
        "prefix_refresh_s": 0.0,
        "ttft_guard_s": 0.0,
        "ttft_guard_target_ms": 0.0,
        "waiting_order": "fcfs",
        "waiting_skip_s": 600.0,
        "prefill_pass_tokens": 0,
        "waiting_order_age_s": 0.0,
        "waiting_order_boost": 1000.0,
        "interleave_itl_guard": False,
        "interleave_itl_guard_osl": 200,
        "interleave_max_decode_steps": 24,
        "interleave_subchunk_tokens": 0,
        "interleave_min_decode_concurrency": 1,
    }
    opts.update(overrides)
    return opts


def _make_stub_scheduler(
    *,
    now: float = 100.0,
    max_num_batched_tokens: int = 2048,
    buckets: tuple[int, ...] = (512, 1024, 2048),
    dcp_stride: int = 256,
    drafting_slots: int = 0,
    pack: int = 1,
    **opt_overrides,
) -> NeuronScheduler:
    sched = object.__new__(NeuronScheduler)
    sched._dcp_stride = dcp_stride
    sched._pack = pack
    sched._rows_graphs = ()
    sched._ttft_guard_on = False
    sched._control_file = None
    sched._control_checked_at = None
    sched._control_mtime = None
    sched._subchunk_warned = False
    sched._prefill_steps_since_decode = 0
    sched._interleave_decode_steps = 0
    sched.max_decode_steps_per_prefill = 16
    sched._step_time_ema = {}
    sched._prefill_bucket_time_ema = {}
    sched._decode_tokens_ema = None
    sched._pending_step_kinds = {}
    sched._pending_step_rows_graph = {}
    sched._last_planned_rows_graph = None
    sched._rows_graph_time_ema = {}
    sched._last_output_time = None
    sched._logged_decode_steps = None
    sched._eviction_log = None
    sched._step_trace = None
    sched._resumed_prefill_end = {}
    sched._clock_now = now
    sched._clock = lambda: sched._clock_now
    sched.num_batched_tokens_buckets = list(buckets)
    sched.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=max_num_batched_tokens
    )
    sched.vllm_config = SimpleNamespace(
        speculative_config=(
            SimpleNamespace(max_num_new_slots_for_drafting=drafting_slots)
            if drafting_slots > 0
            else None
        )
    )
    sched._startup_scheduler_options = _base_options(**opt_overrides)
    sched._set_scheduler_options(sched._startup_scheduler_options)
    return sched


def _req(rid: str, *, num_output_tokens: int, first_ts: float | None, al_ema: float | None = None):
    r = SimpleNamespace(
        request_id=rid,
        num_output_tokens=num_output_tokens,
        num_prompt_tokens=1024,
        num_computed_tokens=1024 + num_output_tokens,
        num_tokens=1024 + num_output_tokens,
    )
    if first_ts is not None:
        r._itl_guard_first_tok_ts = first_ts
    if al_ema is not None:
        r._itl_guard_al_ema = al_ema
    return r


# ---------------------------------------------------------------------------
# 1. Defaults & validation
# ---------------------------------------------------------------------------


def test_env_defaults_are_off(monkeypatch):
    for key in (
        "VLLM_NEURON_INTERLEAVE_ITL_GUARD",
        "VLLM_NEURON_INTERLEAVE_ITL_GUARD_OSL",
        "VLLM_NEURON_INTERLEAVE_MAX_DECODE_STEPS",
        "VLLM_NEURON_INTERLEAVE_SUBCHUNK_TOKENS",
        "VLLM_NEURON_INTERLEAVE_MIN_DECODE_CONCURRENCY",
    ):
        monkeypatch.delenv(key, raising=False)
    assert envs.VLLM_NEURON_INTERLEAVE_ITL_GUARD is None
    assert envs.VLLM_NEURON_INTERLEAVE_ITL_GUARD_OSL is None
    assert envs.VLLM_NEURON_INTERLEAVE_MAX_DECODE_STEPS is None
    assert envs.VLLM_NEURON_INTERLEAVE_SUBCHUNK_TOKENS is None
    assert envs.VLLM_NEURON_INTERLEAVE_MIN_DECODE_CONCURRENCY is None


def test_default_off_matches_upstream_exactly():
    sched = _make_stub_scheduler(decode_target_ms=120.0, interleave_itl_guard=False)
    sched._step_time_ema = {"prefill": 1.0, "decode": 0.17}
    sched._decode_tokens_ema = 3.0
    reqs = [_req("r1", num_output_tokens=20, first_ts=99.0, al_ema=1.5)]

    expected_steps = sched._decode_steps_this_turn()
    assert expected_steps >= 1
    for step_idx in range(1, expected_steps + 2):
        sched._interleave_decode_steps = step_idx
        assert sched._interleave_decode_should_end(reqs) == (step_idx >= expected_steps)
    # Chunk cap is always None when flag is off
    assert sched._interleave_prefill_chunk_cap(True, reqs) is None


def test_option_validation_errors():
    sched = _make_stub_scheduler()
    with pytest.raises(ValueError, match="interleave_itl_guard"):
        sched._set_scheduler_options(_base_options(interleave_itl_guard="maybe"))
    with pytest.raises(ValueError, match="interleave_itl_guard_osl"):
        sched._set_scheduler_options(_base_options(interleave_itl_guard_osl=0))
    # Default-OFF compatibility: decode_steps_per_prefill > 24 must NOT crash startup
    # when interleave_itl_guard is disabled (clamped to >= decode_steps_per_prefill).
    sched._set_scheduler_options(
        _base_options(decode_steps_per_prefill=32, interleave_itl_guard=False)
    )
    assert sched.decode_steps_per_prefill == 32
    assert sched.interleave_max_decode_steps == 32

    with pytest.raises(ValueError, match="interleave_max_decode_steps"):
        sched._set_scheduler_options(
            _base_options(
                interleave_itl_guard=True,
                decode_steps_per_prefill=4,
                interleave_max_decode_steps=3,
            )
        )
    with pytest.raises(ValueError, match="interleave_subchunk_tokens"):
        sched._set_scheduler_options(_base_options(interleave_subchunk_tokens=-1))
    with pytest.raises(ValueError, match="DCP stride"):
        sched._set_scheduler_options(_base_options(interleave_subchunk_tokens=300))
    with pytest.raises(ValueError, match="interleave_min_decode_concurrency"):
        sched._set_scheduler_options(_base_options(interleave_min_decode_concurrency=0))


# ---------------------------------------------------------------------------
# 2. Opportunity-yielding, risk-deferring, and P25 acceptance sizing
# ---------------------------------------------------------------------------


def test_opportunity_yielding_when_all_mature_requests_safe():
    # target = 120ms/tok; pre_full = 1.0s; mature OSL=1200 with elapsed=70s ->
    # projected ITL = (70 + 1.0) / 1199 = 59.2ms < 120ms => yield early at max(floor=1, 2)=2!
    sched = _make_stub_scheduler(
        now=200.0,
        decode_steps_per_prefill=1,
        decode_target_ms=120.0,
        interleave_itl_guard=True,
        interleave_max_decode_steps=24,
    )
    sched._step_time_ema = {"prefill": 1.0, "decode": 0.17}
    reqs = [
        _req("m1", num_output_tokens=1200, first_ts=130.0, al_ema=3.0),
        _req("m2", num_output_tokens=800, first_ts=150.0, al_ema=2.8),
    ]
    sched._interleave_decode_steps = 1
    assert sched._interleave_decode_should_end(reqs) is False
    sched._interleave_decode_steps = 2
    assert sched._interleave_decode_should_end(reqs) is True


def test_risk_deferring_protects_young_request_and_respects_guards():
    # Young request: OSL=20, elapsed=1.6s, pre_full=1.0s -> proj = 2.6 / 19 = 136.8ms > 120ms!
    sched = _make_stub_scheduler(
        now=100.0,
        decode_steps_per_prefill=1,
        decode_target_ms=120.0,
        interleave_itl_guard=True,
        interleave_itl_guard_osl=200,
        interleave_max_decode_steps=18,
        interleave_min_decode_concurrency=2,
    )
    sched._step_time_ema = {"prefill": 1.0, "decode": 0.17}
    young = _req("y1", num_output_tokens=20, first_ts=98.4, al_ema=2.5)
    mature = _req("m1", num_output_tokens=500, first_ts=70.0, al_ema=3.5)

    # At concurrency 2 (>= min_decode_concurrency=2): holds until step 18
    sched._interleave_decode_steps = 17
    assert sched._interleave_decode_should_end([young, mature]) is False
    sched._interleave_decode_steps = 18
    assert sched._interleave_decode_should_end([young, mature]) is True

    # Below min_decode_concurrency (only 1 request): falls back to P25 budget (< 18)
    sched._interleave_decode_steps = 10
    assert sched._interleave_decode_should_end([young]) is True

    # With ttft_guard_on=True: does NOT defer to 18; uses ttft_guard_target_s / P25 budget
    sched._ttft_guard_on = True
    sched.ttft_guard_target_s = 0.200
    sched._interleave_decode_steps = 5
    assert sched._interleave_decode_should_end([young, mature]) is True


def test_p25_acceptance_length_beats_arithmetic_mean():
    # 3 high-acceptance mature reqs (AL=4.5) + 1 low-acceptance mature req (AL=1.5)
    # P25 = sorted[4 // 4] = 4.5? Wait: len=4 -> idx 1; with 5 reqs: [1.5, 1.8, 4.5, 4.5, 4.5],
    # idx = 5 // 4 = 1 -> 1.8 (much lower than arithmetic mean 3.36!).
    sched = _make_stub_scheduler(
        now=200.0,
        decode_target_ms=120.0,
        interleave_itl_guard=True,
        interleave_itl_guard_osl=100,  # all reqs below have OSL=500 > 100 -> branch 3 (P25)
        interleave_max_decode_steps=24,
    )
    sched._step_time_ema = {"prefill": 1.0, "decode": 0.17}
    sched._decode_tokens_ema = 3.5
    # Mature req at risk (OSL=500 > guard_osl=100, proj=(59.5+1.0)/499 = 121.2ms > 120ms)
    reqs = [
        _req("r0", num_output_tokens=500, first_ts=140.5, al_ema=1.5),
        _req("r1", num_output_tokens=500, first_ts=160.0, al_ema=1.8),
        _req("r2", num_output_tokens=500, first_ts=160.0, al_ema=4.5),
        _req("r3", num_output_tokens=500, first_ts=160.0, al_ema=4.5),
        _req("r4", num_output_tokens=500, first_ts=160.0, al_ema=4.5),
    ]
    assert sched._interleave_p25_al(reqs) == pytest.approx(1.8)
    # With AL_p25=1.8: target*AL - dec = 0.12*1.8 - 0.17 = 0.046 -> denom = max(0.0425, 0.046) = 0.046
    # need = 1.0 / 0.046 = 21.74 -> ceil = 22 (vs arithmetic mean 3.5 -> ceil(1.0/(0.42-0.17)) = 4)
    sched._interleave_decode_steps = 10
    assert sched._interleave_decode_should_end(reqs) is False
    sched._interleave_decode_steps = 22
    assert sched._interleave_decode_should_end(reqs) is True


# ---------------------------------------------------------------------------
# 3. Risk-gated adaptive prefill sub-chunking & drafting-slot restoration
# ---------------------------------------------------------------------------


def test_adaptive_subchunk_only_when_young_decode_at_risk_and_bucket_compiled(caplog):
    sched = _make_stub_scheduler(
        now=100.0,
        max_num_batched_tokens=2048,
        buckets=(512, 1024, 2048),
        dcp_stride=256,
        drafting_slots=6,
        decode_target_ms=120.0,
        interleave_itl_guard=True,
        interleave_itl_guard_osl=200,
        interleave_subchunk_tokens=512,
    )
    sched._prefill_bucket_time_ema = {2048: 1.0, 512: 0.35}
    safe_mature = [_req("m1", num_output_tokens=1000, first_ts=50.0)]
    at_risk_young = [_req("y1", num_output_tokens=20, first_ts=98.4)]

    # Safe mature holdback -> no sub-chunking (full 2048)
    assert sched._interleave_prefill_chunk_cap(True, safe_mature) is None
    # Young at-risk holdback -> selects compiled DCP-aligned 512 bucket
    cap = sched._interleave_prefill_chunk_cap(True, at_risk_young)
    assert cap == 512

    # _prefill_chunk_budget applies cap + drafting_slots and restores cleanly even on error
    with sched._prefill_chunk_budget(True, chunk_cap=cap):
        assert sched.scheduler_config.max_num_batched_tokens == 512 + 6
    assert sched.scheduler_config.max_num_batched_tokens == 2048

    # Disabled when _pack > 1
    sched._pack = 2
    assert sched._interleave_prefill_chunk_cap(True, at_risk_young) is None
    sched._pack = 1

    # No smaller compiled bucket -> warns once and returns None
    sched.num_batched_tokens_buckets = [2048]
    with caplog.at_level("WARNING"):
        assert sched._interleave_prefill_chunk_cap(True, at_risk_young) is None
        assert sched._subchunk_warned is True
        assert sched._interleave_prefill_chunk_cap(True, at_risk_young) is None
    assert sum("no compiled smaller DCP-aligned prefill bucket" in r.message for r in caplog.records) == 1


# ---------------------------------------------------------------------------
# 4. Per-bucket prefill EMA & control-file hot reload
# ---------------------------------------------------------------------------


def test_per_bucket_prefill_ema_and_control_file_reload(tmp_path):
    cf = tmp_path / "ctrl.txt"
    cf.write_text(
        "interleave_itl_guard=1\n"
        "interleave_itl_guard_osl=150\n"
        "interleave_max_decode_steps=20\n"
        "interleave_subchunk_tokens=1024\n"
        "interleave_min_decode_concurrency=4\n",
        encoding="utf-8",
    )
    sched = _make_stub_scheduler(now=10.0, buckets=(512, 1024, 2048))
    sched._control_file = str(cf)
    sched._startup_diag = {"eviction_log": "", "step_trace": ""}
    sched._diag_requested = dict(sched._startup_diag)
    sched._apply_diag_options = lambda req: None

    sched._reload_control_file()
    assert sched.interleave_itl_guard is True
    assert sched.interleave_itl_guard_osl == 150
    assert sched.interleave_max_decode_steps == 20
    assert sched.interleave_subchunk_tokens == 1024
    assert sched.interleave_min_decode_concurrency == 4

    # Track two prefill buckets independently
    out_small = SimpleNamespace(
        num_scheduled_tokens={"p1": 512},
        scheduled_spec_decode_tokens={},
        total_num_scheduled_tokens=512,
    )
    out_full = SimpleNamespace(
        num_scheduled_tokens={"p1": 2048},
        scheduled_spec_decode_tokens={},
        total_num_scheduled_tokens=2048,
    )
    sched._clock_now = 20.0
    sched._note_step_scheduled(out_small)
    sched._clock_now = 20.4
    sched._note_step_done(out_small)
    assert sched._prefill_bucket_time_ema[512] == pytest.approx(0.4)

    sched._clock_now = 21.0
    sched._note_step_scheduled(out_full)
    sched._clock_now = 22.1
    sched._note_step_done(out_full)
    assert sched._prefill_bucket_time_ema[2048] == pytest.approx(1.1)
    # _interleave_prefill_duration_s returns full-chunk bucket EMA (not polluted by 512 sub-chunk!)
    assert sched._interleave_prefill_duration_s() == pytest.approx(1.1)
