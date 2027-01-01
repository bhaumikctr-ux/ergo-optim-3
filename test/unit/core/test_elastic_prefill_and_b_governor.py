# SPDX-License-Identifier: Apache-2.0
"""Rigorous unit + adversarial fuzz tests for Opt 4:
3-Tier Elastic ITL-Guarded Prefill Chunking (`VLLM_NEURON_INTERLEAVE_ELASTIC_TIERS`)
and Closed-Loop B-Cap Decode Admission ITL Governor
(`VLLM_NEURON_DECODE_ADMISSION_ITL_MARGIN_MS`, `VLLM_NEURON_DECODE_ADMISSION_ITL_MIN_SEQS`).
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from vllm_neuron.vllm.core.scheduler import NeuronScheduler


def _base_options(**overrides):
    opts = {
        "prefill_chunks_per_decode_step": 1,
        "decode_steps_per_prefill": 1,
        "decode_target_ms": 100.0,
        "prefix_refresh_s": 0.0,
        "ttft_guard_s": 0.0,
        "ttft_guard_target_ms": 0.0,
        "waiting_order": "fcfs",
        "waiting_skip_s": 600.0,
        "prefill_pass_tokens": 0,
        "waiting_order_age_s": 0.0,
        "waiting_order_boost": 1000.0,
        "interleave_itl_guard": True,
        "interleave_itl_guard_osl": 200,
        "interleave_max_decode_steps": 24,
        "interleave_subchunk_tokens": 0,
        "interleave_min_decode_concurrency": 1,
        "interleave_subchunk_guard": False,
        "waiting_fit_first": False,
        "prioritize_completed_kv_holding": False,
        "interleave_elastic_tiers": False,
        "decode_admission_itl_margin_ms": 0.0,
        "decode_admission_itl_min_seqs": 8,
    }
    opts.update(overrides)
    return opts


def _make_sched(
    *,
    now: float = 100.0,
    max_num_batched_tokens: int = 4096,
    buckets: tuple[int, ...] = (512, 2048, 4096),
    dcp_stride: int = 256,
    max_num_seqs: int = 16,
    **opt_overrides,
) -> NeuronScheduler:
    sched = object.__new__(NeuronScheduler)
    sched._dcp_stride = dcp_stride
    sched._pack = 1
    sched._rows_graphs = ()
    sched._ttft_guard_on = False
    sched._control_file = None
    sched._control_checked_at = None
    sched._control_mtime = None
    sched._subchunk_warned = False
    sched._prefill_steps_since_decode = 0
    sched._interleave_decode_steps = 0
    sched.max_decode_steps_per_prefill = 16
    sched._step_time_ema = {"prefill": 1.05, "decode": 0.20}
    sched._prefill_bucket_time_ema = {4096: 1.05, 2048: 0.58, 512: 0.28}
    sched._decode_tokens_ema = 3.2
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
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
    )
    sched.max_num_seqs = max_num_seqs
    sched.max_num_active_reqs = max_num_seqs
    sched.max_prefills_per_batch = 1
    sched._max_kv_concurrent = max_num_seqs
    sched.running = []
    sched.waiting = []
    sched.kv_holding_waiting = []
    sched.deferred_waiting = []
    sched.holdback_queue = []
    sched._refused_prefill = None
    sched._refused_prefill_need = None
    sched._kv_exhaustion_warned = False
    sched._is_prefill_request = lambda r: getattr(r, "_is_pre", False)
    sched._prefill_waits_for_kv_blocks = lambda: False
    sched._kv_in_use_for_admission = lambda: len(sched.running) + len(sched.kv_holding_waiting)
    sched._kv_in_use = lambda: len(sched.running) + len(sched.kv_holding_waiting)
    sched._startup_scheduler_options = _base_options(**opt_overrides)
    sched._set_scheduler_options(sched._startup_scheduler_options)
    return sched


def _dec_req(rid: str, *, osl: int, cur_itl_s: float, now: float = 100.0, al_ema: float = 3.2):
    denom = max(3, osl - 1)
    first_ts = now - cur_itl_s * denom
    r = SimpleNamespace(
        request_id=rid,
        num_output_tokens=osl,
        num_prompt_tokens=4096,
        num_computed_tokens=4096 + osl,
        num_tokens=4096 + osl,
        _is_pre=False,
        _itl_guard_first_tok_ts=first_ts,
        _itl_guard_al_ema=al_ema,
        lora_request=None,
    )
    return r


# ---------------------------------------------------------------------------
# 1. Default-OFF & Option Validation
# ---------------------------------------------------------------------------


def test_opt4_defaults_and_validation():
    sched = _make_sched()
    assert sched.interleave_elastic_tiers is False
    assert sched.decode_admission_itl_margin_s == 0.0
    assert sched.decode_admission_itl_min_seqs == 8
    assert sched._decode_admission_itl_governor_blocks() is False

    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            sched._set_scheduler_options(_base_options(decode_admission_itl_margin_ms=bad))
    with pytest.raises(ValueError):
        sched._set_scheduler_options(_base_options(decode_admission_itl_min_seqs=0))
    with pytest.raises(ValueError):
        sched._set_scheduler_options(_base_options(interleave_elastic_tiers="maybe"))


# ---------------------------------------------------------------------------
# 2. 3-Tier Elastic ITL-Guarded Prefill Chunking (4096 -> 2048 -> 512)
# ---------------------------------------------------------------------------


def test_elastic_3tier_cascade_4096_2048_512():
    sched = _make_sched(interleave_elastic_tiers=True, decode_target_ms=100.0)
    # Regime A: Mature decode with plenty of headroom absorbs 4096 (1.05s):
    # OSL=51 (denom=50), elapsed=3.0s -> (3.0 + 1.05)/50 = 81ms <= 100ms
    mature_ok = [_dec_req("r0", osl=51, cur_itl_s=0.060)]
    sched._interleave_decode_steps = 2
    assert sched._interleave_decode_should_end(mature_ok) is True
    assert sched._interleave_subchunk_latch is None  # Full 4096 chunk!
    assert sched._interleave_prefill_chunk_cap(True, mature_ok) is None

    # Regime B: Young decode breaches 4096 (1.05s) but absorbs 2048 (0.58s):
    # OSL=21 (denom=20), elapsed=1.20s (60ms ITL):
    #   +1.05s -> 2.25/20 = 112.5ms > 100ms (4096 breaches!)
    #   +0.58s -> 1.78/20 =  89.0ms <= 100ms (2048 safe!)
    mid_young = [_dec_req("r1", osl=21, cur_itl_s=0.060)]
    # P25-AL cadence for 2048: ceil(0.58 / (0.10*3.2 - 0.20)) = ceil(0.58/0.12) = 5 steps
    sched._interleave_decode_steps = 4
    assert sched._interleave_decode_should_end(mid_young) is False
    sched._interleave_decode_steps = 5
    assert sched._interleave_decode_should_end(mid_young) is True
    assert sched._interleave_subchunk_latch == (2048, 1)
    assert sched._interleave_prefill_chunk_cap(True, mid_young) == 2048

    # Regime C: Very young decode breaches 4096 & 2048 but absorbs 512 (0.28s):
    # OSL=11 (denom=10), elapsed=0.60s (60ms ITL):
    #   +0.58s -> 1.18/10 = 118ms > 100ms (2048 breaches!)
    #   +0.28s -> 0.88/10 =  88ms <= 100ms (512 safe!)
    very_young = [_dec_req("r2", osl=11, cur_itl_s=0.060)]
    # P25-AL cadence for 512: ceil(0.28 / 0.12) = 3 steps
    sched._interleave_decode_steps = 2
    assert sched._interleave_decode_should_end(very_young) is False
    sched._interleave_decode_steps = 3
    assert sched._interleave_decode_should_end(very_young) is True
    assert sched._interleave_subchunk_latch == (512, 1)
    assert sched._interleave_prefill_chunk_cap(True, very_young) == 512

    # Regime D: Brand-new decode breaches even 512 (0.28s):
    # OSL=4 (denom=3), elapsed=0.20s -> (0.20 + 0.28)/3 = 160ms > 100ms
    # Must hold up to interleave_max_decode_steps (24), then force gentlest tier (512)!
    brand_new = [_dec_req("r3", osl=4, cur_itl_s=0.20 / 3.0)]
    sched._interleave_decode_steps = 23
    assert sched._interleave_decode_should_end(brand_new) is False
    sched._interleave_decode_steps = 24
    assert sched._interleave_decode_should_end(brand_new) is True
    assert sched._interleave_subchunk_latch == (512, 1)


def test_elastic_tiers_unlatched_cap_and_unmeasured_bucket_estimate():
    # Even before 2048 or 512 EMAs are measured, conservative upper estimate works without stalling.
    sched = _make_sched(interleave_elastic_tiers=True, decode_target_ms=100.0)
    sched._prefill_bucket_time_ema = {4096: 1.00}  # 2048 & 512 unmeasured!
    sched._interleave_subchunk_latch = None

    # Estimate(2048) = 1.0 * (0.25 + 0.75 * 0.5) = 0.625s
    # Estimate(512)  = 1.0 * (0.25 + 0.75 * 0.125) = 0.34375s
    # OSL=21 (denom=20), elapsed=1.20s: +1.00 -> 110ms (breach), +0.625 -> 91.25ms (safe!) -> picks 2048
    mid = [_dec_req("r1", osl=21, cur_itl_s=0.060)]
    assert sched._interleave_prefill_chunk_cap(True, mid) == 2048

    # OSL=11 (denom=10), elapsed=0.60s: +0.625 -> 122.5ms (breach), +0.34375 -> 94.4ms (safe!) -> picks 512
    young = [_dec_req("r2", osl=11, cur_itl_s=0.060)]
    assert sched._interleave_prefill_chunk_cap(True, young) == 512


def test_elastic_tiers_off_preserves_legacy_24_step_hold():
    sched = _make_sched(
        interleave_elastic_tiers=False,
        interleave_subchunk_guard=False,
        interleave_subchunk_tokens=512,
        decode_target_ms=100.0,
    )
    mid_young = [_dec_req("r1", osl=21, cur_itl_s=0.060)]
    sched._interleave_decode_steps = 10
    # Legacy without elastic_tiers or subchunk_guard holds up to 24 steps
    assert sched._interleave_decode_should_end(mid_young) is False
    sched._interleave_decode_steps = 24
    assert sched._interleave_decode_should_end(mid_young) is True


# ---------------------------------------------------------------------------
# 3. Closed-Loop B-Cap Decode Admission ITL Governor & Livelock Proof
# ---------------------------------------------------------------------------


def test_bcap_governor_min_seqs_and_itl_threshold_and_release():
    # target=100ms, margin=20ms -> budget=80ms, min_seqs=8
    sched = _make_sched(
        decode_target_ms=100.0,
        decode_admission_itl_margin_ms=20.0,
        decode_admission_itl_min_seqs=8,
    )
    new_req = SimpleNamespace(request_id="w0", lora_request=None)

    # 1) 7 decodes (< min_seqs=8) with hot pure ITL (0.30 / 3.0 = 100ms > 80ms): MUST NOT block!
    sched._step_time_ema["decode"] = 0.30
    sched.running = [_dec_req(f"d{i}", osl=30, cur_itl_s=0.095, al_ema=3.0) for i in range(7)]
    assert sched._decode_admission_itl_governor_blocks() is False
    assert sched.can_schedule(new_req) is True

    # 2) 8 decodes (>= min_seqs=8) with healthy ITL (0.20 / 3.2 = 62.5ms <= 80ms): MUST NOT block!
    sched._step_time_ema["decode"] = 0.20
    sched.running = [_dec_req(f"d{i}", osl=30, cur_itl_s=0.065, al_ema=3.2) for i in range(8)]
    assert sched._decode_admission_itl_governor_blocks() is False
    assert sched.can_schedule(new_req) is True

    # 3) 12 decodes (>= min_seqs=8) with hot pure decode ITL (0.28 / 3.2 = 87.5ms > 80ms): MUST block!
    sched._step_time_ema["decode"] = 0.28
    sched.running = [_dec_req(f"d{i}", osl=30, cur_itl_s=0.070, al_ema=3.2) for i in range(12)]
    assert sched._decode_admission_itl_governor_blocks() is True
    assert sched.can_schedule(new_req) is False

    # 4a) 12 decodes with healthy pure EMA (62.5ms <= 80ms) AND realized P90 ITL below
    # full target (92ms <= 100ms): MUST NOT false-trip admission during healthy interleaving!
    sched._step_time_ema["decode"] = 0.20
    sched.running = [
        _dec_req(f"d{i}", osl=30, cur_itl_s=(0.092 if i >= 10 else 0.065), al_ema=3.2)
        for i in range(12)
    ]
    assert sched._decode_admission_itl_governor_blocks() is False
    assert sched.can_schedule(new_req) is True

    # 4b) 12 decodes with healthy pure EMA (62.5ms) but realized P90 ITL breaching full
    # target (105ms > 100ms): MUST block!
    sched.running = [
        _dec_req(f"d{i}", osl=30, cur_itl_s=(0.105 if i >= 10 else 0.065), al_ema=3.2)
        for i in range(12)
    ]
    assert sched._decode_admission_itl_governor_blocks() is True
    assert sched.can_schedule(new_req) is False

    # 5) ttft_guard_on disables governor automatically
    sched._ttft_guard_on = True
    assert sched._decode_admission_itl_governor_blocks() is False
    assert sched.can_schedule(new_req) is True
    sched._ttft_guard_on = False

    # 6) When 5 requests finish (12 -> 7 < min_seqs), governor releases immediately!
    sched.running = sched.running[:7]
    assert sched._decode_admission_itl_governor_blocks() is False
    assert sched.can_schedule(new_req) is True


def test_bcap_governor_never_blocks_completed_kv_holding_pass():
    """Adversarial invariant: even while B-Cap governor holds new waiting admissions,
    a completed kv_holding_waiting waiter in _pass_candidate() MUST still pass!"""
    sched = _make_sched(
        decode_target_ms=100.0,
        decode_admission_itl_margin_ms=20.0,
        decode_admission_itl_min_seqs=8,
        prefill_pass_tokens=8192,
    )
    sched._step_time_ema["decode"] = 0.30  # hot -> governor blocks new waiting
    sched.running = [_dec_req(f"d{i}", osl=30, cur_itl_s=0.095, al_ema=3.0) for i in range(10)]
    long_pre = SimpleNamespace(
        request_id="long",
        num_prompt_tokens=200_000,
        num_computed_tokens=2048,
        num_tokens=200_000,
        _is_pre=True,
        lora_request=None,
    )
    ready_kv = SimpleNamespace(
        request_id="kv_ready",
        num_prompt_tokens=50_000,
        num_computed_tokens=48_000,
        num_tokens=50_000,
        _is_pre=True,
        lora_request=None,
    )
    sched._prefill_end = lambda r: r.num_prompt_tokens
    sched._admissible_deferred_waiters = lambda _: [ready_kv]
    sched._pool_needs = lambda fn: (1,)
    sched._request_remaining_blocks = lambda r: 1
    sched._fits_beside = lambda lp, need: True
    sched.prefill_pass_refusals = {}
    sched._pass_logged_at = 100.0

    # Completed kv_holding_waiting returns immediately even while governor is blocking!
    assert sched._pass_candidate(long_pre) is ready_kv

    # With no ready kv_holding_waiting, waiting scan IS blocked by governor (recorded cleanly)!
    sched._admissible_deferred_waiters = lambda _: []
    assert sched._pass_candidate(long_pre) is None
    assert sched.prefill_pass_refusals.get("decode ITL governor") == 1


def test_adversarial_stateful_fuzz_elastic_plus_governor_zero_livelock():
    """500-step stateful fuzz: random decode lengths, step latencies, and arrivals.
    Proves zero livelock, monotonic queue drain, and bounded interleave steps."""
    rng = random.Random(42)
    sched = _make_sched(
        interleave_elastic_tiers=True,
        decode_target_ms=100.0,
        decode_admission_itl_margin_ms=15.0,
        decode_admission_itl_min_seqs=8,
        max_num_seqs=16,
    )
    waiting = [SimpleNamespace(request_id=f"w{i}", lora_request=None, rem_osl=rng.randint(15, 60)) for i in range(60)]
    completed = 0
    admitted = 0
    t = 100.0
    for step in range(800):
        sched._clock_now = t
        # Model realistic B-dependent decode step latency (B=8: 0.19s, B=12: 0.24s, B=16: 0.31s)
        b = len(sched.running)
        dec_s = 0.15 + 0.010 * b + rng.uniform(-0.01, 0.02)
        sched._step_time_ema["decode"] = 0.8 * sched._step_time_ema["decode"] + 0.2 * dec_s

        # Try admitting if waiting and can_schedule
        if waiting and sched.can_schedule(waiting[0]):
            w = waiting.pop(0)
            r = _dec_req(w.request_id, osl=4, cur_itl_s=0.065, now=t, al_ema=rng.uniform(2.5, 4.0))
            r.rem_osl = w.rem_osl
            sched.running.append(r)
            admitted += 1

        # Exercise elastic interleave decision
        if sched.running:
            sched._interleave_decode_steps += 1
            ended = sched._interleave_decode_should_end(sched.running)
            assert sched._interleave_decode_steps <= sched.interleave_max_decode_steps + 1
            if ended:
                cap = sched._interleave_prefill_chunk_cap(True, sched.running)
                assert cap in (None, 512, 2048)
                sched._interleave_decode_steps = 0
                sched._interleave_subchunk_latch = None
                t += sched._prefill_bucket_time_ema.get(cap or 4096, 1.0)
            else:
                t += dec_s
                for r in sched.running:
                    r.num_output_tokens += 3
                    r.rem_osl -= 3
                still = [r for r in sched.running if r.rem_osl > 0]
                completed += len(sched.running) - len(still)
                sched.running = still
        else:
            break
    assert admitted == 60
    assert completed == 60
    assert not waiting and not sched.running
