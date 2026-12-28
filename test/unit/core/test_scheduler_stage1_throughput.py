# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage 1 Commit 2 scheduler throughput optimizations:

1. ``VLLM_NEURON_INTERLEAVE_SUBCHUNK_GUARD`` (default OFF):
   T_subchunk-aware risk-deferring cadence in ``_interleave_decode_should_end``.
2. ``VLLM_NEURON_WAITING_FIT_FIRST`` (default OFF):
   Free-pool fit tier inside ``_order_hit_first`` so oversized prompts that cannot
   fit in current free global HBM blocks do not HOL-block smaller fitting prompts.
3. ``VLLM_NEURON_PRIORITIZE_COMPLETED_KV_HOLDING`` (default OFF):
   Rotate completed ``kv_holding_waiting`` waiters ahead of still-loading ones,
   widen ``max_num_active_reqs`` on the first pass, and hide blocked ``waiting``
   during Step 4a retry so completed KV loads promote without starving behind
   an unschedulable ``waiting[0]``.
"""

from __future__ import annotations

import math
import os
import types
from collections import deque

import pytest

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import RequestStatus

import vllm_neuron.envs as envs
from vllm_neuron.vllm.core.scheduler import (
    NeuronScheduler,
    PauseState,
    SchedulerState,
    skip_decode_holdback,
)


def _base_options(**overrides):
    opts = {
        "prefill_chunks_per_decode_step": 1,
        "decode_steps_per_prefill": 1,
        "decode_target_ms": 80.0,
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
        "interleave_subchunk_guard": False,
        "interleave_min_decode_concurrency": 1,
        "waiting_fit_first": False,
        "prioritize_completed_kv_holding": False,
    }
    opts.update(overrides)
    return opts


def _make_interleave_scheduler(
    *,
    now: float = 100.0,
    max_num_batched_tokens: int = 2048,
    buckets: tuple[int, ...] = (512, 2048),
    dcp_stride: int = 256,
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
    sched._startup_diag = {"eviction_log": "", "step_trace": ""}
    sched._diag_requested = {"eviction_log": "", "step_trace": ""}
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
    sched.scheduler_config = types.SimpleNamespace(
        max_num_batched_tokens=max_num_batched_tokens
    )
    sched.vllm_config = types.SimpleNamespace(speculative_config=None)
    sched._startup_scheduler_options = _base_options(**opt_overrides)
    sched._set_scheduler_options(sched._startup_scheduler_options)
    return sched


def _decode_req(
    rid: str, *, num_output_tokens: int, first_ts: float, al_ema: float = 3.0
):
    r = types.SimpleNamespace(
        request_id=rid,
        num_output_tokens=num_output_tokens,
        num_prompt_tokens=1024,
        num_computed_tokens=1024 + num_output_tokens,
        num_tokens=1024 + num_output_tokens,
    )
    r._itl_guard_first_tok_ts = first_ts
    r._itl_guard_al_ema = al_ema
    return r


# ---------------------------------------------------------------------------
# 1. Defaults, option validation & control-file reload
# ---------------------------------------------------------------------------


def test_stage1_env_defaults_are_off(monkeypatch):
    for key in (
        "VLLM_NEURON_INTERLEAVE_SUBCHUNK_GUARD",
        "VLLM_NEURON_WAITING_FIT_FIRST",
        "VLLM_NEURON_PRIORITIZE_COMPLETED_KV_HOLDING",
    ):
        monkeypatch.delenv(key, raising=False)
    assert envs.VLLM_NEURON_INTERLEAVE_SUBCHUNK_GUARD is None
    assert envs.VLLM_NEURON_WAITING_FIT_FIRST is None
    assert envs.VLLM_NEURON_PRIORITIZE_COMPLETED_KV_HOLDING is None


def test_stage1_option_validation_and_hot_reload(tmp_path):
    sched = _make_interleave_scheduler()
    for bad_key in (
        "interleave_subchunk_guard",
        "waiting_fit_first",
        "prioritize_completed_kv_holding",
    ):
        with pytest.raises(ValueError, match=bad_key):
            sched._set_scheduler_options(_base_options(**{bad_key: "bogus"}))

    cfg = tmp_path / "sched.cfg"
    cfg.write_text(
        "interleave_itl_guard=1\n"
        "interleave_subchunk_tokens=512\n"
        "interleave_subchunk_guard=1\n"
        "waiting_order=hit_first\n"
        "waiting_fit_first=1\n"
        "prioritize_completed_kv_holding=1\n",
        encoding="utf-8",
    )
    sched._control_file = str(cfg)
    sched._control_checked_at = None
    sched._control_mtime = None
    sched._reload_control_file()

    assert sched.interleave_subchunk_guard is True
    assert sched.waiting_fit_first is True
    assert sched.prioritize_completed_kv_holding is True


# ---------------------------------------------------------------------------
# 2. VLLM_NEURON_INTERLEAVE_SUBCHUNK_GUARD
# ---------------------------------------------------------------------------


def test_subchunk_guard_default_off_holds_24_steps():
    # target = 80ms; pre_full(2048) = 1.0s; pre_sub(512) = 0.25s; dec = 0.17s; AL = 3.0.
    # Young req: OSL = 41 -> denom = 40, elapsed = 2.4s (60ms/tok).
    # Under pre_full=1.0s: (2.4 + 1.0) / 40 = 85.0ms > 80ms -> young_at_risk!
    # Under pre_sub=0.25s: (2.4 + 0.25) / 40 = 66.25ms <= 80ms -> safe!
    # With interleave_subchunk_guard=False, Branch 2 holds all the way to 24 steps.
    sched = _make_interleave_scheduler(
        now=100.0,
        decode_target_ms=80.0,
        interleave_itl_guard=True,
        interleave_itl_guard_osl=200,
        interleave_max_decode_steps=24,
        interleave_subchunk_tokens=512,
        interleave_subchunk_guard=False,
    )
    sched._step_time_ema = {"prefill": 1.0, "decode": 0.17}
    sched._prefill_bucket_time_ema = {2048: 1.0, 512: 0.25}
    young = _decode_req("y1", num_output_tokens=41, first_ts=97.6, al_ema=3.0)

    sched._interleave_decode_steps = 23
    assert sched._interleave_decode_should_end([young]) is False
    sched._interleave_decode_steps = 24
    assert sched._interleave_decode_should_end([young]) is True


def test_subchunk_guard_yields_on_subchunk_cadence_when_young_safe_under_subchunk():
    # Same setup as above, but interleave_subchunk_guard=True:
    # proj_sub = (2.4 + 0.25) / 40 = 66.25ms <= 80ms.
    # m_sub = ceil(0.25 / max(0.25*0.17, 0.08*3.0 - 0.17)) = ceil(0.25 / 0.07) = 4 steps!
    sched = _make_interleave_scheduler(
        now=100.0,
        decode_target_ms=80.0,
        interleave_itl_guard=True,
        interleave_itl_guard_osl=200,
        interleave_max_decode_steps=24,
        interleave_subchunk_tokens=512,
        interleave_subchunk_guard=True,
    )
    sched._step_time_ema = {"prefill": 1.0, "decode": 0.17}
    sched._prefill_bucket_time_ema = {2048: 1.0, 512: 0.25}
    young = _decode_req("y1", num_output_tokens=41, first_ts=97.6, al_ema=3.0)

    expected_m = math.ceil(0.25 / (0.08 * 3.0 - 0.17))
    assert expected_m == 4

    sched._interleave_decode_steps = expected_m - 1
    assert sched._interleave_decode_should_end([young]) is False
    sched._interleave_decode_steps = expected_m
    assert sched._interleave_decode_should_end([young]) is True
    # And the next prefill step IS capped to 512 because young is at risk under pre_full!
    assert sched._interleave_prefill_chunk_cap(True, [young]) == 512


def test_subchunk_guard_still_holds_24_when_brand_new_young_breaches_subchunk():
    # Brand-new young req: OSL = 5 -> denom = 4, elapsed = 0.20s (50ms/tok).
    # Under pre_sub = 0.25s: (0.20 + 0.25) / 4 = 112.5ms > 80ms!
    # Must hold up to 24 steps to strictly preserve <= 80ms P90 ITL.
    sched = _make_interleave_scheduler(
        now=100.0,
        decode_target_ms=80.0,
        interleave_itl_guard=True,
        interleave_itl_guard_osl=200,
        interleave_max_decode_steps=24,
        interleave_subchunk_tokens=512,
        interleave_subchunk_guard=True,
    )
    sched._step_time_ema = {"prefill": 1.0, "decode": 0.17}
    sched._prefill_bucket_time_ema = {2048: 1.0, 512: 0.25}
    very_young = _decode_req("y0", num_output_tokens=5, first_ts=99.8, al_ema=3.0)

    sched._interleave_decode_steps = 10
    assert sched._interleave_decode_should_end([very_young]) is False
    sched._interleave_decode_steps = 23
    assert sched._interleave_decode_should_end([very_young]) is False
    sched._interleave_decode_steps = 24
    assert sched._interleave_decode_should_end([very_young]) is True


def test_subchunk_guard_falls_back_when_subchunk_ema_unmeasured_or_packed():
    sched = _make_interleave_scheduler(
        now=100.0,
        decode_target_ms=80.0,
        interleave_itl_guard=True,
        interleave_max_decode_steps=24,
        interleave_subchunk_tokens=512,
        interleave_subchunk_guard=True,
    )
    sched._step_time_ema = {"prefill": 1.0, "decode": 0.17}
    # No 512 bucket EMA yet -> must fall back to 24 until measured
    sched._prefill_bucket_time_ema = {2048: 1.0}
    young = _decode_req("y1", num_output_tokens=41, first_ts=97.6, al_ema=3.0)

    sched._interleave_decode_steps = 10
    assert sched._interleave_decode_should_end([young]) is False

    # With _pack > 1, subchunking is disabled -> must also fall back to 24
    sched._prefill_bucket_time_ema = {2048: 1.0, 512: 0.25}
    sched._pack = 2
    assert sched._interleave_decode_should_end([young]) is False


# ---------------------------------------------------------------------------
# 3. VLLM_NEURON_WAITING_FIT_FIRST
# ---------------------------------------------------------------------------


def _make_hit_first_scheduler(
    *,
    waiting_reqs: list,
    free_global: int,
    hbm_hit_map: dict[str, int],
    host_hit_map: dict[str, int],
    waiting_fit_first: bool,
    now: float = 100.0,
    waiting_skip_s: float = 600.0,
    waiting_order_age_s: float = 120.0,
) -> NeuronScheduler:
    sched = _make_interleave_scheduler(
        now=now,
        waiting_order="hit_first",
        waiting_skip_s=waiting_skip_s,
        waiting_order_age_s=waiting_order_age_s,
        waiting_fit_first=waiting_fit_first,
        dcp_stride=256,
    )
    sched.block_size = 32
    sched.waiting = deque(waiting_reqs)
    sched.holdback_queue = deque()
    sched.kv_holding_waiting = deque()
    sched._skip_needs = {}
    sched._optional_failed = set()
    sched._hit_memo = {}
    sched.hit_first_lookups = 0
    sched._waiting_seen = {r.request_id: r._seen_at for r in waiting_reqs}
    sched._arrival = {r.request_id: i for i, r in enumerate(waiting_reqs)}
    sched._cache_version = types.SimpleNamespace(
        value=1, attach_manager=lambda mgr: None
    )
    sched.kv_cache_manager = None
    sched.connector = None
    sched._free_kv_blocks = lambda: (free_global, 2000)
    sched._hit_first_eligible = lambda req: True
    sched._lookup_enabled = lambda req: True
    sched._hbm_prefix_hit_tokens = lambda req: hbm_hit_map.get(req.request_id, 0)
    sched._host_hit_tokens = lambda req, hbm: host_hit_map.get(req.request_id, 0)
    return sched


def _wait_req(rid: str, *, prompt_len: int, seen_at: float = 95.0):
    return types.SimpleNamespace(
        request_id=rid,
        num_prompt_tokens=prompt_len,
        num_tokens=prompt_len,
        num_computed_tokens=0,
        block_hashes=[b"h"] * max(1, prompt_len // 256),
        _seen_at=seen_at,
    )


def test_waiting_fit_first_demotes_oversized_host_hit_behind_fitting_prompt():
    # Free global pool = 500 blocks (= 128,000 tokens at dcp_stride=256).
    # huge: 400,000 prompt, 0 HBM hit, 380,000 host hit -> needs ceil(400000/256)+1 = 1564 > 500!
    # fit_a: 60,000 prompt, 0 HBM hit, 50,000 host hit -> needs ceil(60000/256)+1 = 236 <= 500.
    # fit_b: 80,000 prompt, 0 HBM hit, 70,000 host hit -> needs ceil(80000/256)+1 = 314 <= 500.
    huge = _wait_req("huge", prompt_len=400_000, seen_at=90.0)
    fit_a = _wait_req("fit_a", prompt_len=60_000, seen_at=91.0)
    fit_b = _wait_req("fit_b", prompt_len=80_000, seen_at=92.0)

    # Default OFF: huge goes first because its host hit (380K) is deepest.
    s_off = _make_hit_first_scheduler(
        waiting_reqs=[huge, fit_a, fit_b],
        free_global=500,
        hbm_hit_map={},
        host_hit_map={"huge": 380_000, "fit_a": 50_000, "fit_b": 70_000},
        waiting_fit_first=False,
    )
    s_off._order_hit_first()
    assert [r.request_id for r in s_off.waiting] == ["huge", "fit_b", "fit_a"]

    # Enabled: fitting requests go first (ordered by hit depth), huge demoted to tier 3.
    s_on = _make_hit_first_scheduler(
        waiting_reqs=[huge, fit_a, fit_b],
        free_global=500,
        hbm_hit_map={},
        host_hit_map={"huge": 380_000, "fit_a": 50_000, "fit_b": 70_000},
        waiting_fit_first=True,
    )
    s_on._order_hit_first()
    assert [r.request_id for r in s_on.waiting] == ["fit_b", "fit_a", "huge"]


def test_waiting_fit_first_keeps_hbm_resident_prompt_and_respects_anti_starvation():
    # Free global pool = 500 blocks.
    # huge_hbm: 400,000 prompt with 380,000 ALREADY IN HBM -> only needs ceil(20000/256)+1 = 80 <= 500!
    # huge_aged: 400,000 prompt with 0 HBM hit, waited 650s >= waiting_skip_s(600s) -> must NOT be demoted!
    # fit_small: 50,000 prompt, 40,000 host hit, waited 10s.
    huge_aged = _wait_req("huge_aged", prompt_len=400_000, seen_at=100.0 - 650.0)
    huge_hbm = _wait_req("huge_hbm", prompt_len=400_000, seen_at=95.0)
    fit_small = _wait_req("fit_small", prompt_len=50_000, seen_at=90.0)

    s = _make_hit_first_scheduler(
        waiting_reqs=[fit_small, huge_hbm, huge_aged],
        free_global=500,
        hbm_hit_map={"huge_hbm": 380_000},
        host_hit_map={"huge_aged": 390_000, "fit_small": 40_000},
        waiting_fit_first=True,
        now=100.0,
        waiting_skip_s=600.0,
        waiting_order_age_s=120.0,
    )
    s._order_hit_first()
    # huge_aged waited >= 2*age and >= waiting_skip_s -> tier 0 (anti-starvation!)
    # huge_hbm fits in HBM (only 80 new blocks) and has 380K hit -> ahead of fit_small (40K hit)
    assert [r.request_id for r in s.waiting] == ["huge_aged", "huge_hbm", "fit_small"]


# ---------------------------------------------------------------------------
# 4. VLLM_NEURON_PRIORITIZE_COMPLETED_KV_HOLDING & skip_decode_holdback safety
# ---------------------------------------------------------------------------


class _FakeReq:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _make_sched_req(
    req_id: str,
    *,
    prompt_len: int = 100,
    computed: int = 0,
    status=RequestStatus.WAITING,
):
    return _FakeReq(
        request_id=req_id,
        status=status,
        num_prompt_tokens=prompt_len,
        num_computed_tokens=computed,
        num_tokens=prompt_len + max(0, computed - prompt_len + 1),
        num_output_tokens=max(0, computed - prompt_len),
        lora_request=None,
        kv_transfer_params=None,
        spec_token_ids=[],
        use_structured_output=False,
        sampling_params=None,
        block_hashes=[],
    )


def _empty_output() -> SchedulerOutput:
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        kv_connector_metadata=None,
    )


def _token_output(req_tokens: dict[str, int]) -> SchedulerOutput:
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
        num_scheduled_tokens=dict(req_tokens),
        total_num_scheduled_tokens=sum(req_tokens.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        kv_connector_metadata=None,
    )


def _build_full_stub_scheduler(
    running,
    waiting,
    kv_holding_waiting,
    finished_recving,
    *,
    prioritize_completed_kv_holding: bool,
):
    s = object.__new__(NeuronScheduler)
    s.running = list(running)
    s.waiting = deque(waiting)
    s.holdback_queue = deque()
    s.kv_holding_waiting = deque(kv_holding_waiting)
    s.deferred_waiting = set()
    s.finished_recving_kv_req_ids = set(finished_recving)
    s.requests = {
        r.request_id: r
        for r in list(running) + list(waiting) + list(kv_holding_waiting)
    }
    s._pause_state = PauseState.UNPAUSED
    s.max_num_running_reqs = 24
    s.max_num_active_reqs = 24
    s.max_prefills_per_batch = 1
    s._max_kv_concurrent = 24
    s.prefill_chunks_per_decode_step = 1
    s.decode_steps_per_prefill = 1
    s._prefill_steps_since_decode = 0
    s._interleave_decode_steps = 0
    s._state = SchedulerState.ACTIVE_DECODE
    s._skip_decode_holdback = False
    s._is_decode_bench_connector = False
    s._pure_producer = False
    s._pack = 1
    s._dcp_stride = 1
    s._pass_only = None
    s._pass_debt = 0
    s._passing = False
    s.prefill_pass_tokens = 0
    s._rows_graphs = ()
    s._rows_cut = []
    s.num_spec_tokens = 0
    s.max_jump_forward_tokens = 0
    s.log_stats = False
    s.total_padding_tokens = 0
    s.total_scheduled_tokens = 0
    s.num_seqs_buckets = [8, 24]
    s.num_batched_tokens_buckets = [2048]
    s.model_name = "ergo"
    s.waiting_order = "fcfs"
    s.prioritize_completed_kv_holding = prioritize_completed_kv_holding
    s._step_trace = None
    s._eviction_log = None
    s._failed_kv_allocation = None
    s._refused_prefill = None
    s._refused_prefill_need = None
    s._prefill_refusal_warned = False
    s.connector = None
    s.grammar_compile_error_reqs = set()
    s.scheduler_config = types.SimpleNamespace(
        async_scheduling=True,
        max_num_batched_tokens=2048,
    )
    s.vllm_config = types.SimpleNamespace(speculative_config=None)
    s.kv_cache_manager = types.SimpleNamespace(
        coordinator=types.SimpleNamespace(last_pool_need=None, sliding_pool=None),
        block_pool=types.SimpleNamespace(get_num_free_blocks=lambda: 4884),
    )
    s._tracked_kv_cache_manager = s.kv_cache_manager
    s._clock = lambda: 100.0
    s._reload_control_file = lambda: None
    s._run_optional = lambda name, fn: None
    s._log_split_pool_free = lambda: None
    s._record_resumed_prefill_ends = lambda out: None
    s._measures_step_times = lambda: False
    s._apply_padding_and_log_stats = lambda out: out
    s._update_state = lambda out: None
    s._running_lora_ids = lambda: set()
    s._fits_lora_slots = lambda req, active: True
    s._is_structured_output_grammar_waiter = lambda req: False
    s._is_blocked_waiting_status = lambda st: st == RequestStatus.WAITING_FOR_REMOTE_KVS
    s.can_schedule = lambda req: True
    s._kv_in_use = lambda: len(s.running)
    s._kv_in_use_for_admission = lambda: len(s.running) + len(s.kv_holding_waiting)
    s._prefill_waits_for_kv_blocks = lambda: False
    s._prefill_end = lambda req: req.num_prompt_tokens
    s._is_prefill_request = lambda req: req.num_computed_tokens < req.num_prompt_tokens
    return s


def test_prioritize_completed_kv_holding_rotates_ready_ahead_of_loading_in_one_call():
    d1 = _make_sched_req("d1", prompt_len=100, computed=150, status=RequestStatus.RUNNING)
    loading = _make_sched_req(
        "kv_loading", prompt_len=1000, computed=0, status=RequestStatus.WAITING_FOR_REMOTE_KVS
    )
    done = _make_sched_req(
        "kv_done", prompt_len=1000, computed=0, status=RequestStatus.WAITING_FOR_REMOTE_KVS
    )
    s = _build_full_stub_scheduler(
        [d1],
        [],
        [loading, done],
        finished_recving={"kv_done"},
        prioritize_completed_kv_holding=True,
    )

    observed = []

    def _fake_base(throttle_prefills=False):
        observed.append(
            (
                [r.request_id for r in s.kv_holding_waiting],
                s.max_num_running_reqs,
                s.max_num_active_reqs,
            )
        )
        # Base inspects head of kv_holding_waiting and checks active cap.
        assert len(s.running) + len(s.kv_holding_waiting) < s.max_num_active_reqs
        head = s.kv_holding_waiting[0]
        assert head.request_id == "kv_done"
        s.kv_holding_waiting.popleft()
        head.status = RequestStatus.RUNNING
        s.running.append(head)
        return _token_output({head.request_id: 512})

    s._call_base_schedule = _fake_base
    out = s._schedule()

    # Completed waiter rotated ahead of still-loading AND promoted in 1 single call!
    assert observed == [(["kv_done", "kv_loading"], 1, 3)]
    assert out.num_scheduled_tokens == {"kv_done": 512}
    assert [r.request_id for r in s.kv_holding_waiting] == ["kv_loading"]
    assert [r.request_id for r in s.running] == ["kv_done", "d1"]


def test_prioritize_completed_kv_holding_hides_blocking_waiting_in_retry():
    d1 = _make_sched_req("d1", prompt_len=100, computed=150, status=RequestStatus.RUNNING)
    blocked_w0 = _make_sched_req("huge_w0", prompt_len=400_000, computed=0)
    done = _make_sched_req(
        "kv_done", prompt_len=1000, computed=0, status=RequestStatus.WAITING_FOR_REMOTE_KVS
    )
    s = _build_full_stub_scheduler(
        [d1],
        [blocked_w0],
        [done],
        finished_recving={"kv_done"},
        prioritize_completed_kv_holding=True,
    )

    waiting_seen_per_call = []

    def _fake_base(throttle_prefills=False):
        waiting_seen_per_call.append([r.request_id for r in s.waiting])
        if s.waiting:
            # Simulate an unschedulable waiting[0] causing an empty stall on pass 1.
            return _empty_output()
        req = s.kv_holding_waiting.popleft()
        req.status = RequestStatus.RUNNING
        s.running.append(req)
        return _token_output({req.request_id: 512})

    s._call_base_schedule = _fake_base
    out = s._schedule()

    # Pass 1 saw huge_w0 and stalled; Step 4a hid waiting so kv_done promoted immediately!
    assert waiting_seen_per_call == [["huge_w0"], []]
    assert out.num_scheduled_tokens == {"kv_done": 512}
    # huge_w0 must be restored intact in self.waiting.
    assert [r.request_id for r in s.waiting] == ["huge_w0"]
    assert [r.request_id for r in s.running] == ["kv_done", "d1"]


def test_skip_decode_holdback_remains_disabled_under_dspark_rows_and_kv_both():
    # Guard invariant: skip_decode_holdback MUST stay False under DSPARK_ROWS
    # (1-token recompute padded to 1 + K rows would overflow pre-planned graph_rows)
    # and under kv_both OffloadingConnector.
    kv_both = types.SimpleNamespace(is_kv_consumer=True, is_kv_producer=True)
    kv_consumer = types.SimpleNamespace(is_kv_consumer=True, is_kv_producer=False)
    assert skip_decode_holdback(kv_both, ()) is False
    assert skip_decode_holdback(kv_both, (32, 64)) is False
    assert skip_decode_holdback(kv_consumer, (32, 64)) is False
    assert skip_decode_holdback(kv_consumer, ()) is True
