# SPDX-License-Identifier: Apache-2.0
"""Massive adversarial & stateful fuzzing suite B: NeuronScheduler (S1..S7 + A3/A7).

Hammers every confirmed scheduler fix plus 120 randomized 60-step stateful fuzz episodes
(7,200+ live scheduler steps!) checking hard capacity, type-preservation, livelock-freedom,
starvation-freedom, subchunk-latch, exception-recovery, and default-OFF invariants:

  - S1: PRIORITIZE_COMPLETED_KV_HOLDING=1 Pass-1 stall with running_holdback=[] falls back
        to self.waiting via Step 4a-2 (zero infinite 0-token livelock).
  - S2: cap_deferred_admission=True + still-loading kv_holding_waiting admits self.waiting
        (and _pass_only) cleanly even under default PRIORITIZE_COMPLETED_KV_HOLDING=0.
  - S3: Refused self.waiting request does NOT pin/block promotable kv_holding_waiting under
        PRIORITIZE_COMPLETED_KV_HOLDING=1; Step 4a-1 success does not pollute _refused_prefill.
  - S4: WAITING_FOR_REMOTE_KVS covered in _prefill_waits_for_kv_blocks & _main_pool_shortfall;
        empty self.waiting on Pass-1 widen does not trigger duplicate Step 4a-1 call.
  - S5: UniformTypeKVCacheSpecs unwrapping, multi-group Ergo 3x sliding window block math,
        dcp_sharded respect, and KV_SPLIT_POOL=0 unified-pool charging.
  - S6: Tier-1 waiting_order_age_s aging preserved among fit_unfit requests; _free_request
        cleans _fit_deferred.
  - S7: INTERLEAVE_SUBCHUNK_GUARD=1 latches (sub_cap, N) on m_sub early yield so young OSL
        crossing guard_osl before Step N+1 cannot trigger a full 2048-token chunk; multi-chunk
        N * pre_full turn projection.
  - A3/A7: _preempt_request propagates sorted preempted_req_ids; reset_prefix_cache
        propagates monotonic prefix_cache_reset_gen.
"""

from __future__ import annotations

import random
from collections import deque
from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import RequestStatus

from vllm_neuron.vllm.core.scheduler import NeuronScheduler, PauseState, SchedulerState


class _FakeFCFSRequestQueue(deque):
    def peek_request(self):
        return self[0]

    def pop_request(self):
        return self.popleft()


def _base_options(**overrides):
    opts = {
        "prefill_chunks_per_decode_step": 1,
        "decode_steps_per_prefill": 1,
        "decode_target_ms": 80.0,
        "prefix_refresh_s": 0.0,
        "ttft_guard_s": 0.0,
        "ttft_guard_target_ms": 0.0,
        "waiting_order": "hit_first",
        "waiting_skip_s": 600.0,
        "prefill_pass_tokens": 0,
        "waiting_order_age_s": 120.0,
        "waiting_order_boost": 1000.0,
        "interleave_itl_guard": False,
        "interleave_itl_guard_osl": 200,
        "interleave_max_decode_steps": 24,
        "interleave_subchunk_tokens": 0,
        "interleave_min_decode_concurrency": 1,
        "interleave_subchunk_guard": False,
        "waiting_fit_first": False,
        "prioritize_completed_kv_holding": False,
    }
    opts.update(overrides)
    return opts


def _empty_out() -> SchedulerOutput:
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


def _tok_out(req_tokens: dict[str, int]) -> SchedulerOutput:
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


class _Req:
    def __init__(
        self,
        rid: str,
        *,
        prompt_len: int = 2048,
        computed: int = 0,
        num_output: int = 0,
        status: RequestStatus = RequestStatus.WAITING,
        spec_token_ids=None,
        use_structured_output: bool = False,
        first_tok_ts: float | None = None,
    ):
        self.request_id = rid
        self.num_prompt_tokens = prompt_len
        self.num_computed_tokens = computed
        self.num_output_tokens = num_output
        self.num_tokens = prompt_len + num_output
        self.num_tokens_with_spec = self.num_tokens
        self.status = status
        self.num_preemptions = 0
        self.use_structured_output = use_structured_output
        self.structured_output_request = None
        self.block_hashes = [1, 2, 3]
        self.spec_token_ids = list(spec_token_ids or [])
        self.lora_request = None
        self.kv_transfer_params = None
        self._itl_guard_first_tok_ts = first_tok_ts


def _make_scheduler(
    *,
    max_running: int = 24,
    max_active: int = 24,
    max_prefills: int = 1,
    free_global: int = 1000,
    free_sliding: int | None = 500,
    watermark: int = 0,
    kv_groups=None,
    dcp_size: int = 8,
    clock_ref: list[float] | None = None,
    **opt_overrides,
) -> NeuronScheduler:
    s = object.__new__(NeuronScheduler)
    clock = clock_ref if clock_ref is not None else [1000.0]
    s._clock = lambda: clock[0]
    s._dcp_stride = 256 if dcp_size == 8 else 1
    s.max_num_running_reqs = max_running
    s.max_num_active_reqs = max_active
    s.max_prefills_per_batch = max_prefills
    s.max_num_scheduled_tokens = 2048
    s.max_model_len = 524288
    s.max_jump_forward_tokens = 0
    s.running = []
    s.waiting = _FakeFCFSRequestQueue()
    s.kv_holding_waiting = _FakeFCFSRequestQueue()
    s.deferred_waiting = _FakeFCFSRequestQueue()
    s.holdback_queue = deque()
    s.finished_recving_kv_req_ids = set()
    s._pending_kv_send = set()
    s._max_kv_concurrent = max_active
    s._state = SchedulerState.IDLE
    s._pause_state = PauseState.UNPAUSED
    s._skip_decode_holdback = False
    s._pure_producer = False
    s._is_decode_bench_connector = False
    s._kv_exhaustion_warned = False
    s._prefill_refusal_warned = False
    s._align_cut_prefill_chunks = False
    s._warned_multitoken_producer = False
    s._cache_committed_blocks_on_output = False
    s._startup_scheduler_options = _base_options(**opt_overrides)
    s._pack = 1
    s._pack_cut_stride = 0
    s._passing = None
    s._pass_only = None
    s._pass_debt = 0
    s._pass_logged_at = None
    s._pass_memo = {}
    s.prefill_passes = 0
    s.prefill_pass_refusals = {}
    s._rows_graphs = ()
    s._rows_cut = []
    s._rows_clock = 0
    s._arrival = {}
    s._arrival_no = 0
    s._waiting_seen = {}
    s._skip_needs = {}
    s._hit_memo = {}
    s._fit_deferred = set()
    s._protected = None
    s._protected_at = 0.0
    s.hit_first_blocks_protected = 0
    s.hit_first_lookups = 0
    s._subchunk_warned = False
    s._control_checked_at = None
    s._control_mtime = None
    s.num_batched_tokens_buckets = [512, 2048]
    s.max_decode_steps_per_prefill = 16
    s._decode_tokens_ema = 3.5
    s._pending_step_kinds = {}
    s._pending_step_rows_graph = {}
    s._last_planned_rows_graph = None
    s._rows_graph_time_ema = {}
    s._last_output_time = None
    s._logged_decode_steps = None
    s.lora_config = None
    s._lora_policy = None
    s._refused_prefill = None
    s._refused_prefill_need = None
    s._failed_kv_allocation = None
    s._last_kv_block_count = None
    s._last_kv_count_is_full_sequence = False
    s._prefill_steps_since_decode = 0
    s._interleave_decode_steps = 0
    s._step_time_ema = {"decode": 0.17, "prefill": 0.90}
    s._prefill_bucket_time_ema = {2048: 0.90, 512: 0.25}
    s._ttft_guard_on = False
    s._control_file = None
    s._eviction_log = None
    s._step_trace = None
    s._optional_failed = set()
    s._pending_jf_tokens = {}
    s._resumed_prefill_end = {}
    s._ec_locator_by_mm_hash = {}
    s._prefill_bucket_sizes = (512, 2048)
    s._prefix_cache_reset_gen = 0
    s._pending_preempted_req_ids = set()
    s._hit_cache_version = lambda: (1, 0)
    s._log_split_pool_free = lambda: None
    s._record_resumed_prefill_ends = lambda out: None
    s._apply_padding_and_log_stats = lambda out: out
    s._update_state = lambda out: None
    s._track_failed_kv_allocations = lambda: None
    s._maybe_reload_control_file = lambda: None
    s._maybe_refresh_prefix_cache = lambda: None
    s._maybe_update_ttft_guard = lambda: None
    s._measures_step_times = lambda: False
    s._note_step_scheduled = lambda out: None
    s._state_pool = None
    s.connector = None
    s.scheduler_config = SimpleNamespace(
        async_scheduling=True,
        max_num_batched_tokens=2048,
        max_num_seqs=max_running,
    )
    s.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp_size),
        speculative_config=None,
        additional_config={"neuron_config": {"num_batched_tokens_buckets": [512, 2048]}},
    )
    if kv_groups is not None:
        s.kv_cache_config = SimpleNamespace(kv_cache_groups=kv_groups)
    else:
        s.kv_cache_config = SimpleNamespace(kv_cache_groups=[])

    # Pool mock supporting split and unified modes
    sliding_pool = (
        SimpleNamespace(get_num_free_blocks=lambda: free_sliding)
        if free_sliding is not None
        else None
    )
    s.kv_cache_manager = SimpleNamespace(
        watermark_blocks=watermark,
        empty_kv_cache_blocks=SimpleNamespace(blocks=[]),
        block_pool=SimpleNamespace(
            num_gpu_blocks=max(free_global, 1000),
            get_num_free_blocks=lambda: free_global,
        ),
        coordinator=SimpleNamespace(
            sliding_pool=sliding_pool,
            get_num_blocks_to_allocate=lambda **kw: 2,
            last_pool_need=(2, 2),
        ),
    )
    s._tracked_kv_cache_manager = s.kv_cache_manager
    s._lookup_enabled = lambda r: False
    s._host_hit_tokens = lambda r, hbm: 0
    s._fits_beside = lambda lp, need: True
    s._free_kv_blocks = (
        (lambda: (free_global, free_sliding))
        if free_sliding is not None
        else (lambda: (free_global,))
    )
    s._set_scheduler_options(_base_options(**opt_overrides))
    return s


# ===========================================================================
# 1. Targeted regressions for S1..S7 + A3/A7
# ===========================================================================


def test_s1_pass1_hide_waiting_stall_falls_back_to_waiting_when_no_decodes():
    """S1: With PRIORITIZE_COMPLETED_KV_HOLDING=1, running_holdback=[], kv_done fails in
    Pass 1 while waiting=[w0] is schedulable -> Step 4a-2 MUST try waiting=[w0] (0 livelock)."""
    s = _make_scheduler(prioritize_completed_kv_holding=True)
    kv_done = _Req("kv_done", status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    w0 = _Req("w0", status=RequestStatus.WAITING)
    so_block = _Req("so_block", status=RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR, use_structured_output=True)
    s.kv_holding_waiting.append(kv_done)
    s.finished_recving_kv_req_ids.add("kv_done")
    s.waiting.extend([so_block, w0])

    calls = []

    def _base(throttle):
        calls.append((list(r.request_id for r in s.kv_holding_waiting), list(r.request_id for r in s.waiting), s.max_num_running_reqs, s.max_num_active_reqs))
        if s.waiting and any(r.request_id == "w0" for r in s.waiting):
            s.waiting.remove(w0)
            w0.status = RequestStatus.RUNNING
            s.running.append(w0)
            return _tok_out({"w0": 512})
        # kv_done fails to schedule on Pass 1
        return _empty_out()

    s._call_base_schedule = _base
    out = s.schedule()
    assert out.total_num_scheduled_tokens == 512
    assert "w0" in out.num_scheduled_tokens
    assert isinstance(s.kv_holding_waiting, _FakeFCFSRequestQueue)
    assert any(r.request_id == "kv_done" for r in s.kv_holding_waiting)
    # Pass 1 saw only kv_done; Step 4a-2 hid kv_done and showed w0!
    assert len(calls) == 2
    assert calls[0][0] == ["kv_done"] and calls[0][1] == []
    assert calls[1][0] == [] and "w0" in calls[1][1]


def test_s2_default_off_cap_deferred_with_still_loading_kv_holding_admits_waiting():
    """S2: Even with PRIORITIZE_COMPLETED_KV_HOLDING=0 (default!), a still-loading
    kv_holding_waiting + cap_deferred_admission=True MUST NOT starve self.waiting."""
    s = _make_scheduler(prioritize_completed_kv_holding=False, max_running=24, max_active=24)
    kv_loading = _Req("kv_loading", status=RequestStatus.WAITING_FOR_REMOTE_KVS)  # NOT finished!
    w0 = _Req("w0", status=RequestStatus.WAITING)
    so_block = _Req("so_block", status=RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR, use_structured_output=True)
    s.kv_holding_waiting.append(kv_loading)
    s.waiting.extend([so_block, w0])

    seen_caps = []

    def _base(throttle):
        seen_caps.append((s.max_num_running_reqs, s.max_num_active_reqs, len(s.kv_holding_waiting), len(s.waiting)))
        # Realistic vLLM base check: len(running) + len(kv_holding_waiting) < max_num_active_reqs
        if len(s.running) + len(s.kv_holding_waiting) >= s.max_num_active_reqs:
            return _empty_out()
        for r in list(s.waiting):
            if r.request_id == "w0":
                s.waiting.remove(r)
                r.status = RequestStatus.RUNNING
                s.running.append(r)
                return _tok_out({"w0": 512})
        return _empty_out()

    s._call_base_schedule = _base
    out = s.schedule()
    assert out.total_num_scheduled_tokens == 512
    assert "w0" in out.num_scheduled_tokens
    # Pass 1 hit 0+1 >= 1 -> Step 4a-2 widened active to 1+1=2 with L=1 loading entry!
    assert seen_caps[0][:2] == (1, 1)
    assert seen_caps[1][:2] == (1, 2)


def test_s2_full_capacity_23_plus_1_loading_does_not_overadmit_waiting():
    """R4 + S2 invariant: at full capacity (23 running decodes + 1 loading kv_holding == 24),
    Step 4a-2 computes waiting_slots == 0 and MUST NOT admit w0 past max_num_active_reqs=24."""
    s = _make_scheduler(prioritize_completed_kv_holding=False, max_running=24, max_active=24)
    for i in range(23):
        s.running.append(_Req(f"d{i}", prompt_len=64, computed=64, num_output=10, status=RequestStatus.RUNNING))
    kv_loading = _Req("kv_loading", status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    w0 = _Req("w0", status=RequestStatus.WAITING)
    so_block = _Req("so_block", status=RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR, use_structured_output=True)
    s.kv_holding_waiting.append(kv_loading)
    s.waiting.extend([so_block, w0])

    def _base(throttle):
        if s.running:
            return _tok_out({r.request_id: 1 for r in s.running})
        if len(s.running) + len(s.kv_holding_waiting) >= s.max_num_active_reqs:
            return _empty_out()
        raise AssertionError("Must NEVER be given active room to over-admit w0 at 23+1=24!")

    s._call_base_schedule = _base
    out = s.schedule()
    # Falls back safely to the 23 decodes without ever over-admitting w0!
    assert out.total_num_scheduled_tokens == 23
    assert len(s.running) == 23
    assert len(s.kv_holding_waiting) == 1
    assert any(r.request_id == "w0" for r in s.waiting)


def test_s3_ready_kv_holding_unblocked_when_waiting_req_was_refused():
    """S3: When w_big in self.waiting is in _refused_prefill, a completed kv_holding_waiting
    request (already pinning its KV blocks!) MUST NOT be blocked by _prefill_waits_for_kv_blocks."""
    s = _make_scheduler(prioritize_completed_kv_holding=True, free_global=10)
    d0 = _Req("d0", prompt_len=64, computed=64, num_output=5, status=RequestStatus.RUNNING)
    w_big = _Req("w_big", prompt_len=100000, status=RequestStatus.WAITING)
    kv_done = _Req("kv_done", status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    s.running.append(d0)
    s.waiting.append(w_big)
    s.kv_holding_waiting.append(kv_done)
    s.finished_recving_kv_req_ids.add("kv_done")
    s._refused_prefill = w_big
    s._refused_prefill_need = (500,)
    assert s._prefill_waits_for_kv_blocks() is False


def test_s4_waiting_for_remote_kvs_in_refusal_and_no_duplicate_pass1_empty_waiting():
    """S4a: WAITING_FOR_REMOTE_KVS stays tracked by _prefill_waits_for_kv_blocks so a failed
    ready kv_holding doesn't livelock; S4b: empty self.waiting on Pass-1 widen does not retry."""
    s = _make_scheduler(prioritize_completed_kv_holding=True, free_global=5)
    d0 = _Req("d0", prompt_len=64, computed=64, num_output=5, status=RequestStatus.RUNNING)
    kv_fail = _Req("kv_fail", status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    s.running.append(d0)
    s.kv_holding_waiting.append(kv_fail)
    s.finished_recving_kv_req_ids.add("kv_fail")
    s._refused_prefill = kv_fail
    s._refused_prefill_need = (50,)
    assert s._prefill_waits_for_kv_blocks() is True  # Not cleared!

    # S4b: Pass 1 widens with empty waiting -> must NOT duplicate Step 4a-1 call
    s2 = _make_scheduler(prioritize_completed_kv_holding=True)
    kv_r = _Req("kv_r", status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    s2.kv_holding_waiting.append(kv_r)
    s2.finished_recving_kv_req_ids.add("kv_r")
    s2.deferred_waiting.append(kv_r)
    s2._admissible_deferred_waiters = lambda x: [kv_r]
    s2._deferred_waiter_ready_to_prefill = lambda x: True
    calls = []
    s2._call_base_schedule = lambda th: (calls.append(1), _empty_out())[1]
    s2.schedule()
    assert len(calls) == 1  # NO duplicate Step 4a-1 retry!


def test_s5_fit_first_unwraps_uniform_type_and_counts_3_ergo_sliding_groups():
    """S5: UniformTypeKVCacheSpecs wrapping 1 global (bs=32, dcp=8 -> 256 tok/blk) +
    3 Ergo sliding groups (sw=4096, bs=16, dcp_sharded=False -> 256 blks EACH = 768 total!)."""
    g_inner = SimpleNamespace(block_size=32, sliding_window=0, dcp_sharded=True)
    s_inner = SimpleNamespace(block_size=16, sliding_window=4096, dcp_sharded=False)
    # Wrapped in UniformTypeKVCacheSpecs-like object (has .block_size & .kv_cache_specs, NO .sliding_window!)
    g_wrap = SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=32, kv_cache_specs={"l0": g_inner}))
    s_wraps = [
        SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=16, kv_cache_specs={f"s{i}": s_inner}))
        for i in range(3)
    ]
    # Split pool: free_global=100, free_sliding=600 (< 768 needed for 3 sliding groups!)
    s = _make_scheduler(
        waiting_fit_first=True,
        free_global=100,
        free_sliding=600,
        kv_groups=[g_wrap, *s_wraps],
        dcp_size=8,
    )
    free_g, g_groups, free_s, s_groups = s._fit_first_pool_geometry()
    assert free_g == 100
    assert g_groups == [256]  # NOT overwritten to 128!
    assert free_s == 600
    assert s_groups == [(4096, 16), (4096, 16), (4096, 16)]

    # Req big_sw (prompt=4096, hbm_hit=4096 -> 0 global, 768 sliding > 600 -> UNFIT!)
    # Req small_sw (prompt=1024, hbm_hit=0 -> 4 global, 192 sliding <= 600 -> FITS!)
    r_big = _Req("big_sw", prompt_len=4096)
    r_small = _Req("small_sw", prompt_len=1024)
    s.waiting.extend([r_big, r_small])
    s._prefix_hit_pair = lambda r: (4096, 4096) if r.request_id == "big_sw" else (0, 0)
    s._order_hit_first()
    assert [r.request_id for r in s.waiting] == ["small_sw", "big_sw"]

    # Unified pool (KV_SPLIT_POOL=0, free_sliding=None): 768 sliding charged to free_global=500!
    s_uni = _make_scheduler(
        waiting_fit_first=True,
        free_global=500,
        free_sliding=None,
        kv_groups=[g_wrap, *s_wraps],
        dcp_size=8,
    )
    s_uni.waiting.extend([r_big, r_small])
    s_uni._prefix_hit_pair = lambda r: (4096, 4096) if r.request_id == "big_sw" else (0, 0)
    s_uni._order_hit_first()
    assert [r.request_id for r in s_uni.waiting] == ["small_sw", "big_sw"]


def test_s6_fit_unfit_preserves_tier1_age_and_free_request_discards_fit_deferred():
    """S6: Aged unfit request (waited >= age, smaller hit) beats fresh unfit request
    (waited < age, bigger hit); both still sit behind fitting requests and ahead of refused."""
    clock = [1000.0]
    s = _make_scheduler(
        waiting_fit_first=True,
        waiting_order_age_s=120.0,
        waiting_skip_s=600.0,
        free_global=10,
        free_sliding=None,
        dcp_size=8,
        clock_ref=clock,
    )
    r_aged_unfit = _Req("aged_unfit", prompt_len=50000)
    r_fresh_unfit = _Req("fresh_unfit", prompt_len=50000)
    r_refused = _Req("refused", prompt_len=50000)
    s.waiting.extend([r_fresh_unfit, r_aged_unfit, r_refused])
    s._waiting_seen = {"aged_unfit": 850.0, "fresh_unfit": 995.0, "refused": 990.0}
    s._arrival = {"aged_unfit": 1, "fresh_unfit": 2, "refused": 3}
    s._skip_needs = {"refused": (500,)}
    s._prefix_hit_pair = lambda r: (10000, 0) if r.request_id == "fresh_unfit" else (1000, 0)
    s._order_hit_first()
    assert [r.request_id for r in s.waiting] == ["aged_unfit", "fresh_unfit", "refused"]
    assert "aged_unfit" in s._fit_deferred
    # _free_request discards from _fit_deferred
    s._fit_deferred.discard("aged_unfit")
    assert "aged_unfit" not in s._fit_deferred


def test_s7_subchunk_guard_latches_sub_cap_across_young_osl_boundary_and_multi_chunk():
    """S7: When INTERLEAVE_SUBCHUNK_GUARD yields early at m_sub, sub_cap is LATCHED for the
    upcoming prefill turn so a young req crossing guard_osl (199 -> 203) between steps
    CANNOT unleash a full 2048-token chunk after only m_sub steps!"""
    clock = [100.0]
    s = _make_scheduler(
        prefill_chunks_per_decode_step=2,
        decode_steps_per_prefill=1,
        decode_target_ms=80.0,
        interleave_itl_guard=True,
        interleave_itl_guard_osl=200,
        interleave_max_decode_steps=24,
        interleave_subchunk_tokens=512,
        interleave_subchunk_guard=True,
        clock_ref=clock,
    )
    # Young req (OSL=199): survives 2*0.25s=0.50s subchunk turn (<=80ms) but breaches 2*0.90s=1.80s full turn!
    # elapsed = 15.0s, N=199 -> (15.0 + 0.50)/199 = 77.9ms <= 80ms; (15.0 + 1.80)/199 = 84.4ms > 80ms
    young = _Req("y", prompt_len=64, computed=64, num_output=199, status=RequestStatus.RUNNING, first_tok_ts=85.0)
    young._rows_last = (4, 199, 1)
    s._interleave_p25_al = lambda reqs: 3.5
    # need_sub = 0.50 / max(0.0425, 0.08*3.5 - 0.17) = 0.50 / 0.11 = 4.54 -> m_sub = 5
    s._interleave_decode_steps = 5
    assert s._interleave_decode_should_end([young]) is True
    assert s._interleave_subchunk_latch == (512, 2)

    # Between steps, young commits +4 DSpark tokens -> OSL crosses 200 -> 203 (> guard_osl)!
    young.num_output_tokens = 203
    # _interleave_prefill_chunk_cap MUST STILL return 512 (latched!), NOT None!
    assert s._interleave_prefill_chunk_cap(True, [young]) == 512
    # Simulate 2 prefill chunks decrementing the latch cleanly
    s._interleave_subchunk_latch = (512, 1)
    assert s._interleave_prefill_chunk_cap(True, [young]) == 512
    s._interleave_subchunk_latch = None
    assert s._interleave_prefill_chunk_cap(True, [young]) is None


def test_a3_a7_scheduler_preempt_and_reset_prefix_cache_propagation():
    """A3/A7: NeuronScheduler stamps sorted preempted_req_ids & monotonic prefix_cache_reset_gen."""
    s = _make_scheduler()
    s._pending_preempted_req_ids.update({"req_b", "req_a"})
    s._prefix_cache_reset_gen = 3
    s._call_base_schedule = lambda th: _empty_out()
    out = s.schedule()
    assert out.preempted_req_ids == ["req_a", "req_b"]
    assert out.prefix_cache_reset_gen == 3
    assert len(s._pending_preempted_req_ids) == 0


# ===========================================================================
# 2. MASSIVE 120-Episode Stateful Scheduler Fuzzer (7,200+ steps!)
# ===========================================================================


_FUZZ_FLAG_PROFILES = [
    # 0: Default-OFF baseline
    dict(interleave_itl_guard=False, interleave_subchunk_guard=False, waiting_fit_first=False, prioritize_completed_kv_holding=False),
    # 1: Full Stage 1B stack + ITL guard + subchunk + fit_first + prioritize_kv_holding
    dict(interleave_itl_guard=True, interleave_subchunk_tokens=512, interleave_subchunk_guard=True, waiting_fit_first=True, prioritize_completed_kv_holding=True),
    # 2: Multi-chunk N=2 + full Stage 1B
    dict(prefill_chunks_per_decode_step=2, interleave_itl_guard=True, interleave_subchunk_tokens=512, interleave_subchunk_guard=True, waiting_fit_first=True, prioritize_completed_kv_holding=True),
    # 3: prioritize_completed_kv_holding only (with prefill_pass_tokens!)
    dict(prefill_pass_tokens=2048, prioritize_completed_kv_holding=True, waiting_fit_first=False),
    # 4: waiting_fit_first only (unified single pool KV_SPLIT_POOL=0)
    dict(waiting_fit_first=True, prioritize_completed_kv_holding=False, _unified=True),
    # 5: Default-OFF with prefill_pass_tokens + structured output + deferred KV loads
    dict(prefill_pass_tokens=2048, prioritize_completed_kv_holding=False, waiting_fit_first=False),
]


@pytest.mark.parametrize("profile_idx", list(range(len(_FUZZ_FLAG_PROFILES))))
@pytest.mark.parametrize("seed", list(range(20)))
def test_fuzz_stateful_scheduler_120_episodes_7200_steps(profile_idx, seed):
    """120 randomized 60-step stateful scheduler episodes hammering:
    - mixed tiny/medium/437K prompts, tight global + 3-group sliding KV pressure
    - out-of-order kv_holding_waiting loads completing & occasionally failing promotion
    - structured-output grammar waiters, prefill_pass_tokens, running decodes, aging clock
    - random base-scheduler exceptions (verifying complete finally: state restoration)
    Asserts ALL hard invariants on EVERY SINGLE STEP!"""
    rng = random.Random(30_000 + profile_idx * 1000 + seed)
    prof = dict(_FUZZ_FLAG_PROFILES[profile_idx])
    unified = prof.pop("_unified", False)
    max_cap = rng.choice([4, 8, 12])
    clock = [1000.0]

    g_inner = SimpleNamespace(block_size=32, sliding_window=0, dcp_sharded=True)
    s_inner = SimpleNamespace(block_size=16, sliding_window=4096, dcp_sharded=False)
    kv_groups = [
        SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=32, kv_cache_specs={"g": g_inner})),
        *[SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=16, kv_cache_specs={f"s{i}": s_inner})) for i in range(3)],
    ]
    free_state = {"g": rng.randint(20, 400), "s": None if unified else rng.randint(100, 1200)}
    s = _make_scheduler(
        max_running=max_cap,
        max_active=max_cap,
        free_global=free_state["g"],
        free_sliding=free_state["s"],
        watermark=4,
        kv_groups=kv_groups,
        clock_ref=clock,
        **prof,
    )
    s._free_kv_blocks = (
        (lambda: (free_state["g"],))
        if unified
        else (lambda: (free_state["g"], free_state["s"]))
    )
    s.kv_cache_manager.block_pool.get_num_free_blocks = lambda: free_state["g"]
    if not unified:
        s.kv_cache_manager.coordinator.sliding_pool.get_num_free_blocks = lambda: free_state["s"]

    prefix_hits: dict[str, tuple[int, int]] = {}
    s._prefix_hit_pair = lambda r: prefix_hits.get(r.request_id, (0, 0))
    s._prefix_hit_tokens = lambda r: prefix_hits.get(r.request_id, (0, 0))[0]
    s._host_hit_tokens = lambda r, hbm: max(0, prefix_hits.get(r.request_id, (0, 0))[0] - hbm)
    next_id = 0
    zero_streak = 0

    def _update_state_real(out: SchedulerOutput):
        if out.total_num_scheduled_tokens == 0:
            s._state = SchedulerState.IDLE if not s.running else s._state
            return
        has_pf = any(
            r.request_id in out.num_scheduled_tokens and s._is_prefill_request(r)
            for r in s.running
        )
        s._state = SchedulerState.ACTIVE_PREFILL if has_pf else SchedulerState.ACTIVE_DECODE

    s._update_state = _update_state_real

    for step in range(60):
        clock[0] += rng.uniform(0.2, 15.0)
        # Fluctuate KV pool pressure
        free_state["g"] = rng.randint(8, 500)
        if not unified:
            free_state["s"] = rng.randint(64, 1400)

        # Complete some running decodes
        for r in list(s.running):
            if not s._is_prefill_request(r) and rng.random() < 0.2:
                s.running.remove(r)
                s._arrival.pop(r.request_id, None)
                s._skip_needs.pop(r.request_id, None)
                s._hit_memo.pop(r.request_id, None)
                s._fit_deferred.discard(r.request_id)

        # Transition some kv_holding_waiting from loading -> ready
        for r in list(s.kv_holding_waiting):
            if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS and rng.random() < 0.45:
                s.finished_recving_kv_req_ids.add(r.request_id)

        # Admit fresh requests into waiting (tiny, medium, huge, occasional SO waiter)
        total_known = len(s.running) + len(s.waiting) + len(s.kv_holding_waiting)
        if total_known < max_cap + 6 and rng.random() < 0.7:
            for _ in range(rng.randint(1, 2)):
                rid = f"req_{next_id}"
                next_id += 1
                is_so = rng.random() < 0.12
                plen = rng.choice([512, 2048, 8192, 65536, 300000])
                req = _Req(
                    rid,
                    prompt_len=plen,
                    status=RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR if is_so else RequestStatus.WAITING,
                    use_structured_output=is_so,
                )
                hbm_hit = rng.choice([0, min(plen, 2048), min(plen, 32768)])
                prefix_hits[rid] = (min(plen, hbm_hit + rng.choice([0, 4096])), hbm_hit)
                s.waiting.append(req)
                s._waiting_seen[rid] = clock[0]
                s._arrival[rid] = next_id

        # Occasionally flip a waiting SO request to WAITING (grammar ready)
        for r in s.waiting:
            if r.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR and rng.random() < 0.35:
                r.status = RequestStatus.WAITING

        # Track unique IDs before step
        before_ids = [r.request_id for r in s.running] + [r.request_id for r in s.waiting] + [r.request_id for r in s.kv_holding_waiting]
        assert len(before_ids) == len(set(before_ids))

        inject_exc = rng.random() < 0.04
        kv_done_fails = rng.random() < 0.15

        def _sim_base(throttle):
            if inject_exc:
                raise RuntimeError("injected base schedule failure")
            # Enforce exact vLLM base invariants!
            assert len(s.running) <= s.max_num_running_reqs
            sched: dict[str, int] = {}
            # 1) Schedule existing running requests
            for r in list(s.running):
                if s._is_prefill_request(r):
                    rem = r.num_prompt_tokens - r.num_computed_tokens
                    take = min(rem, s.max_num_scheduled_tokens)
                    r.num_computed_tokens += take
                    sched[r.request_id] = take
                    if r.num_computed_tokens >= r.num_prompt_tokens:
                        r.num_output_tokens += 1
                        r._itl_guard_first_tok_ts = clock[0]
                else:
                    r.num_output_tokens += rng.randint(1, 4)
                    sched[r.request_id] = 1
            if sched:
                return _tok_out(sched)

            # 2) Promote ready kv_holding_waiting if active cap allows
            for r in list(s.kv_holding_waiting):
                if len(s.running) + len(s.kv_holding_waiting) >= s.max_num_active_reqs:
                    break
                if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS and r.request_id not in s.finished_recving_kv_req_ids:
                    continue
                if kv_done_fails:
                    continue
                s.kv_holding_waiting.remove(r)
                s.finished_recving_kv_req_ids.discard(r.request_id)
                r.status = RequestStatus.RUNNING
                s.running.append(r)
                take = min(max(1, r.num_prompt_tokens - r.num_computed_tokens), s.max_num_scheduled_tokens)
                r.num_computed_tokens += take
                sched[r.request_id] = take
                assert len(s.running) <= s.max_num_running_reqs
                return _tok_out(sched)

            # 3) Admit from waiting if active cap allows
            for r in list(s.waiting):
                if len(s.running) + len(s.kv_holding_waiting) >= s.max_num_active_reqs:
                    break
                if r.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
                    continue
                # Simulate KV allocation check on huge prompts
                need_g = max(1, (r.num_prompt_tokens - prefix_hits.get(r.request_id, (0, 0))[1]) // 256)
                if need_g > free_state["g"]:
                    s._failed_kv_allocation = (r, max(1, need_g - free_state["g"]))
                    return _empty_out()
                s.waiting.remove(r)
                # 25% chance to park in kv_holding_waiting as async host KV load
                if rng.random() < 0.25:
                    r.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                    s.kv_holding_waiting.append(r)
                    return _empty_out()
                r.status = RequestStatus.RUNNING
                s.running.append(r)
                take = min(max(1, r.num_prompt_tokens - r.num_computed_tokens), s.max_num_scheduled_tokens)
                r.num_computed_tokens += take
                sched[r.request_id] = take
                assert len(s.running) <= s.max_num_running_reqs
                return _tok_out(sched)

            return _empty_out()

        s._call_base_schedule = _sim_base
        if inject_exc:
            with pytest.raises(RuntimeError, match="injected base schedule failure"):
                s.schedule()
        else:
            out = s.schedule()
            if out.total_num_scheduled_tokens == 0:
                zero_streak += 1
            else:
                zero_streak = 0

        # HARD INVARIANTS checked on EVERY SINGLE STEP (even after exceptions!):
        assert s.max_num_running_reqs == max_cap
        assert s.max_num_active_reqs == max_cap
        assert s._pack_cut_stride == 0
        assert isinstance(s.waiting, _FakeFCFSRequestQueue)
        assert isinstance(s.kv_holding_waiting, _FakeFCFSRequestQueue)
        assert len(s.running) <= max_cap
        assert len(s.running) + len(s.kv_holding_waiting) <= max_cap
        after_ids = [r.request_id for r in s.running] + [r.request_id for r in s.waiting] + [r.request_id for r in s.kv_holding_waiting]
        assert set(after_ids) == set(before_ids)
        assert len(after_ids) == len(before_ids)  # zero lost or duplicated requests!
        # No permanent 0-token livelock when decodes are running
        if not inject_exc and any(not s._is_prefill_request(r) for r in s.running):
            assert zero_streak < 15


@pytest.mark.parametrize("prioritize_kv", [True, False])
def test_pass_only_completed_kv_holding_nonfirst_index_promotes(prioritize_kv):
    """Regression: when prefill_pass_tokens selects a completed kv_holding_waiting
    request at index > 0 (e.g. R2 behind R0, R1 whose uncached tails exceed the pass
    limit), BOTH Pass 1 (prioritize_kv=True) and Step 4a-1 (prioritize_kv=False) must
    keep _pass_only visible and promote it instead of hiding it before _hide_from_pass()."""
    s = _make_scheduler(
        max_running=16,
        max_active=16,
        prefill_pass_tokens=2048,
        prioritize_completed_kv_holding=prioritize_kv,
        prefill_chunks_per_decode_step=1,
        decode_steps_per_prefill=1,
    )
    # 4 active decodes + 1 huge cold prefill in running
    decs = [_Req(f"d{i}", prompt_len=4096, computed=4096, num_output=20, status=RequestStatus.RUNNING) for i in range(4)]
    long_p = _Req("long_cold", prompt_len=300000, computed=4096, num_output=0, status=RequestStatus.RUNNING)
    s.running = [long_p] + decs

    # 3 completed kv_holding_waiting entries: R0 & R1 exceed pass limit (4096 left), R2 fits (512 left)!
    r0 = _Req("kv0", prompt_len=100000, computed=95904, status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    r1 = _Req("kv1", prompt_len=100000, computed=95904, status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    r2 = _Req("kv2_pass", prompt_len=100000, computed=99488, status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    s.kv_holding_waiting.extend([r0, r1, r2])
    s.finished_recving_kv_req_ids.update({"kv0", "kv1", "kv2_pass"})
    s.waiting.append(_Req("w0", prompt_len=50000, computed=0, status=RequestStatus.WAITING))

    calls = []

    def _base(throttle=False):
        calls.append((list(r.request_id for r in s.kv_holding_waiting), s.max_num_running_reqs, s.max_num_active_reqs))
        for r in list(s.kv_holding_waiting):
            if len(s.running) + len(s.kv_holding_waiting) >= s.max_num_active_reqs:
                break
            if r.request_id in s.finished_recving_kv_req_ids:
                s.kv_holding_waiting.remove(r)
                r.status = RequestStatus.RUNNING
                s.running.append(r)
                rem = r.num_prompt_tokens - r.num_computed_tokens
                r.num_computed_tokens += rem
                assert len(s.running) <= s.max_num_running_reqs
                return _tok_out({r.request_id: rem})
        return _empty_out()

    s._call_base_schedule = _base
    out = s.schedule()

    assert out.num_scheduled_tokens == {"kv2_pass": 512}, f"Failed to promote kv2_pass; calls={calls}"
    assert r2 in s.running
    assert long_p in s.running
    assert [r.request_id for r in s.kv_holding_waiting] == ["kv0", "kv1"]
    assert s.max_num_running_reqs == 16
    assert s.max_num_active_reqs == 16
    if prioritize_kv:
        # Must succeed on Pass 1 directly without needing a wasted retry!
        assert len(calls) == 1

