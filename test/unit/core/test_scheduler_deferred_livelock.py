# SPDX-License-Identifier: Apache-2.0
"""Regression tests for NeuronScheduler deferred KV-fetch + running_holdback livelock."""

from __future__ import annotations

import os
import types
from collections import deque

import pytest

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import RequestStatus

from vllm_neuron.vllm.core.scheduler import NeuronScheduler, PauseState, SchedulerState


class _FakeReq:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _make_req(req_id: str, *, prompt_len: int = 100, computed: int = 0, status=RequestStatus.WAITING):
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


def _empty_output(kv_meta=None, finished_req_ids=None) -> SchedulerOutput:
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[],
        finished_req_ids=set(finished_req_ids or ()),
        free_encoder_mm_hashes=[],
        kv_connector_metadata=kv_meta,
    )


def _token_output(req_tokens: dict[str, int], kv_meta=None) -> SchedulerOutput:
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
        kv_connector_metadata=kv_meta,
    )


def _build_stub_scheduler(running, waiting, kv_holding_waiting, finished_recving):
    s = object.__new__(NeuronScheduler)
    s.running = list(running)
    s.waiting = deque(waiting)
    s.holdback_queue = deque()
    s.kv_holding_waiting = deque(kv_holding_waiting)
    s.deferred_waiting = set()
    s.finished_recving_kv_req_ids = set(finished_recving)
    s.requests = {r.request_id: r for r in list(running) + list(waiting) + list(kv_holding_waiting)}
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


def test_deferred_kv_fetch_livelock_falls_back_to_held_back_decodes():
    """Exact prod scenario: 2 decodes, 14 waiting, 1 completed waiting KV-fetch waiter,
    68% KV free. When base returns 0 tokens with empty OffloadingConnectorMetadata and
    no KV allocation failure, NeuronScheduler must fall back and run the 2 decodes."""
    d1 = _make_req("d1", prompt_len=100, computed=150, status=RequestStatus.RUNNING)
    d2 = _make_req("d2", prompt_len=100, computed=160, status=RequestStatus.RUNNING)
    waiters = [_make_req(f"w{i}", prompt_len=500, computed=0) for i in range(14)]
    deferred = _make_req(
        "kv_done_0",
        prompt_len=1000,
        computed=0,
        status=RequestStatus.WAITING_FOR_REMOTE_KVS,
    )
    s = _build_stub_scheduler([d1, d2], waiters, [deferred], finished_recving={"kv_done_0"})

    empty_offload_meta = types.SimpleNamespace(
        load_jobs={}, store_jobs={}, jobs_to_flush=[]
    )
    calls: list[tuple[list[str], int, int]] = []

    def _fake_base(throttle_prefills=False):
        calls.append(
            (
                [r.request_id for r in s.running],
                s.max_num_running_reqs,
                s.max_num_active_reqs,
            )
        )
        if not s.running:
            # Deferred waiter still unschedulable (returns 0 tokens, empty metadata).
            return _empty_output(kv_meta=empty_offload_meta)
        return _token_output({r.request_id: 1 for r in s.running})

    s._call_base_schedule = _fake_base

    out = s._schedule()

    # Must NOT return a 0-token livelock step: falls back to the 2 held-back decodes!
    assert out.total_num_scheduled_tokens == 2
    assert out.num_scheduled_tokens == {"d1": 1, "d2": 1}
    # Final fallback call ran ONLY the 2 decodes with caps locked to 2 (no prefill mixing!).
    assert calls[-1] == (["d1", "d2"], 2, 2)
    # Queues and caps fully restored.
    assert [r.request_id for r in s.running] == ["d1", "d2"]
    assert len(s.waiting) == 14
    assert s.max_num_running_reqs == 24
    assert s.max_num_active_reqs == 24


def test_completed_kv_holding_waiter_unblocked_by_widened_max_num_active_reqs():
    """If base blocks promotion of kv_holding_waiting because len(running)+len(kv_holding_waiting)
    >= max_num_active_reqs (0 + 1 >= 1), Step 4a retries with max_num_active_reqs=2 and
    max_num_running_reqs=1 and admits the completed deferred waiter immediately."""
    d1 = _make_req("d1", prompt_len=100, computed=150, status=RequestStatus.RUNNING)
    d2 = _make_req("d2", prompt_len=100, computed=160, status=RequestStatus.RUNNING)
    deferred = _make_req(
        "kv_done_0",
        prompt_len=1000,
        computed=0,
        status=RequestStatus.WAITING_FOR_REMOTE_KVS,
    )
    s = _build_stub_scheduler([d1, d2], [], [deferred], finished_recving={"kv_done_0"})

    calls: list[tuple[int, int]] = []

    def _fake_base(throttle_prefills=False):
        calls.append((s.max_num_running_reqs, s.max_num_active_reqs))
        if len(s.running) + len(s.kv_holding_waiting) >= s.max_num_active_reqs:
            return _empty_output()
        # Promote deferred waiter into running and schedule its prompt chunk!
        req = s.kv_holding_waiting.popleft()
        req.status = RequestStatus.RUNNING
        s.running.append(req)
        return _token_output({req.request_id: 512})

    s._call_base_schedule = _fake_base

    out = s._schedule()

    assert calls == [(1, 1), (1, 2)]
    assert out.total_num_scheduled_tokens == 512
    assert out.num_scheduled_tokens == {"kv_done_0": 512}
    assert [r.request_id for r in s.running] == ["kv_done_0", "d1", "d2"]
    assert s.max_num_running_reqs == 24
    assert s.max_num_active_reqs == 24


def test_legitimate_async_kv_load_kickoff_is_not_clobbered():
    """When base returns 0 tokens because it started a real async KV load
    (load_jobs non-empty or kv_holding_waiting grew), do NOT drop it for decodes."""
    d1 = _make_req("d1", prompt_len=100, computed=150, status=RequestStatus.RUNNING)
    w0 = _make_req("w0", prompt_len=500, computed=0)
    s = _build_stub_scheduler([d1], [w0], [], finished_recving=set())

    active_load_meta = types.SimpleNamespace(
        load_jobs={42: ("w0", [0, 1])}, store_jobs={}, jobs_to_flush=[]
    )
    call_count = 0

    def _fake_base(throttle_prefills=False):
        nonlocal call_count
        call_count += 1
        # Simulate base parking w0 into kv_holding_waiting and emitting load_jobs.
        req = s.waiting.popleft()
        req.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        s.kv_holding_waiting.append(req)
        return _empty_output(kv_meta=active_load_meta)

    s._call_base_schedule = _fake_base

    out = s._schedule()

    assert call_count == 1
    assert out.total_num_scheduled_tokens == 0
    assert out.kv_connector_metadata is active_load_meta
    assert [r.request_id for r in s.running] == ["d1"]


def test_real_kv_allocation_failure_uses_existing_refusal_path():
    """When _failed_kv_allocation is set, keep existing _note_prefill_refusal behavior."""
    d1 = _make_req("d1", prompt_len=100, computed=150, status=RequestStatus.RUNNING)
    w0 = _make_req("w0", prompt_len=500, computed=0)
    s = _build_stub_scheduler([d1], [w0], [], finished_recving=set())

    call_count = 0

    def _fake_base(throttle_prefills=False):
        nonlocal call_count
        call_count += 1
        s._failed_kv_allocation = (w0, 10)
        return _empty_output()

    s._call_base_schedule = _fake_base
    s._free_kv_blocks = lambda: (5,)

    out = s._schedule()

    assert call_count == 1
    assert out.total_num_scheduled_tokens == 0
    assert s._refused_prefill is w0
    assert s._refused_prefill_need == (15,)


def test_connector_meta_has_work_covers_offloading_multi_and_custom():
    assert NeuronScheduler._connector_meta_has_work(None) is False
    assert (
        NeuronScheduler._connector_meta_has_work(
            types.SimpleNamespace(load_jobs={}, store_jobs={}, jobs_to_flush=[])
        )
        is False
    )
    assert (
        NeuronScheduler._connector_meta_has_work(
            types.SimpleNamespace(load_jobs={1: "x"}, store_jobs={}, jobs_to_flush=[])
        )
        is True
    )
    assert (
        NeuronScheduler._connector_meta_has_work(
            types.SimpleNamespace(
                connectors={
                    "a": types.SimpleNamespace(load_jobs={}, store_jobs={}),
                    "b": types.SimpleNamespace(reqs_to_recv={}),
                }
            )
        )
        is False
    )
    assert (
        NeuronScheduler._connector_meta_has_work(
            types.SimpleNamespace(
                connectors={
                    "a": types.SimpleNamespace(load_jobs={}, store_jobs={}),
                    "b": types.SimpleNamespace(reqs_to_recv={"r1": 1}),
                }
            )
        )
        is True
    )
    # Unknown connector metadata class: conservative True.
    assert NeuronScheduler._connector_meta_has_work(types.SimpleNamespace(foo=1)) is True


def test_completed_kv_holding_waiter_unblocked_even_with_zero_running_decodes():
    """Even with 0 running decodes, Step 4a widens max_num_active_reqs so a completed
    kv_holding_waiting waiter is promoted instead of spinning forever."""
    deferred = _make_req(
        "kv_done_0",
        prompt_len=1000,
        computed=0,
        status=RequestStatus.WAITING_FOR_REMOTE_KVS,
    )
    s = _build_stub_scheduler([], [], [deferred], finished_recving={"kv_done_0"})

    calls: list[tuple[int, int]] = []

    def _fake_base(throttle_prefills=False):
        calls.append((s.max_num_running_reqs, s.max_num_active_reqs))
        if len(s.running) + len(s.kv_holding_waiting) >= s.max_num_active_reqs:
            return _empty_output()
        req = s.kv_holding_waiting.popleft()
        req.status = RequestStatus.RUNNING
        s.running.append(req)
        return _token_output({req.request_id: 512})

    s._call_base_schedule = _fake_base

    out = s._schedule()

    assert calls == [(1, 1), (1, 2)]
    assert out.total_num_scheduled_tokens == 512
    assert out.num_scheduled_tokens == {"kv_done_0": 512}
    assert [r.request_id for r in s.running] == ["kv_done_0"]
    assert s.max_num_running_reqs == 24
    assert s.max_num_active_reqs == 24


def test_decode_fallback_invokes_dspark_rows_sharing_and_restores_drafts():
    """When falling back to decodes with DSPARK_ROWS active, _share_verify_rows and
    _restore_unscheduled_drafts must execute on the restored decode batch."""
    d1 = _make_req("d1", prompt_len=100, computed=150, status=RequestStatus.RUNNING)
    d2 = _make_req("d2", prompt_len=100, computed=160, status=RequestStatus.RUNNING)
    deferred = _make_req(
        "kv_done_0",
        prompt_len=1000,
        computed=0,
        status=RequestStatus.WAITING_FOR_REMOTE_KVS,
    )
    s = _build_stub_scheduler([d1, d2], [], [deferred], finished_recving={"kv_done_0"})
    s._rows_graphs = (32, 64)

    share_seen_running: list[list[str]] = []
    restored_outputs: list[SchedulerOutput] = []

    def _fake_share():
        share_seen_running.append([r.request_id for r in s.running])
        if s.running:
            s._rows_cut = [(s.running[0], [999])]

    def _fake_restore(out):
        restored_outputs.append(out)
        s._rows_cut = []

    s._share_verify_rows = _fake_share
    s._restore_unscheduled_drafts = _fake_restore

    def _fake_base(throttle_prefills=False):
        if not s.running:
            return _empty_output()
        return _token_output({r.request_id: 4 for r in s.running})

    s._call_base_schedule = _fake_base

    out = s._schedule()

    assert out.total_num_scheduled_tokens == 8
    assert share_seen_running == [[], ["d1", "d2"]]
    assert len(restored_outputs) == 1
    assert restored_outputs[0] is out


def test_finished_req_or_encoder_side_effects_are_not_clobbered():
    """A 0-token output with finished_req_ids or free_encoder_mm_hashes must not be dropped."""
    d1 = _make_req("d1", prompt_len=100, computed=150, status=RequestStatus.RUNNING)
    w0 = _make_req("w0", prompt_len=500, computed=0)
    s = _build_stub_scheduler([d1], [w0], [], finished_recving=set())

    call_count = 0

    def _fake_base(throttle_prefills=False):
        nonlocal call_count
        call_count += 1
        return _empty_output(finished_req_ids={"gone_0"})

    s._call_base_schedule = _fake_base

    out = s._schedule()

    assert call_count == 1
    assert out.total_num_scheduled_tokens == 0
    assert out.finished_req_ids == {"gone_0"}


def test_interleave_decode_empty_step_falls_back_to_held_back_prefill(caplog):
    """Exact 7.1-min Trn2 stall repro: Branch 3.0 hides an active prefill P_long
    to give [z1, z2] a decode turn, base skips both decodes (0 tokens, no KV work).
    NeuronScheduler must immediately fall back to P_long in the same step instead
    of leaving _prefill_steps_since_decode >= 1 and livelocking forever."""
    p_long = _make_req("p_long", prompt_len=200_000, computed=4096, status=RequestStatus.RUNNING)
    z1 = _make_req("z1", prompt_len=1000, computed=1107, status=RequestStatus.RUNNING)
    z1.num_output_placeholders = 8
    z1.max_tokens = 100
    z2 = _make_req("z2", prompt_len=1000, computed=1107, status=RequestStatus.RUNNING)
    z2.num_output_placeholders = 8
    z2.max_tokens = 100
    waiters = [_make_req(f"w{i}", prompt_len=5000, computed=0) for i in range(4)]

    s = _build_stub_scheduler([p_long, z1, z2], waiters, [], finished_recving=set())
    s._prefill_steps_since_decode = 1
    s._interleave_decode_steps = 0
    s._state = SchedulerState.ACTIVE_PREFILL
    s.can_schedule = lambda req: not s.has_prefill_in_running

    calls: list[tuple[list[str], int, int]] = []

    def _fake_base(throttle_prefills=False):
        rids = [r.request_id for r in s.running]
        calls.append((rids, s.max_num_running_reqs, s.max_num_active_reqs))
        if rids == ["z1", "z2"]:
            # Base skips both z1 & z2 (e.g. async max_tokens L664 holdback).
            return _empty_output()
        if rids == ["p_long"]:
            p_long.num_computed_tokens += 2048
            return _token_output({"p_long": 2048})
        return _empty_output()

    s._call_base_schedule = _fake_base

    with caplog.at_level("WARNING"):
        out = s._schedule()

    # Must have tried [z1, z2] (caps 2, 2), then immediately fallen back to [p_long]
    # with caps strictly pinned to len(running)=1 so no second prefill can be admitted.
    assert calls[0] == (["z1", "z2"], 2, 2)
    assert calls[1] == (["p_long"], 1, 1)
    assert out.total_num_scheduled_tokens == 2048
    assert out.num_scheduled_tokens == {"p_long": 2048}
    assert set(r.request_id for r in s.running) == {"p_long", "z1", "z2"}
    assert len(s.waiting) == 4
    assert s.max_num_running_reqs == 24
    assert s.max_num_active_reqs == 24
    assert "yielding decode turn to prevent livelock" in caplog.text


def test_interleave_decode_empty_step_with_waiting_prefill_resets_turn():
    """Branch 3.0 with only unschedulable decodes and a waiting prefill (no running
    prefill) must reset _prefill_steps_since_decode = 0 so the very next schedule()
    enters Branch 3.2 and admits the waiting prefill instead of spinning forever."""
    z1 = _make_req("z1", prompt_len=1000, computed=1107, status=RequestStatus.RUNNING)
    z1.num_output_placeholders = 8
    z1.max_tokens = 100
    w0 = _make_req("w0", prompt_len=4096, computed=0)

    s = _build_stub_scheduler([z1], [w0], [], finished_recving=set())
    s._prefill_steps_since_decode = 1
    s._interleave_decode_steps = 0

    def _fake_base(throttle_prefills=False):
        if s.running:
            return _empty_output()
        req = s.waiting.popleft()
        req.status = RequestStatus.RUNNING
        req.num_computed_tokens = 2048
        s.running.append(req)
        return _token_output({req.request_id: 2048})

    s._call_base_schedule = _fake_base

    # Step 1: Branch 3.0 sees z1 schedule 0 tokens -> yields decode turn.
    out1 = s._schedule()
    assert out1.total_num_scheduled_tokens == 0
    assert s._prefill_steps_since_decode == 0
    assert s._interleave_decode_steps == 0

    # Step 2: Now enters Branch 3.2 and schedules w0!
    out2 = s._schedule()
    assert out2.total_num_scheduled_tokens == 2048
    assert out2.num_scheduled_tokens == {"w0": 2048}


def test_async_empty_decode_output_rolls_back_leaked_placeholders(caplog):
    """If an async non-prefill-chunk step that added placeholders receives empty
    sampled_token_ids for a still-running request, _update_from_output must roll
    back the leaked placeholders and computed tokens instead of leaving an immortal
    L664 zombie."""
    from vllm_neuron.vllm.core.scheduler import NeuronAsyncScheduler

    req = _make_req("d1", prompt_len=1000, computed=1057, status=RequestStatus.RUNNING)
    req.num_output_tokens = 50
    req.max_tokens = 51
    req.num_output_placeholders = 8
    req.is_prefill_chunk = False
    req.is_finished = lambda: False
    req.pooling_params = None

    s = _build_stub_scheduler([req], [], [], finished_recving=set())
    s.__class__ = NeuronAsyncScheduler
    s._grammar_output_cache = None
    s._pending_kv_send = set()
    s._ec_locator_by_mm_hash = {}
    s.interleave_itl_guard = False
    s._control_file = None
    s.num_sampled_tokens_per_step = 1

    sched_out = _token_output({"d1": 8})
    sched_out.scheduled_spec_decode_tokens = {"d1": [-1] * 7}
    sched_out._neuron_added_placeholders = {"d1": 8}

    # Model runner erroneously returned [] for d1!
    mro = types.SimpleNamespace(
        req_ids=["d1"],
        req_id_to_index={"d1": 0},
        sampled_token_ids=[[]],
        kv_connector_output=None,
        ec_connector_output=None,
    )

    # Simulate base Scheduler.update_from_output skipping d1 because sampled_token_ids[0] == [].
    orig_super = NeuronAsyncScheduler.__mro__[2].update_from_output
    try:
        from unittest.mock import patch

        with patch.object(
            NeuronAsyncScheduler.__mro__[2],
            "update_from_output",
            return_value={},
        ):
            with caplog.at_level("WARNING"):
                s._update_from_output(sched_out, mro)
    finally:
        _ = orig_super

    assert req.num_output_placeholders == 0
    assert req.num_computed_tokens == 1049
    assert "rolled back placeholders and computed tokens" in caplog.text
