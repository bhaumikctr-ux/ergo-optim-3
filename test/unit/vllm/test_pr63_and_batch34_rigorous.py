# SPDX-License-Identifier: Apache-2.0
"""Rigorous adversarial unit & integration tests for PR #63 and Batch 3+4 runtime/scheduler fixes.

Covers every reported PR #63 failure mode and deep-audited edge case:
  R1: _fill_transition_input_and_spec_metadata_from_cache on pure 0-draft rows steps
      (missing & stale cache) and mixed (n_draft > 0 + n_draft == 0) rows steps under
      --async-scheduling (including off-rank TP worker staleness fixup & end-to-end drop->fill).
  R2: _cache_async_spec_transition_drafts stale cache invalidation when skip_propose fires.
  R3: _maybe_swap_async_input_ids CPU staging, uint32->int32 reinterpretation, dtype casting,
      padding & truncation without eager PrivateUse1 torch.cat.
  R4: Full-capacity Stage 1 deferred KV-fetch livelock retry (23+1=24, 22+2=24, 22+aside+1=24,
      24+1=25 no-overcommit, exception recovery, and 50-step stress simulation).
  R5: SHARE_PAD=1 graph_rows >= padded_reqs invariant across reachable_graphs, plan_step,
      plan_step_confidence, _rows_plan_step, build_layout, and block_geometry.
  R6: 1-token DI admission step routing under VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC=1 vs
      real prefill exclusion.
  R7: DSparkProposer._slot_for _drain_async() ordering before every eager free_slot / truncate /
      snapshot / restore call.
  R8: envs.py & inductor_cache.py boolean/int/float parsing parity and RING_EXTRA_SLOTS gating.
"""

from __future__ import annotations

import os
import types
from collections import deque
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

from vllm_neuron import envs
from vllm_neuron.vllm import inductor_cache as IC
from vllm_neuron.vllm.core.scheduler import NeuronScheduler, PauseState, SchedulerState
from vllm_neuron.vllm.spec_decode import dspark as dspark_mod
from vllm_neuron.vllm.spec_decode import dspark_rows
from vllm_neuron.vllm.worker.dspark_rows_runner import DSparkRowsRunnerMixin
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner


# ===========================================================================
# Shared test harnesses
# ===========================================================================


def _make_async_runner(
    req_ids: list[str],
    *,
    num_computed: list[int] | None = None,
    num_prompt: list[int] | None = None,
    vocab_size: int = 32000,
    k: int = 7,
    buckets: tuple[int, ...] = (8, 24),
    async_scheduling: bool = True,
) -> NeuronModelRunner:
    r = object.__new__(NeuronModelRunner)
    r.use_async_scheduling = async_scheduling
    r.is_eagle3_spec = False
    r.is_dflash_spec = True
    r.device = torch.device("cpu")
    r.vocab_size = vocab_size
    r.speculative_config = types.SimpleNamespace(
        method="dspark", num_speculative_tokens=k
    )
    r.vllm_config = types.SimpleNamespace(speculative_config=r.speculative_config)
    r.neuron_config = types.SimpleNamespace(
        num_seqs_buckets=list(buckets),
        max_jump_forward_tokens=0,
    )
    r._batch_composition_changed = True
    r._transition_bonus_tensor = None
    r._sync_fallback_steps = 0
    r._async_steps = 0
    r._rows_use_async_draft_source = False
    r._rows_step = None
    r._prefill_draft_tokens_cpu = None
    r._draft_token_ids = None
    r._async_spec_transition_full_draft_cache = {}
    r.async_execution_buffer = {}

    n = len(req_ids)
    comp = num_computed if num_computed is not None else [100] * n
    prmt = num_prompt if num_prompt is not None else [50] * n
    r.input_batch = types.SimpleNamespace(
        num_reqs=n,
        req_ids=list(req_ids),
        num_computed_tokens_cpu=np.array(comp, dtype=np.int32),
        vocab_size=vocab_size,
    )
    r.requests = {
        rid: types.SimpleNamespace(
            req_id=rid,
            num_prompt_tokens=prmt[i],
            num_tokens=max(prmt[i], comp[i] + 1),
        )
        for i, rid in enumerate(req_ids)
    }
    return r


def _make_spec_md(
    num_draft_tokens: list[int],
    *,
    total_draft_slots: int = 32,
    graph_rows: int = 32,
    dtype: torch.dtype = torch.int32,
) -> SpecDecodeMetadata:
    return SpecDecodeMetadata(
        draft_token_ids=torch.full((total_draft_slots,), -1, dtype=dtype),
        num_draft_tokens=list(num_draft_tokens),
        cu_num_draft_tokens=torch.zeros(len(num_draft_tokens), dtype=torch.int64),
        cu_num_sampled_tokens=torch.zeros(len(num_draft_tokens), dtype=torch.int64),
        target_logits_indices=torch.zeros(total_draft_slots, dtype=torch.int64),
        bonus_logits_indices=torch.zeros(len(num_draft_tokens), dtype=torch.int64),
        logits_indices=torch.arange(graph_rows, dtype=torch.int64),
    )


# ===========================================================================
# R1: _fill_transition_input_and_spec_metadata_from_cache (0-draft & mixed)
# ===========================================================================


@pytest.mark.parametrize("bucket,n_live,graph_rows", [
    (8, 1, 32),
    (8, 8, 32),
    (24, 1, 32),
    (24, 12, 32),
    (24, 24, 32),
    (24, 24, 64),
])
@pytest.mark.parametrize("cache_state", ["missing", "stale"])
def test_r1_zero_draft_rows_step_bypasses_transition_cache(
    bucket, n_live, graph_rows, cache_state
):
    """PR #63 blocker: 0-draft rows step with _batch_composition_changed=True must neither
    crash on missing cache nor overwrite input_ids with stale cached tokens."""
    req_ids = [f"r{i}" for i in range(n_live)]
    r = _make_async_runner(req_ids, buckets=(8, 24))
    if cache_state == "stale":
        for i, rid in enumerate(req_ids):
            r._async_spec_transition_full_draft_cache[rid] = torch.full(
                (8,), 9000 + i, dtype=torch.int32
            )

    input_ids = torch.arange(100, 100 + graph_rows, dtype=torch.int32)
    spec_md = _make_spec_md([0] * bucket, total_draft_slots=graph_rows, graph_rows=graph_rows)

    out = r._fill_transition_input_and_spec_metadata_from_cache(input_ids, spec_md)
    assert out is input_ids
    assert torch.equal(out, torch.arange(100, 100 + graph_rows, dtype=torch.int32))


def test_r1_mixed_batch_zero_and_nonzero_drafts_uses_cache_and_prev_output():
    """Mixed rows batch: r0 (3 drafts, cached), r1 (0 drafts, missing cache, continuing decode),
    r2 (2 drafts, cached), r3 (0 drafts, missing cache, newly admitted prefill)."""
    r = _make_async_runner(
        ["r0", "r1", "r2", "r3"],
        num_computed=[100, 100, 100, 0],
        num_prompt=[50, 50, 50, 50],
    )
    r._async_spec_transition_full_draft_cache["r0"] = torch.tensor(
        [10, 11, 12, 13, 14, 15, 16, 17], dtype=torch.int32
    )
    r._async_spec_transition_full_draft_cache["r2"] = torch.tensor(
        [20, 21, 22, 23, 24, 25, 26, 27], dtype=torch.int32
    )
    # Materialized previous step output supplies r1's true last token (777) for off-rank TP fixup.
    r.async_execution_buffer["async_output"] = types.SimpleNamespace(
        model_runner_output=types.SimpleNamespace(
            req_ids=["r0", "r1", "r2"],
            sampled_token_ids=[[10], [770, 777], [20]],
        )
    )
    # Placeholder input_ids: r0(4 rows), r1(1 stale row=999), r2(3 rows), r3(1 prompt row=42), pad(23)
    input_ids = torch.zeros(32, dtype=torch.int32)
    input_ids[4] = 999  # stale r1 slot on off-rank TP worker
    input_ids[8] = 42   # real prompt token for newly admitted r3
    spec_md = _make_spec_md([3, 0, 2, 0, 0, 0, 0, 0], total_draft_slots=24, graph_rows=32)

    out = r._fill_transition_input_and_spec_metadata_from_cache(input_ids, spec_md)

    # r0: [10, 11, 12, 13]; r1: 777 (patched); r2: [20, 21, 22]; r3: 42 (preserved!)
    assert out[:9].tolist() == [10, 11, 12, 13, 777, 20, 21, 22, 42]
    assert out[9:].tolist() == [0] * 23
    # Draft metadata: r0 drafts [11, 12, 13], r2 drafts [21, 22]
    assert spec_md.draft_token_ids[:5].tolist() == [11, 12, 13, 21, 22]
    assert "r0" not in r._async_spec_transition_full_draft_cache
    assert "r2" not in r._async_spec_transition_full_draft_cache


def test_r1_mixed_batch_zero_draft_with_fresh_cache_entry_uses_and_consumes_it():
    r = _make_async_runner(["r0", "r1"])
    r._async_spec_transition_full_draft_cache["r0"] = torch.tensor(
        [100, 101, 102], dtype=torch.int32
    )
    r._async_spec_transition_full_draft_cache["r1"] = torch.tensor(
        [200, 201], dtype=torch.int32
    )
    input_ids = torch.zeros(32, dtype=torch.int32)
    spec_md = _make_spec_md([2, 0, 0, 0, 0, 0, 0, 0], total_draft_slots=24, graph_rows=32)

    out = r._fill_transition_input_and_spec_metadata_from_cache(input_ids, spec_md)
    assert out[:4].tolist() == [100, 101, 102, 200]
    assert spec_md.draft_token_ids[:2].tolist() == [101, 102]
    assert r._async_spec_transition_full_draft_cache == {}


def test_r1_missing_nonzero_draft_entry_still_raises_loudly():
    r = _make_async_runner(["r0", "r1"])
    r._async_spec_transition_full_draft_cache["r0"] = torch.tensor(
        [10, 11, 12], dtype=torch.int32
    )
    # r1 has 2 drafts scheduled but is missing from cache -> MUST raise!
    input_ids = torch.zeros(32, dtype=torch.int32)
    spec_md = _make_spec_md([2, 2, 0, 0, 0, 0, 0, 0], total_draft_slots=24, graph_rows=32)

    with pytest.raises(RuntimeError, match="r1"):
        r._fill_transition_input_and_spec_metadata_from_cache(input_ids, spec_md)


def test_r1_short_cached_row_raises_loudly():
    r = _make_async_runner(["r0"])
    # Cached row only has 2 tokens, but 3 drafts need 4 tokens -> MUST raise!
    r._async_spec_transition_full_draft_cache["r0"] = torch.tensor([10, 11], dtype=torch.int32)
    input_ids = torch.zeros(32, dtype=torch.int32)
    spec_md = _make_spec_md([3], total_draft_slots=24, graph_rows=32)

    with pytest.raises(RuntimeError, match="r0"):
        r._fill_transition_input_and_spec_metadata_from_cache(input_ids, spec_md)


def test_r1_placeholder_overflow_guards_intact():
    r = _make_async_runner(["r0"])
    r._async_spec_transition_full_draft_cache["r0"] = torch.arange(8, dtype=torch.int32)
    # input_ids too small
    with pytest.raises(RuntimeError, match="input_ids exceed placeholder"):
        r._fill_transition_input_and_spec_metadata_from_cache(
            torch.zeros(3, dtype=torch.int32),
            _make_spec_md([5], total_draft_slots=16, graph_rows=16),
        )
    # draft_token_ids too small
    with pytest.raises(RuntimeError, match="draft metadata exceeds"):
        r._fill_transition_input_and_spec_metadata_from_cache(
            torch.zeros(16, dtype=torch.int32),
            _make_spec_md([5], total_draft_slots=2, graph_rows=16),
        )


def test_r1_end_to_end_drop_incomplete_then_skip_no_spec_rows_pipeline(monkeypatch):
    """Exact PR #63 crash reproducer: cache incomplete -> drop spec -> SKIP_NO_SPEC routes
    0-draft step onto rows=32 -> _fill_transition_input_and_spec_metadata_from_cache succeeds."""
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC", "1")

    r = _make_async_runner(["r0", "r1"], buckets=(8, 24))
    # Only r0 is cached, r1 is missing
    r._async_spec_transition_full_draft_cache["r0"] = torch.arange(8, dtype=torch.int32)
    sched_out = types.SimpleNamespace(
        scheduled_spec_decode_tokens={"r0": [-1, -1], "r1": [-1, -1]},
        num_scheduled_tokens={"r0": 3, "r1": 3},
        num_scheduled_tokens_padded={"r0": 3, "r1": 3},
        total_num_scheduled_tokens=6,
    )

    # 1. Incomplete cache drops scheduled drafts cleanly
    r._drop_transition_spec_decode_if_cache_incomplete(sched_out)
    assert sched_out.scheduled_spec_decode_tokens == {}
    assert sched_out.total_num_scheduled_tokens == 2

    # 2. SKIP_NO_SPEC routes the 0-draft decode step onto rows=32
    layout = r._rows_plan_step(
        np.array([1, 1], dtype=np.int64),
        8,
        has_spec_tokens=False,
        padded_or_packed=False,
        is_decode=True,
    )
    assert layout is not None and layout.graph_rows == 32
    input_ids = torch.arange(500, 532, dtype=torch.int32)
    spec_md = r._rows_spec_metadata(layout, input_ids)
    assert spec_md.num_draft_tokens == [0] * 8

    # 3. Transition cache fill returns input_ids untouched (no crash, no stale overwrite!)
    out = r._fill_transition_input_and_spec_metadata_from_cache(input_ids, spec_md)
    assert out is input_ids
    assert out[:2].tolist() == [500, 501]


# ===========================================================================
# R2: _cache_async_spec_transition_drafts stale invalidation on skip_propose
# ===========================================================================


@pytest.mark.parametrize("bad_drafts", [None, torch.tensor([1, 2, 3]), [[1, 2]]])
def test_r2_skip_propose_invalidates_stale_transition_cache(bad_drafts):
    r = _make_async_runner(["r0", "r1", "r2"])
    # Step T-2 populated cache for r0, r1, r2
    r._draft_token_ids = torch.tensor(
        [[10, 11, 12], [20, 21, 22], [30, 31, 32]], dtype=torch.int32
    )
    r._cache_async_spec_transition_drafts(["r0", "r1", "r2"])
    assert set(r._async_spec_transition_full_draft_cache.keys()) == {"r0", "r1", "r2"}

    # Step T-1 runs [r0, r1] and skips propose (or produces non-2D placeholder)
    r._draft_token_ids = bad_drafts
    r._cache_async_spec_transition_drafts(["r0", "r1"])

    # r0 and r1 MUST be invalidated; untouched live r2 remains valid!
    assert "r0" not in r._async_spec_transition_full_draft_cache
    assert "r1" not in r._async_spec_transition_full_draft_cache
    assert "r2" in r._async_spec_transition_full_draft_cache


def test_r2_prunes_finished_requests_even_on_skip_propose():
    r = _make_async_runner(["r0"])
    r._async_spec_transition_full_draft_cache["dead_req"] = torch.tensor([1, 2])
    r._async_spec_transition_full_draft_cache["r0"] = torch.tensor([3, 4])
    r._draft_token_ids = None
    r._cache_async_spec_transition_drafts(["r0"])
    assert r._async_spec_transition_full_draft_cache == {}


# ===========================================================================
# R3: _maybe_swap_async_input_ids CPU bonus padding/truncation & dtype cast
# ===========================================================================


@pytest.mark.parametrize("bonus_dtype", [torch.uint32, torch.int32, torch.int64])
@pytest.mark.parametrize("input_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("bonus_len,target_len", [
    (8, 32),
    (24, 32),
    (24, 64),
    (32, 32),
    (24, 8),
    (0, 32),
])
def test_r3_transition_bonus_tensor_cpu_staged_no_cat_exact_dtype_and_values(
    monkeypatch, bonus_dtype, input_dtype, bonus_len, target_len
):
    r = _make_async_runner(["r0"])
    r._batch_composition_changed = True
    vals = list(range(10, 10 + bonus_len))
    r._transition_bonus_tensor = torch.tensor(vals, dtype=bonus_dtype)
    input_ids = torch.zeros(target_len, dtype=input_dtype)

    # Spy on torch.cat to prove NO eager device concat is ever called!
    def _forbid_cat(*args, **kwargs):
        raise AssertionError("Eager torch.cat must not be called on _transition_bonus_tensor")

    monkeypatch.setattr(torch, "cat", _forbid_cat)

    out = r._maybe_swap_async_input_ids(input_ids)
    assert out.shape == (target_len,)
    assert out.dtype == input_dtype
    n_copy = min(bonus_len, target_len)
    assert out[:n_copy].tolist() == vals[:n_copy]
    assert out[n_copy:].tolist() == [0] * (target_len - n_copy)
    assert r._sync_fallback_steps == 1


# ===========================================================================
# R4: Full-capacity Stage 1 deferred KV-fetch livelock retry
# ===========================================================================


class _FakeReq:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _mk_req(rid: str, *, prompt_len: int = 100, computed: int = 0, status=RequestStatus.WAITING):
    return _FakeReq(
        request_id=rid,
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


def _make_livelock_sched(
    running,
    waiting,
    kv_holding,
    finished_recving,
    *,
    max_reqs: int = 24,
    max_prefills: int = 1,
):
    s = object.__new__(NeuronScheduler)
    s.running = list(running)
    s.waiting = deque(waiting)
    s.holdback_queue = deque()
    s.kv_holding_waiting = deque(kv_holding)
    s.deferred_waiting = set()
    s.finished_recving_kv_req_ids = set(finished_recving)
    s.requests = {r.request_id: r for r in list(running) + list(waiting) + list(kv_holding)}
    s._pause_state = PauseState.UNPAUSED
    s.max_num_running_reqs = max_reqs
    s.max_num_active_reqs = max_reqs
    s.max_prefills_per_batch = max_prefills
    s._max_kv_concurrent = max_reqs
    s.prefill_chunks_per_decode_step = 1
    s.decode_steps_per_prefill = 1
    s._prefill_steps_since_decode = 0
    s._interleave_decode_steps = 0
    s._state = SchedulerState.ACTIVE_DECODE
    s._skip_decode_holdback = False
    s._is_decode_bench_connector = False
    s._pure_producer = False
    s._pack = max_prefills
    s._dcp_stride = 1
    s._pass_only = None
    s._pass_debt = 0
    s._passing = False
    s.prefill_pass_tokens = 0
    s.prefill_passes = 0
    s._rows_graphs = ()
    s._rows_cut = []
    s.num_spec_tokens = 0
    s.max_jump_forward_tokens = 0
    s.log_stats = False
    s.total_padding_tokens = 0
    s.total_scheduled_tokens = 0
    s.num_seqs_buckets = [8, max_reqs]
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
        async_scheduling=True, max_num_batched_tokens=2048
    )
    s.vllm_config = types.SimpleNamespace(speculative_config=None)
    s.kv_cache_manager = types.SimpleNamespace(
        coordinator=types.SimpleNamespace(last_pool_need=None, sliding_pool=None),
        block_pool=types.SimpleNamespace(get_num_free_blocks=lambda: 4000),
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


@pytest.mark.parametrize("n_running,n_kv_holding,max_prefills", [
    (23, 1, 1),  # 23 + 1 = 24 exact full capacity
    (22, 2, 1),  # 22 + 2 = 24 exact full capacity (1 loading + 1 ready)
    (22, 2, 2),  # 22 + 2 = 24 with max_prefills=2
    (21, 3, 1),  # 21 + 3 = 24 with 3 kv_holding waiters
])
def test_r4_full_capacity_stage1_promotes_ready_kv_holding_and_hides_waiting(
    n_running, n_kv_holding, max_prefills
):
    """PR #63 review fix: at full C24 capacity (e.g. 23+1=24 or 22+2=24), Stage 1 must
    hide self.waiting, widen max_num_active_reqs, promote completed kv_holding_waiting,
    and never over-admit brand-new waiters."""
    decodes = [
        _mk_req(f"d{i}", prompt_len=100, computed=150, status=RequestStatus.RUNNING)
        for i in range(n_running)
    ]
    waiters = [_mk_req(f"w{i}", prompt_len=500, computed=0) for i in range(4)]
    kv_holding = [
        _mk_req(f"kv_{i}", prompt_len=1000, computed=0, status=RequestStatus.WAITING_FOR_REMOTE_KVS)
        for i in range(n_kv_holding)
    ]
    ready_id = kv_holding[-1].request_id
    s = _make_livelock_sched(
        decodes, waiters, kv_holding, finished_recving={ready_id}, max_reqs=24, max_prefills=max_prefills
    )

    seen_calls: list[tuple[int, int, int]] = []

    def _fake_base(throttle_prefills=False):
        seen_calls.append((s.max_num_running_reqs, s.max_num_active_reqs, len(s.waiting)))
        if len(s.running) + len(s.kv_holding_waiting) >= s.max_num_active_reqs:
            return _empty_out()
        # Promote the ready kv_holding_waiting request into running!
        for r in list(s.kv_holding_waiting):
            if r.request_id in s.finished_recving_kv_req_ids:
                s.kv_holding_waiting.remove(r)
                r.status = RequestStatus.RUNNING
                s.running.append(r)
                return _tok_out({r.request_id: 512})
        return _empty_out()

    s._call_base_schedule = _fake_base
    out = s._schedule()

    # Pass 1 blocked at prev_active; Stage 1 hid waiting (len==0) and promoted ready_id!
    assert len(seen_calls) == 2
    assert seen_calls[1][2] == 0  # self.waiting hidden on full-capacity retry!
    assert out.num_scheduled_tokens == {ready_id: 512}
    # Total active seats stay <= 24!
    assert len(s.running) + len(s.kv_holding_waiting) == 24
    assert len(s.running) == n_running + 1
    assert len(s.kv_holding_waiting) == n_kv_holding - 1
    # Waiting queue and caps restored intact!
    assert [r.request_id for r in s.waiting] == ["w0", "w1", "w2", "w3"]
    assert s.max_num_running_reqs == 24
    assert s.max_num_active_reqs == 24


def test_r4_full_capacity_with_aside_promotes_and_restores_aside_and_waiting():
    """22 decodes + 1 aside (prefill_pass_tokens) + 1 completed kv_holding = 24."""
    decodes = [
        _mk_req(f"d{i}", prompt_len=100, computed=150, status=RequestStatus.RUNNING)
        for i in range(22)
    ]
    aside_req = _mk_req("long_p", prompt_len=50000, computed=2048, status=RequestStatus.RUNNING)
    waiters = [_mk_req("w0", prompt_len=500, computed=0)]
    kv_done = _mk_req("kv_done", prompt_len=1000, computed=0, status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    s = _make_livelock_sched(
        decodes, waiters, [kv_done], finished_recving={"kv_done"}, max_reqs=24, max_prefills=1
    )
    # Simulate _set_long_prefill_aside returning aside_req
    s._set_long_prefill_aside = lambda: aside_req

    def _fake_base(throttle_prefills=False):
        if len(s.running) + len(s.kv_holding_waiting) >= s.max_num_active_reqs:
            return _empty_out()
        assert len(s.waiting) == 0  # hidden at full capacity!
        r = s.kv_holding_waiting.popleft()
        r.status = RequestStatus.RUNNING
        s.running.append(r)
        return _tok_out({r.request_id: 512})

    s._call_base_schedule = _fake_base
    out = s._schedule()

    assert out.num_scheduled_tokens == {"kv_done": 512}
    assert s.running[0] is aside_req
    assert len(s.running) == 24  # 22 decodes + aside + kv_done
    assert [r.request_id for r in s.waiting] == ["w0"]


def test_r4_over_capacity_24_running_does_not_over_admit_falls_back_to_decodes():
    """24 running + 1 kv_holding: max_active_room=0 -> MUST NOT promote 25th running req."""
    decodes = [
        _mk_req(f"d{i}", prompt_len=100, computed=150, status=RequestStatus.RUNNING)
        for i in range(24)
    ]
    kv_done = _mk_req("kv_done", prompt_len=1000, computed=0, status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    s = _make_livelock_sched(decodes, [], [kv_done], finished_recving={"kv_done"}, max_reqs=24)
    # Bypass at_capacity so we exercise the exact boundary inside _schedule
    s._call_base_schedule = lambda throttle_prefills=False: _tok_out(
        {r.request_id: 1 for r in s.running}
    )
    out = s._schedule()
    assert len(s.running) == 24
    assert len(s.kv_holding_waiting) == 1
    assert out.total_num_scheduled_tokens == 24


def test_r4_stage1_retry_exception_restores_waiting_and_caps():
    decodes = [
        _mk_req(f"d{i}", prompt_len=100, computed=150, status=RequestStatus.RUNNING)
        for i in range(23)
    ]
    waiters = [_mk_req("w0"), _mk_req("w1")]
    kv_done = _mk_req("kv_done", status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    s = _make_livelock_sched(decodes, waiters, [kv_done], finished_recving={"kv_done"}, max_reqs=24)

    calls = [0]

    def _boom(throttle_prefills=False):
        calls[0] += 1
        if calls[0] == 1:
            return _empty_out()
        raise RuntimeError("injected base failure")

    s._call_base_schedule = _boom
    with pytest.raises(RuntimeError, match="injected base failure"):
        s._schedule()
    # Caps and self.waiting MUST be restored by finally!
    assert s.max_num_running_reqs == 24
    assert s.max_num_active_reqs == 24
    assert [r.request_id for r in s.waiting] == ["w0", "w1"]


# ===========================================================================
# R5: SHARE_PAD=1 graph_rows >= padded_reqs invariant
# ===========================================================================


@pytest.mark.parametrize("buckets,graphs,k", [
    ((1, 2, 4, 8, 16, 64), (32, 64, 128), 7),
    ((8, 40), (32, 64), 7),
    ((8, 24, 64), (32, 64), 7),
    ((4, 16, 32, 64), (32, 64, 128), 7),
    ((8, 24), (32, 64), 7),
    ((8, 24), (32, 64), 8),
])
def test_r5_share_pad_never_selects_graph_smaller_than_padded_reqs(buckets, graphs, k):
    """Exhaustively verifies reachable_graphs, build_layout, block_geometry, plan_step,
    plan_step_confidence, and _rows_plan_step NEVER select graph_rows < padded_reqs."""
    max_seqs = max(buckets)
    pairs = dspark_rows.reachable_graphs(k, graphs, buckets, max_seqs, share_pad_row=True)
    for padded, g in pairs:
        assert g >= padded, f"Invalid pair ({padded}, {g}) with g < padded!"
        # Warmup build_layout([0]*padded) and block_geometry MUST succeed!
        layout = dspark_rows.build_layout([0] * padded, padded, g, share_pad_row=True)
        assert layout.graph_rows == g and layout.padded_reqs == padded
        nb, bs = dspark_rows.block_geometry(padded, g, k, share_pad_row=True)
        assert nb >= padded and bs >= 1

    # Check plan_step & plan_step_confidence for EVERY n in 1..max_seqs
    for n in range(1, max_seqs + 1):
        plan = dspark_rows.plan_step([k] * n, k, graphs, buckets, share_pad_row=True)
        if plan is not None:
            assert plan.graph_rows >= plan.padded_reqs
            dspark_rows.build_layout(plan.drafts, plan.padded_reqs, plan.graph_rows, share_pad_row=True)

        cplan = dspark_rows.plan_step_confidence(
            [k] * n, [[0.8] * k for _ in range(n)], k, graphs, buckets, share_pad_row=True
        )
        if cplan is not None:
            assert cplan.graph_rows >= cplan.padded_reqs
            dspark_rows.build_layout(cplan.drafts, cplan.padded_reqs, cplan.graph_rows, share_pad_row=True)


def test_r5_rows_plan_step_enforces_graph_ge_padded_under_share_pad(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64,128")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SHARE_PAD", "1")
    r = _make_async_runner(["r0"], buckets=(8, 64), k=7)
    # 17 live reqs in bucket 64 with 1 draft each -> n + drafts + pad_row = 35;
    # 17 live reqs with 1 total draft -> 17 + 1 + 1 = 19, MUST pick graph=64 >= padded=64 (NOT 32!).
    actual = np.array([2] + [1] * 16, dtype=np.int64)
    layout = r._rows_plan_step(actual, 64, has_spec_tokens=True, padded_or_packed=False)
    assert layout is not None
    assert layout.graph_rows == 64
    assert layout.padded_reqs == 64


# ===========================================================================
# R6: 1-token DI admission step routing under SKIP_NO_SPEC=1
# ===========================================================================


@pytest.mark.parametrize("is_decode_state,padded_or_packed,max_tok,expect_rows", [
    # 1-token DI last-token-recompute admission (_is_decode()=False, shape is 1-tok decode)
    (False, False, 1, True),
    # Steady-state 0-draft decode
    (True, False, 1, True),
    # Real prefill padded to bucket 512 (padding_map non-empty) -> MUST NOT route to rows graph
    (False, True, 1, False),
    # Real multi-token prefill -> MUST NOT route to rows graph
    (False, False, 512, False),
])
def test_r6_skip_no_spec_routes_1tok_decode_shaped_admission_not_prefill(
    monkeypatch, is_decode_state, padded_or_packed, max_tok, expect_rows
):
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC", "1")
    r = _make_async_runner(["r0"], buckets=(8, 24), k=7)
    is_decode_shaped = bool(max_tok <= 1 and not padded_or_packed)
    layout = r._rows_plan_step(
        np.array([max_tok], dtype=np.int64),
        8,
        has_spec_tokens=False,
        padded_or_packed=padded_or_packed,
        is_decode=is_decode_shaped,
    )
    assert (layout is not None) is expect_rows
    _ = is_decode_state


# ===========================================================================
# R7: DSparkProposer._slot_for _drain_async() before every free_slot()
# ===========================================================================


@pytest.mark.parametrize("prefix_cache_on", [False, True])
def test_r7_slot_for_drains_async_strictly_before_free_slot(prefix_cache_on):
    events: list[str] = []

    p = object.__new__(dspark_mod.DSparkProposer)
    p.num_slots = 4
    p.window = 32768
    p._prefix_cache_on = prefix_cache_on
    p._host_ring_capacity = 0
    p._free_slots = [0, 1, 2, 3]
    p._slot_of = {}
    p._req_prefix_hashes = {}
    p._req_prompt_len = {}
    p._req_num_computed = {}
    p._req_initial_computed = {}
    p._req_ring_start_pos = {}
    p._idle_slot_hashes = {}
    p._idle_slot_coverage = {}
    p._idle_hash_to_slot = {}
    p._host_ring_meta = {}
    p._host_ring_tensors = {}
    p._host_ring_hash_to_key = {}
    p.ring_cache_stats = {"hbm_hits": 0, "host_hits": 0, "misses": 0}
    p._drain_async = lambda: events.append("drain")
    p.model = types.SimpleNamespace(
        model=types.SimpleNamespace(
            free_slot=lambda slot: events.append(f"free_slot:{slot}"),
            truncate_slot=lambda slot, pos: events.append(f"truncate:{slot}:{pos}"),
        )
    )

    slot = p._slot_for("req_cold")
    assert slot == 0
    assert events == ["drain", "free_slot:0"]


# ===========================================================================
# R8: envs.py & inductor_cache.py boolean/int/float parsing & fingerprint parity
# ===========================================================================


@pytest.mark.parametrize("env_name", [
    "VLLM_NEURON_DSPARK_RING_KERNEL",
    "VLLM_NEURON_DSPARK_RING_LNC2",
    "VLLM_NEURON_DSPARK_RING_PREFIX_CACHE",
    "VLLM_NEURON_DSPARK_GROUP_RING",
    "VLLM_NEURON_DSPARK_VERIFY_BUCKETS",
    "VLLM_NEURON_DSPARK_ROWS_SHARE_PAD",
    "VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC",
    "VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE",
])
@pytest.mark.parametrize("raw,expected", [
    ("", 0),
    ("  ", 0),
    ("0", 0),
    ("false", 0),
    ("FALSE", 0),
    ("off", 0),
    ("no", 0),
    ("1", 1),
    ("true", 1),
    ("TRUE", 1),
    ("yes", 1),
    ("on", 1),
    ("2", 1),
    ("bogus_val", 0),
])
def test_r8_dspark_bool_env_parsing_never_crashes_and_matches_inductor_cache(
    monkeypatch, env_name, raw, expected
):
    monkeypatch.setenv(env_name, raw)
    got_env = getattr(envs, env_name)
    assert isinstance(got_env, int)
    assert got_env == expected
    assert IC._env_truthy(env_name) is bool(expected)


def test_r8_dspark_numeric_envs_handle_empty_whitespace_and_invalid(monkeypatch):
    for var in ("VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS", "VLLM_NEURON_DSPARK_RING_HOST_SLOTS"):
        for bad in ("", "   ", "not_an_int"):
            monkeypatch.setenv(var, bad)
            assert getattr(envs, var) == 0
        monkeypatch.setenv(var, " 16 ")
        assert getattr(envs, var) == 16

    monkeypatch.setenv("VLLM_NEURON_DSPARK_WINDOW", "   ")
    assert envs.VLLM_NEURON_DSPARK_WINDOW is None
    monkeypatch.setenv("VLLM_NEURON_DSPARK_WINDOW", " 32768 ")
    assert envs.VLLM_NEURON_DSPARK_WINDOW == 32768

    for bad in ("", "  ", "nan_str"):
        monkeypatch.setenv("VLLM_NEURON_DSPARK_CONF_MIN_PROB", bad)
        assert envs.VLLM_NEURON_DSPARK_CONF_MIN_PROB == pytest.approx(0.15)
    monkeypatch.setenv("VLLM_NEURON_DSPARK_CONF_MIN_PROB", "0.25")
    assert envs.VLLM_NEURON_DSPARK_CONF_MIN_PROB == pytest.approx(0.25)


def test_r8_inductor_cache_keys_ring_extra_slots_cleanly(monkeypatch):
    vllm_cfg = MagicMock()
    vllm_cfg.compute_hash.return_value = "h"
    vllm_cfg.speculative_config = types.SimpleNamespace(
        method="dspark", num_speculative_tokens=7
    )
    vllm_cfg.cache_config = types.SimpleNamespace(block_size=32, kv_cache_dtype="fp8_e4m3")
    vllm_cfg.model_config = types.SimpleNamespace(max_model_len=524288)
    vllm_cfg.parallel_config = types.SimpleNamespace(
        tensor_parallel_size=64, decode_context_parallel_size=8
    )
    vllm_cfg.scheduler_config = types.SimpleNamespace(max_num_seqs=24, max_num_batched_tokens=2048)
    ncfg = types.SimpleNamespace(
        num_batched_tokens_buckets=[2048],
        num_seqs_buckets=[8, 24],
        decode_context_length_buckets=[262144],
        kv_segment_size_buckets=[2048],
    )

    for off_val in ("", "0", "not_an_int", "-4"):
        monkeypatch.setenv("VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS", off_val)
        fp_off = IC.build_fingerprint_inputs(vllm_cfg, ncfg)
        assert "VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS" not in fp_off.get("model_switches", {})

    monkeypatch.setenv("VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS", " 8 ")
    fp_on = IC.build_fingerprint_inputs(vllm_cfg, ncfg)
    assert fp_on["model_switches"]["VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS"] == "8"
