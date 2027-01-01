# SPDX-License-Identifier: Apache-2.0
"""Unit tests for prefill host-pipeline optimizations in NeuronModelRunner.

Covers three host-only optimizations that require zero NEFF recompilation:
1. Prefill sliced SWA block-table uploads under ``VLLM_NEURON_SWA_TABLE_ON_DEMAND=1``
   (remaps and uploads only the leading ``padded_num_reqs`` rows instead of all
   ``max_num_seqs`` rows).
2. Deferred ``decode -> prefill`` async-output materialization under
   ``VLLM_NEURON_PREFILL_ASYNC_PIPELINE=1`` (queues disjoint pure-prompt prefill
   work on the NPU before draining the previous step's output, while preserving
   ``output_token_ids`` for temporarily unscheduled live requests).
3. Depth-2 deferred reaping of prefill draft tensors under
   ``VLLM_NEURON_PREFILL_ASYNC_PIPELINE=1`` (reaps chunk ``k-1`` after chunk ``k``
   submits instead of synchronously calling ``.cpu()`` on chunk ``k`` in
   ``sample_tokens()``).
"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.vllm.worker import neuron_model_runner as nmr


class _SpyTensor:
    """Minimal tensor wrapper that records when ``.cpu()`` is called."""

    def __init__(self, data: torch.Tensor, device_type: str = "privateuseone"):
        self._data = data
        self.cpu_calls = 0
        self.device = SimpleNamespace(type=device_type)
        self.shape = data.shape
        self.ndim = data.ndim
        self.dtype = data.dtype

    def cpu(self) -> torch.Tensor:
        self.cpu_calls += 1
        return self._data.clone()

    def __getitem__(self, idx):
        return _SpyTensor(self._data[idx], device_type=self.device.type)

    def detach(self):
        return self


def test_prefill_async_pipeline_env_default_off_and_parsing(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_PREFILL_ASYNC_PIPELINE", raising=False)
    assert envs.VLLM_NEURON_PREFILL_ASYNC_PIPELINE is False

    for val in ("0", "false", "False", ""):
        monkeypatch.setenv("VLLM_NEURON_PREFILL_ASYNC_PIPELINE", val)
        assert envs.VLLM_NEURON_PREFILL_ASYNC_PIPELINE is False

    for val in ("1", "true", "True"):
        monkeypatch.setenv("VLLM_NEURON_PREFILL_ASYNC_PIPELINE", val)
        assert envs.VLLM_NEURON_PREFILL_ASYNC_PIPELINE is True


def _make_sliced_table_runner(max_seqs: int = 32, width: int = 256):
    r = nmr.NeuronModelRunner.__new__(nmr.NeuronModelRunner)
    r.device = torch.device("cpu")
    r._block_table_groups = None
    r._block_table_row_groups = None
    arr = np.zeros((max_seqs, width), dtype=np.int32)
    arr[0, :8] = np.arange(1, 9, dtype=np.int32)
    arr[1, :4] = np.array([20, 21, 22, 23], dtype=np.int32)
    buf = SimpleNamespace(np=arr, cpu=torch.from_numpy(arr), gpu=None)
    return r, arr, buf


@pytest.mark.parametrize("spec_cache", ["0", "1"])
def test_block_table_rows_device_tensor_matches_full_slice_and_uploads_only_leading_rows(
    monkeypatch, spec_cache
):
    monkeypatch.setenv("VLLM_NEURON_SPEC_PREP_CACHE", spec_cache)
    r, arr, buf = _make_sliced_table_runner(max_seqs=32, width=512)

    # Reference: full-table upload + leading-row slice + clone.
    full_dev = r._block_table_device_tensor(0, buf)
    ref_view = full_dev[:1]
    ref_full = ref_view.clone()

    # Candidate: sliced leading-row upload.
    uploaded_shapes: list[tuple[int, ...]] = []
    real_to = torch.Tensor.to

    def spy_to(self, *args, **kwargs):
        uploaded_shapes.append(tuple(self.shape))
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", spy_to)
    cand_view, cand_full = r._block_table_rows_device_tensor(0, buf, num_rows=1)

    assert uploaded_shapes == [(1, 512)]
    assert cand_view is not cand_full
    assert (cand_view.dtype, cand_view.shape, cand_view.stride()) == (
        ref_view.dtype,
        ref_view.shape,
        ref_view.stride(),
    )
    assert (cand_full.dtype, cand_full.shape, cand_full.stride()) == (
        ref_full.dtype,
        ref_full.shape,
        ref_full.stride(),
    )
    assert torch.equal(cand_view, ref_view)
    assert torch.equal(cand_full, ref_full)
    # Null blocks (0) must remap to PAD_SLOT_ID (-1).
    assert int(cand_view[0, 0]) == 1
    assert int(cand_view[0, 8]) == nmr.PAD_SLOT_ID

    # Mutating an unscheduled trailing row (row 5) must NOT trigger a re-upload for num_rows=1.
    uploaded_shapes.clear()
    arr[5, 0] = 777
    cand_view2, cand_full2 = r._block_table_rows_device_tensor(0, buf, num_rows=1)
    assert uploaded_shapes == []
    assert cand_view2 is cand_view
    assert cand_view2 is not cand_full2

    # Mutating row 0 MUST invalidate and upload the updated leading row.
    arr[0, 8] = 99
    cand_view3, cand_full3 = r._block_table_rows_device_tensor(0, buf, num_rows=1)
    assert uploaded_shapes == [(1, 512)]
    assert int(cand_view3[0, 8]) == 99
    assert int(cand_full3[0, 8]) == 99


def test_swa_on_demand_prefill_uses_sliced_upload_not_full_table(monkeypatch):
    """On prefill with padded_num_reqs < max_num_seqs, SWA on-demand avoids full-table upload."""
    import importlib.util
    from pathlib import Path

    _spec_path = Path(__file__).with_name("test_spec_prep_cache.py")
    _spec = importlib.util.spec_from_file_location("_test_spec_prep_cache_mod", _spec_path)
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    N_SWA, Sim, make_runner, prefill_of = _mod.N_SWA, _mod.Sim, _mod.make_runner, _mod.prefill_of

    full_calls: list[int] = []
    row_calls: list[tuple[int, int]] = []
    real_full = nmr.NeuronModelRunner._block_table_device_tensor
    real_rows = nmr.NeuronModelRunner._block_table_rows_device_tensor

    def spy_full(self, group_id, buffer):
        full_calls.append(group_id)
        return real_full(self, group_id, buffer)

    def spy_rows(self, group_id, buffer, num_rows):
        row_calls.append((group_id, num_rows))
        return real_rows(self, group_id, buffer, num_rows)

    monkeypatch.setattr(nmr.NeuronModelRunner, "_block_table_device_tensor", spy_full)
    monkeypatch.setattr(nmr.NeuronModelRunner, "_block_table_rows_device_tensor", spy_rows)
    monkeypatch.setenv("VLLM_NEURON_SWA_TABLE_ON_DEMAND", "1")
    monkeypatch.setenv("VLLM_NEURON_SPEC_PREP_CACHE", "1")

    sim = Sim(make_runner())
    sim.add(512)
    sim.r._prepare_model_input(prefill_of(0, 256)(sim))

    # Only the global KV group (index N_SWA) uses full upload; all SWA groups use sliced 1-row upload.
    assert set(full_calls) == {N_SWA}
    assert row_calls == [(g, 1) for g in range(N_SWA)]
    # buffer.gpu on SWA groups remains None (never stores a truncated table).
    for g in range(N_SWA):
        assert sim.r.input_batch.block_table[g].block_table.gpu is None


def _make_defer_runner():
    r = nmr.NeuronModelRunner.__new__(nmr.NeuronModelRunner)
    r.use_async_scheduling = True
    r.supports_mm_inputs = False
    r.mm_encoder_only = False
    r.is_pooling_model = False
    r.requests = {
        "cached_prefill": SimpleNamespace(
            num_prompt_tokens=4096,
            output_token_ids=[],
        ),
        "cached_decode": SimpleNamespace(
            num_prompt_tokens=4096,
            output_token_ids=[42],
        ),
    }
    return r


def _make_sched(
    num_scheduled: dict[str, int],
    *,
    new_reqs=(),
    cached_ids=(),
    cached_comp=(),
    cached_out=(),
    resumed=(),
    spec_tokens=None,
):
    return SimpleNamespace(
        num_scheduled_tokens=dict(num_scheduled),
        total_num_scheduled_tokens=sum(num_scheduled.values()),
        scheduled_spec_decode_tokens=spec_tokens or {},
        scheduled_new_reqs=list(new_reqs),
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=list(cached_ids),
            num_computed_tokens=list(cached_comp),
            num_output_tokens=list(cached_out),
            resumed_req_ids=set(resumed),
        ),
    )


def test_can_defer_prefill_materialize_gate_and_cases(monkeypatch):
    r = _make_defer_runner()
    new_req = SimpleNamespace(
        req_id="new_p",
        prompt_token_ids=[1] * 8192,
        num_computed_tokens=0,
    )
    sched_new = _make_sched({"new_p": 4096}, new_reqs=[new_req])

    # Default OFF -> False.
    monkeypatch.setenv("VLLM_NEURON_PREFILL_ASYNC_PIPELINE", "0")
    assert r._can_defer_prefill_materialize(sched_new, frozenset({"d1", "d2"}), frozenset({"new_p"})) is False

    # Enabled + disjoint new prefill -> True.
    monkeypatch.setenv("VLLM_NEURON_PREFILL_ASYNC_PIPELINE", "1")
    assert r._can_defer_prefill_materialize(sched_new, frozenset({"d1", "d2"}), frozenset({"new_p"})) is True

    # Overlapping req_id -> False.
    assert r._can_defer_prefill_materialize(sched_new, frozenset({"new_p"}), frozenset({"new_p"})) is False

    # Disjoint cached prompt-only prefill chunk -> True.
    sched_cached = _make_sched(
        {"cached_prefill": 2048},
        cached_ids=["cached_prefill"],
        cached_comp=[2048],
        cached_out=[0],
    )
    assert (
        r._can_defer_prefill_materialize(
            sched_cached, frozenset({"d1"}), frozenset({"cached_prefill"})
        )
        is True
    )

    # Cached request past prompt_len / with output tokens -> False.
    sched_decode = _make_sched(
        {"cached_decode": 1},
        cached_ids=["cached_decode"],
        cached_comp=[4096],
        cached_out=[1],
    )
    assert (
        r._can_defer_prefill_materialize(
            sched_decode, frozenset({"d1"}), frozenset({"cached_decode"})
        )
        is False
    )

    # Resumed request -> False.
    sched_resumed = _make_sched(
        {"cached_prefill": 2048},
        cached_ids=["cached_prefill"],
        cached_comp=[2048],
        cached_out=[0],
        resumed=["cached_prefill"],
    )
    assert (
        r._can_defer_prefill_materialize(
            sched_resumed, frozenset({"d1"}), frozenset({"cached_prefill"})
        )
        is False
    )

    # Spec decode step -> False.
    sched_spec = _make_sched(
        {"new_p": 8}, new_reqs=[new_req], spec_tokens={"new_p": [-1] * 7}
    )
    assert (
        r._can_defer_prefill_materialize(
            sched_spec, frozenset({"d1"}), frozenset({"new_p"})
        )
        is False
    )


def test_apply_sampled_tokens_updates_temporarily_unscheduled_live_requests():
    """Live requests evicted from input_batch during an interleaved prefill still receive
    their sampled tokens in self.requests[req_id].output_token_ids, while finished requests
    (already popped from self.requests) are ignored cleanly."""
    r = nmr.NeuronModelRunner.__new__(nmr.NeuronModelRunner)
    r.requests = {
        "in_batch": SimpleNamespace(output_token_ids=[1]),
        "unscheduled_live": SimpleNamespace(output_token_ids=[10]),
        # "finished_req" was popped from self.requests by _update_states
    }
    token_buf = torch.zeros((2, 16), dtype=torch.int32)
    r.input_batch = SimpleNamespace(
        req_id_to_index={"in_batch": 0},
        req_ids=["in_batch"],
        num_tokens_no_spec=np.array([5, 0], dtype=np.int32),
        token_ids_cpu_tensor=token_buf,
    )

    r._apply_sampled_tokens(
        [[2, 3], [11, 12], [99]],
        snapshot_req_ids=["in_batch", "unscheduled_live", "finished_req"],
    )

    assert r.requests["in_batch"].output_token_ids == [1, 2, 3]
    assert token_buf[0, 5:7].tolist() == [2, 3]
    assert int(r.input_batch.num_tokens_no_spec[0]) == 7
    assert r.requests["unscheduled_live"].output_token_ids == [10, 11, 12]


def test_reap_inflight_prefill_draft_swaps_matching_entry_and_preserves_newer_decode_draft():
    """Depth-2 reaping materializes the prior prefill draft tensor to CPU, updates still-waiting
    cache entries by exact tensor identity, and never overwrites a newer decode draft."""
    r = nmr.NeuronModelRunner.__new__(nmr.NeuronModelRunner)
    r._async_spec_transition_full_draft_cache = {}

    draft_dev = _SpyTensor(
        torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int32)
    )
    row0_ref = draft_dev[0]
    row1_ref = draft_dev[1]
    newer_decode_draft = _SpyTensor(torch.tensor([90, 91, 92, 93], dtype=torch.int32))

    # req_waiting still points at row0_ref from the prefill; req_reused already moved to decode
    # and overwrote its cache entry with newer_decode_draft.
    r._async_spec_transition_full_draft_cache["req_waiting"] = row0_ref
    r._async_spec_transition_full_draft_cache["req_reused"] = newer_decode_draft

    r._reap_inflight_prefill_draft(
        (draft_dev, [(0, "req_waiting", row0_ref), (1, "req_reused", row1_ref)])
    )

    assert draft_dev.cpu_calls == 1
    assert isinstance(r._async_spec_transition_full_draft_cache["req_waiting"], torch.Tensor)
    assert r._async_spec_transition_full_draft_cache["req_waiting"].device.type == "cpu"
    assert r._async_spec_transition_full_draft_cache["req_waiting"].tolist() == [10, 11, 12, 13]
    # Newer decode draft for req_reused must stay untouched!
    assert r._async_spec_transition_full_draft_cache["req_reused"] is newer_decode_draft


def test_cache_async_spec_transition_drafts_skips_partial_prefill_when_pipeline_enabled(
    monkeypatch,
):
    r = nmr.NeuronModelRunner.__new__(nmr.NeuronModelRunner)
    r._uses_async_spec_transition_cache = lambda: True
    r._async_spec_transition_full_draft_cache = {}
    r._prefill_draft_tokens_cpu = None
    r._draft_token_ids = torch.tensor(
        [[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32
    )
    r._async_partial_prefill_req_ids = {"partial_req"}
    r.requests = {"partial_req": object(), "final_req": object()}

    monkeypatch.setenv("VLLM_NEURON_PREFILL_ASYNC_PIPELINE", "1")
    r._cache_async_spec_transition_drafts(["partial_req", "final_req"])

    assert "partial_req" not in r._async_spec_transition_full_draft_cache
    assert torch.equal(
        r._async_spec_transition_full_draft_cache["final_req"],
        torch.tensor([5, 6, 7, 8], dtype=torch.int32),
    )

    # With flag OFF, stock behavior caches both rows.
    r._async_spec_transition_full_draft_cache.clear()
    monkeypatch.setenv("VLLM_NEURON_PREFILL_ASYNC_PIPELINE", "0")
    r._cache_async_spec_transition_drafts(["partial_req", "final_req"])
    assert "partial_req" in r._async_spec_transition_full_draft_cache
    assert "final_req" in r._async_spec_transition_full_draft_cache


def _make_e2e_pipeline_runner(monkeypatch, events: list[str], prev_ao):
    """Build a lightweight NeuronModelRunner harness to verify execute_model -> sample_tokens order."""
    r = nmr.NeuronModelRunner.__new__(nmr.NeuronModelRunner)
    r.use_async_scheduling = True
    r.on_device_sampling = True
    r.is_eagle3_spec = False
    r.is_dflash_spec = True
    r.model = SimpleNamespace()
    r.is_pooling_model = False
    r.supports_mm_inputs = False
    r.mm_encoder_only = False
    r.encoder_neuron_config = None
    r._encoder_cache_snapshot_enabled = False
    r.encoder_cache = None
    r._async_reorder_kwargs = None
    r._step_max_decode_ctx_len = 0
    r._step_dummy_draft_batch = None
    r._last_draft_confidences = None
    r._spec_ctx_gate_logged = False
    r._pooling_num_scheduled_tokens_per_seq = None
    r.device = torch.device("cpu")
    r.max_model_len = 524288
    r.vocab_size = 262144
    r.execute_model_state = None
    r.kv_connector_output = None
    r._debug_logits_dir = None
    r._on_device_logits = None
    r._pure_producer = False
    r._group_spec_enabled = False
    r._model_supports_async_reorder = False
    r._async_output_materialized_this_step = False
    r._deferred_prefill_materialize = False
    r._inflight_prefill_draft = None
    r._inflight_partial_prefill_output = None
    r._batch_composition_changed = False
    r._transition_bonus_tensor = None
    r._async_steps = 0
    r._sync_fallback_steps = 0
    r._async_spec_transition_full_draft_cache = {}
    r._draft_token_ids = None
    r._prefill_draft_tokens_cpu = None
    r._last_step_num_draft_tokens = None
    r._last_step_positions_dev = None
    r._last_step_async_spec_base = None
    r._futures_drafts_only = None
    r._rows_use_async_draft_source = False
    r.drafter = SimpleNamespace(num_speculative_tokens=7)
    r.neuron_config = SimpleNamespace(num_seqs_buckets=[8, 24, 32])
    r.vllm_config = SimpleNamespace(kv_transfer_config=None)
    r.requests = {
        "decode_r1": SimpleNamespace(
            num_prompt_tokens=100, num_tokens=105, output_token_ids=[1, 2, 3, 4, 5]
        )
    }
    r.input_batch = SimpleNamespace(
        req_ids=["prefill_r1"],
        req_id_to_index={"prefill_r1": 0},
        num_reqs=1,
        num_computed_tokens_cpu=np.array([0], dtype=np.int32),
        sampling_metadata=None,
        vocab_size=262144,
    )
    r.async_execution_buffer = {
        "async_output": prev_ao,
        "prev_req_ids_ordered": ["decode_r1"],
        "futures_sampled_token_ids": torch.zeros((1, 8), dtype=torch.int32),
    }

    r._batch_mutation_lock = lambda: nullcontext()
    r._drop_transition_spec_decode_if_cache_incomplete = lambda so: None
    r._register_requests_for_replacement = lambda so: None
    r._update_states = lambda so: events.append("update_states")
    r._is_decode = lambda: False
    r._use_async_reorder = lambda: False
    r._uses_async_spec_transition_cache = lambda: True
    r._dspark_early_partial_prefill = lambda so: False
    r._rows_plain_only = lambda n: False
    r._note_spec_stats = lambda *a, **k: None
    r._update_states_after_model_execute = lambda *a, **k: None
    r._get_grammar_bitmask = lambda so: None
    r._raise_if_structured_outputs_disabled = lambda m: None
    r._build_noop_logit_mask = lambda n, d: None
    r.maybe_get_kv_connector_output = lambda so: nullcontext(None)
    r._kv_cache_dump_context = lambda: nullcontext()
    r._bookkeeping_sync = lambda: (["prefill_r1"], {"prefill_r1": 0})
    r._sample = lambda tensor, spec_md: SimpleNamespace(
        sampled_token_ids=torch.tensor([77], dtype=torch.int32),
        logprobs_tensors=None,
    )

    prep_calls = [0]

    def fake_prepare(so, reuse_dp_padding=False):
        prep_calls[0] += 1
        events.append(f"prepare_{prep_calls[0]}")
        attn_md = {"layers.0.self_attn": {"max_query_len": 4096, "decode_token_threshold": 8}}
        return (
            torch.zeros(4096, dtype=torch.int32),
            torch.arange(4096, dtype=torch.long),
            torch.tensor([4095], dtype=torch.long),
            attn_md,
            None,
            None,
            {},
        )

    def fake_forward(*args, **kwargs):
        events.append("forward")
        return torch.zeros((1, 16)), torch.zeros((4096, 16)), None

    draft_tensors: list[torch.Tensor] = []

    def fake_propose(**kwargs):
        events.append("propose")
        t = torch.tensor([[50, 51, 52, 53, 54, 55, 56, 57]], dtype=torch.int32)
        draft_tensors.append(t)
        return t

    r._prepare_model_input = fake_prepare
    r._execute_model_forward = fake_forward
    r._propose_draft_token_ids = fake_propose

    monkeypatch.setattr(nmr, "has_kv_transfer_group", lambda: False)
    monkeypatch.setattr(nmr, "set_forward_context", lambda *a, **k: nullcontext())
    return r, prep_calls, draft_tensors


@pytest.mark.parametrize("pipeline_on", [False, True])
def test_decode_to_prefill_materialize_ordering_and_single_prepare(monkeypatch, pipeline_on):
    """With VLLM_NEURON_PREFILL_ASYNC_PIPELINE=1, disjoint prefill submits forward + draft
    NEFFs before draining the previous decode step's output (and runs _prepare_model_input
    once). With =0, stock ordering drains before _update_states."""
    monkeypatch.setenv("VLLM_NEURON_PREFILL_ASYNC_PIPELINE", "1" if pipeline_on else "0")
    events: list[str] = []

    holder: dict[str, object] = {}

    class _PrevAO:
        def is_all_partial_prefill(self):
            return False

        def get_output(self):
            events.append("prev_materialize")
            holder["r"].async_execution_buffer.clear()
            return SimpleNamespace(sampled_token_ids=[[11]])

    r, prep_calls, _ = _make_e2e_pipeline_runner(monkeypatch, events, _PrevAO())
    holder["r"] = r
    r.requests["prefill_r1"] = SimpleNamespace(
        num_prompt_tokens=8192, num_tokens=8192, output_token_ids=[]
    )
    new_req = SimpleNamespace(
        req_id="prefill_r1", prompt_token_ids=[1] * 8192, num_computed_tokens=0
    )
    sched = _make_sched({"prefill_r1": 4096}, new_reqs=[new_req])

    assert r.execute_model(sched) is None
    out = r.sample_tokens(None)

    assert prep_calls[0] == 1
    assert out is r.async_execution_buffer["async_output"]
    assert "prev_materialize" in events
    if pipeline_on:
        # Target prefill forward runs BEFORE prev_materialize (overlapping the prior
        # step's completion with the prefill NEFF on device), and prev_materialize
        # completes BEFORE draft propose so rank-selective DSpark ring ops cannot
        # deadlock against the async output thread.
        assert events.index("forward") < events.index("prev_materialize")
        assert events.index("prev_materialize") < events.index("propose")
        # Partial prefill chunk leaves draft tensor queued at depth 1 (not synced in-place).
        assert r._inflight_prefill_draft is not None
        assert "prefill_r1" not in r._async_spec_transition_full_draft_cache
    else:
        # Stock path drains BEFORE update_states and forward.
        assert events.index("prev_materialize") < events.index("update_states")
        assert events.index("prev_materialize") < events.index("forward")
        assert r._inflight_prefill_draft is None


def test_drain_async_before_kv_copy_reaps_inflight_prefill_draft():
    """_drain_async_output_before_kv_copy must drain BOTH pending async_output and
    any depth-2 deferred _inflight_prefill_draft tensor before eager device copies."""
    r = nmr.NeuronModelRunner.__new__(nmr.NeuronModelRunner)
    r.use_async_scheduling = True
    events: list[str] = []

    class _FakeAO:
        def get_output(self):
            events.append("ao_get_output")

    r.async_execution_buffer = {"async_output": _FakeAO()}
    dev_t = torch.tensor([[10, 11, 12]], dtype=torch.int32)
    row_ref = dev_t[0].detach()
    r._async_spec_transition_full_draft_cache = {"req_a": row_ref}
    r._inflight_prefill_draft = (dev_t, [(0, "req_a", row_ref)])

    r._drain_async_output_before_kv_copy()

    assert events == ["ao_get_output"]
    assert r._inflight_prefill_draft is None
    assert r._async_spec_transition_full_draft_cache["req_a"].tolist() == [10, 11, 12]


@pytest.mark.parametrize("prefix_cache_on", [False, True])
def test_dspark_free_slot_drains_async_before_ring_clear(prefix_cache_on):
    """DSparkProposer._slot_for must call _drain_async() before base.model.free_slot()
    on cold misses (both with and without prefix-persistent ring caching) so rank-selective
    ring_pos.to('cpu') under DSPARK_GROUP_RING=1 never deadlocks against an in-flight step."""
    from vllm_neuron.vllm.spec_decode.dspark import DSparkProposer

    events: list[str] = []
    prop = DSparkProposer.__new__(DSparkProposer)
    prop._slot_of = {}
    prop._free_slots = [4]
    prop._prefix_cache_on = prefix_cache_on
    prop._req_prefix_hashes = {}
    prop._idle_hash_to_slot = {}
    prop._idle_slot_hashes = {}
    prop._idle_slot_coverage = {}
    prop._host_ring_capacity = 0
    prop._host_ring_hash_to_key = {}
    prop._host_ring_meta = {}
    prop._host_ring_tensors = {}
    prop._req_ring_start_pos = {}
    prop._req_initial_computed = {}
    prop.ring_cache_stats = {"hbm_hits": 0, "host_hits": 0, "misses": 0, "host_stores": 0}
    prop._async_drain_fn = lambda: events.append("drain_async")
    prop.model = SimpleNamespace(
        model=SimpleNamespace(free_slot=lambda s: events.append(f"free_slot:{s}"))
    )

    slot = prop._slot_for("req_cold")

    assert slot == 4
    assert events == ["drain_async", "free_slot:4"]


def test_dspark_drain_async_safe_without_init_attr():
    """Mock subclasses that bypass DSparkProposer.__init__() must not raise AttributeError."""
    from vllm_neuron.vllm.spec_decode.dspark import DSparkProposer

    prop = DSparkProposer.__new__(DSparkProposer)
    prop._drain_async()  # no _async_drain_fn attribute -> safe no-op


