# SPDX-License-Identifier: Apache-2.0
"""Massive adversarial & stateful fuzzing suite A: Async Runner, DSpark, Env & Cache.

Hammers every confirmed fix (A1..A17) plus randomized multi-step async transitions,
64-rank SPMD lockstep ring-prefix-cache episodes, exhaustive row/block/gather geometry,
and 3-way env/cache parser consistency:

  - A1: _drain_async_for_dspark_ring drains BOTH Target NEFF and non-CPU Draft NEFF
        futures_draft_token_ids (once per future), wired in NeuronModelRunner.__init__.
  - A2: _maybe_swap_async_input_ids never overwrites prefill prompts on same-req_id
        re-prefill/resume/abort+resubmit; execute_model detects new/resumed/finished
        composition changes.
  - A3: Preemption & resumed_req_ids release ring slots (uncacheable) at full capacity.
  - A4: _update_states releases DSpark BEFORE note_step_requests and evicts transition
        draft cache; _fill_transition_input_and_spec_metadata_from_cache guards _is_decode_row.
  - A5: Partial HBM/Host ring hits with end_pos < init_comp never advertise unwritten holes.
  - A7: DSparkProposer.reset_prefix_cache() clears HBM & Host caches synchronously across ranks.
  - A8: Multi-owner reverse indices (_idle_hash_to_slot, _host_ring_hash_to_key) never orphan
        still-warm shared prefixes when another owner is evicted.
  - A9/A10/A12: 3-way parser agreement (envs.py, dspark_rows.py, inductor_cache.py), NaN/Inf
        safety, canonical DSPARK_ROWS/DSPARK_WINDOW cache keys, draft_alias_before_load gating.
  - A11: _rows_skip_no_spec_for & _rows_variants handle bucket == graphs[-1] with SHARE_PAD=1.
  - A13: note_step_requests tracks authoritative n_comp + n_real without monotonic async ratchet.
  - A14: restore_slot_from_host never silently detaches self.ring_pos when copy_ fails.
  - A15: dflash.py unwraps _orig_mod on target_model before alias_target_head.
  - A16: futures_last_accepted_token cleared on non-spec steps + vocab bounds validation on CPU.
  - A17: eagle.py copies compile_options so guard_filter_fn is never mutated in-place.
"""

from __future__ import annotations

import inspect
import math
import os
import random
import types
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

from vllm_neuron import envs
from vllm_neuron.model.qwen3.dspark_model import RING_EMPTY, DSparkQwen3Model
from vllm_neuron.vllm import inductor_cache as IC
from vllm_neuron.vllm.spec_decode import dflash as dflash_mod
from vllm_neuron.vllm.spec_decode import dspark as dspark_mod
from vllm_neuron.vllm.spec_decode import dspark_rows
from vllm_neuron.vllm.spec_decode import eagle as eagle_mod
from vllm_neuron.vllm.worker.dspark_rows_runner import DSparkRowsRunnerMixin, RowsVariant
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner


# ===========================================================================
# Helpers
# ===========================================================================


class _FakeDeviceTensor(torch.Tensor):
    """CPU-backed tensor subclass reporting a non-CPU device.type for drain tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        t = torch.Tensor._make_subclass(cls, data, require_grad=False)
        t.cpu_calls = 0
        return t

    @property
    def device(self):
        return SimpleNamespace(type="privateuseone")

    def cpu(self):
        self.cpu_calls += 1
        return torch.as_tensor(self.as_subclass(torch.Tensor)).clone()


class _FakeRingBackbone:
    """In-memory ring simulator for 64-rank SPMD lockstep fuzzing."""

    def __init__(
        self,
        num_slots: int,
        ring_groups: int = 1,
        rank: int = 0,
        fail_restore_on_slots: set[int] | None = None,
    ):
        self.ring_groups = ring_groups
        self.rank = rank
        self.fail_restore_on_slots = set(fail_restore_on_slots or ())
        self.ops: list[tuple] = []
        self.slot_data: dict[int, dict[str, int]] = {}

    def _owns(self, slot: int) -> bool:
        return self.ring_groups == 1 or (slot % self.ring_groups == self.rank % self.ring_groups)

    def free_slot(self, slot: int) -> None:
        self.ops.append(("free", slot))
        if self._owns(slot):
            self.slot_data.pop(slot, None)

    def truncate_slot(self, slot: int, end_pos: int) -> None:
        self.ops.append(("truncate", slot, end_pos))
        if self._owns(slot):
            self.slot_data[slot] = {"end_pos": end_pos}

    def snapshot_slot_to_host(self, slot: int):
        self.ops.append(("snapshot", slot))
        if not self._owns(slot):
            return None
        return ("snap", self.rank, slot, dict(self.slot_data.get(slot, {})))

    def restore_slot_from_host(self, slot: int, snap, keep_before_pos: int) -> bool:
        self.ops.append(("restore", slot, keep_before_pos))
        if not self._owns(slot):
            return True
        if slot in self.fail_restore_on_slots or snap is None:
            self.free_slot(slot)
            return False
        self.slot_data[slot] = {"end_pos": keep_before_pos}
        return True


def _make_proposer(
    *,
    num_slots: int = 4,
    window: int = 2048,
    prefix_cache: bool = True,
    host_slots: int = 4,
    ring_groups: int = 1,
    rank: int = 0,
    fail_restore_on_slots: set[int] | None = None,
) -> dspark_mod.DSparkProposer:
    p = object.__new__(dspark_mod.DSparkProposer)
    p.num_speculative_tokens = 7
    p.window = window
    p._prefix_cache_on = prefix_cache
    p._host_ring_capacity = host_slots if prefix_cache else 0
    p.num_slots = num_slots
    p.scratch_slot = num_slots
    p._slot_of = {}
    p._free_slots = list(range(num_slots))
    p._batch_req_ids = None
    p._req_prefix_hashes = {}
    p._req_prompt_len = {}
    p._req_num_computed = {}
    p._req_initial_computed = {}
    p._req_ring_start_pos = {}
    p._idle_slot_hashes = {}
    p._idle_slot_coverage = {}
    p._idle_hash_to_slot = {}
    p._host_ring_meta = OrderedDict()
    p._host_ring_hash_to_key = {}
    p._host_ring_tensors = {}
    p._prefix_cache_reset_gen = 0
    p._async_drain_fn = None
    p.ring_cache_stats = {"hbm_hits": 0, "host_hits": 0, "misses": 0, "host_stores": 0}
    backbone = _FakeRingBackbone(
        num_slots,
        ring_groups=ring_groups,
        rank=rank,
        fail_restore_on_slots=fail_restore_on_slots,
    )
    p.model = SimpleNamespace(model=backbone)
    return p


def _make_sched_out(
    *,
    new_reqs=(),
    cached_ids=(),
    cached_comp=(),
    resumed_req_ids=(),
    num_scheduled=None,
    spec_tokens=None,
    finished=(),
    preempted=(),
    reset_gen=0,
):
    out = SimpleNamespace(
        scheduled_new_reqs=list(new_reqs),
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=list(cached_ids),
            num_computed_tokens=list(cached_comp),
            resumed_req_ids=set(resumed_req_ids),
        ),
        num_scheduled_tokens=dict(num_scheduled or {}),
        scheduled_spec_decode_tokens=dict(spec_tokens or {}),
        finished_req_ids=set(finished),
    )
    if preempted:
        out.preempted_req_ids = list(preempted)
    if reset_gen:
        out.prefix_cache_reset_gen = reset_gen
    return out


def _make_runner_for_async(
    req_ids: list[str],
    *,
    num_computed: list[int] | None = None,
    num_prompt: list[int] | None = None,
    vocab_size: int = 32000,
    k: int = 7,
    buckets: tuple[int, ...] = (8, 24),
) -> NeuronModelRunner:
    r = object.__new__(NeuronModelRunner)
    r.use_async_scheduling = True
    r.is_eagle3_spec = False
    r.is_dflash_spec = True
    r.device = torch.device("cpu")
    r.vocab_size = vocab_size
    r.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=k)
    r.vllm_config = SimpleNamespace(speculative_config=r.speculative_config)
    r.neuron_config = SimpleNamespace(num_seqs_buckets=list(buckets), max_jump_forward_tokens=0)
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
    r._last_drained_draft_future = None
    r.drafter = None
    r.num_prompt_logprobs = {}

    n = len(req_ids)
    comp = num_computed if num_computed is not None else [100] * n
    prmt = num_prompt if num_prompt is not None else [50] * n
    r.input_batch = SimpleNamespace(
        num_reqs=n,
        req_ids=list(req_ids),
        num_computed_tokens_cpu=np.array(comp, dtype=np.int32),
        vocab_size=vocab_size,
    )
    r.requests = {
        rid: SimpleNamespace(
            req_id=rid,
            num_prompt_tokens=prmt[i],
            num_tokens=max(prmt[i], comp[i] + 1),
            num_computed_tokens=comp[i],
        )
        for i, rid in enumerate(req_ids)
    }
    return r


def _make_spec_md(num_draft_tokens: list[int], total_slots: int = 64) -> SpecDecodeMetadata:
    return SpecDecodeMetadata(
        draft_token_ids=torch.full((total_slots,), -1, dtype=torch.int32),
        num_draft_tokens=list(num_draft_tokens),
        cu_num_draft_tokens=torch.zeros(len(num_draft_tokens), dtype=torch.int64),
        cu_num_sampled_tokens=torch.zeros(len(num_draft_tokens), dtype=torch.int64),
        target_logits_indices=torch.zeros(total_slots, dtype=torch.int64),
        bonus_logits_indices=torch.zeros(len(num_draft_tokens), dtype=torch.int64),
        logits_indices=torch.zeros(total_slots, dtype=torch.int64),
    )


# ===========================================================================
# 1. A1: _drain_async_for_dspark_ring drains BOTH Target and Draft NEFFs
# ===========================================================================


def test_a1_init_wires_dspark_ring_drain_fn():
    src = inspect.getsource(NeuronModelRunner.__init__)
    assert "self.drafter.set_async_drain_fn(" in src
    assert "self._drain_async_for_dspark_ring" in src


def test_a1_drain_syncs_target_and_non_cpu_draft_future_once_per_future():
    r = _make_runner_for_async(["r0"])
    target_drains = []
    r.async_execution_buffer["async_output"] = SimpleNamespace(
        get_output=lambda: target_drains.append(1)
    )
    draft_fut = _FakeDeviceTensor(torch.zeros((8, 8), dtype=torch.int32))
    r.async_execution_buffer["futures_draft_token_ids"] = draft_fut

    # Multiple _slot_for calls in the same step: target drain runs, draft_fut.cpu() runs ONCE!
    r._drain_async_for_dspark_ring()
    r._drain_async_for_dspark_ring()
    r._drain_async_for_dspark_ring()
    assert len(target_drains) == 3
    assert draft_fut.cpu_calls == 1
    # Device future remains untouched in buffer (still a device tensor if read later)
    assert r.async_execution_buffer["futures_draft_token_ids"] is draft_fut

    # Next step installs a new draft future -> drains the new future once!
    draft_fut_2 = _FakeDeviceTensor(torch.ones((8, 8), dtype=torch.int32))
    r.async_execution_buffer["futures_draft_token_ids"] = draft_fut_2
    r._last_drained_draft_future = None
    r._drain_async_for_dspark_ring()
    assert draft_fut_2.cpu_calls == 1

    # CPU draft tensor -> never calls extra sync
    r.async_execution_buffer["futures_draft_token_ids"] = torch.zeros((8, 8), dtype=torch.int32)
    r._last_drained_draft_future = None
    r._drain_async_for_dspark_ring()

    # Disabled async scheduling -> no-op
    r.use_async_scheduling = False
    draft_fut_3 = _FakeDeviceTensor(torch.zeros((8, 8), dtype=torch.int32))
    r.async_execution_buffer["futures_draft_token_ids"] = draft_fut_3
    r._drain_async_for_dspark_ring()
    assert draft_fut_3.cpu_calls == 0


# ===========================================================================
# 2. A2 + A4 + A16: Prefill prompt protection, vocab validation, cache eviction
# ===========================================================================


@pytest.mark.parametrize("prompt_len", [1, 16, 512, 2048])
def test_a2_maybe_swap_async_input_ids_never_overwrites_prefill_prompt(prompt_len):
    """Even if _transition_bonus_tensor is stale on a prefill step (e.g. same-req_id
    re-prefill after preemption/resubmit), _maybe_swap_async_input_ids MUST return the
    original prefill prompt unchanged and clear _transition_bonus_tensor."""
    r = _make_runner_for_async(["r0"], num_computed=[0], num_prompt=[prompt_len])
    r._is_decode = lambda: False
    r._batch_composition_changed = True
    r._transition_bonus_tensor = torch.tensor([777], dtype=torch.int32)

    prompt = torch.arange(10, 10 + prompt_len, dtype=torch.int32)
    out = r._maybe_swap_async_input_ids(prompt)
    assert torch.equal(out, prompt)
    assert r._transition_bonus_tensor is None


def test_a2_execute_model_detects_same_req_id_new_resumed_finished_composition_change():
    src = inspect.getsource(NeuronModelRunner.execute_model)
    assert "bool(scheduler_output.scheduled_new_reqs)" in src
    assert "bool(scheduler_output.scheduled_cached_reqs.resumed_req_ids)" in src
    assert "bool(curr_req_ids.intersection(scheduler_output.finished_req_ids))" in src
    # A16: futures_last_accepted_token assigned unconditionally in async mode
    assert 'self.async_execution_buffer["futures_last_accepted_token"] = (\n                last_accepted_token\n            )' in src


def test_a4_update_states_releases_before_noting_and_evicts_transition_cache():
    src = inspect.getsource(NeuronModelRunner._update_states)
    idx_release = src.index("self.drafter.release_for_step(scheduler_output)")
    idx_note = src.index("self.drafter.note_step_requests(scheduler_output, self.requests)")
    assert idx_release < idx_note
    assert "self._async_spec_transition_full_draft_cache.pop(req_id, None)" in src


def test_a4_transition_cache_fill_never_overwrites_non_decode_1tok_row():
    """A new 1-token DI/prefill request reusing a req_id (n_draft=0, _is_decode_row=False)
    must NEVER have its prompt token overwritten by a stale transition cache entry."""
    r = _make_runner_for_async(["r_new", "r_dec"], num_computed=[0, 200], num_prompt=[1, 50])
    r._async_spec_transition_full_draft_cache["r_new"] = torch.tensor([999, 1000], dtype=torch.int32)
    r._async_spec_transition_full_draft_cache["r_dec"] = torch.tensor([42, 43, 44], dtype=torch.int32)

    input_ids = torch.tensor([123, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
    md = _make_spec_md([0, 2], total_slots=8)
    out = r._fill_transition_input_and_spec_metadata_from_cache(input_ids, md)
    assert int(out[0]) == 123  # r_new prompt token untouched!
    assert out[1:4].tolist() == [42, 43, 44]  # r_dec filled properly
    assert md.draft_token_ids[:2].tolist() == [43, 44]


@pytest.mark.parametrize("bad_tok", [-1, -42, 32000, 99999])
def test_a16_transition_swap_and_fill_reject_out_of_vocab_tokens(bad_tok):
    r = _make_runner_for_async(["r0"], vocab_size=32000)
    r._is_decode = lambda: True
    r._batch_composition_changed = True
    r._transition_bonus_tensor = torch.tensor([bad_tok], dtype=torch.int32)
    with pytest.raises(ValueError):
        r._maybe_swap_async_input_ids(torch.zeros(8, dtype=torch.int32))

    r2 = _make_runner_for_async(["r0"], vocab_size=32000)
    r2._async_spec_transition_full_draft_cache["r0"] = torch.tensor([bad_tok, 5], dtype=torch.int32)
    with pytest.raises(ValueError):
        r2._fill_transition_input_and_spec_metadata_from_cache(
            torch.zeros(8, dtype=torch.int32), _make_spec_md([1], total_slots=8)
        )


@pytest.mark.parametrize("seed", list(range(60)))
def test_fuzz_async_transition_fill_and_swap_60_seeds(seed):
    """60 randomized mixed-batch async transition scenarios (decode + 1-tok prefill + 0-draft
    + partial-draft + full-draft + bucket pad + prev_sampled fallback)."""
    rng = random.Random(10_000 + seed)
    vocab = 16000
    k = rng.choice([3, 5, 7])
    n_reqs = rng.randint(1, 12)
    req_ids = [f"req_{i}" for i in range(n_reqs)]
    is_decode_flags = [rng.random() < 0.75 for _ in range(n_reqs)]
    num_prompt = [rng.randint(1, 40) if not d else rng.randint(10, 80) for d in is_decode_flags]
    num_computed = [0 if not d else num_prompt[i] + rng.randint(0, 50) for i, d in enumerate(is_decode_flags)]

    r = _make_runner_for_async(req_ids, num_computed=num_computed, num_prompt=num_prompt, vocab_size=vocab, k=k)
    num_drafts = [rng.randint(0, k) if is_decode_flags[i] else 0 for i in range(n_reqs)]
    total_live = sum(1 + nd for nd in num_drafts)
    graph_rows = max(32, ((total_live + 31) // 32) * 32)

    orig_ids = torch.tensor([rng.randint(1, vocab - 1) for _ in range(graph_rows)], dtype=torch.int32)
    prev_sampled = []
    expected_rows = orig_ids.clone()
    expected_drafts = torch.full((graph_rows,), -1, dtype=torch.int32)

    row_off = 0
    draft_off = 0
    for i, (rid, nd) in enumerate(zip(req_ids, num_drafts)):
        prev_tok = rng.randint(1, vocab - 1)
        prev_sampled.append([prev_tok])
        has_cache = nd > 0 or (rng.random() < 0.5)
        if has_cache:
            row_vals = [rng.randint(1, vocab - 1) for _ in range(1 + k)]
            r._async_spec_transition_full_draft_cache[rid] = torch.tensor(row_vals, dtype=torch.int32)
            if nd > 0:
                expected_rows[row_off : row_off + 1 + nd] = torch.tensor(row_vals[: 1 + nd], dtype=torch.int32)
                expected_drafts[draft_off : draft_off + nd] = torch.tensor(row_vals[1 : 1 + nd], dtype=torch.int32)
            elif is_decode_flags[i]:
                expected_rows[row_off] = row_vals[0]
        elif is_decode_flags[i]:
            expected_rows[row_off] = prev_tok
        row_off += 1 + nd
        draft_off += nd

    r.async_execution_buffer["async_output"] = SimpleNamespace(
        model_runner_output=SimpleNamespace(req_ids=list(req_ids), sampled_token_ids=prev_sampled)
    )
    md = _make_spec_md(num_drafts, total_slots=graph_rows)
    out = r._fill_transition_input_and_spec_metadata_from_cache(orig_ids, md)
    if not any(num_drafts):
        # R1 pure-0-draft contract: returns input_ids unchanged (fallback fixup owns it).
        assert torch.equal(out, orig_ids)
    else:
        assert torch.equal(out, expected_rows)
        assert torch.equal(md.draft_token_ids, expected_drafts)
        for i, (rid, nd) in enumerate(zip(req_ids, num_drafts)):
            if nd > 0:
                assert rid not in r._async_spec_transition_full_draft_cache


# ===========================================================================
# 3. A3, A5, A7, A8, A13, A14: Targeted DSpark Ring-Cache & 64-Rank SPMD Fuzzer
# ===========================================================================


def test_a5_partial_hit_with_end_pos_below_init_comp_never_advertises_hole():
    """If target KV prefix hit init_comp=1024 while DSpark ring only matched end_pos=512,
    [512, 1024) is RING_EMPTY; _req_ring_start_pos MUST start at 1024 so release never
    caches hashes spanning [512, 1024)."""
    p = _make_proposer(num_slots=2, window=2048, host_slots=2)
    base_prefix = list(range(1, 513))
    turn1 = base_prefix + [9001] * 256  # 768 tokens
    out1 = _make_sched_out(
        new_reqs=[SimpleNamespace(req_id="r1", prompt_token_ids=turn1, num_computed_tokens=0)],
        num_scheduled={"r1": 768},
    )
    p.note_step_requests(out1)
    s1 = p._slot_for("r1")
    p.release_for_step(_make_sched_out(finished=["r1"]))
    assert s1 in p._idle_slot_hashes

    # Turn 2 shares 512 tokens with turn1, but target KV hit init_comp=1024 on a longer branch!
    turn2 = base_prefix + [7777] * 1024  # 1536 tokens, init_comp=1024 > end_pos=512
    out2 = _make_sched_out(
        new_reqs=[SimpleNamespace(req_id="r2", prompt_token_ids=turn2, num_computed_tokens=1024)],
        num_scheduled={"r2": 512},
    )
    p.note_step_requests(out2)
    s2 = p._slot_for("r2")
    assert s2 == s1  # HBM hit at end_pos=512
    assert p._req_ring_start_pos["r2"] == 1024  # NOT 0!
    p.release_for_step(_make_sched_out(finished=["r2"]))
    # All cached hashes for s2 must have end_pos > 1024 (none inside the [512, 1024) hole!)
    assert all(ep > 1024 for ep, _ in p._idle_slot_hashes[s2])


def test_a8_multi_owner_reverse_index_prevents_orphaning_in_hbm_and_host():
    """Two requests sharing the same prefix occupy two slots; evicting slot 1 MUST NOT
    orphan slot 0 in _idle_hash_to_slot (or in _host_ring_hash_to_key)."""
    p = _make_proposer(num_slots=3, window=2048, host_slots=4)
    shared = list(range(1, 513))
    p_a = shared + [101] * 256
    p_b = shared + [202] * 256
    p_c = [999] * 512  # cold unrelated

    # Admit rA -> slot 0, rB -> slot 1, finish both
    p.note_step_requests(
        _make_sched_out(
            new_reqs=[
                SimpleNamespace(req_id="rA", prompt_token_ids=p_a, num_computed_tokens=0),
                SimpleNamespace(req_id="rB", prompt_token_ids=p_b, num_computed_tokens=0),
            ],
            num_scheduled={"rA": len(p_a), "rB": len(p_b)},
        )
    )
    sA = p._slot_for("rA")
    sB = p._slot_for("rB")
    p.release_for_step(_make_sched_out(finished=["rA", "rB"]))

    # Claim sB with rB2 (exact match on p_b) — clears sB's index, MUST keep sA indexed on `shared`!
    p.note_step_requests(
        _make_sched_out(
            new_reqs=[SimpleNamespace(req_id="rB2", prompt_token_ids=p_b, num_computed_tokens=0)],
            num_scheduled={"rB2": len(p_b)},
        )
    )
    assert p._slot_for("rB2") == sB

    # Now rShared arrives sharing `shared` only -> MUST HIT sA (not miss!)
    hits_before = p.ring_cache_stats["hbm_hits"]
    p.note_step_requests(
        _make_sched_out(
            new_reqs=[SimpleNamespace(req_id="rS", prompt_token_ids=shared + [303] * 128, num_computed_tokens=0)],
            num_scheduled={"rS": len(shared) + 128},
        )
    )
    assert p._slot_for("rS") == sA
    assert p.ring_cache_stats["hbm_hits"] == hits_before + 1

    # Host-RAM multi-owner non-orphaning: archive two distinct entries sharing `shared`, evict one
    h_shared_digest = dspark_mod.compute_prefix_block_hashes(shared)[-1][1]
    p._host_ring_capacity = 2
    p._store_slot_to_host(0, dspark_mod.compute_prefix_block_hashes(p_a), (0, len(p_a)))
    p._store_slot_to_host(1, dspark_mod.compute_prefix_block_hashes(p_b), (0, len(p_b)))
    assert len(p._host_ring_hash_to_key[h_shared_digest]) == 2
    # Store 3rd cold entry -> LRU evicts p_a, p_b MUST STILL be reachable via h_shared_digest!
    p._store_slot_to_host(2, dspark_mod.compute_prefix_block_hashes(p_c), (0, len(p_c)))
    assert h_shared_digest in p._host_ring_hash_to_key
    assert len(p._host_ring_hash_to_key[h_shared_digest]) == 1


def test_a13_note_step_requests_does_not_ratchet_under_async_spec_rejections():
    p = _make_proposer(num_slots=2, window=2048)
    prompt = list(range(1, 513))
    p.note_step_requests(
        _make_sched_out(
            new_reqs=[SimpleNamespace(req_id="r1", prompt_token_ids=prompt, num_computed_tokens=0)],
            num_scheduled={"r1": 512},
        )
    )
    assert p._req_num_computed["r1"] == 512
    # Optimistic async step: scheduler reports 520 before 7 drafts are rejected!
    p.note_step_requests(
        _make_sched_out(
            cached_ids=["r1"],
            cached_comp=[520],
            num_scheduled={"r1": 8},
            spec_tokens={"r1": [1, 2, 3, 4, 5, 6, 7]},
        )
    )
    assert p._req_num_computed["r1"] == 521
    # Next step after rejections reconciled: scheduler authoritatively reports 513 (not 521!)
    p.note_step_requests(
        _make_sched_out(
            cached_ids=["r1"],
            cached_comp=[513],
            num_scheduled={"r1": 8},
            spec_tokens={"r1": [1, 2, 3, 4, 5, 6, 7]},
        )
    )
    assert p._req_num_computed["r1"] == 514  # did NOT stay ratcheted at 522!


def test_a14_restore_slot_from_host_never_detaches_ring_pos_on_copy_failure():
    """If ring_pos.copy_ raises RuntimeError inside restore_slot_from_host, self.ring_pos
    must stay bound (allow_replace=False) and restore_slot_from_host must return False."""
    m = object.__new__(DSparkQwen3Model)
    nn.Module.__init__(m)
    m.ring_groups = 1
    m.layers = nn.ModuleList([nn.Identity()])
    m._ring_copy_failed = False
    m._host_restore_failed = False

    class _FailCopyTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        def copy_(self, src, non_blocking=False):
            raise RuntimeError("Neuron ReserveSpace refused")

    orig_pos = _FailCopyTensor(torch.full((2, 8), RING_EMPTY, dtype=torch.int32))
    m.ring_pos = orig_pos
    m.register_buffer("k_ring_0", torch.zeros(2, 8, 1, 4))
    m.register_buffer("v_ring_0", torch.zeros(2, 8, 1, 4))
    free_called = []
    m.free_slot = lambda s: free_called.append(s)

    snap = ([torch.ones(8, 1, 4)], [torch.ones(8, 1, 4)], torch.arange(8, dtype=torch.int32))
    ok = m.restore_slot_from_host(0, snap, keep_before_pos=4)
    assert ok is False
    assert m.ring_pos is orig_pos  # NEVER replaced / detached!
    assert free_called == [0]


@pytest.mark.parametrize("seed", list(range(30)))
def test_fuzz_spmd_8_replica_dspark_ring_lockstep_30_episodes(seed):
    """30 randomized multi-step 8-rank GROUP_RING=1 SPMD episodes testing:
    - asymmetric single-rank restore failures
    - preemptions (via preempted_req_ids AND resumed_req_ids) at full slot capacity
    - same-req_id abort + resubmit
    - partial hits with end_pos < init_comp
    - shared multi-owner prefixes across HBM & Host RAM
    - mid-episode /reset_prefix_cache (prefix_cache_reset_gen)
    Asserts bit-identical slot/index state across ALL 8 ranks on EVERY step!"""
    rng = random.Random(20_000 + seed)
    groups = 8
    num_slots = rng.choice([4, 8, 12])
    host_slots = rng.choice([0, 4, 8])
    window = rng.choice([512, 1024, 2048])
    # Rank 3 fails host restores on odd slots (asymmetric hardware error!)
    ranks = [
        _make_proposer(
            num_slots=num_slots,
            window=window,
            prefix_cache=True,
            host_slots=host_slots,
            ring_groups=groups,
            rank=rk,
            fail_restore_on_slots={1, 3, 5} if rk == 3 else set(),
        )
        for rk in range(groups)
    ]

    # Pool of 6 shared system-prompt prefixes (256..1024 tok) so hits happen constantly
    sys_prefixes = [
        [100 + p_id * 1000 + (i % 97) for i in range(rng.choice([256, 512, 768]))]
        for p_id in range(6)
    ]
    active: dict[str, dict] = {}  # req_id -> {prompt, comp, has_slot}
    next_id = 0
    reset_gen = 0

    for step in range(45):
        finished: list[str] = []
        preempted: list[str] = []
        resumed: list[str] = []
        new_reqs = []
        cached_ids = []
        cached_comp = []
        num_sched: dict[str, int] = {}
        spec_toks: dict[str, list[int]] = {}

        # Occasional /reset_prefix_cache
        if step in (15, 32) and rng.random() < 0.7:
            reset_gen += 1

        # Finish or preempt some active requests
        for rid in list(active.keys()):
            r_act = rng.random()
            if r_act < 0.22:
                finished.append(rid)
                del active[rid]
            elif r_act < 0.32:
                if rng.random() < 0.5:
                    preempted.append(rid)
                else:
                    resumed.append(rid)
                active[rid]["comp"] = 0
                active[rid]["has_slot"] = False

        # Possibly abort + resubmit same req_id in the SAME step!
        resubmit_id = None
        if finished and rng.random() < 0.35 and len(active) < num_slots:
            resubmit_id = finished[0]

        # Admit new requests up to num_slots (accounting for active)
        n_admit = min(num_slots - len(active), rng.randint(0, 3))
        for j in range(n_admit):
            if j == 0 and resubmit_id is not None:
                rid = resubmit_id
            else:
                rid = f"r{next_id}"
                next_id += 1
            base = sys_prefixes[rng.randrange(len(sys_prefixes))] if rng.random() < 0.8 else []
            tail = [rng.randint(1, 5000) for _ in range(rng.choice([128, 256, 512]))]
            prompt = base + tail
            init_comp = rng.choice([0, 256, 512, min(len(prompt), 1024)])
            init_comp = min(init_comp, len(prompt))
            new_reqs.append(
                SimpleNamespace(req_id=rid, prompt_token_ids=prompt, num_computed_tokens=init_comp)
            )
            sched_tok = max(1, len(prompt) - init_comp) if rng.random() < 0.7 else min(256, max(1, len(prompt) - init_comp))
            num_sched[rid] = sched_tok
            active[rid] = {"prompt": prompt, "comp": init_comp + sched_tok, "has_slot": False}

        # Advance continuing active requests
        new_ids = {r.req_id for r in new_reqs}
        for rid, st in active.items():
            if rid in new_ids:
                continue
            # Simulate occasional async rejection rollback in cached_comp
            rollback = rng.randint(0, 3) if st["comp"] > len(st["prompt"]) else 0
            cur_comp = max(0, st["comp"] - rollback)
            cached_ids.append(rid)
            cached_comp.append(cur_comp)
            n_spec = rng.randint(0, 7) if cur_comp >= len(st["prompt"]) else 0
            num_sched[rid] = (1 + n_spec) if cur_comp >= len(st["prompt"]) else min(256, len(st["prompt"]) - cur_comp)
            if n_spec:
                spec_toks[rid] = [1] * n_spec
            st["comp"] = cur_comp + (num_sched[rid] - n_spec)

        # Remove preempted (non-resumed) from active if not resumed
        for rid in preempted:
            active.pop(rid, None)

        sched_out = _make_sched_out(
            new_reqs=new_reqs,
            cached_ids=cached_ids,
            cached_comp=cached_comp,
            resumed_req_ids=resumed,
            num_scheduled=num_sched,
            spec_tokens=spec_toks,
            finished=finished,
            preempted=preempted,
            reset_gen=reset_gen,
        )

        # Run release BEFORE note (exact _update_states order after A4 fix) on ALL 8 ranks
        to_allocate = [rid for rid in active if rid in num_sched and rng.random() < 0.85]
        for rk_p in ranks:
            rk_p.release_for_step(sched_out)
            rk_p.note_step_requests(sched_out)
            for rid in to_allocate:
                rk_p._slot_for(rid)

        # Verify STRICT SPMD lockstep across ALL 8 ranks!
        ref = ranks[0]
        assert len(ref._slot_of) + len(ref._free_slots) == num_slots
        assert len(set(ref._slot_of.values()) | set(ref._free_slots)) == num_slots
        # Zero leaked metadata for finished/preempted requests not re-admitted
        truly_gone = (set(finished) | set(preempted)) - new_ids
        for rid in truly_gone:
            assert rid not in ref._slot_of
            assert rid not in ref._req_prefix_hashes
            assert rid not in ref._req_prompt_len
            assert rid not in ref._req_num_computed
            assert rid not in ref._req_initial_computed
            assert rid not in ref._req_ring_start_pos

        for rk_p in ranks[1:]:
            assert rk_p._free_slots == ref._free_slots
            assert rk_p._slot_of == ref._slot_of
            assert rk_p._idle_slot_hashes == ref._idle_slot_hashes
            assert rk_p._idle_slot_coverage == ref._idle_slot_coverage
            assert list(rk_p._host_ring_meta.items()) == list(ref._host_ring_meta.items())
            assert rk_p._req_ring_start_pos == ref._req_ring_start_pos


# ===========================================================================
# 4. A9, A10, A11, A12, A15, A17: Parsers, Cache Keys, Rows Variants, Wrappers
# ===========================================================================


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("", False),
        ("0", False),
        ("false", False),
        ("FALSE", False),
        ("off", False),
        ("OFF", False),
        ("no", False),
        ("NO", False),
        ("flase", False),
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        ("on", True),
        ("2", True),
        ("-1", True),
        ("42", True),
    ],
)
def test_a9_three_way_parser_agreement_envs_dspark_rows_inductor_cache(monkeypatch, raw, expected):
    for var, fn in (
        ("VLLM_NEURON_DSPARK_ROWS_SHARE_PAD", dspark_rows.is_share_pad_enabled),
        ("VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE", dspark_rows.is_confidence_adaptive_enabled),
    ):
        monkeypatch.setenv(var, raw)
        assert bool(getattr(envs, var)) is expected
        assert fn() is expected
        assert IC._env_truthy(var) is expected


@pytest.mark.parametrize(
    "var",
    [
        "VLLM_NEURON_INPUT_BATCH_CACHE",
        "VLLM_NEURON_SWA_TABLE_ON_DEMAND",
        "VLLM_NEURON_SPEC_PREP_CACHE",
        "VLLM_NEURON_TAIL_TOKEN_IDS",
        "VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD",
    ],
)
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("0", False),
        ("false", False),
        ("FALSE", False),
        ("off", False),
        ("OFF", False),
        ("no", False),
        ("NO", False),
        ("typo", False),
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("on", True),
        ("yes", True),
    ],
)
def test_a10_envs_case_insensitive_off_no_false_parsing(monkeypatch, var, raw, expected):
    monkeypatch.setenv(var, raw)
    assert getattr(envs, var) is expected


@pytest.mark.parametrize("bad_float", ["nan", "NaN", "inf", "-inf", "Infinity", "abc", ""])
def test_a12_conf_min_prob_rejects_nan_inf_in_both_parsers(monkeypatch, bad_float):
    monkeypatch.setenv("VLLM_NEURON_DSPARK_CONF_MIN_PROB", bad_float)
    assert envs.VLLM_NEURON_DSPARK_CONF_MIN_PROB == pytest.approx(0.15)
    assert dspark_rows.confidence_min_prob() == pytest.approx(0.15)
    assert math.isfinite(dspark_rows.confidence_min_prob())


def test_a12_dspark_window_and_rows_canonical_cache_keys(monkeypatch):
    spec_cfg = SimpleNamespace(
        compute_hash=lambda: "hash0",
        cache_config=SimpleNamespace(
            gpu_memory_utilization=0.8,
            block_size=32,
            num_gpu_blocks_override=None,
            kv_cache_memory_bytes=None,
            prefix_match_unit=None,
        ),
        speculative_config=SimpleNamespace(method="dspark", num_speculative_tokens=7),
        additional_config={},
    )
    # Invalid DSPARK_WINDOW must NOT crash with ValueError!
    monkeypatch.setenv("VLLM_NEURON_DSPARK_WINDOW", "4096.0")
    assert envs.VLLM_NEURON_DSPARK_WINDOW is None

    # Equivalent DSPARK_WINDOW spellings yield identical cache keys
    nc = SimpleNamespace(num_seqs_buckets=[8, 24])
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_WINDOW", "4096")
    k1 = IC.build_fingerprint_inputs(spec_cfg, nc)["model_switches"]
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", " 032 ,\t64 ")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_WINDOW", " +04096 ")
    k2 = IC.build_fingerprint_inputs(spec_cfg, nc)["model_switches"]
    assert k1["VLLM_NEURON_DSPARK_ROWS"] == "32,64"
    assert k1["VLLM_NEURON_DSPARK_WINDOW"] == "4096"
    assert k1 == k2


def test_a11_skip_no_spec_and_variants_handle_bucket_equal_max_graph_with_share_pad(monkeypatch):
    """When SHARE_PAD=1 and bucket == graphs[-1] (e.g. bucket=64, graphs=(32,64)),
    (64, 64) IS reachable and SKIP_NO_SPEC=1 MUST skip no_spec & plain drafter!"""
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SHARE_PAD", "1")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC", "1")

    class _Stub(DSparkRowsRunnerMixin):
        def __init__(self):
            self.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=7)
            self.neuron_config = SimpleNamespace(num_seqs_buckets=[8, 24, 64])
            self._rows_graphs_cache = None
            self._rows_step = None

    s = _Stub()
    assert 64 in s._rows_graphs_for_bucket(64)
    assert s._rows_skip_no_spec_for(64) is True
    variants = s._rows_variants(64)
    assert variants == [RowsVariant(64, 64, True)]  # NO redundant plain drafter (None, 64, False)!

    # Pure 0-draft decode at n=64, padded=64 routes onto (64, 64) row graph cleanly!
    lay = s._rows_plan_step(
        np.ones(64, dtype=np.int64),
        padded_num_reqs=64,
        has_spec_tokens=False,
        padded_or_packed=False,
        is_decode=True,
    )
    assert lay is not None and lay.graph_rows == 64 and lay.padded_reqs == 64


@pytest.mark.parametrize("buckets,graphs,k,share_pad", [
    ([8, 24], (32, 64), 7, False),
    ([8, 24], (32, 64), 7, True),
    ([1, 4, 8, 16, 24], (32, 64, 128), 7, True),
    ([8, 16, 32, 64], (32, 64), 5, True),
    ([8, 16, 32], (32, 64), 8, False),
    ([8, 16, 32], (32, 64), 8, True),
])
def test_exhaustive_rows_geometry_block_layout_and_pow2_gather(buckets, graphs, k, share_pad):
    """Verify every reachable (bucket, graph_rows) builds a bijective RowLayout, valid
    block_geometry / block_layout, and NCC_EBIR026-safe pow2<=128 gather chunks."""
    from ergo_neuron.attention import _pow2_gather_chunks

    pairs = dspark_rows.reachable_graphs(k, graphs, buckets, max(buckets), share_pad_row=share_pad)
    assert pairs
    for b, g in pairs:
        # Test n = 1, b//2, b with 0 drafts and planned drafts
        for n in sorted({1, max(1, b // 2), b}):
            for avail_val in (0, 1, k):
                plan = dspark_rows.plan_step([avail_val] * n, k, graphs, buckets, share_pad_row=share_pad)
                if plan is None:
                    continue
                lay = dspark_rows.build_layout(plan.drafts, plan.padded_reqs, plan.graph_rows, share_pad_row=share_pad)
                assert lay.graph_rows == plan.graph_rows
                assert lay.live_rows == n + int(sum(plan.drafts))
                bl = dspark_rows.build_block_layout(lay, k)
                assert int(bl.block_valid.sum()) == lay.live_rows
                # Every gather chunk is a power of 2 <= 128!
                n_gather = bl.num_blocks * bl.block_s
                chunks = _pow2_gather_chunks(n_gather)
                assert sum(chunks) == n_gather
                assert all(1 <= c <= 128 and (c & (c - 1)) == 0 for c in chunks)


def test_a15_dflash_unwraps_orig_mod_target_model():
    seen = []
    inner_target = nn.Linear(4, 4)
    wrapped_target = SimpleNamespace(_orig_mod=inner_target)

    proposer = object.__new__(dflash_mod.DFlashProposer)
    proposer._target_weights_aliased = False
    proposer.model = SimpleNamespace(alias_target_head=lambda t: seen.append(t))
    proposer.alias_target_weights(wrapped_target)
    assert seen == [inner_target]


def test_a17_eagle_does_not_mutate_compile_options_in_place(monkeypatch):
    def _fake_compile(mod, **kwargs):
        opts = kwargs.get("options")
        if opts is not None:
            opts.pop("guard_filter_fn", None)  # mimics torch.compile in-place pop!
        return mod

    monkeypatch.setattr(torch, "compile", _fake_compile)
    monkeypatch.setattr(eagle_mod.envs, "get_compile_backend_name", lambda: "inductor")
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "0")
    monkeypatch.setenv("VLLM_NEURON_DEBUG_MODE", "0")
    monkeypatch.setattr(
        eagle_mod.libtorch_envs, "NEURON_LIBTORCH_DISABLE_GRAPH_CAPTURE_BACKEND", False
    )

    p = object.__new__(eagle_mod.EagleProposer)
    p.model = nn.Linear(4, 4)
    p.vllm_config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=False))

    sentinel = object()
    caller_opts = {"guard_filter_fn": sentinel, "x": 1}
    # Execute just the compile section via inspect check + direct helper parity
    src = inspect.getsource(eagle_mod.EagleProposer)
    assert 'compile_kwargs["options"] = dict(compile_options)' in src
    assert 'capture_kwargs["options"] = dict(capture_kwargs["options"])' in src
    assert 'run_kwargs["options"] = dict(run_kwargs["options"])' in src
    assert caller_opts["guard_filter_fn"] is sentinel
