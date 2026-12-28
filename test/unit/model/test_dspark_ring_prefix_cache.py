# SPDX-License-Identifier: Apache-2.0
"""Rigorous tests for Opt 2: Prefix-Persistent DSpark Draft KV Ring
- VLLM_NEURON_DSPARK_RING_PREFIX_CACHE=1 (Tier-1 HBM LRU slot affinity + truncate_slot)
- VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS=N (optional extra HBM standby slots)
- VLLM_NEURON_DSPARK_RING_HOST_SLOTS=N (Tier-2 Host-RAM warm ring cache with replica matching)
- Multi-rank GROUP_RING=8 SPMD determinism under evictions, preemptions, and host restores
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.qwen3 import dflash_model, dspark_model
from vllm_neuron.model.qwen3 import model as qwen3_model
from vllm_neuron.model.qwen3.dspark_model import (
    RING_EMPTY,
    DSparkConfig,
    DSparkQwen3ForCausalLM,
)
from vllm_neuron.vllm.spec_decode.dspark import (
    RING_PREFIX_BLOCK_TOKENS,
    DSparkProposer,
    compute_prefix_block_hashes,
)


class _RankGroup:
    def __init__(self, world_size: int = 1, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None
        self.rank_in_group_tensor = torch.tensor([rank], dtype=torch.int32)

    def all_reduce(self, x):
        return x


def _make_proposer(
    monkeypatch,
    *,
    max_num_seqs: int = 4,
    window: int = 512,
    prefix_cache: int = 1,
    extra_slots: int = 0,
    host_slots: int = 0,
    world_size: int = 1,
    rank: int = 0,
    group_ring: int = 0,
    num_kv_heads: int = 2,
):
    grp = _RankGroup(world_size=world_size, rank=rank)
    for mod in (qwen3_model, dflash_model, dspark_model):
        monkeypatch.setattr(mod, "get_tp_group", lambda g=grp: g)
    monkeypatch.setenv("VLLM_NEURON_DSPARK_RING_PREFIX_CACHE", str(prefix_cache))
    monkeypatch.setenv("VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS", str(extra_slots))
    monkeypatch.setenv("VLLM_NEURON_DSPARK_RING_HOST_SLOTS", str(host_slots))
    monkeypatch.setenv("VLLM_NEURON_DSPARK_GROUP_RING", str(group_ring))
    monkeypatch.delenv("VLLM_NEURON_DSPARK_WINDOW", raising=False)
    monkeypatch.delenv("VLLM_NEURON_DSPARK_ROWS", raising=False)

    hf_dict = {
        "architectures": ["DSparkDraftModel"],
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": max(4, world_size),
        "num_key_value_heads": num_kv_heads,
        "head_dim": 8,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "torch_dtype": torch.float32,
        "block_size": 4,
        "sliding_window": window,
        "dflash_config": {"target_layer_ids": [0], "mask_token_id": 3, "markov_rank": 8},
    }
    hf_ns = SimpleNamespace(**hf_dict, to_dict=lambda: dict(hf_dict))
    vllm_cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="dspark",
            num_speculative_tokens=4,
            draft_model_config=SimpleNamespace(hf_config=hf_ns),
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
    )
    prop = DSparkProposer(vllm_cfg, torch.device("cpu"))
    cfg = DSparkConfig.from_configs(
        SimpleNamespace(
            **{**hf_dict, "dspark_window": prop.window, "dspark_ring_slots": prop.num_slots},
            to_dict=lambda: {
                **hf_dict,
                "dspark_window": prop.window,
                "dspark_ring_slots": prop.num_slots,
            },
        )
    )
    torch.manual_seed(7)
    model = DSparkQwen3ForCausalLM(cfg)
    model.model.allocate_ring(torch.device("cpu"))
    prop.model = model
    return prop


def _sched_out(new_reqs=(), finished=(), preempted=(), num_scheduled=None, cached_reqs=None):
    return SimpleNamespace(
        scheduled_new_reqs=list(new_reqs),
        scheduled_cached_reqs=cached_reqs,
        finished_req_ids=set(finished),
        preempted_req_ids=set(preempted),
        num_scheduled_tokens=dict(num_scheduled or {}),
    )


def _new_req(req_id: str, prompt_ids: list[int], num_computed: int = 0):
    return SimpleNamespace(
        req_id=req_id,
        prompt_token_ids=prompt_ids,
        num_computed_tokens=num_computed,
    )


# ---------------------------------------------------------------------------
# 1. Default-OFF behavior is 100% unchanged
# ---------------------------------------------------------------------------


def test_default_off_always_clears_slot_fifo(monkeypatch):
    prop = _make_proposer(monkeypatch, max_num_seqs=3, prefix_cache=0)
    assert prop.num_slots == 3
    p1 = list(range(1, 513))
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("r1", p1)], num_scheduled={"r1": 512}))
    s1 = prop._slot_for("r1")
    # Write synthetic data into slot s1
    prop.model.model.ring_pos[s1, :512] = torch.arange(512, dtype=torch.int32)
    prop.release_for_step(_sched_out(finished=["r1"]))

    # Turn 2 with identical prefix: when flag is OFF, must pop FIFO slot 1 (not reuse warm s1!)
    p2 = p1 + list(range(5000, 5100))
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("r2", p2, num_computed=512)], num_scheduled={"r2": 100}))
    s2 = prop._slot_for("r2")
    assert s2 != s1
    assert (prop.model.model.ring_pos[s2] == RING_EMPTY).all()


# ---------------------------------------------------------------------------
# 2. Tier-1 HBM LRU slot affinity + exact truncation of post-prefix rows
# ---------------------------------------------------------------------------


def test_tier1_hbm_prefix_hit_preserves_prefix_and_truncates_stale_continuation(monkeypatch):
    prop = _make_proposer(monkeypatch, max_num_seqs=4, window=1024, prefix_cache=1)
    # Turn 1: prompt 512 tokens, then generated 60 tokens (positions 512..571)
    p1 = [i % 50 + 1 for i in range(512)]
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("t1", p1)], num_scheduled={"t1": 512}))
    s1 = prop._slot_for("t1")
    backbone = prop.model.model
    # Fill K/V and ring_pos for 0..571 (512..571 = previous turn's continuation)
    backbone.k_ring[0][s1, :572] = torch.arange(572, dtype=torch.float32).view(572, 1, 1)
    backbone.v_ring[0][s1, :572] = torch.arange(572, dtype=torch.float32).view(572, 1, 1) * 2.0
    backbone.ring_pos[s1, :572] = torch.arange(572, dtype=torch.int32)

    # Finish t1 -> slot s1 stays warm & indexed
    prop.release_for_step(_sched_out(finished=["t1"]))

    # Turn 2: shares first 512 tokens, diverges after 512 (e.g. edited turn or new tool output)
    p2 = p1 + [7] * 120
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("t2", p2, num_computed=512)], num_scheduled={"t2": 120}))
    s2 = prop._slot_for("t2")

    assert s2 == s1, "Multi-turn prefix hit must inherit the exact warm HBM ring slot"
    assert prop.ring_cache_stats["hbm_hits"] == 1
    # Positions 0..511 MUST remain intact (bit-exact K/V and ring_pos)!
    assert torch.equal(backbone.ring_pos[s2, :512], torch.arange(512, dtype=torch.int32))
    assert float(backbone.k_ring[0][s2, 511, 0, 0]) == 511.0
    # Positions >= 512 (old continuation) MUST be invalidated to RING_EMPTY!
    assert (backbone.ring_pos[s2, 512:] == RING_EMPTY).all()


def test_tier1_partial_prefix_match_truncates_to_exact_divergence_block(monkeypatch):
    prop = _make_proposer(monkeypatch, max_num_seqs=3, window=1024, prefix_cache=1)
    # Turn 1: 768 tokens (3 blocks of 256)
    p1 = [10] * 256 + [20] * 256 + [30] * 256
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("a", p1)], num_scheduled={"a": 768}))
    sa = prop._slot_for("a")
    prop.model.model.ring_pos[sa, :768] = torch.arange(768, dtype=torch.int32)
    prop.release_for_step(_sched_out(finished=["a"]))

    # Turn 2: matches first 512 tokens (blocks 0 and 1), diverges in block 2!
    p2 = [10] * 256 + [20] * 256 + [99] * 300
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("b", p2, num_computed=512)], num_scheduled={"b": 300}))
    sb = prop._slot_for("b")

    assert sb == sa
    # Blocks 0..1 (< 512) preserved; block 2 (>= 512) invalidated!
    assert torch.equal(prop.model.model.ring_pos[sb, :512], torch.arange(512, dtype=torch.int32))
    assert (prop.model.model.ring_pos[sb, 512:] == RING_EMPTY).all()


def test_preempted_request_is_never_cached_and_goes_to_lru_head(monkeypatch):
    prop = _make_proposer(monkeypatch, max_num_seqs=2, window=512, prefix_cache=1)
    p1 = [1] * 512
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("pre", p1)], num_scheduled={"pre": 256}))
    s_pre = prop._slot_for("pre")
    prop.model.model.ring_pos[s_pre, :256] = torch.arange(256, dtype=torch.int32)
    # Preempted before finishing prompt
    prop.release_for_step(_sched_out(preempted=["pre"]))
    assert s_pre not in prop._idle_slot_hashes
    assert prop._free_slots[0] == s_pre  # placed at LRU head for immediate reuse

    # Another request with same prompt must NOT hit the preempted slot's stale data
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("new", p1)], num_scheduled={"new": 512}))
    s_new = prop._slot_for("new")
    assert s_new == s_pre
    assert prop.ring_cache_stats["hbm_hits"] == 0
    assert prop.ring_cache_stats["misses"] == 2
    assert (prop.model.model.ring_pos[s_new] == RING_EMPTY).all()


# ---------------------------------------------------------------------------
# 3. Tier-2 Host-RAM warm ring cache + extra standby HBM slots accounting
# ---------------------------------------------------------------------------


def test_tier2_host_ring_evict_and_restore_bit_exact(monkeypatch):
    # Only 2 HBM slots, 4 Host-RAM slots
    prop = _make_proposer(monkeypatch, max_num_seqs=2, window=512, prefix_cache=1, host_slots=4)
    backbone = prop.model.model

    # Request A fills slot 0 with unique pattern, finishes -> idle in HBM
    pA = [11] * 512
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("A", pA)], num_scheduled={"A": 512}))
    sA = prop._slot_for("A")
    kA_orig = torch.randn_like(backbone.k_ring[0][sA])
    vA_orig = torch.randn_like(backbone.v_ring[0][sA])
    backbone.k_ring[0][sA].copy_(kA_orig)
    backbone.v_ring[0][sA].copy_(vA_orig)
    backbone.ring_pos[sA, :512] = torch.arange(512, dtype=torch.int32)
    prop.release_for_step(_sched_out(finished=["A"]))

    # Requests B and C occupy BOTH HBM slots -> forces slot sA to evict to Host RAM!
    pB, pC = [22] * 512, [33] * 512
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("B", pB), _new_req("C", pC)], num_scheduled={"B": 512, "C": 512}))
    sB = prop._slot_for("B")
    sC = prop._slot_for("C")
    assert {sB, sC} == {0, 1}
    assert prop.ring_cache_stats["host_stores"] == 1

    # Free B, then Turn 2 of A arrives -> MUST hit Tier-2 Host RAM and restore bit-exact K/V!
    prop.release_for_step(_sched_out(finished=["B"]))
    pA2 = pA + [44] * 64
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("A2", pA2, num_computed=512)], num_scheduled={"A2": 64}))
    sA2 = prop._slot_for("A2")
    assert sA2 == sB
    assert prop.ring_cache_stats["host_hits"] == 1
    assert torch.equal(backbone.k_ring[0][sA2], kA_orig)
    assert torch.equal(backbone.v_ring[0][sA2], vA_orig)
    assert torch.equal(backbone.ring_pos[sA2, :512], torch.arange(512, dtype=torch.int32))
    assert (backbone.ring_pos[sA2, 512:] == RING_EMPTY).all()


def test_extra_standby_slots_accounted_in_ring_bytes(monkeypatch):
    p_base = _make_proposer(monkeypatch, max_num_seqs=4, window=256, prefix_cache=1, extra_slots=0)
    p_extra = _make_proposer(monkeypatch, max_num_seqs=4, window=256, prefix_cache=1, extra_slots=2)
    assert p_base.num_slots == 4 and p_extra.num_slots == 6
    assert p_extra.model.model.ring_bytes() > p_base.model.model.ring_bytes()


# ---------------------------------------------------------------------------
# 4. Multi-rank GROUP_RING=4 SPMD determinism stress test
# ---------------------------------------------------------------------------


def test_group_ring_multi_rank_spmd_determinism(monkeypatch):
    """Simulate 8 TP ranks with 2 KV heads (ring_groups=4) across 40 multi-turn requests
    with HBM hits, Host-RAM restores, evictions, and preemptions. Every rank MUST assign the
    exact same slot index on every single request."""
    world, nkv = 8, 2
    proposers = [
        _make_proposer(
            monkeypatch,
            max_num_seqs=8,
            window=512,
            prefix_cache=1,
            host_slots=8,
            world_size=world,
            rank=r,
            group_ring=1,
            num_kv_heads=nkv,
        )
        for r in range(world)
    ]
    assert all(p.model.model.ring_groups == 4 for p in proposers)

    sessions = {s: [100 + s] * 256 + [200 + s] * 256 for s in range(12)}
    active: list[str] = []

    for step in range(40):
        new_reqs = []
        finished = []
        preempted = []
        num_sched = {}

        # Finish or preempt oldest active request when > 5 active
        if len(active) >= 6:
            rid = active.pop(0)
            if step % 7 == 0:
                preempted.append(rid)
            else:
                finished.append(rid)

        # Admit a new turn of one of the 12 sessions
        sess = step % 12
        rid = f"req_{step}_s{sess}"
        prompt = sessions[sess] + [step % 50 + 1] * 128
        sessions[sess] = prompt[:768] if len(prompt) >= 768 else prompt
        new_reqs.append(_new_req(rid, prompt, num_computed=0))
        num_sched[rid] = len(prompt)
        active.append(rid)

        so = _sched_out(new_reqs=new_reqs, finished=finished, preempted=preempted, num_scheduled=num_sched)
        slots_by_rank = []
        for p in proposers:
            p.note_step_requests(so)
            p.release_for_step(so)
            slots_by_rank.append([p._slot_for(r) for r in active])

        # Every single TP rank MUST agree 100% on the exact slot list!
        for r in range(1, world):
            assert slots_by_rank[r] == slots_by_rank[0], (
                f"Step {step}: rank {r} slots {slots_by_rank[r]} != rank 0 {slots_by_rank[0]}"
            )

    # Confirm both HBM hits and Host-RAM hits actually fired during the stress test!
    stats = proposers[0].ring_cache_stats
    assert stats["hbm_hits"] + stats["host_hits"] > 0, f"Expected cache hits, got {stats}"


# ---------------------------------------------------------------------------
# 5. Regression tests for silent failure modes (NEFF buffer identity, out-of-window
#    prefix matches, async drain ordering)
# ---------------------------------------------------------------------------


def test_host_restore_preserves_neff_bound_buffer_identity_on_slice_copy_error(monkeypatch):
    """Regression: when Neuron refuses slice copy kr[local].copy_(...), restore_slot_from_host
    MUST update the NEFF-bound k_ring_i / v_ring_i buffers IN-PLACE via full-tensor copy_,
    NEVER replacing the attribute with a detached tensor."""
    prop = _make_proposer(monkeypatch, max_num_seqs=2, window=512, prefix_cache=1, host_slots=2)
    backbone = prop.model.model

    orig_k0 = backbone.k_ring_0
    orig_v0 = backbone.v_ring_0
    orig_k1 = backbone.k_ring_1
    orig_v1 = backbone.v_ring_1

    # Snapshot a known pattern from slot 0
    k0_pat = torch.randn_like(orig_k0[0])
    v0_pat = torch.randn_like(orig_v0[0])
    orig_k0[0].copy_(k0_pat)
    orig_v0[0].copy_(v0_pat)
    backbone.ring_pos[0, :512] = torch.arange(512, dtype=torch.int32)
    snap = backbone.snapshot_slot_to_host(0)

    # Clear slot 1 and simulate Neuron's shared-storage slice copy_ refusal ONLY on views of the
    # device-bound ring tensors (while allowing CPU staging copies and full-tensor copy_, matching
    # real Neuron runtime behavior).
    orig_k0[1].zero_()
    orig_v0[1].zero_()
    device_ring_ids = {id(orig_k0), id(orig_v0), id(orig_k1), id(orig_v1)}
    orig_copy = torch.Tensor.copy_

    def _refuse_view_copy(self, src, non_blocking=False):
        if self._base is not None and id(self._base) in device_ring_ids:
            raise RuntimeError("Can't call ReserveSpace on shared storage")
        return orig_copy(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", _refuse_view_copy)

    ok = backbone.restore_slot_from_host(1, snap, keep_before_pos=512)
    assert ok is True
    # Exact tensor identity preserved (compiled NEFF stays bound to the restored HBM buffers!)
    assert backbone.k_ring_0 is orig_k0
    assert backbone.v_ring_0 is orig_v0
    assert backbone.k_ring_1 is orig_k1
    assert backbone.v_ring_1 is orig_v1
    assert torch.equal(orig_k0[1], k0_pat)
    assert torch.equal(orig_v0[1], v0_pat)
    assert torch.equal(backbone.ring_pos[1, :512], torch.arange(512, dtype=torch.int32))


def test_host_restore_cleans_slot_when_full_copy_also_refused(monkeypatch):
    """Regression: if even full-tensor copy_ is refused, restore_slot_from_host must NOT
    detach k_ring_i or mark ring_pos valid over stale K/V; it must clear the slot cleanly."""
    prop = _make_proposer(monkeypatch, max_num_seqs=2, window=512, prefix_cache=1, host_slots=2)
    backbone = prop.model.model
    orig_k0 = backbone.k_ring_0

    pA = [11] * 512
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("A", pA)], num_scheduled={"A": 512}))
    sA = prop._slot_for("A")
    backbone.ring_pos[sA, :512] = torch.arange(512, dtype=torch.int32)
    prop.release_for_step(_sched_out(finished=["A"]))

    # Evict A to Host RAM
    prop.note_step_requests(
        _sched_out(
            new_reqs=[_new_req("B", [22] * 512), _new_req("C", [33] * 512)],
            num_scheduled={"B": 512, "C": 512},
        )
    )
    prop._slot_for("B")
    prop._slot_for("C")
    prop.release_for_step(_sched_out(finished=["B"]))

    # Refuse ALL copy_ on the device-bound ring tensors (both views and full-tensor copy_)
    # while allowing CPU staging copies and int32 ring_pos copy_.
    device_ring_ids = {
        id(backbone.k_ring_0),
        id(backbone.v_ring_0),
        id(backbone.k_ring_1),
        id(backbone.v_ring_1),
    }
    orig_copy = torch.Tensor.copy_

    def _refuse_kv_copy(self, src, non_blocking=False):
        if id(self) in device_ring_ids or (
            self._base is not None and id(self._base) in device_ring_ids
        ):
            raise RuntimeError("device copy_ refused")
        return orig_copy(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", _refuse_kv_copy)

    pA2 = pA + [44] * 64
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("A2", pA2, num_computed=512)], num_scheduled={"A2": 64}))
    sA2 = prop._slot_for("A2")
    assert backbone.k_ring_0 is orig_k0
    assert (backbone.ring_pos[sA2] == RING_EMPTY).all()
    assert prop.ring_cache_stats["host_hits"] == 0


def test_out_of_window_prefix_match_skips_useless_restore(monkeypatch):
    """Regression: if Turn 1 wrapped past `window`, a shorter prefix match strictly below
    `max_written - window` has 0 retained rows in the ring and must be skipped."""
    prop = _make_proposer(monkeypatch, max_num_seqs=2, window=512, prefix_cache=1, host_slots=4)
    # Turn 1: 2048 tokens (> window=512), so ring only retains positions [1536..2047].
    p_shared = [7] * 512
    p1 = p_shared + [8] * 1536
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("t1", p1)], num_scheduled={"t1": len(p1)}))
    prop._slot_for("t1")
    prop.release_for_step(_sched_out(finished=["t1"]))

    # Turn 2 shares only p_shared (end_pos=512 <= 2048 - 512 = 1536): 0 usable rows in ring!
    p2 = p_shared + [99] * 256
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("t2", p2, num_computed=512)], num_scheduled={"t2": 256}))
    prop._slot_for("t2")
    assert prop.ring_cache_stats["hbm_hits"] == 0
    assert prop.ring_cache_stats["host_hits"] == 0


def test_async_drain_fn_invoked_before_eager_ring_ops(monkeypatch):
    """Regression: under async scheduling, eager truncate/snapshot/restore must drain
    any in-flight drafter step first, and steady-state already-assigned slots must not drain."""
    prop = _make_proposer(monkeypatch, max_num_seqs=2, window=512, prefix_cache=1, host_slots=2)
    drains = []
    prop.set_async_drain_fn(lambda: drains.append(1))

    pA = [5] * 512
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("A", pA)], num_scheduled={"A": 512}))
    prop._slot_for("A")
    # Steady-state lookup for already-assigned request must NOT drain
    before = len(drains)
    prop._slot_for("A")
    assert len(drains) == before

    # Finish A -> Turn 2 hits HBM -> must drain before truncate_slot
    prop.release_for_step(_sched_out(finished=["A"]))
    prop.note_step_requests(_sched_out(new_reqs=[_new_req("A2", pA + [6] * 64)], num_scheduled={"A2": 576}))
    prop._slot_for("A2")
    assert len(drains) == before + 1


def test_group_ring_host_restore_failure_keeps_spmd_free_slots_identical_across_ranks(monkeypatch):
    """Regression (PR #59): under GROUP_RING=1, restore_slot_from_host() can return False on
    the 1 owning rank while returning True on the 7 non-owning ranks. _req_ring_start_pos must
    stay identical across all ranks so release_requests() never diverges _free_slots order."""
    p_owner = _make_proposer(monkeypatch, max_num_seqs=2, window=512, prefix_cache=1, host_slots=4)
    p_other = _make_proposer(monkeypatch, max_num_seqs=2, window=512, prefix_cache=1, host_slots=4)

    pA = [17] * 512
    for prop in (p_owner, p_other):
        prop.note_step_requests(_sched_out(new_reqs=[_new_req("A", pA)], num_scheduled={"A": 512}))
        prop._slot_for("A")
        prop.release_for_step(_sched_out(finished=["A"]))
        # Evict A to Host RAM with B and C, then free B
        prop.note_step_requests(
            _sched_out(
                new_reqs=[_new_req("B", [22] * 512), _new_req("C", [33] * 512)],
                num_scheduled={"B": 512, "C": 512},
            )
        )
        prop._slot_for("B")
        prop._slot_for("C")
        prop.release_for_step(_sched_out(finished=["B"]))

    # Simulate owning rank refusing in-place restore (calls free_slot + returns False)
    # while non-owning rank returns True (local is None).
    orig_free = p_owner.model.model.free_slot
    monkeypatch.setattr(
        p_owner.model.model,
        "restore_slot_from_host",
        lambda slot, snap, keep_before: (orig_free(slot), False)[1],
    )
    monkeypatch.setattr(
        p_other.model.model,
        "restore_slot_from_host",
        lambda slot, snap, keep_before: True,
    )

    # Full prefix hit (init_comp == len(pA) == 512): previously owning rank set
    # _req_ring_start_pos = 512 -> usable_hashes = [] -> _free_slots.insert(0, slot),
    # whereas non-owning ranks kept eff_start = 0 -> _free_slots.append(slot).
    for prop in (p_owner, p_other):
        prop.note_step_requests(
            _sched_out(new_reqs=[_new_req("A2", pA, num_computed=512)], num_scheduled={"A2": 0})
        )
        prop._slot_for("A2")
        prop.release_for_step(_sched_out(finished=["A2"]))

    assert p_owner._free_slots == p_other._free_slots
    assert p_owner._idle_slot_hashes == p_other._idle_slot_hashes
    assert p_owner._idle_slot_coverage == p_other._idle_slot_coverage
    assert p_owner._idle_hash_to_slot == p_other._idle_hash_to_slot
    assert p_owner.ring_cache_stats["misses"] == 4
    assert p_other.ring_cache_stats["host_hits"] == 1


def test_early_aborted_and_preempted_prefill_requests_do_not_leak_metadata(monkeypatch):
    """Regression (PR #59): requests admitted in note_step_requests() that finish/abort or
    are preempted before ever calling _slot_for() must still have their prefix-cache metadata
    freed in release_for_step()."""
    prop = _make_proposer(monkeypatch, max_num_seqs=2, window=512, prefix_cache=1)
    p_abort = [41] * 512
    p_preempt = [42] * 512
    p_live = [43] * 512

    prop.note_step_requests(
        _sched_out(
            new_reqs=[
                _new_req("abort_early", p_abort),
                _new_req("preempt_early", p_preempt),
                _new_req("live", p_live),
            ],
            num_scheduled={"abort_early": 256, "preempt_early": 256, "live": 512},
        )
    )
    # Only "live" reaches propose()/_slot_for(); the other two never enter _slot_of.
    live_slot = prop._slot_for("live")
    assert "abort_early" not in prop._slot_of
    assert "preempt_early" not in prop._slot_of
    assert "abort_early" in prop._req_prefix_hashes
    assert "preempt_early" in prop._req_prefix_hashes

    prop.release_for_step(_sched_out(finished=["abort_early"], preempted=["preempt_early"]))

    for leaked_id in ("abort_early", "preempt_early"):
        assert leaked_id not in prop._req_prefix_hashes
        assert leaked_id not in prop._req_prompt_len
        assert leaked_id not in prop._req_num_computed
        assert leaked_id not in prop._req_initial_computed
        assert leaked_id not in prop._req_ring_start_pos
    # Live request and its slot are completely unaffected.
    assert prop._slot_of == {"live": live_slot}
    assert "live" in prop._req_prefix_hashes
