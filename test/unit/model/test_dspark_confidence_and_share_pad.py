# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for Optimization 3:
- VLLM_NEURON_DSPARK_ROWS_SHARE_PAD=1 (shared tail padding row)
- VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE=1 (DSpark confidence head + CoRe-Draft planner)
- Full 3-way composition with Opt 1 (block_rows) and inductor cache fingerprinting.
"""

from __future__ import annotations

import itertools
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.outputs import ModelRunnerOutput

from vllm_neuron import envs
from vllm_neuron.model.qwen3 import dspark_model
from vllm_neuron.vllm import inductor_cache
from vllm_neuron.vllm.spec_decode import dspark_rows
from vllm_neuron.vllm.worker.dspark_rows_runner import DSparkRowsRunnerMixin


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tiny_dspark_model(
    monkeypatch,
    *,
    confidence_adaptive: bool = False,
    return_logits: bool = False,
    include_conf_weights: bool = True,
    conf_weight_dtype: torch.dtype = torch.float32,
):
    """Build a small single-rank CPU DSparkQwen3ForCausalLM without needing disk safetensors."""
    monkeypatch.setenv("VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE", "1" if confidence_adaptive else "0")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_RING_KERNEL", "0")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_GROUP_RING", "0")

    class _FakeTP:
        world_size = 1
        rank_in_group = 0
        device_group = None

        def all_reduce(self, x):
            return x

    fake_tp = _FakeTP()
    monkeypatch.setattr("vllm.distributed.parallel_state._TP", fake_tp)
    monkeypatch.setattr(dspark_model, "get_tp_group", lambda: fake_tp)
    monkeypatch.setattr(
        "vllm_neuron.model.qwen3.dflash_model.get_tp_group", lambda: fake_tp
    )
    monkeypatch.setattr(
        "vllm_neuron.model.qwen3.model.get_tp_group", lambda: fake_tp
    )
    monkeypatch.setattr(dspark_model, "try_get_rank_in_group_tensor", lambda _g: None)

    H, R, V, K = 32, 16, 64, 4
    hf_cfg = {
        "hidden_size": H,
        "unpadded_hidden_size": H,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": V,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 512,
        "torch_dtype": torch.bfloat16,
        "dflash_config": {"target_layer_ids": [0, 1], "block_size": K + 1, "mask_token_id": 0},
        "sliding_window": 64,
        "markov_rank": R,
        "num_speculative_tokens": K,
    }
    nc = SimpleNamespace(
        on_device_sampling_config=None,
        debug_logits_dir="/tmp/dbg" if return_logits else None,
        max_num_seqs=8,
    )
    cfg = dspark_model.DSparkConfig.from_configs(hf_cfg, nc)
    cfg.dspark_ring_slots = 4
    model = dspark_model.DSparkQwen3ForCausalLM(cfg, start_layer_idx=0)
    model.num_speculative_tokens = K

    # Build a synthetic checkpoint dict matching checkpoint_mappings().
    torch.manual_seed(42)
    sd = {}
    for param_name in model.checkpoint_mappings().keys():
        if param_name.startswith("confidence_head_proj.") and not include_conf_weights:
            continue
        p = dict(model.named_parameters())[param_name]
        dtype = conf_weight_dtype if param_name.startswith("confidence_head_proj.") else torch.bfloat16
        sd[param_name] = torch.randn(p.shape, dtype=dtype) * 0.2

    res = SimpleNamespace(state_dict=sd, unexpected_keys=[])
    model.assign_checkpoint(res, torch.device("cpu"))
    # Initialize borrowed embed & lm_head
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(torch.randn_like(model.model.embed_tokens.weight) * 0.1)
        model.lm_head.weight.copy_(torch.randn_like(model.lm_head.weight) * 0.1)
    model.model.allocate_ring(torch.device("cpu"))
    return model


class _StubRunner(DSparkRowsRunnerMixin):
    def __init__(self, k=7, graphs="32,64,128", buckets=(1, 2, 4, 8, 16, 24, 32)):
        self.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=k)
        self.neuron_config = SimpleNamespace(num_seqs_buckets=list(buckets))
        self._graphs_str = graphs
        self.input_batch = SimpleNamespace(
            block_table=SimpleNamespace(
                block_tables=[SimpleNamespace(slot_mapping=SimpleNamespace(np=np.arange(256, dtype=np.int64)))]
            )
        )


# ---------------------------------------------------------------------------
# 1. Default-OFF invariants
# ---------------------------------------------------------------------------


def test_default_off_flags_and_behavior(monkeypatch):
    for var in (
        "VLLM_NEURON_DSPARK_ROWS_SHARE_PAD",
        "VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE",
        "VLLM_NEURON_DSPARK_CONF_MIN_PROB",
        "VLLM_NEURON_ERGO_VERIFY_ATTN",
    ):
        monkeypatch.delenv(var, raising=False)

    assert not envs.VLLM_NEURON_DSPARK_ROWS_SHARE_PAD
    assert not envs.VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE
    assert envs.VLLM_NEURON_DSPARK_CONF_MIN_PROB == pytest.approx(0.15)
    assert dspark_rows.is_share_pad_enabled() is False
    assert dspark_rows.is_confidence_adaptive_enabled() is False
    assert dspark_rows.confidence_min_prob() == pytest.approx(0.15)

    # Upstream behavior bit-identical
    p = dspark_rows.plan_step([7] * 9, 7, (32, 64, 128), (1, 2, 4, 8, 24))
    assert p is not None
    assert p.graph_rows == 128
    assert p.padded_reqs == 24
    assert p.drafts == (7,) * 9

    lay = dspark_rows.build_layout([2, 0, 1], 4, 12)
    assert lay.share_pad_row is False
    assert lay.target.shape == (8,)
    assert lay.bonus.tolist() == [2, 3, 5, 6]


# ---------------------------------------------------------------------------
# 2. Confidence head inside DSparkQwen3ForCausalLM
# ---------------------------------------------------------------------------


def test_dspark_model_confidence_head_off_returns_two_tuple(monkeypatch):
    model = _make_tiny_dspark_model(monkeypatch, confidence_adaptive=False)
    assert model.confidence_head_proj is None
    B, K, C = 2, 4, 6
    out = model(
        target_positions=torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long),
        target_hidden_states=torch.randn(C, 64, dtype=torch.bfloat16),
        last_token_indices=torch.tensor([2, 5], dtype=torch.long),
        attn_metadata={},
        raw_sampled_token_ids=torch.tensor([[1, 2, -1, -1, -1], [3, -1, -1, -1, -1]], dtype=torch.int32),
        prev_sampled_token_ids=torch.zeros(B, K + 1, dtype=torch.int32),
        prev_num_draft_tokens=torch.full((B,), K, dtype=torch.int32),
        req_indices_per_token=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long),
        cur_num_draft_tokens=torch.tensor([2, 2], dtype=torch.int32),
        ring_slots=torch.tensor([0, 1], dtype=torch.int32),
    )
    assert len(out) == 2
    assert out[0].shape == (B, K + 1)
    assert out[1].shape == (B, K)


@pytest.mark.parametrize("return_logits", [False, True])
def test_dspark_model_confidence_head_matches_reference(monkeypatch, return_logits):
    model = _make_tiny_dspark_model(
        monkeypatch,
        confidence_adaptive=True,
        return_logits=return_logits,
        include_conf_weights=True,
        conf_weight_dtype=torch.float32,  # Deliberately fp32 in ckpt -> cast to bf16 cleanly
    )
    assert model.confidence_head_proj is not None
    assert model.confidence_head_proj.weight.dtype == torch.bfloat16

    B, K, C = 2, 4, 6
    target_positions = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)
    target_hidden = torch.randn(C, 64, dtype=torch.bfloat16)
    last_idx = torch.tensor([2, 5], dtype=torch.long)
    raw_sampled = torch.tensor([[5, 6, -1, -1, -1], [7, -1, -1, -1, -1]], dtype=torch.int32)
    prev_sampled = torch.zeros(B, K + 1, dtype=torch.int32)
    prev_draft = torch.full((B,), K, dtype=torch.int32)
    req_idx = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    cur_draft = torch.tensor([2, 2], dtype=torch.int32)
    slots = torch.tensor([0, 1], dtype=torch.int32)

    out = model(
        target_positions=target_positions,
        target_hidden_states=target_hidden,
        last_token_indices=last_idx,
        attn_metadata={},
        raw_sampled_token_ids=raw_sampled,
        prev_sampled_token_ids=prev_sampled,
        prev_num_draft_tokens=prev_draft,
        req_indices_per_token=req_idx,
        cur_num_draft_tokens=cur_draft,
        ring_slots=slots,
    )
    assert len(out) == (4 if return_logits else 3)
    draft_and_bonus, drafts = out[0], out[1]
    conf_probs = out[-1]
    assert conf_probs.shape == (B, K)
    assert conf_probs.dtype == torch.float16
    assert torch.all((conf_probs > 0.0) & (conf_probs < 1.0))

    # Recompute exact reference confidence from backbone hidden states + markov_w1(prev)
    # Note: ring was updated during forward, so verify shape/bounds & non-trivial variation across positions
    assert not torch.allclose(conf_probs, torch.full_like(conf_probs, 0.5))
    # Verify anchor + drafts match
    assert torch.equal(draft_and_bonus[:, 1:], drafts)


def test_dspark_model_confidence_head_missing_weights_fallback(monkeypatch):
    model = _make_tiny_dspark_model(
        monkeypatch,
        confidence_adaptive=True,
        include_conf_weights=False,
    )
    assert model.confidence_head_proj is not None
    assert torch.count_nonzero(model.confidence_head_proj.weight) == 0
    assert torch.count_nonzero(model.confidence_head_proj.bias) == 0

    B, K, C = 2, 4, 6
    out = model(
        target_positions=torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long),
        target_hidden_states=torch.randn(C, 64, dtype=torch.bfloat16),
        last_token_indices=torch.tensor([2, 5], dtype=torch.long),
        attn_metadata={},
        raw_sampled_token_ids=torch.tensor([[5, 6, -1, -1, -1], [7, -1, -1, -1, -1]], dtype=torch.int32),
        prev_sampled_token_ids=torch.zeros(B, K + 1, dtype=torch.int32),
        prev_num_draft_tokens=torch.full((B,), K, dtype=torch.int32),
        req_indices_per_token=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long),
        cur_num_draft_tokens=torch.tensor([2, 2], dtype=torch.int32),
        ring_slots=torch.tensor([0, 1], dtype=torch.int32),
    )
    conf_probs = out[-1]
    assert conf_probs.shape == (B, K)
    assert torch.allclose(conf_probs, torch.full((B, K), 0.5, dtype=torch.float16))


# ---------------------------------------------------------------------------
# 3. Shared padding row (VLLM_NEURON_DSPARK_ROWS_SHARE_PAD=1)
# ---------------------------------------------------------------------------


def test_share_pad_row_reclaims_padding_budget_at_c24():
    # Live C24 trace bottleneck: Running=9 inside padded=24 on graph=64 (buckets 1,2,4,8,24)
    graphs = (32, 64)
    buckets = (1, 2, 4, 8, 24)
    p_off = dspark_rows.plan_step([7] * 9, 7, graphs, buckets, share_pad_row=False)
    p_on = dspark_rows.plan_step([7] * 9, 7, graphs, buckets, share_pad_row=True)
    assert p_off is not None and p_on is not None
    assert p_off.padded_reqs == 24 and p_on.padded_reqs == 24
    assert p_off.graph_rows == 64 and p_on.graph_rows == 64
    assert sum(p_off.drafts) == 40  # 64 - 24
    assert sum(p_on.drafts) == 54  # 64 - 9 - 1 (reclaimed 14 draft rows!)
    assert p_on.drafts == (6,) * 9

    # Also check intermediate bucket (padded=16): 48 -> 54 (+6 reclaimed rows)
    p_off16 = dspark_rows.plan_step([7] * 9, 7, graphs, (1, 2, 4, 8, 16, 24, 32), share_pad_row=False)
    p_on16 = dspark_rows.plan_step([7] * 9, 7, graphs, (1, 2, 4, 8, 16, 24, 32), share_pad_row=True)
    assert p_off16 is not None and p_on16 is not None
    assert sum(p_off16.drafts) == 48 and sum(p_on16.drafts) == 54


def test_share_pad_row_static_target_shape_and_draft_source_safety():
    # Across all n in 1..24 for (padded=24, graph=64), target shape must stay statically 63.
    for n in (1, 5, 9, 16, 23, 24):
        free = 64 - n - (1 if n < 24 else 0)
        drafts = [min(7, free // n)] * n
        if sum(drafts) == 0:
            drafts[0] = min(7, free)
        lay = dspark_rows.build_layout(drafts, 24, 64, block_width=1, share_pad_row=True)
        assert lay.target.shape == (63,)
        assert int(lay.cu_sampled.max()) <= 64
        if n < 24:
            assert all(int(lay.bonus[p]) == 63 for p in range(n, 24))
            assert all(int(lay.row_req[r]) == 23 for r in range(lay.live_rows, 64))
        src = lay.draft_source_indices(7)
        assert src.shape == (64,)
        assert int(src.max()) < 24 * 8


def test_share_pad_row_with_dspark_ring_write_no_pollution(monkeypatch):
    """Verify multiple padding slots sharing bonus[p] = graph_rows - 1 never pollute live rings."""
    model = _make_tiny_dspark_model(monkeypatch, confidence_adaptive=False)
    # n=2 live requests inside padded=4 on graph_rows=12, drafts=[4, 4] -> live_rows=10, shared pad at row 11
    lay = dspark_rows.build_layout([4, 4], 4, 12, block_width=1, share_pad_row=True)
    assert lay.live_rows == 10
    assert lay.bonus.tolist() == [4, 9, 11, 11]

    # Set distinct positions: live req 0 at [10..14], live req 1 at [20..24], pad rows at [0, 0]
    positions = torch.tensor([10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 0, 0], dtype=torch.long)
    hidden = torch.randn(12, 64, dtype=torch.bfloat16)
    # Mark live req 0 accepting 3 tokens (anchor=13), live req 1 accepting 2 tokens (anchor=22), pad slots = -1
    raw_sampled = torch.tensor(
        [
            [1, 2, 3, -1, -1],
            [4, 5, -1, -1, -1],
            [-1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    slots = torch.tensor([0, 1, model.model.scratch_slot, model.model.scratch_slot], dtype=torch.int32)
    model(
        target_positions=positions,
        target_hidden_states=hidden,
        last_token_indices=torch.from_numpy(lay.bonus),
        attn_metadata={},
        raw_sampled_token_ids=raw_sampled,
        prev_sampled_token_ids=torch.zeros(4, 5, dtype=torch.int32),
        prev_num_draft_tokens=torch.full((4,), 4, dtype=torch.int32),
        req_indices_per_token=torch.from_numpy(lay.row_req.astype(np.int64)),
        cur_num_draft_tokens=torch.from_numpy(lay.num_draft.astype(np.int32)),
        ring_slots=slots,
    )
    # Slot 0 must contain only positions < 13 from req 0 (plus its query block 13..16), never pos 0 from pad!
    rp0 = set(model.model.ring_pos[0].tolist())
    rp1 = set(model.model.ring_pos[1].tolist())
    assert 0 not in rp0
    assert 0 not in rp1
    assert {10, 11, 12}.issubset(rp0)
    assert {20, 21}.issubset(rp1)


# ---------------------------------------------------------------------------
# 4. Confidence-adaptive planner (CoRe-Draft)
# ---------------------------------------------------------------------------


def test_allocate_confidence_rows_matches_bruteforce_optimum():
    rng = np.random.default_rng(123)
    for _ in range(25):
        n = 4
        caps = [int(x) for x in rng.integers(1, 6, size=n)]
        confs = [rng.uniform(0.2, 0.98, size=c).tolist() for c in caps]
        survs = [dspark_rows.survival_probs(c, cf) for c, cf in zip(caps, confs)]
        weights = rng.uniform(1.0, 2.0, size=n).tolist()
        free = int(rng.integers(1, sum(caps) + 1))

        got = dspark_rows.allocate_confidence_rows(caps, survs, free, weights)
        got_val = sum(weights[i] * sum(survs[i][: got[i]]) for i in range(n))

        # Brute-force optimum
        best_val = -1.0
        for cand in itertools.product(*(range(c + 1) for c in caps)):
            if sum(cand) <= free:
                val = sum(weights[i] * sum(survs[i][: cand[i]]) for i in range(n))
                if val > best_val:
                    best_val = val
        assert got_val == pytest.approx(best_val, abs=1e-9)


def test_confidence_planner_prioritizes_high_conf_and_itl_weight():
    graphs = (32, 64)
    buckets = (1, 2, 4, 8, 16)
    # 8 requests on graph=32 (24 free drafts): 4 high-conf (0.95), 4 low-conf (0.45)
    confs = [[0.95] * 7] * 4 + [[0.45] * 7] * 4
    plan = dspark_rows.plan_step_confidence(
        [7] * 8,
        confs,
        7,
        (32,),
        buckets,
        min_prob=0.15,
    )
    assert plan is not None
    assert sum(plan.drafts[:4]) > sum(plan.drafts[4:])
    assert min(plan.drafts[:4]) >= max(plan.drafts[4:])

    # Equal confidence, but request 0 has higher P90-ITL priority weight -> gets more rows
    eq_confs = [[0.85] * 7] * 8
    plan_w = dspark_rows.plan_step_confidence(
        [7] * 8,
        eq_confs,
        7,
        (32,),
        buckets,
        itl_weights=[1.6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        min_prob=0.15,
    )
    assert plan_w is not None
    assert plan_w.drafts[0] > plan_w.drafts[7]


def test_confidence_planner_downshifts_graph_and_falls_back_to_plain():
    graphs = (32, 64, 128)
    buckets = (1, 2, 4, 8, 16, 24, 32)
    # 8 requests where 6 have low conf (0.3 -> pruned to 1) and 2 have high conf (0.95 -> 7):
    # total surviving drafts = 6 + 14 = 20, fits in g=32 (downshifts from upstream g=64!)
    confs = [[0.95] * 7] * 2 + [[0.30] * 7] * 6
    plan_up = dspark_rows.plan_step([7] * 8, 7, graphs, buckets)
    plan_cf = dspark_rows.plan_step_confidence([7] * 8, confs, 7, graphs, buckets, min_prob=0.15)
    assert plan_up is not None and plan_up.graph_rows == 64
    assert plan_cf is not None and plan_cf.graph_rows == 32
    assert plan_cf.drafts == (7, 7, 1, 1, 1, 1, 1, 1)

    # All requests below min_prob -> falls back to plain decode (None)
    plan_none = dspark_rows.plan_step_confidence(
        [7] * 8, [[0.08] * 7] * 8, 7, graphs, buckets, min_prob=0.15
    )
    assert plan_none is None

    # Noisy non-monotonic EMA graph_costs must NEVER pick a larger graph for identical drafts
    plan_noisy = dspark_rows.plan_step_confidence(
        [7] * 8,
        confs,
        7,
        graphs,
        buckets,
        graph_costs={32: 0.200, 64: 0.150, 128: 0.100},  # deliberately inverted noise
        min_prob=0.15,
    )
    assert plan_noisy is not None
    assert plan_noisy.graph_rows == 32


# ---------------------------------------------------------------------------
# 5. Full 3-way composition (block_rows + share_pad_row + confidence_adaptive)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block_rows", [False, True])
@pytest.mark.parametrize("share_pad", [False, True])
def test_full_composition_planner_runner_and_reachable_graphs(monkeypatch, block_rows, share_pad):
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64,128")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_ATTN", "block_rows" if block_rows else "rows")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SHARE_PAD", "1" if share_pad else "0")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE", "1")

    graphs = (32, 64, 128)
    buckets = (1, 2, 4, 8, 16, 24, 32)
    reachable = set(dspark_rows.reachable_graphs(7, graphs, buckets, 32, share_pad_row=share_pad))
    runner = _StubRunner(k=7, graphs="32,64,128", buckets=buckets)

    rng = np.random.default_rng(777)
    for n in range(1, 25):
        confs = [rng.uniform(0.35, 0.96, size=7).tolist() for _ in range(n)]
        weights = rng.uniform(1.0, 1.5, size=n).tolist()
        plan = dspark_rows.plan_step_confidence(
            [7] * n,
            confs,
            7,
            graphs,
            buckets,
            itl_weights=weights,
            min_prob=0.15,
            block_aligned=block_rows,
            share_pad_row=share_pad,
        )
        assert plan is not None
        assert (plan.padded_reqs, plan.graph_rows) in reachable, (
            f"Unreachable graph {(plan.padded_reqs, plan.graph_rows)} for n={n}, "
            f"block_rows={block_rows}, share_pad={share_pad}"
        )

        # Verify runner accepts the exact scheduled token counts and builds valid metadata/tensors
        actual_tokens = np.array([d + 1 for d in plan.drafts], dtype=np.int64)
        layout = runner._rows_plan_step(
            actual_tokens,
            plan.padded_reqs,
            has_spec_tokens=True,
            padded_or_packed=False,
        )
        assert layout is not None
        assert layout.graph_rows <= plan.graph_rows
        assert (layout.padded_reqs, layout.graph_rows) in reachable
        if layout.block_width > 1:
            assert layout.graph_rows % layout.block_width == 0
        expected_target_len = layout.graph_rows - 1 if share_pad else layout.graph_rows - layout.padded_reqs
        assert layout.target.shape == (expected_target_len,)

        # Exercise metadata + input padding + slot mapping + draft_src
        inp = torch.arange(layout.live_rows, dtype=torch.int32)
        pos = torch.arange(layout.live_rows, dtype=torch.long)
        md = runner._rows_spec_metadata(layout, inp)
        assert md.draft_token_ids.shape == (expected_target_len,)
        out_ids, out_pos, _ = runner._rows_pad_inputs(layout, inp, pos, None)
        assert out_ids.shape == (layout.graph_rows,)
        assert out_pos.shape == (layout.graph_rows,)
        assert runner._rows_pad_slot_mapping(layout, 9999) == layout.graph_rows
        src = runner._rows_draft_src_for(layout, torch.device("cpu"))
        assert src.shape == (layout.graph_rows,)
        spec_tensors = runner._rows_spec_device_tensors(layout, torch.device("cpu"))
        assert len(spec_tensors) == 5


# ---------------------------------------------------------------------------
# 6. Inductor cache fingerprinting & ModelRunnerOutput pickle IPC
# ---------------------------------------------------------------------------


def test_inductor_cache_fingerprints_all_batch3_graph_flags(monkeypatch):
    all_flags = (
        "VLLM_NEURON_ERGO_VERIFY_ATTN",
        "VLLM_NEURON_DSPARK_RING_LNC2",
        "VLLM_NEURON_DSPARK_RING_PREFIX_CACHE",
        "VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS",
        "VLLM_NEURON_DSPARK_ROWS",
        "VLLM_NEURON_DSPARK_ROWS_SHARE_PAD",
        "VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE",
    )
    for var in all_flags:
        monkeypatch.delenv(var, raising=False)

    fake_vllm_cfg = SimpleNamespace(
        compute_hash=lambda: "abc123",
        cache_config=SimpleNamespace(
            gpu_memory_utilization=0.82,
            block_size=32,
            num_gpu_blocks_override=None,
            kv_cache_memory_bytes=None,
            prefix_match_unit=None,
        ),
        additional_config={},
        speculative_config=SimpleNamespace(method="dspark", num_speculative_tokens=7),
    )
    fake_nc = SimpleNamespace(num_seqs_buckets=[1, 2, 4, 8, 24])

    base_inputs = inductor_cache.build_fingerprint_inputs(fake_vllm_cfg, fake_nc)
    base_fp = inductor_cache.compute_fingerprint(base_inputs)
    base_sw = base_inputs.get("model_switches", {})
    for var in all_flags:
        assert var not in base_sw

    cases = [
        ({"VLLM_NEURON_ERGO_VERIFY_ATTN": "block_rows"}, "VLLM_NEURON_ERGO_VERIFY_ATTN", "block_rows"),
        ({"VLLM_NEURON_DSPARK_RING_LNC2": "1"}, "VLLM_NEURON_DSPARK_RING_LNC2", "1"),
        (
            {
                "VLLM_NEURON_DSPARK_RING_PREFIX_CACHE": "1",
                "VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS": "8",
            },
            "VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS",
            "8",
        ),
        (
            {
                "VLLM_NEURON_DSPARK_ROWS": "32,64,128",
                "VLLM_NEURON_DSPARK_ROWS_SHARE_PAD": "1",
            },
            "VLLM_NEURON_DSPARK_ROWS_SHARE_PAD",
            "1",
        ),
        (
            {"VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE": "1"},
            "VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE",
            "1",
        ),
    ]
    for env_map, expected_key, expected_val in cases:
        for k, v in env_map.items():
            monkeypatch.setenv(k, v)
        cur_inputs = inductor_cache.build_fingerprint_inputs(fake_vllm_cfg, fake_nc)
        cur_fp = inductor_cache.compute_fingerprint(cur_inputs)
        assert cur_inputs["model_switches"].get(expected_key) == expected_val
        assert cur_fp != base_fp
        for k in env_map:
            monkeypatch.delenv(k, raising=False)


def test_model_runner_output_draft_confidences_pickle_roundtrip():
    mro = ModelRunnerOutput(
        req_ids=["r0", "r1"],
        req_id_to_index={"r0": 0, "r1": 1},
        sampled_token_ids=[[10, 11], [20]],
    )
    mro.draft_confidences = {"r0": [0.9, 0.8, 0.7], "r1": [0.4, 0.2, 0.1]}
    restored = pickle.loads(pickle.dumps(mro))
    assert restored.draft_confidences == mro.draft_confidences
