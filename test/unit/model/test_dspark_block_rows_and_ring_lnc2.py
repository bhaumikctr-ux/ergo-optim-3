# SPDX-License-Identifier: Apache-2.0
"""Rigorous unit & multi-rank tests for Opt 1:
- VLLM_NEURON_ERGO_VERIFY_ATTN=block_rows (grouped S-token block verify for DSPARK_ROWS)
- VLLM_NEURON_DSPARK_RING_LNC2=1 (LNC=2 even/odd tile-split ring attention + SBUF sendrecv merge)
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

# Make Ergo package and unit-test helpers importable alongside vllm_neuron tests.
_ERGO_ROOT = Path(__file__).resolve().parents[3] / "contrib" / "models" / "ergo"
_ERGO_UNIT = str(_ERGO_ROOT / "test" / "unit")
if _ERGO_UNIT not in sys.path:
    sys.path.insert(0, _ERGO_UNIT)
if "ergo_neuron" not in sys.modules:
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "ergo_neuron",
        str(_ERGO_ROOT / "src" / "__init__.py"),
        submodule_search_locations=[str(_ERGO_ROOT / "src")],
    )
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["ergo_neuron"] = _mod
    _spec.loader.exec_module(_mod)

from vllm_neuron.vllm.spec_decode import dspark_rows


# ---------------------------------------------------------------------------
# 1. Pure dspark_rows block_verify_width / plan_step / build_layout invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "padded,graph,expected",
    [
        (1, 32, 8),
        (2, 32, 8),
        (4, 32, 8),
        (8, 32, 4),
        (8, 64, 8),
        (16, 64, 4),
        (24, 64, 2),
        (24, 128, 4),
        (32, 64, 2),
        (32, 128, 4),
        (16, 128, 8),
        (32, 32, 1),  # 32 // 2 < 32 -> fallback to rows
        (10, 15, 1),  # odd graph -> fallback to rows
    ],
)
def test_block_verify_width_production_shapes(padded, graph, expected):
    assert dspark_rows.block_verify_width(padded, graph) == expected


def test_default_flag_off_preserves_stock_plan_and_layout(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_ERGO_VERIFY_ATTN", raising=False)
    assert not dspark_rows.is_block_rows_enabled()
    p_def = dspark_rows.plan_step([7] * 10, 7, (32, 64), (8, 24))
    p_exp = dspark_rows.plan_step([7] * 10, 7, (32, 64), (8, 24), block_aligned=False)
    assert p_def == p_exp
    assert p_def.block_width == 1
    lay = dspark_rows.build_layout(p_def.drafts, p_def.padded_reqs, p_def.graph_rows)
    assert lay.block_width == 1
    assert lay.is_contiguous


@pytest.mark.parametrize(
    "avail,k,graphs,buckets",
    [
        ([7] * 8, 7, (32, 64), (8, 24)),          # C8 -> 8 x 8 = 64, S=8
        ([7] * 16, 7, (32, 64), (8, 16, 24)),     # C16 -> 16 x 4 = 64, S=4
        ([7] * 24, 7, (32, 64, 128), (8, 24)),    # C24 -> 32 x 4 = 128, S=4 (8 reqs get 7, 16 get 3)
        ([7] * 10, 7, (32, 64), (8, 24)),         # C24 mid -> S=2, padded=24
        ([2, 0, 7, 1], 7, (32, 64), (4, 8)),      # ragged heterogeneous drafts with gaps
        ([0, 0, 5, 0], 7, (32, 64), (4, 8)),      # mostly plain + 1 spec req
        ([1] * 24, 7, (32, 64), (8, 24)),         # low avail
    ],
)
def test_block_aligned_plan_and_layout_invariants(avail, k, graphs, buckets):
    plan = dspark_rows.plan_step(avail, k, graphs, buckets, block_aligned=True)
    assert plan is not None
    S = plan.block_width
    assert S in (1, 2, 4, 8)
    assert plan.graph_rows % S == 0
    lay = dspark_rows.build_layout(plan.drafts, plan.padded_reqs, plan.graph_rows, block_width=S)

    # Every S-row block must belong to a single request slot!
    if S > 1:
        reshaped = lay.row_req.reshape(-1, S)
        for b_idx in range(reshaped.shape[0]):
            assert np.all(reshaped[b_idx] == reshaped[b_idx, 0]), (
                f"Block {b_idx} mixes request slots: {reshaped[b_idx]}"
            )

    # Live rows, bonus indices, target indices, and draft_source_indices consistency.
    n = len(plan.drafts)
    total_drafts = sum(plan.drafts)
    assert lay.live_rows == n + total_drafts
    assert lay.target.shape[0] == plan.graph_rows - plan.padded_reqs
    assert lay.bonus.shape[0] == plan.padded_reqs

    # Check every live request's bonus and target rows lie in valid monotonically increasing positions.
    t_cursor = 0
    for i, d in enumerate(plan.drafts):
        b_row = int(lay.bonus[i])
        assert 0 <= b_row < plan.graph_rows
        assert lay.row_req[b_row] == i
        if d > 0:
            t_rows = lay.target[t_cursor : t_cursor + d]
            assert np.all(lay.row_req[t_rows] == i)
            assert np.all(t_rows + 1 <= b_row)
            assert int(t_rows[-1]) + 1 == b_row
            t_cursor += d

    # draft_source_indices maps live rows cleanly to [padded_reqs, 1 + k] and zeros gap/pad rows.
    src = lay.draft_source_indices(k)
    assert src.shape == (plan.graph_rows,)
    live_set = set(lay.live_row_indices.tolist()) if lay.live_row_indices is not None else set(range(lay.live_rows))
    for r in range(plan.graph_rows):
        if r not in live_set:
            if lay.is_contiguous and r < lay.padded_reqs + total_drafts:
                continue  # padding slot anchor in contiguous mode
            assert src[r] == 0


def test_runner_pad_scatter_for_gapped_block_layout():
    """Verify _rows_pad_slot_mapping, _rows_pad_inputs, _rows_spec_metadata, and _rows_valid_mask_tensor
    with a gapped S=4 block_rows layout."""
    from vllm_neuron.vllm.worker.dspark_rows_runner import DSparkRowsRunnerMixin

    class _DummyTable:
        def __init__(self, init):
            self.slot_mapping = SimpleNamespace(np=np.array(init, dtype=np.int32))

    class _DummyRunner(DSparkRowsRunnerMixin):
        def __init__(self, slots):
            self.input_batch = SimpleNamespace(
                block_table=SimpleNamespace(block_tables=[_DummyTable(slots)])
            )
            self.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=7)

    # 3 live reqs with drafts=[2, 0, 5] -> cnts=[3, 1, 6] on S=4, padded=4, graph=32
    # Req 0: rows 0,1,2 (gap 3)
    # Req 1: row 4 (gaps 5,6,7)
    # Req 2: rows 8,9,10,11,12,13 (gaps 14,15)
    # Pad slot 3: row 16..31
    lay = dspark_rows.build_layout([2, 0, 5], padded_reqs=4, graph_rows=32, block_width=4)
    assert not lay.is_contiguous
    assert lay.live_row_indices.tolist() == [0, 1, 2, 4, 8, 9, 10, 11, 12, 13]

    slots_in = np.full(32, -99, dtype=np.int32)
    slots_in[:10] = np.arange(100, 110, dtype=np.int32)
    runner = _DummyRunner(slots_in)
    assert runner._rows_pad_slot_mapping(lay, null_block_id=0) == 32
    out_slots = runner.input_batch.block_table.block_tables[0].slot_mapping.np
    assert out_slots[lay.live_row_indices].tolist() == list(range(100, 110))
    for gap_r in [3, 5, 6, 7, 14, 15, 16, 31]:
        assert out_slots[gap_r] == 0

    in_ids = torch.arange(1000, 1010, dtype=torch.int32)
    in_pos = torch.tensor([10, 11, 12, 50, 200, 201, 202, 203, 204, 205], dtype=torch.int32)
    md = runner._rows_spec_metadata(lay, in_ids)
    # Draft ids of req 0: [1001, 1002]; req 1: []; req 2: [1005..1009]
    assert md.draft_token_ids[:7].tolist() == [1001, 1002, 1005, 1006, 1007, 1008, 1009]

    pad_ids, pad_pos, _ = runner._rows_pad_inputs(lay, in_ids, in_pos, None)
    assert pad_ids[lay.live_row_indices].tolist() == list(range(1000, 1010))
    # Gap rows get strictly monotonic positions past their request's last live token.
    assert int(pad_pos[3]) == 13
    assert pad_pos[5:8].tolist() == [51, 52, 53]
    assert pad_pos[14:16].tolist() == [206, 207]

    vmask = runner._rows_valid_mask_tensor(lay, torch.device("cpu"))
    assert int(vmask.sum()) == 10
    assert vmask[lay.live_row_indices].all()
    assert not vmask[[3, 5, 6, 7, 14, 15, 16, 31]].any()


# ---------------------------------------------------------------------------
# 2. Multi-rank DCP=4 ErgoAttention.forward_decode block_rows equivalence test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "priors,sizes,graph_rows",
    [
        # Full contiguous S=4 blocks (4 reqs x 4 tokens = 16 -> B_blocks=4, S=4)
        ([30, 61, 100], [4, 4, 4], 16),
        # Multi-block request (size=8 spans 2 blocks of S=4!) + partial gapped blocks (size=3, 1)!
        ([30, 61, 100], [3, 1, 8], 32),
        # Rank with 0 prior tokens + multi-block request + gapped block
        ([0, 5, 77], [1, 8, 5], 32),
    ],
)
def test_block_rows_dcp4_global_attention_matches_token_by_token(monkeypatch, priors, sizes, graph_rows):
    """Verify VLLM_NEURON_ERGO_VERIFY_ATTN=block_rows on DCP=4 global layers matches
    token-by-token decode to BF16 tolerance and dispatches NF.attention_decode with S=S_block > 1."""
    import ergo_neuron.attention as attention_mod
    import ergo_neuron.model as ergo_model
    from ergo_neuron.model import ErgoAttention
    from test_dspark_verify_rows import (
        BLOCK,
        D,
        H,
        NUM_BLOCKS,
        TABLE,
        _Comm,
        _Group,
        _config,
        _local,
        _metadata,
        _slots,
        _weights,
    )

    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_ATTN", "block_rows")
    monkeypatch.setattr(ergo_model, "get_tp_group", lambda: _local.group)
    monkeypatch.setattr(attention_mod, "get_tp_group", lambda: _local.group)
    import vllm.distributed.parallel_state as vps
    monkeypatch.setattr(vps, "get_dcp_group", lambda: _local.group)

    world = 4
    g = torch.Generator().manual_seed(42 + graph_rows)
    B = len(priors)
    padded_reqs = B + 1  # 1 padding slot at index B
    S_block = dspark_rows.block_verify_width(padded_reqs, graph_rows)
    assert S_block >= 2

    table = torch.zeros(padded_reqs, TABLE, dtype=torch.int32)
    for b in range(B):
        table[b] = torch.arange(1 + b * TABLE, 1 + (b + 1) * TABLE)
    prior_kv = [
        (torch.randn(n, D, generator=g).to(torch.bfloat16), torch.randn(n, D, generator=g).to(torch.bfloat16))
        for n in priors
    ]
    xs = [torch.randn(s, H, generator=g).to(torch.bfloat16) for s in sizes]
    drafts = [s - 1 for s in sizes]
    lay = dspark_rows.build_layout(drafts, padded_reqs, graph_rows, block_width=S_block)

    seen_s = []
    real_attn_decode = attention_mod.NF.attention_decode

    def spy_attn_decode(*a, **kw):
        seen_s.append(int(kw["X"].shape[1]))
        return real_attn_decode(*a, **kw)

    monkeypatch.setattr(attention_mod.NF, "attention_decode", spy_attn_decode)

    comm, results, errors = _Comm(world), [None] * world, []

    def worker(rank):
        try:
            _local.group = _Group(comm, rank)
            wq, wk, wv, wo, qn, kn = _weights(7, world)
            rope = ergo_model.ErgoRotaryEmbedding(_config(world, None))
            rope.materialize()

            def fresh():
                attn = ErgoAttention(_config(world, None), layer_idx=3)
                attn.qkv_proj_weight = torch.nn.Parameter(torch.cat([wq[rank], wk, wv], 1).to(torch.bfloat16))
                attn.o_proj_weight = torch.nn.Parameter(wo[rank].to(torch.bfloat16))
                attn.q_norm_weight = torch.nn.Parameter(qn.to(torch.bfloat16))
                attn.k_norm_weight = torch.nn.Parameter(kn.to(torch.bfloat16))
                attn.k_cache = torch.zeros(NUM_BLOCKS, 1, BLOCK, D, dtype=torch.bfloat16)
                attn.v_cache = torch.zeros(NUM_BLOCKS, 1, BLOCK, D, dtype=torch.bfloat16)
                for b, n in enumerate(priors):
                    k, v = prior_kv[b]
                    attn._write_kv(k, v, _slots(range(n), [b] * n, table, rank, attn.dcp_size), BLOCK)
                return attn

            # Reference: token-by-token decode
            ref = fresh()
            ref_rows = [[None] * s for s in sizes]
            for j in range(max(sizes)):
                live = [b for b in range(B) if j < sizes[b]]
                pos = [priors[b] + j for b in live]
                cos, sin = rope(torch.tensor(pos), torch.bfloat16)
                sub_table = table[live]
                slots = _slots(pos, list(range(len(live))), sub_table, rank, ref.dcp_size)
                md = _metadata(ref, slots, sub_table)
                out = ref.forward_decode(
                    torch.stack([xs[b][j] for b in live]), torch.tensor(pos, dtype=torch.int32), (cos, sin), md
                )
                for i, b in enumerate(live):
                    ref_rows[b][j] = out[i]

            # Candidate: block_rows grouped block verify
            blk = fresh()
            flat_x = torch.zeros(graph_rows, H, dtype=torch.bfloat16)
            flat_pos = torch.zeros(graph_rows, dtype=torch.int32)
            flat_slots = torch.zeros(graph_rows, dtype=torch.int64)
            live_pos_list, live_req_list, live_x_list = [], [], []
            for b in range(B):
                for j in range(sizes[b]):
                    live_pos_list.append(priors[b] + j)
                    live_req_list.append(b)
                    live_x_list.append(xs[b][j])
            live_slots = _slots(live_pos_list, live_req_list, table, rank, blk.dcp_size)
            live_idx = torch.from_numpy(lay.live_row_indices)
            flat_x[live_idx] = torch.stack(live_x_list)
            flat_pos[live_idx] = torch.tensor(live_pos_list, dtype=torch.int32)
            flat_slots[live_idx] = live_slots
            if lay.gap_prev_row is not None:
                gmask = lay.gap_prev_row >= 0
                if np.any(gmask):
                    grows = torch.from_numpy(np.nonzero(gmask)[0])
                    prows = torch.from_numpy(lay.gap_prev_row[gmask])
                    goffs = torch.from_numpy(lay.gap_pos_offset[gmask]).to(torch.int32)
                    flat_pos[grows] = flat_pos[prows] + goffs

            cos, sin = rope(flat_pos, torch.bfloat16)
            md = _metadata(blk, flat_slots, table)
            md[blk.layer_name]["verify_row_req"] = torch.from_numpy(lay.row_req.astype(np.int64))
            out = blk.forward_decode(flat_x, flat_pos, (cos, sin), md)
            results[rank] = (torch.stack([r for per in ref_rows for r in per]), out[live_idx], ref, blk)
        except BaseException as e:
            errors.append(e)
            comm.barrier.abort()

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]

    # Confirm the block_rows path actually invoked attention_decode with S = S_block > 1.
    assert S_block in seen_s, f"Expected S_block={S_block} in attention_decode calls, got {seen_s}"
    for rank, (ref_out, blk_out, ref, blk) in enumerate(results):
        assert torch.isfinite(blk_out.float()).all()
        torch.testing.assert_close(blk_out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
        assert torch.equal(blk.k_cache[1:], ref.k_cache[1:]), f"K cache differs on rank {rank}"
        assert torch.equal(blk.v_cache[1:], ref.v_cache[1:]), f"V cache differs on rank {rank}"


# ---------------------------------------------------------------------------
# 3. DSpark drafter verify gap-row isolation guard test
# ---------------------------------------------------------------------------


def test_dspark_drafter_ignores_gap_rows_in_block_rows_verify(monkeypatch):
    """Ensure garbage hidden states sitting in intra-block gap rows NEVER pollute any request's DSpark ring."""
    from vllm_neuron.model.qwen3 import dflash_model, dspark_model
    from vllm_neuron.model.qwen3 import model as qwen3_model
    from vllm_neuron.model.qwen3.dspark_model import DSparkConfig, DSparkQwen3ForCausalLM, RING_EMPTY

    class _OneRank:
        world_size, rank_in_group, device_group = 1, 0, None
        rank_in_group_tensor = torch.tensor([0], dtype=torch.int32)

        def all_reduce(self, x):
            return x

    for mod in (qwen3_model, dflash_model, dspark_model):
        monkeypatch.setattr(mod, "get_tp_group", lambda: _OneRank())

    cfg = DSparkConfig.from_configs(
        SimpleNamespace(
            to_dict=lambda: {
                "architectures": ["DSparkDraftModel"],
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "torch_dtype": torch.float32,
                "block_size": 4,
                "sliding_window": 64,
                "dspark_window": 64,
                "dspark_ring_slots": 4,
                "dflash_config": {"target_layer_ids": [0], "mask_token_id": 3, "markov_rank": 8},
            },
            torch_dtype=torch.float32,
        )
    )
    torch.manual_seed(123)
    m_clean = DSparkQwen3ForCausalLM(cfg)
    m_clean.model.allocate_ring(torch.device("cpu"))
    m_gapped = DSparkQwen3ForCausalLM(cfg)
    m_gapped.load_state_dict(m_clean.state_dict())
    m_gapped.model.allocate_ring(torch.device("cpu"))

    # 2 live requests: req 0 has d=1 (2 live rows), req 1 has d=2 (3 live rows).
    # Clean compact layout (5 rows + 3 pad = 8): req0=[0,1], req1=[2,3,4], pad=[5,6,7]
    # Gapped S=4 block layout (8 rows): req0=[0,1], GAP=[2,3], req1=[4,5,6], GAP=[7]
    h_live = torch.randn(5, 32)
    pos_live = torch.tensor([10, 11, 20, 21, 22], dtype=torch.int32)
    # Suppose target accepted all drafts: raw_sampled has [B=2, K+1=5]
    raw_sampled = torch.tensor([[5, 6, 7, -1, -1], [8, 9, 10, 11, -1]], dtype=torch.int32)
    prev_sampled = torch.zeros(2, 5, dtype=torch.int32)
    prev_nd = torch.tensor([4, 4], dtype=torch.int32)
    cur_nd = torch.tensor([1, 2], dtype=torch.int32)
    ring_slots = torch.tensor([0, 1], dtype=torch.int32)

    # Clean run
    h_c = torch.cat([h_live, torch.zeros(3, 32)], dim=0)
    pos_c = torch.cat([pos_live, torch.zeros(3, dtype=torch.int32)])
    last_c = torch.tensor([1, 4], dtype=torch.long)
    req_idx_c = torch.tensor([0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.int32)
    out_c, drafts_c = m_clean(pos_c, h_c, last_c, {}, raw_sampled, prev_sampled, prev_nd, req_idx_c, cur_nd, ring_slots)

    # Gapped run with huge NaN-inducing poison values in gap rows [2, 3, 7]!
    h_g = torch.full((8, 32), 1e4)
    h_g[torch.tensor([0, 1, 4, 5, 6])] = h_live
    pos_g = torch.tensor([10, 11, 12, 13, 20, 21, 22, 23], dtype=torch.int32)
    last_g = torch.tensor([1, 6], dtype=torch.long)
    req_idx_g = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32)
    out_g, drafts_g = m_gapped(pos_g, h_g, last_g, {}, raw_sampled, prev_sampled, prev_nd, req_idx_g, cur_nd, ring_slots)

    # Ring positions and ring KV for both requests MUST be bit-identical (zero gap pollution)!
    assert torch.equal(m_gapped.model.ring_pos[:2], m_clean.model.ring_pos[:2])
    assert torch.allclose(m_gapped.model.k_ring[0][:2], m_clean.model.k_ring[0][:2], atol=1e-6)
    assert torch.allclose(m_gapped.model.v_ring[0][:2], m_clean.model.v_ring[0][:2], atol=1e-6)
    assert torch.equal(drafts_g, drafts_c)
    assert torch.equal(out_g, out_c)
    # Gap positions 12, 13 must NOT appear in request 1's ring!
    assert (m_gapped.model.ring_pos[1] != 12).all() and (m_gapped.model.ring_pos[1] != 13).all()


# ---------------------------------------------------------------------------
# 4. ring_attention_lnc2_kernel flag dispatch & n_tiles_split tests
# ---------------------------------------------------------------------------


def test_ring_attention_lnc2_inputs_odd_and_even():
    import vllm_neuron.functional.attention.ring_attention as ra

    nt = ra.ring_attention_n_tiles(torch.tensor([5, 511, 512, 1024, 32775], dtype=torch.int32), 32776)
    # tile counts: [1, 1, 2, 3, 65] -> symmetric half counts: [1, 1, 1, 2, 33]
    mask_odd = torch.zeros((5, 8, 65 * 512), dtype=torch.bfloat16)
    mask_even, nt_half = ra.ring_attention_lnc2_inputs(mask_odd, nt)
    assert mask_even.shape == (5, 8, 66 * 512)
    assert float(mask_even[:, :, 65 * 512 :].max()) == float(torch.tensor(ra.NEG, dtype=torch.bfloat16))
    assert nt_half.shape == (5, 128)
    assert nt_half[:, 0].tolist() == [1, 1, 1, 2, 33]

    mask_already_even = torch.zeros((5, 8, 64 * 512), dtype=torch.bfloat16)
    mask_same, _ = ra.ring_attention_lnc2_inputs(mask_already_even, nt)
    assert mask_same.shape == (5, 8, 64 * 512)


def test_ring_attention_call_respects_lnc2_opt_in_flag(monkeypatch):
    import vllm_neuron.functional.attention.ring_attention as ra

    called = []

    class _FakeKernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def _call(*args, **kwargs):
                called.append((self.name, grid))
                return torch.zeros(1)

            return _call

    monkeypatch.setattr(ra, "_wrapped_kernel", _FakeKernel("single"))
    monkeypatch.setattr(ra, "_wrapped_lnc2_kernel", _FakeKernel("lnc2"))
    monkeypatch.setattr(ra, "get_logical_nc_config", lambda: 2)
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "0")

    dummy = torch.zeros(1, 128, dtype=torch.int32)
    mask = torch.zeros(1, 8, 512, dtype=torch.bfloat16)
    monkeypatch.delenv("VLLM_NEURON_DSPARK_RING_LNC2", raising=False)
    ra.ring_attention_call(dummy, dummy, dummy, mask, dummy, dummy, 0.1)
    assert called[-1] == ("single", 2)

    monkeypatch.setenv("VLLM_NEURON_DSPARK_RING_LNC2", "1")
    ra.ring_attention_call(dummy, dummy, dummy, mask, dummy, dummy, 0.1)
    assert called[-1] == ("lnc2", 2)
