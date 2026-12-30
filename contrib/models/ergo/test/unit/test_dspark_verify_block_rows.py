# SPDX-License-Identifier: Apache-2.0
"""Unit and multi-rank DCP tests for grouped-block DCP verify under ``VLLM_NEURON_DSPARK_ROWS``.

With ``VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=1`` (default off), ragged ``VLLM_NEURON_DSPARK_ROWS``
verify steps pack each request's anchor and draft tokens into fixed-shape ``[num_blocks, block_s]``
blocks (``block_s <= 8``) on DCP global layers (``dcp_size >= 4``), masking unused lanes in
``gen_dcp_verify_mask`` so every request's global KV cache is read once per block instead of once
per row while keeping sliding-window layers, DSpark scheduling, and async correction unchanged.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ergo_neuron.attention as attention_mod
import ergo_neuron.model as ergo_model
from ergo_neuron.dcp_rows import _kernel_call_fits_one_tile, dcp_row_chunks
from ergo_neuron.model import ErgoAttention
from test_dspark_verify_rows import (  # noqa: F401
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
    per_thread_groups,
)
from vllm_neuron.functional.spec_decode_correction import (
    correct_spec_decode_positions_and_slot_mapping,
)
from vllm_neuron.vllm.spec_decode import dspark_rows
from vllm_neuron.vllm.worker.dspark_rows_runner import DSparkRowsRunnerMixin


# ---------------------------------------------------------------------------
# 1. Pure block geometry & packing invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "k,expected_s",
    [(1, 2), (2, 4), (3, 4), (4, 8), (5, 8), (7, 8), (8, 8)],
)
def test_block_geometry_power_of_two_and_tight_for_reachable_graphs(k, expected_s):
    buckets = (1, 2, 4, 8, 16, 32)
    graphs = (32, 64, 128)
    for padded_reqs, graph_rows in dspark_rows.reachable_graphs(k, graphs, buckets, 32):
        num_blocks, block_s = dspark_rows.block_geometry(padded_reqs, graph_rows, k)
        assert block_s == expected_s
        if k < block_s:
            assert num_blocks == padded_reqs
        else:
            assert num_blocks >= padded_reqs
        # Every planned chunk fits one nkilib attention_block_tkg batch tile at DCP=8
        for s_prior in (8192, 32768, 65536):
            chunks = dcp_row_chunks(num_blocks, 8, s_prior, s_active=block_s)
            assert sum(chunks) == num_blocks
            for ch in chunks:
                assert _kernel_call_fits_one_tile(ch, 8, s_prior, s_active=block_s)


@pytest.mark.parametrize(
    "drafts,padded_reqs,graph_rows,k",
    [
        ([7], 1, 32, 7),                            # C=1 full block on 32-row graph
        ([0], 1, 32, 7),                            # C=1 warmup shape
        ([3, 0, 7, 4], 4, 32, 7),                   # ragged C=4
        ([7] * 16, 16, 128, 7),                     # C=16 100% packed 16x8=128
        ([4] * 24, 32, 128, 7),                     # C=24 on 32-bucket (5 tok/req + 8 pad reqs)
        ([4] * 24, 24, 128, 7),                     # C=24 on 24-bucket
        ([2] * 16 + [1] * 8, 24, 64, 7),            # C=24 on 64-row graph
        ([3] * 32, 32, 128, 7),                     # C=32 32x4=128
        ([3, 1, 0, 3], 4, 16, 3),                   # K=3 -> block_s=4
        ([8, 0, 8, 4, 1], 8, 64, 8),                # K=8: 9-token requests split across 2 blocks
        ([8] * 13 + [0] * 11, 24, 128, 8),          # K=8 worst-case max extra blocks on (24, 128)
        ([8] * 12 + [0] * 20, 32, 128, 8),          # K=8 worst-case max extra blocks on (32, 128)
    ],
)
def test_build_block_layout_bijection_and_static_shapes(drafts, padded_reqs, graph_rows, k):
    lay = dspark_rows.build_layout(drafts, padded_reqs, graph_rows)
    bl = dspark_rows.build_block_layout(lay, k)
    warm = dspark_rows.build_block_layout(
        dspark_rows.build_layout([0] * padded_reqs, padded_reqs, graph_rows), k
    )
    # Warmup and runtime shapes must be identical (zero TorchDynamo recompiles)
    assert (bl.num_blocks, bl.block_s) == (warm.num_blocks, warm.block_s)
    assert bl.block_src.shape == warm.block_src.shape == (bl.num_blocks * bl.block_s,)
    assert bl.block_valid.shape == warm.block_valid.shape == (bl.num_blocks, bl.block_s)
    assert bl.block_dst.shape == warm.block_dst.shape == (graph_rows,)
    assert bl.block_req.shape == warm.block_req.shape == (bl.num_blocks,)

    flat_valid = bl.block_valid.reshape(-1)
    assert int(flat_valid.sum()) == lay.live_rows
    for t in range(lay.live_rows):
        slot = int(bl.block_dst[t])
        assert flat_valid[slot] == 1.0
        assert int(bl.block_src[slot]) == t
        assert int(bl.block_req[slot // bl.block_s]) == int(lay.row_req[t])
    # All block indices stay in bounds
    assert (bl.block_src >= 0).all() and (bl.block_src < graph_rows).all()
    assert (bl.block_dst >= 0).all() and (bl.block_dst < bl.num_blocks * bl.block_s).all()
    assert (bl.block_req >= 0).all() and (bl.block_req < padded_reqs).all()


# ---------------------------------------------------------------------------
# 2. DSparkRowsRunnerMixin caching & metadata contract
# ---------------------------------------------------------------------------


class _FakeRunner(DSparkRowsRunnerMixin):
    def __init__(self, k: int):
        self.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=k)


def test_runner_block_tensors_default_off_and_cached_distinct_per_group(monkeypatch):
    runner = _FakeRunner(k=7)
    lay = dspark_rows.build_layout([4] * 6, 8, 64)
    runner._rows_step = lay

    monkeypatch.delenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", raising=False)
    assert runner._rows_block_tensors_for(64, torch.device("cpu"), group_id=0) is None

    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1")
    import vllm_neuron.envs as envs

    monkeypatch.setenv("VLLM_NEURON_SPEC_PREP_CACHE", "1")
    g0 = runner._rows_block_tensors_for(64, torch.device("cpu"), group_id=0)
    g0_again = runner._rows_block_tensors_for(64, torch.device("cpu"), group_id=0)
    g1 = runner._rows_block_tensors_for(64, torch.device("cpu"), group_id=1)

    assert g0 is g0_again
    assert set(g0.keys()) == {"verify_block_src", "verify_block_valid", "verify_block_dst"}
    # Distinct tensor objects across KV cache groups
    for name in g0:
        assert g0[name] is not g1[name]
        assert torch.equal(g0[name], g1[name])

    # K=8 emits verify_block_req because num_blocks > padded_reqs
    runner8 = _FakeRunner(k=8)
    runner8._rows_step = dspark_rows.build_layout([8, 2, 0], 4, 32)
    g8 = runner8._rows_block_tensors_for(32, torch.device("cpu"), group_id=0)
    assert "verify_block_req" in g8
    assert g8["verify_block_req"].shape[0] > 4


# ---------------------------------------------------------------------------
# 3. Multi-rank DCP ErgoAttention.forward_decode exactness & async correction
# ---------------------------------------------------------------------------


def _make_rows_case(
    priors,
    sizes,
    *,
    padded_reqs=None,
    graph_rows=32,
    k=7,
    world=4,
    window=None,
    seed=0,
):
    g = torch.Generator().manual_seed(seed + 200)
    n_live = len(priors)
    if padded_reqs is None:
        padded_reqs = n_live + 1
    assert padded_reqs >= n_live
    table = torch.zeros(padded_reqs, TABLE, dtype=torch.int32)
    for b in range(n_live):
        table[b] = torch.arange(1 + b * TABLE, 1 + (b + 1) * TABLE)
    prior_kv = [
        (torch.randn(n, D, generator=g).to(torch.bfloat16), torch.randn(n, D, generator=g).to(torch.bfloat16))
        for n in priors
    ]
    xs = [torch.randn(s, H, generator=g).to(torch.bfloat16) for s in sizes]
    return dict(
        priors=priors,
        sizes=sizes,
        padded_reqs=padded_reqs,
        graph_rows=graph_rows,
        k=k,
        table=table,
        prior_kv=prior_kv,
        xs=xs,
        seed=seed,
        world=world,
        window=window,
    )


def _run_block_rows_case(case, *, enable_block_rows=True, async_reject=None, spy_calls=None):
    world, window = case["world"], case["window"]
    priors, sizes = case["priors"], case["sizes"]
    padded_reqs, graph_rows, k = case["padded_reqs"], case["graph_rows"], case["k"]
    table, prior_kv, xs = case["table"], case["prior_kv"], case["xs"]
    n_live = len(priors)
    drafts = [s - 1 for s in sizes]
    layout = dspark_rows.build_layout(drafts, padded_reqs, graph_rows)
    bl = dspark_rows.build_block_layout(layout, k)

    comm, results, errors = _Comm(world), [None] * world, []

    def worker(rank):
        try:
            _local.group = _Group(comm, rank)
            wq, wk, wv, wo, qn, kn = _weights(case["seed"], world)
            rope = ergo_model.ErgoRotaryEmbedding(_config(world, window))
            rope.materialize()

            def fresh():
                attn = ErgoAttention(_config(world, window), layer_idx=3)
                attn.qkv_proj_weight = torch.nn.Parameter(torch.cat([wq[rank], wk, wv], 1).to(torch.bfloat16))
                attn.o_proj_weight = torch.nn.Parameter(wo[rank].to(torch.bfloat16))
                attn.q_norm_weight = torch.nn.Parameter(qn.to(torch.bfloat16))
                attn.k_norm_weight = torch.nn.Parameter(kn.to(torch.bfloat16))
                nb = max(NUM_BLOCKS, 1 + n_live * TABLE)
                attn.k_cache = torch.zeros(nb, 1, BLOCK, D, dtype=torch.bfloat16)
                attn.v_cache = torch.zeros(nb, 1, BLOCK, D, dtype=torch.bfloat16)
                for b, n in enumerate(priors):
                    kk, vv = prior_kv[b]
                    attn._write_kv(kk, vv, _slots(range(n), [b] * n, table, rank, attn.dcp_size), BLOCK)
                return attn

            # Reference: token-by-token decode at true positions
            ref = fresh()
            ref_rows = [[None] * s for s in sizes]
            for j in range(max(sizes)):
                live = [b for b in range(n_live) if j < sizes[b]]
                pos = [priors[b] + j for b in live]
                cos, sin = rope(torch.tensor(pos), torch.bfloat16)
                sub_table = table[live]
                slots = _slots(pos, list(range(len(live))), sub_table, rank, ref.dcp_size)
                md = _metadata(ref, slots, sub_table)
                out = ref.forward_decode(
                    torch.stack([xs[b][j] for b in live]), torch.tensor(pos, dtype=torch.int32), (cos, sin), md
                )
                for idx, b in enumerate(live):
                    ref_rows[b][j] = out[idx]

            # Candidate: flat DSPARK_ROWS step with grouped-block metadata
            cand = fresh()
            pos_list, flat_x = [], []
            for b in range(n_live):
                rej = int(async_reject[b]) if async_reject is not None else 0
                for j in range(sizes[b]):
                    # Under async_reject, host passes optimistic positions (+rej); on-device correction subtracts rej
                    pos_list.append(priors[b] + rej + j)
                    flat_x.append(xs[b][j])
            pad_n = graph_rows - len(pos_list)
            pos_list += [0] * pad_n
            flat_x += [torch.zeros(H, dtype=torch.bfloat16)] * pad_n

            pos_t = torch.tensor(pos_list, dtype=torch.int32)
            x_t = torch.stack(flat_x)
            row_req_t = torch.from_numpy(layout.row_req.astype(np.int64))
            valid_mask_t = torch.zeros(graph_rows, dtype=torch.bool)
            valid_mask_t[: layout.live_rows] = True

            live_slots = _slots(pos_list[: layout.live_rows], layout.row_req[: layout.live_rows].tolist(), table, rank, cand.dcp_size)
            slots_t = torch.cat([live_slots, torch.zeros(pad_n, dtype=torch.int64)])
            md = _metadata(cand, slots_t, table)
            layer_md = md[cand.layer_name]
            layer_md["verify_row_req"] = row_req_t
            layer_md["verify_row_valid_mask"] = valid_mask_t
            layer_md["cp_world_size"] = cand.dcp_size
            layer_md["cp_rank"] = torch.tensor([rank], dtype=torch.int32)
            if enable_block_rows:
                layer_md["verify_block_src"] = torch.from_numpy(bl.block_src)
                layer_md["verify_block_valid"] = torch.from_numpy(bl.block_valid)
                layer_md["verify_block_dst"] = torch.from_numpy(bl.block_dst)
                if bl.num_blocks != padded_reqs:
                    layer_md["verify_block_req"] = torch.from_numpy(bl.block_req)

            if async_reject is not None:
                prev_d = torch.full((padded_reqs,), k, dtype=torch.int32)
                prev_tok = torch.full((padded_reqs, k + 1), -1, dtype=torch.int32)
                for b in range(padded_reqs):
                    rej = int(async_reject[b]) if b < n_live else 0
                    keep = (k + 1) - rej
                    prev_tok[b, :keep] = 42
                pos_t, md = correct_spec_decode_positions_and_slot_mapping(
                    pos_t, md, prev_tok, prev_d, row_req_t, vocab_size=1000
                )

            cos, sin = rope(pos_t, torch.bfloat16)
            out = cand.forward_decode(x_t, pos_t, (cos, sin), md)
            results[rank] = (ref_rows, out, ref, cand, layout.live_rows)
        except BaseException as exc:
            errors.append(exc)
            comm.barrier.abort()

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results


def _flat_ref(ref_rows):
    return torch.stack([r for per in ref_rows for r in per])


@pytest.mark.parametrize(
    "priors,sizes,padded_reqs,graph_rows,k,world",
    [
        ([45], [8], 1, 32, 7, 4),                                 # C=1 full 8-tok block on 32-row graph
        ([30, 61, 100], [3, 1, 8], 4, 32, 7, 4),                  # ragged crossing rank & virtual-block edges
        ([0, 5], [1, 8], 2, 32, 7, 4),                            # prior=0 and empty ranks
        ([20, 63, 128, 130, 10, 95], [5, 5, 5, 5, 5, 5], 8, 32, 7, 4),  # C24-like 5 tok/req + 2 pad reqs
        ([45, 77, 3, 90], [8, 2, 5, 1], 4, 32, 7, 8),             # served DCP=8 group size
        ([30, 61, 100], [9, 1, 5], 4, 32, 8, 4),                  # K=8: 9-token request split across 2 blocks
    ],
)
def test_block_rows_matches_token_by_token_decode(
    per_thread_groups, monkeypatch, priors, sizes, padded_reqs, graph_rows, k, world
):
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1")
    calls = []
    real = attention_mod.NF.attention_decode

    def spy(*a, **kw):
        calls.append((tuple(kw["X"].shape), tuple(kw["active_blocks_table"].shape)))
        return real(*a, **kw)

    monkeypatch.setattr(attention_mod.NF, "attention_decode", spy)

    case = _make_rows_case(priors, sizes, padded_reqs=padded_reqs, graph_rows=graph_rows, k=k, world=world)
    results = _run_block_rows_case(case, enable_block_rows=True)
    _, expected_s = dspark_rows.block_geometry(padded_reqs, graph_rows, k)
    block_calls = [c for c in calls if c[0][1] == expected_s]
    assert len(block_calls) >= world, f"block_rows path did not execute: calls={calls}"

    for rank, (ref_rows, out, ref, cand, live_rows) in enumerate(results):
        assert torch.isfinite(out.float()).all()
        torch.testing.assert_close(out[:live_rows].float(), _flat_ref(ref_rows).float(), atol=2e-2, rtol=2e-2)
        if live_rows < graph_rows:
            assert torch.equal(out[live_rows:], torch.zeros_like(out[live_rows:]))
        torch.testing.assert_close(cand.k_cache[1:].float(), ref.k_cache[1:].float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(cand.v_cache[1:].float(), ref.v_cache[1:].float(), atol=2e-2, rtol=2e-2)


def test_block_rows_with_async_position_and_slot_correction(per_thread_groups, monkeypatch):
    """Async spec correction subtracts previous rejections on-device before block_rows gathers positions."""
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1")
    case = _make_rows_case(
        [30, 61, 100, 12], [5, 3, 8, 2], padded_reqs=4, graph_rows=32, k=7, world=4, seed=11
    )
    results = _run_block_rows_case(case, enable_block_rows=True, async_reject=[2, 0, 5, 1])
    for rank, (ref_rows, out, ref, cand, live_rows) in enumerate(results):
        assert torch.isfinite(out.float()).all()
        torch.testing.assert_close(out[:live_rows].float(), _flat_ref(ref_rows).float(), atol=2e-2, rtol=2e-2)
        assert torch.equal(cand.k_cache[1:], ref.k_cache[1:]), f"K cache differs on rank {rank}"
        assert torch.equal(cand.v_cache[1:], ref.v_cache[1:]), f"V cache differs on rank {rank}"


def test_block_rows_off_by_default_and_stays_rows_below_dcp4(per_thread_groups, monkeypatch):
    calls = []
    real = attention_mod.NF.attention_decode

    def spy(*a, **kw):
        calls.append(tuple(kw["X"].shape))
        return real(*a, **kw)

    monkeypatch.setattr(attention_mod.NF, "attention_decode", spy)

    # Default off: stays rows even when metadata carries block tensors
    monkeypatch.delenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", raising=False)
    case4 = _make_rows_case([30, 61], [5, 3], padded_reqs=4, graph_rows=32, k=7, world=4)
    _run_block_rows_case(case4, enable_block_rows=True)
    assert any(c[:2] == (32, 1) for c in calls) and not any(c[1] == 8 for c in calls)

    # Enabled, but DCP=2 (< 4): stays rows
    calls.clear()
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1")
    case2 = _make_rows_case([30, 61], [5, 3], padded_reqs=4, graph_rows=32, k=7, world=2)
    _run_block_rows_case(case2, enable_block_rows=True)
    assert any(c[:2] == (32, 1) for c in calls) and not any(c[1] == 8 for c in calls)


def test_block_rows_keeps_sliding_window_on_rows_path(per_thread_groups, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1")
    case = _make_rows_case([30, 61], [5, 3], padded_reqs=4, graph_rows=32, k=7, world=1, window=48)
    ((ref_rows, out, ref, cand, live_rows),) = _run_block_rows_case(case, enable_block_rows=True)
    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(out[:live_rows].float(), _flat_ref(ref_rows).float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(cand.k_cache[1:].float(), ref.k_cache[1:].float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(cand.v_cache[1:], ref.v_cache[1:])


def test_masked_dcp_verify_mask_zeros_padded_lanes_and_preserves_live_lanes(per_thread_groups):
    """Unused block lanes (valid=0) must have all-zero mask entries (prior + active) while live lanes stay exact."""
    from vllm_neuron.functional.attention.attention_decode_mask import (
        _build_block_kv_iota,
        _resize_block_len,
    )

    world = 4
    comm = _Comm(world)
    _local.group = _Group(comm, 1)  # rank 1 of 4
    attn = ErgoAttention(_config(world, None), layer_idx=3)
    B, S, s_prior = 3, 8, 256
    # Block 0: 5 live tokens (C24-like); Block 1: 1 live token; Block 2: padding request (0 live tokens)
    positions = torch.tensor(
        [
            [30, 31, 32, 33, 34, 0, 0, 0],
            [100, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.int32,
    )
    valid = torch.tensor(
        [
            [1, 1, 1, 1, 1, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.float32,
    )
    md = {}
    (mask,) = attn._dcp_verify_masks(positions, md, [B], B, S, BLOCK, s_prior, valid=valid)
    # Re-calling with same metadata hits cache
    (mask_cached,) = attn._dcp_verify_masks(positions, md, [B], B, S, BLOCK, s_prior, valid=valid)
    assert mask is mask_cached

    # Unshuffle s_prior back to sequential positions
    blen = _resize_block_len(BLOCK, B, world, S, s_prior)
    iota = _build_block_kv_iota(s_prior, blen, torch.device("cpu"), torch.float32).view(-1).long().numpy()
    seq_mask = mask.numpy()[np.argsort(iota)]  # [s_prior, B, q_head, S]

    # Every padded lane (valid == 0) must be strictly all-zero across prior AND active slots
    for b in range(B):
        for j in range(S):
            if valid[b, j] == 0:
                assert seq_mask[:, b, :, j].sum() == 0, f"padded lane ({b}, {j}) leaked nonzero mask"

    # Live lane (0, 2) sits at global pos 32 -> owned by rank 1 (block 1 = 32..63), 0 prior slots on rank 1
    assert seq_mask[: s_prior - S, 0, :, 2].sum() == 0
    assert (seq_mask[s_prior - S + 2, 0, :, 2] == 1).all()
    # Live lane (0, 4) sits at global pos 34 -> owned by rank 1, 2 prior slots on rank 1 (slots 0, 1)
    assert (seq_mask[:2, 0, :, 4] == 1).all()
    assert seq_mask[2 : s_prior - S, 0, :, 4].sum() == 0
    assert (seq_mask[s_prior - S + 4, 0, :, 4] == 1).all()

