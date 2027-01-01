# SPDX-License-Identifier: Apache-2.0
"""Rigorous unit + adversarial tests for Opt 3:
4-block finer-grained VERIFY_BLOCK_TIERED (`VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE`,
`VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_CTX`, `VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_BLOCKS`)
and B=12 / B=16 grouped-block DCP verify safety.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ergo_neuron import attention as ergo_attn
from ergo_neuron.dcp_rows import _kernel_call_fits_one_tile, dcp_row_chunks
from vllm_neuron.vllm.inductor_cache import build_fingerprint_inputs
from vllm_neuron.vllm.spec_decode import dspark_rows
from vllm_neuron.vllm.worker.dspark_rows_runner import DSparkRowsRunnerMixin


class _FakeRunner(DSparkRowsRunnerMixin):
    def __init__(self, buckets, k=7, rows_cfg=(32, 64, 128), dcp_size=8):
        self._rows_k_val = k
        self._rows_cfg_val = tuple(rows_cfg)
        self._dcp_size = dcp_size
        self.neuron_config = SimpleNamespace(num_seqs_buckets=list(buckets))
        self._rows_step = None

    def _rows_graphs_cfg(self) -> tuple[int, ...]:
        return self._rows_cfg_val

    def _rows_k(self) -> int:
        return self._rows_k_val


# ---------------------------------------------------------------------------
# 1. Default-OFF & Env Parsing Tests
# ---------------------------------------------------------------------------


def test_tiered_env_defaults_and_validation(monkeypatch):
    for name in (
        "VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE",
        "VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_CTX",
        "VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_BLOCKS",
    ):
        monkeypatch.delenv(name, raising=False)

    assert dspark_rows.verify_tiered_chunk_size() == 8
    assert dspark_rows.verify_tiered_min_ctx() == 131072
    assert dspark_rows.verify_tiered_min_blocks() == 0

    # Default matches legacy tiered_profiles_for_bucket behavior exactly
    assert dspark_rows.tiered_profiles_for_bucket(12, 524288) == ()
    assert dspark_rows.tiered_profiles_for_bucket(8, 524288) == ()
    assert dspark_rows.tiered_profiles_for_bucket(16, 524288) == (
        (0, 524288),
        (131072, 524288),
        (524288, 524288),
    )

    # Validation
    assert dspark_rows.verify_tiered_chunk_size({"VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE": "4"}) == 4
    assert dspark_rows.verify_tiered_chunk_size({"VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE": "8"}) == 8
    for bad in ("0", "2", "3", "6", "16", "abc"):
        with pytest.raises(ValueError):
            dspark_rows.verify_tiered_chunk_size({"VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE": bad})
    for bad in ("-1", "abc"):
        with pytest.raises(ValueError):
            dspark_rows.verify_tiered_min_ctx({"VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_CTX": bad})
        with pytest.raises(ValueError):
            dspark_rows.verify_tiered_min_blocks({"VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_BLOCKS": bad})


# ---------------------------------------------------------------------------
# 2. 4-Block Tiering on B=8/12/16 & Selective HBM-Bounded Gating
# ---------------------------------------------------------------------------


def test_4block_tiered_profiles_b12_and_b16_with_selective_gating(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE", "4")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_CTX", "524288")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_BLOCKS", "12")

    # Skips B=8 (num_blocks=8 < min_blocks=12) and skips 65K/262K (< min_ctx=524288)
    assert dspark_rows.tiered_profiles_for_bucket(8, 524288) == ()
    assert dspark_rows.tiered_profiles_for_bucket(12, 262144) == ()
    assert dspark_rows.tiered_profiles_for_bucket(16, 262144) == ()

    # Enables 3x4 on (B=12, 524K) and 4x4 on (B=16, 524K)
    p12 = dspark_rows.tiered_profiles_for_bucket(12, 524288)
    assert p12 == (
        (0, 131072, 524288),
        (131072, 262144, 524288),
        (524288, 524288, 524288),
    )
    p16 = dspark_rows.tiered_profiles_for_bucket(16, 524288)
    assert p16 == (
        (0, 131072, 262144, 524288),
        (65536, 131072, 262144, 524288),
        (131072, 262144, 524288, 524288),
        (524288, 524288, 524288, 524288),
    )

    # Verify exact NEFF count across production grid with MIN_PER_REQ=3:
    # B=8: (8,65K),(8,262K),(8,524K) x 2 rows (32,64) x 1 profile = 6 target NEFFs
    # B=12: (12,262K) x 2 rows (64,128) x 1 + (12,524K) x 2 rows x 3 profiles = 2 + 6 = 8 target NEFFs
    # B=16: (16,262K) x 2 rows (64,128) x 1 + (16,524K) x 2 rows x 4 profiles = 2 + 8 = 10 target NEFFs
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ", "3")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SHARE_PAD", "1")
    runner = _FakeRunner(buckets=(8, 12, 16), k=7, rows_cfg=(32, 64, 128), dcp_size=8)
    grid = [
        (8, 65536), (8, 262144), (8, 524288),
        (12, 262144), (12, 524288),
        (16, 262144), (16, 524288),
    ]
    total_target_neffs = 0
    for b, ctx in grid:
        for rg in runner._rows_graphs_for_bucket(b):
            profs = runner._rows_tiered_profiles(b, rg, ctx)
            total_target_neffs += len(profs) if profs else 1
    assert total_target_neffs == 24


# ---------------------------------------------------------------------------
# 3. Adversarial Bijection, Coverage & NCC_EBIR026 Safety across B=8/12/16/24
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("padded", [8, 12, 16, 24])
@pytest.mark.parametrize("chunk_size", [4, 8])
@pytest.mark.parametrize("share_pad", [False, True])
def test_adversarial_block_layout_bijection_and_ebir026_safety(
    monkeypatch, padded, chunk_size, share_pad
):
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE", str(chunk_size))
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_CTX", "131072")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_BLOCKS", "0")

    k = 7
    graph_rows = 64 if padded <= 12 else 128
    # NCC_EBIR026 safety: every pow2 gather chunk for B * block_s must be <= 128
    num_blocks, block_s = dspark_rows.block_geometry(padded, graph_rows, k, share_pad_row=share_pad)
    assert num_blocks == padded and block_s == 8
    gather_chunks = ergo_attn._pow2_gather_chunks(num_blocks * block_s)
    assert sum(gather_chunks) == num_blocks * block_s
    assert all(c <= 128 and (c & (c - 1)) == 0 for c in gather_chunks)

    # SBUF tile safety: chunk_size must fit one attention_block_tkg tile on Ergo (q_heads=8, s_prior=65536, S=8)
    assert _kernel_call_fits_one_tile(chunk_size, 8, 65536, s_active=8) is True

    rng = random.Random(padded * 100 + chunk_size * 10 + int(share_pad))
    profiles = dspark_rows.tiered_profiles_for_bucket(num_blocks, 524288)
    for trial in range(15):
        n_live = rng.randint(1, padded)
        # Keep sum(drafts) <= graph_rows - pad_rows - n_live
        pad_rows = (1 if n_live < padded else 0) if share_pad else (padded - n_live)
        max_d = max(0, (graph_rows - pad_rows - n_live) // n_live)
        drafts = [rng.randint(0, min(k, max_d)) for _ in range(n_live)]
        layout = dspark_rows.build_layout(drafts, padded, graph_rows, share_pad_row=share_pad)
        slot_lens = [rng.choice([4096, 50000, 120000, 240000, 480000]) for _ in range(n_live)] + [0] * (
            padded - n_live
        )
        bl = dspark_rows.build_block_layout(layout, k, slot_needed_lens=slot_lens)

        # Every live row must round-trip through block_src -> block_dst identically!
        sentinel = np.arange(1, graph_rows + 1, dtype=np.int64)
        gathered = sentinel[bl.block_src]
        restored = gathered[bl.block_dst]
        assert np.array_equal(restored[: layout.live_rows], sentinel[: layout.live_rows])

        # Every live lane's block_req must match its original row_req!
        for m in range(bl.num_blocks):
            for lane in range(bl.block_s):
                if bl.block_valid[m, lane] > 0.0:
                    src_r = int(bl.block_src[m * bl.block_s + lane])
                    assert int(bl.block_req[m]) == int(layout.row_req[src_r])

        # Tier profile selection must cover every chunk's actual max required length!
        if profiles:
            assert len(bl.chunk_max_lens) == num_blocks // chunk_size
            prof = dspark_rows.select_tier_profile(bl.chunk_max_lens, profiles)
            assert prof in profiles
            assert all(m <= w for m, w in zip(bl.chunk_max_lens, prof))


# ---------------------------------------------------------------------------
# 4. Attention Chunking & Width-0 Skip Verification for B=12 (3x4) and B=16 (4x4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("B,widths,expected_calls", [
    (12, (0, 131072, 524288), [(4, 16384), (4, 65536)]),          # chunk 0 skipped (width=0)!
    (12, (131072, 262144, 524288), [(4, 16384), (4, 32768), (4, 65536)]),
    (16, (0, 131072, 262144, 524288), [(4, 16384), (4, 32768), (4, 65536)]),
    (16, (65536, 131072, 262144, 524288), [(4, 8192), (4, 16384), (4, 32768), (4, 65536)]),
])
def test_attention_decode_chunk_split_and_zero_skip_4blk(monkeypatch, B, widths, expected_calls):
    """Verify ErgoAttention.forward_decode splits B=12 -> [4,4,4] and B=16 -> [4,4,4,4],
    slices block_table to exact chunk_s_prior // block_size columns, and skips width=0 chunks.
    """
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE", "4")

    S = 8
    dcp_size = 8
    block_size = 256
    s_prior = 65536  # 524288 / 8
    n_table_cols = s_prior // block_size  # 256
    hidden = 32
    graph_rows = 64 if B == 12 else 128

    attn = ergo_attn.ErgoAttention.__new__(ergo_attn.ErgoAttention)
    torch.nn.Module.__init__(attn)
    attn.layer_name = "layer0"
    attn.dcp_size = dcp_size
    attn.world_size = 1
    attn.sliding_window = None
    attn.num_heads_per_rank = 1
    attn.num_kv_heads_per_rank = 1
    attn.head_dim = 16
    attn.hidden_size = hidden
    attn.dtype = torch.bfloat16
    attn.fp8_packed = False
    attn.k_cache = torch.zeros(4, 1, block_size, 16, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(4, 1, block_size, 16, dtype=torch.bfloat16)
    attn._kv_view = None
    attn.dcp_group = SimpleNamespace(rank_in_group_tensor=torch.tensor(0, dtype=torch.int32))
    attn._write_block_kv = lambda *a, **kw: None

    calls = []

    def fake_decode_call(x, cos_k, sin_k, table_c, mask, *rest):
        bs_c = int(x.shape[0])
        sp_c = int(table_c.shape[1]) * block_size
        calls.append((bs_c, sp_c))
        # Deterministic output: echo x reshaped to [bs_c * S, hidden]
        return x.reshape(bs_c * S, hidden).clone(), None, None

    def fake_verify_masks(pos_src, attn_md, chunks, B_in, S_in, bsz, sp, valid=None, chunk_s_priors=None, tier_tag_len=None):
        assert chunks == [4] * len(widths)
        assert chunk_s_priors is not None and len(chunk_s_priors) == len(widths)
        return [None if w == 0 else torch.zeros(1) for w in chunk_s_priors]

    attn._attention_decode_call = fake_decode_call
    attn._dcp_verify_masks = fake_verify_masks

    # Build a simple valid block layout for B requests
    layout = dspark_rows.build_layout([2] * B, B, graph_rows, share_pad_row=True)
    bl = dspark_rows.build_block_layout(layout, 7)
    md = {
        "block_table_tensor": torch.zeros(B, n_table_cols, dtype=torch.int32),
        "slot_mapping": torch.zeros(graph_rows, dtype=torch.int64),
        "block_size": block_size,
        "verify_row_req": torch.from_numpy(layout.row_req),
        "verify_block_src": torch.from_numpy(bl.block_src),
        "verify_block_valid": torch.from_numpy(bl.block_valid),
        "verify_block_dst": torch.from_numpy(bl.block_dst),
        "verify_block_req": torch.from_numpy(bl.block_req),
        "verify_chunk_widths": widths,
        "verify_tier_tag": torch.zeros(1, dtype=torch.int8),
    }
    x = torch.randn(graph_rows, hidden, dtype=torch.bfloat16)
    positions = torch.arange(graph_rows, dtype=torch.int64)
    out = attn.forward_decode(x, positions, None, {"layer0": md})
    assert out.shape == (graph_rows, hidden)
    assert calls == expected_calls


# ---------------------------------------------------------------------------
# 5. Cache Invalidation & Compile-Cache Fingerprint Tests
# ---------------------------------------------------------------------------


def test_inductor_cache_fingerprint_opt3_switches(monkeypatch):
    cfg = SimpleNamespace(
        compute_hash=lambda: "fakehash",
        model_config=SimpleNamespace(model="ergo", revision="main", dtype="bfloat16", max_model_len=524288),
        parallel_config=SimpleNamespace(tensor_parallel_size=64, decode_context_parallel_size=8),
        cache_config=SimpleNamespace(block_size=256, cache_dtype="fp8_e4m3", gpu_memory_utilization=0.72),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=2048),
        speculative_config=SimpleNamespace(method="dspark", model="ergo-dspark", num_speculative_tokens=7),
        additional_config={"neuron_config": {}},
        kv_transfer_config=None,
    )
    ncfg = SimpleNamespace(
        num_seqs_buckets=[8, 12, 16],
        num_batched_tokens_buckets=[2048],
        decode_context_length_buckets=[65536, 262144],
        kv_segment_size_buckets=[2048],
    )
    for k in (
        "VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE",
        "VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_CTX",
        "VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_BLOCKS",
    ):
        monkeypatch.delenv(k, raising=False)
    base = build_fingerprint_inputs(cfg, ncfg)
    assert "VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE" not in base.get("model_switches", {})
    assert "VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_CTX" not in base.get("model_switches", {})
    assert "VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_BLOCKS" not in base.get("model_switches", {})

    # Explicit default values also keep fingerprint identical
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE", "8")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_CTX", "131072")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_BLOCKS", "0")
    assert build_fingerprint_inputs(cfg, ncfg) == base

    # Non-default values enter model_switches
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE", "4")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_CTX", "524288")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_BLOCKS", "12")
    changed = build_fingerprint_inputs(cfg, ncfg)
    ms = changed["model_switches"]
    assert ms["VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE"] == "4"
    assert ms["VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_CTX"] == "524288"
    assert ms["VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_BLOCKS"] == "12"
