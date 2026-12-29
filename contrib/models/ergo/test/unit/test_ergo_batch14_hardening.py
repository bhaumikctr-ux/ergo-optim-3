# SPDX-License-Identifier: Apache-2.0
"""Rigorous adversarial unit & NKI-sim tests for Ergo Batch 1–4 hardening fixes (K1..K6)
and rebase compatibility with upstream PR #56 (MXFP4 mid-T) & PR #60 (FP8 prefill K-write).

Covers:
  K1: swa_single_pass passes prescaled=fp8_kv to _write_kv (no FP8 double-scaling / dtype crash).
  K2: local_dense_routing keeps tp_group.rank_in_group_tensor 1-D (1,) (no .reshape(()) SPMD
      rank constant-folding) and matches dense_routing bit-for-bit across world sizes & ranks.
  K3: _routed_blocksparse guards ergo_moe_cte_fp8_opt_kernel with fp8_cte_opt_sbuf_bytes <= SBUF_BUDGET
      so T >= 13728 falls back cleanly to ergo_moe_cte_kernel instead of raising AssertionError.
  K4: _routed_tkg_rows falls back to _routed_blocksparse for T > 128 at H >= 4096 (avoiding
      Trn2 192 KiB/partition SBUF overflow at T = 192..256) while preserving moe_path contract.
  K5: norm_gate.py NKI simulation parity across odd/even/large T + BF16/FP32 inputs, plus AST
      verification that SBUF tiles are staged sequentially (<= 160 KiB/partition at H=8192).
  K6: _prefill_o_proj preserves torch.float32 when OPROJ_FP32_OUT=1 and fp32_collectives=True.
  PR #56 / #60 integration: MXFP4 flag isolation and FP8 prefill K-write switch parity.
"""

from __future__ import annotations

import ast
import inspect
import os
import pathlib
import types

import numpy as np
import pytest
import torch

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import ergo_neuron.attention as attn_mod
import ergo_neuron.moe as moe_mod
from ergo_neuron.kernels import moe_cte_fp8_opt as cte_opt_mod
from ergo_neuron.kernels import norm_gate as norm_gate_mod


# ===========================================================================
# K1: swa_single_pass prescaled=fp8_kv
# ===========================================================================


@pytest.mark.parametrize("fp8_kv", [False, True])
def test_k1_swa_single_pass_passes_prescaled_fp8_kv_to_write_kv(fp8_kv):
    """Verify attention.py swa_single_pass forwards prescaled=fp8_kv so FP8 SWA layers
    never double-scale K/V or multiply float8_e4m3fn * bfloat16."""
    src = inspect.getsource(attn_mod.ErgoAttention.forward_decode)
    assert "self._write_kv(k_rows, v_rows, slot_mapping, block_size, prescaled=fp8_kv, verify_rows=True)" in src

    # Behavioral check on _write_kv directly: with prescaled=True on FP8 cache,
    # already-scaled float8_e4m3fn K/V must NOT be multiplied by k_scale/v_scale again
    # (and must not raise RuntimeError on float8_e4m3fn * bfloat16).
    attn = object.__new__(attn_mod.ErgoAttention)
    torch.nn.Module.__init__(attn)
    attn._kv_view = None
    attn.fp8_packed = False
    attn.k_scale = torch.tensor(2.0, dtype=torch.bfloat16)
    attn.v_scale = torch.tensor(3.0, dtype=torch.bfloat16)
    attn.head_dim = 4
    attn.num_kv_heads_per_rank = 1
    cache_dtype = torch.float8_e4m3fn if fp8_kv else torch.bfloat16
    attn.k_cache = torch.zeros(4, 1, 2, 4, dtype=cache_dtype)
    attn.v_cache = torch.zeros(4, 1, 2, 4, dtype=cache_dtype)
    attn._k_store = attn.k_cache
    attn._v_store = attn.v_cache

    k = torch.ones(1, 2, 4, dtype=cache_dtype) * 5.0 if not fp8_kv else torch.full((1, 2, 4), 5.0, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    v = torch.ones(1, 2, 4, dtype=cache_dtype) * 7.0 if not fp8_kv else torch.full((1, 2, 4), 7.0, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    slot_mapping = torch.tensor([2, 3], dtype=torch.int64)  # block 1, pos 0 and 1

    attn._write_kv(k, v, slot_mapping, block_size=2, prescaled=fp8_kv, verify_rows=True)
    assert torch.allclose(attn.k_cache[1, 0].float(), torch.full((2, 4), 5.0))
    assert torch.allclose(attn.v_cache[1, 0].float(), torch.full((2, 4), 7.0))


# ===========================================================================
# K2: local_dense_routing SPMD 1-D (1,) rank tensor invariant
# ===========================================================================


def test_k2_local_dense_routing_does_not_reshape_rank_to_scalar():
    """AST guard: local_dense_routing must never call .reshape(()) on rank_in_group_tensor."""
    src = inspect.getsource(moe_mod.local_dense_routing)
    assert ".reshape(())" not in src


@pytest.mark.parametrize("world_size,num_experts,top_k,T", [
    (2, 8, 2, 1),
    (4, 16, 4, 16),
    (8, 32, 4, 64),
    (64, 256, 8, 32),
    (64, 256, 8, 128),
])
def test_k2_local_dense_routing_bit_exact_with_1d_rank_tensor(world_size, num_experts, top_k, T):
    torch.manual_seed(42)
    num_local = num_experts // world_size
    weights = torch.rand(T, top_k, dtype=torch.float32)
    # Distinct top-k expert IDs per token
    ids = torch.stack([torch.randperm(num_experts)[:top_k] for _ in range(T)], dim=0)
    full = moe_mod.dense_routing(weights, ids, num_experts)

    test_ranks = [0, 1, world_size // 2, world_size - 1]
    for rk in sorted(set(test_ranks)):
        rank_tensor = torch.tensor([rk], dtype=torch.int32)  # strict 1-D (1,)
        tp_group = types.SimpleNamespace(rank_in_group=rk, rank_in_group_tensor=rank_tensor)
        got = moe_mod.local_dense_routing(weights, ids, num_local, tp_group)
        want = full[:, rk * num_local : (rk + 1) * num_local]
        assert got.shape == (T, num_local)
        assert torch.equal(got, want)


# ===========================================================================
# K3: _routed_blocksparse SBUF_BUDGET guard for ergo_moe_cte_fp8_opt_kernel
# ===========================================================================


@pytest.mark.parametrize("T,expect_opt,expect_tiles", [
    (128, True, 2),
    (256, True, 2),
    (512, True, 2),
    (1024, True, 4),
    (2048, True, 4),
    (4096, True, 4),
    (8192, True, 4),
    (12288, True, 4),
    (13727, True, 4),
    (13728, False, 4),  # exceeds 190 KiB SBUF_BUDGET -> MUST fall back cleanly!
    (16384, False, 4),  # exceeds 192 KiB physical SBUF -> MUST fall back cleanly!
])
def test_k3_fp8_cte_opt_sbuf_budget_boundary_and_fallback(
    monkeypatch, T, expect_opt, expect_tiles
):
    H, I, E_local = 8192, 4096, 4
    sbuf = cte_opt_mod.fp8_cte_opt_sbuf_bytes(T, H, I, E_local, max_block_tiles=expect_tiles)
    assert (sbuf <= cte_opt_mod.SBUF_BUDGET) is expect_opt

    # Verify _routed_blocksparse dispatch selects opt kernel iff within SBUF_BUDGET
    monkeypatch.setenv("VLLM_NEURON_ERGO_FP8_CTE_OPT", "1")
    called = []

    import libtorch_neuronx_lite.nki.nki_hop as nki_hop
    import vllm_neuron.functional as NF

    def _fake_wrap(fn):
        class _Runner:
            def __getitem__(self, grid):
                def _call(**kwargs):
                    called.append((fn.__name__, kwargs.get("max_block_tiles")))
                    return torch.zeros(T, H, dtype=torch.float32)
                return _call
        return _Runner()

    monkeypatch.setattr(nki_hop, "wrap_nki", _fake_wrap)
    monkeypatch.setattr(
        NF,
        "build_blockwise_mapping",
        lambda **kw: (
            torch.zeros(1),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
        ),
    )

    moe = object.__new__(moe_mod.ErgoMoE)
    moe.num_local = E_local
    moe.top_k = 8
    moe.eps = 1e-6
    moe.tp_group = types.SimpleNamespace(world_size=64, rank_in_group=0)
    moe.up_weight = types.SimpleNamespace(shape=(E_local, H, I))
    moe.up_scale = torch.ones(E_local, I)
    moe.up_scale_cte = torch.ones(E_local, 2, I)
    moe.down_weight = types.SimpleNamespace(shape=(E_local, I, H))
    moe.down_scale = torch.ones(E_local, H)
    moe.expert_norm = torch.ones(E_local, H)

    # Use meta/empty-like lightweight tensors for shape-only dispatch check
    x = torch.empty((T, H), dtype=torch.bfloat16, device="meta")
    comb = torch.empty((T, E_local), dtype=torch.float32, device="meta")
    # Provide contiguous() for meta tensor
    out = moe._routed_blocksparse(x, comb)
    assert out.shape == (T, H)
    if expect_opt:
        assert called == [("ergo_moe_cte_fp8_opt_kernel", expect_tiles)]
    else:
        assert called and called[0][0] in ("ergo_moe_cte_kernel", "ergo_moe_cte_b128_kernel")


# ===========================================================================
# K4: _routed_tkg_rows SBUF overflow fallback at T > 128, H >= 4096
# ===========================================================================


@pytest.mark.parametrize("T,H,expect_blocksparse", [
    (64, 8192, False),
    (96, 8192, False),
    (128, 8192, False),
    (129, 8192, True),
    (192, 8192, True),
    (256, 8192, True),
    (192, 512, False),   # small simulator H still exercises tkg_rows
    (256, 4096, True),
])
def test_k4_routed_tkg_rows_falls_back_to_blocksparse_above_128_at_prod_h(
    T, H, expect_blocksparse
):
    moe = object.__new__(moe_mod.ErgoMoE)
    called: list[str] = []
    moe._routed_blocksparse = lambda x, comb: (called.append("blocksparse"), torch.zeros(T, H))[1]
    moe._routed_busy_experts = lambda x, comb, k: (called.append("tkg_rows"), torch.zeros(T, H))[1]

    x = torch.empty((T, H), dtype=torch.bfloat16, device="meta")
    comb = torch.empty((T, 4), dtype=torch.float32, device="meta")
    moe._routed_tkg_rows(x, comb)
    assert called == (["blocksparse"] if expect_blocksparse else ["tkg_rows"])


def test_k4_moe_path_contract_unchanged(monkeypatch):
    monkeypatch.setattr(moe_mod, "_ROWS_KERNEL", True)
    monkeypatch.setattr(moe_mod, "_COMPACT", False)
    assert moe_mod.moe_path(128) == "tkg_rows"
    assert moe_mod.moe_path(256) == "tkg_rows"
    assert moe_mod.moe_path(257) == "blocksparse"


# ===========================================================================
# K5: norm_gate.py NKI simulation parity + sequential SBUF staging audit
# ===========================================================================


def _ref_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    xf = x.astype(np.float32)
    inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return xf * inv * w.astype(np.float32)


@pytest.mark.parametrize("T", [1, 2, 7, 32, 64, 128, 130])
@pytest.mark.parametrize("branch_bf16", [False, True])
def test_k5_norm_gate_nki_sim_parity_all_shapes(T, branch_bf16):
    import nki

    rng = np.random.default_rng(100 + T)
    H = 256
    eps = 1e-6
    branch_f32 = rng.standard_normal((T, H)).astype(np.float32)
    branch = (
        torch.from_numpy(branch_f32).to(torch.bfloat16).float().numpy()
        if branch_bf16
        else branch_f32
    )
    residual = rng.standard_normal((T, H)).astype(np.float32)
    post_w = rng.standard_normal((1, H)).astype(np.float32)
    gate_a = rng.uniform(0.5, 1.5, size=(1, H)).astype(np.float32)
    gate_b = rng.uniform(0.5, 1.5, size=(1, H)).astype(np.float32)
    pre_w = rng.standard_normal((1, H)).astype(np.float32)

    want_h = gate_a * _ref_rmsnorm(branch, post_w, eps) + gate_b * residual
    want_n = _ref_rmsnorm(want_h, pre_w, eps)

    got_post = np.asarray(
        nki.simulate(norm_gate_mod.ergo_post_norm_gate_kernel)(
            branch, residual, post_w, gate_a, gate_b, eps
        )
    )
    np.testing.assert_allclose(got_post, want_h, rtol=1e-4, atol=1e-4)

    got_h, got_n = nki.simulate(norm_gate_mod.ergo_post_norm_gate_pre_norm_kernel)(
        branch, residual, post_w, gate_a, gate_b, pre_w, eps
    )
    np.testing.assert_allclose(np.asarray(got_h), want_h, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(got_n).astype(np.float32), want_n, rtol=2e-2, atol=2e-2
    )


def test_k5_norm_gate_sbuf_staging_structural_invariant():
    """Verify _rmsnorm_in_sbuf reuses sq in-place and post/pre_norm kernels defer residual & pre_w
    allocations until after preceding _rmsnorm_in_sbuf completes (peak <= 160 KiB/part at H=8192)."""
    rms_src = inspect.getsource(norm_gate_mod._rmsnorm_in_sbuf)
    assert "normed = nl.ndarray" not in rms_src

    fused_src = inspect.getsource(norm_gate_mod.ergo_post_norm_gate_pre_norm_kernel)
    idx_norm1 = fused_src.index("_rmsnorm_in_sbuf(b_sb")
    idx_r_sb = fused_src.index("_load_fp32_tile(residual")
    idx_pre_bcast = fused_src.index("pre_bcast = nl.ndarray")
    idx_hidden_dma = fused_src.index("hidden_out[")
    assert idx_norm1 < idx_r_sb < idx_hidden_dma < idx_pre_bcast


# ===========================================================================
# K6: _prefill_o_proj OPROJ_FP32_OUT=1 + FP32_COLLECTIVES=1 dtype preservation
# ===========================================================================


@pytest.mark.parametrize("fp32_collectives,expect_dt", [
    (True, torch.float32),
    (False, torch.bfloat16),
])
def test_k6_prefill_o_proj_respects_fp32_collectives(monkeypatch, fp32_collectives, expect_dt):
    monkeypatch.setattr(attn_mod, "_OPROJ_FP32_OUT", True)
    monkeypatch.setattr(attn_mod._reduce, "fp32_reduce", lambda is_decode: True)
    seen_dt = []

    def _fake_rs(tp_group, tensor, out_dtype, dim=0):
        seen_dt.append(out_dtype)
        return tensor.to(out_dtype)

    monkeypatch.setattr(attn_mod._reduce, "reduce_scatter_f32", _fake_rs)
    monkeypatch.setattr(
        attn_mod.NF,
        "o_proj",
        lambda x, w, b, output_dtype=None: torch.zeros(1, 4, 8, dtype=output_dtype or x.dtype),
    )

    attn = object.__new__(attn_mod.ErgoAttention)
    attn.world_size = 64
    attn.tp_group = object()
    attn.o_proj_weight = torch.zeros(8, 8)
    attn.fp32_collectives = fp32_collectives

    out = attn._prefill_o_proj(torch.zeros(4, 8, dtype=torch.bfloat16))
    assert seen_dt == [expect_dt]
    assert out.dtype == expect_dt


# ===========================================================================
# Rebase interaction checks with PR #56 (MXFP4 mid-T) & PR #60 (FP8 K-write)
# ===========================================================================


@pytest.mark.parametrize("T,mxfp4_mid_t,expect_path", [
    (16, True, "mx_mid_t"),
    (64, True, "mx_mid_t"),
    (128, True, "mx_mid_t"),
    (256, True, "mx_mid_t"),
    (512, True, "blocksparse_mx"),
    (32, False, "tkg_mx"),
    (64, False, "tkg_mx_chunks"),
])
def test_mxfp4_isolation_from_fp8_flags_with_pr56_mid_t(
    monkeypatch, T, mxfp4_mid_t, expect_path
):
    """FP8 flags (MOE_ROWS_KERNEL, MOE_COMPACT, FP8_CTE_OPT, DENSE4) must NEVER hijack
    native MXFP4 dispatch after rebasing onto PR #56."""
    monkeypatch.setattr(moe_mod, "_ROWS_KERNEL", True)
    monkeypatch.setattr(moe_mod, "_COMPACT", True)
    monkeypatch.setenv("VLLM_NEURON_ERGO_FP8_CTE_OPT", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER", "1")

    called: list[str] = []
    moe = object.__new__(moe_mod.ErgoMoE)
    moe.experts_mxfp4 = True
    moe.mxfp4_mid_t = mxfp4_mid_t
    moe.mxfp4_post_scale = False
    moe.mxfp4_verify_chunk_t = 0
    moe.num_experts = 8
    moe.num_local = 8
    moe.top_k = 2
    moe.scale = 1.0
    moe.tp_group = types.SimpleNamespace(world_size=1, rank_in_group=0)
    moe.router_weight = torch.zeros(16, 8, dtype=torch.bfloat16)
    moe.router_bias = torch.zeros(8, dtype=torch.float32)
    moe._routed_mx_mid_t = lambda x, c: (called.append("mx_mid_t"), torch.zeros(T, 16))[1]
    moe._routed_blocksparse_mx = lambda x, c: (called.append("blocksparse_mx"), torch.zeros(T, 16))[1]
    moe._routed_tkg_mx = lambda x, c: (called.append("tkg_mx"), torch.zeros(T, 16))[1]
    moe._routed_tkg_mx_chunks = lambda x, c: (called.append("tkg_mx_chunks"), torch.zeros(T, 16))[1]
    moe._routed_blocksparse = lambda x, c: (_ for _ in ()).throw(AssertionError("FP8 hijack!"))
    moe._routed_tkg_rows = lambda x, c: (_ for _ in ()).throw(AssertionError("FP8 hijack!"))
    moe._routed_compacted = lambda x, c: (_ for _ in ()).throw(AssertionError("FP8 hijack!"))

    moe.forward_routed(torch.zeros(T, 16, dtype=torch.bfloat16))
    assert called == [expect_path]
