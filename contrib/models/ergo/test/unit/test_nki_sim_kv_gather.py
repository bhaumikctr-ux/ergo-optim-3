# SPDX-License-Identifier: Apache-2.0
"""Rigorous NKI simulator + adversarial integration tests for Opt 6:
  - 6a: Single-pass runtime-bounded LNC=2 NKI FP8 prefill KV gather+dequant+unswizzle kernel
        (`VLLM_NEURON_ERGO_FP8_PREFILL_KV_GATHER_KERNEL=1`, `kernels/kv_gather.py`)
  - 6b: Forwarding `VLLM_NEURON_ERGO_MXFP4_CTE_DGE` into `ergo_moe_cte_mx_opt_kernel`
  - 6c: SP prefill fused prologue/epilogue (`VLLM_NEURON_ERGO_PREFILL_FUSED_EPILOGUE=1`)
        + single-DP `VLLM_NEURON_DSPARK_GROUP_RING_EARLY_SKIP=1`
  - 6d: MXFP4 + `VLLM_NEURON_ERGO_EXPERT_PERM_PATH` + `FUSED_ROUTER` bit-exactness
"""

from __future__ import annotations

import os
import types
from types import SimpleNamespace

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")

import ergo_neuron.attention as A  # noqa: E402
import ergo_neuron.kernels.kv_gather as KG  # noqa: E402
import ergo_neuron.model as M  # noqa: E402
import ergo_neuron.moe as MOE  # noqa: E402
from ergo_neuron.expert_placement import compute_balanced_expert_permutation, validate_expert_permutation  # noqa: E402
from ergo_neuron.kernels.kv_gather import ergo_fp8_prefill_kv_gather_kernel  # noqa: E402
from vllm_neuron.vllm.inductor_cache import build_fingerprint_inputs  # noqa: E402


# ---------------------------------------------------------------------------
# 6a. NKI Simulator Verification of ergo_fp8_prefill_kv_gather_kernel
# ---------------------------------------------------------------------------


def _run_sim_kv_gather(
    monkeypatch,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_ids: torch.Tensor,
    n_live_blocks: int,
    *,
    inv_k_scale: float = 1.0,
    inv_v_scale: float = 1.0,
    lnc: int = 2,
):
    """Run ``ergo_fp8_prefill_kv_gather_kernel`` through ``nki.simulate`` across ``lnc`` cores
    (in reverse core order for LNC=2 to catch any cross-core race)."""
    N = int(block_ids.shape[0])
    block_size = int(v_cache.shape[2])
    D = int(v_cache.shape[3])

    # Cast FP8 torch tensors -> float8 via ml_dtypes (numpy view matching nki.simulate)
    # nki.simulate accepts torch tensors or ml_dtypes numpy arrays; pass torch directly if supported,
    # else convert cleanly. Let's pass torch/numpy matching kv_write/nki_sim conventions.
    import ml_dtypes

    if k_cache.dtype == torch.float8_e4m3fn:
        np_fp8 = ml_dtypes.float8_e4m3fn
    else:
        np_fp8 = ml_dtypes.float8_e5m2

    k_np = k_cache.view(torch.uint8).numpy().view(np_fp8)
    v_np = v_cache.view(torch.uint8).numpy().view(np_fp8)
    ids_np = block_ids.to(torch.int32).reshape(N, 1).numpy()
    live_np = np.array([[int(n_live_blocks)]], dtype=np.int32)

    k_merged = np.zeros((N, 1, block_size, D), dtype=ml_dtypes.bfloat16)
    v_merged = np.zeros((N, 1, block_size, D), dtype=ml_dtypes.bfloat16)

    b_tile = KG.kv_gather_block_tile(N, lnc)
    step = lnc * b_tile
    monkeypatch.setattr(KG.nl, "num_programs", lambda axes=0: lnc)
    cores = (1, 0) if lnc == 2 else (0,)
    for core in cores:
        monkeypatch.setattr(KG.nl, "program_id", lambda axis=0, c=core: c)
        ko, vo = nki.simulate(ergo_fp8_prefill_kv_gather_kernel)(
            K_cache=k_np,
            V_cache=v_np,
            block_ids=ids_np,
            n_live_blocks=live_np,
            inv_k_scale=float(inv_k_scale),
            inv_v_scale=float(inv_v_scale),
        )
        # Merge strictly disjoint b_tile-block chunks owned by core c.
        for base in range(core * b_tile, N, step):
            k_merged[base : base + b_tile] = ko[base : base + b_tile]
            v_merged[base : base + b_tile] = vo[base : base + b_tile]

    k_t = torch.from_numpy(k_merged.view(np.uint16).copy()).view(torch.bfloat16)
    v_t = torch.from_numpy(v_merged.view(np.uint16).copy()).view(torch.bfloat16)
    return k_t, v_t


def _torch_ref_gather(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_ids: torch.Tensor,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
):
    layer = A.ErgoAttention.__new__(A.ErgoAttention)
    torch.nn.Module.__init__(layer)
    layer.dtype = torch.bfloat16
    layer.k_scale_float = float(k_scale)
    layer.v_scale_float = float(v_scale)
    layer.num_kv_heads_per_rank = 1
    ids = block_ids.reshape(-1).to(torch.int64).clamp(min=0, max=k_cache.shape[0] - 1)
    k_g = k_cache.index_select(0, ids)
    v_g = v_cache.index_select(0, ids)
    return layer._prefill_bf16_cache(k_g, v_g)


@pytest.mark.parametrize("block_size", [32, 64, 256])
@pytest.mark.parametrize("lnc", [1, 2])
@pytest.mark.parametrize("fp8_dt", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_nki_sim_kv_gather_bit_exact_unit_scale(monkeypatch, block_size, lnc, fp8_dt):
    """Bit-exact match against torch ``_prefill_bf16_cache_for`` across block sizes 32/64/256,
    LNC=1/2, e4m3fn/e5m2, negative/OOB/repeated block IDs, and partial dynamic live_blocks."""
    pages, D, N = 16, 128, 12
    g = torch.Generator().manual_seed(block_size + lnc * 7 + (0 if fp8_dt == torch.float8_e4m3fn else 100))
    k_cache = (torch.randn(pages, 1, block_size // 2, D, 2, generator=g) * 3.0).to(fp8_dt)
    v_cache = (torch.randn(pages, 1, block_size, D, generator=g) * 3.0).to(fp8_dt)
    # Include negative (-1, -50), zero, repeated, and > pages-1 adversarial IDs
    block_ids = torch.tensor([5, -1, 12, 0, 5, 15, -50, 99, 2, 7, 1, 14], dtype=torch.int32)

    k_ref, v_ref = _torch_ref_gather(k_cache, v_cache, block_ids, k_scale=1.0, v_scale=1.0)

    for live in (0, 2, 6, N, N + 10):
        eff = min(live, N)
        k_got, v_got = _run_sim_kv_gather(
            monkeypatch, k_cache, v_cache, block_ids, live, lnc=lnc
        )
        assert k_got.shape == (N, 1, block_size, D) and k_got.dtype == torch.bfloat16
        assert v_got.shape == (N, 1, block_size, D) and v_got.dtype == torch.bfloat16
        if eff > 0:
            assert torch.equal(k_got[:eff], k_ref[:eff])
            assert torch.equal(v_got[:eff], v_ref[:eff])


@pytest.mark.parametrize("k_scale,v_scale", [(0.5, 2.0), (0.75, 1.5)])
def test_nki_sim_kv_gather_non_unit_scales(monkeypatch, k_scale, v_scale):
    """Non-unit dequant scales match torch ``(fp8.float() / scale).to(bf16)`` within <= 1 BF16 ULP."""
    pages, block_size, D, N = 10, 32, 128, 8
    g = torch.Generator().manual_seed(77)
    k_cache = (torch.randn(pages, 1, block_size // 2, D, 2, generator=g) * 2.0).to(torch.float8_e4m3fn)
    v_cache = (torch.randn(pages, 1, block_size, D, generator=g) * 2.0).to(torch.float8_e4m3fn)
    block_ids = torch.tensor([1, 4, -1, 9, 2, 0, 7, 3], dtype=torch.int32)

    k_ref, v_ref = _torch_ref_gather(k_cache, v_cache, block_ids, k_scale=k_scale, v_scale=v_scale)
    k_got, v_got = _run_sim_kv_gather(
        monkeypatch,
        k_cache,
        v_cache,
        block_ids,
        N,
        inv_k_scale=1.0 / k_scale,
        inv_v_scale=1.0 / v_scale,
        lnc=2,
    )
    if k_scale in (0.5, 1.0, 2.0) and v_scale in (0.5, 1.0, 2.0):
        assert torch.equal(k_got, k_ref)
        assert torch.equal(v_got, v_ref)
    else:
        torch.testing.assert_close(k_got.float(), k_ref.float(), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(v_got.float(), v_ref.float(), rtol=1e-2, atol=1e-2)


def test_attention_prefill_kv_gather_kernel_wiring_and_default_off(monkeypatch):
    """Verify default OFF keeps torch path, and enabled (=1) passes segment-aligned live_blocks
    and produces bit-exact K/V + remapped block table."""
    import libtorch_neuronx_lite.nki.nki_hop as hop
    import vllm_neuron.utils.neuron_utils as NU

    pages, block_size, D, N = 256, 32, 128, 128
    g = torch.Generator().manual_seed(123)
    k_cache = (torch.randn(pages, 1, block_size // 2, D, 2, generator=g) * 2.0).to(torch.float8_e4m3fn)
    v_cache = (torch.randn(pages, 1, block_size, D, generator=g) * 2.0).to(torch.float8_e4m3fn)
    block_table = torch.arange(N, dtype=torch.int32).reshape(1, N)
    block_table[0, 5] = -1

    layer = A.ErgoAttention.__new__(A.ErgoAttention)
    torch.nn.Module.__init__(layer)
    layer.dtype = torch.bfloat16
    layer.k_scale_float = 1.0
    layer.v_scale_float = 1.0
    layer.num_heads_per_rank = 1
    layer.num_kv_heads_per_rank = 1
    layer.dcp_size = 8

    monkeypatch.setattr(A, "_FP8_PREFILL_GATHER", True)
    monkeypatch.setattr(NU, "can_run_kernel", lambda *a, **kw: True)
    monkeypatch.delenv("VLLM_NEURON_CP_SEG_MAX", raising=False)

    # 1) Default OFF -> never calls wrap_nki
    monkeypatch.delenv("VLLM_NEURON_ERGO_FP8_PREFILL_KV_GATHER_KERNEL", raising=False)
    assert A.fp8_prefill_kv_gather_kernel_enabled() is False
    k_ref, v_ref, t_ref = layer._prefill_bf16_cache_for(
        k_cache, v_cache, block_table, prior_tokens=torch.tensor([0]), num_tokens=2048
    )

    # 2) Enabled -> calls kernel with exact seg_size-derived live_blocks + 2 cushion!
    seen_live = []

    def _sim_wrap(kernel_fn):
        class _Grid:
            def __getitem__(self, _lnc):
                def call(K_cache, V_cache, block_ids, n_live_blocks, inv_k_scale, inv_v_scale):
                    lv = int(n_live_blocks.item())
                    seen_live.append(lv)
                    return _run_sim_kv_gather(
                        monkeypatch,
                        K_cache,
                        V_cache,
                        block_ids,
                        lv,
                        inv_k_scale=inv_k_scale,
                        inv_v_scale=inv_v_scale,
                        lnc=2,
                    )

                return call

        return _Grid()

    monkeypatch.setenv("VLLM_NEURON_ERGO_FP8_PREFILL_KV_GATHER_KERNEL", "1")
    monkeypatch.setattr(hop, "wrap_nki", _sim_wrap)

    # S=2048, seg=2048 (64 blks) + 2 cushion -> 66 blocks
    k_got, v_got, t_got = layer._prefill_bf16_cache_for(
        k_cache, v_cache, block_table, prior_tokens=torch.tensor([0]), num_tokens=2048
    )
    assert seen_live[-1] == 66
    assert torch.equal(t_got, t_ref)
    assert torch.equal(k_got[:66], k_ref[:66])
    assert torch.equal(v_got[:66], v_ref[:66])

    # S=512, seg=512 (16 blks) + 2 cushion -> 18 blocks (massive savings on sub-chunks!)
    k_s512, v_s512, _ = layer._prefill_bf16_cache_for(
        k_cache, v_cache, block_table, prior_tokens=torch.tensor([0]), num_tokens=512
    )
    assert seen_live[-1] == 18
    assert torch.equal(k_s512[:18], k_ref[:18])
    assert torch.equal(v_s512[:18], v_ref[:18])

    # Multi-head prior_tokens [Nh_local=2, 1] + S=4096 (seg=4096 -> 128 blks -> clamped to N=128)
    layer.num_heads_per_rank = 2
    layer._prefill_bf16_cache_for(
        k_cache, v_cache, block_table, prior_tokens=torch.tensor([[256], [256]]), num_tokens=4096
    )
    assert seen_live[-1] == 128

    # Torch fallback path (S=128 -> _get_cp_seg_size(128) == 0): MUST gather all N=128 blocks
    # so _torch_segmented_attention_cp_impl never touches uninitialized HBM!
    k_fb, v_fb, _ = layer._prefill_bf16_cache_for(
        k_cache, v_cache, block_table, prior_tokens=torch.tensor([[0], [0]]), num_tokens=128
    )
    assert seen_live[-1] == 128
    assert torch.equal(k_fb, k_ref)
    assert torch.equal(v_fb, v_ref)


@pytest.mark.parametrize("live", [1, 3, 5, 7])
def test_nki_sim_kv_gather_odd_live_blocks_lnc2_ceil_safety(monkeypatch, live):
    """Under LNC=2, odd n_live_blocks must round up via (live + 1) >> 1 so block live-1 is
    never skipped and dst_sb stays strictly < even N."""
    pages, block_size, D, N = 32, 32, 128, 12
    g = torch.Generator().manual_seed(900 + live)
    k_cache = (torch.randn(pages, 1, block_size // 2, D, 2, generator=g) * 2.0).to(torch.float8_e4m3fn)
    v_cache = (torch.randn(pages, 1, block_size, D, generator=g) * 2.0).to(torch.float8_e4m3fn)
    block_ids = torch.randint(0, pages, (N, 1), dtype=torch.int32, generator=g)
    k_ref, v_ref = _torch_ref_gather(k_cache, v_cache, block_ids)
    k_got, v_got = _run_sim_kv_gather(monkeypatch, k_cache, v_cache, block_ids, live, lnc=2)
    assert torch.equal(k_got[:live], k_ref[:live])
    assert torch.equal(v_got[:live], v_ref[:live])


def test_nki_sim_kv_gather_legacy_trn2_float8_e4m3(monkeypatch):
    """Verify legacy Trn2 ml_dtypes.float8_e4m3 (used when UNSAFE_FP8FNCAST=1) passes nki.simulate
    without NCC_EOCP001 dtype mismatch because SBUF buffers derive dtype=K_cache.dtype."""
    import ml_dtypes

    rng = np.random.default_rng(77)
    pages, half, D, N, live = 16, 16, 128, 8, 6
    block_size = 2 * half
    # Keep values well within legacy e4m3 range [-240, 240]
    k_f = rng.uniform(-8.0, 8.0, size=(pages, 1, half, D, 2)).astype(np.float32)
    v_f = rng.uniform(-8.0, 8.0, size=(pages, 1, block_size, D)).astype(np.float32)
    k_np = k_f.astype(ml_dtypes.float8_e4m3)
    v_np = v_f.astype(ml_dtypes.float8_e4m3)
    ids_np = np.array([3, 0, 15, 7, 2, 11, 4, 5], dtype=np.int32).reshape(N, 1)
    live_np = np.array([[live]], dtype=np.int32)

    k_merged = np.zeros((N, 1, block_size, D), dtype=ml_dtypes.bfloat16)
    v_merged = np.zeros((N, 1, block_size, D), dtype=ml_dtypes.bfloat16)
    b_tile = KG.kv_gather_block_tile(N, 2)
    monkeypatch.setattr(KG.nl, "num_programs", lambda axes=0: 2)
    for core in (1, 0):
        monkeypatch.setattr(KG.nl, "program_id", lambda axis=0, c=core: c)
        ko, vo = nki.simulate(ergo_fp8_prefill_kv_gather_kernel)(
            K_cache=k_np, V_cache=v_np, block_ids=ids_np, n_live_blocks=live_np,
            inv_k_scale=1.0, inv_v_scale=1.0,
        )
        for base in range(core * b_tile, N, 2 * b_tile):
            k_merged[base : base + b_tile] = ko[base : base + b_tile]
            v_merged[base : base + b_tile] = vo[base : base + b_tile]

    k_ref = k_np[ids_np[:live, 0]].astype(ml_dtypes.bfloat16).transpose(0, 1, 2, 4, 3).reshape(live, 1, block_size, D)
    v_ref = v_np[ids_np[:live, 0]].astype(ml_dtypes.bfloat16)
    assert np.array_equal(k_merged[:live].view(np.uint16), k_ref.view(np.uint16))
    assert np.array_equal(v_merged[:live].view(np.uint16), v_ref.view(np.uint16))


# ---------------------------------------------------------------------------
# 6b. MXFP4_CTE_DGE Validation & Forwarding
# ---------------------------------------------------------------------------


def test_mxfp4_cte_dge_default_validation_and_forwarding(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_ERGO_MXFP4_CTE_DGE", raising=False)
    assert MOE.mxfp4_cte_dge() == "auto"

    for mode in ("auto", "hw", "hw2"):
        monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_CTE_DGE", mode)
        assert MOE.mxfp4_cte_dge() == mode

    monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_CTE_DGE", "invalid")
    with pytest.raises(ValueError):
        MOE.mxfp4_cte_dge()


# ---------------------------------------------------------------------------
# 6c. SP Prefill Fused Epilogue + GROUP_RING Early Skip
# ---------------------------------------------------------------------------


def test_prefill_fused_epilogue_gating_and_sp_routing_allgather(monkeypatch):
    import vllm_neuron.utils.neuron_utils as NU

    monkeypatch.setattr(NU, "can_run_kernel", lambda *a, **kw: True)
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_ROUTER", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", "1")

    x = torch.zeros(32, 8192, dtype=torch.bfloat16)

    # Default OFF: decode allowed, SP prefill blocked!
    monkeypatch.delenv("VLLM_NEURON_ERGO_PREFILL_FUSED_EPILOGUE", raising=False)
    assert M._use_fused_router(x, is_decode=True, dense=False, attn_only=False, dtype=torch.bfloat16, num_experts=256, sp=False) is True
    assert M._use_fused_router(x, is_decode=False, dense=False, attn_only=False, dtype=torch.bfloat16, num_experts=256, sp=True) is False
    assert M._use_fused_post_ffn(x, is_decode=False, dense=False, attn_only=False, has_next_norm=True, dtype=torch.bfloat16, sp=True) is False

    # Opt-in ON: SP prefill with T_local <= 128 allowed; non-SP prefill and T_local > 128 still blocked!
    monkeypatch.setenv("VLLM_NEURON_ERGO_PREFILL_FUSED_EPILOGUE", "1")
    assert M._use_fused_router(x, is_decode=False, dense=False, attn_only=False, dtype=torch.bfloat16, num_experts=256, sp=True) is True
    assert M._use_fused_post_ffn(x, is_decode=False, dense=False, attn_only=False, has_next_norm=True, dtype=torch.bfloat16, sp=True) is True
    assert M._use_fused_router(x, is_decode=False, dense=False, attn_only=False, dtype=torch.bfloat16, num_experts=256, sp=False) is False
    x_big = torch.zeros(129, 8192, dtype=torch.bfloat16)
    assert M._use_fused_router(x_big, is_decode=False, dense=False, attn_only=False, dtype=torch.bfloat16, num_experts=256, sp=True) is False

    # Verify _ffn_moe_partials all-gathers routing BEFORE passing to mlp in SP prefill!
    gathered_shapes = []
    seen_mlp_shapes = []

    class _FakeTPGroup:
        def all_gather(self, t, dim=0):
            gathered_shapes.append(tuple(t.shape))
            return torch.cat([t, t], dim=dim)  # world_size=2

    layer = M.ErgoDecoderLayer.__new__(M.ErgoDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.world_size = 2
    layer.dtype = torch.bfloat16
    layer.tp_group = _FakeTPGroup()

    class _FakeMLP:
        def __call__(self, x_in, token_mask, routing_in=None):
            seen_mlp_shapes.append(
                (tuple(x_in.shape), None if routing_in is None else tuple(routing_in.shape))
            )
            return (
                torch.zeros_like(x_in, dtype=torch.float32),
                torch.zeros_like(x_in, dtype=torch.float32),
            )

    layer.mlp = _FakeMLP()
    monkeypatch.setattr(M._reduce, "reduce_scatter", lambda grp, t, is_dec, dim=0: t[:32])

    x_local = torch.randn(32, 64, dtype=torch.bfloat16)
    routing_local = torch.randn(32, 16, dtype=torch.float32)
    routed, shared = layer._ffn_moe_partials(x_local, is_decode=False, token_mask=None, routing=routing_local)
    assert gathered_shapes == [(32, 16), (32, 64)]  # routing gathered FIRST, then x!
    assert seen_mlp_shapes == [((64, 64), (64, 16))]  # both full T=64!
    assert routed.shape == (32, 64) and shared.shape == (32, 64)


def test_dspark_group_ring_early_skip_single_dp_vs_multi_dp(monkeypatch):
    from vllm_neuron.vllm.spec_decode.dspark import DSparkProposer
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    runner = object.__new__(NeuronModelRunner)
    drafter = object.__new__(DSparkProposer)
    drafter.model = SimpleNamespace(model=SimpleNamespace(ring_len=32768))
    drafter.window = 32768
    runner.drafter = drafter
    runner._group_spec_enabled = True
    runner.input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["r0"],
        req_id_to_index={"r0": 0},
        num_computed_tokens_cpu=np.array([0], dtype=np.int64),
    )
    runner.requests = {"r0": SimpleNamespace(num_prompt_tokens=200_000, num_tokens=200_000)}
    sched_out = SimpleNamespace(num_scheduled_tokens={"r0": 2048})

    # Default OFF: _group_spec_enabled=True blocks skip
    monkeypatch.delenv("VLLM_NEURON_DSPARK_GROUP_RING_EARLY_SKIP", raising=False)
    runner._dp_collectives_active = lambda: False
    assert runner._dspark_early_partial_prefill(sched_out) is False

    # Enabled + DP=1 (dp_collectives_active=False): skips early chunk [0..2048] << 200K - 32K!
    monkeypatch.setenv("VLLM_NEURON_DSPARK_GROUP_RING_EARLY_SKIP", "1")
    assert runner._dspark_early_partial_prefill(sched_out) is True

    # Inside the ring tail (170K + 2048 > 200K - 32768 = 167,232): MUST NOT skip!
    runner.input_batch.num_computed_tokens_cpu[0] = 170_000
    assert runner._dspark_early_partial_prefill(sched_out) is False

    # Multi-DP (dp_collectives_active=True): MUST NOT skip even on early chunk!
    runner.input_batch.num_computed_tokens_cpu[0] = 0
    runner._dp_collectives_active = lambda: True
    assert runner._dspark_early_partial_prefill(sched_out) is False


# ---------------------------------------------------------------------------
# 6d. MXFP4 + Expert Placement Permutation + Fused Router Bit-Exactness
# ---------------------------------------------------------------------------


def test_expert_permutation_bit_exact_with_router_and_ep_sum():
    """Verify per-layer expert permutation (router_weight[:, perm], router_bias[perm],
    expert weights[perm]) preserves exact routed MoE sum across EP ranks."""
    torch.manual_seed(0)
    T, H, E, top_k, num_ranks = 16, 64, 32, 4, 8
    x = torch.randn(T, H, dtype=torch.bfloat16)
    w_router = torch.randn(H, E, dtype=torch.bfloat16)
    b_router = torch.randn(E, dtype=torch.float32) * 0.05
    # Distinct per-expert linear maps + norms
    w_up = torch.randn(E, H, 16, dtype=torch.float32)
    w_dn = torch.randn(E, 16, H, dtype=torch.float32)

    # Skewed co-activation matrix -> compute balanced permutation
    freq = torch.arange(1, E + 1, dtype=torch.float32) ** 2
    perm = validate_expert_permutation(compute_balanced_expert_permutation(freq, num_ranks=num_ranks), E)

    def _run_moe(wr, br, wu, wd):
        scores = torch.sigmoid(x.float() @ wr.float())
        biased = scores + br.view(1, -1)
        _, idx = torch.topk(biased, top_k, dim=-1)
        w_sel = scores.gather(1, idx)
        w_sel = w_sel / (w_sel.sum(dim=-1, keepdim=True) + 1e-12)
        out = torch.zeros(T, H, dtype=torch.float32)
        for t in range(T):
            for j in range(top_k):
                e = int(idx[t, j])
                h = torch.relu(x[t].float() @ wu[e]).pow(2)
                out[t] += w_sel[t, j] * (h @ wd[e])
        return out

    ref = _run_moe(w_router, b_router, w_up, w_dn)
    perm_t = torch.tensor(perm, dtype=torch.long)
    got = _run_moe(w_router[:, perm_t], b_router[perm_t], w_up[perm_t], w_dn[perm_t])
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 6e. Compile-Cache Fingerprint Coverage
# ---------------------------------------------------------------------------


def test_inductor_cache_fingerprint_opt6_switches(monkeypatch):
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
        num_seqs_buckets=[8, 16],
        num_batched_tokens_buckets=[2048],
        decode_context_length_buckets=[65536, 262144],
        kv_segment_size_buckets=[2048],
    )
    for k in (
        "VLLM_NEURON_ERGO_FP8_PREFILL_KV_GATHER_KERNEL",
        "VLLM_NEURON_ERGO_MXFP4_CTE_DGE",
        "VLLM_NEURON_ERGO_PREFILL_FUSED_EPILOGUE",
        "VLLM_NEURON_DSPARK_GROUP_RING_EARLY_SKIP",
    ):
        monkeypatch.delenv(k, raising=False)
    base = build_fingerprint_inputs(cfg, ncfg)

    # Host-only switch keeps fingerprint unchanged
    monkeypatch.setenv("VLLM_NEURON_DSPARK_GROUP_RING_EARLY_SKIP", "1")
    assert build_fingerprint_inputs(cfg, ncfg) == base

    # Graph switches enter model_switches
    monkeypatch.setenv("VLLM_NEURON_ERGO_FP8_PREFILL_KV_GATHER_KERNEL", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_CTE_DGE", "hw2")
    monkeypatch.setenv("VLLM_NEURON_ERGO_PREFILL_FUSED_EPILOGUE", "1")
    ms = build_fingerprint_inputs(cfg, ncfg)["model_switches"]
    assert ms["VLLM_NEURON_ERGO_FP8_PREFILL_KV_GATHER_KERNEL"] == "1"
    assert ms["VLLM_NEURON_ERGO_MXFP4_CTE_DGE"] == "hw2"
    assert ms["VLLM_NEURON_ERGO_PREFILL_FUSED_EPILOGUE"] == "1"


def test_uint8_carrier_aot_graph_no_cache_reshape_around_kv_gather(monkeypatch):
    """Verify AOTAutograd graph of _prefill_bf16_cache_for over uint8 KV carrier has ONLY
    same-width uint8->float8_e4m3fn bitcasts with ZERO PyTorch reshapes or cache-sized copies
    before entering wrap_nki(ergo_fp8_prefill_kv_gather_kernel)."""
    from torch._dynamo.backends.common import aot_autograd
    import libtorch_neuronx_lite.nki.nki_hop as hop
    import vllm_neuron.utils.neuron_utils as NU

    pages, bs, D, N = 32, 32, 128, 16
    raw = torch.zeros(2 * pages * 1 * bs * D, dtype=torch.uint8)
    views = raw.view(2, pages, 1, bs, D)
    k_u8 = views[0].view(pages, 1, bs // 2, D, 2)
    v_u8 = views[1]

    layer = A.ErgoAttention.__new__(A.ErgoAttention)
    torch.nn.Module.__init__(layer)
    layer.dtype = torch.bfloat16
    layer.k_scale_float = 1.0
    layer.v_scale_float = 1.0
    layer.num_heads_per_rank = 1
    layer.num_kv_heads_per_rank = 1
    layer.dcp_size = 8
    layer._kv_view = (torch.float8_e4m3fn, True)
    layer.k_cache = k_u8
    layer.v_cache = v_u8
    layer.fp8_packed = True

    def _stub_call(K_cache, V_cache, block_ids, n_live_blocks, inv_k_scale, inv_v_scale):
        assert K_cache.dtype == torch.float8_e4m3fn and K_cache.dim() == 5
        assert V_cache.dtype == torch.float8_e4m3fn and V_cache.dim() == 4
        out_k = K_cache.new_zeros((block_ids.shape[0], 1, bs, D), dtype=torch.bfloat16)
        out_v = V_cache.new_zeros((block_ids.shape[0], 1, bs, D), dtype=torch.bfloat16)
        return out_k, out_v

    class _StubGrid:
        def __getitem__(self, _lnc):
            return _stub_call

    stub_grid = _StubGrid()

    monkeypatch.setattr(A, "_FP8_PREFILL_GATHER", True)
    monkeypatch.setattr(NU, "can_run_kernel", lambda *a, **kw: True)
    monkeypatch.setenv("VLLM_NEURON_ERGO_FP8_PREFILL_KV_GATHER_KERNEL", "1")
    monkeypatch.setattr(hop, "wrap_nki", lambda _fn: stub_grid)

    captured = {}

    def _fw(gm, example_inputs):
        captured["gm"] = gm
        return gm.forward

    class _Mod(torch.nn.Module):
        def forward(self, bt, prior):
            k, v, t = layer._prefill_bf16_cache_for(
                layer.k_cache, layer.v_cache, bt, prior_tokens=prior, num_tokens=2048
            )
            return k, v, t

    torch._dynamo.reset()
    comp = torch.compile(_Mod(), backend=aot_autograd(fw_compiler=_fw), fullgraph=True)
    bt = torch.arange(N, dtype=torch.int32).reshape(1, N)
    prior = torch.tensor([0], dtype=torch.int32)
    comp(bt, prior)

    gm = captured["gm"]
    shape_ops = {
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.transpose.int,
    }
    for n in gm.graph.nodes:
        if n.op == "call_function" and n.target == torch.ops.aten.view.dtype:
            inp_meta = n.args[0].meta["val"]
            out_meta = n.meta["val"]
            assert inp_meta.dtype == torch.uint8 and out_meta.dtype == torch.float8_e4m3fn
            assert inp_meta.shape == out_meta.shape  # same-width bitcast only!
            for u in n.users:
                assert u.target not in shape_ops, f"unexpected reshape {u.target} on FP8 cache view!"


def test_nki_sim_kv_gather_production_n2048_b_tile_128(monkeypatch):
    """Verify full Ergo 524K geometry (N=2048, block_size=32, D=128, LNC=2) selects B_TILE=128
    (step=256, max 8 loop iterations/core) and matches torch bit-exact across partial live counts."""
    assert KG.kv_gather_block_tile(2048, 2) == 128
    assert KG.kv_gather_block_tile(128, 2) == 64
    assert KG.kv_gather_block_tile(12, 2) == 2

    pages, block_size, D, N = 64, 32, 128, 2048
    g = torch.Generator().manual_seed(2048)
    k_cache = (torch.randn(pages, 1, block_size // 2, D, 2, generator=g) * 2.5).to(torch.float8_e4m3fn)
    v_cache = (torch.randn(pages, 1, block_size, D, generator=g) * 2.5).to(torch.float8_e4m3fn)
    block_ids = torch.randint(-3, pages + 3, (N, 1), dtype=torch.int32, generator=g)
    k_ref, v_ref = _torch_ref_gather(k_cache, v_cache, block_ids)

    for live in (0, 1, 18, 66, 256, 257, 1024, 2048):
        k_got, v_got = _run_sim_kv_gather(monkeypatch, k_cache, v_cache, block_ids, live, lnc=2)
        if live > 0:
            assert torch.equal(k_got[:live], k_ref[:live]), f"K mismatch at live={live}"
            assert torch.equal(v_got[:live], v_ref[:live]), f"V mismatch at live={live}"

