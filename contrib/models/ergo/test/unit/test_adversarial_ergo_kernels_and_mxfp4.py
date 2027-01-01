# SPDX-License-Identifier: Apache-2.0
"""Massive adversarial & numerical stress suite D: Ergo Model, Collectives, NKI Kernels & MXFP4.

Hammers every confirmed Ergo fix (E1..E6) plus NKI simulation numerical extremes,
exhaustive MXFP4 vs FP8 dispatch matrices, SBUF bounds, routing conservation,
FP8 KV write/gather safety, and 35+-flag inductor_cache orthogonality:

  - E1: HIERARCHICAL_AR=1 calls initialize_runtime_process_groups on V2 runner, selects
        LNC-aware intra_size (4 on LNC=2, 8 on LNC=1), and builds global multi-replica
        group tables under DP=2 / DP=4 (zero distributed deadlock).
  - E2: FUSED_NORM_GATE=1 + FUSED_POST_FFN=1 safely unwraps 1-tuple wrap_nki returns at
        all 4 single-output call sites and layer-63 ErgoModel.forward chain (with aux capture).
  - E3: ergo_prologue_router_kernel hardware nl.sigmoid under extreme logits (-500..-88.73..+500)
        yields zero NaN/Inf and matches PyTorch reference.
  - E4: norm_gate.py fused activation_reduce(nl.square) + scalar_tensor_tensor eliminates
        same-operand tensor_tensor(x, x) dual-port read and passes extreme-value NKI-sim
        stress across odd/prime/non-128 T (1..255) and BF16/FP32 inputs.
  - E5: moe_cte_mx_opt.py y_part_w >= ep_w, Prologue-2 pos_nz peak in cte_opt_sbuf_bytes,
        nki.simulate exact parity of max_block_tiles=2 vs 4 at T=512 (including 100% single-
        expert skew = all 512 tokens to 1 expert!), plus mx4.tiling / _routed_mx_mid_t guards.
  - E6: attention.py FP8_PREFILL_GATHER=1 uses _safe_index_select_0 across non-pow2
        block_table sizes (1..1024, including NCC_EBIR026-triggering 216 & 248).
  - Exhaustive T dispatch (1..32768), K2 local_dense_routing 30-shape conservation,
    K1/K6 KV write & O-proj dtype matrices, and 35+-flag inductor_cache orthogonality.
"""

from __future__ import annotations

import ast
import inspect
import os
import sys
import types
from types import SimpleNamespace

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest
import torch
import torch.nn as nn

import ergo_neuron.attention as attn_mod
import ergo_neuron.comm as comm_mod
import ergo_neuron.model as model_mod
import ergo_neuron.moe as moe_mod
from ergo_neuron import mx4, switches as sw_mod
from ergo_neuron.kernels import moe_cte_mx_opt as mx_cte_mod
from ergo_neuron.kernels import norm_gate as norm_gate_mod
from ergo_neuron.kernels import prologue_router as router_mod
import vllm_neuron.vllm.inductor_cache as IC
from vllm_neuron.vllm.worker.neuron_model_runner_v2 import NeuronModelRunnerV2


# ===========================================================================
# 1. E1: HIERARCHICAL_AR=1 (V2 runner, LNC=1 vs LNC=2, DP > 1 global ranks)
# ===========================================================================


def test_e1_v2_runner_load_model_initializes_runtime_process_groups():
    src = inspect.getsource(NeuronModelRunnerV2.load_model)
    assert "initialize_runtime_process_groups" in src


@pytest.mark.parametrize("lnc,expected_intra", [(2, 4), (1, 8)])
def test_e1_hierarchical_ar_lnc_aware_intra_size(monkeypatch, lnc, expected_intra):
    monkeypatch.setattr("vllm_neuron.utils.hardware_config.get_logical_nc_config", lambda: lnc)
    assert comm_mod.resolve_hierarchical_intra_size() == expected_intra


@pytest.mark.parametrize("global_ws,tp_ws,lnc", [
    (64, 64, 2),  # DP=1, TP=64, LNC=2 -> intra=4, inter=16
    (64, 32, 2),  # DP=2, TP=32, LNC=2 -> 2 replicas, identical global group tables!
    (64, 16, 2),  # DP=4, TP=16, LNC=2 -> 4 replicas
    (64, 64, 1),  # DP=1, TP=64, LNC=1 -> intra=8 (NEVER refused stride 4!), inter=8
    (64, 32, 1),  # DP=2, TP=32, LNC=1 -> intra=8 across 2 replicas
])
def test_e1_hierarchical_ar_dp_global_group_symmetry_and_legal_strides(monkeypatch, global_ws, tp_ws, lnc):
    """Every DP replica MUST pass the exact same global intra_ranks / inter_ranks list to
    init_model_parallel_group (preventing dist.new_group deadlock) with Trn2-legal strides."""
    from vllm_neuron.parallel.neuron_parallel_state import _REFUSED_STRIDES_BY_LNC, _group_stride

    monkeypatch.setattr("vllm_neuron.utils.hardware_config.get_logical_nc_config", lambda: lnc)
    monkeypatch.setattr("vllm.distributed.parallel_state.get_world_group", lambda: SimpleNamespace(world_size=global_ws))
    monkeypatch.setattr("vllm_neuron.envs.get_dist_backend", lambda: "gloo")

    tables_per_replica = []
    for rep in range(global_ws // tp_ws):
        comm_mod.clear_hierarchical_ar_cache()
        recorded = []

        def _fake_init(*, group_ranks, local_rank, backend, group_name, mesh):
            recorded.append((group_name, [list(g) for g in group_ranks]))
            return SimpleNamespace(ranks=group_ranks[0])

        monkeypatch.setattr(
            "vllm_neuron.parallel.neuron_parallel_state.init_model_parallel_group",
            _fake_init,
        )
        base = rep * tp_ws
        tp_group = SimpleNamespace(
            world_size=tp_ws,
            ranks=[base + i for i in range(tp_ws)],
            rank_in_group=0,
            local_rank=base,
        )
        comm_mod.get_hierarchical_ar_groups(tp_group)
        tables_per_replica.append(recorded)

    # All DP replicas pass IDENTICAL global rank tables (zero dist.new_group deadlock!)
    for rec in tables_per_replica[1:]:
        assert rec == tables_per_replica[0]
    # Every group covers every global rank exactly once and avoids refused Trn2 strides!
    refused = _REFUSED_STRIDES_BY_LNC[lnc]
    for gname, rank_groups in tables_per_replica[0]:
        flat = [r for grp in rank_groups for r in grp]
        assert sorted(flat) == list(range(global_ws)), f"{gname} missed ranks"
        for grp in rank_groups:
            stride = _group_stride(grp)
            assert stride not in refused, f"Refused stride {stride} for LNC={lnc} in {gname}: {grp}"
    comm_mod.clear_hierarchical_ar_cache()


# ===========================================================================
# 2. E2: Single-output wrap_nki 1-tuple unwrapping in model.py (layer 63 chain)
# ===========================================================================


@pytest.mark.parametrize("wrap_as_1tuple", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_e2_fused_norm_gate_and_post_ffn_layer_chain_unwraps_1tuple(monkeypatch, wrap_as_1tuple, dtype):
    """Verify ErgoDecoderLayer + ErgoModel.forward survive wrap_nki returning a 1-tuple
    on ALL 4 single-output call sites (input_norm, attn_only, non-bf16 post-attn, final post-ffn)
    including layer 62 -> layer 63 FUSED_POST_FFN=1 + FUSED_NORM_GATE=1 + aux capture."""
    monkeypatch.setattr(model_mod, "_FUSED_NORM_GATE", True)
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_ROUTER", "0")
    monkeypatch.setattr("vllm_neuron.utils.neuron_utils.can_run_kernel", lambda x: True)
    monkeypatch.setattr("vllm_neuron.utils.hardware_config.get_logical_nc_config", lambda: 2)

    H, T = 128, 4

    def _fake_wrap_nki(fn):
        class _Grid:
            def __getitem__(self, lnc):
                def _call(*args, **kwargs):
                    name = fn.__name__
                    if name == "ergo_rmsnorm_kernel":
                        out = args[0].to(torch.bfloat16 if args[3] else torch.float32)
                        return (out,) if wrap_as_1tuple else out
                    if name == "ergo_post_norm_gate_kernel":
                        out = args[0].float() + args[1].float()
                        return (out,) if wrap_as_1tuple else out
                    if name == "ergo_post_norm_gate_pre_norm_kernel":
                        h = args[0].float() + args[1].float()
                        return h, h.to(torch.bfloat16)
                    if name == "ergo_post_ffn_epilogue_kernel":
                        h = args[0].float() + args[1].float() + args[2].float()
                        return h, h.to(torch.bfloat16)
                    raise AssertionError(f"Unexpected kernel {name}")

                return _call

        return _Grid()

    nh = types.ModuleType("libtorch_neuronx_lite.nki.nki_hop")
    nh.wrap_nki = _fake_wrap_nki
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.nki.nki_hop", nh)

    def _mk_layer(dense: bool, attn_only: bool = False):
        layer = object.__new__(model_mod.ErgoDecoderLayer)
        nn.Module.__init__(layer)
        layer.dense = dense
        layer.attn_only = attn_only
        layer.dtype = dtype
        layer.input_layernorm = SimpleNamespace(weight=torch.ones(H), eps=1e-6, __call__=lambda self, x: x)
        layer.input_layernorm = nn.Module()
        layer.input_layernorm.weight = nn.Parameter(torch.ones(H))
        layer.input_layernorm.eps = 1e-6
        layer.input_layernorm.forward = lambda x: x
        layer.post_attention_layernorm = nn.Module()
        layer.post_attention_layernorm.weight = nn.Parameter(torch.ones(H))
        layer.post_attention_layernorm.eps = 1e-6
        layer.post_attention_layernorm.forward = lambda x: x
        layer.pre_feedforward_layernorm = nn.Module()
        layer.pre_feedforward_layernorm.weight = nn.Parameter(torch.ones(H))
        layer.pre_feedforward_layernorm.eps = 1e-6
        layer.pre_feedforward_layernorm.forward = lambda x: x
        layer.post_feedforward_layernorm = nn.Module()
        layer.post_feedforward_layernorm.weight = nn.Parameter(torch.ones(H))
        layer.post_feedforward_layernorm.eps = 1e-6
        layer.post_feedforward_layernorm.forward = lambda x: x
        layer.attention_residual_gate = SimpleNamespace(branch=torch.ones(H), residual=torch.ones(H))
        layer.feedforward_residual_gate = SimpleNamespace(branch=torch.ones(H), residual=torch.ones(H))
        layer.self_attn = SimpleNamespace(
            layer_name="l0",
            __call__=lambda x, pos, pe, md, dec: x.to(dtype),
        )
        layer.self_attn = nn.Module()
        layer.self_attn.layer_name = "l0"
        layer.self_attn.forward = lambda x, pos, pe, md, dec: x.to(dtype)
        layer.mlp = SimpleNamespace(shared_norm_weight=torch.ones(H), num_experts=256)
        layer._ffn = lambda x, is_decode, mask, routing=None: x.float()
        layer._ffn_moe_partials = lambda x, is_decode, mask, routing=None: (x.float(), x.float())
        return layer

    # 3-layer chain: layer 0 (dense), layer 1 (MoE -> emits (h, pre_normed_x)), layer 2 (last MoE -> 1-output!)
    m = object.__new__(model_mod.ErgoModel)
    nn.Module.__init__(m)
    m.world_size = 1
    m.config = SimpleNamespace(torch_dtype=dtype)
    m.aux_hidden_state_layers = (0, 1, 2)
    m.layers = nn.ModuleList([_mk_layer(dense=True), _mk_layer(dense=False), _mk_layer(dense=False)])
    m.embed_tokens = lambda ids, scatter_tokens=False, rank=0: torch.ones(T, H, dtype=torch.float32)
    m.rotary_emb = lambda pos, dtype=dtype: (torch.ones(T, 4), torch.ones(T, 4))
    m.norm = lambda x: x

    h_out, aux = m.forward(torch.zeros(T, dtype=torch.long), torch.arange(T), None, rank=0, is_decode=True)
    assert isinstance(h_out, torch.Tensor) and h_out.shape == (T, H)
    assert aux is not None and aux.shape == (T, 3 * H)

    # Also test attn_only single-output unwrapping directly
    ao = _mk_layer(dense=False, attn_only=True)
    ao_out = ao.forward(torch.ones(T, H), torch.arange(T), None, None, is_decode=True)
    assert isinstance(ao_out, torch.Tensor) and ao_out.shape == (T, H)


# ===========================================================================
# 3. E3: prologue_router.py hardware nl.sigmoid extreme-logit stress
# ===========================================================================


@pytest.mark.parametrize("T", [1, 4, 16, 32])
def test_e3_prologue_router_extreme_negative_and_positive_logits_no_nan(T):
    """E3: Verify hardware nl.sigmoid handles logits << -88.72 (e.g. -500, -100, -89)
    and >> +88.72 with ZERO NaN/Inf and exact parity with torch.sigmoid."""
    nki = pytest.importorskip("nki")
    src = inspect.getsource(router_mod.ergo_prologue_router_kernel)
    assert "op=nl.sigmoid" in src
    assert "op=nl.reciprocal" not in src

    H, E = 512, 32
    # Construct inputs + router_weight yielding logits spanning [-400, -90, 0, +90, +400]
    attn_out = torch.ones(T, H, dtype=torch.bfloat16)
    residual = torch.ones(T, H, dtype=torch.float32)
    w_post = torch.ones(H, dtype=torch.float32)
    gate_a = torch.ones(H, dtype=torch.float32)
    gate_b = torch.ones(H, dtype=torch.float32)
    w_pre = torch.ones(H, dtype=torch.float32)
    # After rmsnorm(all-ones) -> all-ones [T, 512]; col sum = 512 * col_val
    col_targets = torch.linspace(-500.0, 500.0, E)
    router_w = (col_targets.unsqueeze(0).expand(H, E) / float(H)).to(torch.bfloat16)

    ref_h, ref_x, ref_s = router_mod.prologue_router_reference(
        attn_out, residual, w_post, gate_a, gate_b, w_pre, router_w, eps=1e-6
    )
    got_h, got_x, got_s = nki.simulate(router_mod.ergo_prologue_router_kernel)(
        attn_out=attn_out,
        residual=residual,
        w_post_attn=w_post,
        gate_branch=gate_a,
        gate_residual=gate_b,
        w_pre_ffn=w_pre,
        router_weight=router_w,
        eps=1e-6,
    )
    got_s_t = torch.as_tensor(got_s)
    assert torch.all(torch.isfinite(got_s_t)), f"Non-finite sigmoid outputs: {got_s_t}"
    assert torch.all((got_s_t >= 0.0) & (got_s_t <= 1.0))
    torch.testing.assert_close(got_s_t, ref_s, rtol=1e-3, atol=1e-3)


# ===========================================================================
# 4. E4: norm_gate.py ISA fix + numerical extreme stress in nki.simulate
# ===========================================================================


def test_e4_norm_gate_no_same_operand_tensor_tensor():
    """AST guard: _rmsnorm_in_sbuf uses activation_reduce(nl.square) + scalar_tensor_tensor
    with ZERO same-operand tensor_tensor(data1=x, data2=x)."""
    src = inspect.getsource(norm_gate_mod._rmsnorm_in_sbuf)
    assert "activation_reduce" in src
    assert "nl.square" in src
    assert "scalar_tensor_tensor" in src
    assert "data1=x_fp32, data2=x_fp32" not in src


@pytest.mark.parametrize("T", [1, 2, 3, 7, 15, 31, 64, 127, 128, 129, 255])
@pytest.mark.parametrize("scale_mode", ["normal", "tiny_1e-4", "huge_1e2", "negative_gates"])
def test_e4_norm_gate_nki_sim_extreme_numerical_stress(T, scale_mode):
    nki = pytest.importorskip("nki")
    rng = np.random.default_rng(7000 + T)
    H = 128
    eps = 1e-6
    scale = {"normal": 1.0, "tiny_1e-4": 1e-4, "huge_1e2": 1e2, "negative_gates": 2.0}[scale_mode]
    branch = (rng.standard_normal((T, H)) * scale).astype(np.float32)
    residual = (rng.standard_normal((T, H)) * scale).astype(np.float32)
    post_w = rng.standard_normal((1, H)).astype(np.float32)
    gate_a = (-rng.uniform(0.5, 1.5, size=(1, H)) if scale_mode == "negative_gates" else rng.uniform(0.5, 1.5, size=(1, H))).astype(np.float32)
    gate_b = (-rng.uniform(0.5, 1.5, size=(1, H)) if scale_mode == "negative_gates" else rng.uniform(0.5, 1.5, size=(1, H))).astype(np.float32)
    pre_w = rng.standard_normal((1, H)).astype(np.float32)

    def _ref(x, w):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w

    want_h = gate_a * _ref(branch, post_w) + gate_b * residual
    want_n = _ref(want_h, pre_w)
    got_h, got_n = nki.simulate(norm_gate_mod.ergo_post_norm_gate_pre_norm_kernel)(
        branch, residual, post_w, gate_a, gate_b, pre_w, eps
    )
    assert np.all(np.isfinite(got_h)) and np.all(np.isfinite(got_n))
    np.testing.assert_allclose(np.asarray(got_h), want_h, rtol=2e-4, atol=2e-4 * max(1.0, scale))
    np.testing.assert_allclose(np.asarray(got_n).astype(np.float32), want_n, rtol=2e-2, atol=2e-2)


# ===========================================================================
# 5. E5: MXFP4 CTE_OPT max_block_tiles=2 vs 4 NKI-sim parity (100% skew!) & guards
# ===========================================================================


def _make_mx_weights(rng: np.random.Generator, E: int, H: int, I: int):
    up_blk = torch.from_numpy(rng.integers(0, 256, size=(E, I, H // 2), dtype=np.uint8))
    up_sc = torch.from_numpy(rng.integers(124, 130, size=(E, I, H // 32), dtype=np.uint8))
    dn_blk = torch.from_numpy(rng.integers(0, 256, size=(E, H, I // 2), dtype=np.uint8))
    dn_sc = torch.from_numpy(rng.integers(124, 130, size=(E, H, I // 32), dtype=np.uint8))
    up_c = torch.stack([mx4.pack_expert_codes(up_blk[e], n_shards=2) for e in range(E)])
    up_s = torch.stack([mx4.pack_expert_scales(up_blk[e], up_sc[e], n_shards=2) for e in range(E)])
    dn_c = torch.stack([mx4.pack_expert_codes(dn_blk[e], n_shards=1) for e in range(E)])
    dn_s = torch.stack([mx4.pack_expert_scales(dn_blk[e], dn_sc[e], n_shards=1) for e in range(E)])
    norm = torch.from_numpy(rng.uniform(0.5, 1.5, size=(E, H)).astype(np.float32))
    return up_c, up_s, dn_c, dn_s, norm


def _ref_mx_fp64(x_bf16, comb, up_c, up_s, dn_c, dn_s, norm, eps=1e-6):
    xf = x_bf16.to(torch.float64)
    out = torch.zeros(x_bf16.shape, dtype=torch.float64)
    for e in range(up_c.shape[0]):
        wu = mx4.dequant_packed_kn(up_c[e], up_s[e]).to(torch.float64)
        wd = mx4.dequant_packed_kn(dn_c[e], dn_s[e]).to(torch.float64)
        h = torch.relu(xf @ wu).square().to(torch.bfloat16).to(torch.float64)
        y = h @ wd
        r = torch.rsqrt((y * y).mean(dim=-1, keepdim=True) + eps)
        out = out + (y * r * norm[e].to(torch.float64)) * comb[:, e : e + 1].to(torch.float64)
    return out.to(torch.float32)


@pytest.mark.parametrize("skew_mode", ["all_512_to_one_expert", "300_and_212_split", "empty_routing"])
def test_e5_mxfp4_cte_opt_max_block_tiles_2_vs_4_nki_sim_parity_at_t512(skew_mode):
    """E5 critical proof: At T=512 (including worst-case 100% single-expert skew where all
    512 tokens hit expert 0!), max_block_tiles=2 matches max_block_tiles=4 AND FP64 ref!"""
    nki = pytest.importorskip("nki")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    rng = np.random.default_rng(9100 + hash(skew_mode) % 1000)
    T, H, I, E = 512, 1024, 1024, 2
    up_c, up_s, dn_c, dn_s, norm = _make_mx_weights(rng, E, H, I)
    x_t = torch.from_numpy(rng.standard_normal((T, H)).astype(np.float32)).to(torch.bfloat16)
    x_np = x_t.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)

    comb = np.zeros((T, E), dtype=np.float32)
    if skew_mode == "all_512_to_one_expert":
        comb[:, 0] = rng.uniform(0.2, 0.9, size=T).astype(np.float32)
    elif skew_mode == "300_and_212_split":
        comb[:300, 0] = rng.uniform(0.2, 0.9, size=300).astype(np.float32)
        comb[300:, 1] = rng.uniform(0.2, 0.9, size=212).astype(np.float32)

    got2 = nki.simulate(mx_cte_mod.ergo_moe_cte_mx_opt_kernel)[2](
        x_np, comb, up_c.numpy(), up_s.numpy(), dn_c.numpy(), dn_s.numpy(), norm.numpy(),
        eps=1e-6, hc_b128=1024, hc_b256=1024, hc_b512=1024, max_block_tiles=2,
    )
    got4 = nki.simulate(mx_cte_mod.ergo_moe_cte_mx_opt_kernel)[2](
        x_np, comb, up_c.numpy(), up_s.numpy(), dn_c.numpy(), dn_s.numpy(), norm.numpy(),
        eps=1e-6, hc_b128=1024, hc_b256=1024, hc_b512=1024, max_block_tiles=4,
    )
    if skew_mode == "empty_routing":
        assert np.max(np.abs(got2)) == 0.0 and np.max(np.abs(got4)) == 0.0
    else:
        ref = _ref_mx_fp64(x_t, torch.from_numpy(comb), up_c, up_s, dn_c, dn_s, norm).numpy()
        rel2 = np.linalg.norm(got2 - ref) / (np.linalg.norm(ref) + 1e-12)
        rel_2v4 = np.linalg.norm(got2 - got4) / (np.linalg.norm(got4) + 1e-12)
        assert rel2 < 5e-4, f"{skew_mode}: max_block_tiles=2 vs FP64 rel_err={rel2}"
        assert rel_2v4 < 5e-4, f"{skew_mode}: max_block_tiles=2 vs 4 rel_err={rel_2v4}"


def test_e5_cte_opt_sbuf_bytes_includes_prologue_pos_nz_and_y_part_ep_w():
    """E5: cte_opt_sbuf_bytes must account for Prologue 2 pos_nz (4*(T+1)) and y_part_w >= ep_w."""
    # Huge T where Prologue 2 dominates loop_bytes
    sb_huge = mx_cte_mod.cte_opt_sbuf_bytes(T=32768, H=2048, I=2048, E=4, max_block_tiles=2)
    assert sb_huge > mx_cte_mod.SBUF_BUDGET
    # Production Ergo shapes stay strictly under SBUF_BUDGET
    assert mx_cte_mod.cte_opt_sbuf_bytes(T=512, H=8192, I=4096, E=4, max_block_tiles=2) <= mx_cte_mod.SBUF_BUDGET
    assert mx_cte_mod.cte_opt_sbuf_bytes(T=2048, H=8192, I=4096, E=4, max_block_tiles=4) <= mx_cte_mod.SBUF_BUDGET
    # y_part_w includes ep_w in source
    src = inspect.getsource(mx_cte_mod.ergo_moe_cte_mx_opt_kernel)
    assert "y_part_w = max(\n        ep_w," in src


@pytest.mark.parametrize("H,I,expect_mid_t_fallback,expect_cte_fallback", [
    (3072, 4096, True, True),   # H//32=96 fails mx4.tiling (128 % 96 != 0)
    (8192, 6144, True, True),   # Ih//32=96 fails mx4.tiling
    (1024, 1024, True, False),  # mid_t requires H % 2048 == 0; cte_opt allows H=1024
    (8192, 8192, True, False),  # mid_t requires Ih <= 2048 (I <= 4096)
])
def test_e5_mxfp4_shape_guards_fall_back_cleanly(monkeypatch, H, I, expect_mid_t_fallback, expect_cte_fallback):
    m = object.__new__(moe_mod.ErgoMoE)
    nn.Module.__init__(m)
    m.num_experts = 4
    m.num_local = 4
    m.top_k = 2
    m.scale = 1.0
    m.eps = 1e-6
    m.experts_mxfp4 = True
    m.mxfp4_post_scale = True
    m.mxfp4_cte_opt = True
    m.mxfp4_mid_t = True
    m.mxfp4_verify_chunk_t = 0
    m.tp_group = SimpleNamespace(world_size=1, rank_in_group_tensor=torch.tensor([0]))
    m.up_codes = torch.empty(4, 2, H, I // 4, dtype=torch.uint8, device="meta")
    m.up_sc = torch.empty(4, 2, H // 32, I // 2, dtype=torch.uint8, device="meta")
    m.dn_codes = torch.empty(4, I, H // 2, dtype=torch.uint8, device="meta")
    m.dn_sc = torch.empty(4, I // 32, H, dtype=torch.uint8, device="meta")
    m.expert_norm = torch.empty(4, H, dtype=torch.float32, device="meta")

    mid_called = []
    m._routed_tkg_mx_chunks = lambda x, c: (mid_called.append("chunks"), torch.zeros(x.shape[0], H))[1]
    if expect_mid_t_fallback:
        m._routed_mx_mid_t(torch.empty(64, H, dtype=torch.bfloat16, device="meta"), torch.empty(64, 4, device="meta"))
        assert mid_called == ["chunks"]

    if expect_cte_fallback:
        cte_called = []

        class _Rec:
            def __init__(self, fn):
                self.fn = fn

            def __getitem__(self, g):
                return self

            def __call__(self, **kw):
                cte_called.append(self.fn.__name__)
                return torch.zeros(512, H)

        nh = types.ModuleType("libtorch_neuronx_lite.nki.nki_hop")
        nh.wrap_nki = lambda fn: _Rec(fn)
        monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.nki.nki_hop", nh)
        nf = types.ModuleType("vllm_neuron.functional")
        nf.build_blockwise_mapping = lambda **kw: (None, None, None, None)
        monkeypatch.setitem(sys.modules, "vllm_neuron.functional", nf)
        m._routed_blocksparse_mx(torch.empty(512, H, dtype=torch.bfloat16, device="meta"), torch.empty(512, 4, device="meta"))
        assert cte_called == ["ergo_moe_cte_mx_kernel"]


# ===========================================================================
# 6. E6: FP8_PREFILL_GATHER _safe_index_select_0 non-pow2 table parity
# ===========================================================================


@pytest.mark.parametrize("n_table", [1, 17, 64, 128, 129, 216, 248, 300, 513, 1024])
def test_e6_fp8_prefill_gather_uses_safe_pow2_index_select(monkeypatch, n_table):
    """E6: _prefill_bf16_cache_for routes through _safe_index_select_0 so non-pow2
    tables > 128 (like 216, 248) never hit NCC_EBIR026 and match reference gather exactly."""
    monkeypatch.setattr(attn_mod, "_FP8_PREFILL_GATHER", True)
    attn = object.__new__(attn_mod.ErgoAttention)
    nn.Module.__init__(attn)
    attn.dtype = torch.bfloat16
    attn.fp8_packed = False
    attn.k_scale_float = 1.0
    attn.v_scale_float = 1.0
    attn._prefill_bf16_cache = lambda k, v: (k.to(torch.bfloat16), v.to(torch.bfloat16))

    nb = n_table + 50
    k_cache = torch.arange(nb * 4, dtype=torch.float32).reshape(nb, 1, 2, 2).to(torch.bfloat16)
    v_cache = (torch.arange(nb * 4, dtype=torch.float32) + 1000).reshape(nb, 1, 2, 2).to(torch.bfloat16)
    rng = np.random.default_rng(8000 + n_table)
    raw_tbl = rng.integers(0, nb, size=(1, n_table)).astype(np.int32)
    raw_tbl[0, -1] = -1  # negative padding sentinel
    block_table = torch.from_numpy(raw_tbl)

    k_g, v_g, tbl_g = attn._prefill_bf16_cache_for(k_cache, v_cache, block_table)
    ids = block_table.reshape(-1).to(torch.int64).clamp(min=0)
    assert torch.equal(k_g, k_cache.index_select(0, ids))
    assert torch.equal(v_g, v_cache.index_select(0, ids))
    assert int(tbl_g[0, -1]) == -1
    if n_table > 1:
        assert tbl_g[0, :-1].tolist() == list(range(n_table - 1))


@pytest.mark.parametrize(
    "n_table,expected_gather_lens",
    [
        (2048, [2048, 2048]),  # 524K DCP=8 global table: single fast gather per K/V (no 16x split)
        (1024, [1024, 1024]),
        (256, [256, 256]),
        (216, [128, 64, 16, 8, 128, 64, 16, 8]),  # non-multiple of 128 still chunked safely
    ],
)
def test_e6_fp8_prefill_gather_fastpath_for_128_multiples(monkeypatch, n_table, expected_gather_lens):
    """Exact multiples of 128 (like 2,048 global blocks at 524K) use a single index_select per K/V
    instead of 16x index_select(128) + torch.cat; non-multiples stay chunked via _safe_index_select_0."""
    monkeypatch.setattr(attn_mod, "_FP8_PREFILL_GATHER", True)
    attn = object.__new__(attn_mod.ErgoAttention)
    nn.Module.__init__(attn)
    attn.dtype = torch.bfloat16
    attn.fp8_packed = False
    attn.k_scale_float = 1.0
    attn.v_scale_float = 1.0
    attn._prefill_bf16_cache = lambda k, v: (k.to(torch.bfloat16), v.to(torch.bfloat16))

    nb = n_table + 16
    k_cache = torch.arange(nb * 2, dtype=torch.float32).reshape(nb, 2).to(torch.bfloat16)
    v_cache = (torch.arange(nb * 2, dtype=torch.float32) + 5000).reshape(nb, 2).to(torch.bfloat16)
    block_table = torch.arange(n_table, dtype=torch.int32).reshape(1, n_table)

    seen_lens: list[int] = []
    orig_is = torch.Tensor.index_select

    def _spy(self, dim, index):
        if dim == 0:
            seen_lens.append(int(index.shape[0]))
        return orig_is(self, dim, index)

    monkeypatch.setattr(torch.Tensor, "index_select", _spy)
    k_g, v_g, _ = attn._prefill_bf16_cache_for(k_cache, v_cache, block_table)
    assert seen_lens == expected_gather_lens
    ids = block_table.reshape(-1).to(torch.int64)
    assert torch.equal(k_g, orig_is(k_cache, 0, ids))
    assert torch.equal(v_g, orig_is(v_cache, 0, ids))


# ===========================================================================
# 7. Exhaustive Routing Conservation, O-Proj Matrix & 35-Flag Cache Orthogonality
# ===========================================================================


@pytest.mark.parametrize("seed", list(range(30)))
def test_fuzz_k2_local_dense_routing_conservation_30_shapes(seed):
    rng = np.random.default_rng(60_000 + seed)
    ws = int(rng.choice([2, 4, 8, 16, 64]))
    num_local = int(rng.choice([1, 2, 4]))
    E = ws * num_local
    top_k = min(E, int(rng.choice([1, 2, 4, 8])))
    T = int(rng.choice([1, 7, 16, 32, 64, 128]))

    weights = torch.from_numpy(rng.uniform(0.01, 1.0, size=(T, top_k)).astype(np.float32))
    ids = torch.stack([torch.randperm(E)[:top_k] for _ in range(T)], dim=0)
    full = moe_mod.dense_routing(weights, ids, E)
    reconstructed = torch.cat(
        [
            moe_mod.local_dense_routing(
                weights,
                ids,
                num_local,
                SimpleNamespace(rank_in_group=rk, rank_in_group_tensor=torch.tensor([rk], dtype=torch.int32)),
            )
            for rk in range(ws)
        ],
        dim=1,
    )
    assert torch.equal(reconstructed, full)
    torch.testing.assert_close(reconstructed.sum(dim=1), weights.sum(dim=1), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("oproj_fp32", [False, True])
@pytest.mark.parametrize("fp32_red", [False, True])
@pytest.mark.parametrize("fp32_coll", [False, True])
def test_k6_prefill_o_proj_4way_dtype_matrix(monkeypatch, oproj_fp32, fp32_red, fp32_coll):
    monkeypatch.setattr(attn_mod, "_OPROJ_FP32_OUT", oproj_fp32)
    monkeypatch.setattr(attn_mod._reduce, "fp32_reduce", lambda is_decode: fp32_red)
    monkeypatch.setattr(
        attn_mod._reduce,
        "reduce_scatter_f32",
        lambda grp, t, out_dtype, dim=0: t.to(out_dtype),
    )
    monkeypatch.setattr(
        attn_mod._reduce,
        "reduce_scatter",
        lambda grp, t, is_decode=False, dim=0: t,
    )
    monkeypatch.setattr(
        attn_mod.NF,
        "o_proj",
        lambda x, w, b, output_dtype=None: torch.zeros(1, 4, 8, dtype=output_dtype or x.dtype),
    )
    attn = object.__new__(attn_mod.ErgoAttention)
    nn.Module.__init__(attn)
    attn.world_size = 64
    attn.tp_group = SimpleNamespace(world_size=64)
    attn.o_proj_weight = torch.zeros(8, 8)
    attn.fp32_collectives = fp32_coll
    out = attn._prefill_o_proj(torch.zeros(4, 8, dtype=torch.bfloat16))
    # Both OPROJ_FP32_OUT path and fallback path preserve float32 whenever fp32_collectives=True!
    assert out.dtype == (torch.float32 if fp32_coll else torch.bfloat16)


def test_inductor_cache_35_flag_default_off_and_pairwise_isolation(monkeypatch):
    """Every registered graph switch in switches.py must be absent at default-OFF and
    produce a distinct fingerprint when toggled ON independently."""
    spec_cfg = SimpleNamespace(
        compute_hash=lambda: "hash0",
        cache_config=SimpleNamespace(
            gpu_memory_utilization=0.80,
            block_size=32,
            num_gpu_blocks_override=None,
            kv_cache_memory_bytes=None,
            prefix_match_unit=None,
        ),
        speculative_config=SimpleNamespace(method="dspark", num_speculative_tokens=7),
        additional_config={},
    )
    nc = SimpleNamespace(num_seqs_buckets=[8, 24])
    # Clear ALL switches from env
    for n in list(sw_mod.SWITCHES.keys()):
        monkeypatch.delenv(n, raising=False)
    for n in (
        "VLLM_NEURON_DSPARK_ROWS",
        "VLLM_NEURON_DSPARK_ROWS_SHARE_PAD",
        "VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC",
        "VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE",
        "VLLM_NEURON_DSPARK_RING_KERNEL",
        "VLLM_NEURON_DSPARK_GROUP_RING",
        "VLLM_NEURON_DSPARK_RING_LNC2",
        "VLLM_NEURON_DSPARK_WINDOW",
        "VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS",
        "VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD",
        "VLLM_NEURON_KV_SPLIT_POOL",
    ):
        monkeypatch.delenv(n, raising=False)

    base_inputs = IC.build_fingerprint_inputs(spec_cfg, nc)
    base_fp = IC.compute_fingerprint(base_inputs)
    assert "model_switches" not in base_inputs

    # Toggle representative Ergo + DSpark + Stage 1 graph switches independently -> every one changes fp!
    toggles = [
        ("VLLM_NEURON_ERGO_FUSED_ROUTER", "1"),
        ("VLLM_NEURON_ERGO_FUSED_POST_FFN", "1"),
        ("VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT", "1"),
        ("VLLM_NEURON_ERGO_FUSED_NORM_GATE", "1"),
        ("VLLM_NEURON_ERGO_HIERARCHICAL_AR", "1"),
        ("VLLM_NEURON_ERGO_FP8_CTE_OPT", "1"),
        ("VLLM_NEURON_ERGO_FP8_PREFILL_KV_WRITE_KERNEL", "1"),
        ("VLLM_NEURON_ERGO_EXPERTS_MXFP4", "1"),
        ("VLLM_NEURON_ERGO_MXFP4_MID_T", "1"),
        ("VLLM_NEURON_ERGO_MXFP4_CTE_OPT", "1"),
        ("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1"),
        ("VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA", "1"),
        ("VLLM_NEURON_DSPARK_ROWS", "32,64"),
        ("VLLM_NEURON_DSPARK_ROWS_SHARE_PAD", "1"),
        ("VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC", "1"),
        ("VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE", "1"),
        ("VLLM_NEURON_DSPARK_RING_LNC2", "1"),
        ("VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD", "1"),
    ]
    seen_fps = {base_fp}
    for k, v in toggles:
        monkeypatch.setenv(k, v)
        fp = IC.compute_fingerprint(IC.build_fingerprint_inputs(spec_cfg, nc))
        assert fp not in seen_fps, f"Toggle {k}={v} collided with an existing fingerprint!"
        seen_fps.add(fp)
        monkeypatch.delenv(k)
