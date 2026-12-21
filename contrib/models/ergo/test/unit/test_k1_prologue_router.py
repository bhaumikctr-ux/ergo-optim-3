# SPDX-License-Identifier: Apache-2.0
"""Tests for K1: H-Split Fused Sandwich-Norm, Residual Gate & Sigmoid Router Prologue (VLLM_NEURON_ERGO_FUSED_ROUTER)."""

import os
import sys
import types

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest
import torch

from ergo_neuron import model as EM
from ergo_neuron.kernels.post_ffn_epilogue import post_ffn_epilogue_reference
from ergo_neuron.kernels.prologue_router import (
    ergo_prologue_router_kernel,
    pack_router_scores,
    prologue_router_reference,
)
from ergo_neuron.moe import route

EPS = 1e-12


def test_fused_router_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_ERGO_FUSED_ROUTER", raising=False)
    assert EM.fused_router() is False
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_ROUTER", "0")
    assert EM.fused_router() is False
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_ROUTER", "1")
    assert EM.fused_router() is True


def test_use_fused_router_guards(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_ROUTER", "1")
    monkeypatch.setattr("vllm_neuron.utils.neuron_utils.can_run_kernel", lambda x: True)

    x_ok = torch.zeros(16, 512, dtype=torch.float32)
    assert EM._use_fused_router(x_ok, is_decode=True, dense=False, attn_only=False, dtype=torch.bfloat16, num_experts=256)
    assert not EM._use_fused_router(x_ok, is_decode=False, dense=False, attn_only=False, dtype=torch.bfloat16, num_experts=256)
    assert not EM._use_fused_router(x_ok, is_decode=True, dense=True, attn_only=False, dtype=torch.bfloat16, num_experts=256)
    assert not EM._use_fused_router(x_ok, is_decode=True, dense=False, attn_only=True, dtype=torch.bfloat16, num_experts=256)
    assert not EM._use_fused_router(torch.zeros(129, 512), is_decode=True, dense=False, attn_only=False, dtype=torch.bfloat16, num_experts=256)
    assert not EM._use_fused_router(torch.zeros(16, 384), is_decode=True, dense=False, attn_only=False, dtype=torch.bfloat16, num_experts=256)
    assert not EM._use_fused_router(x_ok, is_decode=True, dense=False, attn_only=False, dtype=torch.bfloat16, num_experts=513)
    assert not EM._use_fused_router(x_ok, is_decode=True, dense=False, attn_only=False, dtype=torch.float32, num_experts=256)

    monkeypatch.delenv("VLLM_NEURON_ERGO_FUSED_ROUTER", raising=False)
    assert not EM._use_fused_router(x_ok, is_decode=True, dense=False, attn_only=False, dtype=torch.bfloat16, num_experts=256)


@pytest.mark.parametrize("T", [1, 2, 4, 8, 16, 32, 64, 128])
@pytest.mark.parametrize("attn_bf16", [True, False])
def test_prologue_router_kernel_nki_sim_parity(T, attn_bf16):
    nki = pytest.importorskip("nki")
    H, E = 512, 64
    g = torch.Generator().manual_seed(2000 + T * 13 + int(attn_bf16))
    attn_out = (torch.randn(T, H, generator=g) * 1.2).to(torch.bfloat16 if attn_bf16 else torch.float32)
    residual = torch.randn(T, H, generator=g, dtype=torch.float32) * 1.5
    w_post = 1.0 + 0.2 * torch.randn(H, generator=g, dtype=torch.float32)
    gate_a = torch.sigmoid(torch.randn(H, generator=g, dtype=torch.float32))
    gate_b = torch.sigmoid(torch.randn(H, generator=g, dtype=torch.float32))
    w_pre = 1.0 + 0.2 * torch.randn(H, generator=g, dtype=torch.float32)
    router_w = (torch.randn(H, E, generator=g) * 0.1).to(torch.bfloat16)

    ref_h, ref_x, ref_s = prologue_router_reference(
        attn_out, residual, w_post, gate_a, gate_b, w_pre, router_w, eps=EPS
    )
    got_h, got_x, got_s = nki.simulate(ergo_prologue_router_kernel)(
        attn_out=attn_out,
        residual=residual,
        w_post_attn=w_post,
        gate_branch=gate_a,
        gate_residual=gate_b,
        w_pre_ffn=w_pre,
        router_weight=router_w,
        eps=EPS,
    )
    got_h_t = torch.as_tensor(got_h)
    got_x_t = torch.as_tensor(got_x)
    got_s_t = torch.as_tensor(got_s)
    assert got_h_t.shape == (T, H) and got_h_t.dtype == torch.float32
    assert got_x_t.shape == (T, H) and got_x_t.dtype == torch.bfloat16
    assert got_s_t.shape == (T, E) and got_s_t.dtype == torch.float32
    torch.testing.assert_close(got_h_t, ref_h, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_x_t, ref_x, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(got_s_t, ref_s, rtol=1e-3, atol=2e-3)


def test_pack_router_scores_matches_moe_route():
    g = torch.Generator().manual_seed(77)
    x = torch.randn(16, 256, generator=g, dtype=torch.bfloat16)
    rw = (torch.randn(256, 64, generator=g) * 0.1).to(torch.bfloat16)
    rb = torch.randn(64, generator=g, dtype=torch.float32) * 0.05
    ref_w, ref_ids = route(x, rw, rb, top_k=8, scale=8**0.5)
    scores = torch.sigmoid(x.float() @ rw.float())
    packed = pack_router_scores(scores, rb, top_k=8, scale=8**0.5, x_dtype=torch.bfloat16)
    assert packed.shape == (16, 16) and packed.dtype == torch.float32
    torch.testing.assert_close(packed[:, :8], ref_w, rtol=0, atol=0)
    assert torch.equal(packed[:, 8:].to(torch.int64), ref_ids)


def test_ergo_model_k1_independent_and_composed_with_k1b(monkeypatch):
    """Verify K1 alone, K1 + K1b composed, default-off baseline parity, and prefill untouched."""
    from ergo_neuron.config import ErgoConfig

    class _FakeTP:
        world_size = 1
        rank_in_group = 0
        rank_in_group_tensor = None
        device_group = None

        def all_reduce(self, x):
            return x

        def all_gather(self, x, dim=0):
            return x

        def reduce_scatter(self, x, dim=0):
            return x

    class _FakeDCP:
        world_size = 1
        rank_in_group = 0

    monkeypatch.setattr(EM, "get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr("ergo_neuron.moe.get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr("ergo_neuron.attention.get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr("vllm.distributed.parallel_state.get_dcp_group", lambda: _FakeDCP())
    monkeypatch.setattr("ergo_neuron.moe._REFERENCE", True)

    cfg = ErgoConfig(
        vocab_size=128,
        hidden_size=256,
        num_hidden_layers=4,  # layer 0 dense, layers 1,2,3 MoE
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        first_dense_intermediate_size=256,
        num_dense_blocks=1,
        moe_intermediate_size=256,
        shared_intermediate_size=256,
        num_experts=8,
        num_experts_per_tok=2,
        sliding_window=64,
        global_attention_every_n_layers=4,
    )
    model = EM.ErgoModel(cfg)
    model.aux_hidden_state_layers = [1, 2, 3]
    torch.manual_seed(321)

    class _StubAttn(torch.nn.Module):
        def __init__(self, layer_name, w):
            super().__init__()
            self.layer_name = layer_name
            self.w = w

        def forward(self, x, pos, pe, md, is_dec):
            return x @ self.w

    with torch.no_grad():
        for p in model.parameters():
            if p.dtype in (torch.float32, torch.bfloat16):
                p.normal_(0.0, 0.05)
        for layer in model.layers:
            w_attn = torch.randn(256, 256, dtype=torch.bfloat16) * 0.05
            layer.self_attn = _StubAttn(f"layers.{layer.layer_idx}.self_attn", w_attn)
            if not layer.dense:
                layer.mlp.up_weight.data.copy_(
                    (torch.randn_like(layer.mlp.up_weight.float()) * 0.1).to(layer.mlp.up_weight.dtype)
                )
                layer.mlp.down_weight.data.copy_(
                    (torch.randn_like(layer.mlp.down_weight.float()) * 0.1).to(layer.mlp.down_weight.dtype)
                )
                layer.mlp.up_scale.data.fill_(1.0)
                layer.mlp.down_scale.data.fill_(1.0)

    input_ids = torch.tensor([2, 7, 11, 15], dtype=torch.long)
    positions = torch.tensor([0, 1, 2, 3], dtype=torch.int32)

    # 1) Baseline (both K1 and K1b off)
    monkeypatch.delenv("VLLM_NEURON_ERGO_FUSED_ROUTER", raising=False)
    monkeypatch.delenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", raising=False)
    base_h, base_aux = model(input_ids, positions, None, rank=None, is_decode=True)

    calls = []

    def fake_wrap_nki(kernel):
        class _Launcher:
            def __getitem__(self, grid):
                def _call(*args, **kwargs):
                    calls.append(kernel.__name__)
                    if kernel.__name__ == "ergo_prologue_router_kernel":
                        return prologue_router_reference(*args, **kwargs)
                    if kernel.__name__ == "ergo_post_ffn_epilogue_kernel":
                        return post_ffn_epilogue_reference(*args, **kwargs)
                    raise AssertionError(f"unexpected kernel {kernel.__name__}")

                return _call

        return _Launcher()

    stub = types.ModuleType("libtorch_neuronx_lite.nki.nki_hop")
    stub.wrap_nki = fake_wrap_nki
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.nki.nki_hop", stub)
    monkeypatch.setattr("vllm_neuron.utils.neuron_utils.can_run_kernel", lambda x: True)

    # 2) K1 alone (K1b must NOT activate)
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_ROUTER", "1")
    monkeypatch.delenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", raising=False)
    k1_h, k1_aux = model(input_ids, positions, None, rank=None, is_decode=True)
    assert calls == ["ergo_prologue_router_kernel"] * 3  # layers 1, 2, 3 (not layer 0 dense)
    torch.testing.assert_close(k1_h, base_h, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k1_aux, base_aux, rtol=1e-5, atol=1e-5)

    # 3) K1 + K1b composed together
    calls.clear()
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", "1")
    both_h, both_aux = model(input_ids, positions, None, rank=None, is_decode=True)
    assert calls == [
        "ergo_prologue_router_kernel",  # layer 1
        "ergo_post_ffn_epilogue_kernel",  # layer 1 -> layer 2 input_norm
        "ergo_prologue_router_kernel",  # layer 2
        "ergo_post_ffn_epilogue_kernel",  # layer 2 -> layer 3 input_norm
        "ergo_prologue_router_kernel",  # layer 3 (final -> no K1b)
    ]
    torch.testing.assert_close(both_h, base_h, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(both_aux, base_aux, rtol=1e-5, atol=1e-5)

    # 4) Prefill (is_decode=False): neither K1 nor K1b fires
    calls.clear()
    pre_h, _ = model(input_ids, positions, None, rank=None, is_decode=False)
    assert calls == []
    torch.testing.assert_close(pre_h, base_h, rtol=1e-5, atol=1e-5)


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("ERGO_RUN_BIRSIM") != "1", reason="opt-in: set ERGO_RUN_BIRSIM=1")
@pytest.mark.parametrize("T", [1, 16, 32, 64, 128])
def test_k1_birsim_production_shape(T):
    pytest.importorskip("nki")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    from nki.framework.compiled import StandaloneKernel

    H, E = 8192, 256
    rng = np.random.default_rng(900 + T)
    attn_out = (rng.standard_normal((T, H)).astype(np.float32) * 1.2).astype(ml_dtypes.bfloat16)
    residual = rng.standard_normal((T, H)).astype(np.float32) * 1.5
    w_post = (1.0 + 0.2 * rng.standard_normal(H)).astype(np.float32)
    gate_a = (1.0 / (1.0 + np.exp(-rng.standard_normal(H)))).astype(np.float32)
    gate_b = (1.0 / (1.0 + np.exp(-rng.standard_normal(H)))).astype(np.float32)
    w_pre = (1.0 + 0.2 * rng.standard_normal(H)).astype(np.float32)
    router_w = (rng.standard_normal((H, E)).astype(np.float32) * 0.05).astype(ml_dtypes.bfloat16)

    got_h, got_x, got_s = StandaloneKernel(
        func=ergo_prologue_router_kernel.func, target="trn2", _enable_simulation=True, lnc=2
    )(
        attn_out=attn_out,
        residual=residual,
        w_post_attn=w_post,
        gate_branch=gate_a,
        gate_residual=gate_b,
        w_pre_ffn=w_pre,
        router_weight=router_w,
        eps=EPS,
    )
    ref_h, ref_x, ref_s = prologue_router_reference(
        torch.from_numpy(np.asarray(attn_out, np.float32).copy()).to(torch.bfloat16),
        torch.from_numpy(residual),
        torch.from_numpy(w_post),
        torch.from_numpy(gate_a),
        torch.from_numpy(gate_b),
        torch.from_numpy(w_pre),
        torch.from_numpy(np.asarray(router_w, np.float32).copy()).to(torch.bfloat16),
        eps=EPS,
    )
    torch.testing.assert_close(torch.from_numpy(np.asarray(got_h, np.float32).copy()), ref_h, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        torch.from_numpy(np.asarray(got_x, np.float32).copy()).to(torch.bfloat16), ref_x, rtol=1e-2, atol=2e-2
    )
    torch.testing.assert_close(torch.from_numpy(np.asarray(got_s, np.float32).copy()), ref_s, rtol=2e-3, atol=5e-3)
