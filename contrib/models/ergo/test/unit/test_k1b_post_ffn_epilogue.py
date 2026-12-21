# SPDX-License-Identifier: Apache-2.0
"""Tests for K1b: Fused Post-FFN Epilogue + Next-Layer Input RMSNorm (VLLM_NEURON_ERGO_FUSED_POST_FFN)."""

import os
import sys
import types

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest
import torch

from ergo_neuron import model as EM
from ergo_neuron.kernels.post_ffn_epilogue import (
    ergo_post_ffn_epilogue_kernel,
    post_ffn_epilogue_reference,
)

EPS = 1e-12


def test_fused_post_ffn_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", raising=False)
    assert EM.fused_post_ffn() is False
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", "0")
    assert EM.fused_post_ffn() is False
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", "1")
    assert EM.fused_post_ffn() is True


def test_use_fused_post_ffn_guards(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", "1")
    monkeypatch.setattr("vllm_neuron.utils.neuron_utils.can_run_kernel", lambda x: True)

    x_ok = torch.zeros(16, 512, dtype=torch.float32)
    assert EM._use_fused_post_ffn(x_ok, is_decode=True, dense=False, attn_only=False, has_next_norm=True, dtype=torch.bfloat16)
    # Disabled on prefill, dense layer 0, attn_only, final layer (no next norm), T > 128, non-bf16, odd H
    assert not EM._use_fused_post_ffn(x_ok, is_decode=False, dense=False, attn_only=False, has_next_norm=True, dtype=torch.bfloat16)
    assert not EM._use_fused_post_ffn(x_ok, is_decode=True, dense=True, attn_only=False, has_next_norm=True, dtype=torch.bfloat16)
    assert not EM._use_fused_post_ffn(x_ok, is_decode=True, dense=False, attn_only=True, has_next_norm=True, dtype=torch.bfloat16)
    assert not EM._use_fused_post_ffn(x_ok, is_decode=True, dense=False, attn_only=False, has_next_norm=False, dtype=torch.bfloat16)
    assert not EM._use_fused_post_ffn(torch.zeros(129, 512), is_decode=True, dense=False, attn_only=False, has_next_norm=True, dtype=torch.bfloat16)
    assert not EM._use_fused_post_ffn(x_ok, is_decode=True, dense=False, attn_only=False, has_next_norm=True, dtype=torch.float32)
    assert not EM._use_fused_post_ffn(torch.zeros(16, 513), is_decode=True, dense=False, attn_only=False, has_next_norm=True, dtype=torch.bfloat16)

    # Off when flag is unset
    monkeypatch.delenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", raising=False)
    assert not EM._use_fused_post_ffn(x_ok, is_decode=True, dense=False, attn_only=False, has_next_norm=True, dtype=torch.bfloat16)


@pytest.mark.parametrize("T", [1, 2, 4, 8, 16, 32, 64, 128])
@pytest.mark.parametrize("in_fp32", [True, False])
def test_post_ffn_epilogue_kernel_nki_sim_parity(T, in_fp32):
    nki = pytest.importorskip("nki")
    H = 512
    g = torch.Generator().manual_seed(1000 + T * 7 + int(in_fp32))
    dt = torch.float32 if in_fp32 else torch.bfloat16
    routed = (torch.randn(T, H, generator=g) * 1.3).to(dt)
    shared = (torch.randn(T, H, generator=g) * 1.1).to(dt)
    residual = torch.randn(T, H, generator=g, dtype=torch.float32) * 1.5
    w_shared = 1.0 + 0.2 * torch.randn(H, generator=g, dtype=torch.float32)
    w_post = 1.0 + 0.2 * torch.randn(H, generator=g, dtype=torch.float32)
    gate_a = torch.sigmoid(torch.randn(H, generator=g, dtype=torch.float32))
    gate_b = torch.sigmoid(torch.randn(H, generator=g, dtype=torch.float32))
    w_next = 1.0 + 0.2 * torch.randn(H, generator=g, dtype=torch.float32)

    ref_h, ref_x = post_ffn_epilogue_reference(
        routed, shared, residual, w_shared, w_post, gate_a, gate_b, w_next, eps=EPS
    )
    got_h, got_x = nki.simulate(ergo_post_ffn_epilogue_kernel)(
        routed=routed,
        shared=shared,
        residual=residual,
        w_shared_norm=w_shared,
        w_post_ffn=w_post,
        gate_branch=gate_a,
        gate_residual=gate_b,
        w_next_input_norm=w_next,
        eps=EPS,
    )
    got_h_t = torch.as_tensor(got_h)
    got_x_t = torch.as_tensor(got_x)
    assert got_h_t.shape == (T, H) and got_h_t.dtype == torch.float32
    assert got_x_t.shape == (T, H) and got_x_t.dtype == torch.bfloat16
    torch.testing.assert_close(got_h_t, ref_h, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_x_t, ref_x, rtol=1e-2, atol=2e-2)


def test_ergo_model_multi_layer_k1b_matches_baseline_and_preserves_aux(monkeypatch):
    """Multi-layer ErgoModel with K1b enabled matches default-off baseline, skips layer 0 & final layer,
    preserves aux_hidden_state_layers (DSpark), and keeps prefill untouched."""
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
        num_hidden_layers=4,  # layer 0 dense, layers 1,2,3 MoE -> K1b fires on layers 1 & 2 only
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        first_dense_intermediate_size=256,
        num_dense_blocks=1,
        moe_intermediate_size=256,
        shared_intermediate_size=256,
        num_experts=4,
        num_experts_per_tok=2,
        sliding_window=64,
        global_attention_every_n_layers=4,
    )
    model = EM.ErgoModel(cfg)
    model.aux_hidden_state_layers = [1, 2, 3]
    torch.manual_seed(123)
    with torch.no_grad():
        for p in model.parameters():
            if p.dtype in (torch.float32, torch.bfloat16):
                p.normal_(0.0, 0.05)
        class _StubAttn(torch.nn.Module):
            def __init__(self, layer_name, w):
                super().__init__()
                self.layer_name = layer_name
                self.w = w

            def forward(self, x, pos, pe, md, is_dec):
                return x @ self.w

        for layer in model.layers:
            # Replace self_attn with deterministic lightweight linear to isolate layer norm/gate/K1b flow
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

    input_ids = torch.tensor([1, 5, 9, 12], dtype=torch.long)
    positions = torch.tensor([0, 1, 2, 3], dtype=torch.int32)

    # 1) Baseline (flag off)
    monkeypatch.delenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", raising=False)
    base_h, base_aux = model(input_ids, positions, None, rank=None, is_decode=True)

    # 2) K1b enabled via wrap_nki hooked to post_ffn_epilogue_reference
    k1b_calls = []

    def fake_wrap_nki(kernel):
        class _Launcher:
            def __getitem__(self, grid):
                def _call(*args, **kwargs):
                    k1b_calls.append((kernel.__name__, grid))
                    return post_ffn_epilogue_reference(*args, **kwargs)

                return _call

        return _Launcher()

    stub = types.ModuleType("libtorch_neuronx_lite.nki.nki_hop")
    stub.wrap_nki = fake_wrap_nki
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.nki.nki_hop", stub)
    monkeypatch.setattr("vllm_neuron.utils.neuron_utils.can_run_kernel", lambda x: True)
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", "1")

    k1b_h, k1b_aux = model(input_ids, positions, None, rank=None, is_decode=True)
    # Must fire on layers 1 and 2 only (NOT layer 0 dense, NOT layer 3 final)
    assert len(k1b_calls) == 2
    assert all(name == "ergo_post_ffn_epilogue_kernel" for name, _ in k1b_calls)
    torch.testing.assert_close(k1b_h, base_h, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k1b_aux, base_aux, rtol=1e-5, atol=1e-5)

    # 3) Prefill (is_decode=False): K1b must NOT fire
    k1b_calls.clear()
    prefill_h, prefill_aux = model(input_ids, positions, None, rank=None, is_decode=False)
    assert len(k1b_calls) == 0
    torch.testing.assert_close(prefill_h, base_h, rtol=1e-5, atol=1e-5)


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("ERGO_RUN_BIRSIM") != "1", reason="opt-in: set ERGO_RUN_BIRSIM=1")
@pytest.mark.parametrize("T", [1, 16, 32, 64, 128])
def test_k1b_birsim_production_shape(T):
    pytest.importorskip("nki")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    from nki.framework.compiled import StandaloneKernel

    H = 8192
    rng = np.random.default_rng(800 + T)
    routed = rng.standard_normal((T, H)).astype(np.float32) * 1.2
    shared = rng.standard_normal((T, H)).astype(np.float32) * 1.1
    residual = rng.standard_normal((T, H)).astype(np.float32) * 1.5
    w_shared = (1.0 + 0.2 * rng.standard_normal(H)).astype(np.float32)
    w_post = (1.0 + 0.2 * rng.standard_normal(H)).astype(np.float32)
    gate_a = (1.0 / (1.0 + np.exp(-rng.standard_normal(H)))).astype(np.float32)
    gate_b = (1.0 / (1.0 + np.exp(-rng.standard_normal(H)))).astype(np.float32)
    w_next = (1.0 + 0.2 * rng.standard_normal(H)).astype(np.float32)

    got_h, got_x = StandaloneKernel(
        func=ergo_post_ffn_epilogue_kernel.func, target="trn2", _enable_simulation=True, lnc=2
    )(
        routed=routed,
        shared=shared,
        residual=residual,
        w_shared_norm=w_shared,
        w_post_ffn=w_post,
        gate_branch=gate_a,
        gate_residual=gate_b,
        w_next_input_norm=w_next,
        eps=EPS,
    )
    ref_h, ref_x = post_ffn_epilogue_reference(
        torch.from_numpy(routed),
        torch.from_numpy(shared),
        torch.from_numpy(residual),
        torch.from_numpy(w_shared),
        torch.from_numpy(w_post),
        torch.from_numpy(gate_a),
        torch.from_numpy(gate_b),
        torch.from_numpy(w_next),
        eps=EPS,
    )
    torch.testing.assert_close(torch.from_numpy(np.asarray(got_h, np.float32).copy()), ref_h, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        torch.from_numpy(np.asarray(got_x, np.float32).copy()).to(torch.bfloat16), ref_x, rtol=1e-2, atol=2e-2
    )
