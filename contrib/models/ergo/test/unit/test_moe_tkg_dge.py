# SPDX-License-Identifier: Apache-2.0
"""Tests for VLLM_NEURON_ERGO_TKG_DGE and VLLM_NEURON_ERGO_TKG_NBUF switches."""

import os
import sys
import types

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest
import torch

from ergo_neuron import moe as M


class _FakeTPGroup:
    world_size = 1
    rank_in_group = 0
    rank_in_group_tensor = None


def _make_moe(monkeypatch, experts_mxfp4=False):
    from ergo_neuron.config import ErgoConfig

    monkeypatch.setattr(M, "get_tp_group", lambda: _FakeTPGroup())
    monkeypatch.setattr(M, "_EXPERTS_MXFP4", experts_mxfp4)
    cfg = ErgoConfig(
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        first_dense_intermediate_size=256,
        moe_intermediate_size=256,
        shared_intermediate_size=256,
        num_experts=4,
        num_experts_per_tok=2,
    )
    return M.ErgoMoE(cfg)


def test_tkg_dge_and_nbuf_defaults(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_ERGO_TKG_DGE", raising=False)
    monkeypatch.delenv("VLLM_NEURON_ERGO_TKG_NBUF", raising=False)
    assert M.tkg_dge_mode() == "auto"
    assert M.tkg_nbuf() == 6


@pytest.mark.parametrize("raw,expected", [("auto", "auto"), ("AUTO", "auto"), ("hw", "hw"), ("hw2", "hw2"), (" HW2 ", "hw2")])
def test_tkg_dge_valid_values(monkeypatch, raw, expected):
    monkeypatch.setenv("VLLM_NEURON_ERGO_TKG_DGE", raw)
    assert M.tkg_dge_mode() == expected


@pytest.mark.parametrize("bad", ["sw", "hw3", "1", "invalid"])
def test_tkg_dge_rejects_invalid_values(monkeypatch, bad):
    monkeypatch.setenv("VLLM_NEURON_ERGO_TKG_DGE", bad)
    with pytest.raises(ValueError, match="VLLM_NEURON_ERGO_TKG_DGE"):
        M.tkg_dge_mode()


@pytest.mark.parametrize("raw,expected", [("2", 2), ("4", 4), ("6", 6), (" 6 ", 6)])
def test_tkg_nbuf_valid_values(monkeypatch, raw, expected):
    monkeypatch.setenv("VLLM_NEURON_ERGO_TKG_NBUF", raw)
    assert M.tkg_nbuf() == expected


@pytest.mark.parametrize("bad", ["0", "-2", "abc", "4.5"])
def test_tkg_nbuf_rejects_invalid_values(monkeypatch, bad):
    monkeypatch.setenv("VLLM_NEURON_ERGO_TKG_NBUF", bad)
    with pytest.raises(ValueError, match="VLLM_NEURON_ERGO_TKG_NBUF"):
        M.tkg_nbuf()


def test_dispatch_propagates_dge_and_nbuf_without_coupling(monkeypatch):
    captured = []

    def fake_wrap_nki(kernel):
        class _Launcher:
            def __getitem__(self, grid):
                def _call(**kwargs):
                    captured.append((getattr(kernel, "__name__", str(kernel)), kwargs.get("dge"), kwargs.get("nbuf")))
                    x = kwargs["x"]
                    if "up_codes" in kwargs:
                        E = kwargs["up_codes"].shape[0]
                        return torch.zeros(2, E, x.shape[0], x.shape[1], dtype=torch.float32)
                    if "idx" in kwargs:
                        NI = kwargs["idx"].shape[0]
                        return torch.zeros(2, NI, 32, x.shape[1], dtype=torch.float32)
                    return torch.zeros_like(x, dtype=torch.float32)

                return _call

        return _Launcher()

    stub = types.ModuleType("libtorch_neuronx_lite.nki.nki_hop")
    stub.wrap_nki = fake_wrap_nki
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.nki.nki_hop", stub)

    moe = _make_moe(monkeypatch, experts_mxfp4=False)
    x = torch.randn(4, 256, dtype=torch.bfloat16)
    comb = torch.zeros(4, 4, dtype=torch.float32)
    comb[0, 1] = 1.0

    # Default: dge="auto", nbuf=6
    monkeypatch.delenv("VLLM_NEURON_ERGO_TKG_DGE", raising=False)
    monkeypatch.delenv("VLLM_NEURON_ERGO_TKG_NBUF", raising=False)
    moe._routed_tkg(x, comb)
    assert captured[-1][1:] == ("auto", 6)

    # Enabling DGE="hw2" must not change nbuf
    monkeypatch.setenv("VLLM_NEURON_ERGO_TKG_DGE", "hw2")
    moe._routed_tkg(x, comb)
    assert captured[-1][1:] == ("hw2", 6)

    # Enabling NBUF=4 must not change DGE
    monkeypatch.delenv("VLLM_NEURON_ERGO_TKG_DGE", raising=False)
    monkeypatch.setenv("VLLM_NEURON_ERGO_TKG_NBUF", "4")
    moe._routed_tkg_rows(x, comb)
    assert captured[-1][1:] == ("auto", 4)

    # Both together on rows & MXFP4 (MXFP4 keeps nbuf=4)
    monkeypatch.setenv("VLLM_NEURON_ERGO_TKG_DGE", "hw2")
    monkeypatch.setenv("VLLM_NEURON_ERGO_TKG_NBUF", "4")
    moe_mx = _make_moe(monkeypatch, experts_mxfp4=True)
    moe_mx._routed_tkg_mx(x, comb)
    assert captured[-1][1:] == ("hw2", 4)


@pytest.mark.parametrize("dge", ["auto", "hw", "hw2"])
@pytest.mark.parametrize("fmt", ["e5m2", "e4m3"])
def test_moe_tkg_ctl_dge_modes_nki_sim_bit_identical(dge, fmt):
    nki = pytest.importorskip("nki")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    from ergo_neuron.kernels.moe_tkg import ergo_moe_tkg_ctl_kernel

    E, T, H, I = 4, 8, 2048, 1024
    ndt = ml_dtypes.float8_e5m2 if fmt == "e5m2" else ml_dtypes.float8_e4m3fn
    rng = np.random.default_rng(42)
    x = rng.standard_normal((T, H)).astype(np.float32).astype(ml_dtypes.bfloat16)
    up = (rng.standard_normal((E, H, I)).astype(np.float32) * 0.25).clip(-48, 48).astype(ndt)
    dn = (rng.standard_normal((E, I, H)).astype(np.float32) * 0.25).clip(-48, 48).astype(ndt)
    up_s = np.exp2(rng.integers(-3, 1, (E, I))).astype(np.float32)
    dn_s = np.exp2(rng.integers(-3, 1, (E, H))).astype(np.float32)
    norm_w = (1.0 + 0.1 * rng.standard_normal((E, H))).astype(np.float32)
    comb = np.zeros((E, T), dtype=np.float32)
    comb[1] = rng.random(T).astype(np.float32)
    comb[3] = rng.random(T).astype(np.float32)
    ids = np.array([1, 3, 0, 2], dtype=np.int32).reshape(1, E, 1)
    count = np.array([[2]], dtype=np.int32)

    ref = np.asarray(
        nki.simulate(ergo_moe_tkg_ctl_kernel)(
            x=x, ids=ids, count=count,
            up_weight=up, up_scale=up_s, down_weight=dn,
            down_scale=dn_s, expert_norm=norm_w, comb=comb,
            eps=1e-6, dge="auto", nbuf=6,
        ),
        np.float32,
    )
    got = np.asarray(
        nki.simulate(ergo_moe_tkg_ctl_kernel)(
            x=x, ids=ids, count=count,
            up_weight=up, up_scale=up_s, down_weight=dn,
            down_scale=dn_s, expert_norm=norm_w, comb=comb,
            eps=1e-6, dge=dge, nbuf=6,
        ),
        np.float32,
    )
    assert np.array_equal(got, ref)


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("ERGO_RUN_BIRSIM") != "1", reason="opt-in: set ERGO_RUN_BIRSIM=1")
@pytest.mark.parametrize("T", [1, 16, 32])
def test_moe_tkg_hw2_birsim_production_shape(T):
    pytest.importorskip("nki")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    from nki.framework.compiled import StandaloneKernel

    from ergo_neuron.kernels.moe_tkg import ergo_moe_tkg_ctl_kernel

    E, H, I = 4, 8192, 4096
    rng = np.random.default_rng(700 + T)
    x = rng.standard_normal((T, H)).astype(np.float32).astype(ml_dtypes.bfloat16)
    up = (rng.standard_normal((E, H, I)).astype(np.float32) * 0.25).clip(-48, 48).astype(ml_dtypes.float8_e5m2)
    dn = (rng.standard_normal((E, I, H)).astype(np.float32) * 0.25).clip(-48, 48).astype(ml_dtypes.float8_e5m2)
    up_s = np.exp2(rng.integers(-3, 1, (E, I))).astype(np.float32)
    dn_s = np.exp2(rng.integers(-3, 1, (E, H))).astype(np.float32)
    norm_w = (1.0 + 0.1 * rng.standard_normal((E, H))).astype(np.float32)
    comb = np.zeros((E, T), dtype=np.float32)
    comb[2] = rng.random(T).astype(np.float32)
    ids = np.array([2, 0, 1, 3], dtype=np.int32).reshape(1, E, 1)
    count = np.array([[1]], dtype=np.int32)

    got = np.asarray(
        StandaloneKernel(func=ergo_moe_tkg_ctl_kernel.func, target="trn2", _enable_simulation=True, lnc=2)(
            x=x, ids=ids, count=count,
            up_weight=up, up_scale=up_s, down_weight=dn,
            down_scale=dn_s, expert_norm=norm_w, comb=comb,
            eps=1e-6, dge="hw2", nbuf=6,
        ),
        np.float32,
    )
    assert got.shape == (T, H) and np.isfinite(got).all()
