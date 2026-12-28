# SPDX-License-Identifier: Apache-2.0
"""Unit tests for VLLM_NEURON_DSPARK_RING_LNC2 (LNC=2-split DSpark NKI ring attention kernel)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_neuron import envs
import vllm_neuron.functional.attention.ring_attention as ra
from vllm_neuron.vllm import inductor_cache


def test_ring_lnc2_flag_default_off(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_DSPARK_RING_LNC2", raising=False)
    assert envs.VLLM_NEURON_DSPARK_RING_LNC2 == 0


def test_ring_attention_lnc2_inputs_odd_and_even():
    nt = ra.ring_attention_n_tiles(
        torch.tensor([5, 511, 512, 1024, 32775], dtype=torch.int32), 32776
    )
    # Tile counts: [1, 1, 2, 3, 65] -> symmetric half counts: [1, 1, 1, 2, 33]
    mask_odd = torch.zeros((5, 8, 65 * 512), dtype=torch.bfloat16)
    mask_even, nt_half = ra.ring_attention_lnc2_inputs(mask_odd, nt)
    assert mask_even.shape == (5, 8, 66 * 512)
    assert float(mask_even[:, :, 65 * 512 :].max()) == float(
        torch.tensor(ra.NEG, dtype=torch.bfloat16)
    )
    assert nt_half.shape == (5, 128)
    assert nt_half[:, 0].tolist() == [1, 1, 1, 2, 33]
    # Every lane of the 128-wide broadcast must equal the half trip count
    assert torch.equal(nt_half, nt_half[:, :1].expand_as(nt_half))

    # Already-even tile count stays unchanged in width
    mask_already_even = torch.zeros((5, 8, 64 * 512), dtype=torch.bfloat16)
    mask_same, _ = ra.ring_attention_lnc2_inputs(mask_already_even, nt)
    assert mask_same.shape == (5, 8, 64 * 512)


def test_ring_attention_call_respects_lnc2_opt_in_flag_and_lnc_guard(monkeypatch):
    called: list[tuple[str, int]] = []

    class _FakeKernel:
        def __init__(self, name: str):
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

    # Default OFF -> single kernel
    monkeypatch.delenv("VLLM_NEURON_DSPARK_RING_LNC2", raising=False)
    ra.ring_attention_call(dummy, dummy, dummy, mask, dummy, dummy, 0.1)
    assert called[-1] == ("single", 2)

    # Enabled with LNC=2 -> lnc2 kernel
    monkeypatch.setenv("VLLM_NEURON_DSPARK_RING_LNC2", "1")
    ra.ring_attention_call(dummy, dummy, dummy, mask, dummy, dummy, 0.1)
    assert called[-1] == ("lnc2", 2)

    # Enabled with LNC=1 -> safely falls back to single kernel
    monkeypatch.setattr(ra, "get_logical_nc_config", lambda: 1)
    ra.ring_attention_call(dummy, dummy, dummy, mask, dummy, dummy, 0.1)
    assert called[-1] == ("single", 1)


def test_ring_lnc2_compile_cache_fingerprint(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_DSPARK_RING_LNC2", raising=False)
    cfg = SimpleNamespace(
        compute_hash=lambda: "h",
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
    nc = SimpleNamespace(num_seqs_buckets=[1, 2, 4, 8, 24])
    base = inductor_cache.build_fingerprint_inputs(cfg, nc)
    assert "VLLM_NEURON_DSPARK_RING_LNC2" not in base.get("model_switches", {})

    monkeypatch.setenv("VLLM_NEURON_DSPARK_RING_LNC2", "1")
    on = inductor_cache.build_fingerprint_inputs(cfg, nc)
    assert on["model_switches"]["VLLM_NEURON_DSPARK_RING_LNC2"] == "1"
    assert inductor_cache.compute_fingerprint(on) != inductor_cache.compute_fingerprint(base)

    # Truthy variants (true/yes/on/nonzero int) match "1"; falsy variants match unset.
    for truthy in ("true", "TRUE", "yes", "on", "2"):
        monkeypatch.setenv("VLLM_NEURON_DSPARK_RING_LNC2", truthy)
        alt = inductor_cache.build_fingerprint_inputs(cfg, nc)
        assert alt["model_switches"]["VLLM_NEURON_DSPARK_RING_LNC2"] == "1"
        assert inductor_cache.compute_fingerprint(alt) == inductor_cache.compute_fingerprint(on)
    for falsy in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("VLLM_NEURON_DSPARK_RING_LNC2", falsy)
        off = inductor_cache.build_fingerprint_inputs(cfg, nc)
        assert "VLLM_NEURON_DSPARK_RING_LNC2" not in off.get("model_switches", {})
        assert inductor_cache.compute_fingerprint(off) == inductor_cache.compute_fingerprint(base)
