# SPDX-License-Identifier: Apache-2.0
"""Unit and adversarial tests for Opt 1: VLLM_NEURON_KV_SPLIT_SLIDING_AUTO_FRAC."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_neuron import envs
from vllm_neuron.vllm.patches import split_kv_pool_patch as sp


def _make_mock_vllm_and_stock(total_blocks: int, max_seqs: int = 16, max_in_flight: int = 2048):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

    g_spec = SimpleNamespace(
        __class__=FullAttentionSpec,
        block_size=32,
        page_size_bytes=16384,
        dtype=SimpleNamespace(itemsize=1),
    )
    s_spec = SimpleNamespace(
        __class__=SlidingWindowSpec,
        block_size=32,
        sliding_window=1024,
        page_size_bytes=16384,
        dtype=SimpleNamespace(itemsize=2),
    )
    # 1 global group + 3 sliding groups (matches Amazon Ergo)
    groups = [
        SimpleNamespace(kv_cache_spec=g_spec),
        SimpleNamespace(kv_cache_spec=s_spec),
        SimpleNamespace(kv_cache_spec=s_spec),
        SimpleNamespace(kv_cache_spec=s_spec),
    ]
    stock = SimpleNamespace(num_blocks=total_blocks, kv_cache_groups=groups)
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=max_seqs),
        max_in_flight_tokens=max_in_flight,
    )
    return vllm_config, stock


def test_auto_frac_default_off(monkeypatch):
    monkeypatch.delenv(sp.ENV_SLIDING_BLOCKS, raising=False)
    monkeypatch.delenv(sp.ENV_SLIDING_AUTO_FRAC, raising=False)
    assert envs.VLLM_NEURON_KV_SPLIT_SLIDING_AUTO_FRAC == 0.0
    assert sp.requested_sliding_auto_frac() == 0.0
    vc, stock = _make_mock_vllm_and_stock(total_blocks=51000)
    assert sp.resolve_sliding_blocks(vc, stock) == sp.DEFAULT_SLIDING_BLOCKS


def test_auto_frac_scales_mxfp4_budget(monkeypatch):
    monkeypatch.delenv(sp.ENV_SLIDING_BLOCKS, raising=False)
    monkeypatch.setenv(sp.ENV_SLIDING_AUTO_FRAC, "0.37")
    vc, stock = _make_mock_vllm_and_stock(total_blocks=51000, max_seqs=16, max_in_flight=4096)
    s = sp.resolve_sliding_blocks(vc, stock)
    # 0.37 * 51000 = 18870, safely above rule and leaving 32130 global blocks (> 8192)
    assert s == 18870
    assert stock.num_blocks - s == 32130


def test_explicit_sliding_blocks_takes_precedence(monkeypatch):
    monkeypatch.setenv(sp.ENV_SLIDING_BLOCKS, "19000")
    monkeypatch.setenv(sp.ENV_SLIDING_AUTO_FRAC, "0.20")
    vc, stock = _make_mock_vllm_and_stock(total_blocks=51000)
    assert sp.resolve_sliding_blocks(vc, stock) == 19000


def test_auto_frac_clamps_small_pool_never_starves_global(monkeypatch):
    monkeypatch.delenv(sp.ENV_SLIDING_BLOCKS, raising=False)
    monkeypatch.setenv(sp.ENV_SLIDING_AUTO_FRAC, "0.85")
    vc, stock = _make_mock_vllm_and_stock(total_blocks=10000, max_seqs=16, max_in_flight=2048)
    s = sp.resolve_sliding_blocks(vc, stock)
    # min_global = min(8192, 10000 // 2) = 5000 -> max_sliding = 5000
    assert s == 5000
    assert stock.num_blocks - s == 5000


@pytest.mark.parametrize("bad", ["-0.1", "0.9", "1.0", "nan", "inf", "abc"])
def test_auto_frac_rejects_invalid_values(monkeypatch, bad):
    monkeypatch.setenv(sp.ENV_SLIDING_AUTO_FRAC, bad)
    with pytest.raises(ValueError):
        sp.requested_sliding_auto_frac()
