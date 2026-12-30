# SPDX-License-Identifier: Apache-2.0
"""Rigorous adversarial tests for Step 1A:
- Interval-merged storage deduplication in ``NeuronWorker._get_byte_used_from_model``
  across CPU, live, ``meta`` (``VLLM_NEURON_CPU_COMPILE=1``), wrapped-alias,
  overlapping/disjoint slice, 0-byte, MXFP4 parameter, and mock tensors.
- ``DFlashProposer.compile_and_load_draft_model`` mirroring ``alias_target_head``
  on the ``CPU_COMPILE=1`` ``meta`` path when ``VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD=1``.
- ``inductor_cache._kv_cache_sizing`` keying ``draft_alias_before_load`` only when ON.
"""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import vllm_neuron.vllm.inductor_cache as IC
import vllm_neuron.vllm.spec_decode.dflash as dflash_mod
from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker


def _make_worker(model: nn.Module, drafter_model: nn.Module | None = None) -> NeuronWorker:
    w = object.__new__(NeuronWorker)
    drafter = None if drafter_model is None else SimpleNamespace(model=drafter_model)
    w.model_runner = SimpleNamespace(model=model, drafter=drafter)
    return w


class _TargetMod(nn.Module):
    def __init__(self, device: str = "cpu", *, mxfp4: bool = False):
        super().__init__()
        self.embed = nn.Parameter(torch.empty(64, 32, dtype=torch.bfloat16, device=device))
        self.lm_head = nn.Parameter(torch.empty(64, 32, dtype=torch.bfloat16, device=device))
        self.proj = nn.Parameter(torch.empty(32, 32, dtype=torch.bfloat16, device=device))
        self.register_buffer("cos_sin", torch.empty(16, 16, dtype=torch.float32, device=device))
        if mxfp4:
            self.up_codes = nn.Parameter(
                torch.empty(4, 2, 32, 16, dtype=torch.uint8, device=device),
                requires_grad=False,
            )
            self.up_sc = nn.Parameter(
                torch.empty(4, 2, 1, 32, dtype=torch.uint8, device=device),
                requires_grad=False,
            )
            self.dn_codes = nn.Parameter(
                torch.empty(4, 64, 16, dtype=torch.uint8, device=device),
                requires_grad=False,
            )
            self.dn_sc = nn.Parameter(
                torch.empty(4, 2, 32, dtype=torch.uint8, device=device),
                requires_grad=False,
            )


class _DraftMod(nn.Module):
    def __init__(self, target: _TargetMod | None, *, mode: str = "separate", device: str = "cpu"):
        super().__init__()
        if mode == "separate" or target is None:
            self.embed = nn.Parameter(torch.empty(64, 32, dtype=torch.bfloat16, device=device))
            self.lm_head = nn.Parameter(torch.empty(64, 32, dtype=torch.bfloat16, device=device))
        elif mode == "direct_alias":
            self.embed = target.embed
            self.lm_head = target.lm_head
        elif mode == "wrapped_alias":
            # Different Parameter object wrapping the exact same underlying storage!
            self.embed = nn.Parameter(target.embed.data, requires_grad=False)
            self.lm_head = nn.Parameter(target.lm_head.data, requires_grad=False)
        elif mode == "partial_alias":
            self.embed = target.embed
            self.lm_head = nn.Parameter(torch.empty(64, 32, dtype=torch.bfloat16, device=device))
        self.draft_layer = nn.Parameter(torch.empty(16, 32, dtype=torch.bfloat16, device=device))
        self.register_buffer("ring_buf", torch.empty(8, 32, dtype=torch.bfloat16, device=device))


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("mxfp4", [False, True])
def test_1a_direct_and_wrapped_aliases_dedup_identically_on_cpu_and_meta(device, mxfp4):
    """Both direct aliases and wrapped nn.Parameter(target.w.data) must dedup identically
    on live CPU tensors AND meta tensors (CPU_COMPILE=1 parity) for FP8 and MXFP4 models."""
    target = _TargetMod(device=device, mxfp4=mxfp4)
    target_bytes = sum(t.nbytes for t in (*target.parameters(), *target.buffers()))

    draft_sep = _DraftMod(target, mode="separate", device=device)
    draft_direct = _DraftMod(target, mode="direct_alias", device=device)
    draft_wrapped = _DraftMod(target, mode="wrapped_alias", device=device)
    draft_partial = _DraftMod(target, mode="partial_alias", device=device)

    unique_draft = draft_sep.draft_layer.nbytes + draft_sep.ring_buf.nbytes
    shared_pair = target.embed.nbytes + target.lm_head.nbytes

    assert _make_worker(target, None)._get_byte_used_from_model() == target_bytes
    assert _make_worker(target, draft_sep)._get_byte_used_from_model() == (
        target_bytes + shared_pair + unique_draft
    )
    assert _make_worker(target, draft_direct)._get_byte_used_from_model() == (
        target_bytes + unique_draft
    )
    assert _make_worker(target, draft_wrapped)._get_byte_used_from_model() == (
        target_bytes + unique_draft
    )
    assert _make_worker(target, draft_partial)._get_byte_used_from_model() == (
        target_bytes + target.lm_head.nbytes + unique_draft
    )


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_1a_cpu_and_meta_compute_exact_same_bytes_for_identical_architecture(device):
    """CPU and meta models with identical aliasing yield byte-identical KV weight accounting."""
    t_cpu = _TargetMod("cpu", mxfp4=True)
    d_cpu = _DraftMod(t_cpu, mode="wrapped_alias", device="cpu")
    t_dev = _TargetMod(device, mxfp4=True)
    d_dev = _DraftMod(t_dev, mode="wrapped_alias", device=device)
    assert (
        _make_worker(t_cpu, d_cpu)._get_byte_used_from_model()
        == _make_worker(t_dev, d_dev)._get_byte_used_from_model()
    )


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_1a_overlapping_and_disjoint_slices_interval_merge_exactly(device):
    """Views sharing one backing storage (contiguous OR non-contiguous/strided) count the
    backing storage allocation exactly once without undercounting strided views."""
    slab = torch.empty(1024, dtype=torch.bfloat16, device=device)  # 2048 bytes

    class _OverlappingMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.full = nn.Parameter(slab, requires_grad=False)
            self.prefix = nn.Parameter(slab[:256], requires_grad=False)
            self.middle = nn.Parameter(slab[128:640], requires_grad=False)

    assert _make_worker(_OverlappingMod())._get_byte_used_from_model() == 2048

    class _DisjointMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Parameter(slab[0:100], requires_grad=False)
            self.b = nn.Parameter(slab[200:350], requires_grad=False)
            self.c = nn.Parameter(slab[300:450], requires_grad=False)

    # All 3 views pin the full 2048-byte backing storage in HBM.
    assert _make_worker(_DisjointMod())._get_byte_used_from_model() == 2048

    base2d = torch.empty(100, 100, dtype=torch.float32, device=device)  # 40,000 bytes

    class _StridedMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.left = nn.Parameter(base2d[:, :50], requires_grad=False)
            self.right = nn.Parameter(base2d[:, 50:], requires_grad=False)

    # Must count full 40,000-byte storage (NOT 20,200-byte contiguous offset+nbytes undercount).
    assert _make_worker(_StridedMod())._get_byte_used_from_model() == 40000


def test_1a_zero_byte_and_mock_tensors_handled_safely():
    """0-byte tensors are skipped; non-tensor mocks fall back to id(tensor) without crashing."""
    empty_t = torch.empty(0, dtype=torch.bfloat16)
    mock_a = SimpleNamespace(nbytes=1024)
    mock_b = SimpleNamespace(nbytes=2048)
    mock_zero = SimpleNamespace(nbytes=0)

    class _MockMod:
        def parameters(self):
            return [empty_t, mock_a, mock_zero]

        def buffers(self):
            return [mock_b]

    class _MockDraft:
        def parameters(self):
            return [mock_a]  # same mock object -> same ("id", id(mock_a)) -> deduped!

        def buffers(self):
            return [SimpleNamespace(nbytes=512)]

    assert _make_worker(_MockMod(), _MockDraft())._get_byte_used_from_model() == 1024 + 2048 + 512


def test_1a_shared_buffers_between_target_and_drafter_deduplicated():
    """Aliased buffers (e.g. RoPE caches or shared scales) are counted once across target+drafter."""
    shared_buf = torch.empty(128, 64, dtype=torch.float32)

    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("buf", shared_buf)

    assert _make_worker(_M(), _M())._get_byte_used_from_model() == shared_buf.nbytes


def test_1a_64_rank_spmd_determinism():
    """64 independent rank instantiations with distinct data_ptr()s compute identical totals."""
    totals = set()
    for _ in range(64):
        t = _TargetMod("cpu", mxfp4=True)
        d = _DraftMod(t, mode="direct_alias", device="cpu")
        totals.add(_make_worker(t, d)._get_byte_used_from_model())
    assert len(totals) == 1


@pytest.mark.parametrize("alias_env", ["0", "1"])
def test_1a_dflash_cpu_compile_mirrors_alias_target_head(monkeypatch, alias_env):
    """Under VLLM_NEURON_CPU_COMPILE=1 + VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD=1,
    DFlashProposer must alias target_model on the meta draft model so KV sizing matches Trn2."""
    calls: list[str] = []

    class _FakeDraft(nn.Module):
        @classmethod
        def from_configs(cls, **kw):
            return cls()

        def to(self, dev):
            calls.append(f"to:{dev}")
            return self

        def alias_target_head(self, target):
            calls.append("alias")

    class _StopAfterMeta(RuntimeError):
        pass

    monkeypatch.setenv("VLLM_NEURON_CPU_COMPILE", "1")
    monkeypatch.setenv("VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD", alias_env)
    monkeypatch.setattr(dflash_mod, "get_models", lambda: [("Fake", _FakeDraft)])
    monkeypatch.setattr(
        dflash_mod.envs,
        "get_compile_backend_name",
        lambda: (_ for _ in ()).throw(_StopAfterMeta()),
    )

    proposer = object.__new__(dflash_mod.DFlashProposer)
    proposer.draft_model_config = SimpleNamespace(
        architecture="Fake", hf_config=SimpleNamespace(hidden_size=8)
    )
    proposer.on_device_sampling = False
    proposer.num_speculative_tokens = 7
    proposer.speculative_config = SimpleNamespace(model="draft")
    proposer.device = torch.device("cpu")
    proposer.vllm_config = SimpleNamespace(load_config=SimpleNamespace(download_dir=None))
    proposer._target_weights_aliased = False

    with pytest.raises(_StopAfterMeta):
        proposer.compile_and_load_draft_model(0, 8, None, target_model=object())

    if alias_env == "1":
        assert calls == ["to:meta", "alias"]
        assert proposer._target_weights_aliased is True
    else:
        assert calls == ["to:meta"]
        assert proposer._target_weights_aliased is False


def test_1a_inductor_cache_kv_sizing_keys_draft_alias_only_when_enabled(monkeypatch):
    """Default DRAFT_ALIAS_BEFORE_LOAD=0 must NOT alter _kv_cache_sizing keys;
    DRAFT_ALIAS_BEFORE_LOAD=1 MUST change _kv_cache_sizing for dspark/dflash
    while leaving non-spec configs unchanged."""
    cache_cfg = SimpleNamespace(
        gpu_memory_utilization=0.80,
        num_gpu_blocks_override=None,
        kv_cache_memory_bytes=None,
    )
    cfg_spec = SimpleNamespace(
        cache_config=cache_cfg,
        speculative_config=SimpleNamespace(method="dspark"),
    )
    cfg_nospec = SimpleNamespace(cache_config=cache_cfg, speculative_config=None)
    monkeypatch.delenv("VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD", raising=False)
    monkeypatch.delenv("VLLM_NEURON_KV_SPLIT_POOL", raising=False)
    off = IC._kv_cache_sizing(cfg_spec)
    assert "draft_alias_before_load" not in off

    monkeypatch.setenv("VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD", "0")
    assert IC._kv_cache_sizing(cfg_spec) == off

    monkeypatch.setenv("VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD", "1")
    on = IC._kv_cache_sizing(cfg_spec)
    assert on["draft_alias_before_load"] is True
    assert on != off
    assert "draft_alias_before_load" not in IC._kv_cache_sizing(cfg_nospec)
