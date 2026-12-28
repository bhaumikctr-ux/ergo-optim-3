# SPDX-License-Identifier: Apache-2.0
"""Unit tests for NeuronWorker._get_byte_used_from_model storage deduplication."""

from __future__ import annotations

import os
import types

import torch
import torch.nn as nn

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker


def _make_worker(model, drafter_model=None) -> NeuronWorker:
    worker = object.__new__(NeuronWorker)
    drafter = (
        types.SimpleNamespace(model=drafter_model)
        if drafter_model is not None
        else None
    )
    worker.model_runner = types.SimpleNamespace(model=model, drafter=drafter)
    return worker


class _TinyTarget(nn.Module):
    def __init__(self, device: str = "cpu"):
        super().__init__()
        self.embed = nn.Parameter(torch.empty((64, 32), dtype=torch.float32, device=device))
        self.lm_head = nn.Parameter(torch.empty((64, 32), dtype=torch.bfloat16, device=device))
        self.register_buffer("rope", torch.empty((16, 16), dtype=torch.float32, device=device))


class _TinyDrafter(nn.Module):
    def __init__(self, target: _TinyTarget | None = None, *, alias: bool = False, wrap_alias: bool = False, device: str = "cpu"):
        super().__init__()
        if alias and target is not None:
            self.embed = (
                nn.Parameter(target.embed.data, requires_grad=False)
                if wrap_alias
                else target.embed
            )
            self.lm_head = (
                nn.Parameter(target.lm_head.data, requires_grad=False)
                if wrap_alias
                else target.lm_head
            )
        else:
            self.embed = nn.Parameter(torch.empty((64, 32), dtype=torch.float32, device=device))
            self.lm_head = nn.Parameter(torch.empty((64, 32), dtype=torch.bfloat16, device=device))
        self.fc = nn.Parameter(torch.empty((32, 32), dtype=torch.bfloat16, device=device))
        self.register_buffer("ring", torch.empty((8, 32), dtype=torch.bfloat16, device=device))


def test_aliased_drafter_params_counted_once():
    target = _TinyTarget()
    drafter = _TinyDrafter(target, alias=True)
    worker = _make_worker(target, drafter)

    expected = (
        target.embed.nbytes
        + target.lm_head.nbytes
        + target.rope.nbytes
        + drafter.fc.nbytes
        + drafter.ring.nbytes
    )
    assert worker._get_byte_used_from_model() == expected


def test_wrapped_same_storage_alias_counted_once():
    target = _TinyTarget()
    drafter = _TinyDrafter(target, alias=True, wrap_alias=True)
    worker = _make_worker(target, drafter)

    expected = (
        target.embed.nbytes
        + target.lm_head.nbytes
        + target.rope.nbytes
        + drafter.fc.nbytes
        + drafter.ring.nbytes
    )
    assert worker._get_byte_used_from_model() == expected


def test_non_aliased_drafter_params_counted_separately():
    target = _TinyTarget()
    drafter = _TinyDrafter(alias=False)
    worker = _make_worker(target, drafter)

    expected = (
        target.embed.nbytes
        + target.lm_head.nbytes
        + target.rope.nbytes
        + drafter.embed.nbytes
        + drafter.lm_head.nbytes
        + drafter.fc.nbytes
        + drafter.ring.nbytes
    )
    assert worker._get_byte_used_from_model() == expected


def test_drafter_none_unchanged():
    target = _TinyTarget()
    worker = _make_worker(target, None)
    expected = target.embed.nbytes + target.lm_head.nbytes + target.rope.nbytes
    assert worker._get_byte_used_from_model() == expected


def test_disjoint_slices_of_shared_storage_counted_separately():
    slab = torch.empty(128, dtype=torch.float32)

    class _Sliced(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("a", slab[:64])
            self.register_buffer("b", slab[64:])

    worker = _make_worker(_Sliced(), None)
    assert worker._get_byte_used_from_model() == slab.nbytes


def test_meta_and_mock_tensors_with_zero_data_ptr_deduplicate_safely():
    # Meta tensors have data_ptr() == 0: identical nn.Parameter aliases still dedup via id(t).
    target_meta = _TinyTarget(device="meta")
    drafter_meta = _TinyDrafter(target_meta, alias=True, device="meta")
    worker_meta = _make_worker(target_meta, drafter_meta)
    expected_meta = (
        target_meta.embed.nbytes
        + target_meta.lm_head.nbytes
        + target_meta.rope.nbytes
        + drafter_meta.fc.nbytes
        + drafter_meta.ring.nbytes
    )
    assert worker_meta._get_byte_used_from_model() == expected_meta

    # Mock tensors raising on data_ptr()/untyped_storage(): safe fallback to id(t).
    class _MockTensor:
        def __init__(self, nbytes: int):
            self.nbytes = nbytes

        def data_ptr(self):
            raise RuntimeError("no data_ptr on mock")

        def untyped_storage(self):
            raise RuntimeError("no storage on mock")

    shared = _MockTensor(1024)
    unique_a = _MockTensor(512)
    unique_b = _MockTensor(256)
    m_target = types.SimpleNamespace(
        parameters=lambda: [shared, unique_a],
        buffers=lambda: [],
    )
    m_drafter = types.SimpleNamespace(
        parameters=lambda: [shared, unique_b],
        buffers=lambda: [],
    )
    worker_mock = _make_worker(m_target, m_drafter)
    assert worker_mock._get_byte_used_from_model() == 1024 + 512 + 256
