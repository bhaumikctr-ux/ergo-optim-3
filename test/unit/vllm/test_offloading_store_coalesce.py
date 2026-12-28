# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage 1 Commit 3 async offload optimizations:

1. ``VLLM_NEURON_OFFLOAD_STORE_COALESCE`` (default OFF):
   - Coalesces multiple disjoint gate-open ``to_host=True`` ``_NrtaJob``s into one
     batched ``async_tensor_transfer_offload`` call while emitting individual
     ``TransferResult(job_id, ...)`` for every constituent job (64-rank SPMD parity).
   - Lowers store staging threshold from 4 -> 2 blocks (for 512-token sub-chunks).
   - Reaps already-landed ``_inflight`` transfers (``wait_ms=0``) BEFORE blocking
     CPU ``index_select`` load gathers, and submits urgent/store transfers ahead of
     background loads (while preserving strict block-ID conflict ordering).
   - Preserves ``READBACK_GATE``, ``_quarantine``, and coalesced constituent expiry.
2. ``VLLM_NEURON_OFFLOAD_HUGEPAGES`` (default OFF):
   - Skips ``MADV_NOHUGEPAGE`` in ``_empty_unfilled`` when enabled.
"""

from __future__ import annotations

import mmap
import os
import threading
import time
from collections import deque

import pytest
import torch

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import vllm_neuron.envs as envs
from vllm_neuron.vllm.kv_connector import neuron_offloading_connector as noc


class _FakeGate:
    def __init__(self, done_prefix: int = 10, done_graph: int = 10) -> None:
        self.done_prefix = done_prefix
        self.done_graph = done_graph

    def current(self) -> int:
        return self.done_prefix

    def graphs(self) -> int:
        return self.done_graph


class _FakeStats:
    def note(self, *args, **kwargs):
        pass

    def maybe_log(self, *args, **kwargs):
        pass


class _FakeXferStats:
    def __init__(self):
        self.calls: list[tuple] = []

    def add(self, *args, **kwargs):
        self.calls.append(args)


def _make_stub_worker(
    *,
    store_coalesce: bool,
    num_blocks: int = 16,
    page_bytes: int = 64,
    staging_bytes: int = 65536,
    gate_prefix: int = 10,
    gate_graph: int = 10,
):
    """Build a minimal async NeuronCPUOffloadingWorker without spawning a background thread."""
    w = object.__new__(noc.NeuronCPUOffloadingWorker)
    w.xfer_mode = "async"
    w._store_coalesce = store_coalesce
    w._lock = threading.Lock()
    w._pending = deque()
    w._inflight = []
    w._outstanding = set()
    w._urgent_job_ids = set()
    w._expire = set()
    w._finished = []
    w._landed = []
    w._quarantined = set()
    w._fatal = None
    w._gate = _FakeGate(done_prefix=gate_prefix, done_graph=gate_graph)
    w._job_timeout_s = {False: 30.0, True: 60.0}
    w._flush_timeout_s = 10.0
    w.verify = False
    w.verify_host_hash = False
    w._verify_device = "cpu:0"
    w.stats = _FakeStats()
    w.xfer_stats = _FakeXferStats()

    # Create deterministic device and host regions (1 group, 1 region).
    dev_tensor = torch.arange(num_blocks * page_bytes, dtype=torch.int8).view(
        num_blocks, page_bytes
    )
    host_tensor = torch.full((num_blocks, page_bytes), -1, dtype=torch.int8)
    w._device_tensors = [dev_tensor]
    w._host_tensors = [host_tensor]
    w._nrta_regions = [[(host_tensor, dev_tensor, page_bytes)]]
    w._staging_pool = noc._StagingPool(staging_bytes, lock=False)

    # Simulated async transfer ops that actually execute the copy on submit!
    events: list[tuple] = []
    next_tid = [100]
    in_progress: dict[int, bool] = {}

    def _exec_copy(to_host: bool, hosts, devs, tensor_counts, dev_ids, host_ids, blk_counts):
        tid = next_tid[0]
        next_tid[0] += 1
        events.append(("submit", "store" if to_host else "load", tid, list(dev_ids), list(host_ids)))
        t_off = 0
        b_off = 0
        for tc, bc in zip(tensor_counts, blk_counts):
            for k in range(tc):
                h_t = hosts[t_off + k]
                d_t = devs[t_off + k]
                for i in range(bc):
                    d_i = dev_ids[b_off + i]
                    h_i = host_ids[b_off + i]
                    if to_host:
                        h_t[h_i].copy_(d_t[d_i])
                    else:
                        d_t[d_i].copy_(h_t[h_i])
            t_off += tc
            b_off += bc
        in_progress[tid] = True
        return tid

    w._nrta_submit_ops = {
        True: lambda *a: _exec_copy(True, *a),
        False: lambda *a: _exec_copy(False, *a),
    }

    def _finish(tid: int, wait_ms: int) -> bool:
        events.append(("finish", tid, wait_ms))
        return in_progress.get(tid, True)

    w._nrta_finish_op = _finish
    w._nrta_status_op = lambda tid: (0, 0, 0, 0, 1)
    return w, dev_tensor, host_tensor, events, in_progress


def _make_job(
    job_id: int,
    *,
    to_host: bool,
    dev_ids: list[int],
    host_ids: list[int],
    page_bytes: int = 64,
    gate: int = 10,
    gate_graph: int = 10,
) -> noc._NrtaJob:
    return noc._NrtaJob(
        job_id=job_id,
        to_host=to_host,
        groups=[(0, list(dev_ids), list(host_ids))],
        gate=gate,
        gate_graph=gate_graph,
        num_blocks=len(dev_ids),
        num_bytes=len(dev_ids) * page_bytes,
        enqueued=time.monotonic(),
    )


def _enqueue(w, job: noc._NrtaJob) -> None:
    w._pending.append(job)
    w._outstanding.add(job.job_id)


# ---------------------------------------------------------------------------
# 1. Defaults & hugepages opt-in
# ---------------------------------------------------------------------------


def test_offload_env_defaults_are_off(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_OFFLOAD_STORE_COALESCE", raising=False)
    monkeypatch.delenv("VLLM_NEURON_OFFLOAD_HUGEPAGES", raising=False)
    assert envs.VLLM_NEURON_OFFLOAD_STORE_COALESCE is False
    assert envs.VLLM_NEURON_OFFLOAD_HUGEPAGES is False


def test_offload_hugepages_opt_in_skips_madv_nohugepage(monkeypatch):
    madvise_calls: list[int] = []
    real_mmap = mmap.mmap

    class _SpyMmap:
        def __init__(self, *args, **kwargs):
            self._buf = bytearray(args[1])

        def madvise(self, opt: int):
            madvise_calls.append(opt)

        def __buffer__(self, flags):
            return memoryview(self._buf)

    if not hasattr(mmap, "MADV_NOHUGEPAGE"):
        monkeypatch.setattr(mmap, "MADV_NOHUGEPAGE", 15, raising=False)
    monkeypatch.setattr(noc.mmap, "mmap", _SpyMmap)

    # Default OFF: MADV_NOHUGEPAGE IS called.
    monkeypatch.delenv("VLLM_NEURON_OFFLOAD_HUGEPAGES", raising=False)
    t_off = noc._empty_unfilled((4, 64))
    assert t_off.shape == (4, 64)
    assert madvise_calls == [mmap.MADV_NOHUGEPAGE]

    # Opt-in ON: MADV_NOHUGEPAGE is SKIPPED.
    madvise_calls.clear()
    monkeypatch.setenv("VLLM_NEURON_OFFLOAD_HUGEPAGES", "1")
    t_on = noc._empty_unfilled((4, 64))
    assert t_on.shape == (4, 64)
    assert madvise_calls == []
    _ = real_mmap


# ---------------------------------------------------------------------------
# 2. Default-OFF vs Coalesced multi-job store + SPMD TransferResult parity
# ---------------------------------------------------------------------------


def test_default_off_submits_stores_individually_and_keeps_4_block_staging():
    w, dev, host, events, _ = _make_stub_worker(store_coalesce=False)
    j1 = _make_job(10, to_host=True, dev_ids=[0, 1], host_ids=[7, 2])
    j2 = _make_job(11, to_host=True, dev_ids=[2, 3], host_ids=[9, 4])
    _enqueue(w, j1)
    _enqueue(w, j2)

    w._nrta_pass()

    submits = [e for e in events if e[0] == "submit"]
    assert len(submits) == 2
    assert j1.staged_bytes == 0  # < 4 blocks -> not staged when OFF
    assert j2.staged_bytes == 0
    finished = w.get_finished()
    assert {r.job_id for r in finished} == {10, 11}
    assert all(r.success for r in finished)
    assert torch.equal(host[7], dev[0]) and torch.equal(host[2], dev[1])
    assert torch.equal(host[9], dev[2]) and torch.equal(host[4], dev[3])


def test_store_coalesce_batches_three_stores_and_preserves_per_job_results():
    w, dev, host, events, _ = _make_stub_worker(store_coalesce=True)
    j1 = _make_job(10, to_host=True, dev_ids=[0, 1], host_ids=[10, 4])
    j2 = _make_job(11, to_host=True, dev_ids=[2, 3], host_ids=[8, 1])
    j3 = _make_job(12, to_host=True, dev_ids=[4, 5], host_ids=[15, 7])
    for j in (j1, j2, j3):
        _enqueue(w, j)

    w._nrta_pass()

    # All 3 stores merged into ONE async_tensor_transfer_offload submit!
    submits = [e for e in events if e[0] == "submit"]
    assert len(submits) == 1
    assert submits[0][1] == "store"
    assert submits[0][3] == [0, 1, 2, 3, 4, 5]

    # Exact byte-for-byte scatter into every destination host row!
    for d, h in ((0, 10), (1, 4), (2, 8), (3, 1), (4, 15), (5, 7)):
        assert torch.equal(host[h], dev[d])

    # Individual TransferResult emitted for EVERY constituent job_id (64-rank SPMD parity).
    finished = w.get_finished()
    assert [r.job_id for r in finished] == [10, 11, 12]
    assert all(r.success and r.transfer_size == 128 for r in finished)
    assert not w._outstanding


def test_store_coalesce_failure_reports_every_constituent_and_clears_outstanding():
    w, _, _, _, _ = _make_stub_worker(store_coalesce=True)
    w._nrta_submit_ops[True] = lambda *a: (_ for _ in ()).throw(RuntimeError("boom"))
    for jid, d, h in ((20, [0], [3]), (21, [1], [5])):
        _enqueue(w, _make_job(jid, to_host=True, dev_ids=d, host_ids=h))

    w._nrta_pass()

    finished = w.get_finished()
    assert [r.job_id for r in finished] == [20, 21]
    assert all(not r.success for r in finished)
    assert not w._outstanding


# ---------------------------------------------------------------------------
# 3. 2-block staging threshold (512-token sub-chunks)
# ---------------------------------------------------------------------------


def test_store_coalesce_lowers_staging_threshold_to_2_blocks_for_stores_only():
    w, dev, host, _, _ = _make_stub_worker(store_coalesce=True)
    store_2 = _make_job(30, to_host=True, dev_ids=[0, 1], host_ids=[7, 2])
    load_2 = _make_job(31, to_host=False, dev_ids=[4, 5], host_ids=[9, 3])
    w._nrta_prepare(store_2)
    w._nrta_prepare(load_2)

    assert store_2.staged_bytes == 2 * 64  # 2-block store staged!
    assert load_2.staged_bytes == 0        # 2-block load stays direct (min=4)
    if store_2.staging is not None:
        w._staging_pool.release(store_2.staging)
    _ = (dev, host)


# ---------------------------------------------------------------------------
# 4. Reap before load gathers, flush-priority ordering & conflict safety
# ---------------------------------------------------------------------------


def test_reap_before_load_gather_and_store_priority_ahead_of_background_load():
    w, dev, host, events, in_progress = _make_stub_worker(store_coalesce=True)
    # Seed an already-landed inflight store S0.
    s0 = _make_job(1, to_host=True, dev_ids=[0], host_ids=[0])
    s0.prepared = True
    s0.transfer = 55
    s0.submit_start = s0.submit_end = time.monotonic()
    in_progress[55] = True
    w._inflight.append(s0)
    w._outstanding.add(1)

    # Queue unprepared background load L1 AHEAD of urgent store S2 (disjoint blocks).
    l1 = _make_job(2, to_host=False, dev_ids=[1, 2, 3, 4], host_ids=[10, 5, 11, 6])
    s2 = _make_job(3, to_host=True, dev_ids=[8, 9], host_ids=[14, 12])
    _enqueue(w, l1)
    _enqueue(w, s2)
    w._urgent_job_ids.add(3)

    orig_prepare = w._nrta_prepare

    def _spy_prepare(job):
        events.append(("prepare", "store" if job.to_host else "load", job.job_id))
        return orig_prepare(job)

    w._nrta_prepare = _spy_prepare

    w._nrta_pass()

    # Exact ordering invariants:
    # 1. Inflights reaped with wait_ms=0 BEFORE load L1's CPU gather prepare!
    idx_reap_s0 = events.index(("finish", 55, 0))
    idx_prep_l1 = events.index(("prepare", "load", 2))
    assert idx_reap_s0 < idx_prep_l1

    # 2. Urgent store S2 submitted BEFORE load L1 is prepared or submitted!
    idx_sub_s2 = next(i for i, e in enumerate(events) if e[0] == "submit" and e[1] == "store")
    idx_sub_l1 = next(i for i, e in enumerate(events) if e[0] == "submit" and e[1] == "load")
    assert idx_sub_s2 < idx_prep_l1 < idx_sub_l1
    assert {r.job_id for r in w.get_finished()} == {1, 2, 3}
    _ = (dev, host)


def test_conflict_guard_prevents_store_jumping_over_earlier_conflicting_load():
    w, _, _, events, _ = _make_stub_worker(store_coalesce=True)
    # Load L1 writes device block 4; later store S2 reads device block 4 -> conflict!
    l1 = _make_job(40, to_host=False, dev_ids=[4], host_ids=[2])
    s2 = _make_job(41, to_host=True, dev_ids=[4], host_ids=[3])
    _enqueue(w, l1)
    _enqueue(w, s2)

    w._nrta_pass()

    submits = [(e[1], e[3]) for e in events if e[0] == "submit"]
    assert submits == [("load", [4]), ("store", [4])]


# ---------------------------------------------------------------------------
# 5. READBACK_GATE, _quarantine, and coalesced constituent expiration
# ---------------------------------------------------------------------------


def test_readback_gate_respected_during_store_coalescing():
    w, _, _, events, _ = _make_stub_worker(store_coalesce=True, gate_prefix=10, gate_graph=10)
    open1 = _make_job(50, to_host=True, dev_ids=[0], host_ids=[0], gate=10)
    open2 = _make_job(51, to_host=True, dev_ids=[1], host_ids=[1], gate=10)
    closed = _make_job(52, to_host=True, dev_ids=[2], host_ids=[2], gate=11)
    for j in (open1, open2, closed):
        _enqueue(w, j)

    w._nrta_pass()

    # Only open1 + open2 coalesced & finished; closed stays pending behind gate!
    submits = [e for e in events if e[0] == "submit"]
    assert len(submits) == 1
    assert submits[0][3] == [0, 1]
    assert {r.job_id for r in w.get_finished()} == {50, 51}
    assert [j.job_id for j in w._pending] == [52]

    # Advance gate -> closed now submits and finishes.
    w._gate.done_prefix = 11
    w._nrta_pass()
    assert [r.job_id for r in w.get_finished()] == [52]


def test_quarantine_and_coalesced_non_leader_expiry_invariants():
    w, _, _, _, in_progress = _make_stub_worker(store_coalesce=True)
    # 1. Unobservable load still quarantines cleanly.
    load = _make_job(60, to_host=False, dev_ids=[0], host_ids=[0])
    load.prepared = True
    load.transfer = 700
    load.submit_start = load.submit_end = time.monotonic()
    w._inflight.append(load)
    w._outstanding.add(60)
    orig_finish = w._nrta_finish_op
    w._nrta_finish_op = lambda tid, ms: (_ for _ in ()).throw(
        RuntimeError(noc._NRTA_UNOBSERVABLE)
    )
    w._nrta_reap()
    assert w.pop_quarantined(60) is True
    finished = w.get_finished()
    assert len(finished) == 1 and finished[0].job_id == 60 and not finished[0].success

    # 2. Expiring a non-leader constituent (job_id=72 inside coalesced leader 71)
    # drains and retires BOTH constituents!
    w._nrta_finish_op = orig_finish
    j1 = _make_job(71, to_host=True, dev_ids=[1], host_ids=[1])
    j2 = _make_job(72, to_host=True, dev_ids=[2], host_ids=[2])
    merged = w._merge_store_jobs([j1, j2])
    merged.transfer = 800
    merged.submit_start = merged.submit_end = time.monotonic()
    in_progress[800] = True
    w._inflight.append(merged)
    w._outstanding.update({71, 72})
    w._expire.add(72)  # non-leader ID!

    w._nrta_expire()
    w._nrta_reap()
    assert {r.job_id for r in w.get_finished()} == {71, 72}
    assert not w._outstanding
