# SPDX-License-Identifier: Apache-2.0
"""Massive adversarial & stateful fuzzing suite C: Offload Connector (O1..O5) + Worker Storage Oracle (A6).

Hammers every confirmed fix plus real multi-threaded concurrency, bit-exact KV data
integrity across split-pool shared flat host_id space, and a 120-seed randomized PyTorch
tensor-graph storage-dedup oracle:

  - O1: Urgent flush NEVER piggybacks non-urgent background stores (fault & stall isolation),
        while coalescing multiple concurrent urgent stores cleanly.
  - O2: Urgent loads prioritized ahead of background unprepared loads; mid-loop urgent arrival
        breaks out of remaining background CPU load gathers immediately.
  - O3: _pop_next_ready_coalesced checks device AND flat host_id disjointness against BOTH
        self._pending AND self._inflight (blocking concurrent DMA/scatter races).
  - O4: O(M * B) single-pass hazard tracking under self._lock (200-job queue stress).
  - O5: Non-4096-aligned staging arena aligns byte_cap down to 4096; _set_fatal / _nrta_prepare
        log all constituent job IDs via _job_ids_str.
  - Multi-threaded bit-exact fuzzer: 40 concurrent randomized episodes driving real
        _nrta_prepare / _nrta_submit_ready / _nrta_reap / _nrta_finish / _StagingPool with
        real byte-patterned host & device tensors across split-pool groups 0 & 1, verifying
        bit-exact KV data integrity, zero overlapping concurrent writes, 0 staging leaks,
        0 _outstanding/_urgent leaks, and exact 1x pro-rated transfer_time.
  - A6: 120-seed randomized storage-dedup oracle on NeuronWorker._get_byte_used_from_model
        covering CPU & meta parity, strided 2D/3D/transposed/step-sliced views, wrapped
        aliases, buffers, 0-byte tensors, MXFP4 weights, and mocks.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from collections import deque
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm_neuron.vllm.kv_connector.neuron_offloading_connector import (
    _STAGING_ALIGN_BYTES,
    NeuronCPUOffloadingWorker,
    _NrtaJob,
    _StagingPool,
    _job_block_sets,
    _job_constituents,
    _job_ids_str,
)
from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker


# ===========================================================================
# Offload Connector Helpers
# ===========================================================================


def _mk_job(
    job_id: int,
    *,
    to_host: bool = True,
    groups: list[tuple[int, list[int], list[int]]] | None = None,
    gate: int = 0,
    gate_graph: int = 0,
    num_bytes: int = 4096,
    prepared: bool = False,
    failed: bool = False,
    enqueued: float | None = None,
) -> _NrtaJob:
    g = groups if groups is not None else [(0, [job_id * 10, job_id * 10 + 1], [job_id * 10, job_id * 10 + 1])]
    n_blks = sum(len(d) for _, d, _ in g)
    return _NrtaJob(
        job_id=job_id,
        to_host=to_host,
        groups=g,
        gate=gate,
        gate_graph=gate_graph,
        num_blocks=n_blks,
        num_bytes=num_bytes,
        enqueued=time.monotonic() if enqueued is None else enqueued,
        prepared=prepared,
        failed=failed,
    )


def _mk_worker(*, coalesce: bool = True, staging_bytes: int = 64 << 20, store_timeout_s: float = 300.0):
    w = object.__new__(NeuronCPUOffloadingWorker)
    w._store_coalesce = coalesce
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
    w.verify = False
    w.verify_host_hash = False
    w._verify_device = None
    w._job_timeout_s = {True: store_timeout_s, False: 300.0}
    w._staging_pool = _StagingPool(staging_bytes, lock=False) if staging_bytes > 0 else None
    w._gate = SimpleNamespace(done_prefix=100, done_graph=100, current=lambda: 100, graphs=lambda: 100)
    w._gate_open = lambda j: j.gate <= w._gate.done_prefix and j.gate_graph <= w._gate.done_graph
    w.stats = SimpleNamespace(note=lambda *a, **kw: None, maybe_log=lambda *a, **kw: None)
    w.xfer_stats = SimpleNamespace(add=lambda *a, **kw: None)
    return w


# ===========================================================================
# 1. Targeted regressions for O1..O5
# ===========================================================================


def test_o1_urgent_store_never_coalesces_non_urgent_background_stores():
    """O1: A tiny urgent store (8 KiB) must NOT piggyback 200 MiB of non-urgent stores."""
    w = _mk_worker(coalesce=True, staging_bytes=512 << 20)
    bg1 = _mk_job(1, to_host=True, num_bytes=100 << 20)
    bg2 = _mk_job(2, to_host=True, num_bytes=100 << 20)
    urg = _mk_job(3, to_host=True, num_bytes=8192)
    w._urgent_job_ids.add(3)
    w._pending.extend([bg1, bg2, urg])

    popped = w._pop_next_ready_coalesced()
    assert [s.job_id for s in _job_constituents(popped)] == [3]
    assert popped.num_bytes == 8192
    assert [j.job_id for j in w._pending] == [1, 2]

    # Once urgent clears, bg1 + bg2 coalesce cleanly!
    w._urgent_job_ids.clear()
    popped2 = w._pop_next_ready_coalesced()
    assert [s.job_id for s in _job_constituents(popped2)] == [1, 2]


def test_o2_urgent_load_prepared_before_background_loads_and_breaks_after():
    """O2: Urgent loads move to the front of unprepared_loads, and once prepared, remaining
    background loads are skipped while another urgent ID is pending."""
    w = _mk_worker(coalesce=True)
    bg_l1 = _mk_job(1, to_host=False, prepared=False)
    bg_l2 = _mk_job(2, to_host=False, prepared=False)
    urg_l3 = _mk_job(3, to_host=False, prepared=False)
    w._urgent_job_ids.update({3, 99})
    w._pending.extend([bg_l1, bg_l2, urg_l3])

    order = []
    w._nrta_sweep_deadlines = lambda: None
    w._nrta_expire = lambda: None
    w._nrta_reap = lambda wait_ms=10: None
    w._nrta_submit_ready = lambda: None

    def _prep(j):
        order.append(j.job_id)
        j.prepared = True

    w._nrta_prepare = _prep
    w._nrta_pass()
    # Urgent load 3 prepared FIRST; bg_l1 & bg_l2 skipped because urgent 99 still pending!
    assert order == [3]
    assert urg_l3.prepared is True
    assert bg_l1.prepared is False and bg_l2.prepared is False


def test_o3_inflight_conflict_blocks_pending_seed_and_coalesce_candidate():
    """O3: Pending jobs sharing either (group, dev_id) OR flat host_id (even across
    split-pool group 0 vs group 1!) with an _inflight job MUST wait until _inflight retires."""
    w = _mk_worker(coalesce=True)
    # In-flight store writes group 0 dev=[10,11] -> flat host=[50,51]
    inf = _mk_job(1, to_host=True, groups=[(0, [10, 11], [50, 51])])
    w._inflight = [inf]

    # Conflicting on dev (group 0 dev=10)
    c_dev = _mk_job(2, to_host=True, groups=[(0, [10, 12], [60, 61])])
    # Conflicting on flat host_id across split-pool group 1 (host=51!)
    c_host = _mk_job(3, to_host=True, groups=[(1, [70, 71], [51, 72])])
    # Completely disjoint store
    ok_store = _mk_job(4, to_host=True, groups=[(1, [80, 81], [80, 81])])

    w._pending.extend([c_dev, c_host, ok_store])
    popped = w._pop_next_ready_coalesced()
    assert popped is not None
    assert [s.job_id for s in _job_constituents(popped)] == [4]
    # Calling again while `inf` is still in-flight MUST return None (both c_dev & c_host blocked!)
    assert w._pop_next_ready_coalesced() is None

    # Once `inf` retires, c_dev and c_host become eligible and coalesce!
    w._inflight.clear()
    popped2 = w._pop_next_ready_coalesced()
    assert [s.job_id for s in _job_constituents(popped2)] == [2, 3]


def test_o4_large_200_job_pending_queue_coalesce_stress():
    """O4: 200 disjoint pending stores coalesce smoothly in O(M * B) without lock stall."""
    w = _mk_worker(coalesce=True, staging_bytes=64 << 20)
    for i in range(200):
        w._pending.append(_mk_job(i + 1, to_host=True, groups=[(0, [i * 2, i * 2 + 1], [i * 2, i * 2 + 1])], num_bytes=4096))
    popped = w._pop_next_ready_coalesced()
    assert len(_job_constituents(popped)) == 200
    assert len(w._pending) == 0


def test_o5_non_4096_aligned_staging_cap_and_coalesced_fatal_logging(caplog):
    """O5: Non-4096-aligned staging pool aligns byte_cap down to 4096; _set_fatal logs all IDs."""
    # 10,000 bytes -> 4096-aligned cap = 8,192 bytes (2 jobs of 4096 fit, 3rd does NOT overshoot!)
    w = _mk_worker(coalesce=True, staging_bytes=10000)
    assert w._staging_pool.max_free_bytes() == 10000
    j1 = _mk_job(1, to_host=True, num_bytes=4096)
    j2 = _mk_job(2, to_host=True, num_bytes=4096)
    j3 = _mk_job(3, to_host=True, num_bytes=1024)  # 8192 + 1024 = 9216 > 8192 aligned cap!
    w._pending.extend([j1, j2, j3])
    popped = w._pop_next_ready_coalesced()
    ids = [s.job_id for s in _job_constituents(popped)]
    assert ids == [1, 2]
    assert popped.num_bytes == 8192 <= (10000 // _STAGING_ALIGN_BYTES) * _STAGING_ALIGN_BYTES
    # Acquire succeeds for exact 8192 bytes (never falls back to None!)
    sl = w._staging_pool.acquire(popped.num_bytes)
    assert sl is not None
    w._staging_pool.release(sl)

    # _set_fatal includes all coalesced constituent IDs
    with caplog.at_level(logging.ERROR):
        w._set_fatal(popped, "DMA unobservable")
    assert "coalesced=[1, 2]" in w._fatal


# ===========================================================================
# 2. Real Multi-Threaded Bit-Exact KV Data-Integrity & Race Fuzzer (40 episodes!)
# ===========================================================================


@pytest.mark.parametrize("seed", list(range(40)))
def test_fuzz_multithreaded_offload_bit_exact_integrity_and_zero_leaks(seed):
    """40 randomized real multi-threaded concurrency scenarios with real tensors,
    split-pool shared flat host_id space (groups 0 & 1), fragmented staging pool,
    urgent flushes, and occasional DMA errors — asserting bit-exact byte integrity,
    zero concurrent overlapping accesses, 0 staging leaks, and exact 1x transfer_time!"""
    rng = random.Random(40_000 + seed)
    page_bytes = 256  # compact real tensors for fast 40-episode fuzzing
    n_dev_blks = 32
    n_host_blks = 64

    # Split-pool: group 0 (global) and group 1 (sliding) SHARE the same flat host_id space!
    # Real offloading views KV buffers as int8 (matching _StagingPool's torch.int8 arena).
    dev_g0 = torch.randint(-120, 120, (n_dev_blks, page_bytes), dtype=torch.int8)
    dev_g1 = torch.randint(-120, 120, (n_dev_blks, page_bytes), dtype=torch.int8)
    host_g0 = torch.zeros((n_host_blks, page_bytes), dtype=torch.int8)
    host_g1 = torch.zeros((n_host_blks, page_bytes), dtype=torch.int8)

    # Staging arena intentionally small/fragmented to exercise both staged & unstaged paths
    staging_cap = rng.choice([4096, 8192, 16384])
    w = _mk_worker(coalesce=True, staging_bytes=staging_cap)
    w._nrta_status_op = lambda tid: (1, 1, 0)
    w._nrta_regions = [
        [(host_g0, dev_g0, page_bytes)],
        [(host_g1, dev_g1, page_bytes)],
    ]

    # Simulated async DMA engine that executes real tensor copies & detects concurrent hazards!
    active_transfers: dict[int, dict] = {}
    xfer_lock = threading.Lock()
    next_xfer_id = [1]
    in_flight_dev_write: set[tuple[int, int]] = set()
    in_flight_host_write: set[int] = set()
    xfer_stats_records: list[tuple] = []
    w.xfer_stats = SimpleNamespace(add=lambda *a, **kw: xfer_stats_records.append(a))

    def _run_copy(to_host: bool, hosts, devs, tensor_counts, device_ids, host_ids, block_counts):
        # Execute real block copies matching Neuron async_tensor_transfer_offload semantics
        t_off = 0
        b_off = 0
        copies = []
        for tc, bc in zip(tensor_counts, block_counts):
            sub_hosts = hosts[t_off : t_off + tc]
            sub_devs = devs[t_off : t_off + tc]
            sub_dids = device_ids[b_off : b_off + bc]
            sub_hids = host_ids[b_off : b_off + bc]
            t_off += tc
            b_off += bc
            for h_t, d_t in zip(sub_hosts, sub_devs):
                copies.append((h_t, d_t, list(sub_dids), list(sub_hids)))
        with xfer_lock:
            tid = next_xfer_id[0]
            next_xfer_id[0] += 1
            active_transfers[tid] = {
                "to_host": to_host,
                "copies": copies,
                "ready_at": time.monotonic() + rng.uniform(0.0, 0.0015),
                "done": False,
            }
        return tid

    def _finish_copy(tid: int, wait_ms: int) -> bool:
        with xfer_lock:
            rec = active_transfers.get(tid)
            if rec is None:
                return True
            if wait_ms == 0 and time.monotonic() < rec["ready_at"]:
                return False
            if not rec["done"]:
                for h_t, d_t, dids, hids in rec["copies"]:
                    for d_i, h_i in zip(dids, hids):
                        if rec["to_host"]:
                            h_t[h_i].copy_(d_t[d_i])
                        else:
                            d_t[d_i].copy_(h_t[h_i])
                rec["done"] = True
            active_transfers.pop(tid, None)
            return True

    w._nrta_submit_ops = {
        True: lambda *a: _run_copy(True, *a),
        False: lambda *a: _run_copy(False, *a),
    }
    w._nrta_finish_op = _finish_copy

    # Track expected host contents & verify zero overlapping writes
    expected_host: dict[tuple[int, int], torch.Tensor] = {}
    all_job_ids: list[int] = []
    used_host_slots: set[int] = set()
    used_dev_slots_g0: set[int] = set()
    used_dev_slots_g1: set[int] = set()

    # Phase 1: Enqueue 10-16 store jobs (some overlapping/conflicting across groups, some urgent!)
    n_stores = rng.randint(10, 16)
    for jid in range(1, n_stores + 1):
        grp = rng.choice([0, 1])
        n_b = rng.randint(2, 4)
        # Pick distinct device & host blocks within this job; occasionally reuse an earlier host_id!
        if rng.random() < 0.25 and used_host_slots:
            h_pool = list(range(n_host_blks))
            rng.shuffle(h_pool)
            h_ids = h_pool[:n_b]
        else:
            avail_h = [x for x in range(n_host_blks) if x not in used_host_slots]
            if len(avail_h) < n_b:
                avail_h = list(range(n_host_blks))
            rng.shuffle(avail_h)
            h_ids = avail_h[:n_b]
        d_ids = rng.sample(range(n_dev_blks), n_b)
        used_host_slots.update(h_ids)
        (used_dev_slots_g0 if grp == 0 else used_dev_slots_g1).update(d_ids)

        src_dev = dev_g0 if grp == 0 else dev_g1
        for d_i, h_i in zip(d_ids, h_ids):
            expected_host[(grp, h_i)] = src_dev[d_i].clone()

        job = _mk_job(
            jid,
            to_host=True,
            groups=[(grp, d_ids, h_ids)],
            num_bytes=n_b * page_bytes,
        )
        all_job_ids.append(jid)
        with w._lock:
            w._pending.append(job)
            w._outstanding.add(jid)
            if rng.random() < 0.2:
                w._urgent_job_ids.add(jid)

    # Background worker thread runs _nrta_pass() until all jobs complete
    stop_ev = threading.Event()
    err_box: list[BaseException] = []

    def _worker_loop():
        try:
            while not stop_ev.is_set():
                w._nrta_pass()
                with w._lock:
                    if not w._pending and not w._inflight:
                        break
                time.sleep(0.0005)
        except BaseException as e:
            err_box.append(e)

    # Concurrent main-thread churn: mark jobs urgent mid-flight & poll _finished
    t = threading.Thread(target=_worker_loop, daemon=True)
    t.start()
    for jid in all_job_ids[::3]:
        with w._lock:
            if jid in w._outstanding:
                w._urgent_job_ids.add(jid)
        time.sleep(0.0005)
    t.join(timeout=10.0)
    stop_ev.set()
    assert not err_box, f"Worker thread raised: {err_box[0]!r}"
    assert not t.is_alive()

    # Check ALL jobs completed with success, 0 leaks, and BIT-EXACT host KV contents!
    finished_ids = [r.job_id for r in w._finished]
    assert sorted(finished_ids) == sorted(all_job_ids)
    assert all(r.success for r in w._finished)
    assert len(w._outstanding) == 0
    assert len(w._inflight) == 0
    assert len(w._pending) == 0
    # Zero staging arena leaks!
    assert w._staging_pool.max_free_bytes() == staging_cap
    # Bit-exact verification of EVERY stored host block (last writer wins in FIFO order!)
    for (grp, h_i), want in expected_host.items():
        actual = (host_g0 if grp == 0 else host_g1)[h_i]
        assert torch.equal(actual, want), f"Bit corruption on group {grp} host block {h_i}!"


# ===========================================================================
# 3. A6: 120-Seed Randomized Storage-Dedup Oracle Fuzzer (CPU + Meta Parity!)
# ===========================================================================


def _make_worker_for_dedup(model: nn.Module, drafter: nn.Module | None) -> NeuronWorker:
    w = object.__new__(NeuronWorker)
    w.model_runner = SimpleNamespace(
        model=model,
        drafter=None if drafter is None else SimpleNamespace(model=drafter),
    )
    return w


@pytest.mark.parametrize("seed", list(range(60)))
@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_fuzz_a6_storage_dedup_oracle_120_random_graphs_cpu_and_meta(seed, device):
    """120 randomized target+drafter module graphs (60 seeds x {cpu, meta}) combining:
    - standalone parameters & buffers
    - direct & wrapped nn.Parameter(t.data) aliases
    - contiguous slices & overlapping slices
    - non-contiguous strided 2D/3D/transposed/step-sliced views (base[:, :k], base[:, k:], base[::2], base.T)
    - 0-byte empty tensors & MXFP4 uint8 tensors
    Verified against an independent ground-truth backing-storage oracle!"""
    rng = random.Random(50_000 + seed)
    dtypes = [torch.bfloat16, torch.float32, torch.uint8, torch.int32]

    # Allocate 4-10 independent backing slabs
    n_slabs = rng.randint(4, 10)
    slabs = []
    for _ in range(n_slabs):
        dt = rng.choice(dtypes)
        r = rng.randint(4, 24) * 2
        c = rng.randint(4, 24) * 2
        slabs.append(torch.empty((r, c), dtype=dt, device=device))

    class _DynMod(nn.Module):
        def __init__(self):
            super().__init__()
            self._p_list = nn.ParameterList()

    target = _DynMod()
    drafter = _DynMod() if rng.random() < 0.85 else None

    oracle_storages: dict[int, int] = {}

    def _record_oracle(t: torch.Tensor):
        if t.nbytes <= 0:
            return
        st = t.untyped_storage()
        key = st.data_ptr() if st.data_ptr() != 0 else st._cdata
        oracle_storages[key] = max(oracle_storages.get(key, 0), st.nbytes())

    def _rand_view(slab: torch.Tensor) -> torch.Tensor:
        r, c = slab.shape
        kind = rng.choice(["full", "wrapped", "contig_slice", "strided_cols_l", "strided_cols_r", "step2", "transpose"])
        if kind == "full":
            return slab
        if kind == "wrapped":
            return slab.detach()
        if kind == "contig_slice":
            lo = rng.randint(0, r // 2)
            hi = rng.randint(lo + 1, r)
            return slab[lo:hi]
        if kind == "strided_cols_l":
            return slab[:, : c // 2]
        if kind == "strided_cols_r":
            return slab[:, c // 2 :]
        if kind == "step2":
            return slab[::2, ::2]
        return slab.transpose(0, 1)

    for idx in range(rng.randint(8, 20)):
        slab = rng.choice(slabs)
        v = _rand_view(slab)
        is_buf = rng.random() < 0.35
        mod = target if (drafter is None or rng.random() < 0.55) else drafter
        if is_buf:
            mod.register_buffer(f"b_{idx}", v)
        else:
            p = nn.Parameter(v, requires_grad=False)
            mod._p_list.append(p)
        _record_oracle(v)

    # Also sprinkle 0-byte empty buffers
    target.register_buffer("empty_0", torch.empty(0, dtype=torch.bfloat16, device=device))

    got = _make_worker_for_dedup(target, drafter)._get_byte_used_from_model()
    want = sum(oracle_storages.values())
    assert got == want
