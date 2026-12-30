# SPDX-License-Identifier: Apache-2.0
"""Rigorous adversarial tests for Step 1C:
- ``VLLM_NEURON_OFFLOAD_STORE_COALESCE`` (default 0) & ``VLLM_NEURON_OFFLOAD_HUGEPAGES`` (default 0)
- Strict boolean env parsing (typos like ``"flase"`` / ``"invalid"`` must evaluate to ``False``).
- CRITICAL Fix #8: Split-pool flat ``host_id`` disjointness across ``group_index=0`` vs ``1``
  so coalescing NEVER corrupts shared host KV buffers under ``VLLM_NEURON_KV_SPLIT_POOL=1``.
- Fix #9: ``_StagingPool.max_free_bytes()`` cap so coalescing never overshoots free staging
  space, plus ``not job.prepared`` guard preventing staging buffer leaks.
- Fix #10: Pro-rated ``transfer_time`` across coalesced constituents (1x total bandwidth),
  ``>= 50%`` deadline-proximity non-coalescing guard, urgent flush preemption mid-load-gather,
  and full constituent job_id logging.
- ``_NRTA_STORE_COALESCE_STAGE_MIN_BLOCKS = 2`` for stores vs ``4`` for loads.
- ``_READBACK_GATE``, ``_quarantine``, asymmetric partial failures, and ``MADV_NOHUGEPAGE``.
"""

from __future__ import annotations

import mmap
import threading
import time
from collections import deque
from types import SimpleNamespace

import pytest
import torch

import vllm_neuron.envs as envs
import vllm_neuron.vllm.kv_connector.neuron_offloading_connector as noc
from vllm_neuron.vllm.kv_connector.neuron_offloading_connector import (
    _NRTA_STAGE_MIN_BLOCKS,
    _NRTA_STORE_COALESCE_STAGE_MIN_BLOCKS,
    NeuronCPUOffloadingWorker,
    _NrtaJob,
    _StagingPool,
    _job_block_sets,
    _job_constituents,
    _job_ids_str,
)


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
# 1. Strict env var defaults & typo safety (Fix #11)
# ===========================================================================


@pytest.mark.parametrize("var", [
    "VLLM_NEURON_OFFLOAD_STORE_COALESCE",
    "VLLM_NEURON_OFFLOAD_HUGEPAGES",
])
@pytest.mark.parametrize("raw,expected", [
    (None, False),
    ("", False),
    ("   ", False),
    ("0", False),
    ("false", False),
    ("FALSE", False),
    ("off", False),
    ("no", False),
    ("flase", False),    # typo MUST be False, never True!
    ("invalid", False),  # invalid MUST be False, never True!
    ("1", True),
    ("true", True),
    ("TRUE", True),
    ("yes", True),
    ("on", True),
])
def test_1c_env_flags_default_off_and_reject_typos(monkeypatch, var, raw, expected):
    if raw is None:
        monkeypatch.delenv(var, raising=False)
    else:
        monkeypatch.setenv(var, raw)
    assert getattr(envs, var) is expected


# ===========================================================================
# 2. CRITICAL Fix #8: Split-pool flat host_id collision prevention
# ===========================================================================


def test_1c_job_block_sets_keys_host_ids_flat_across_groups():
    """Under VLLM_NEURON_KV_SPLIT_POOL=1, group 0 (global) and group 1 (sliding) share
    one flat 0..num_chunks-1 host buffer space. Host IDs must collide across groups!"""
    j_global = _mk_job(1, groups=[(0, [10, 11], [42, 43])])
    j_sliding = _mk_job(2, groups=[(1, [10, 11], [42, 44])])  # same host_id 42, different group_index!

    d1, h1 = _job_block_sets(j_global)
    d2, h2 = _job_block_sets(j_sliding)
    assert d1.isdisjoint(d2)  # device pools are separate (0, 10) vs (1, 10)
    assert not h1.isdisjoint(h2)  # host_id 42 MUST collide!
    assert h1 == {42, 43} and h2 == {42, 44}


def test_1c_coalesce_refuses_cross_group_same_host_id_overlap():
    """Two pending stores touching host_id=42 via group 0 and group 1 MUST NOT coalesce
    or reorder across each other."""
    w = _mk_worker(coalesce=True)
    j1 = _mk_job(1, groups=[(0, [1, 2], [42, 43])])
    j2 = _mk_job(2, groups=[(1, [5, 6], [42, 44])])  # collides on host_id=42!
    j3 = _mk_job(3, groups=[(0, [9, 10], [80, 81])])  # completely disjoint!
    w._pending.extend([j1, j2, j3])

    popped = w._pop_next_ready_coalesced()
    ids = [s.job_id for s in _job_constituents(popped)]
    assert 1 in ids and 3 in ids
    assert 2 not in ids  # MUST NOT merge with j1!
    assert [j.job_id for j in w._pending] == [2]


def test_1c_coalesce_refuses_reordering_past_earlier_conflicting_load():
    """Store j2 sharing host_id with an earlier gate-closed load j1 (even in a different group)
    MUST NOT jump ahead of j1."""
    w = _mk_worker(coalesce=True)
    j_load = _mk_job(1, to_host=False, groups=[(0, [1], [99])], gate=999, prepared=True)
    j_store_conflict = _mk_job(2, to_host=True, groups=[(1, [7], [99])], gate=0)
    j_store_ok = _mk_job(3, to_host=True, groups=[(0, [8], [100])], gate=0)
    w._pending.extend([j_load, j_store_conflict, j_store_ok])

    popped = w._pop_next_ready_coalesced()
    assert [s.job_id for s in _job_constituents(popped)] == [3]
    assert [j.job_id for j in w._pending] == [1, 2]


# ===========================================================================
# 3. Fix #9: _StagingPool.max_free_bytes() cap & not-prepared guard
# ===========================================================================


def test_1c_staging_pool_max_free_bytes_tracks_fragmentation_and_release():
    pool = _StagingPool(16384, lock=False)  # 4 x 4096 aligned
    assert pool.max_free_bytes() == 16384
    b1 = pool.acquire(4096)
    b2 = pool.acquire(4096)
    assert pool.max_free_bytes() == 8192
    pool.release(b1)
    assert pool.max_free_bytes() == 8192  # [0..4096] and [8192..16384] -> max is 8192
    pool.release(b2)
    assert pool.max_free_bytes() == 16384  # coalesced back to full arena!


def test_1c_coalesce_respects_free_staging_bytes_not_total_arena():
    """Fix #9: When in-flight jobs hold most of the staging arena, coalescing caps at
    max_free_bytes() so it doesn't build an oversized batch that fails staging."""
    w = _mk_worker(coalesce=True, staging_bytes=32768)
    held = w._staging_pool.acquire(24576)  # leaves only 8192 bytes free!
    assert w._staging_pool.max_free_bytes() == 8192

    j1 = _mk_job(1, num_bytes=4096)
    j2 = _mk_job(2, num_bytes=4096)
    j3 = _mk_job(3, num_bytes=4096)  # would push batch to 12288 > 8192 free!
    w._pending.extend([j1, j2, j3])

    popped = w._pop_next_ready_coalesced()
    assert [s.job_id for s in _job_constituents(popped)] == [1, 2]
    assert popped.num_bytes == 8192
    assert [j.job_id for j in w._pending] == [3]
    w._staging_pool.release(held)


def test_1c_coalesce_never_merges_already_prepared_store_jobs():
    """Fix #9: Already-prepared jobs may hold staging buffers and must never be merged."""
    w = _mk_worker(coalesce=True)
    j1 = _mk_job(1, prepared=True)
    j2 = _mk_job(2, prepared=False)
    w._pending.extend([j1, j2])

    p1 = w._pop_next_ready_coalesced()
    assert p1 is j1 and not p1.coalesced_jobs

    w._pending.clear()
    j3 = _mk_job(3, prepared=False)
    j4 = _mk_job(4, prepared=True)
    j5 = _mk_job(5, prepared=False)
    w._pending.extend([j3, j4, j5])
    p2 = w._pop_next_ready_coalesced()
    assert [s.job_id for s in _job_constituents(p2)] == [3, 5]
    assert [j.job_id for j in w._pending] == [4]


# ===========================================================================
# 4. Fix #10: Pro-rated transfer_time, deadline proximity, urgent flush & reap
# ===========================================================================


def test_1c_nrta_finish_prorates_transfer_time_and_reports_all_constituents():
    """Fix #10: Coalesced batch of 3 stores emits 3 TransferResults whose transfer_times
    sum to 1x (not 3x) the batch duration, and clears _outstanding and _urgent_job_ids."""
    w = _mk_worker(coalesce=True)
    j1 = _mk_job(10, num_bytes=1000)
    j2 = _mk_job(11, num_bytes=3000)
    j3 = _mk_job(12, num_bytes=6000)
    merged = w._merge_store_jobs([j1, j2, j3])
    merged.submit_start = time.monotonic() - 1.0
    merged.submit_end = merged.submit_start + 0.01
    w._outstanding.update({10, 11, 12})
    w._urgent_job_ids.update({11})

    w._nrta_finish(merged)
    assert len(w._finished) == 3
    by_id = {r.job_id: r for r in w._finished}
    assert set(by_id.keys()) == {10, 11, 12}
    assert all(r.success for r in by_id.values())
    assert by_id[10].transfer_size == 1000
    assert by_id[11].transfer_size == 3000
    assert by_id[12].transfer_size == 6000

    total_reported = sum(r.transfer_time for r in by_id.values())
    assert total_reported == pytest.approx(by_id[10].transfer_time * 10.0, rel=1e-6)
    assert by_id[11].transfer_time == pytest.approx(by_id[10].transfer_time * 3.0, rel=1e-6)
    assert by_id[12].transfer_time == pytest.approx(by_id[10].transfer_time * 6.0, rel=1e-6)
    assert not w._outstanding
    assert not w._urgent_job_ids


def test_1c_coalesce_skips_jobs_past_half_deadline():
    """Fix #10: A store already >= 50% through its deadline must NOT coalesce with fresh stores."""
    w = _mk_worker(coalesce=True, store_timeout_s=100.0)
    now = time.monotonic()
    old_j = _mk_job(1, enqueued=now - 60.0)   # 60% of 100s deadline elapsed!
    new_j1 = _mk_job(2, enqueued=now - 1.0)
    new_j2 = _mk_job(3, enqueued=now - 0.5)
    w._pending.extend([old_j, new_j1, new_j2])

    p1 = w._pop_next_ready_coalesced()
    assert p1 is old_j and not p1.coalesced_jobs
    p2 = w._pop_next_ready_coalesced()
    assert [s.job_id for s in _job_constituents(p2)] == [2, 3]


def test_1c_urgent_flush_prioritized_in_submit_reap_and_mid_load_gather():
    """Urgent flush job_ids are submitted before background loads, NEVER piggyback
    unrelated non-urgent background stores (fault/stall isolation), and are reaped first."""
    w = _mk_worker(coalesce=True)
    bg_load = _mk_job(1, to_host=False, prepared=True)
    bg_store = _mk_job(2, to_host=True)
    urgent_store_a = _mk_job(3, to_host=True)
    urgent_store_b = _mk_job(4, to_host=True)
    w._urgent_job_ids.update({3, 4})
    w._pending.extend([bg_load, bg_store, urgent_store_a, urgent_store_b])

    popped = w._pop_next_ready_coalesced()
    ids = [s.job_id for s in _job_constituents(popped)]
    assert ids[0] == 3  # urgent store seeded first
    # Coalesces ONLY with other urgent stores (4), NEVER piggybacking bg_store (2)!
    assert set(ids) == {3, 4}
    assert [j.job_id for j in w._pending] == [1, 2]

    # Reap priority: urgent inflight checked before non-urgent load
    reap_order = []
    inf_load = _mk_job(10, to_host=False)
    inf_load.transfer = 100
    inf_urgent = _mk_job(11, to_host=True)
    inf_urgent.transfer = 101
    w._inflight = [inf_load, inf_urgent]
    w._urgent_job_ids = {11}
    w._nrta_finish_op = lambda xfer, wait_ms: (reap_order.append((xfer, wait_ms)), True)[1]
    w._nrta_retire = lambda j: None
    w._nrta_reap(wait_ms=10)
    assert reap_order == [(101, 0), (100, 0)]  # urgent checked first, 0ms non-blocking!


def test_1c_nrta_pass_reaps_before_load_gather_and_preempts_for_urgent():
    """_nrta_pass reaps inflight transfers (0 ms) and submits stores BEFORE preparing loads,
    and breaks out of background load gathers immediately when an urgent flush remains."""
    w = _mk_worker(coalesce=True)
    events = []
    inf = _mk_job(99, to_host=True)
    inf.transfer = 999
    w._inflight = [inf]
    l1 = _mk_job(1, to_host=False, prepared=False)
    l2 = _mk_job(2, to_host=False, prepared=False)
    w._pending.extend([l1, l2])

    w._nrta_sweep_deadlines = lambda: None
    w._nrta_expire = lambda: None
    w._nrta_reap = lambda wait_ms=10: events.append(f"reap:{wait_ms}")
    w._nrta_submit_ready = lambda: events.append("submit")

    def _prep(j):
        events.append(f"prep:{j.job_id}")
        j.prepared = True
        if j.job_id == 1:
            w._urgent_job_ids.add(50)  # urgent flush arrives mid-gather!

    w._nrta_prepare = _prep
    w._nrta_pass()
    # Must reap & submit for urgent 50 AND break before blocking on background prep:2!
    assert events == ["reap:0", "submit", "prep:1", "reap:0", "submit", "submit", "reap:10"]
    assert l1.prepared is True
    assert l2.prepared is False


def test_1c_store_coalesce_lowers_stage_min_blocks_for_stores_only():
    """_NRTA_STORE_COALESCE_STAGE_MIN_BLOCKS == 2 applies only to stores when enabled,
    keeping _NRTA_STAGE_MIN_BLOCKS == 4 for loads and when disabled."""
    assert _NRTA_STAGE_MIN_BLOCKS == 4
    assert _NRTA_STORE_COALESCE_STAGE_MIN_BLOCKS == 2

    def _prep_staged_bytes(to_host: bool, coalesce: bool, n_blks: int) -> int:
        w = _mk_worker(coalesce=coalesce, staging_bytes=1 << 20)
        host_t = torch.zeros(32, 64, dtype=torch.int8)
        dev_t = torch.zeros(32, 64, dtype=torch.int8)
        w._nrta_regions = [[(host_t, dev_t, 64)]]
        # Consecutive device blocks [0..n_blks-1] with non-consecutive host blocks [0, 5, 10, ...]
        job = _mk_job(
            1,
            to_host=to_host,
            groups=[(0, list(range(n_blks)), [i * 5 for i in range(n_blks)])],
            num_bytes=n_blks * 64,
        )
        w._nrta_prepare(job)
        return job.staged_bytes

    # 2-block non-consecutive store stages ONLY when coalesce=True
    assert _prep_staged_bytes(True, False, 2) == 0
    assert _prep_staged_bytes(True, True, 2) > 0
    # 2-block load stays at threshold=4 even when coalesce=True
    assert _prep_staged_bytes(False, True, 2) == 0
    assert _prep_staged_bytes(False, True, 4) > 0


def test_1c_coalesced_failure_and_expiry_propagate_to_all_constituents():
    """If a coalesced transfer fails or expires, EVERY constituent job_id is reported failed
    and removed from _outstanding, and _job_ids_str names all siblings."""
    w = _mk_worker(coalesce=True, store_timeout_s=10.0)
    j1 = _mk_job(20, enqueued=time.monotonic() - 20.0)
    j2 = _mk_job(21, enqueued=time.monotonic() - 20.0)
    merged = w._merge_store_jobs([j1, j2])
    assert "20" in _job_ids_str(merged) and "21" in _job_ids_str(merged)

    merged.transfer = 777
    w._inflight = [merged]
    w._outstanding.update({20, 21})

    # Deadline sweep adds BOTH 20 and 21 to _expire
    w._nrta_sweep_deadlines()
    assert w._expire == {20, 21}

    # Simulated failure in finish_op retires both 20 and 21 as success=False
    w._nrta_finish_op = lambda xfer, wait_ms: (_ for _ in ()).throw(RuntimeError("dma err"))
    w._nrta_expire()
    assert not w._outstanding
    assert len(w._finished) == 2
    assert {r.job_id for r in w._finished} == {20, 21}
    assert all(not r.success for r in w._finished)


@pytest.mark.parametrize("hugepages_val,expect_madvise", [
    ("0", True),
    ("false", True),
    ("flase", True),
    ("1", False),
    ("true", False),
])
def test_1c_offload_hugepages_controls_madv_nohugepage(monkeypatch, hugepages_val, expect_madvise):
    """VLLM_NEURON_OFFLOAD_HUGEPAGES=1 skips MADV_NOHUGEPAGE; default/0/typo keeps it."""
    monkeypatch.setenv("VLLM_NEURON_OFFLOAD_HUGEPAGES", hugepages_val)
    if not hasattr(mmap, "MADV_NOHUGEPAGE"):
        pytest.skip("MADV_NOHUGEPAGE not available on this OS")

    calls = []
    real_mmap = mmap.mmap

    class _WrappedMmap:
        def __init__(self, *a, **kw):
            self._m = real_mmap(*a, **kw)

        def madvise(self, opt):
            calls.append(opt)
            return self._m.madvise(opt)

        def __buffer__(self, flags):
            return memoryview(self._m)

        def __getattr__(self, name):
            return getattr(self._m, name)

    monkeypatch.setattr(noc.mmap, "mmap", lambda *a, **kw: _WrappedMmap(*a, **kw))
    t = noc._empty_unfilled((4, 64))
    assert t.shape == (4, 64)
    if expect_madvise:
        assert calls == [mmap.MADV_NOHUGEPAGE]
    else:
        assert calls == []
