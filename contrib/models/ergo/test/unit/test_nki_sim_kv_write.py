"""NKI simulator check of the K write kernel (kernels/kv_write.py) against the torch write it replaces.

The reference is ``_write_packed_k_bytes_one_pass`` (the one-pass write of a decode step) on the same bytes: every byte of
every page above the null page must be the same afterwards. Padding rows and rows of a DCP rank that does not own the token
(slot -1) are skipped by the kernel; the torch write points them at the null page and puts its stored bytes back, so the
null page is the same too.
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")

import ergo_neuron.model as M  # noqa: E402
from ergo_neuron.kernels.kv_write import kv_write_packed_k_kernel  # noqa: E402
from vllm_neuron.model.kv_cache import paged_slot_indices  # noqa: E402

D, BLOCK, PAGES = 128, 32, 40


def _torch_write(pool, rows, slots):
    """The torch one-pass write of rows to ``slots`` (page * BLOCK + position, -1 = not written) on a copy of ``pool``."""
    out = pool.clone()
    slots = torch.as_tensor(slots, dtype=torch.long)
    blocks = torch.where(slots >= 0, slots // BLOCK, torch.zeros_like(slots))
    pos = torch.where(slots >= 0, slots % BLOCK, torch.zeros_like(slots))
    heads = torch.zeros_like(blocks)
    M._write_packed_k_bytes_one_pass(out.view(PAGES, 1, BLOCK // 2, D, 2), rows, blocks, heads, pos)
    return out


def _case(slots, seed=0):
    rng = np.random.default_rng(seed)
    pool = torch.from_numpy(rng.integers(0, 256, (PAGES, BLOCK // 2, D, 2), dtype=np.uint8))
    rows = torch.from_numpy(rng.integers(0, 256, (len(slots), D), dtype=np.uint8))
    return pool, rows


def _run(pool, rows, slots, n_prg=2):
    k = pool.numpy().copy()
    nki.simulate(kv_write_packed_k_kernel)(
        K=k, k_new=rows.numpy(), slot=np.array(slots, dtype=np.int32).reshape(-1, 1)
    )
    return torch.from_numpy(k)


def _distinct_slots(n, seed):
    """n slots of n different pages (one row per request), a random position in each page."""
    rng = np.random.default_rng(seed)
    pages = rng.choice(np.arange(1, PAGES), n, replace=False)
    return [int(p) * BLOCK + int(rng.integers(0, BLOCK)) for p in pages]


@pytest.mark.parametrize("n", [1, 2, 3, 8, 17])
def test_rows_land_in_their_lane_and_keep_the_other(n):
    slots = _distinct_slots(n, n)
    pool, rows = _case(slots, n)
    got = _run(pool, rows, slots)
    assert torch.equal(got, _torch_write(pool, rows, slots))


def test_the_pool_with_its_head_dimension_as_bound():
    """The model passes the pool as bound, [pages, 1, block / 2, D, 2]: the same bytes change."""
    slots = _distinct_slots(5, 11)
    pool, rows = _case(slots, 11)
    k = pool.numpy().copy().reshape(PAGES, 1, BLOCK // 2, D, 2)
    nki.simulate(kv_write_packed_k_kernel)(K=k, k_new=rows.numpy(), slot=np.array(slots, dtype=np.int32).reshape(-1, 1))
    assert torch.equal(torch.from_numpy(k).reshape(pool.shape), _torch_write(pool, rows, slots))


def test_both_parities_in_one_call():
    slots = [1 * BLOCK + 4, 2 * BLOCK + 5, 3 * BLOCK + 30, 4 * BLOCK + 31]  # even, odd, even, odd
    pool, rows = _case(slots, 7)
    got = _run(pool, rows, slots)
    assert torch.equal(got, _torch_write(pool, rows, slots))
    # one byte lane of the four slots changed, nothing else
    assert int((got != pool).sum()) <= 4 * D


def test_dead_rows_change_nothing():
    slots = [-1, 3 * BLOCK + 9, -1, -1, 5 * BLOCK + 2]
    pool, rows = _case(slots, 3)
    got = _run(pool, rows, slots)
    assert torch.equal(got[1:], _torch_write(pool, rows, slots)[1:])  # above the null page: as the torch write
    assert torch.equal(got[0], pool[0])  # the null page is left alone
    want = pool.clone()
    for i, s in enumerate(slots):
        if s >= 0:
            want[s // BLOCK, (s % BLOCK) // 2, :, s % 2] = rows[i]
    assert torch.equal(got, want)


def test_an_all_dead_call_is_a_no_op():
    slots = [-1, -1, -1]
    pool, rows = _case(slots, 4)
    assert torch.equal(_run(pool, rows, slots), pool)


def test_more_rows_than_a_tile():
    n = 130
    slots = [int(p) * BLOCK + (7 * int(p)) % BLOCK for p in range(1, PAGES)] * 4
    slots = slots[:n]
    # a slot may appear once: give the extra rows their own page by spreading over positions of distinct pages
    slots = [(1 + i % (PAGES - 1)) * BLOCK + (i // (PAGES - 1)) * 2 + (i % 2) for i in range(n)]
    pool, rows = _case(slots, 5)
    want = pool.clone()
    for i, s in enumerate(slots):
        want[s // BLOCK, (s % BLOCK) // 2, :, s % 2] = rows[i]
    assert torch.equal(_run(pool, rows, slots), want)


def test_the_two_bytes_of_a_slot_from_two_calls():
    """A later step writes the other lane of the slot: both bytes stay."""
    pool, rows = _case([2 * BLOCK + 6], 8)
    first = _run(pool, rows, [2 * BLOCK + 6])
    second = _run(first, rows[:1] + 1, [2 * BLOCK + 7])
    assert torch.equal(second[2, 3, :, 0], rows[0])
    assert torch.equal(second[2, 3, :, 1], rows[0] + 1)


def _sim_wrap(calls):
    """Stands in for ``wrap_nki``: runs the kernel in the simulator and writes the pool back in place, as the device does."""

    class _Grid:
        def __getitem__(self, _lnc):
            def call(K, k_new, slot):
                calls.append(slot.reshape(-1).tolist())
                k = K.view(torch.uint8).numpy().copy()
                nki.simulate(kv_write_packed_k_kernel)(K=k, k_new=k_new.numpy(), slot=slot.numpy())
                K.view(torch.uint8).copy_(torch.from_numpy(k))

            return call

    return lambda kernel: _Grid()


@pytest.mark.parametrize("start", [4, 5])
def test_a_verify_step_keeps_both_lanes_of_a_shared_slot(monkeypatch, start):
    """Eight tokens of one request, then two of another, with padding: positions 2j and 2j + 1 land in one step. The result is
    the two-pass torch write's, and no call of the kernel holds two rows of one slot."""
    import types

    import libtorch_neuronx_lite.nki.nki_hop as hop

    fp8 = torch.float8_e4m3fn
    slots = [3 * BLOCK + start + i for i in range(8)] + [7 * BLOCK + 30, 7 * BLOCK + 31, 0, 0]
    g = torch.Generator().manual_seed(start)
    rows = (torch.randn(len(slots), D, generator=g) * 4).to(fp8)
    pool = (torch.randn(PAGES, 1, BLOCK // 2, D, 2, generator=g) * 4).to(fp8)
    want, got, calls = pool.clone(), pool.clone(), []
    slot_mapping = torch.tensor(slots)
    blocks, pos = paged_slot_indices(slot_mapping, BLOCK, PAGES)
    M._write_packed_k(want, rows, blocks, torch.zeros_like(blocks), pos)
    monkeypatch.setattr(hop, "wrap_nki", _sim_wrap(calls))
    layer = types.SimpleNamespace(k_cache=got)
    M.ErgoAttention._write_packed_k_kernel(layer, rows, slot_mapping, BLOCK, per_lane=True)
    assert torch.equal(got.view(torch.uint8)[1:], want.view(torch.uint8)[1:])
    assert not torch.equal(got.view(torch.uint8), pool.view(torch.uint8))
    assert len(calls) == 2
    for part in calls:
        live = [s // 2 for s in part if s >= 0]
        assert len(live) == len(set(live)) == 5
    assert sorted(s for part in calls for s in part if s >= 0) == sorted(slots[:10])


def test_the_verify_write_asks_for_one_call_per_lane(monkeypatch):
    """``_write_block_kv`` must reach the kernel with ``per_lane``: one call with both positions of a slot can lose a lane."""
    seen = []
    layer = M.ErgoAttention.__new__(M.ErgoAttention)
    torch.nn.Module.__init__(layer)
    layer.num_kv_heads_per_rank, layer.head_dim, layer.fp8_packed = 1, D, True
    layer.k_scale = layer.v_scale = 1.0
    layer._kv_view = None  # a plain FP8 pool, no carrier
    layer.k_cache = torch.zeros(PAGES, 1, BLOCK // 2, D, 2, dtype=torch.float8_e4m3fn)
    layer.v_cache = torch.zeros(PAGES, 1, BLOCK, D, dtype=torch.float8_e4m3fn)
    layer.sliding_window, layer.q_size, layer.kv_size, layer.dtype, layer.eps = None, D, D, torch.bfloat16, 1e-6
    layer.qkv_proj_weight = torch.randn(D, 3 * D).bfloat16()
    layer.k_norm_weight = torch.ones(D).bfloat16()
    monkeypatch.setattr(M.ErgoAttention, "_k_write_by_kernel", lambda self, *a: True)
    monkeypatch.setattr(M.ErgoAttention, "_write_packed_k_kernel", lambda self, *a, **kw: seen.append(kw))
    layer._write_block_kv(torch.randn(4, D).bfloat16(), torch.tensor([BLOCK + i for i in range(4)]), BLOCK)
    assert len(seen) == 1 and seen[0].get("per_lane") is True


def test_the_switch_is_in_the_compile_cache_key_only_while_off(monkeypatch):
    from vllm_neuron.vllm import inductor_cache as IC

    name = "VLLM_NEURON_ERGO_KV_WRITE_KERNEL"
    monkeypatch.delenv(name, raising=False)
    assert name not in IC._model_graph_switches()
    monkeypatch.setenv(name, "1")
    assert name not in IC._model_graph_switches()
    monkeypatch.setenv(name, "0")
    assert IC._model_graph_switches()[name] == "0"


@pytest.mark.parametrize("name", [
    "VLLM_NEURON_ERGO_FP8_PREFILL_GATHER", "VLLM_NEURON_ERGO_FP8_PREFILL_KV_WRITE_KERNEL",
    "VLLM_NEURON_ERGO_PREFILL_SPLIT_REDUCE", "VLLM_NEURON_ERGO_MOE_COMPACT",
    "VLLM_NEURON_ERGO_MOE_ROWS_KERNEL", "VLLM_NEURON_ERGO_FP8_PREFILL_BF16", "VLLM_NEURON_ERGO_FP32_REDUCE",
    "VLLM_NEURON_ERGO_PREFILL_QKV_PE_TRANSPOSE", "VLLM_NEURON_CP_SEG_MAX",
])
def test_a_changed_graph_switch_changes_the_compile_cache_key(monkeypatch, name):
    from vllm_neuron.vllm import inductor_cache as IC

    default = {"VLLM_NEURON_ERGO_FP8_PREFILL_BF16": "1", "VLLM_NEURON_ERGO_FP32_REDUCE": "all"}.get(name, "0")
    other = {"1": "0", "all": "none", "0": "1"}[default]
    monkeypatch.delenv(name, raising=False)
    unset = IC._model_graph_switches()
    monkeypatch.setenv(name, default)
    assert IC._model_graph_switches() == unset and name not in unset
    monkeypatch.setenv(name, other)
    assert IC._model_graph_switches()[name] == other


@pytest.mark.parametrize("n", [2, 3, 4, 17, 128, 130])
def test_two_cores_write_what_one_core_writes(monkeypatch, n):
    """On a device the two cores of a pair run the kernel on the same pool: each writes its half of the rows (all rows on core 0
    when the count is odd). Run the program once per core on one pool; every row must land once, whichever core goes first."""
    import ergo_neuron.kernels.kv_write as KW

    slots = [(1 + i % (PAGES - 1)) * BLOCK + (i // (PAGES - 1)) * 2 + (i % 2) for i in range(n)]
    pool, rows = _case(slots, n)
    want = _run(pool, rows, slots)
    assert not torch.equal(want, pool)
    monkeypatch.setattr(KW.nl, "num_programs", lambda axes=0: 2)
    changed = []
    for order in ((0, 1), (1, 0)):
        k = pool
        for core in order:
            monkeypatch.setattr(KW.nl, "program_id", lambda axis=0, core=core: core)
            after = _run(k, rows, slots)
            changed.append(not torch.equal(after, k))
            k = after
        assert torch.equal(k, want)
    assert changed == ([True, True, True, True] if n % 2 == 0 else [True, False, False, True])


def test_a_pool_past_the_slot_limit_keeps_the_torch_write(monkeypatch):
    import types

    import vllm_neuron.utils.neuron_utils as NU

    monkeypatch.setattr(NU, "can_run_kernel", lambda *a, **kw: True)

    def layer(pages):
        pool = torch.empty(pages, 1, BLOCK // 2, 128, 2, dtype=torch.float8_e4m3fn, device="meta")
        return types.SimpleNamespace(k_cache=pool, sliding_window=None)

    limit = (1 << 24) // BLOCK
    assert M.ErgoAttention._k_write_by_kernel(layer(limit - 1), None, 1)
    assert not M.ErgoAttention._k_write_by_kernel(layer(limit), None, 1)


@pytest.mark.parametrize("start", [0, 5, 31])
def test_prefill_single_lane_kernels_match_torch_write_and_two_cores(monkeypatch, start):
    """Two-pass single-lane prefill kernels (even then odd) match two-pass torch ``_write_packed_k``
    byte-for-byte across multi-tile prefill chunks, DCP -1 non-owned rows, odd start offsets, and LNC=2."""
    import types

    import ergo_neuron.attention as A
    import ergo_neuron.kernels.kv_write as KW
    import libtorch_neuronx_lite.nki.nki_hop as hop

    fp8 = torch.float8_e4m3fn
    # 512-token chunk across DCP=8: every 256 tokens has 32 live local tokens (one block) + 224 non-owned (block 0)
    slots = []
    page = 2
    pos_cursor = start
    for i in range(512):
        if (i // BLOCK) % 8 == 0:
            slots.append(page * BLOCK + (pos_cursor % BLOCK))
            pos_cursor += 1
            if pos_cursor % BLOCK == 0:
                page += 1
        else:
            slots.append(0)
    # Add a packed second request tail at the end of the chunk
    for j in range(12):
        slots[490 + j] = 25 * BLOCK + 11 + j

    g = torch.Generator().manual_seed(100 + start)
    rows = (torch.randn(len(slots), D, generator=g) * 4).to(fp8)
    pool = (torch.randn(PAGES, 1, BLOCK // 2, D, 2, generator=g) * 4).to(fp8)
    want, got = pool.clone(), pool.clone()
    slot_mapping = torch.tensor(slots)
    blocks, pos = paged_slot_indices(slot_mapping, BLOCK, PAGES)
    M._write_packed_k(want, rows, blocks, torch.zeros_like(blocks), pos)

    called_kernels = []

    def _sim_wrap_single(kernel_fn):
        class _Grid:
            def __getitem__(self, _lnc):
                def call(K, k_new, slot):
                    called_kernels.append(kernel_fn.__name__)
                    k = K.view(torch.uint8).numpy().copy()
                    # Exercise both LNC=2 cores in reverse order (1 then 0) to verify zero cross-core race
                    monkeypatch.setattr(KW.nl, "num_programs", lambda axes=0: 2)
                    for core in (1, 0):
                        monkeypatch.setattr(KW.nl, "program_id", lambda axis=0, core=core: core)
                        nki.simulate(kernel_fn)(K=k, k_new=k_new.numpy(), slot=slot.numpy())
                    K.view(torch.uint8).copy_(torch.from_numpy(k))

                return call

        return _Grid()

    monkeypatch.setattr(hop, "wrap_nki", _sim_wrap_single)
    monkeypatch.setattr(A, "_FP8_PREFILL_KV_WRITE_KERNEL", True)
    monkeypatch.setattr(M.ErgoAttention, "_k_write_by_kernel", lambda self, *a: True)

    layer = M.ErgoAttention.__new__(M.ErgoAttention)
    torch.nn.Module.__init__(layer)
    layer.num_kv_heads_per_rank, layer.head_dim, layer.fp8_packed = 1, D, True
    layer.k_scale = layer.v_scale = 1.0
    layer._kv_view = None
    layer.k_cache = got
    layer.v_cache = torch.zeros(PAGES, 1, BLOCK, D, dtype=fp8)
    layer.sliding_window = None

    md = {}
    slot_cache = M.ErgoAttention._hoisted_slot_index(layer, md, slot_mapping, BLOCK)
    layer._write_kv(rows, rows, slot_mapping, BLOCK, prescaled=True, slot_cache=slot_cache, prefill_rows=True)

    assert called_kernels == ["kv_write_packed_k_even_kernel", "kv_write_packed_k_odd_kernel"]
    assert torch.equal(got.view(torch.uint8)[1:], want.view(torch.uint8)[1:])
    assert torch.equal(got.view(torch.uint8)[0], pool.view(torch.uint8)[0])


def test_prefill_kv_write_kernel_is_default_off(monkeypatch):
    """With VLLM_NEURON_ERGO_FP8_PREFILL_KV_WRITE_KERNEL off (default), prefill keeps torch _write_packed_k."""
    import ergo_neuron.attention as A

    seen = []
    layer = M.ErgoAttention.__new__(M.ErgoAttention)
    torch.nn.Module.__init__(layer)
    layer.num_kv_heads_per_rank, layer.head_dim, layer.fp8_packed = 1, D, True
    layer.k_scale = layer.v_scale = 1.0
    layer._kv_view = None
    layer.k_cache = torch.zeros(PAGES, 1, BLOCK // 2, D, 2, dtype=torch.float8_e4m3fn)
    layer.v_cache = torch.zeros(PAGES, 1, BLOCK, D, dtype=torch.float8_e4m3fn)
    layer.sliding_window = None

    monkeypatch.setattr(A, "_FP8_PREFILL_KV_WRITE_KERNEL", False)
    monkeypatch.setattr(M.ErgoAttention, "_k_write_by_kernel", lambda self, *a: True)
    monkeypatch.setattr(M.ErgoAttention, "_write_packed_k_kernel", lambda self, *a, **kw: seen.append("kernel"))
    monkeypatch.setattr(A, "_write_packed_k", lambda *a, **kw: seen.append("torch"))

    slots = torch.tensor([2 * BLOCK + i for i in range(8)])
    rows = torch.zeros(8, D, dtype=torch.float8_e4m3fn)
    layer._write_kv(rows, rows, slots, BLOCK, prescaled=True, prefill_rows=True)
    assert seen == ["torch"]

