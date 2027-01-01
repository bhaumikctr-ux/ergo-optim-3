# SPDX-License-Identifier: Apache-2.0
"""``VLLM_NEURON_SPEC_PREP_CACHE``: the input preparation of a DSpark verify step gives the old tensors.

The real ``NeuronModelRunner._prepare_model_input`` runs on CPU over a real persistent batch (block tables,
slot mappings, token rows). Two runners get the same steps, one with the switch off and one with it on, and every
tensor of every step is compared for equal values, dtype and shape. The steps have requests joining and leaving (the
batch is condensed), blocks added and, for the sliding-window groups, dropped, draft counts that change from step to
step, and a context that crosses from one decode context bucket to the next.

A cache that is made stale on purpose must fail the same comparison (the two ``stale`` tests).

    pytest test/unit/vllm/test_spec_prep_cache.py
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec, SlidingWindowSpec
from vllm.v1.worker.gpu_input_batch import CachedRequestState

from vllm_neuron import envs
from vllm_neuron.vllm.spec_decode import dspark_rows
from vllm_neuron.vllm.worker import dspark_rows_runner as drr
from vllm_neuron.vllm.worker import neuron_model_runner as nmr
from vllm_neuron.vllm.worker.neuron_input_batch import NeuronInputBatch

ENV = "VLLM_NEURON_SPEC_PREP_CACHE"
DCP = 8
SBLOCK, GBLOCK = 16, 32
WINDOW = 128
MAX_LEN = 8192
SLOTS = 8
K = 3
ROWS = (8, 16)
BUCKETS = [1024, 4096]
N_SWA = 3


@pytest.fixture(autouse=True)
def lnc2(monkeypatch):
    monkeypatch.setattr(nmr, "get_logical_nc_config", lambda: 2)
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", ",".join(str(r) for r in ROWS))
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(DEMAND, raising=False)


def make_runner():
    """A runner of the 12-17 layout in small: three sliding-window groups (block 16) and one DCP-sharded global group."""
    sw = SlidingWindowSpec(
        block_size=SBLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32, sliding_window=WINDOW, dcp_sharded=False
    )
    gl = FullAttentionSpec(block_size=GBLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32)
    specs = [KVCacheGroupSpec([f"layers.{g}.{i}.attn" for i in range(2)], sw) for g in range(N_SWA)]
    specs.append(KVCacheGroupSpec([f"layers.g.{i}.attn" for i in range(2)], gl))
    widths = []
    for s in specs:
        bs = s.kv_cache_spec.block_size
        n = -(-MAX_LEN // (bs * (DCP if isinstance(s.kv_cache_spec, FullAttentionSpec) else 1)))
        a = 128 // bs
        widths.append(-(-n // a) * a)
    r = nmr.NeuronModelRunner.__new__(nmr.NeuronModelRunner)
    r.device = "cpu"
    r.max_model_len = MAX_LEN
    r.max_num_reqs = SLOTS
    r.vocab_size = 262144
    r.max_num_batched_tokens = 1024
    r.cp_world_size = DCP
    r._dcp_size = DCP
    r._cp_rank = 1
    r.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=K)
    r.drafter = None
    r.is_dflash_spec = False
    r._pack = 1
    r.uses_mrope = False
    r.mm_encoder_only = False
    r.supports_mm_inputs = False
    r.encoder_cache = None
    r.enable_prompt_embeds = False
    r._is_synthetic_model = False
    r.use_async_scheduling = False
    r.lora_enabled = False
    r._kv_snapshot_enabled = False
    r.requests = {}
    r._dp_padding_cache = None
    r._jf_active_tokens = None
    r.arange_np = np.arange(max(SLOTS + 1, MAX_LEN, 1024), dtype=np.int64)
    r.vllm_config = SimpleNamespace(
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(data_parallel_size=1, enable_expert_parallel=False),
        cache_config=SimpleNamespace(block_size=GBLOCK),
    )
    r.neuron_config = SimpleNamespace(
        max_jump_forward_tokens=0,
        num_seqs_buckets=[SLOTS],
        decode_context_length_buckets=list(BUCKETS),
        decode_grid_buckets=None,
        kv_segment_size_buckets=None,
        enable_structured_outputs=False,
    )
    r.kv_cache_config = SimpleNamespace(kv_cache_groups=specs)
    r.input_batch = NeuronInputBatch(
        max_num_reqs=SLOTS,
        max_model_len=MAX_LEN,
        max_num_batched_tokens=1024,
        device=torch.device("cpu"),
        vocab_size=262144,
        block_sizes=[s.kv_cache_spec.block_size for s in specs],
        max_num_blocks_per_req=widths,
        logitsprocs=None,
        logitsprocs_need_output_token_ids=False,
        is_pooling_model=False,
    )
    r._block_table_groups = {}
    r._constant_tensors = {}
    r._swa_groups = {}
    r._rows_step = None
    return r


class Sim:
    """One runner and the steps of a serving run: requests join and leave, accept tokens, grow blocks."""

    def __init__(self, runner, seed=0):
        self.r = runner
        self.rng = np.random.default_rng(seed)
        self.next_id = 0
        self.blocks_used = 10

    def _alloc(self, n):
        out = list(range(self.blocks_used, self.blocks_used + n))
        self.blocks_used += n
        return out

    @staticmethod
    def _span(spec):
        return spec.block_size * (DCP if isinstance(spec, FullAttentionSpec) else 1)

    def add(self, ctx_len):
        rid = f"r{self.next_id}"
        self.next_id += 1
        sp = SamplingParams(ignore_eos=True, max_tokens=64)
        sp.update_from_generation_config({}, 0)
        blocks = tuple(
            self._alloc(-(-(ctx_len + 8) // self._span(g.kv_cache_spec))) for g in self.r.kv_cache_config.kv_cache_groups
        )
        prompt = [(self.next_id * 31 + j * 7) % 250000 + 1 for j in range(min(ctx_len, 64))]
        st = CachedRequestState(
            req_id=rid,
            prompt_token_ids=prompt,
            mm_features=[],
            sampling_params=sp,
            generator=None,
            block_ids=blocks,
            num_computed_tokens=ctx_len,
            output_token_ids=[],
            pooling_params=None,
        )
        self.r.input_batch.add_request(st)
        self.r.requests[rid] = SimpleNamespace(num_computed_tokens=ctx_len, num_prompt_tokens=len(prompt))
        self.r.input_batch.refresh_metadata()
        return rid

    def remove(self, rid):
        self.r.input_batch.remove_request(rid)
        self.r.requests.pop(rid, None)
        self.r.input_batch.condense()
        self.r.input_batch.refresh_metadata()

    def advance(self, rid, n):
        """The request accepted ``n`` tokens: a block is added when needed; a window group drops the blocks it left."""
        ib = self.r.input_batch
        i = ib.req_id_to_index[rid]
        ib.num_computed_tokens_cpu[i] += n
        ctx = int(ib.num_computed_tokens_cpu[i])
        for gi, g in enumerate(self.r.kv_cache_config.kv_cache_groups):
            table = ib.block_table.block_tables[gi]
            span = self._span(g.kv_cache_spec)
            have = int(table.num_blocks_per_row[i])
            want = -(-(ctx + 8) // span)
            if want > have:
                table.append_row(self._alloc(want - have), i)
            if isinstance(g.kv_cache_spec, SlidingWindowSpec):
                dropped = max(0, (ctx - 2 * WINDOW) // span)
                table.block_table.np[i, :dropped] = 0  # the null block

    def sched(self, drafts):
        """A verify step: each live request schedules its last token and ``drafts[i]`` drafts."""
        ids = list(self.r.input_batch.req_ids)
        n, spec = {}, {}
        ib = self.r.input_batch
        for i, rid in enumerate(ids):
            d = drafts[i]
            n[rid] = 1 + d
            if d:
                spec[rid] = [int(x) for x in self.rng.integers(1, 1000, size=d)]
            c = int(ib.num_computed_tokens_cpu[ib.req_id_to_index[rid]])
            ib.token_ids_cpu[ib.req_id_to_index[rid], c : c + n[rid]] = self.rng.integers(1, 1000, size=n[rid])
        return SimpleNamespace(
            num_scheduled_tokens=dict(n),
            num_scheduled_tokens_padded=dict(n),
            scheduled_spec_decode_tokens=spec,
            total_num_scheduled_tokens=int(sum(n.values())),
        )


def flat(out):
    """Every tensor of a prepared step, by name; the metadata of a group once (its layers share the dict)."""
    input_ids, positions, logits_indices, attn, spec_md, rot, mm = out
    res = {"input_ids": input_ids, "positions": positions, "logits_indices": logits_indices}
    if spec_md is not None:  # a step with no draft at all is a plain decode step
        for name in (
            "draft_token_ids",
            "cu_num_draft_tokens",
            "cu_num_sampled_tokens",
            "target_logits_indices",
            "bonus_logits_indices",
            "logits_indices",
        ):
            res["spec." + name] = getattr(spec_md, name)
        res["spec.num_draft_tokens"] = torch.tensor(list(spec_md.num_draft_tokens))
    seen = set()
    for layer, md in attn.items():
        if id(md) in seen:
            continue
        seen.add(id(md))
        for k, v in md.items():
            res[f"{layer}.{k}"] = v if isinstance(v, torch.Tensor) else torch.tensor(int(v))
    return res


def assert_same(a, b, where):
    assert a.keys() == b.keys(), where
    for k in a:
        x, y = a[k], b[k]
        assert x.dtype == y.dtype and x.shape == y.shape, f"{where}: {k}: {x.dtype}{tuple(x.shape)} vs {y.dtype}{tuple(y.shape)}"
        assert x.stride() == y.stride(), f"{where}: {k}: stride {x.stride()} vs {y.stride()}"
        assert torch.equal(x, y), f"{where}: {k} differs"


def assert_distinct_objects(out, where):
    """A graph input appears once: no tensor object is shared by two groups or by two keys of one group."""
    attn = out[3]
    seen = {}
    for layer, md in {id(m): (l, m) for l, m in attn.items()}.values():
        for k, v in md.items():
            if isinstance(v, torch.Tensor):
                assert id(v) not in seen, f"{where}: {layer}.{k} is {seen[id(v)]}"
                seen[id(v)] = f"{layer}.{k}"


def run_step(runner, sim, drafts, on, monkeypatch):
    monkeypatch.setenv(ENV, "1" if on else "0")
    return runner._prepare_model_input(sim.sched(drafts))


class Twin:
    """The same serving steps on a runner with the switch off and one with it on, compared after each step."""

    def __init__(self, monkeypatch, seed=7):
        self.mp = monkeypatch
        self.off = Sim(make_runner(), seed)
        self.on = Sim(make_runner(), seed)
        self.steps = 0
        self.ctx_blocks = set()
        self.layouts = set()

    def add(self, ctx):
        a, b = self.off.add(ctx), self.on.add(ctx)
        assert a == b
        return a

    def remove(self, rid):
        self.off.remove(rid)
        self.on.remove(rid)

    def advance(self, rid, n):
        self.off.advance(rid, n)
        self.on.advance(rid, n)

    def live(self):
        return list(self.off.r.input_batch.req_ids)

    def step(self, drafts):
        # the scheduler shares the rows of the largest graph; callers pass what fits
        o = run_step(self.off.r, self.off, drafts, False, self.mp)
        n = run_step(self.on.r, self.on, drafts, True, self.mp)
        where = f"step {self.steps}"
        assert_same(flat(o), flat(n), where)
        assert_distinct_objects(n, where)
        assert_distinct_objects(o, where)
        self.steps += 1
        md = n[3]
        self.ctx_blocks.add(md["layers.g.0.attn"]["max_blocks_per_seq"])
        self.layouts.add(tuple(drafts))
        return o, n


def fit(n_live, rng):
    """Draft counts for ``n_live`` requests that the largest row graph holds, as the scheduler would share them."""
    free = ROWS[-1] - SLOTS
    caps = [int(rng.integers(0, K + 1)) for _ in range(n_live)]
    return dspark_rows.share_rows(caps, free)


def scenario(twin, steps=140):
    """Requests join and leave, accept 1..K+1 tokens a step, and the context crosses the first context bucket."""
    rng = np.random.default_rng(3)
    twin.add(900)
    twin.add(300)
    for t in range(steps):
        live = twin.live()
        if t == 12:
            twin.add(40)
        if t == 30 and len(live) > 2:
            twin.remove(live[1])  # a request leaves; the batch is condensed
        if t == 45:
            twin.add(1500)
        if t == 60:
            twin.remove(twin.live()[0])
            twin.add(2200)
        if t in (80, 81):
            twin.add(10)
        if t == 100:
            for rid in twin.live()[:-1]:
                twin.remove(rid)
        live = twin.live()
        twin.step(fit(len(live), rng) if t % 3 else [min(K, SLOTS // max(len(live), 1))] * len(live))
        for rid in live:
            twin.advance(rid, int(rng.integers(1, K + 2)))


def test_steps_give_the_old_tensors(monkeypatch):
    twin = Twin(monkeypatch)
    scenario(twin)
    # the run covered what the cache has to follow: more than one context bucket and several row layouts
    assert len(twin.ctx_blocks) >= 2, twin.ctx_blocks
    assert len(twin.layouts) >= 6


def test_unchanged_tables_reuse_the_tensors_and_a_new_upload_ends_them(monkeypatch):
    sim = Sim(make_runner())
    sim.add(700)
    sim.add(300)
    drafts = [2, 2]

    def prep():
        monkeypatch.setenv(ENV, "1")
        return sim.r._prepare_model_input(sim.sched(drafts))[3]

    first = prep()
    names = ("full_block_table_tensor", "block_table_tensor", "swa_kv_pos_offset", "verify_row_req")
    group0, group3 = "layers.0.0.attn", "layers.g.0.attn"
    # nothing changed in the tables: the same objects come back (a no-op step; tokens do not enter any of them)
    second = prep()
    for layer in (group0, group3):
        for k in names:
            assert second[layer][k] is first[layer][k], (layer, k)
    # a block table change gives new tensors for that upload
    sim.advance(sim.r.input_batch.req_ids[0], 200)
    third = prep()
    assert third[group3]["full_block_table_tensor"] is not first[group3]["full_block_table_tensor"]
    # the object of a group is never the object of another group
    assert second[group0]["full_block_table_tensor"] is not second["layers.1.0.attn"]["full_block_table_tensor"]
    assert second[group0]["verify_row_req"] is not second["layers.1.0.attn"]["verify_row_req"]


def test_off_builds_each_step_as_before(monkeypatch):
    sim = Sim(make_runner())
    sim.add(700)
    sim.add(300)
    monkeypatch.setenv(ENV, "0")
    a = sim.r._prepare_model_input(sim.sched([2, 2]))[3]
    b = sim.r._prepare_model_input(sim.sched([2, 2]))[3]
    for layer in ("layers.0.0.attn", "layers.g.0.attn"):
        assert b[layer]["full_block_table_tensor"] is not a[layer]["full_block_table_tensor"]
        assert b[layer]["verify_row_req"] is not a[layer]["verify_row_req"]
    assert not sim.r._row_req_cache
    assert all(not s.derived and s.version == 0 for s in sim.r._block_table_groups.values())
    assert all(s.table_version == 0 and s.rows is not None for s in sim.r._swa_groups.values())


def test_the_remap_is_the_old_remap_for_every_value(monkeypatch):
    """Block id 0 (the null block) becomes -1 and nothing else changes: the two remaps agree on every int32."""
    rng = np.random.default_rng(5)
    for value in (None,):
        raw = rng.integers(0, 2**31 - 1, size=(8, 256), dtype=np.int32)
        raw[rng.random(raw.shape) < 0.4] = 0
        raw[0, :] = 0
        raw[1, 0] = np.iinfo(np.int32).max
        outs = []
        for on in ("0", "1"):
            monkeypatch.setenv(ENV, on)
            r = nmr.NeuronModelRunner.__new__(nmr.NeuronModelRunner)
            r.device = "cpu"
            r._block_table_groups = {}
            buf = SimpleNamespace(np=raw.copy(), cpu=torch.from_numpy(raw.copy()))
            outs.append(r._block_table_device_tensor(0, buf))
        assert outs[0].dtype == outs[1].dtype == torch.int32
        assert torch.equal(outs[0], outs[1])
        expect = np.where(raw == 0, -1, raw).astype(np.int32)
        assert np.array_equal(outs[1].numpy(), expect)


def test_the_row_to_request_store_is_bounded(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setattr(drr, "_ROW_REQ_CACHE_LIMIT", 4)
    sim = Sim(make_runner())
    sim.add(100)
    sim.add(100)
    rng = np.random.default_rng(1)
    for _ in range(40):
        sim.r._prepare_model_input(sim.sched([int(rng.integers(0, K + 1)) for _ in range(2)]))
    assert 0 < len(sim.r._row_req_cache) <= 4


@pytest.mark.parametrize("value, expected", [(None, False), ("1", True), ("0", False), ("false", False)])
def test_the_environment_variable(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    assert envs.VLLM_NEURON_SPEC_PREP_CACHE is expected


# -- the comparison must see a stale cache -------------------------------------------------------------------------


def test_stale_derived_tensors_fail_the_comparison(monkeypatch):
    """Derived tensors that outlive their upload (the store is never emptied) change the tensors: the twin run fails."""
    stores = {}

    def never_empty(self, group_id, blk_table):
        if not self._block_tables_fresh:
            return None
        return stores.setdefault((id(self), group_id), {})

    monkeypatch.setattr(nmr.NeuronModelRunner, "_derived_tensors", never_empty)
    with pytest.raises(AssertionError):
        scenario(Twin(monkeypatch))


def test_a_stale_window_table_fails_the_comparison(monkeypatch):
    """A window-table check that says 'same' whatever the table did (a version that is never compared) fails too."""
    monkeypatch.setattr(
        nmr._SwaGroupState,
        "hits_version",
        lambda self, gather_index, table_version: self.trimmed_table is not None,
    )
    with pytest.raises(AssertionError):
        scenario(Twin(monkeypatch))


def test_a_stale_row_to_request_tensor_fails_the_comparison(monkeypatch):
    """A row-to-request store keyed without the rows (only the group and the graph) returns another layout's tensor."""

    def coarse(self, total_tokens, device, group_id=None):
        layout = self._rows_step
        if layout is None or layout.graph_rows != total_tokens:
            return None
        if not envs.VLLM_NEURON_SPEC_PREP_CACHE:
            return self._rows_row_req_tensor(layout, device)
        store = getattr(self, "_row_req_cache", None) or {}
        self._row_req_cache = store
        key = (group_id, layout.graph_rows)
        if key not in store:
            store[key] = self._rows_row_req_tensor(layout, device)
        return store[key]

    monkeypatch.setattr(drr.DSparkRowsRunnerMixin, "_rows_row_req_for", coarse)
    with pytest.raises(AssertionError):
        scenario(Twin(monkeypatch))


# -- VLLM_NEURON_SWA_TABLE_ON_DEMAND ---------------------------------------------------------------------------------

DEMAND = "VLLM_NEURON_SWA_TABLE_ON_DEMAND"
SWA_LAYERS = [f"layers.{g}.0.attn" for g in range(N_SWA)]


class DemandTwin(Twin):
    """The twin run with the on-demand switch on the second runner; ``cache`` adds VLLM_NEURON_SPEC_PREP_CACHE there.

    Everything must be equal but the whole table of a sliding-window group, which no decode graph reads: that one is
    a constant with the dtype, shape and stride of the old tensor.
    """

    def __init__(self, monkeypatch, cache=False):
        super().__init__(monkeypatch)
        self.cache = cache

    def step(self, drafts, prefill=None):
        outs = []
        for sim, on in ((self.off, False), (self.on, True)):
            self.mp.setenv(DEMAND, "1" if on else "0")
            self.mp.setenv(ENV, "1" if on and self.cache else "0")
            outs.append(sim.r._prepare_model_input(sim.sched(drafts) if prefill is None else prefill(sim)))
        o, n = (flat(x) for x in outs)
        where = f"step {self.steps}"
        assert_distinct_objects(outs[1], where)
        for layer in SWA_LAYERS if prefill is None else ():
            old, new = o.pop(f"{layer}.full_block_table_tensor"), n.pop(f"{layer}.full_block_table_tensor")
            assert (old.dtype, old.shape, old.stride()) == (new.dtype, new.shape, new.stride()), where
            assert bool((new == -1).all()), where
        assert_same(o, n, where)
        self.steps += 1
        return outs


@pytest.mark.parametrize("cache", [False, True])
def test_on_demand_changes_only_the_table_nothing_reads(monkeypatch, cache):
    scenario(DemandTwin(monkeypatch, cache))


def test_on_demand_decode_uploads_no_whole_window_table(monkeypatch):
    uploads = []
    real = nmr.NeuronModelRunner._block_table_device_tensor

    def count(self, group_id, buffer):
        uploads.append(group_id)
        return real(self, group_id, buffer)

    monkeypatch.setattr(nmr.NeuronModelRunner, "_block_table_device_tensor", count)
    for value, groups in (("0", set(range(N_SWA + 1))), ("1", {N_SWA})):
        monkeypatch.setenv(DEMAND, value)
        uploads.clear()
        sim = Sim(make_runner())
        sim.add(700)
        for _ in range(5):
            sim.r._prepare_model_input(sim.sched([2]))
            sim.advance(sim.r.input_batch.req_ids[0], 4)
        assert set(uploads) == groups


def prefill_of(rid_index, tokens):
    """One request schedules ``tokens`` prompt tokens: a step that reads the whole table."""

    def make(sim):
        rid = sim.r.input_batch.req_ids[rid_index]
        n = {rid: tokens}
        return SimpleNamespace(
            num_scheduled_tokens=dict(n),
            num_scheduled_tokens_padded=dict(n),
            scheduled_spec_decode_tokens={},
            total_num_scheduled_tokens=tokens,
        )

    return make


@pytest.mark.parametrize("cache", [False, True])
def test_on_demand_prefill_gets_the_table_as_it_is_now(monkeypatch, cache):
    """Decode steps change the tables without an upload; the next prefill must see all of it."""
    twin = DemandTwin(monkeypatch, cache)
    rid = twin.add(512)
    for tokens in (256, 256, 128):
        out = twin.step(None, prefill=prefill_of(0, tokens))
        table = out[1][3][SWA_LAYERS[0]]["full_block_table_tensor"]
        assert bool((table != -1).any())
        for _ in range(6):
            twin.step([2])
            twin.advance(rid, 16)
        twin.advance(rid, int(-twin.on.r.input_batch.num_computed_tokens_cpu[0]) % 256)


def test_on_demand_under_async_spec_decode_matches_full_table_correction(monkeypatch):
    """Under async spec decode, on-demand SWA skips whole-table uploads and produces bit-exact
    corrected positions and slot_mapping through correct_spec_decode_positions_and_slot_mapping."""
    from vllm_neuron.functional.spec_decode_correction import (
        correct_spec_decode_positions_and_slot_mapping,
    )

    monkeypatch.setattr(nmr.NeuronModelRunner, "_model_is_async_spec_decoded", lambda self: True)
    uploads: list[int] = []
    real_upload = nmr.NeuronModelRunner._block_table_device_tensor

    def track(self, group_id, buffer):
        uploads.append(group_id)
        return real_upload(self, group_id, buffer)

    twin = DemandTwin(monkeypatch, cache=True)
    twin.off.r.use_async_scheduling = True
    twin.on.r.use_async_scheduling = True
    rng = np.random.default_rng(19)
    twin.add(900)
    twin.add(300)
    for t in range(80):
        live = twin.live()
        if t == 15:
            twin.add(1600)
        if t == 35 and len(live) > 2:
            twin.remove(live[0])
        live = twin.live()
        drafts = fit(len(live), rng)
        monkeypatch.setattr(nmr.NeuronModelRunner, "_block_table_device_tensor", real_upload)
        monkeypatch.setenv(DEMAND, "0")
        monkeypatch.setenv(ENV, "0")
        out_off = twin.off.r._prepare_model_input(twin.off.sched(drafts))

        uploads.clear()
        monkeypatch.setattr(nmr.NeuronModelRunner, "_block_table_device_tensor", track)
        monkeypatch.setenv(DEMAND, "1")
        monkeypatch.setenv(ENV, "1")
        out_on = twin.on.r._prepare_model_input(twin.on.sched(drafts))
        assert set(uploads) <= {N_SWA}, f"step {t}: SWA full table uploaded under async: {uploads}"

        # Pass both prepared steps through real on-device async correction with random rejections 0..K.
        prev_drafts = torch.full((SLOTS,), K, dtype=torch.int32)
        prev_sampled = torch.full((SLOTS, K + 1), -1, dtype=torch.int32)
        for s in range(SLOTS):
            n_valid = int(rng.integers(1, K + 2))  # 1..K+1 -> num_rejected in 0..K
            prev_sampled[s, :n_valid] = torch.arange(10, 10 + n_valid, dtype=torch.int32)
        if out_on[4] is not None:
            req_idx = torch.from_numpy(out_on[4].rows_layout.row_req.astype(np.int64))
        else:
            req_idx = torch.arange(SLOTS, dtype=torch.int64)
        pos_off, meta_off = correct_spec_decode_positions_and_slot_mapping(
            out_off[1].to(torch.int32), out_off[3], prev_sampled, prev_drafts, req_idx, vocab_size=262144
        )
        pos_on, meta_on = correct_spec_decode_positions_and_slot_mapping(
            out_on[1].to(torch.int32), out_on[3], prev_sampled, prev_drafts, req_idx, vocab_size=262144
        )
        assert torch.equal(pos_off, pos_on), f"step {t}: corrected positions differ"
        for layer in meta_off:
            assert torch.equal(
                meta_off[layer]["slot_mapping"], meta_on[layer]["slot_mapping"]
            ), f"step {t}: {layer} corrected slot_mapping differs"
        for rid in live:
            twin.advance(rid, int(rng.integers(1, K + 2)))


def test_on_demand_under_async_falls_back_when_window_too_narrow_for_rollback(monkeypatch):
    """If (num_swa_blocks - 1) * block_size < 2 * K under async spec decode, on-demand falls back to full upload."""
    monkeypatch.setattr(nmr.NeuronModelRunner, "_model_is_async_spec_decoded", lambda self: True)
    r = make_runner()
    r.use_async_scheduling = True
    # Force a tiny trimmed window (2 blocks * 16 = 32 -> (2 - 1) * 16 = 16) with K = 16 (2*K = 32 > 16).
    monkeypatch.setattr(nmr.NeuronModelRunner, "_compute_swa_num_blocks", lambda self, sw, bs, b: 2)
    r.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=16)
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "")
    monkeypatch.setenv(DEMAND, "1")
    sim = Sim(r)
    sim.add(700)
    out = r._prepare_model_input(sim.sched([0]))
    table = out[3][SWA_LAYERS[0]]["full_block_table_tensor"]
    assert bool((table != -1).any()), "narrow window under async spec decode must upload full SWA table"


def test_swa_overflow_tail_matches_pad_reference_without_full_table_pad(monkeypatch):
    """Near max_model_len (gather_index overflows table width), clamped gather + oob nulling is bit-exact."""
    for on_demand in ("0", "1"):
        for cache in ("0", "1"):
            monkeypatch.setenv(DEMAND, on_demand)
            monkeypatch.setenv(ENV, cache)
            r = make_runner()
            sim = Sim(r, seed=11)
            rid = sim.add(MAX_LEN - 16)
            # Push computed length to MAX_LEN - 1 so ctx_len + active_tail reaches past the last column.
            idx = r.input_batch.req_id_to_index[rid]
            r.input_batch.num_computed_tokens_cpu[idx] = MAX_LEN - 1
            out = r._prepare_model_input(sim.sched([0]))
            bt_got = out[3][SWA_LAYERS[0]]["block_table_tensor"]
            off_got = out[3][SWA_LAYERS[0]]["swa_kv_pos_offset"]

            # Direct np.pad reference on the raw host table.
            raw = r.input_batch.block_table[0].block_table.np[:SLOTS]
            num_swa = r._compute_swa_num_blocks(WINDOW, SBLOCK, SLOTS)
            ctx_lens = r.input_batch.num_computed_tokens_cpu[:SLOTS]
            start_blocks = np.clip((ctx_lens + K) // SBLOCK - num_swa + 1, 0, None)
            gidx = start_blocks[:, None] + np.arange(num_swa, dtype=start_blocks.dtype)
            overflow = int(gidx.max()) + 1 - raw.shape[1]
            assert overflow > 0
            padded = np.pad(raw, ((0, 0), (0, overflow)), constant_values=0)
            ref = np.take_along_axis(padded, gidx, axis=1)
            ref = np.where(ref == 0, -1, ref).astype(np.int32)
            assert torch.equal(bt_got, torch.from_numpy(ref)), (on_demand, cache)
            assert torch.equal(off_got, torch.from_numpy((start_blocks * SBLOCK).astype(np.int32)))


def test_swa_on_demand_gathers_once_and_reuses_unchanged_offset(monkeypatch):
    """On an on-demand SWA miss where block IDs change without shifting start_blocks,
    np.take_along_axis runs once per group and swa_kv_pos_offset reuses its cached tensor."""
    monkeypatch.setenv(DEMAND, "1")
    monkeypatch.setenv(ENV, "1")
    r = make_runner()
    sim = Sim(r, seed=5)
    sim.add(700)
    first = r._prepare_model_input(sim.sched([2]))[3]
    off0 = first[SWA_LAYERS[0]]["swa_kv_pos_offset"]
    bt0 = first[SWA_LAYERS[0]]["block_table_tensor"]

    # Mutate a block ID inside the active SWA window without changing num_computed_tokens (start_blocks unchanged).
    start_blk = int(off0[0].item()) // SBLOCK
    for g in range(N_SWA):
        r.input_batch.block_table[g].block_table.np[0, start_blk + 2] = 77777

    calls = 0
    real_take = np.take_along_axis

    def count_take(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_take(*args, **kwargs)

    monkeypatch.setattr(np, "take_along_axis", count_take)
    second = r._prepare_model_input(sim.sched([2]))[3]
    assert calls == N_SWA, f"expected 1 take_along_axis per SWA group ({N_SWA}), got {calls}"
    assert second[SWA_LAYERS[0]]["swa_kv_pos_offset"] is off0
    assert second[SWA_LAYERS[0]]["block_table_tensor"] is not bt0
    assert int(second[SWA_LAYERS[0]]["block_table_tensor"][0, 2].item()) == 77777


def test_a_stale_window_fails_the_on_demand_comparison(monkeypatch):
    """A window check that always says 'same' is caught by the comparison."""
    real = nmr._SwaGroupState.hits

    def stale(self, gather_index, rows):
        if rows.shape == gather_index.shape:  # the on-demand runner: it compares the window, not the table
            return self.trimmed_table is not None
        return real(self, gather_index, rows)

    monkeypatch.setattr(nmr._SwaGroupState, "hits", stale)
    with pytest.raises(AssertionError):
        scenario(DemandTwin(monkeypatch))


# -- full-step launch & draft caching (VLLM_NEURON_SPEC_PREP_CACHE) -------------------------------------------------


def _collect_distinct_tensors(obj, path, seen, where):
    if isinstance(obj, torch.Tensor):
        assert id(obj) not in seen, f"{where}: duplicate tensor identity {path} is {seen[id(obj)]}"
        seen[id(obj)] = path
    elif isinstance(obj, dict):
        # Layers in the same KV group intentionally share the per-group metadata dict.
        visited_dicts = set()
        for k, v in obj.items():
            if isinstance(v, dict) and id(v) in visited_dicts:
                continue
            if isinstance(v, dict):
                visited_dicts.add(id(v))
            _collect_distinct_tensors(v, f"{path}.{k}", seen, where)
    elif hasattr(obj, "__dataclass_fields__"):
        for f in obj.__dataclass_fields__:
            _collect_distinct_tensors(getattr(obj, f), f"{path}.{f}", seen, where)


def _make_full_step_runner(async_spec: bool):
    import contextlib
    from vllm_neuron.vllm.spec_decode.decorator import async_speculative_decoding
    from vllm_neuron.vllm.spec_decode.dspark import DSparkProposer

    r = make_runner()
    r.use_async_scheduling = async_spec
    r.on_device_sampling = True
    r.is_eagle3_spec = False
    r.is_dflash_spec = True
    r.lora_manager = None
    r._tensor_replacer = None
    r._target_tensor_capture = None
    r._draft_tensor_capture = None
    r._debug_logits_dir = None
    r._on_device_logits = None
    r._current_inputs_embeds = None
    r._current_is_token_ids = None
    r._async_reorder_kwargs = None
    r._rows_use_async_draft_source = False
    r.rank_tensor = torch.tensor([0], dtype=torch.int32)
    r.vllm_config.model_config = SimpleNamespace(model="ergo-test", enforce_eager=False)
    r.async_execution_buffer = {}
    r._snapshot_capture_context = lambda *a, **k: contextlib.nullcontext()

    @async_speculative_decoding
    class _SpyTarget:
        config = SimpleNamespace(vocab_size=262144)

        def __init__(self):
            self.seen_raw_kwargs = None
            self.seen_post_prologue = None

        def forward(self, input_ids, positions=None, attn_metadata=None, spec_decode_metadata=None, sampling_positions=None, sampling_params=None, **kw):
            self.seen_post_prologue = {
                "input_ids": input_ids.clone(),
                "positions": positions.clone(),
                "sampling_positions": sampling_positions.clone(),
                "sampling_params": sampling_params.clone(),
                "draft_token_ids": spec_decode_metadata.draft_token_ids.clone(),
                "cu_draft": spec_decode_metadata.cu_num_draft_tokens.clone(),
                "cu_sampled": spec_decode_metadata.cu_num_sampled_tokens.clone(),
                "target_idx": spec_decode_metadata.target_logits_indices.clone(),
                "bonus_idx": spec_decode_metadata.bonus_logits_indices.clone(),
                "logits_idx": spec_decode_metadata.logits_indices.clone(),
                "swa0_slots": attn_metadata[SWA_LAYERS[0]]["slot_mapping"].clone(),
                "glob_slots": attn_metadata["layers.g.0.attn"]["slot_mapping"].clone(),
            }
            bs = spec_decode_metadata.bonus_logits_indices.shape[0]
            t = input_ids.shape[0]
            sampled = torch.full((bs, K + 1), -1, dtype=torch.int32)
            sampled[:, 0] = 42
            sampled[:, 1] = 43
            aux = torch.ones((t, 4), dtype=torch.bfloat16)
            return sampled, aux, None

    target = _SpyTarget()

    def wrapped_target(**kw):
        target.seen_raw_kwargs = dict(kw)
        return target.forward(**kw)

    wrapped_target._async_spec_decoded = async_spec
    r.model = wrapped_target
    r._spy_target = target

    class _SpyDSpark(DSparkProposer):
        def __init__(self):
            self.num_speculative_tokens = K
            self.num_slots = SLOTS
            self.scratch_slot = SLOTS
            self._slot_of = {}
            self._free_slots = list(range(SLOTS))
            self._prefix_cache_on = False
            self._async_drain_fn = None
            self._ring_slots_cache = None
            self.seen_draft_kwargs = None
            self.model = SimpleNamespace(model=SimpleNamespace(free_slot=lambda slot: None))

        def propose(
            self,
            target_token_ids,
            target_positions,
            target_hidden_states,
            last_token_indices,
            attn_metadata,
            raw_sampled_token_ids,
            prev_sampled_token_ids=None,
            prev_num_draft_tokens=None,
            req_indices_per_token=None,
            cur_num_draft_tokens=None,
            req_ids=None,
            **kw,
        ):
            bs = last_token_indices.shape[0]
            rs = self.ring_slots(req_ids, bs, target_hidden_states.device)
            self.seen_draft_kwargs = {
                "target_positions": target_positions,
                "target_hidden_states": target_hidden_states,
                "last_token_indices": last_token_indices,
                "raw_sampled_token_ids": raw_sampled_token_ids,
                "prev_sampled_token_ids": prev_sampled_token_ids,
                "prev_num_draft_tokens": prev_num_draft_tokens,
                "req_indices_per_token": req_indices_per_token,
                "cur_num_draft_tokens": cur_num_draft_tokens,
                "ring_slots": rs,
            }
            draft_all = torch.arange(1, bs * (K + 1) + 1, dtype=torch.int32).reshape(bs, K + 1)
            return draft_all, draft_all[:, 1:].contiguous()

    r.drafter = _SpyDSpark()
    return r


@pytest.mark.parametrize("async_spec", [False, True])
def test_full_step_forward_and_draft_cache_bit_exact_and_distinct(monkeypatch, async_spec):
    """Full-step twin test across greedy, stochastic (top_k/top_p/temp), batch changes, and
    async draft gather: cached path produces bit-exact inputs/outputs with strictly distinct
    tensor identities across all graph arguments and reuses steady-state device tensors."""
    r_off = _make_full_step_runner(async_spec)
    r_on = _make_full_step_runner(async_spec)
    s_off = Sim(r_off, seed=13)
    s_on = Sim(r_on, seed=13)

    for s in (s_off, s_on):
        s.add(700)
        s.add(300)

    def set_sampling(r, mode):
        n = r.input_batch.num_reqs
        if mode == "greedy":
            r.input_batch.sampling_metadata = SimpleNamespace(
                top_k=None, top_p=None, temperature=None, max_num_logprobs=None
            )
        elif mode == "stochastic_a":
            r.input_batch.sampling_metadata = SimpleNamespace(
                top_k=torch.tensor([50] * n, dtype=torch.int32),
                top_p=torch.tensor([0.95] * n, dtype=torch.float32),
                temperature=torch.tensor([1.0] * n, dtype=torch.float32),
                max_num_logprobs=None,
            )
        else:
            r.input_batch.sampling_metadata = SimpleNamespace(
                top_k=None,
                top_p=torch.tensor([0.8 + 0.05 * i for i in range(n)], dtype=torch.float32),
                temperature=torch.tensor([0.6 + 0.1 * i for i in range(n)], dtype=torch.float32),
                max_num_logprobs=None,
            )

    prev_drafts = None
    prev_steady_sp = None
    prev_steady_cu = None
    prev_steady_rs = None
    modes = ["greedy", "greedy", "stochastic_a", "stochastic_a", "stochastic_b", "stochastic_b"]

    for step, mode in enumerate(modes):
        if step == 4:
            # Batch change: add a third request & replace sampling_metadata with fresh multi-element tensors.
            for s, r in ((s_off, r_off), (s_on, r_on)):
                s.add(500)
                r._batch_sampling_version += 1
        # Keep the same SamplingMetadata object on repeated modes (mirroring steady-state InputBatch).
        if step == 0 or modes[step] != modes[step - 1] or step == 4:
            set_sampling(r_off, mode)
            set_sampling(r_on, mode)

        drafts = [2] * r_off.input_batch.num_reqs
        for r in (r_off, r_on):
            if async_spec and step > 0:
                bs = SLOTS
                prev_samp = torch.full((bs, K + 1), -1, dtype=torch.int32)
                prev_samp[:, :2] = 55  # 2 valid -> num_rejected = prev_d - 1
                draft_fut = torch.arange(100, 100 + bs * (K + 1), dtype=torch.int32).reshape(bs, K + 1)
                r.async_execution_buffer = {
                    "futures_sampled_token_ids": prev_samp,
                    "futures_draft_token_ids": draft_fut,
                    "prev_req_ids_ordered": list(r.input_batch.req_ids),
                    "prev_num_draft_tokens_list": list(prev_drafts),
                }
                r._rows_use_async_draft_source = step != 2  # exercise both False and True!
            else:
                r._rows_use_async_draft_source = False

        results = []
        for r, s, on in ((r_off, s_off, False), (r_on, s_on, True)):
            monkeypatch.setenv(ENV, "1" if on else "0")
            monkeypatch.setenv(DEMAND, "1" if on else "0")
            sched = s.sched(drafts)
            inp_ids, pos, log_idx, attn, spec_md, rot, mm = r._prepare_model_input(sched)
            out_t, aux_h, last_acc = r._execute_model_forward(
                inp_ids, pos, log_idx, attn, spec_md, logit_mask=None, rotary_position_ids=rot, mm_kwargs=mm
            )
            if on:
                _collect_distinct_tensors(r._spy_target.seen_raw_kwargs, "target", {}, f"step {step} on={on}")
            draft_out = r._propose_draft_token_ids(
                scheduler_output=sched,
                sampled_token_ids=out_t,
                aux_hidden_states=aux_h,
                spec_decode_metadata=spec_md,
                input_ids=inp_ids,
                positions=pos,
                attn_metadata=attn,
                logits_indices=log_idx,
                raw_sampled_token_ids=out_t,
            )
            if on:
                _collect_distinct_tensors(r.drafter.seen_draft_kwargs, "draft", {}, f"step {step} on={on}")
            results.append((r._spy_target.seen_post_prologue, r.drafter.seen_draft_kwargs, out_t, last_acc, draft_out))

        (t_off, d_off, o_off, la_off, dr_off), (t_on, d_on, o_on, la_on, dr_on) = results
        assert_same(t_off, t_on, f"target step {step} ({mode})")
        for k in d_off:
            if d_off[k] is None:
                assert d_on[k] is None, k
            else:
                assert d_off[k].dtype == d_on[k].dtype and d_off[k].shape == d_on[k].shape
                assert d_off[k].stride() == d_on[k].stride()
                assert torch.equal(d_off[k], d_on[k]), f"draft.{k} step {step}"
        assert torch.equal(o_off, o_on) and torch.equal(la_off, la_on)
        assert torch.equal(dr_off, dr_on)

        # Verify steady-state reuse on repeated steps (1, 3, 5) and invalidation on changed steps (2, 4).
        cur_sp = r_on._spy_target.seen_raw_kwargs["sampling_params"]
        cur_cu = r_on._spy_target.seen_raw_kwargs["spec_decode_metadata"].cu_num_draft_tokens
        cur_rs = r_on.drafter.seen_draft_kwargs["ring_slots"]
        if step in (1, 3, 5):
            assert cur_sp is prev_steady_sp, f"step {step}: sampling_params not reused"
            assert cur_cu is prev_steady_cu, f"step {step}: spec_decode_metadata not reused"
            assert cur_rs is prev_steady_rs, f"step {step}: ring_slots not reused"
            assert (
                r_on.drafter.seen_draft_kwargs["target_positions"]
                is r_on._spy_target.seen_raw_kwargs["positions"]
            ), f"step {step}: draft target_positions not reused from forward"
        elif step in (2, 4):
            assert cur_sp is not prev_steady_sp, f"step {step}: sampling_params failed to invalidate"
        prev_steady_sp, prev_steady_cu, prev_steady_rs = cur_sp, cur_cu, cur_rs
        prev_drafts = list(r_off._spy_target.seen_raw_kwargs["spec_decode_metadata"].num_draft_tokens)
        for rid in list(r_off.input_batch.req_ids):
            s_off.advance(rid, 2)
            s_on.advance(rid, 2)

    # Off runner must have left every new cache untouched.
    assert r_off._sampling_params_cache is None
    assert r_off._prev_num_draft_cache is None
    assert r_off._cur_num_draft_cache is None
    assert r_off._async_req_indices_cache is None
    assert r_off._row_layout_cache is None
    assert r_off._row_draft_src_cache is None
    assert r_off._rows_spec_dev_cache is None
    assert r_off.drafter._ring_slots_cache is None


def test_stale_sampling_params_cache_fails_comparison(monkeypatch):
    """Planted-fault negative test: ignoring sampling_metadata changes must be caught."""
    r_off = _make_full_step_runner(async_spec=False)
    r_on = _make_full_step_runner(async_spec=False)
    for r in (r_off, r_on):
        s = Sim(r, seed=2)
        s.add(400)
        r._sim = s
    sm1 = SimpleNamespace(top_k=None, top_p=None, temperature=torch.tensor([0.5], dtype=torch.float32), max_num_logprobs=None)
    sm2 = SimpleNamespace(top_k=None, top_p=None, temperature=torch.tensor([1.0], dtype=torch.float32), max_num_logprobs=None)
    r_off.input_batch.sampling_metadata = sm1
    r_on.input_batch.sampling_metadata = sm1

    def run_both(on_sm):
        r_off.input_batch.sampling_metadata = on_sm
        r_on.input_batch.sampling_metadata = on_sm
        outs = []
        for r, on in ((r_off, False), (r_on, True)):
            monkeypatch.setenv(ENV, "1" if on else "0")
            sched = r._sim.sched([2])
            inp, pos, li, attn, smd, rot, mm = r._prepare_model_input(sched)
            r._execute_model_forward(inp, pos, li, attn, smd, logit_mask=None, rotary_position_ids=rot, mm_kwargs=mm)
            outs.append(r._spy_target.seen_post_prologue["sampling_params"])
        return outs

    a, b = run_both(sm1)
    assert torch.equal(a, b)
    # Plant a stale cache bug: force cached batch_key to alias sm2 while holding sm1's tensor.
    stale_key, stale_map = r_on._sampling_params_cache
    r_on._sampling_params_cache = (
        (stale_key[0], sm2, sm2.top_k, sm2.top_p, sm2.temperature, stale_key[5], stale_key[6], stale_key[7]),
        stale_map,
    )
    a2, b2 = run_both(sm2)
    assert not torch.equal(a2, b2), "planted stale sampling_params cache was not detected"


def test_execute_model_skips_duplicate_prepare_after_composition_materialize(monkeypatch):
    """When batch composition changed and _materialize_pending_async_output already ran
    before the first _prepare_model_input, swap_declined must NOT re-run
    _prepare_model_input a second time (and must still run off-rank token fixup).
    """
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    runner = object.__new__(nmr.NeuronModelRunner)
    runner.model = object()
    runner.execute_model_state = None
    runner.device = torch.device("cpu")
    runner.use_async_scheduling = True
    runner.supports_mm_inputs = False
    runner.encoder_neuron_config = None
    runner.mm_encoder_only = False
    runner.speculative_config = None
    runner.is_eagle3_spec = False
    runner.is_dflash_spec = False
    runner._model_supports_async_reorder = False
    runner.on_device_sampling = False
    runner.vllm_config = SimpleNamespace()
    runner.async_execution_buffer = {
        "prev_req_ids_ordered": ["r_prev"],
        "futures_sampled_token_ids": torch.tensor([99], dtype=torch.int32),
        "async_output": SimpleNamespace(
            is_all_partial_prefill=lambda: False,
            get_output=lambda: None,
            model_runner_output=SimpleNamespace(
                req_ids=["r_prev"], sampled_token_ids=[[99]]
            ),
        ),
    }
    runner._pure_producer = False
    runner._async_output_materialized_this_step = False
    runner._batch_composition_changed = False
    runner._transition_bonus_tensor = None
    runner._sync_fallback_steps = 0
    runner._async_steps = 0
    runner.input_batch = SimpleNamespace(
        req_ids=["r_new"], num_reqs=1
    )
    runner._batch_mutation_lock = lambda: nullcontext()
    runner._update_states = lambda so: None
    runner._register_requests_for_replacement = lambda so: None
    runner._drop_transition_spec_decode_if_cache_incomplete = lambda so: None
    runner._get_grammar_bitmask = lambda so: None
    runner._raise_if_structured_outputs_disabled = lambda bm: None
    runner._build_noop_logit_mask = lambda n, d: None
    runner._pad_logit_mask_for_decode = lambda m, t: m
    runner._kv_cache_dump_context = lambda: nullcontext()
    runner.maybe_get_kv_connector_output = lambda so: nullcontext(None)
    runner._is_decode = lambda: False
    runner._is_decode_row = lambda row: False
    runner._apply_grammar_bitmask_cpu = lambda t, m: t

    prep_calls = []
    fixup_calls = []

    def fake_prepare(so, reuse_dp_padding=False):
        prep_calls.append(reuse_dp_padding)
        return (
            torch.tensor([1, 2, 3, 4], dtype=torch.int32),
            torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            torch.tensor([3], dtype=torch.int64),
            {},
            None,
            None,
            None,
        )

    def fake_fixup(ids, so):
        fixup_calls.append(ids.shape[0])
        return ids

    runner._prepare_model_input = fake_prepare
    runner._apply_async_fallback_token_fixup = fake_fixup
    runner._execute_model_forward = lambda *a, **k: (torch.zeros(1), None, None)

    monkeypatch.setattr(nmr, "has_kv_transfer_group", lambda: False)
    monkeypatch.setattr(nmr, "set_forward_context", lambda *a, **k: nullcontext())
    monkeypatch.setattr(
        nmr.neuron_offloading_connector.READBACK_GATE,
        "note_graph_submit",
        MagicMock(),
    )

    so = SimpleNamespace(
        num_scheduled_tokens={"r_new": 4},
        num_scheduled_tokens_padded={"r_new": 4},
        scheduled_spec_decode_tokens={},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], resumed_req_ids=[]),
        total_num_scheduled_tokens=4,
    )
    runner.execute_model(so)
    assert prep_calls == [False], f"expected 1 _prepare_model_input call, got {prep_calls}"
    assert fixup_calls == [4]


def test_execute_model_async_reorder_pure_prefill_drains_without_reprep(monkeypatch):
    """Under _use_async_reorder(), a pure-prefill step following a decode step skips
    the pre-_update_states materialize. The swap_declined fallback must still drain
    the pending prior decode output (preventing stale tokens on the next decode) while
    skipping the redundant second _prepare_model_input().
    """
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    runner = object.__new__(nmr.NeuronModelRunner)
    runner.model = object()
    runner.execute_model_state = None
    runner.device = torch.device("cpu")
    runner.use_async_scheduling = True
    runner.supports_mm_inputs = False
    runner.encoder_neuron_config = None
    runner.mm_encoder_only = False
    runner.speculative_config = None
    runner.is_eagle3_spec = False
    runner.is_dflash_spec = False
    runner._model_supports_async_reorder = True
    runner.on_device_sampling = False
    runner.vllm_config = SimpleNamespace()
    drained = []
    runner.async_execution_buffer = {
        "prev_req_ids_ordered": ["r_prev"],
        "futures_sampled_token_ids": torch.tensor([99], dtype=torch.int32),
        "async_output": SimpleNamespace(
            is_all_partial_prefill=lambda: False,
            get_output=lambda: drained.append("out_t_minus_1"),
            model_runner_output=SimpleNamespace(
                req_ids=["r_prev"], sampled_token_ids=[[99]]
            ),
        ),
    }
    runner._pure_producer = False
    runner._async_output_materialized_this_step = False
    runner._batch_composition_changed = False
    runner._transition_bonus_tensor = None
    runner._sync_fallback_steps = 0
    runner._async_steps = 0
    runner.input_batch = SimpleNamespace(
        req_ids=["r_new"], num_reqs=1
    )
    runner._batch_mutation_lock = lambda: nullcontext()
    runner._update_states = lambda so: None
    runner._register_requests_for_replacement = lambda so: None
    runner._drop_transition_spec_decode_if_cache_incomplete = lambda so: None
    runner._get_grammar_bitmask = lambda so: None
    runner._raise_if_structured_outputs_disabled = lambda bm: None
    runner._build_noop_logit_mask = lambda n, d: None
    runner._pad_logit_mask_for_decode = lambda m, t: m
    runner._kv_cache_dump_context = lambda: nullcontext()
    runner.maybe_get_kv_connector_output = lambda so: nullcontext(None)
    runner._is_decode = lambda: False
    runner._is_decode_shaped = lambda attn: False
    runner._is_decode_row = lambda row: False
    runner._apply_grammar_bitmask_cpu = lambda t, m: t

    prep_calls = []
    fixup_calls = []

    def fake_prepare(so, reuse_dp_padding=False):
        prep_calls.append(reuse_dp_padding)
        return (
            torch.tensor([1, 2, 3, 4], dtype=torch.int32),
            torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            torch.tensor([3], dtype=torch.int64),
            {},
            None,
            None,
            None,
        )

    def fake_fixup(ids, so):
        fixup_calls.append(ids.shape[0])
        return ids

    runner._prepare_model_input = fake_prepare
    runner._apply_async_fallback_token_fixup = fake_fixup
    runner._execute_model_forward = lambda *a, **k: (torch.zeros(1), None, None)

    monkeypatch.setattr(nmr, "has_kv_transfer_group", lambda: False)
    monkeypatch.setattr(nmr, "set_forward_context", lambda *a, **k: nullcontext())
    monkeypatch.setattr(
        nmr.neuron_offloading_connector.READBACK_GATE,
        "note_graph_submit",
        MagicMock(),
    )

    so = SimpleNamespace(
        num_scheduled_tokens={"r_new": 4},
        num_scheduled_tokens_padded={"r_new": 4},
        scheduled_spec_decode_tokens={},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], resumed_req_ids=[]),
        total_num_scheduled_tokens=4,
    )
    runner.execute_model(so)
    assert drained == ["out_t_minus_1"], f"expected prior decode output to drain, got {drained}"
    assert prep_calls == [False], f"expected 1 _prepare_model_input call, got {prep_calls}"
    assert fixup_calls == [], f"pure prefill should not invoke decode fixup, got {fixup_calls}"
