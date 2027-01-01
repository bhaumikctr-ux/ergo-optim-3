# SPDX-License-Identifier: Apache-2.0
"""Rigorous adversarial tests for Step 1B (Scheduler Throughput Optimizations)
and their harmony with R4 (full-capacity deferred KV-fetch livelock fix):

1. Default-OFF invariants, strict boolean validation, ``Optional[str]`` env semantics
   preserving ``neuron_config`` fallback, and control-file hot reload.
2. ``VLLM_NEURON_INTERLEAVE_SUBCHUNK_GUARD``:
   - Yields on ``pre_sub``-budgeted P25-AL cadence when young requests stay ``<= target``
     under ``prefill_chunks_per_decode_step * pre_sub``.
   - Holds to ``interleave_max_decode_steps`` when multi-chunk ``N * pre_sub`` WOULD breach
     ``target`` (regression test for Fix #7 under-projection bug).
   - Falls back cleanly when EMA is missing/zero or ``interleave_subchunk_tokens=0``.
3. ``VLLM_NEURON_WAITING_FIT_FIRST``:
   - Zero extra prefix-hash lookups on ``_hit_memo`` hits (Fix #5 CPU regression guard).
   - Subtracts ``watermark_blocks``, derives exact hybrid global + sliding block math.
   - Enforces ``2 * waiting_order_age_s`` anti-starvation priority AHEAD of fit demotion (Fix #6).
   - Protects fit-demoted long prompts from LRU prefix eviction via ``_protect_hit_paths`` (Fix #6).
4. ``VLLM_NEURON_PRIORITIZE_COMPLETED_KV_HOLDING``:
   - Mutates ``kv_holding_waiting`` IN-PLACE, preserving vLLM's ``FCFSRequestQueue`` subclass
     (Fix #3 crash guard).
   - Never widens in Branch 3.1 (ongoing prefill in ``running``) (Fix #4).
   - Full-capacity promotion (``23+1=24``, ``22+2=24``, ``22+aside+1=24``) without over-admitting
     past ``max_num_active_reqs`` (R4 harmony).
   - Ready ``kv_holding_waiting`` never starved by an unschedulable ``waiting[0]`` KV refusal.
   - Exception during base schedule always restores hidden ``waiting`` and capacity caps.
"""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import RequestStatus

import vllm_neuron.envs as envs
from vllm_neuron.vllm.core.scheduler import (
    HIT_LOOKUP_KEEP_S,
    NeuronScheduler,
    PauseState,
    SchedulerState,
    _scheduler_option,
)


class _FakeFCFSRequestQueue(deque):
    """Minimal stand-in for vLLM's FCFSRequestQueue verifying in-place mutation."""

    def peek_request(self):
        return self[0]

    def pop_request(self):
        return self.popleft()


def _base_options(**overrides):
    opts = {
        "prefill_chunks_per_decode_step": 1,
        "decode_steps_per_prefill": 1,
        "decode_target_ms": 80.0,
        "prefix_refresh_s": 0.0,
        "ttft_guard_s": 0.0,
        "ttft_guard_target_ms": 0.0,
        "waiting_order": "hit_first",
        "waiting_skip_s": 600.0,
        "prefill_pass_tokens": 0,
        "waiting_order_age_s": 0.0,
        "waiting_order_boost": 1000.0,
        "interleave_itl_guard": False,
        "interleave_itl_guard_osl": 200,
        "interleave_max_decode_steps": 24,
        "interleave_subchunk_tokens": 0,
        "interleave_min_decode_concurrency": 1,
        "interleave_subchunk_guard": False,
        "waiting_fit_first": False,
        "prioritize_completed_kv_holding": False,
    }
    opts.update(overrides)
    return opts


def _empty_out() -> SchedulerOutput:
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        kv_connector_metadata=None,
    )


def _tok_out(req_tokens: dict[str, int]) -> SchedulerOutput:
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
        num_scheduled_tokens=dict(req_tokens),
        total_num_scheduled_tokens=sum(req_tokens.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        kv_connector_metadata=None,
    )


class _Req:
    def __init__(
        self,
        rid: str,
        *,
        prompt_len: int = 1000,
        computed: int = 0,
        num_output: int = 0,
        status: RequestStatus = RequestStatus.WAITING,
        block_hashes: list[int] | None = None,
        al_ema: float = 3.5,
        first_tok_at: float | None = None,
    ):
        self.request_id = rid
        self.num_prompt_tokens = prompt_len
        self.num_tokens = prompt_len + num_output
        self.num_computed_tokens = computed
        self.num_output_tokens = num_output
        self.num_preemptions = 0
        self.status = status
        self.lora_request = None
        self.structured_output_request = None
        self.use_structured_output = False
        self.kv_transfer_params = None
        self.block_hashes = block_hashes if block_hashes is not None else [1, 2, 3]
        self.spec_token_ids = []
        self._itl_guard_al_ema = al_ema
        if first_tok_at is not None:
            self._itl_guard_first_tok_ts = first_tok_at
            self._itl_guard_output_tokens = num_output


def _make_stub_scheduler(
    *,
    now: float = 1000.0,
    max_num_batched_tokens: int = 2048,
    buckets: tuple[int, ...] = (512, 2048),
    dcp_stride: int = 256,
    **opt_overrides,
) -> NeuronScheduler:
    s = object.__new__(NeuronScheduler)
    s._dcp_stride = dcp_stride
    s._pack = 1
    s._rows_graphs = ()
    s._rows_cut = []
    s._ttft_guard_on = False
    s._control_file = None
    s._control_checked_at = None
    s._control_mtime = None
    s._subchunk_warned = False
    s._prefill_steps_since_decode = 0
    s._interleave_decode_steps = 0
    s.max_decode_steps_per_prefill = 16
    s._step_time_ema = {}
    s._prefill_bucket_time_ema = {}
    s._decode_tokens_ema = 3.5
    s._pending_step_kinds = {}
    s._pending_step_rows_graph = {}
    s._last_planned_rows_graph = None
    s._rows_graph_time_ema = {}
    s._last_output_time = None
    s._logged_decode_steps = None
    s._eviction_log = None
    s._step_trace = None
    s._resumed_prefill_end = {}
    s._hit_memo = {}
    s._arrival = {}
    s._arrival_no = 0
    s._waiting_seen = {}
    s._skip_needs = {}
    s._fit_deferred = set()
    s._optional_failed = set()
    s._protected = None
    s._protected_at = 0.0
    s.hit_first_blocks_protected = 0
    s.hit_first_lookups = 0
    s.connector = None
    s._clock_now = now
    s._clock = lambda: s._clock_now
    s.num_batched_tokens_buckets = list(buckets)
    s.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=max_num_batched_tokens,
        async_scheduling=True,
    )
    s._set_scheduler_options(_base_options(**opt_overrides))
    return s


# ===========================================================================
# 1. Option parsing, defaults, Optional[str] env semantics & control file
# ===========================================================================


@pytest.mark.parametrize("env_name,opt_key", [
    ("VLLM_NEURON_INTERLEAVE_SUBCHUNK_GUARD", "interleave_subchunk_guard"),
    ("VLLM_NEURON_WAITING_FIT_FIRST", "waiting_fit_first"),
    ("VLLM_NEURON_PRIORITIZE_COMPLETED_KV_HOLDING", "prioritize_completed_kv_holding"),
])
def test_1b_envs_default_none_and_preserve_neuron_config_fallback(monkeypatch, env_name, opt_key):
    """Scheduler env vars must stay Optional[str] (None when unset) so neuron_config works."""
    monkeypatch.delenv(env_name, raising=False)
    assert getattr(envs, env_name) is None
    assert _scheduler_option({opt_key: True}, opt_key, False) is True
    assert _scheduler_option({}, opt_key, False) is False

    monkeypatch.setenv(env_name, "1")
    assert _scheduler_option({opt_key: False}, opt_key, False) == "1"


@pytest.mark.parametrize("key", [
    "interleave_subchunk_guard",
    "waiting_fit_first",
    "prioritize_completed_kv_holding",
])
@pytest.mark.parametrize("raw,expected", [
    (False, False),
    (True, True),
    (0, False),
    (1, True),
    ("0", False),
    ("false", False),
    ("no", False),
    ("off", False),
    ("", False),
    ("1", True),
    ("true", True),
    ("YES", True),
    ("on", True),
])
def test_1b_bool_option_parsing_valid(key, raw, expected):
    s = _make_stub_scheduler(**{key: raw})
    assert getattr(s, key) is expected


@pytest.mark.parametrize("key", [
    "interleave_subchunk_guard",
    "waiting_fit_first",
    "prioritize_completed_kv_holding",
])
@pytest.mark.parametrize("bad", ["maybe", "2", "flase", "invalid"])
def test_1b_bool_option_parsing_rejects_invalid(key, bad):
    with pytest.raises(ValueError, match=key):
        _make_stub_scheduler(**{key: bad})


def test_1b_control_file_hot_reloads_all_three_options(tmp_path):
    cfg = tmp_path / "sched.cfg"
    cfg.write_text(
        "interleave_subchunk_guard=1\n"
        "waiting_fit_first=true\n"
        "prioritize_completed_kv_holding=yes\n",
        encoding="utf-8",
    )
    s = _make_stub_scheduler()
    s._startup_scheduler_options = _base_options()
    s._startup_diag = {"eviction_log": "", "step_trace": ""}
    s._diag_requested = dict(s._startup_diag)
    s._apply_diag_options = lambda d: None
    s._log_scheduler_options = lambda: None
    s._diag_state = lambda: ""
    s._control_file = str(cfg)

    s._reload_control_file()
    assert s.interleave_subchunk_guard is True
    assert s.waiting_fit_first is True
    assert s.prioritize_completed_kv_holding is True


# ===========================================================================
# 2. INTERLEAVE_SUBCHUNK_GUARD (single-chunk, multi-chunk N*pre_sub, fallbacks)
# ===========================================================================


@pytest.mark.parametrize("n_chunks,pre_sub,expect_hold_to_max", [
    # Young req: 10 tokens in 0.50 s (50 ms/tok), target 80 ms/tok -> budget for 10 toks = 0.80 s (0.30 s slack).
    # pre_full = 0.90 s -> proj_full = 140 ms > 80 ms (young_at_risk under full chunk!)
    # N=1, pre_sub=0.25 s -> N*pre_sub=0.25 s -> proj_sub = 75 ms <= 80 ms -> yields on subchunk cadence (~2 steps)!
    (1, 0.25, False),
    # N=2, pre_sub=0.25 s -> N*pre_sub=0.50 s -> proj_sub = 100 ms > 80 ms -> MUST HOLD to max_decode_steps! (Fix #7!)
    (2, 0.25, True),
    # N=1, pre_sub=0.40 s -> proj_sub = 90 ms > 80 ms -> MUST HOLD to max_decode_steps!
    (1, 0.40, True),
])
def test_1b_subchunk_guard_projects_multi_chunk_turn_accurately(n_chunks, pre_sub, expect_hold_to_max):
    s = _make_stub_scheduler(
        now=100.50,
        prefill_chunks_per_decode_step=n_chunks,
        decode_steps_per_prefill=1,
        decode_target_ms=80.0,
        interleave_itl_guard=True,
        interleave_itl_guard_osl=200,
        interleave_max_decode_steps=24,
        interleave_subchunk_tokens=512,
        interleave_subchunk_guard=True,
    )
    s._step_time_ema = {"decode": 0.17, "prefill": 0.90}
    s._prefill_bucket_time_ema = {2048: 0.90, 512: pre_sub}
    # Young decode: OSL=11 (denom=10), elapsed=0.50s -> 50ms/tok
    young = _Req("y0", prompt_len=500, computed=511, num_output=11, first_tok_at=100.0, al_ema=3.5)

    # At step 4 (< 24): yields only if subchunk turn keeps young <= target
    s._interleave_decode_steps = 4
    should_end = s._interleave_decode_should_end([young])
    if expect_hold_to_max:
        assert should_end is False
        s._interleave_decode_steps = 24
        assert s._interleave_decode_should_end([young]) is True
    else:
        assert should_end is True


def test_1b_subchunk_guard_off_by_default_holds_to_24():
    s = _make_stub_scheduler(
        now=100.50,
        decode_target_ms=80.0,
        interleave_itl_guard=True,
        interleave_max_decode_steps=24,
        interleave_subchunk_tokens=512,
        interleave_subchunk_guard=False,
    )
    s._step_time_ema = {"decode": 0.17, "prefill": 0.90}
    s._prefill_bucket_time_ema = {2048: 0.90, 512: 0.20}
    young = _Req("y0", prompt_len=500, computed=510, num_output=10, first_tok_at=100.0, al_ema=3.5)

    s._interleave_decode_steps = 10
    assert s._interleave_decode_should_end([young]) is False
    s._interleave_decode_steps = 24
    assert s._interleave_decode_should_end([young]) is True


def test_1b_subchunk_guard_falls_back_when_subchunk_ema_missing():
    s = _make_stub_scheduler(
        now=100.50,
        decode_target_ms=80.0,
        interleave_itl_guard=True,
        interleave_max_decode_steps=24,
        interleave_subchunk_tokens=512,
        interleave_subchunk_guard=True,
    )
    s._step_time_ema = {"decode": 0.17, "prefill": 0.90}
    s._prefill_bucket_time_ema = {2048: 0.90}  # no 512 EMA yet
    young = _Req("y0", prompt_len=500, computed=510, num_output=10, first_tok_at=100.0, al_ema=3.5)

    s._interleave_decode_steps = 10
    assert s._interleave_decode_should_end([young]) is False


# ===========================================================================
# 3. WAITING_FIT_FIRST (memoization, watermark, hybrid pools, 2*age, LRU protect)
# ===========================================================================


def _make_fit_scheduler(
    reqs: list[_Req],
    *,
    hbm_hits: dict[str, int],
    host_hits: dict[str, int] | None = None,
    free_global: int = 100,
    free_sliding: int | None = 500,
    watermark: int = 10,
    global_bs: int = 32,
    dcp_size: int = 8,
    sliding_window: int = 4096,
    sliding_bs: int = 16,
    fit_first: bool = True,
    age_s: float = 120.0,
    skip_s: float = 600.0,
    now: float = 1000.0,
    waiting_seen: dict[str, float] | None = None,
):
    s = _make_stub_scheduler(
        now=now,
        waiting_order="hit_first",
        waiting_fit_first=fit_first,
        waiting_order_age_s=age_s,
        waiting_skip_s=skip_s,
    )
    s.waiting = _FakeFCFSRequestQueue(reqs)
    s.deferred_waiting = set()
    s._waiting_seen = waiting_seen if waiting_seen is not None else {r.request_id: now for r in reqs}
    s._arrival = {r.request_id: i for i, r in enumerate(reqs)}
    s._cache_version_val = (1, 0)
    s._hit_cache_version = lambda: s._cache_version_val
    s._lookup_enabled = lambda r: True
    host_hits = host_hits or {}
    s._host_hit_tokens = lambda r, hbm: host_hits.get(r.request_id, 0)

    lookup_calls = [0]

    def _find_hit(block_hashes, max_tok):
        lookup_calls[0] += 1
        # Map via block_hashes[0] == index into reqs
        rid = reqs[block_hashes[0]].request_id
        return ([f"blk_{rid}"], hbm_hits.get(rid, 0))

    for i, r in enumerate(reqs):
        r.block_hashes = [i]

    coordinator = SimpleNamespace(
        find_longest_cache_hit=_find_hit,
        sliding_pool=(
            SimpleNamespace(get_num_free_blocks=lambda: free_sliding)
            if free_sliding is not None
            else None
        ),
    )
    block_pool = SimpleNamespace(
        get_num_free_blocks=lambda: free_global,
        free_block_queue=SimpleNamespace(num_free_blocks=free_global),
    )
    s.kv_cache_manager = SimpleNamespace(
        enable_caching=True,
        watermark_blocks=watermark,
        coordinator=coordinator,
        block_pool=block_pool,
    )
    s.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=sliding_bs),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp_size),
    )
    s.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=global_bs, sliding_window=0)),
            SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=sliding_bs, sliding_window=sliding_window)),
        ]
    )
    s._lookup_calls = lookup_calls
    return s


def test_1b_fit_first_demotes_oversized_and_uses_hit_memo_zero_extra_lookups():
    """Oversized 400K prompt (even with deep host hit) needs > free_global HBM blocks -> demoted
    behind smaller fitting prompt; repeated calls with unchanged cache version do ZERO extra lookups!"""
    big = _Req("big", prompt_len=400_000)      # hbm_hit=0, host_hit=380K -> needs 1563 global blks (at 256 tok/blk)
    small = _Req("small", prompt_len=10_000)   # hbm_hit=0, host_hit=5K -> needs 40 global blks
    s = _make_fit_scheduler(
        [big, small],
        hbm_hits={"big": 0, "small": 0},
        host_hits={"big": 380_000, "small": 5_000},
        free_global=100,
        watermark=10,  # effective free_global = 90 blks -> small (40) fits, big (1563) does NOT
        fit_first=True,
    )

    s._order_hit_first()
    assert [r.request_id for r in s.waiting] == ["small", "big"]
    assert s._fit_deferred == {"big"}
    assert s._lookup_calls[0] == 2  # exactly 1 lookup per req, NOT 2!

    # Second call with same cache version: ZERO extra prefix-hash walks! (Fix #5)
    s._order_hit_first()
    assert s._lookup_calls[0] == 2
    assert [r.request_id for r in s.waiting] == ["small", "big"]


def test_1b_fit_first_off_keeps_exact_hit_first_order():
    big = _Req("big", prompt_len=400_000)
    small = _Req("small", prompt_len=10_000)
    s = _make_fit_scheduler(
        [big, small],
        hbm_hits={"big": 0, "small": 0},
        host_hits={"big": 380_000, "small": 5_000},
        free_global=100,
        watermark=10,
        fit_first=False,
    )
    s._order_hit_first()
    assert [r.request_id for r in s.waiting] == ["big", "small"]
    assert s._fit_deferred == set()


def test_1b_fit_first_respects_watermark_blocks_and_sliding_pool():
    """Watermark blocks subtracted from free_global; exhausted sliding pool also marks unfit."""
    r1 = _Req("r1", prompt_len=256 * 50)  # needs 50 global blks
    r2 = _Req("r2", prompt_len=256 * 20)  # needs 20 global blks
    # free_global=55, watermark=10 -> effective free_global=45 -> r1 (50) unfit, r2 (20) fits!
    s = _make_fit_scheduler(
        [r1, r2],
        hbm_hits={"r1": 0, "r2": 0},
        host_hits={"r1": 10_000, "r2": 0},
        free_global=55,
        watermark=10,
        fit_first=True,
    )
    s._order_hit_first()
    assert [r.request_id for r in s.waiting] == ["r2", "r1"]

    # Now sliding pool has only 100 free blocks: r1 needs min(12800,4096)/16 = 256 sliding blks -> unfit,
    # r_tiny needs 1280/16 = 80 sliding blks -> fits!
    r_tiny = _Req("tiny", prompt_len=1280)
    s2 = _make_fit_scheduler(
        [r1, r_tiny],
        hbm_hits={"r1": 0, "tiny": 0},
        host_hits={"r1": 10_000, "tiny": 0},
        free_global=1000,
        free_sliding=100,
        watermark=0,
        fit_first=True,
    )
    s2._order_hit_first()
    assert [r.request_id for r in s2.waiting] == ["tiny", "r1"]


def test_1b_fit_first_never_starves_past_2x_waiting_order_age_s():
    """Fix #6: A long prompt waiting >= 2 * waiting_order_age_s MUST stay at tier 0 (first),
    NEVER demoted by fit_first (even though waiting_skip_s=600 > 2*age=240)."""
    big = _Req("big", prompt_len=400_000)
    small = _Req("small", prompt_len=10_000)
    s = _make_fit_scheduler(
        [big, small],
        hbm_hits={"big": 0, "small": 0},
        host_hits={"big": 380_000, "small": 5_000},
        free_global=100,
        watermark=10,
        fit_first=True,
        age_s=120.0,
        skip_s=600.0,
        now=1250.0,
        waiting_seen={"big": 1000.0, "small": 1245.0},  # big waited 250s >= 2*120s!
    )
    s._order_hit_first()
    assert [r.request_id for r in s.waiting] == ["big", "small"]
    assert "big" not in s._fit_deferred


def test_1b_protect_hit_paths_includes_fit_deferred_long_prompts(monkeypatch):
    """Fix #6: Fit-demoted long prompts MUST be protected in _protect_hit_paths() so smaller
    passing requests do not evict their cached HBM/host prefix."""
    import vllm_neuron.vllm.core.scheduler as sched_mod

    big = _Req("big", prompt_len=400_000)
    small = _Req("small", prompt_len=10_000)
    s = _make_fit_scheduler(
        [big, small],
        hbm_hits={"big": 200_000, "small": 5_000},
        host_hits={"big": 180_000, "small": 0},
        free_global=100,
        watermark=10,
        fit_first=True,
    )
    s._order_hit_first()
    assert [r.request_id for r in s.waiting] == ["small", "big"]
    assert s._fit_deferred == {"big"}

    protected_hits = []
    monkeypatch.setattr(
        sched_mod,
        "move_hit_blocks_to_mru",
        lambda pool, hits, **kw: protected_hits.extend(hits) or len(hits),
    )
    s._protect_hit_paths()
    assert ["blk_small"] in protected_hits
    assert ["blk_big"] in protected_hits


# ===========================================================================
# 4. PRIORITIZE_COMPLETED_KV_HOLDING + R4 Full-Capacity Livelock Harmony
# ===========================================================================


def _make_kv_holding_sched(
    running,
    waiting,
    kv_holding,
    finished_recving,
    *,
    max_reqs: int = 24,
    max_prefills: int = 1,
    prioritize: bool = True,
):
    s = _make_stub_scheduler(prioritize_completed_kv_holding=prioritize)
    s.running = list(running)
    s.waiting = _FakeFCFSRequestQueue(waiting)
    s.holdback_queue = deque()
    s.kv_holding_waiting = _FakeFCFSRequestQueue(kv_holding)
    s.deferred_waiting = set()
    s.finished_recving_kv_req_ids = set(finished_recving)
    s._pending_kv_send = set()
    s._refused_prefill_need = None
    s._refused_prefill_id = None
    s._kv_exhaustion_warned = False
    s._preempted_reqs = set()
    s.kv_cache_overcommit = True
    s.enable_chunked_prefill = True
    s.max_model_len = 524288
    s.max_num_seqs = max_reqs
    s.max_num_batched_tokens = 2048
    s.max_num_scheduled_tokens = 2048
    s.lora_enabled = False
    s.vllm_config = SimpleNamespace(speculative_config=None)
    s.structured_output_manager = SimpleNamespace(should_advance=lambda r: False)
    s.requests = {r.request_id: r for r in list(running) + list(waiting) + list(kv_holding)}
    s._pause_state = PauseState.UNPAUSED
    s.max_num_running_reqs = max_reqs
    s.max_num_active_reqs = max_reqs
    s.max_prefills_per_batch = max_prefills
    s._max_kv_concurrent = max_reqs
    s._state = SchedulerState.ACTIVE_DECODE
    s._skip_decode_holdback = False
    s._is_decode_bench_connector = False
    s._pure_producer = False
    s._pack = max_prefills
    s._pass_only = None
    s._pass_debt = 0
    s._passing = False
    s.prefill_pass_tokens = 0
    s.prefill_passes = 0
    s.num_spec_tokens = 0
    s.max_jump_forward_tokens = 0
    s.log_stats = False
    s.total_padding_tokens = 0
    s.total_scheduled_tokens = 0
    s.num_seqs_buckets = [8, max_reqs]
    s.model_name = "ergo"
    s.kv_cache_manager = SimpleNamespace(
        enable_caching=False,
        coordinator=SimpleNamespace(sliding_pool=None),
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: 1000, num_gpu_blocks=2000),
    )
    s._tracked_kv_cache_manager = s.kv_cache_manager
    s._reload_control_file = lambda: None
    s._refresh_waiting_prefixes = lambda: None
    s._track_waiting = lambda: None
    s._update_ttft_guard = lambda: None
    s._order_waiting = lambda: None
    s._protect_hit_paths = lambda: None
    s._set_long_prefill_aside = lambda: None
    s._note_pass = lambda aside, sched: None
    s._log_split_pool_free = lambda: None
    s._record_resumed_prefill_ends = lambda out: None
    s._note_prefill_refusal = lambda hb, out: None
    s._note_step_scheduled = lambda out: None
    s._is_prefill_request = lambda r: r.num_computed_tokens < r.num_prompt_tokens
    s._is_structured_output_grammar_waiter = lambda r: False
    s._is_structured_output_ready = lambda r: False
    s._kv_in_use_for_admission = lambda: len(s.running) + len(s.kv_holding_waiting)
    s._has_kv_headroom_for_admission = lambda: len(s.running) + len(s.kv_holding_waiting) < s.max_num_active_reqs
    s._should_interleave_decode = lambda: False
    return s


def test_1b_prioritize_kv_holding_preserves_fcfs_queue_type_inplace():
    """Fix #3 regression: rotating completed kv_holding_waiting ahead of still-loading waiters
    MUST mutate in-place so vLLM's FCFSRequestQueue subclass is NEVER destroyed."""
    decodes = [_Req(f"d{i}", prompt_len=100, computed=150, status=RequestStatus.RUNNING) for i in range(4)]
    loading = _Req("kv_loading", prompt_len=500, computed=0, status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    ready = _Req("kv_ready", prompt_len=500, computed=0, status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    s = _make_kv_holding_sched(decodes, [], [loading, ready], finished_recving={"kv_ready"})
    orig_queue = s.kv_holding_waiting

    seen_order = []

    def _fake_base(throttle_prefills=False):
        assert isinstance(s.kv_holding_waiting, _FakeFCFSRequestQueue)
        assert s.kv_holding_waiting is orig_queue
        seen_order.extend(r.request_id for r in s.kv_holding_waiting)
        r = s.kv_holding_waiting.pop_request()
        r.status = RequestStatus.RUNNING
        s.running.append(r)
        return _tok_out({r.request_id: 500})

    s._call_base_schedule = _fake_base
    out = s._schedule()
    assert seen_order == ["kv_ready", "kv_loading"]
    assert isinstance(s.kv_holding_waiting, _FakeFCFSRequestQueue)
    assert out.total_num_scheduled_tokens == 500


@pytest.mark.parametrize("n_decodes,n_kv_ready,n_kv_loading", [
    (23, 1, 0),  # 23 + 1 = 24 exact full capacity
    (22, 1, 1),  # 22 + 2 = 24 mixed ready + loading at full capacity
    (22, 2, 0),  # 22 + 2 = 24 two ready at full capacity
    (10, 1, 2),  # partial capacity with waiting[0] present
])
def test_1b_prioritize_kv_holding_full_capacity_promotes_without_over_admitting(
    n_decodes, n_kv_ready, n_kv_loading
):
    """R4 + 1B harmony: pass-1 promotes ready kv_holding_waiting directly at full capacity
    while hiding self.waiting so waiting[0] neither HOL-blocks nor over-admits > 24."""
    decodes = [
        _Req(f"d{i}", prompt_len=100, computed=150, status=RequestStatus.RUNNING)
        for i in range(n_decodes)
    ]
    waiters = [_Req("w0", prompt_len=400_000), _Req("w1", prompt_len=1000)]
    kv_q = [
        _Req(f"load_{i}", prompt_len=500, status=RequestStatus.WAITING_FOR_REMOTE_KVS)
        for i in range(n_kv_loading)
    ] + [
        _Req(f"done_{i}", prompt_len=500, status=RequestStatus.WAITING_FOR_REMOTE_KVS)
        for i in range(n_kv_ready)
    ]
    finished = {f"done_{i}" for i in range(n_kv_ready)}
    s = _make_kv_holding_sched(decodes, waiters, kv_q, finished, max_reqs=24, max_prefills=1, prioritize=True)

    calls = [0]

    def _fake_base(throttle_prefills=False):
        calls[0] += 1
        assert len(s.waiting) == 0  # hidden on pass 1!
        assert len(s.running) + len(s.kv_holding_waiting) < s.max_num_active_reqs
        r = s.kv_holding_waiting.pop_request()
        assert r.request_id in finished
        r.status = RequestStatus.RUNNING
        s.running.append(r)
        return _tok_out({r.request_id: 500})

    s._call_base_schedule = _fake_base
    out = s._schedule()

    assert calls[0] == 1  # promoted on pass 1 (no wasted empty retry!)
    assert out.total_num_scheduled_tokens == 500
    assert len(s.running) + len(s.kv_holding_waiting) <= 24
    assert [r.request_id for r in s.waiting] == ["w0", "w1"]  # restored cleanly!


def test_1b_prioritize_kv_holding_never_widens_in_branch_3_1_ongoing_prefill():
    """Fix #4 regression: when an ongoing prefill is already in self.running (Branch 3.1),
    pass-1 MUST NOT widen max_num_active_reqs or hide waiting to pull in a second prefill."""
    ongoing_prefill = _Req("p_active", prompt_len=4000, computed=2048, status=RequestStatus.RUNNING)
    decodes = [_Req("d0", prompt_len=100, computed=150, status=RequestStatus.RUNNING)]
    kv_ready = _Req("kv_ready", prompt_len=500, status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    s = _make_kv_holding_sched(
        [ongoing_prefill] + decodes,
        [_Req("w0", prompt_len=500)],
        [kv_ready],
        finished_recving={"kv_ready"},
        max_reqs=24,
        max_prefills=1,
        prioritize=True,
    )

    seen_caps = []

    def _fake_base(throttle_prefills=False):
        seen_caps.append((s.max_num_running_reqs, s.max_num_active_reqs, len(s.running)))
        return _tok_out({"p_active": 1952})

    s._call_base_schedule = _fake_base
    out = s._schedule()
    assert seen_caps == [(1, 1, 1)]  # Branch 3.1 kept cap=1, did NOT widen!
    assert out.num_scheduled_tokens == {"p_active": 1952}


def test_1b_prioritize_kv_holding_exception_restores_waiting_and_caps():
    """Exception inside _call_base_schedule must still restore hidden self.waiting and caps."""
    # With 10 decodes (< 24), w0 stays in self.waiting after Step 2, is hidden by pass1_hide_waiting
    # during Step 4, and MUST be restored into self.waiting by the finally block on exception!
    decodes = [_Req(f"d{i}", prompt_len=100, computed=150, status=RequestStatus.RUNNING) for i in range(10)]
    waiters = [_Req("w0", prompt_len=500)]
    kv_done = _Req("kv_done", prompt_len=500, status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    s = _make_kv_holding_sched(decodes, waiters, [kv_done], {"kv_done"}, max_reqs=24, prioritize=True)

    def _boom(throttle_prefills=False):
        assert len(s.waiting) == 0
        raise RuntimeError("injected")

    s._call_base_schedule = _boom
    with pytest.raises(RuntimeError, match="injected"):
        s._schedule()
    assert [r.request_id for r in s.waiting] == ["w0"]
    assert s.max_num_running_reqs == 24
    assert s.max_num_active_reqs == 24


def _run_real_vllm_admission_loop(s, finished: set[str]):
    """Faithfully mirrors vLLM 0.32 Scheduler.schedule(): promotes ALL ready
    kv_holding_waiting and waiting requests while len(running) + len(kv_holding_waiting)
    < max_num_active_reqs, then enforces `assert len(s.running) <= s.max_num_running_reqs`."""
    scheduled: dict[str, int] = {}
    # 1. Promote ready kv_holding_waiting entries (matches vLLM while-loop invariant:
    #    moving kv_holding -> running keeps len(running) + len(kv_holding) constant!).
    remaining_kv = []
    while s.kv_holding_waiting and len(s.running) + len(s.kv_holding_waiting) < s.max_num_active_reqs:
        req = s.kv_holding_waiting.pop_request()
        if req.request_id in finished:
            req.status = RequestStatus.RUNNING
            s.running.append(req)
            scheduled[req.request_id] = 500
        else:
            remaining_kv.append(req)
    if remaining_kv:
        rest = list(s.kv_holding_waiting)
        s.kv_holding_waiting.clear()
        s.kv_holding_waiting.extend(remaining_kv)
        s.kv_holding_waiting.extend(rest)
    # 2. Admit waiting entries while active slots remain.
    while s.waiting and len(s.running) + len(s.kv_holding_waiting) < s.max_num_active_reqs:
        req = s.waiting.pop_request()
        req.status = RequestStatus.RUNNING
        s.running.append(req)
        scheduled[req.request_id] = 500
    # 3. Exact vLLM v1/core/sched/scheduler.py:1409 invariant!
    assert len(s.running) <= s.max_num_running_reqs, (
        f"vLLM line 1409 violation: len(running)={len(s.running)} > "
        f"max_num_running_reqs={s.max_num_running_reqs}"
    )
    if not scheduled:
        return _empty_out()
    return _tok_out(scheduled)


@pytest.mark.parametrize("prioritize", [True, False])
@pytest.mark.parametrize("n_decodes,n_kv_ready,n_kv_loading", [
    (22, 2, 0),  # exact full capacity, 2 ready
    (10, 3, 2),  # partial capacity (widened_active < max_active_room!), 3 ready + 2 loading + waiting
    (20, 4, 0),  # 4 ready at full capacity
])
def test_multi_ready_kv_holding_never_violates_vllm_max_num_running_reqs_assert(
    prioritize, n_decodes, n_kv_ready, n_kv_loading
):
    """Prod crash regression (vllm/v1/core/sched/scheduler.py:1409):
    When >= 2 kv_holding_waiting requests finish KV offload in the same step,
    both Pass 1 (prioritize=True) and Stage 1 livelock retry (prioritize=False)
    must cap visible ready kv_holding_waiting to promo_slots and hide waiting so
    vLLM's base loop promotes at most promo_slots and never trips
    `assert len(self.running) <= self.max_num_running_reqs`."""
    decodes = [
        _Req(f"d{i}", prompt_len=100, computed=150, status=RequestStatus.RUNNING)
        for i in range(n_decodes)
    ]
    waiters = [_Req("w0", prompt_len=500), _Req("w1", prompt_len=500)]
    kv_q = [
        _Req(f"load_{i}", prompt_len=500, status=RequestStatus.WAITING_FOR_REMOTE_KVS)
        for i in range(n_kv_loading)
    ] + [
        _Req(f"done_{i}", prompt_len=500, status=RequestStatus.WAITING_FOR_REMOTE_KVS)
        for i in range(n_kv_ready)
    ]
    finished = {f"done_{i}" for i in range(n_kv_ready)}
    s = _make_kv_holding_sched(
        decodes, waiters, kv_q, finished, max_reqs=24, max_prefills=1, prioritize=prioritize
    )
    orig_queue = s.kv_holding_waiting

    s._call_base_schedule = lambda throttle_prefills=False: _run_real_vllm_admission_loop(
        s, finished
    )
    out = s._schedule()

    assert out.num_scheduled_tokens == {"done_0": 500}
    assert s.kv_holding_waiting is orig_queue
    assert isinstance(s.kv_holding_waiting, _FakeFCFSRequestQueue)
    expected_remaining = [f"done_{i}" for i in range(1, n_kv_ready)] + [
        f"load_{i}" for i in range(n_kv_loading)
    ]
    assert [r.request_id for r in s.kv_holding_waiting] == expected_remaining
    assert [r.request_id for r in s.waiting] == ["w0", "w1"]
    assert len(s.running) == n_decodes + 1
    assert s.max_num_running_reqs == 24
    assert s.max_num_active_reqs == 24


def test_multi_ready_kv_holding_exception_restores_all_hidden_entries_in_order():
    """Exception during base schedule must restore hidden excess ready kv_holding_waiting
    entries in exact FCFS order while preserving FCFSRequestQueue identity."""
    decodes = [_Req(f"d{i}", prompt_len=100, computed=150, status=RequestStatus.RUNNING) for i in range(10)]
    kv_q = [
        _Req("load_0", prompt_len=500, status=RequestStatus.WAITING_FOR_REMOTE_KVS),
        _Req("done_0", prompt_len=500, status=RequestStatus.WAITING_FOR_REMOTE_KVS),
        _Req("done_1", prompt_len=500, status=RequestStatus.WAITING_FOR_REMOTE_KVS),
        _Req("done_2", prompt_len=500, status=RequestStatus.WAITING_FOR_REMOTE_KVS),
    ]
    s = _make_kv_holding_sched(
        decodes, [_Req("w0", prompt_len=500)], kv_q, {"done_0", "done_1", "done_2"},
        max_reqs=24, max_prefills=1, prioritize=True,
    )
    orig_queue = s.kv_holding_waiting

    def _boom(throttle_prefills=False):
        assert [r.request_id for r in s.kv_holding_waiting] == ["done_0", "load_0"]
        raise RuntimeError("injected")

    s._call_base_schedule = _boom
    with pytest.raises(RuntimeError, match="injected"):
        s._schedule()
    assert s.kv_holding_waiting is orig_queue
    assert [r.request_id for r in s.kv_holding_waiting] == ["done_0", "done_1", "done_2", "load_0"]
    assert [r.request_id for r in s.waiting] == ["w0"]
    assert s.max_num_running_reqs == 24
    assert s.max_num_active_reqs == 24
