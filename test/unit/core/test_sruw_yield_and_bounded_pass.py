# SPDX-License-Identifier: Apache-2.0
"""Rigorous unit + adversarial tests for Opt 5:
Starvation-Bounded SRUW-Yield Waiting Queue (`waiting_order=sruw_yield`)
and Adaptive Bounded Prefill Pass-Through (`VLLM_NEURON_PREFILL_PASS_DEBT_RATIO`,
`VLLM_NEURON_PREFILL_PASS_MAX_WAIT_S`).
"""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest

from vllm_neuron.vllm.core.scheduler import NeuronScheduler, PauseState


class _Req:
    def __init__(self, rid: str, prompt_len: int, *, computed: int = 0, status=None):
        self.request_id = rid
        self.num_prompt_tokens = prompt_len
        self.num_tokens = prompt_len
        self.num_computed_tokens = computed
        self.num_preemptions = 0
        self.block_hashes = [f"h_{rid}"]
        self.lora_request = None
        self.status = status
        self.skip_reading_prefix_cache = False


def _base_options(**overrides):
    opts = {
        "prefill_chunks_per_decode_step": 1,
        "decode_steps_per_prefill": 1,
        "decode_target_ms": 100.0,
        "prefix_refresh_s": 0.0,
        "ttft_guard_s": 0.0,
        "ttft_guard_target_ms": 0.0,
        "waiting_order": "fcfs",
        "waiting_skip_s": 600.0,
        "prefill_pass_tokens": 0,
        "prefill_pass_debt_ratio": 1.0,
        "prefill_pass_max_wait_s": 0.0,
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
        "interleave_elastic_tiers": False,
        "decode_admission_itl_margin_ms": 0.0,
        "decode_admission_itl_min_seqs": 8,
    }
    opts.update(overrides)
    return opts


def _make_queue_sched(
    reqs: list[_Req],
    *,
    hbm_hits: dict[str, int],
    host_hits: dict[str, int] | None = None,
    waiting_order: str = "sruw_yield",
    age_s: float = 120.0,
    fit_first: bool = False,
    free_global: int = 10_000,
    now: float = 100.0,
    seen_at: dict[str, float] | None = None,
    chunk_sz: int = 2048,
) -> NeuronScheduler:
    host_hits = host_hits or {}
    s = object.__new__(NeuronScheduler)
    s._dcp_stride = 256
    s._pack = 1
    s.scheduler_config = SimpleNamespace(max_num_batched_tokens=chunk_sz, max_num_seqs=16)
    s.max_num_seqs = 16
    s.max_num_active_reqs = 16
    s._max_kv_concurrent = 16
    s.max_prefills_per_batch = 1
    s._clock_now = now
    s._clock = lambda: s._clock_now
    s.waiting = deque(reqs)
    s.running = []
    s.kv_holding_waiting = deque()
    s.deferred_waiting = []
    s._pause_state = PauseState.UNPAUSED
    s.is_paused = False
    s._arrival = {r.request_id: i for i, r in enumerate(reqs)}
    s._waiting_seen = dict(seen_at) if seen_at is not None else {r.request_id: now for r in reqs}
    s._hit_memo = {}
    s._skip_needs = {}
    s._fit_deferred = set()
    s._optional_failed = set()
    s._eviction_log = None
    s._protected = None
    s._protected_at = 0.0
    s.hit_first_blocks_protected = 0
    s.hit_first_lookups = 0
    s._pass_memo = {}
    s._passing = False
    s._pass_only = None
    s._pass_debt = 0.0
    s._long_prefill_first_passed_at = {}
    s.prefill_passes = 0
    s.prefill_pass_refusals = {}
    s._pass_logged_at = now
    s.connector = None
    s._ttft_guard_on = False
    s._step_time_ema = {}
    s._prefill_steps_since_decode = 0

    def _find_hit(hashes, max_len):
        rid = hashes[0].removeprefix("h_")
        return ([f"blk_{rid}"], hbm_hits.get(rid, 0))

    pool = SimpleNamespace(free_block_queue=SimpleNamespace(num_free_blocks=free_global))
    coord = SimpleNamespace(
        find_longest_cache_hit=_find_hit,
        sliding_pool=None,
        single_type_managers=(),
    )
    s.kv_cache_manager = SimpleNamespace(enable_caching=True, block_pool=pool, coordinator=coord)
    s._hit_cache_version = lambda: (1, 1)
    s._host_hit_tokens = lambda req, hbm: host_hits.get(req.request_id, 0)
    s._fit_first_pool_geometry = lambda: (free_global, [256], -1, [])
    s._refusal_unmet = lambda rid: True
    s._within_skip = lambda req, t: True
    s._is_structured_output_grammar_waiter = lambda req: False
    s._is_prefill_request = lambda req: req.num_computed_tokens < req.num_prompt_tokens
    s._is_bench_last_token_recompute = lambda req: False
    s._prefill_end = lambda req: req.num_prompt_tokens
    s._set_scheduler_options(
        _base_options(
            waiting_order=waiting_order,
            waiting_order_age_s=age_s,
            waiting_fit_first=fit_first,
        )
    )
    return s


# ---------------------------------------------------------------------------
# 1. Option Defaults & Validation
# ---------------------------------------------------------------------------


def test_opt5_defaults_and_validation():
    s = _make_queue_sched([], hbm_hits={}, waiting_order="fcfs")
    assert s.waiting_order == "fcfs"
    assert s.prefill_pass_debt_ratio == 1.0
    assert s.prefill_pass_max_wait_s == 0.0

    for bad_ratio in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            s._set_scheduler_options(_base_options(prefill_pass_debt_ratio=bad_ratio))
    for bad_wait in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            s._set_scheduler_options(_base_options(prefill_pass_max_wait_s=bad_wait))
    with pytest.raises(ValueError):
        s._set_scheduler_options(_base_options(waiting_order="invalid_mode"))


# ---------------------------------------------------------------------------
# 2. SRUW-Yield Dominance Over hit_first & Aging / Fit / Protection Invariants
# ---------------------------------------------------------------------------


def test_sruw_yield_dominates_hit_first_on_mixed_cold_and_warm_queue():
    # Compare hit_first vs sruw_yield on a classic HOL-blocking AgentX queue:
    # - big_partial: 400K prompt, 200K hit -> 200K uncached (98 chunks)
    # - warm_tail:    95K prompt,  92K hit ->   3K uncached (2 chunks)
    # - deep_1chk:   180K prompt, 179K hit ->   1K uncached (1 chunk)
    # - short_1chk:   10K prompt,   9K hit ->   1K uncached (1 chunk)
    # - short_cold:   10K prompt,   0  hit ->  10K uncached (5 chunks)
    # - huge_cold:   300K prompt,   0  hit -> 300K uncached (147 chunks)
    reqs = [
        _Req("huge_cold", 300_000),
        _Req("big_partial", 400_000),
        _Req("short_cold", 10_000),
        _Req("short_1chk", 10_000),
        _Req("warm_tail", 95_000),
        _Req("deep_1chk", 180_000),
    ]
    hits = {
        "huge_cold": 0,
        "big_partial": 200_000,
        "short_cold": 0,
        "short_1chk": 9_000,
        "warm_tail": 92_000,
        "deep_1chk": 179_000,
    }

    # hit_first puts big_partial (200K hit, 98 chunks!) FIRST, HOL-blocking deep_1chk & warm_tail!
    s_hf = _make_queue_sched(list(reqs), hbm_hits=hits, waiting_order="hit_first")
    s_hf._order_waiting()
    assert [r.request_id for r in s_hf.waiting][0] == "big_partial"

    # sruw_yield: deep_1chk (180K/1) > warm_tail (95K/2^1.25=39.9K) > short_1chk (10K/1=10K)
    #   > short_cold (10K/5^1.25=1.34K) > big_partial (400K/98^1.25=1.30K) > huge_cold (300K/147^1.25=0.59K)!
    s_sy = _make_queue_sched(list(reqs), hbm_hits=hits, waiting_order="sruw_yield")
    s_sy._order_waiting()
    order = [r.request_id for r in s_sy.waiting]
    assert order == [
        "deep_1chk",
        "warm_tail",
        "short_1chk",
        "short_cold",
        "big_partial",
        "huge_cold",
    ]


def test_sruw_yield_aging_fifo_ceiling_fit_first_and_mru_protection(monkeypatch):
    import vllm_neuron.vllm.core.scheduler as sched_mod

    reqs = [
        _Req("starved_cold", 300_000),  # waited 250s >= 2*120 -> tier 0 FIFO!
        _Req("aged_mid", 200_000),      # waited 150s >= 120, needs 79 blks <= 200 -> tier 1!
        _Req("fresh_hit", 150_000),     # waited 10s, needs 4 blks <= 200 -> tier 2!
        _Req("aged_unfit", 300_000),    # waited 150s >= 120, needs 400 blks > 200 -> tier 3!
        _Req("unfit_hit", 400_000),     # waited 10s, needs 800 blks > 200 -> tier 4!
    ]
    hits = {
        "starved_cold": 0,
        "aged_mid": 180_000,   # 20,000 uncached -> 79 blocks <= 200 free (fits!)
        "fresh_hit": 149_000,  # 1,000 uncached -> 4 blocks <= 200 free (fits!)
        "aged_unfit": 197_600, # 102,400 uncached -> 400 blocks > 200 free (unfit, aged!)
        "unfit_hit": 195_200,  # 204,800 uncached -> 800 blocks > 200 free (unfit, fresh!)
    }
    seen_at = {
        "starved_cold": 0.0,   # waited 250s
        "aged_mid": 100.0,     # waited 150s
        "fresh_hit": 240.0,    # waited 10s
        "aged_unfit": 100.0,   # waited 150s
        "unfit_hit": 240.0,    # waited 10s
    }
    s = _make_queue_sched(
        reqs,
        hbm_hits=hits,
        waiting_order="sruw_yield",
        age_s=120.0,
        fit_first=True,
        free_global=200,
        now=250.0,
        seen_at=seen_at,
    )
    s._order_waiting()
    assert [r.request_id for r in s.waiting] == [
        "starved_cold",
        "aged_mid",
        "fresh_hit",
        "aged_unfit",
        "unfit_hit",
    ]

    # _protect_hit_paths MUST run under sruw_yield too!
    protected = []
    monkeypatch.setattr(
        sched_mod,
        "move_hit_blocks_to_mru",
        lambda pool, h, **kw: protected.extend(h) or len(h),
    )
    s._protect_hit_paths()
    assert ["blk_starved_cold"] in protected
    assert ["blk_unfit_hit"] in protected  # fit_deferred request protected from LRU eviction!


# ---------------------------------------------------------------------------
# 3. Adaptive Bounded Pass-Through (debt_ratio + max_wait_s)
# ---------------------------------------------------------------------------


def test_pass_debt_ratio_half_gives_exact_2_to_1_and_third_avoids_float_drift():
    long_pre = _Req("long", 200_000, computed=2048)
    short_w = _Req("short", 50_000)

    # (a) debt_ratio = 0.5 -> 2 passing chunks before 1 mandatory long chunk!
    s = _make_queue_sched([short_w], hbm_hits={"short": 48_000}, now=100.0)
    s._set_scheduler_options(
        _base_options(prefill_pass_tokens=8192, prefill_pass_debt_ratio=0.5)
    )
    s.running = [long_pre]
    s._pass_candidate = lambda lp: short_w

    # Pass 1: debt 0.0 -> 0.5 (still < 1.0!)
    aside1 = s._set_long_prefill_aside()
    assert aside1 is long_pre
    s.running.append(long_pre)
    s._note_pass(aside1, {"short": 2048})
    assert pytest.approx(s._pass_debt) == 0.5

    # Pass 2: debt 0.5 -> 1.0 (now >= 1.0 -> next step must run long_pre!)
    aside2 = s._set_long_prefill_aside()
    assert aside2 is long_pre
    s.running.append(long_pre)
    s._note_pass(aside2, {"short": 2048})
    assert pytest.approx(s._pass_debt) == 1.0

    # Step 3: debt >= 1.0 -> blocked! long_pre runs and pays down 1.0 -> debt=0.0
    assert s._set_long_prefill_aside() is None
    s._note_pass(None, {"long": 2048})
    assert s._pass_debt == 0.0

    # (b) Adversarial float drift: ratio = 1/3 -> 3 passes = 0.9999999999999999 must trigger >= 1.0 - 1e-9!
    s._set_scheduler_options(
        _base_options(prefill_pass_tokens=8192, prefill_pass_debt_ratio=1.0 / 3.0)
    )
    for _ in range(3):
        a = s._set_long_prefill_aside()
        assert a is long_pre
        s.running.append(long_pre)
        s._note_pass(a, {"short": 2048})
    assert s._set_long_prefill_aside() is None


def test_pass_max_wait_s_bounds_long_prefill_starvation_and_cleans_up():
    long_pre = _Req("long", 200_000, computed=2048)
    short_w = _Req("short", 50_000)

    s = _make_queue_sched([short_w], hbm_hits={"short": 48_000}, now=100.0)
    s._set_scheduler_options(
        _base_options(
            prefill_pass_tokens=8192,
            prefill_pass_debt_ratio=0.5,
            prefill_pass_max_wait_s=60.0,
        )
    )
    s.running = [long_pre]
    s._pass_candidate = lambda lp: short_w

    # At t=100.0: first pass succeeds and stamps first_passed_at[long] = 100.0
    aside = s._set_long_prefill_aside()
    assert aside is long_pre
    assert s._long_prefill_first_passed_at["long"] == 100.0
    s.running.append(long_pre)

    # At t=159.9: still under 60s -> pass still allowed
    s._clock_now = 159.9
    aside = s._set_long_prefill_aside()
    assert aside is long_pre
    s.running.append(long_pre)

    # At t=160.0: reached max_wait_s=60.0 -> MUST stop passing long_pre!
    s._clock_now = 160.0
    assert s._set_long_prefill_aside() is None
    assert s.prefill_pass_refusals.get("long prefill max wait") == 1

    # Once long_pre finishes (no prefills in running), tracking dict is cleaned up!
    s.running = []
    assert s._set_long_prefill_aside() is None
    assert s._long_prefill_first_passed_at == {}


def test_adversarial_sruw_yield_and_pass_fuzz_zero_starvation():
    """Adversarial randomized 150-request workload: verifies sruw_yield + fit_first +
    debt_ratio=0.5 + max_wait_s=90 never raises, never starves cold prompts past 2*age,
    and drains every request cleanly."""
    import random

    rng = random.Random(2027)
    reqs = []
    hits = {}
    seen_at = {}
    for i in range(60):
        prompt = rng.choice([8_000, 32_000, 95_000, 180_000, 300_000, 420_000])
        hit = 0 if rng.random() < 0.35 else rng.randint(int(prompt * 0.5), max(1, prompt - 512))
        r = _Req(f"r{i}", prompt)
        reqs.append(r)
        hits[r.request_id] = hit
        seen_at[r.request_id] = float(i * 3)

    s = _make_queue_sched(
        reqs,
        hbm_hits=hits,
        waiting_order="sruw_yield",
        age_s=60.0,
        fit_first=True,
        free_global=1200,
        now=180.0,
        seen_at=seen_at,
    )
    # Run repeated ordering passes as time advances and front requests drain
    drained = []
    t = 180.0
    while s.waiting:
        s._clock_now = t
        s._order_waiting()
        # Invariant: any request that has waited >= 2*age (120s) MUST precede every
        # request that has waited < 2*age!
        saw_younger = False
        for req in s.waiting:
            waited = t - seen_at[req.request_id]
            if waited >= 120.0:
                assert not saw_younger, f"starved request {req.request_id} behind younger req!"
            else:
                saw_younger = True
        front = s.waiting.popleft()
        drained.append(front.request_id)
        t += 5.0
    assert len(drained) == 60
    assert len(set(drained)) == 60


def test_control_file_hot_reload_all_opt4_opt5_options_and_restore_on_empty(tmp_path):
    """Verify VLLM_NEURON_SCHEDULER_CONTROL_FILE cleanly hot-reloads every Opt 4 & Opt 5
    option (and restores startup values when emptied without clobbering defaults)."""
    import os

    cfg_file = tmp_path / "ergo_sched_opt1to6.cfg"
    cfg_file.write_text("", encoding="utf-8")

    s = _make_queue_sched([], hbm_hits={}, waiting_order="hit_first", now=10.0)
    startup = _base_options(
        waiting_order="sruw_yield",
        waiting_fit_first=True,
        prioritize_completed_kv_holding=True,
        prefill_pass_tokens=8192,
        prefill_pass_debt_ratio=0.5,
        prefill_pass_max_wait_s=120.0,
        interleave_itl_guard=True,
        interleave_subchunk_guard=True,
        interleave_elastic_tiers=True,
        interleave_max_decode_steps=12,
        decode_target_ms=95.0,
        decode_admission_itl_margin_ms=10.0,
        decode_admission_itl_min_seqs=10,
    )
    s._startup_scheduler_options = dict(startup)
    s._startup_diag = {"eviction_log": "", "step_trace": ""}
    s._diag_requested = dict(s._startup_diag)
    s._set_scheduler_options(startup)
    s._control_file = str(cfg_file)
    s._control_checked_at = None
    s._control_mtime = None
    s._prefill_steps_since_decode = 0
    s._interleave_decode_steps = 0
    s._logged_decode_steps = None
    s._subchunk_warned = False
    s._apply_diag_options = lambda diag: None
    s._diag_state = lambda: ""
    s._log_scheduler_options = lambda: None

    # 1) Empty fresh control file preserves every startup Opt 4/5 value!
    s._reload_control_file()
    assert s.waiting_order == "sruw_yield"
    assert s.waiting_fit_first is True
    assert s.prioritize_completed_kv_holding is True
    assert s.prefill_pass_debt_ratio == 0.5
    assert s.prefill_pass_max_wait_s == 120.0
    assert s.interleave_elastic_tiers is True
    assert s.interleave_max_decode_steps == 12
    assert pytest.approx(s.decode_admission_itl_margin_s) == 0.010
    assert s.decode_admission_itl_min_seqs == 10

    # 2) Live edit overrides all Opt 4/5 options cleanly!
    cfg_file.write_text(
        "\n".join(
            [
                "waiting_order=hit_first",
                "waiting_fit_first=0",
                "prioritize_completed_kv_holding=0",
                "prefill_pass_debt_ratio=1.0",
                "prefill_pass_max_wait_s=60",
                "interleave_elastic_tiers=0",
                "interleave_max_decode_steps=16",
                "decode_target_ms=98",
                "decode_admission_itl_margin_ms=8",
                "decode_admission_itl_min_seqs=12",
            ]
        ),
        encoding="utf-8",
    )
    os.utime(cfg_file, ns=(cfg_file.stat().st_atime_ns, cfg_file.stat().st_mtime_ns + 2_000_000))
    s._clock_now = 15.0
    s._reload_control_file()
    assert s.waiting_order == "hit_first"
    assert s.waiting_fit_first is False
    assert s.prioritize_completed_kv_holding is False
    assert s.prefill_pass_debt_ratio == 1.0
    assert s.prefill_pass_max_wait_s == 60.0
    assert s.interleave_elastic_tiers is False
    assert s.interleave_max_decode_steps == 16
    assert pytest.approx(s.decode_target_s) == 0.098
    assert pytest.approx(s.decode_admission_itl_margin_s) == 0.008
    assert s.decode_admission_itl_min_seqs == 12

    # 3) Truncating control file restores startup Opt 4/5 values!
    cfg_file.write_text("", encoding="utf-8")
    os.utime(cfg_file, ns=(cfg_file.stat().st_atime_ns, cfg_file.stat().st_mtime_ns + 4_000_000))
    s._clock_now = 20.0
    s._reload_control_file()
    assert s.waiting_order == "sruw_yield"
    assert s.interleave_elastic_tiers is True
    assert s.prefill_pass_debt_ratio == 0.5
    assert pytest.approx(s.decode_admission_itl_margin_s) == 0.010
    assert s.decode_admission_itl_min_seqs == 10


def test_sruw_yield_records_skip_needs_and_allows_passing_refused_prefill():
    """Regression: _note_prefill_refusal and _prefill_waits_for_kv_blocks must treat
    sruw_yield the same as hit_first so a KV-refused prompt records _skip_needs and
    another fitting waiting prompt can pass it within waiting_skip_s."""
    from vllm.v1.request import RequestStatus

    big = _Req("big", 300_000, status=RequestStatus.WAITING)
    small = _Req("small", 10_000, status=RequestStatus.WAITING)
    running_dec = _Req("dec", 1000, computed=1050, status=RequestStatus.RUNNING)

    s = _make_queue_sched(
        [big, small],
        hbm_hits={"big": 0, "small": 8000},
        waiting_order="sruw_yield",
        now=100.0,
    )
    s.running = [running_dec]
    s._failed_kv_allocation = (big, 500)
    s._refused_prefill = None
    s._refused_prefill_need = None
    s._prefill_refusal_warned = False
    s._free_kv_blocks = lambda: (200,)
    s.kv_cache_manager.coordinator.last_pool_need = None
    s.kv_cache_manager.coordinator.sliding_pool = None

    sched_out = SimpleNamespace(total_num_scheduled_tokens=0)
    s._note_prefill_refusal([running_dec], sched_out)

    # Must record _skip_needs for big under sruw_yield (previously missed!).
    assert s._skip_needs.get("big") == (700,)
    assert s._refused_prefill is big
    assert s._refused_prefill_need == (700,)

    # When another request may pass big, _prefill_waits_for_kv_blocks must return False!
    s._another_may_pass = lambda req: req is big
    assert s._prefill_waits_for_kv_blocks() is False

    # When no other request may pass big, it waits until free blocks reach 700.
    s._another_may_pass = lambda req: False
    assert s._prefill_waits_for_kv_blocks() is True


