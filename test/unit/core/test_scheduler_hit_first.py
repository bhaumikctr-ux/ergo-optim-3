# SPDX-License-Identifier: Apache-2.0
"""CPU tests for ``waiting_order=hit_first`` (and ``waiting_skip_s``).

hit_first starts the waiting request with the deepest cached prefix (HBM plus host
tier) first, in arrival order among equals. Requests that waited ``waiting_order_age_s``
go first and keep the hit order among themselves. A request the KV cache refused may be
passed by others for ``waiting_skip_s`` seconds, then nothing passes it. The cached
blocks of the request that starts next are kept out of LRU eviction. A request's prefix
lookup is kept until the cache contents change, and then for 5 s at most.

Every test runs the real ``NeuronScheduler`` and its KV cache manager. Needs vLLM 0.32
(CPU is enough); no Neuron device or compiler.
"""

import pytest

pytest.importorskip("vllm")

from test_scheduler_prefill_decode_interleave import ControlFile, step
from test_scheduler_ttft_guard import (
    HostTier,
    cached_hit_tokens,
    finish,
    free_ids,
    make_request,
    make_scheduler,
    model_dir,  # noqa: F401  (fixture)
    tokens,
)

from vllm_neuron.vllm.core.scheduler import HIT_LOOKUP_KEEP_S, HIT_PROTECT_EVERY_S

A_TOKENS = tokens(1, 320)
B_TOKENS = tokens(2, 160)


def ids(s):
    return [r.request_id for r in s.waiting]


def cached_queue(s):
    """A (320 tokens) and B (160) are cached. Waiting, in arrival order: C (cold, 400
    tokens), B2 (B + 64 tokens: hit 160), D (cold, 100), A2 (A + 32: hit 320)."""
    finish(s, make_request("A", A_TOKENS, 1))
    finish(s, make_request("B", B_TOKENS, 1))
    s.add_request(make_request("C", tokens(3, 400), 1))
    s.add_request(make_request("B2", B_TOKENS + [5] * 64, 1))
    s.add_request(make_request("D", tokens(4, 100), 1))
    s.add_request(make_request("A2", A_TOKENS + [5] * 32, 1))


def store(s, rid, seed, n):
    """Cache n tokens in the HBM prefix cache: a request that is allocated and freed."""
    z = make_request(rid, tokens(seed, n), 1)
    manager = s.kv_cache_manager
    assert manager.allocate_slots(z, n) is not None
    manager.free(z)


# ---------------------------------------------------------------- options


def test_default_is_off(model_dir):
    s = make_scheduler(model_dir)
    assert s.waiting_order == "fcfs"
    assert s.waiting_skip_s == 600
    cached_queue(s)
    s._order_waiting()
    s._protect_hit_paths()
    assert ids(s) == ["C", "B2", "D", "A2"]
    assert s.hit_first_lookups == 0 and s.hit_first_blocks_protected == 0


def test_options_validated_and_from_environment(model_dir, monkeypatch):
    s = make_scheduler(model_dir, waiting_order=" Hit_First ", waiting_skip_s=30)
    assert (s.waiting_order, s.waiting_skip_s) == ("hit_first", 30)
    with pytest.raises(ValueError):
        make_scheduler(model_dir, waiting_order="hit_firs")
    with pytest.raises(ValueError):
        make_scheduler(model_dir, waiting_order="hit_first", waiting_skip_s=-1)
    monkeypatch.setenv("VLLM_NEURON_WAITING_SKIP_S", "5")
    assert make_scheduler(model_dir, waiting_skip_s=30).waiting_skip_s == 5


def test_control_file_sets_hit_first_live(model_dir, tmp_path, monkeypatch):
    ctl = ControlFile(tmp_path / "control")
    monkeypatch.setenv("VLLM_NEURON_SCHEDULER_CONTROL_FILE", str(ctl.path))
    s = make_scheduler(model_dir)
    ctl.write("waiting_order=hit_first\nwaiting_skip_s=120\nwaiting_order_age_s=900\n")
    s.test_clock[0] = 10.0
    s._reload_control_file()
    assert (s.waiting_order, s.waiting_skip_s, s.waiting_order_age_s) == (
        "hit_first",
        120,
        900,
    )
    cached_queue(s)
    s._order_waiting()
    assert ids(s) == ["A2", "B2", "C", "D"]
    ctl.write("")
    s.test_clock[0] = 20.0
    s._reload_control_file()
    assert (s.waiting_order, s.waiting_skip_s) == ("fcfs", 600)


# ---------------------------------------------------------------- order


def test_deepest_hit_first_arrival_order_among_equals(model_dir):
    s = make_scheduler(model_dir, waiting_order="hit_first")
    cached_queue(s)
    s._order_waiting()
    # A2 hits 320, B2 160; C and D are cold and keep their arrival order.
    assert ids(s) == ["A2", "B2", "C", "D"]
    # The arrival order is the request's own, not its place in the queue.
    s.waiting.reverse()
    s._order_waiting()
    assert ids(s) == ["A2", "B2", "C", "D"]


def test_host_hits_count_with_hbm_hits(model_dir):
    s = make_scheduler(model_dir, waiting_order="hit_first")
    cached_queue(s)
    s.add_request(make_request("E", tokens(5, 600), 1))
    # E has 480 tokens on the host tier: deeper than A2's 320 in HBM. A2's HBM hit
    # of 320 is not added to a host hit past it.
    s.connector = HostTier({"E": 480, "D": 48})
    s._order_waiting()
    assert ids(s) == ["E", "A2", "B2", "D", "C"]


def test_no_reorder_while_a_prefill_runs_and_grammar_or_started_stay(model_dir):
    s = make_scheduler(model_dir, waiting_order="hit_first")
    cached_queue(s)
    s.running.append(s.waiting.popleft())  # a prefill in progress: C
    s.running[0].num_computed_tokens = 16
    s._order_waiting()
    assert ids(s) == ["B2", "D", "A2"]
    s.running.clear()
    s.waiting[0].num_computed_tokens = 16  # B2 has started: it keeps the front
    s._order_waiting()
    assert ids(s) == ["B2", "A2", "D"]


# ---------------------------------------------------------------- age cap


def test_aged_requests_go_first_in_hit_order(model_dir):
    s = make_scheduler(model_dir, waiting_order="hit_first", waiting_order_age_s=100)
    finish(s, make_request("A", A_TOKENS, 1))
    finish(s, make_request("B", B_TOKENS, 1))
    s.add_request(make_request("C", tokens(3, 400), 1))  # cold
    s.add_request(make_request("B2", B_TOKENS + [5] * 64, 1))
    s._track_waiting()  # first seen at clock 0
    s.test_clock[0] = 150.0
    s.add_request(make_request("A2", A_TOKENS + [5] * 32, 1))
    s.add_request(make_request("D", tokens(4, 100), 1))
    s._track_waiting()
    s._order_waiting()
    # C and B2 have waited 150 s: they go first, B2 (a hit) before C (cold), although
    # A2 hits deeper. Then the rest by hit.
    assert ids(s) == ["B2", "C", "A2", "D"]
    # Without the age cap the cold C is last but one.
    s.waiting_order_age_s = 0
    s._order_waiting()
    assert ids(s) == ["A2", "B2", "C", "D"]


def test_cold_request_is_not_starved_by_later_hits(model_dir):
    s = make_scheduler(model_dir, waiting_order="hit_first", waiting_order_age_s=100)
    finish(s, make_request("A", A_TOKENS, 1))
    s.add_request(make_request("C", tokens(3, 400), 1))
    s._track_waiting()
    # A hit arrives every 60 s and none is started. C (cold) is behind the hits
    # until it has waited 100 s; then it is first (alone aged); at 180 s the aged
    # hit H0 goes ahead of it (hit order among the aged); at 240 s C has waited
    # twice the age cap and is first for good.
    first = {}
    for i in range(4):
        s.test_clock[0] += 60.0
        s.add_request(make_request(f"H{i}", A_TOKENS + [i + 1] * 32, 1))
        s._track_waiting()
        s._order_waiting()
        first[s.test_clock[0]] = ids(s)[:2]
    assert first == {
        60.0: ["H0", "C"],
        120.0: ["C", "H0"],
        180.0: ["H0", "C"],
        240.0: ["C", "H0"],
    }


# ---------------------------------------------------------------- the 600 s rule


def blocked_scene(model_dir, **options):
    """One running decode holds 53 of the 63 blocks. R (cold, 700 tokens) arrives
    first and needs 16 blocks for its first chunk; S (cold, 100 tokens) needs 7."""
    s = make_scheduler(
        model_dir, num_blocks=64, waiting_order="hit_first", **options
    )
    s.add_request(make_request("G", tokens(7, 840), 100))
    for _ in range(8):
        step(s)
    assert [r.request_id for r in s.running] == ["G"]
    assert s.kv_cache_manager.block_pool.get_num_free_blocks() == 10
    s.add_request(make_request("R", tokens(8, 700), 1))
    s.add_request(make_request("S", tokens(9, 100), 1))
    return s


def started_order(s, steps, until=None):
    started = []

    def record(out):
        started.extend(nr.req_id for nr in out.scheduled_new_reqs)

    for _ in range(steps):
        step(s, record)
        if until is not None and until in started:
            break
    return started


def test_smaller_request_passes_a_refused_one_for_600_s_only(model_dir):
    s = blocked_scene(model_dir)
    started = started_order(s, 6, until="S")
    # R was refused first (no room for its chunk); S went ahead of it.
    assert started == ["S"], started
    assert "R" in s._skip_needs
    assert any(r.request_id == "R" for r in s.waiting)
    # 600 s later nothing passes R: T waits behind it while G holds the blocks.
    s.test_clock[0] = 700.0
    s.add_request(make_request("T", tokens(10, 100), 1))
    started = started_order(s, 40)
    assert started == [], started
    # G finishes, R starts, and only then T.
    started = started_order(s, 400, until="T")
    assert started.index("R") < started.index("T"), started


def test_no_passing_at_all_with_skip_zero(model_dir):
    s = blocked_scene(model_dir, waiting_skip_s=0)
    started = started_order(s, 40)
    assert started == [], started
    started = started_order(s, 400, until="S")
    assert started.index("R") < started.index("S"), started


def test_refusals_do_not_loop_when_nobody_fits(model_dir):
    # R and R2 both need 16 blocks, 10 are free: after one refusal each, the
    # prefill waits for the running request to free blocks (no endless tries).
    s = make_scheduler(model_dir, num_blocks=64, waiting_order="hit_first")
    s.add_request(make_request("G", tokens(7, 840), 100))
    for _ in range(8):
        step(s)
    s.add_request(make_request("R", tokens(8, 700), 1))
    s.add_request(make_request("R2", tokens(11, 700), 1))
    tries = []
    for _ in range(6):
        tries.append(s._failed_kv_allocation)
        step(s)
    refused = {rid for rid in s._skip_needs}
    assert refused == {"R", "R2"}
    assert s._prefill_waits_for_kv_blocks()
    out = s.schedule()
    assert not out.scheduled_new_reqs  # the decode step runs, no prefill is tried
    assert [r for r in out.num_scheduled_tokens] == ["G"]


# ---------------------------------------------------------------- protection


def planted_eviction(s):
    """Another request takes 38 blocks: 15 cached blocks of the free queue are evicted."""
    z = make_request("Z", tokens(6, 600), 1)
    assert s.kv_cache_manager.allocate_slots(z, 600) is not None
    s.kv_cache_manager.free(z)


def protection_scene(model_dir):
    # 64 blocks, one is the null block. A and B hold 20 cached blocks each, 23 were
    # never used. A is older than B, so LRU takes A's blocks first.
    s = make_scheduler(model_dir, num_blocks=64, waiting_order="hit_first")
    finish(s, make_request("A", A_TOKENS, 1))
    finish(s, make_request("B", tokens(2, 320), 1))
    a2 = make_request("A2", A_TOKENS + [5] * 32, 1)
    s.add_request(make_request("C", tokens(3, 100), 1))
    s.add_request(a2)
    return s, a2


def test_hit_path_of_the_next_request_survives_an_eviction(model_dir):
    s, a2 = protection_scene(model_dir)
    s._order_waiting()
    assert ids(s)[0] == "A2"
    s._protect_hit_paths()
    planted_eviction(s)
    # The eviction did take cached blocks (B's), but not the hit path of A2.
    b2 = make_request("B2", tokens(2, 320) + [5] * 32, 1)
    assert cached_hit_tokens(s, b2) < 320
    assert cached_hit_tokens(s, a2) == 320
    assert s.hit_first_blocks_protected == 20


def test_without_protection_the_planted_eviction_takes_the_prefix(model_dir):
    # The same scene with no protection pass: the eviction takes part of A's blocks.
    s, a2 = protection_scene(model_dir)
    s._order_waiting()
    planted_eviction(s)
    assert cached_hit_tokens(s, a2) < 320


def test_protection_holds_nothing_and_is_skipped_when_nothing_changed(model_dir):
    s, a2 = protection_scene(model_dir)
    s._order_waiting()
    before = free_ids(s)
    s._protect_hit_paths()
    after = free_ids(s)
    assert sorted(after) == sorted(before)  # nothing held, nothing lost
    assert len(after) == len(set(after))
    moved = s.hit_first_blocks_protected
    s._protect_hit_paths()
    assert s.hit_first_blocks_protected == moved
    assert free_ids(s) == after


def test_refused_requests_are_protected_too(model_dir):
    s, a2 = protection_scene(model_dir)
    # C has no cached prefix; A2 is refused earlier and sits behind it in the queue.
    s._skip_needs["A2"] = (999,)
    s.waiting = type(s.waiting)([r for r in s.waiting if r.request_id != "A2"] + [a2])
    s._protect_hit_paths()
    planted_eviction(s)
    assert cached_hit_tokens(s, a2) == 320


def test_protection_calls_the_host_tier(model_dir):
    s, _ = protection_scene(model_dir)
    calls = []

    class Tier(HostTier):
        def touch_host_hit(self, request, hbm_tokens):
            calls.append((request.request_id, hbm_tokens))
            return 0

    s.connector = Tier({})
    s._order_waiting()
    s._protect_hit_paths()
    assert calls == [("A2", 320)]


# ---------------------------------------------------------------- the lookup memo


def memo_scene(model_dir):
    s = make_scheduler(model_dir, num_blocks=64, waiting_order="hit_first")
    finish(s, make_request("A", A_TOKENS, 1))
    s.add_request(make_request("C", tokens(3, 100), 1))
    s.add_request(make_request("A2", A_TOKENS + [5] * 32, 1))
    s.add_request(make_request("A3", A_TOKENS + [6] * 32, 1))
    return s


def lookups_of_next_order(s):
    before = s.hit_first_lookups
    s._order_waiting()
    return s.hit_first_lookups - before


def test_lookup_is_kept_until_the_cache_changes(model_dir):
    s = memo_scene(model_dir)
    assert lookups_of_next_order(s) == 3
    for _ in range(5):
        s.test_clock[0] += 60.0  # no timer: time alone does not renew a lookup
        assert lookups_of_next_order(s) == 0


def test_a_store_invalidates_the_lookup_after_the_keep_time(model_dir):
    s = memo_scene(model_dir)
    lookups_of_next_order(s)
    store(s, "Y", 12, 64)
    assert lookups_of_next_order(s) == 0
    s.test_clock[0] += HIT_LOOKUP_KEEP_S
    assert lookups_of_next_order(s) == 3
    assert lookups_of_next_order(s) == 0


def test_a_cache_that_changes_every_step_costs_one_lookup_per_keep_time(model_dir):
    # A loaded server stores a block on nearly every step. 100 steps of 0.2 s are 20 s:
    # each of the 3 requests is looked up 4 times, not 100 times.
    s = memo_scene(model_dir)
    s._order_waiting()
    before = s.hit_first_lookups
    for i in range(100):
        s.test_clock[0] += 0.2
        store(s, f"Y{i}", 100 + i, 32)
        s._order_waiting()
    assert 3 * 3 <= s.hit_first_lookups - before <= 3 * 4


def test_a_request_that_arrives_is_looked_up_at_once(model_dir):
    s = memo_scene(model_dir)
    s._order_waiting()
    store(s, "Y", 12, 64)
    s.add_request(make_request("A4", A_TOKENS + [7] * 32, 1))
    assert lookups_of_next_order(s) == 1
    assert ids(s) == ["A2", "A3", "A4", "C"]


def test_protection_of_the_same_path_is_limited_in_time(model_dir):
    s, a2 = protection_scene(model_dir)
    s._order_waiting()
    s._protect_hit_paths()
    moved = s.hit_first_blocks_protected
    assert moved == 20
    store(s, "Y", 12, 32)
    s.test_clock[0] += HIT_PROTECT_EVERY_S / 2
    s._protect_hit_paths()
    assert s.hit_first_blocks_protected == moved
    s.test_clock[0] += HIT_PROTECT_EVERY_S / 2
    s._protect_hit_paths()
    assert s.hit_first_blocks_protected == 2 * moved
    # Another request at the front is protected at once.
    store(s, "Y2", 13, 32)
    s.waiting.remove(a2)
    s.add_request(make_request("B2", tokens(2, 320) + [5] * 32, 1))
    s._order_waiting()
    assert ids(s)[0] == "B2"
    s._protect_hit_paths()
    assert s.hit_first_blocks_protected > 2 * moved


def test_an_eviction_invalidates_the_lookup_and_the_order_follows(model_dir):
    s = memo_scene(model_dir)
    s._order_waiting()
    assert ids(s)[:2] == ["A2", "A3"]
    # Evict the last cached block of A's prefix, and nothing is stored.
    a2 = s.requests["A2"]
    path = s.kv_cache_manager.coordinator.find_longest_cache_hit(
        a2.block_hashes, a2.num_tokens - 1
    )[0][0]
    s.kv_cache_manager.block_pool.evict_blocks({path[-1].block_id})
    s.test_clock[0] += HIT_LOOKUP_KEEP_S
    assert lookups_of_next_order(s) == 3
    assert s._hit_memo["A2"][0] == cached_hit_tokens(s, a2) == 304


def test_a_reset_invalidates_the_lookup(model_dir):
    s = memo_scene(model_dir)
    s._order_waiting()
    assert ids(s)[0] == "A2"
    assert s.kv_cache_manager.reset_prefix_cache()
    s.test_clock[0] += HIT_LOOKUP_KEEP_S
    assert lookups_of_next_order(s) == 3
    assert ids(s) == ["C", "A2", "A3"]  # no hit left: arrival order


def test_a_host_change_invalidates_the_lookup(model_dir):
    s = memo_scene(model_dir)

    class Tier(HostTier):
        host_cache_version = 0

    s.connector = Tier({})
    assert lookups_of_next_order(s) == 3
    assert lookups_of_next_order(s) == 0
    s.connector.host_cache_version = 1
    s.test_clock[0] += HIT_LOOKUP_KEEP_S
    assert lookups_of_next_order(s) == 3


def test_the_counter_wraps_this_scheduler_pool_only(model_dir):
    s = memo_scene(model_dir)
    s._order_waiting()
    other = make_scheduler(model_dir, num_blocks=64, waiting_order="hit_first")
    assert s.kv_cache_manager.block_pool._hit_first_version is s._cache_version
    assert not hasattr(other.kv_cache_manager.block_pool, "_hit_first_version")


def test_state_of_an_aborted_waiting_request_is_dropped(model_dir):
    from vllm.v1.request import RequestStatus

    s = blocked_scene(model_dir)
    started_order(s, 6, until="S")
    assert "R" in s._skip_needs and "R" in s._arrival
    s.finish_requests(["R", "S"], RequestStatus.FINISHED_ABORTED)
    for table in (s._skip_needs, s._arrival, s._hit_memo):
        assert "R" not in table and "S" not in table, table


def test_move_hit_blocks_to_mru_split_pool_no_cross_pool_corruption():
    """With two distinct BlockPools (global + sliding), move_hit_blocks_to_mru must:
    1. Refresh each pool on its own free_block_queue when group_pools is passed.
    2. Never splice sliding-pool blocks into global_pool's free_block_queue even if
       group_pools is omitted (defensive ownership guard).
    """
    from vllm.v1.core.block_pool import BlockPool
    from vllm_neuron.vllm.core.hit_first import move_hit_blocks_to_mru

    global_pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    sliding_pool = BlockPool(num_gpu_blocks=12, enable_caching=True, hash_block_size=16)

    def _queue_ids(pool):
        return [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]

    def _queue_objs(pool):
        return list(pool.free_block_queue.get_all_free_blocks())

    g_before = _queue_ids(global_pool)
    s_before = _queue_ids(sliding_pool)
    # Pick cached-style free blocks (ref_cnt == 0, non-null) from both pools.
    g_hits = [global_pool.blocks[2], global_pool.blocks[3]]
    s_hits = [sliding_pool.blocks[1], sliding_pool.blocks[2]]  # note overlapping block_id=2!

    # 1) Calling WITHOUT group_pools must only touch global_pool and leave sliding_pool intact.
    moved_single = move_hit_blocks_to_mru(global_pool, [[s_hits, g_hits]])
    assert moved_single == 2
    assert global_pool.free_block_queue.num_free_blocks == len(g_before)
    assert sliding_pool.free_block_queue.num_free_blocks == len(s_before)
    assert all(b is global_pool.blocks[b.block_id] for b in _queue_objs(global_pool))
    assert all(b is sliding_pool.blocks[b.block_id] for b in _queue_objs(sliding_pool))
    assert _queue_ids(sliding_pool) == s_before
    assert _queue_ids(global_pool)[-2:] == [3, 2]

    # 2) Calling WITH group_pools refreshes BOTH pools cleanly on their own free queues.
    moved_both = move_hit_blocks_to_mru(
        global_pool,
        [[s_hits, g_hits]],
        group_pools=[sliding_pool, global_pool],
    )
    assert moved_both == 4
    assert global_pool.free_block_queue.num_free_blocks == len(g_before)
    assert sliding_pool.free_block_queue.num_free_blocks == len(s_before)
    assert len(_queue_objs(global_pool)) == len(g_before)
    assert len(_queue_objs(sliding_pool)) == len(s_before)
    assert all(b is global_pool.blocks[b.block_id] for b in _queue_objs(global_pool))
    assert all(b is sliding_pool.blocks[b.block_id] for b in _queue_objs(sliding_pool))
    assert _queue_ids(sliding_pool)[-2:] == [2, 1]
    assert _queue_ids(global_pool)[-2:] == [3, 2]
