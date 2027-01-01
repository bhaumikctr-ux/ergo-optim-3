# SPDX-License-Identifier: Apache-2.0
"""Helpers of ``waiting_order=hit_first`` (see ``NeuronScheduler._order_waiting``).

``CacheVersion`` counts the changes of the contents of the prefix cache, so a
request's prefix lookup can be kept until something is stored, evicted or reset.
``move_hit_blocks_to_mru`` keeps the cached blocks of chosen requests out of the way
of LRU eviction.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_WRAPPED = "_hit_first_version"


class CacheVersion:
    """Counter that moves whenever a block pool's cached contents change.

    It wraps three methods of each attached block pool instance (not a global
    patch): the one that adds a block hash to the cache, the one that drops the
    hashes of a block, and ``reset_prefix_cache``. ``value`` goes up on each
    change. A pool that is already attached is left alone.
    """

    def __init__(self) -> None:
        self.value = 0

    def attach(self, pool) -> None:
        if pool is None or getattr(pool, _WRAPPED, None) is self:
            return
        insert = pool._insert_block_hash
        remove = pool._remove_cached_block_hashes
        reset = pool.reset_prefix_cache

        def counted_insert(*args, **kwargs):
            self.value += 1
            return insert(*args, **kwargs)

        def counted_remove(*args, **kwargs):
            removed = remove(*args, **kwargs)
            if removed:
                self.value += 1
            return removed

        def counted_reset(*args, **kwargs):
            done = reset(*args, **kwargs)
            self.value += 1
            return done

        pool._insert_block_hash = counted_insert
        pool._remove_cached_block_hashes = counted_remove
        pool.reset_prefix_cache = counted_reset
        setattr(pool, _WRAPPED, self)
        self.value += 1

    def attach_manager(self, manager) -> None:
        """Attach to every block pool the KV cache manager's lookup reads."""
        coordinator = getattr(manager, "coordinator", None)
        pools = [getattr(manager, "block_pool", None)]
        pools.append(getattr(coordinator, "sliding_pool", None))
        for sub in getattr(coordinator, "single_type_managers", ()) or ():
            pools.append(getattr(sub, "block_pool", None))
        seen: set[int] = set()
        for pool in pools:
            if pool is not None and id(pool) not in seen:
                seen.add(id(pool))
                self.attach(pool)


def _block_belongs_to_pool(block, pool) -> bool:
    """True when ``block`` is owned by ``pool`` (never a foreign split-pool block)."""
    blocks = getattr(pool, "blocks", None)
    if blocks is not None:
        bid = getattr(block, "block_id", -1)
        if 0 <= bid < len(blocks):
            return blocks[bid] is block
        return False
    return getattr(block, "pool", None) in (None, pool)


def move_hit_blocks_to_mru(
    pool,
    hit_blocks_by_request: list,
    group_pools=None,
) -> int:
    """Move the free cached blocks of each hit path to the MRU end of their owning free queue.

    ``hit_blocks_by_request``: for each request, its hit blocks as the coordinator
    returns them (one list per group), ordered so that the request evicted last
    comes first. Within a request the first block goes last, as vLLM frees a
    request's blocks. A block shared by several requests is taken off its pool's
    queue once and ends where the first request in the list puts it.

    Under ``VLLM_NEURON_KV_SPLIT_POOL=1`` different KV groups belong to distinct
    ``BlockPool`` instances (global vs sliding). Passing ``group_pools`` (the
    per-group ``BlockPool`` sequence from ``coordinator.single_type_managers``)
    refreshes each pool on its own free queue; ``_block_belongs_to_pool`` also
    guards against cross-pool splicing if a caller omits ``group_pools``.
    Eviction order only: no block is held. Returns the number of blocks moved.
    """
    moved_by_pool: dict[int, tuple[object, dict[int, object]]] = {}
    for blocks_per_group in reversed(hit_blocks_by_request):
        for gid, group in enumerate(blocks_per_group):
            owner = (
                group_pools[gid]
                if (
                    group_pools is not None
                    and gid < len(group_pools)
                    and group_pools[gid] is not None
                )
                else pool
            )
            if owner is None:
                continue
            key = id(owner)
            entry = moved_by_pool.get(key)
            for block in reversed(group):
                if (
                    block.ref_cnt == 0
                    and not block.is_null
                    and _block_belongs_to_pool(block, owner)
                ):
                    if entry is None:
                        entry = (owner, {})
                        moved_by_pool[key] = entry
                    moved = entry[1]
                    moved.pop(block.block_id, None)
                    moved[block.block_id] = block
    total = 0
    for owner, moved in moved_by_pool.values():
        if moved:
            queue = owner.free_block_queue
            for block in moved.values():
                queue.remove(block)
            queue.append_n(list(moved.values()))
            total += len(moved)
    return total
