# SPDX-License-Identifier: Apache-2.0
"""DSpark speculative draft proposer (V1 runner).

DSpark runs as a variant of DFlash (see dflash.py): the same target auxiliary
states, the same position and rejection bookkeeping, greedy acceptance through
the on-device rejection sampler. What differs lives in the drafter
(``vllm_neuron/model/qwen3/dspark_model.py``): a causal ``[anchor, mask...]``
block, the sequential Markov head, and draft KV in a per-request ring. This
proposer owns the ring slots: one per tracked request, assigned on its first
proposal and returned when the request finishes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import struct
from collections import OrderedDict
from typing import Any

import torch

from vllm_neuron import envs
from vllm_neuron.model.qwen3.dspark_model import (
    dspark_ring_window,
    dspark_window_record,
)
from vllm_neuron.vllm.spec_decode import step_timing
from vllm_neuron.vllm.spec_decode.dflash import (
    DFlashProposer,
    dflash_checkpoint_block_size,
)

logger = logging.getLogger(__name__)

# The distributed argmax of the rejection sampler handles at most this many
# verify rows per step (see validate_dflash_config).
MAX_VERIFY_ROWS = 256

# Token-block granularity for deterministic prefix-hash indexing of warm DSpark rings
# (matches Ergo's DCP=8 x block_size=32 virtual block stride).
RING_PREFIX_BLOCK_TOKENS = 256


def compute_prefix_block_hashes(
    token_ids: list[int] | tuple[int, ...],
    max_len: int | None = None,
    block_tokens: int = RING_PREFIX_BLOCK_TOKENS,
) -> list[tuple[int, bytes]]:
    """Deterministic rolling blake2b prefix hashes at multiples of ``block_tokens``.

    Returns ``[(end_pos, digest_16b), ...]`` in ascending order of ``end_pos``. Pure function
    of ``token_ids`` so every TP rank derives identical digests without communication.
    """
    n = len(token_ids) if max_len is None else min(len(token_ids), int(max_len))
    n_blocks = n // block_tokens
    if n_blocks <= 0:
        return []
    out: list[tuple[int, bytes]] = []
    prev = b""
    fmt = f"<{block_tokens}i"
    for b in range(n_blocks):
        start = b * block_tokens
        chunk = token_ids[start : start + block_tokens]
        h = hashlib.blake2b(prev, digest_size=16)
        h.update(struct.pack(fmt, *(int(t) for t in chunk)))
        prev = h.digest()
        out.append(((b + 1) * block_tokens, prev))
    return out


def spec_context_gate(max_position: int, max_context: int) -> bool:
    """Whether a batch whose longest sequence is at ``max_position`` skips speculation
    (VLLM_NEURON_SPEC_MAX_CONTEXT; 0 or less = never).

    Example:
        >>> spec_context_gate(70000, 65536), spec_context_gate(1000, 65536), spec_context_gate(70000, 0)
        (True, False, False)
    """
    if max_context < 0:
        raise ValueError(
            f"VLLM_NEURON_SPEC_MAX_CONTEXT must be 0 (off) or a positive length, got {max_context}"
        )
    return max_context > 0 and max_position >= max_context


def dspark_num_speculative_tokens(
    requested: int | None,
    block_size: int,
    max_num_seqs: int,
    k_table: tuple[tuple[int, int], ...] | None = None,
) -> int:
    """Return the drafts per step: ``requested`` (default ``block_size``), lowered
    so that ``max_num_seqs * (K + 1) <= 256``, and, with a ``k_table``, to the table's K for
    ``max_num_seqs`` (never raised).

    The draft block is causal, so the first ``K`` queries of a block are exact for
    any ``K <= block_size`` and a smaller ``K`` needs no other change.

    Raises:
        ValueError: ``requested`` exceeds ``block_size``, or no ``K >= 1`` fits.

    Example:
        >>> dspark_num_speculative_tokens(None, 8, 32)
        7
        >>> dspark_num_speculative_tokens(None, 8, 28)
        8
        >>> dspark_num_speculative_tokens(3, 8, 32)
        3
        >>> dspark_num_speculative_tokens(None, 8, 24, DEFAULT_K_TABLE)
        3
        >>> dspark_num_speculative_tokens(2, 8, 4, DEFAULT_K_TABLE)
        2
    """
    k = block_size if requested is None else requested
    if k > block_size:
        raise ValueError(
            f"DSpark num_speculative_tokens={k} exceeds the checkpoint block_size "
            f"{block_size}"
        )
    cap = MAX_VERIFY_ROWS // max_num_seqs - 1
    if cap < 1:
        raise ValueError(
            f"DSpark verifies max_num_seqs * (K + 1) tokens per step, at most "
            f"{MAX_VERIFY_ROWS}; max_num_seqs={max_num_seqs} leaves no room for K >= 1"
        )
    k = min(k, cap)
    if k_table:
        k = min(k, k_from_table(k_table, max_num_seqs))
    return k


# Verify steps of at most this many rows (requests x (K + 1)) run the busy-expert decode kernel on one 32-token
# chunk, or two (up to 64 rows); a step of more rows costs more chunks. The small request buckets below keep a step
# with few requests inside this size.
SMALL_VERIFY_ROWS = 64

# Drafts per step by the most requests a server runs at once: up to 8 requests K = 7 (at most 64 verify rows), up
# to 32 requests K = 3 (at most 128 rows, 4 decode-kernel chunks). More requests would pad a K = 7 step to the
# prefill MoE kernel (over 128 rows), so they get K = 1.
DEFAULT_K_TABLE = ((8, 7), (32, 3), (64, 1))


def verify_row_buckets(
    buckets: list[int], k: int, max_num_seqs: int, max_rows: int = SMALL_VERIFY_ROWS
) -> list[int]:
    """Add the request buckets whose verify step has at most ``max_rows`` rows to a ``num_seqs_buckets`` list.

    A verify step runs ``bucket x (K + 1)`` rows, whatever the number of live requests, so a list such as
    ``[24]`` pads one request to 24 x 8 = 192 rows. The added buckets are the powers of two below
    ``max_num_seqs`` with ``bucket x (K + 1) <= max_rows`` (K = 7: 1, 2, 4, 8 = 8, 16, 32, 64 rows); the
    given buckets are kept, so the list stays ascending and ends at ``max_num_seqs``.

    Example:
        >>> verify_row_buckets([24], 7, 24)
        [1, 2, 4, 8, 24]
        >>> verify_row_buckets([1, 2, 4, 8, 16, 32], 7, 32)
        [1, 2, 4, 8, 16, 32]
        >>> verify_row_buckets([32], 3, 32)
        [1, 2, 4, 8, 16, 32]
    """
    out = set(buckets)
    n = 1
    while n < max_num_seqs and n * (k + 1) <= max_rows:
        out.add(n)
        n *= 2
    return sorted(out)


def parse_k_table(text: str) -> tuple[tuple[int, int], ...]:
    """Parse ``"8:7,32:3"`` (the most running requests : drafts per step, ascending) into pairs.

    ``"default"`` is :data:`DEFAULT_K_TABLE`.

    Raises:
        ValueError: A pair is malformed, a number is not positive, or the limits do not ascend.

    Example:
        >>> parse_k_table("8:7, 32:3")
        ((8, 7), (32, 3))
        >>> parse_k_table("default") == DEFAULT_K_TABLE
        True
    """
    text = text.strip()
    if text == "default":
        return DEFAULT_K_TABLE
    pairs = []
    for item in text.split(","):
        left, sep, right = item.strip().partition(":")
        if not sep or not left.strip().isdigit() or not right.strip().isdigit():
            raise ValueError(
                f"VLLM_NEURON_DSPARK_K_TABLE must be 'default' or pairs 'max_running:K' such as '8:7,32:3', got {text!r}"
            )
        limit, k = int(left), int(right)
        if limit < 1 or k < 1:
            raise ValueError(f"VLLM_NEURON_DSPARK_K_TABLE entries must be positive, got {item.strip()!r}")
        if pairs and limit <= pairs[-1][0]:
            raise ValueError(f"VLLM_NEURON_DSPARK_K_TABLE limits must ascend, got {text!r}")
        pairs.append((limit, k))
    return tuple(pairs)


def k_from_table(table: tuple[tuple[int, int], ...], running: int) -> int:
    """Drafts per step for a server that runs up to ``running`` requests: the first entry whose limit holds
    ``running``; past the last limit, the last entry's K.

    Example:
        >>> [k_from_table(DEFAULT_K_TABLE, n) for n in (1, 8, 9, 24, 32, 33, 64, 100)]
        [7, 7, 3, 3, 3, 1, 1, 1]
    """
    for limit, k in table:
        if running <= limit:
            return k
    return table[-1][1]


class DSparkProposer(DFlashProposer):
    """DFlash proposer for a DSpark drafter, with ring-slot bookkeeping."""

    method_name = "dspark"
    # DSparkQwen3ForCausalLM.forward immediately discards attn_metadata (draft KV lives in the ring).
    uses_attn_metadata: bool = False

    def __init__(
        self,
        vllm_config,
        device: torch.device,
        on_device_sampling: bool = True,
    ) -> None:
        super().__init__(vllm_config, device, on_device_sampling)
        hf = self.draft_model_config.hf_config
        self.window = dspark_ring_window(hf, envs.VLLM_NEURON_DSPARK_WINDOW)
        self._prefix_cache_on = bool(envs.VLLM_NEURON_DSPARK_RING_PREFIX_CACHE)
        extra_slots = (
            max(0, int(envs.VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS))
            if self._prefix_cache_on
            else 0
        )
        self._host_ring_capacity = (
            max(0, int(envs.VLLM_NEURON_DSPARK_RING_HOST_SLOTS))
            if self._prefix_cache_on
            else 0
        )
        self.num_slots = vllm_config.scheduler_config.max_num_seqs + extra_slots
        self.scratch_slot = self.num_slots
        self._slot_of: dict[str, int] = {}
        self._free_slots = list(range(self.num_slots))
        self._batch_req_ids: list[str] | None = None
        # Prefix-persistent ring state (active only when VLLM_NEURON_DSPARK_RING_PREFIX_CACHE=1).
        # Every rank updates these maps deterministically from scheduler_output.prompt_token_ids.
        self._req_prefix_hashes: dict[str, list[tuple[int, bytes]]] = {}
        self._req_prompt_len: dict[str, int] = {}
        self._req_num_computed: dict[str, int] = {}
        self._req_initial_computed: dict[str, int] = {}
        self._req_ring_start_pos: dict[str, int] = {}
        # Idle HBM slot -> list[(end_pos, digest)] of valid cached prefixes still warm in that slot.
        self._idle_slot_hashes: dict[int, list[tuple[int, bytes]]] = {}
        # Idle HBM slot -> (ring_start_pos, max_written_pos) describing the contiguous warm range.
        self._idle_slot_coverage: dict[int, tuple[int, int]] = {}
        # Reverse index for O(1) longest-prefix lookup over idle HBM slots:
        # digest -> OrderedDict[slot, end_pos] (MRU owner last; multi-owner prevents orphaning).
        self._idle_hash_to_slot: dict[bytes, OrderedDict[int, int]] = {}
        # Tier-2 Host-RAM warm ring cache (LRU):
        #   digest -> (orig_replica, end_pos, hashes_list, ring_start_pos, max_written_pos).
        # Identical metadata on all ranks; tensor payload stored ONLY on the owning replica rank.
        self._host_ring_meta: OrderedDict[
            bytes, tuple[int, int, list[tuple[int, bytes]], int, int]
        ] = OrderedDict()
        # Reverse index: digest -> OrderedDict[key_digest, match_pos] (MRU owner last).
        self._host_ring_hash_to_key: dict[bytes, OrderedDict[bytes, int]] = {}
        self._host_ring_tensors: dict[bytes, Any] = {}
        self._prefix_cache_reset_gen: int = 0
        self._async_drain_fn: Any = None
        self.ring_cache_stats: dict[str, int] = {
            "hbm_hits": 0,
            "host_hits": 0,
            "misses": 0,
            "host_stores": 0,
        }
        logger.info(
            "DSpark: K=%d drafts per step, window %d, %d ring slots%s",
            self.num_speculative_tokens,
            self.window,
            self.num_slots,
            (
                f" (prefix_cache=on, extra_hbm={extra_slots}, host_slots={self._host_ring_capacity})"
                if self._prefix_cache_on
                else ""
            ),
        )

    def _validate_config(self) -> None:
        hf = self.draft_model_config.hf_config
        k = dspark_num_speculative_tokens(
            self.num_speculative_tokens,
            dflash_checkpoint_block_size(hf),
            # a row budget bounds the verify rows, not max_num_seqs * (K + 1)
            1 if envs.VLLM_NEURON_DSPARK_ROWS else self.vllm_config.scheduler_config.max_num_seqs,
        )
        if k != self.num_speculative_tokens:
            raise ValueError(
                f"DSpark num_speculative_tokens={self.num_speculative_tokens} needs "
                f"more than {MAX_VERIFY_ROWS} verify rows; the platform should have "
                f"lowered it to {k}"
            )

    def compile_and_load_draft_model(
        self,
        start_layer_idx: int,
        target_hidden_size: int | None = None,
        compile_options: dict | None = None,
        target_model: torch.nn.Module | None = None,
    ) -> torch.nn.Module:
        hf = self.draft_model_config.hf_config
        hf.dspark_window = self.window
        hf.dspark_ring_slots = self.num_slots
        compiled = super().compile_and_load_draft_model(
            start_layer_idx, target_hidden_size, compile_options, target_model
        )
        # super() leaves the uncompiled model in self.model.
        ring_device = (
            torch.device("meta") if envs.VLLM_NEURON_CPU_COMPILE else self.device
        )
        backbone = self.model.model
        backbone.allocate_ring(ring_device)
        fused = backbone._fused_kv_weight
        logger.info(
            "DSpark: ring %d bytes per core (%.1f MiB: %d layers x %d slots + scratch x %d rows, window %d), "
            "fused context K/V weight %d bytes; both counted in the KV budget as drafter buffers",
            backbone.ring_bytes(),
            backbone.ring_bytes() / 2**20,
            len(backbone.layers),
            self.num_slots,
            backbone.ring_len,
            self.window,
            fused.nbytes if fused is not None else 0,
        )
        record = dspark_window_record(
            hf,
            envs.VLLM_NEURON_DSPARK_WINDOW,
            self.window,
            self.num_slots,
            backbone,
        )
        # The line the promotion gate's "effective draft window, draft KV dtype" evidence is taken from.
        logger.info("DSPARK_WINDOW_RECORD %s", json.dumps(record, sort_keys=True))
        if not record["meets_shipped_window"]:
            logger.warning(
                "DSpark: draft window %d is below the checkpoint's shipped window %s; "
                "this run does not meet the 32,768-window line of the promotion gate",
                self.window,
                record["shipped_window"],
            )
        return compiled

    def validate_same_kv_cache_group(self, kv_cache_config) -> None:
        """The drafter keeps no layers in vLLM's KV cache; nothing to check."""
        del kv_cache_config

    # -- ring slots ----------------------------------------------------------

    def set_async_drain_fn(self, fn: Any) -> None:
        """Register a zero-arg callback to drain any in-flight async step before eager ring copies."""
        self._async_drain_fn = fn

    def _drain_async(self) -> None:
        fn = getattr(self, "_async_drain_fn", None)
        if fn is not None:
            fn()

    def _ring_groups(self) -> int:
        base = getattr(self.model, "_orig_mod", self.model) if self.model is not None else None
        backbone = getattr(base, "model", None) if base is not None else None
        return int(getattr(backbone, "ring_groups", 1))

    def reset_prefix_cache(self) -> None:
        """Clear all idle HBM and Host-RAM ring prefix-cache indices/snapshots.

        Preserves active ``_slot_of`` and ``_free_slots`` order identically across
        all TP ranks; subsequent allocations treat cleared slots as cold misses
        and invoke ``free_slot()`` before reuse.
        """
        self._idle_slot_hashes.clear()
        self._idle_slot_coverage.clear()
        self._idle_hash_to_slot.clear()
        self._host_ring_meta.clear()
        self._host_ring_hash_to_key.clear()
        self._host_ring_tensors.clear()

    def _clear_idle_slot_index(self, slot: int) -> None:
        self._idle_slot_coverage.pop(slot, None)
        old_hashes = self._idle_slot_hashes.pop(slot, None)
        if not old_hashes:
            return
        for _, digest in old_hashes:
            owners = self._idle_hash_to_slot.get(digest)
            if owners is not None:
                owners.pop(slot, None)
                if not owners:
                    self._idle_hash_to_slot.pop(digest, None)

    def _evict_host_entry(self, key_digest: bytes) -> None:
        meta = self._host_ring_meta.pop(key_digest, None)
        self._host_ring_tensors.pop(key_digest, None)
        if meta is not None:
            for _, d in meta[2]:
                owners = self._host_ring_hash_to_key.get(d)
                if owners is not None:
                    owners.pop(key_digest, None)
                    if not owners:
                        self._host_ring_hash_to_key.pop(d, None)

    def _store_slot_to_host(
        self,
        slot: int,
        hashes: list[tuple[int, bytes]],
        coverage: tuple[int, int] | None = None,
    ) -> None:
        if self._host_ring_capacity <= 0 or not hashes:
            return
        key_pos, key_digest = hashes[-1]
        if key_digest in self._host_ring_meta:
            self._host_ring_meta.move_to_end(key_digest)
            return
        ring_start, max_written = coverage if coverage is not None else (0, key_pos)
        while len(self._host_ring_meta) >= self._host_ring_capacity:
            oldest_key = next(iter(self._host_ring_meta))
            self._evict_host_entry(oldest_key)
        groups = self._ring_groups()
        orig_replica = slot % groups if groups > 1 else 0
        base = getattr(self.model, "_orig_mod", self.model)
        self._drain_async()
        snap = base.model.snapshot_slot_to_host(slot)
        self._host_ring_meta[key_digest] = (orig_replica, key_pos, hashes, ring_start, max_written)
        for end_pos, d in hashes:
            owners = self._host_ring_hash_to_key.setdefault(d, OrderedDict())
            owners[key_digest] = end_pos
            owners.move_to_end(key_digest)
        if snap is not None:
            self._host_ring_tensors[key_digest] = snap
        self.ring_cache_stats["host_stores"] += 1

    def note_step_requests(self, scheduler_output, requests_map: dict[str, Any] | None = None) -> None:
        """Record deterministic prompt-prefix hashes for newly admitted requests and track computed lengths.

        Called on every rank from ``NeuronModelRunner._update_states`` using rank-identical
        ``scheduler_output`` fields so all TP ranks make identical slot-affinity decisions.
        """
        if not self._prefix_cache_on:
            return
        seen_authoritative: set[str] = set()
        for new_req in getattr(scheduler_output, "scheduled_new_reqs", None) or ():
            req_id = getattr(new_req, "req_id", None)
            prompt_ids = getattr(new_req, "prompt_token_ids", None)
            if req_id is None or not prompt_ids:
                continue
            init_comp = int(getattr(new_req, "num_computed_tokens", 0) or 0)
            self._req_prompt_len[req_id] = len(prompt_ids)
            self._req_initial_computed[req_id] = init_comp
            self._req_num_computed[req_id] = init_comp
            self._req_prefix_hashes[req_id] = compute_prefix_block_hashes(prompt_ids)
            seen_authoritative.add(req_id)
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is not None:
            for req_id, n_comp in zip(
                getattr(cached, "req_ids", ()) or (),
                getattr(cached, "num_computed_tokens", ()) or (),
            ):
                if req_id in self._req_prompt_len:
                    # Use scheduler_output's authoritative num_computed_tokens directly
                    # rather than a monotonic max(), which would ratchet upward across
                    # async speculative rejections and prematurely discard warm hashes.
                    self._req_num_computed[req_id] = int(n_comp)
                    seen_authoritative.add(req_id)
        if requests_map is not None:
            for req_id, req_state in requests_map.items():
                if req_id in self._req_prompt_len and req_id not in seen_authoritative:
                    self._req_num_computed[req_id] = int(
                        getattr(req_state, "num_computed_tokens", 0) or 0
                    )
        spec_map = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
        for req_id, n_sched in (getattr(scheduler_output, "num_scheduled_tokens", None) or {}).items():
            if req_id in self._req_prompt_len:
                # Subtract speculative draft tokens so unverified drafts do not overcount
                # prompt completion or ring wrap-around position.
                n_spec = len(spec_map.get(req_id, ()))
                n_real = max(0, int(n_sched) - n_spec)
                self._req_num_computed[req_id] = (
                    self._req_num_computed.get(req_id, 0) + n_real
                )

    def _slot_for(self, req_id: str) -> int:
        slot = self._slot_of.get(req_id)
        if slot is not None:
            return slot
        if not self._free_slots:
            raise RuntimeError(
                f"DSpark has no free ring slot for request {req_id}: "
                f"{self.num_slots} slots (max_num_seqs) are all in use"
            )
        base = getattr(self.model, "_orig_mod", self.model)
        if not self._prefix_cache_on:
            slot = self._free_slots.pop(0)
            # Clear the previous owner's rows: a prefix-cache hit leaves the new
            # request's first positions unwritten. Drain any pending async execution
            # first so free_slot's host readback/copy never races with an in-flight
            # draft NEFF or libtorchneuron's async output waiter.
            self._drain_async()
            with step_timing.span("ring_clear"):
                base.model.free_slot(slot)
            self._slot_of[req_id] = slot
            return slot

        # Prefix-persistent lookup (deterministic across all TP ranks):
        # 1) Try longest matching idle HBM ring slot whose retained window overlaps [0, end_pos).
        hashes = self._req_prefix_hashes.get(req_id) or ()
        init_comp = self._req_initial_computed.get(req_id, 0)
        for end_pos, digest in reversed(hashes):
            owners = self._idle_hash_to_slot.get(digest)
            if not owners:
                continue
            for hit_slot, _ in reversed(list(owners.items())):
                if hit_slot not in self._free_slots:
                    continue
                ring_start, max_written = self._idle_slot_coverage.get(hit_slot, (0, end_pos))
                eff_start = max(ring_start, max_written - self.window)
                if end_pos <= eff_start:
                    continue
                self._free_slots.remove(hit_slot)
                self._clear_idle_slot_index(hit_slot)
                self._drain_async()
                with step_timing.span("ring_clear"):
                    base.model.truncate_slot(hit_slot, end_pos)
                self._slot_of[req_id] = hit_slot
                # If target KV prefix hit beyond end_pos (end_pos < init_comp), positions
                # [end_pos, init_comp) stay RING_EMPTY; start contiguous coverage at init_comp
                # so no unwritten hole is ever advertised as warm on release.
                self._req_ring_start_pos[req_id] = (
                    eff_start if end_pos >= init_comp else init_comp
                )
                self.ring_cache_stats["hbm_hits"] += 1
                return hit_slot

        # 2) Try Tier-2 Host-RAM warm ring cache on a free slot owned by the same KV replica.
        if self._host_ring_capacity > 0 and hashes:
            groups = self._ring_groups()
            for end_pos, digest in reversed(hashes):
                host_owners = self._host_ring_hash_to_key.get(digest)
                if not host_owners:
                    continue
                for key_digest, match_pos in reversed(list(host_owners.items())):
                    meta = self._host_ring_meta.get(key_digest)
                    if meta is None:
                        continue
                    orig_replica, _, _, ring_start, max_written = meta
                    eff_start = max(ring_start, max_written - self.window)
                    if match_pos <= eff_start:
                        continue
                    chosen = None
                    for cand in self._free_slots:
                        if groups == 1 or (cand % groups == orig_replica):
                            chosen = cand
                            break
                    if chosen is None:
                        continue
                    self._free_slots.remove(chosen)
                    evicted_hashes = self._idle_slot_hashes.get(chosen)
                    evicted_cov = self._idle_slot_coverage.get(chosen)
                    self._clear_idle_slot_index(chosen)
                    # Touch and grab snapshot BEFORE storing the evicted HBM slot so the
                    # entry we are about to restore can never be LRU-evicted by the store.
                    self._host_ring_meta.move_to_end(key_digest)
                    snap = self._host_ring_tensors.get(key_digest)
                    if evicted_hashes:
                        self._store_slot_to_host(chosen, evicted_hashes, evicted_cov)
                    self._drain_async()
                    with step_timing.span("ring_clear"):
                        restored = base.model.restore_slot_from_host(chosen, snap, match_pos)
                    self._slot_of[req_id] = chosen
                    # Keep _req_ring_start_pos identical across all TP ranks regardless of
                    # restored: under GROUP_RING=1, non-owning ranks return True (local is None)
                    # while the owning rank may return False (after calling free_slot(chosen)).
                    # Diverging _req_ring_start_pos would diverge usable_hashes/can_cache in
                    # release_requests() and desync _free_slots across TP ranks.
                    self._req_ring_start_pos[req_id] = (
                        eff_start if match_pos >= init_comp else init_comp
                    )
                    if restored is False:
                        self.ring_cache_stats["misses"] += 1
                        return chosen
                    self.ring_cache_stats["host_hits"] += 1
                    return chosen

        # 3) Cold miss: evict least-recently-used free slot (index 0), optionally archiving to Host RAM.
        slot = self._free_slots.pop(0)
        evicted_hashes = self._idle_slot_hashes.get(slot)
        evicted_cov = self._idle_slot_coverage.get(slot)
        self._clear_idle_slot_index(slot)
        if evicted_hashes and self._host_ring_capacity > 0:
            self._store_slot_to_host(slot, evicted_hashes, evicted_cov)
        self._drain_async()
        with step_timing.span("ring_clear"):
            base.model.free_slot(slot)
        self._slot_of[req_id] = slot
        self._req_ring_start_pos[req_id] = init_comp
        self.ring_cache_stats["misses"] += 1
        return slot

    def release_requests(self, req_ids, *, cacheable_req_ids: set[str] | None = None) -> None:
        """Return the ring slots of finished/preempted requests.

        When ``VLLM_NEURON_DSPARK_RING_PREFIX_CACHE=1``, finished (non-preempted) requests whose
        prompt completed stay indexed by their deterministic prompt-prefix block hashes at the
        MRU end of ``_free_slots`` so a subsequent turn of the same session inherits the warm ring.
        """
        for req_id in req_ids:
            slot = self._slot_of.pop(req_id, None)
            hashes = self._req_prefix_hashes.pop(req_id, None)
            prompt_len = self._req_prompt_len.pop(req_id, 0)
            computed = self._req_num_computed.pop(req_id, 0)
            self._req_initial_computed.pop(req_id, None)
            ring_start = self._req_ring_start_pos.pop(req_id, 0)
            if slot is None:
                continue
            self._clear_idle_slot_index(slot)
            max_written = max(prompt_len, computed)
            eff_start = max(ring_start, max_written - self.window)
            usable_hashes = (
                [(ep, d) for ep, d in hashes if ep > eff_start]
                if hashes
                else []
            )
            can_cache = (
                self._prefix_cache_on
                and bool(usable_hashes)
                and computed >= prompt_len > 0
                and (cacheable_req_ids is None or req_id in cacheable_req_ids)
            )
            if can_cache:
                self._idle_slot_hashes[slot] = usable_hashes
                self._idle_slot_coverage[slot] = (ring_start, max_written)
                for end_pos, digest in usable_hashes:
                    owners = self._idle_hash_to_slot.setdefault(digest, OrderedDict())
                    owners[slot] = end_pos
                    owners.move_to_end(slot)
                self._free_slots.append(slot)  # MRU end
            else:
                if self._prefix_cache_on:
                    # Uncacheable (e.g. preempted) slot goes to LRU head so it is reused first.
                    self._free_slots.insert(0, slot)
                else:
                    self._free_slots.append(slot)

    def _metric_bucket_name(self, block_len: int) -> str:
        del block_len  # DSpark drafts K <= block_size tokens; the label names the method and the real K
        return f"dspark_k{self.num_speculative_tokens}"

    def release_for_step(self, scheduler_output) -> None:
        """Return the slots of finished and of preempted requests. A preempted request leaves the batch without
        finishing and recomputes when resumed (its new slot is cleared then); keeping its slot would let more
        requests than slots hold one under async scheduling."""
        reset_gen = int(getattr(scheduler_output, "prefix_cache_reset_gen", 0) or 0)
        reset_triggered = reset_gen > getattr(self, "_prefix_cache_reset_gen", 0)
        if reset_triggered:
            self._prefix_cache_reset_gen = reset_gen
            self.reset_prefix_cache()
        finished = set(scheduler_output.finished_req_ids)
        preempted = set(getattr(scheduler_output, "preempted_req_ids", None) or ())
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        resumed = set(getattr(cached, "resumed_req_ids", None) or ())
        # Resumed requests were preempted and must release any stale dirty ring slot
        # (uncacheable) even if preempted_req_ids was absent on an earlier step.
        preempted |= resumed
        done = finished | preempted
        # Slot order, not set order: a set of strings iterates differently in each worker process, and with the
        # split ring every rank must hold the same request in the same slot.
        cacheable = set() if reset_triggered else (finished - preempted)
        self.release_requests([r for r in self._slot_of if r in done], cacheable_req_ids=cacheable)
        # Also evict per-request prefix-cache metadata for requests that finished, aborted,
        # or were preempted before ever claiming a ring slot in _slot_of.
        if done and (
            self._req_prefix_hashes
            or self._req_prompt_len
            or self._req_num_computed
            or self._req_initial_computed
            or self._req_ring_start_pos
        ):
            for req_id in done:
                self._req_prefix_hashes.pop(req_id, None)
                self._req_prompt_len.pop(req_id, None)
                self._req_num_computed.pop(req_id, None)
                self._req_initial_computed.pop(req_id, None)
                self._req_ring_start_pos.pop(req_id, None)

    def ring_slots(
        self, req_ids: list[str] | None, batch_size: int, device: torch.device
    ) -> torch.Tensor:
        """Ring slot of each batch row; rows past ``req_ids`` (padding) get scratch."""
        req_ids = list(req_ids or [])[:batch_size]
        slots = [self._slot_for(r) for r in req_ids]
        slots += [self.scratch_slot] * (batch_size - len(slots))
        if not envs.VLLM_NEURON_SPEC_PREP_CACHE:
            return torch.tensor(slots, dtype=torch.int32, device=device)
        store = getattr(self, "_ring_slots_cache", None)
        if store is None:
            store = self._ring_slots_cache = {}
        key = (str(device), tuple(slots))
        tensor = store.get(key)
        if tensor is None:
            if len(store) >= 64:
                store.clear()
            tensor = store[key] = torch.tensor(slots, dtype=torch.int32, device=device)
        return tensor

    def _model_attn_metadata(self, attn_metadata: Any) -> dict:
        """Strip paged-KV attn_metadata so torch.compile shares one drafter graph across ctx buckets."""
        del attn_metadata
        return {}

    def _extra_model_inputs(self, batch_size: int, device: torch.device) -> dict:
        req_ids, self._batch_req_ids = self._batch_req_ids, None
        return {"ring_slots": self.ring_slots(req_ids, batch_size, device)}

    def propose(self, *args: Any, req_ids: list[str] | None = None, **kwargs: Any):
        """As :meth:`DFlashProposer.propose`; ``req_ids`` names the batch rows in
        order (None for warmup: every row then uses the scratch slot)."""
        self._batch_req_ids = req_ids
        return super().propose(*args, **kwargs)
