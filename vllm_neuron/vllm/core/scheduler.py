# SPDX-License-Identifier: Apache-2.0
"""
Neuron Scheduler implementation for vLLM

This module provides a custom scheduler optimized for Neuron hardware.
It uses a holdback queue pattern for cleaner request management and
bucket-aware admission control.
"""

import itertools
import logging
import math
import os
import time
from collections import deque
from contextlib import contextmanager
from enum import Enum, auto
from typing import TYPE_CHECKING


from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

from vllm_neuron import envs
from vllm_neuron.metrics import (
    NUM_BATCHED_TOKENS_PADDING,
    NUM_SEQS_PADDING,
    SCHEDULER_ENCODER_CACHE_HITS,
    SCHEDULER_ENCODER_CACHE_QUERIES,
)
from vllm_neuron.model.neuron_config import NeuronConfig, EncoderNeuronConfig
from vllm_neuron.utils.bucket_utils import (
    get_bucket_for_count,
    get_default_kv_segment_size_buckets,
    get_default_num_seqs_buckets,
    get_max_num_batched_tokens,
    resolve_num_batched_tokens_buckets,
    validate_num_seqs_buckets,
)
from vllm_neuron.utils import prefill_pack
from vllm_neuron.vllm.core.eviction_log import EvictionLog
from vllm_neuron.vllm.core.hit_first import CacheVersion, move_hit_blocks_to_mru
from vllm_neuron.vllm.core.step_trace import StepTrace, step_kind
from vllm_neuron.vllm.spec_decode import dspark_rows
from vllm_neuron.vllm.patches.jf_grammar_patch import (
    apply_jf_grammar_rollback_patch,
)
from vllm_neuron.vllm.patches.so_bitmask_fill_patch import (
    apply_parallel_bitmask_fill_patch,
)
from vllm_neuron.vllm.patches.xgrammar_special_tokens_patch import (
    apply_xgrammar_special_tokens_patch,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.multimodal import MultiModalRegistry
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.structured_output import StructuredOutputManager

logger = logging.getLogger(__name__)

# The attribute that marks a KV cache wrapper of a NeuronScheduler. Its value is
# the scheduler that owns the wrapper.
_KV_TRACKER_OWNER = "_neuron_kv_tracker_owner"

# waiting_order "hit_first": how long a waiting request's prefix lookup is kept while
# the cache contents keep changing, and how often the same hit path is moved away from
# LRU eviction.
HIT_LOOKUP_KEEP_S = 5.0
HIT_PROTECT_EVERY_S = 1.0


def _dcp_bucket_stride(
    vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"
) -> int:
    """Return the DCP stride of the prefill buckets: DCP size x the sharded block size.

    The model runner uses DCP size x ``cache_config.block_size`` of the worker
    (the block size of the DCP-sharded, full-attention groups). Before it builds
    the scheduler, the engine core sets ``cache_config.block_size`` to the
    smallest group block size. With --kv-cache-dtype-skip-layers the groups can
    differ (Ergo: FP8 global at 32, BF16 sliding at 16), so take the block size
    from the DCP-sharded groups, or the two bucket lists would differ.

    Args:
        vllm_config: The engine's vLLM config.
        kv_cache_config: The KV cache config the scheduler is built with.

    Returns:
        1 without DCP; else DCP size x the largest DCP-sharded group block size
        (``cache_config.block_size`` if no group is DCP-sharded).

    Example:
        >>> # DCP 8, groups: full attention (sharded) 32, sliding windows 16
        >>> _dcp_bucket_stride(vllm_config, kv_cache_config)
        256
    """
    dcp_size = vllm_config.parallel_config.decode_context_parallel_size
    if dcp_size <= 1:
        return 1
    sharded_block_sizes = [
        group.kv_cache_spec.block_size
        for group in kv_cache_config.kv_cache_groups
        if getattr(group.kv_cache_spec, "dcp_sharded", False)
    ]
    block_size = (
        max(sharded_block_sizes)
        if sharded_block_sizes
        else vllm_config.cache_config.block_size
    )
    return dcp_size * block_size


def _kv_capacity_guidance() -> str:
    """Return capacity guidance for the active KV budget policy."""
    headroom_env = envs.get_kv_headroom_env()
    if headroom_env is not None:
        return f"reduce {headroom_env} or reduce max_model_len."
    return (
        "increase gpu_memory_utilization or "
        "VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION, or reduce max_model_len."
    )


def _scheduler_option(neuron_config, key: str, default):
    """Return the scheduler option `key`: VLLM_NEURON_<KEY> when set and not
    empty, else neuron_config[key], else `default`. The environment variable
    leaves vLLM's config hash, and so the precompile cache, unchanged."""
    value = getattr(envs, "VLLM_NEURON_" + key.upper())
    if value is not None and str(value).strip() != "":
        return value
    return neuron_config.get(key, default)


def skip_decode_holdback(kv_transfer_config, rows_graphs: tuple[int, ...]) -> bool:
    """Whether a pure KV consumer keeps its running decodes beside a request that joins (see ``__init__``).

    Never with the verify row budget (VLLM_NEURON_DSPARK_ROWS): ``_share_verify_rows`` plans the rows of the running
    requests before the base scheduler admits anyone, and the base pads an admitted one-token recompute to 1 + K rows
    when it runs beside decodes. Those rows are not in the plan, so the step could need more rows than the largest
    graph. With the holdback the request runs alone (its padding is dropped) or waits for a step of its own.
    """
    return (
        kv_transfer_config is not None
        and kv_transfer_config.is_kv_consumer
        and not kv_transfer_config.is_kv_producer
        and not rows_graphs
    )


class SchedulerState(Enum):
    """Scheduler state for Neuron platform.

    State machine:
        IDLE → ACTIVE_PREFILL → ACTIVE_DECODE → IDLE
                     ↑    ↓           ↑    ↓
                     └────┘           └────┘
                           ↑          ↓
                           └──────────┘

    Transitions:
        - IDLE → ACTIVE_PREFILL: Prefill request arrives
        - ACTIVE_PREFILL → ACTIVE_PREFILL: More segments
        - ACTIVE_PREFILL → ACTIVE_DECODE: Prefill completes
        - ACTIVE_DECODE → ACTIVE_DECODE: Decode continues
        - ACTIVE_DECODE → ACTIVE_PREFILL: Decode has capacity AND prefill waiting
        - ACTIVE_DECODE → IDLE: All decode complete AND no prefill waiting

    States:
        IDLE: No requests in system (waiting=[], running=[])
        ACTIVE_PREFILL: Last schedule() call scheduled prefill.
        This state indicates there are prefill request(s) in waiting or running queue,
        and we don't have a full batch of decode requests
        ACTIVE_DECODE: Last schedule() call scheduled decode,
        This state indicates the running queue only contains decode requests

    """

    IDLE = auto()
    ACTIVE_PREFILL = auto()
    ACTIVE_DECODE = auto()

    def __str__(self) -> str:
        return self.name


class NeuronScheduler(Scheduler):
    """
    Scheduler for Neuron platform with prefill/decode separation.

    This scheduler extends vLLM's Scheduler with Neuron-specific
    constraints:
    - Holdback queue for managing request scheduling constraints
    - Prefill/decode separation (Neuron hardware requirement)
    - Token padding for compiled model bucket sizes
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        structured_output_manager: "StructuredOutputManager",
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: "MultiModalRegistry | None" = None,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        """Initialize the Neuron async scheduler.

        Args:
            vllm_config: vLLM configuration object.
            kv_cache_config: KV cache configuration.
            structured_output_manager: Manager for structured outputs.
            block_size: Size of KV cache blocks.
            mm_registry: Multimodal registry (optional).
            include_finished_set: Whether to include finished requests in output.
            log_stats: Whether to log scheduler statistics.
        """
        if mm_registry is None:
            mm_registry = MULTIMODAL_REGISTRY

        # The engine core does not run the platform config hook, so make the
        # long-video sharding settings current here. The base scheduler sizes
        # its encoder cache from the processor's per-item token limit, which
        # depends on them.
        from vllm_neuron.utils.video_sharding import configure_video_sharding

        configure_video_sharding(vllm_config)

        super().__init__(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=structured_output_manager,
            block_size=block_size,
            hash_block_size=hash_block_size,
            mm_registry=mm_registry,
            include_finished_set=include_finished_set,
            log_stats=log_stats,
        )

        self.log_stats = log_stats
        self.max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        self.max_model_len = vllm_config.model_config.max_model_len
        self.model_name = vllm_config.model_config.model
        self._align_cut_prefill_chunks = self._needs_chunk_alignment(vllm_config)

        self._instrument_encoder_cache_manager()
        self._cap_encoder_budget_to_bucket(vllm_config)

        # TODO: Support additional scheduling policies
        scheduler_policy = vllm_config.scheduler_config.policy
        if scheduler_policy != "fcfs":
            raise ValueError(
                f"NeuronAsyncScheduler currently only supports 'fcfs' scheduling policy, "
                f"got '{scheduler_policy}'."
            )

        # Holdback queue: requests temporarily held back from the base scheduler
        # to enforce Neuron-specific constraints
        self.holdback_queue: deque[Request] = deque()

        # The async-KV last-token-recompute reclassify (see schedule()) is only
        # needed for the isolated-decode bench connector, which reports the whole
        # prompt as external KV. Regular DI (NixlConnector) does not need it, so
        # gate on the specific connector name rather than "any connector".
        kv_transfer_config = vllm_config.kv_transfer_config
        self._is_decode_bench_connector = (
            kv_transfer_config is not None
            and kv_transfer_config.kv_connector == "NeuronDecodeBenchConnector"
        )

        # Current scheduler state (updated after each schedule() call)
        self._state: SchedulerState = SchedulerState.IDLE
        self._kv_exhaustion_warned: bool = False

        # Prefill-async pipeline (pure kv_producer only -- prefill-only, decode is
        # remote; kv_both is excluded because it decodes locally). A do_remote_decode
        # producer whose prefill is fully dispatched is parked in this send-lane:
        # out of the batch-1 compute slot -- so schedule() can admit the next
        # prefill -- but still holding its KV blocks until the NIXL handoff lands.
        # Needed because under async scheduling schedule(N+1) runs before
        # update_from_output(N), so base's remove-on-stop would free the slot a
        # step too late. Stays empty on non-producer engines, so the send-lane
        # touch points below are all no-ops there.
        self._pure_producer = (
            kv_transfer_config is not None
            and kv_transfer_config.is_kv_producer
            and not kv_transfer_config.is_kv_consumer
        )
        self._pending_kv_send: set[str] = set()
        # Keep the running decodes when every admissible waiter is a pure asynchronous KV pull.
        # Branch 3.2 hides all running decodes so a waiter can prefill, but a pure pull needs no
        # forward pass: the base scheduler parks it in WAITING_FOR_REMOTE_KVS with zero tokens.
        # Hiding then costs the ready decodes a whole step and buys nothing.
        #
        # Only a consumer receives such a pull, so gate on the role here; a per-step gate below
        # decides whether the actual waiters qualify. ``is_kv_consumer`` is also true for
        # kv_both, which produces as well and can hold a local prefill that does need the
        # holdback, so exclude a producer too and keep this to a pure decode pool.
        # Never with the verify row budget (VLLM_NEURON_DSPARK_ROWS): see skip_decode_holdback.
        self._rows_graphs: tuple[int, ...] = (
            dspark_rows.parse_rows(envs.VLLM_NEURON_DSPARK_ROWS)
            if getattr(vllm_config.speculative_config, "method", None) == "dspark"
            else ()
        )
        self._skip_decode_holdback = skip_decode_holdback(kv_transfer_config, self._rows_graphs)
        logger.info(
            "Decode holdback skip: %s. A pure KV consumer keeps the running decodes when "
            "every admissible waiter is an asynchronous KV pull.",
            "enabled" if self._skip_decode_holdback else "disabled",
        )
        # One-shot flag: warn once if a producer ever arrives with max_tokens>1
        # (a P/D-contract breach the send-lane must not park -- see
        # _is_dispatched_producer).
        self._warned_multitoken_producer: bool = False

        # Jump-forward: tokens identified post-decode, dispatched on next step
        self._pending_jf_tokens: dict[str, list[int]] = {}
        self._jf_total_injections: int = 0
        self._jf_total_tokens_injected: int = 0

        # See _update_request_with_output(). AsyncScheduler already caches the
        # committed blocks when the output arrives.
        self._cache_committed_blocks_on_output = (
            not isinstance(self, AsyncScheduler)
            and self.cache_config.enable_prefix_caching
            and any(
                getattr(group.kv_cache_spec, "mamba_cache_mode", None) == "align"
                for group in kv_cache_config.kv_cache_groups
            )
        )

        # The grammar bitmask that schedule() built, keyed by its SchedulerOutput.
        # See get_grammar_bitmask().
        self._grammar_output_cache: (
            tuple["SchedulerOutput", "GrammarOutput | None"] | None
        ) = None

        # Get max_jump_forward_tokens from config
        neuron_config = vllm_config.additional_config.get("neuron_config", {})
        cfg = NeuronConfig.from_dict(neuron_config)
        self.max_jump_forward_tokens: int = cfg.max_jump_forward_tokens

        #  Roll back so upstream base update_from_output can re-accept [jf.., bonus].
        if self.max_jump_forward_tokens > 0:
            apply_jf_grammar_rollback_patch(
                self.structured_output_manager, self.max_jump_forward_tokens
            )
        apply_parallel_bitmask_fill_patch(self.structured_output_manager)
        if cfg.enable_structured_outputs:
            apply_xgrammar_special_tokens_patch()

        max_num_batched_tokens = get_max_num_batched_tokens(
            vllm_config.scheduler_config.max_num_batched_tokens, self.max_model_len
        )

        # The two axes are independent, but only when the user says so. Resolve
        # the KV segment default first, then collapse the Q buckets onto it when
        # both are defaulted. The model runner does the same, and it compiles
        # the prefill targets. The scheduler must select the same bucket list,
        # or it dispatches a bucket that the runner never compiled. DCP
        # alignment still applies to whichever bucket list is selected.
        user_set_num_batched_tokens_buckets = (
            "num_batched_tokens_buckets" in neuron_config
        )
        user_set_kv_segment_size_buckets = "kv_segment_size_buckets" in neuron_config
        default_kv_segment_size_buckets = get_default_kv_segment_size_buckets(
            max_num_batched_tokens, self.max_model_len
        )
        auto_num_batched_tokens_buckets = (
            default_kv_segment_size_buckets
            if not user_set_kv_segment_size_buckets
            else None
        )

        dcp_stride = _dcp_bucket_stride(vllm_config, kv_cache_config)
        self.num_batched_tokens_buckets = resolve_num_batched_tokens_buckets(
            max_num_batched_tokens,
            configured_buckets=neuron_config.get("num_batched_tokens_buckets"),
            use_configured_buckets=user_set_num_batched_tokens_buckets,
            auto_buckets=auto_num_batched_tokens_buckets,
            dcp_stride=dcp_stride,
            default_step=neuron_config.get("num_batched_tokens_bucket_step"),
        )

        if user_set_num_batched_tokens_buckets:
            logger.info(
                "Using num_batched_tokens_buckets from neuron_config: %s",
                self.num_batched_tokens_buckets,
            )
        else:
            logger.info(
                "Using default num_batched_tokens_buckets: %s",
                self.num_batched_tokens_buckets,
            )

        # Prefill batch size limit: 1, or VLLM_NEURON_PREFILL_PACK requests that share one chunk
        # (see vllm_neuron/utils/prefill_pack.py).
        self._pack: int = prefill_pack.pack_size()
        self.max_prefills_per_batch: int = self._pack
        self._dcp_stride: int = dcp_stride
        # While the base scheduler fills a packed prefill chunk: the stride a cut piece must end on.
        self._pack_cut_stride: int = 0

        # Parse num_seqs_buckets for decode batch size buckets
        if "num_seqs_buckets" in neuron_config:
            self.num_seqs_buckets = validate_num_seqs_buckets(
                neuron_config["num_seqs_buckets"],
                self.max_num_seqs,
            )
        else:
            self.num_seqs_buckets = get_default_num_seqs_buckets(
                self.max_num_seqs,
                step=neuron_config.get("num_seqs_bucket_step"),
            )

        # DSpark verify steps on a fixed row budget (VLLM_NEURON_DSPARK_ROWS): the row counts of the graphs, or ().
        # (self._rows_graphs is set above, before the decode holdback flag that depends on it.)
        self.rows_stats = {"spec_steps": 0, "plain_steps": 0, "plain_rows": 0}
        self._rows_clock = 0
        self._rows_cut: list[tuple] = []  # (request, its drafts before the cut, its _rows_last before) of this step
        self._decode_ctx_buckets: tuple[int, ...] = tuple(
            sorted(int(x) for x in (neuron_config.get("decode_context_length_buckets") or ()))
        )
        raw_grid = neuron_config.get("decode_grid_buckets") or ()
        grid_ctx_by_bucket: dict[int, tuple[int, ...]] = {}
        for pair in raw_grid:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                b_i, c_i = int(pair[0]), int(pair[1])
                grid_ctx_by_bucket[b_i] = tuple(
                    sorted(set(grid_ctx_by_bucket.get(b_i, ())) | {c_i})
                )
        self._decode_grid_ctx_by_bucket: dict[int, tuple[int, ...]] = grid_ctx_by_bucket
        self._rows_graph_time_ema: dict[tuple[int, ...], float] = {}
        self._pending_step_rows_graph: dict[int, tuple[int, ...]] = {}
        self._last_planned_rows_graph: tuple[int, ...] | None = None

        # Pre-initialize metric labels so they appear at /metrics immediately
        for bucket_size in self.num_batched_tokens_buckets:
            bucket_name = f"prefill_s{bucket_size}"
            NUM_BATCHED_TOKENS_PADDING.labels(
                model_name=self.model_name, bucket_name=bucket_name
            )
        for bucket_size in self.num_seqs_buckets:
            bucket_name = f"decode_b{bucket_size}"
            NUM_SEQS_PADDING.labels(model_name=self.model_name, bucket_name=bucket_name)

        # Padding statistics
        self.total_padding_tokens: int = 0
        self.total_scheduled_tokens: int = 0

        # Warn if max_num_seqs exceeds KV cache capacity.
        # Use the same calculation as upstream vLLM (accounts for HMA groups,
        # sliding window, etc.) so the number matches the "Maximum concurrency"
        # log line from vllm/v1/core/kv_cache_utils.py.
        if kv_cache_config.kv_cache_groups:
            from vllm.v1.core.kv_cache_utils import (
                get_max_concurrency_for_kv_cache_config,
            )

            max_concurrency = get_max_concurrency_for_kv_cache_config(
                vllm_config, kv_cache_config
            )
            max_concurrent = int(max_concurrency)
        else:
            # Fallback for attention-free models or empty groups
            total_kv_tokens = kv_cache_config.num_blocks * block_size
            max_concurrent = (
                total_kv_tokens // self.max_model_len if self.max_model_len > 0 else 0
            )

        self._max_kv_concurrent = (
            max_concurrent if max_concurrent > 0 else self.max_num_seqs
        )

        # Optional KV-cache overcommit: trust upstream's block allocator and
        # recompute preemption instead of the worst-case concurrency cap. The
        # conservative default guarantees no decode-decode preemption; enabling
        # overcommit lets short-output workloads use the full KV cache, at the
        # cost of possibly preempting (recomputing) a running request when the
        # cache fills. Recompute preemption on Neuron is experimental and not
        # yet validated end-to-end on-device.
        self.kv_cache_overcommit = bool(
            neuron_config.get("kv_cache_overcommit", False)
        )
        if self.kv_cache_overcommit:
            self._max_kv_concurrent = self.max_num_seqs
            logger.warning(
                "kv_cache_overcommit=True: KV admission trusts upstream block "
                "allocation + recompute preemption. This is experimental and "
                "not yet validated on-device; a preempted request is recomputed "
                "from scratch."
            )

        # A prefill step hides the running decodes from the base scheduler. When
        # the base scheduler then cannot allocate KV blocks for the prefill, the
        # step schedules nothing. These fields stop the next steps from hiding
        # the decodes again until the free blocks cover the need of the
        # prefill. See _note_prefill_refusal() and _prefill_waits_for_kv_blocks().
        self._refused_prefill: Request | None = None
        self._refused_prefill_need: tuple[int, ...] | None = None
        self._prefill_refusal_warned: bool = False
        # The last failed allocation of a base scheduler call: the request, and
        # the blocks that the main pool did not have. See
        # _track_failed_kv_allocations().
        self._failed_kv_allocation: tuple[Request, int | None] | None = None
        # The last block count of the KV cache coordinator, and whether it is
        # the count of the full-sequence check.
        self._last_kv_block_count: int | None = None
        self._last_kv_count_is_full_sequence: bool = False
        # The KV cache manager that the tracker wraps.
        self._tracked_kv_cache_manager = None
        self._track_failed_kv_allocations()

        # The prefill end of each resumed request. See _prefill_end().
        self._resumed_prefill_end: dict[str, int] = {}

        # Optional decode steps between prefill chunks. Neuron cannot mix a
        # prefill and decodes in one batch, so branch 3.1 of schedule() hides
        # every running decode until the prefill's last chunk is done: with a
        # 100K-token prompt and 2,048-token chunks that is 50 steps in a row
        # with no decode token for anyone. With N > 0, after N prefill-chunk
        # steps the next step runs the waiting decodes instead (the prefill is
        # hidden for that step), so each decode waits at most N chunks. The
        # prefill work is the same; it finishes later. 0 (default) keeps the
        # old behaviour.
        # Decode steps to run each time the decodes get their turn (the
        # interleave multiplier): a decoding request's time per token is about
        # (N x chunk + M x decode step) / M, so M > 1 lowers it at the cost of a
        # slower prefill. 1 (default) is one decode step per turn.
        # decode_target_ms > 0: choose the decode
        # steps per turn from measured step times, so that a decoding request's
        # time per token, (N x prefill step + M x decode step) / (M x tokens per
        # decode step), stays within the target. Tokens per decode step is 1, or
        # measured when verify steps run. decode_steps_per_prefill is the floor, 16 the cap; until
        # both step kinds have been measured the floor is used.
        self._startup_scheduler_options = {
            "prefill_chunks_per_decode_step": _scheduler_option(
                neuron_config, "prefill_chunks_per_decode_step", 0
            ),
            "decode_steps_per_prefill": _scheduler_option(
                neuron_config, "decode_steps_per_prefill", 1
            ),
            "decode_target_ms": _scheduler_option(
                neuron_config, "decode_target_ms", 0.0
            ),
            # prefix_refresh_s > 0: at most this often, move the cached blocks of
            # the waiting requests' prompt prefixes that no request holds to the
            # most-recently-used end of the free queue, so LRU eviction takes the
            # prefixes of conversations with no request waiting first. Under a
            # long queue (AgentX c24: ~24 waiting, ~1,000 s each) the pool turns
            # over before a request reaches the front, and its prefix, cached
            # when its previous turn ended, is gone. Eviction order only: no
            # block is held, the free count does not change.
            "prefix_refresh_s": _scheduler_option(
                neuron_config, "prefix_refresh_s", 0.0
            ),
            # ttft_guard_s > 0: while the oldest waiting request (no token
            # computed yet) has waited at least this long, the decode turns use
            # ttft_guard_target_ms in place of decode_target_ms (0: the floor,
            # decode_steps_per_prefill), so the prefill gets a larger share of
            # the time until the queue is younger again.
            "ttft_guard_s": _scheduler_option(neuron_config, "ttft_guard_s", 0.0),
            "ttft_guard_target_ms": _scheduler_option(
                neuron_config, "ttft_guard_target_ms", 0.0
            ),
            # waiting_order "uncached_first": when a new prefill may start, the
            # waiting requests that have not started are ordered by the prompt
            # tokens they still have to compute (fewest first; FCFS among
            # equals). A request whose prefix is still cached goes before its
            # prefix is evicted, and the prefill slot does the least work per
            # request (SGLang shortest-prefill-first, TensorRT-LLM
            # shortest_uncached_first). waiting_order_age_s > 0 bounds the
            # starvation: requests waiting that long go first, oldest first.
            # "aged_cost" orders by uncached tokens minus waiting_order_boost x
            # seconds waited: a request is passed by free newcomers for about
            # uncached / boost seconds, so large requests reach the front at
            # different times (waiting_order_age_s is not used).
            # "fcfs" (default) keeps the arrival order.
            # "hit_first": the request with the deepest cached prefix (HBM plus
            # host tier) first, arrival order among equals; with
            # waiting_order_age_s > 0 the aged requests go first and keep that
            # order among themselves. A request whose KV blocks do not fit may be
            # passed by others for waiting_skip_s seconds (0: never passed); after
            # that nothing passes it. The cached blocks of the request about to
            # start, and of the ones passing it, are kept out of LRU eviction.
            "waiting_order": _scheduler_option(neuron_config, "waiting_order", "fcfs"),
            "waiting_skip_s": _scheduler_option(neuron_config, "waiting_skip_s", 600.0),
            # prefill_pass_tokens > 0: while a long prompt is prefilled, a waiting
            # request with at most this many uncached prompt tokens may run between
            # its chunks. See _set_long_prefill_aside. 0 (default): off.
            "prefill_pass_tokens": _scheduler_option(
                neuron_config, "prefill_pass_tokens", 0
            ),
            # Opt 5: adaptive pass-through debt ratio (default 1.0 = 1:1; 0.5 = 2:1)
            # and starvation cap on how long a long prefill may be passed (default 0 = off).
            "prefill_pass_debt_ratio": _scheduler_option(
                neuron_config, "prefill_pass_debt_ratio", 1.0
            ),
            "prefill_pass_max_wait_s": _scheduler_option(
                neuron_config, "prefill_pass_max_wait_s", 0.0
            ),
            "waiting_order_age_s": _scheduler_option(
                neuron_config, "waiting_order_age_s", 0.0
            ),
            "waiting_order_boost": _scheduler_option(
                neuron_config, "waiting_order_boost", 1000.0
            ),
            # interleave_itl_guard: opt-in (default False) per-request projected-ITL
            # closed-loop interleave controller with opportunity-yielding (yield early
            # when no active decode would cross target), risk-deferring (hold up to
            # interleave_max_decode_steps when a young OSL<=guard_osl request would
            # cross target), P25 acceptance-length sizing, and optional risk-gated
            # prefill sub-chunking (interleave_subchunk_tokens, e.g. 512 or 1024).
            "interleave_itl_guard": _scheduler_option(
                neuron_config, "interleave_itl_guard", False
            ),
            "interleave_itl_guard_osl": _scheduler_option(
                neuron_config, "interleave_itl_guard_osl", 200
            ),
            "interleave_max_decode_steps": _scheduler_option(
                neuron_config, "interleave_max_decode_steps", 24
            ),
            "interleave_subchunk_tokens": _scheduler_option(
                neuron_config, "interleave_subchunk_tokens", 0
            ),
            "interleave_min_decode_concurrency": _scheduler_option(
                neuron_config, "interleave_min_decode_concurrency", 1
            ),
            # Stage 1 opt-in throughput scheduler controls (all default False).
            "interleave_subchunk_guard": _scheduler_option(
                neuron_config, "interleave_subchunk_guard", False
            ),
            "waiting_fit_first": _scheduler_option(
                neuron_config, "waiting_fit_first", False
            ),
            "prioritize_completed_kv_holding": _scheduler_option(
                neuron_config, "prioritize_completed_kv_holding", False
            ),
            # Opt 4: 3-tier elastic prefill chunking + closed-loop B-Cap decode admission governor (default off).
            "interleave_elastic_tiers": _scheduler_option(
                neuron_config, "interleave_elastic_tiers", False
            ),
            "decode_admission_itl_margin_ms": _scheduler_option(
                neuron_config, "decode_admission_itl_margin_ms", 0.0
            ),
            "decode_admission_itl_min_seqs": _scheduler_option(
                neuron_config, "decode_admission_itl_min_seqs", 8
            ),
        }
        # request id -> (uncached prompt tokens, scheduler clock when looked up).
        self._uncached_tokens: dict[str, tuple[int, float]] = {}
        self._prefix_refreshed_at: float | None = None
        # waiting_order hit_first: request id -> (cached prefix tokens, cache
        # version when looked up); the version moves when a block is cached,
        # evicted or the cache is reset (HBM), or a host chunk is stored or
        # evicted. Arrival number of each request. Request id -> free blocks it
        # needed when the KV cache refused it. Last protection pass.
        # prefill_pass_tokens: request id -> (uncached prompt tokens, clock when
        # looked up); whether a passing prefill is under way; the chunks that the
        # long prompt has to get before the next one may pass; requests that passed.
        self._pass_memo: dict[str, tuple[int, float]] = {}
        self._passing = False
        self._pass_only: Request | None = None  # the request that may start now
        self._pass_debt: float = 0.0
        self._long_prefill_first_passed_at: dict[str, float] = {}
        self.prefill_passes = 0
        self.prefill_pass_refusals: dict[str, int] = {}
        self._pass_logged_at: float | None = None
        self._cache_version = CacheVersion()
        # request id -> (cached prompt tokens, hbm prompt tokens, cache version, time of lookup)
        self._hit_memo: dict[str, tuple[int, int, tuple[int, int], float]] = {}
        self._arrival_no = 0
        self._arrival: dict[str, int] = {}
        self._skip_needs: dict[str, tuple[int, ...]] = {}
        self._fit_deferred: set[str] = set()
        self._protected: tuple | None = None
        self._protected_at = 0.0
        self.hit_first_blocks_protected = 0
        self.hit_first_lookups = 0
        self._optional_failed: set[str] = set()
        self.prefix_refresh_blocks_moved = 0
        self._refresh_calls = 0
        self._refresh_seconds = 0.0
        self._refresh_logged_at: float | None = None
        # request id -> scheduler clock when first seen waiting (ttft_guard_s).
        self._waiting_seen: dict[str, float] = {}
        self._ttft_guard_on = False
        self._set_scheduler_options(self._startup_scheduler_options)
        # Prefill-chunk steps scheduled since the decodes last had their turn,
        # and interleaved decode steps run in the current turn.
        self._prefill_steps_since_decode: int = 0
        self._interleave_decode_steps: int = 0
        self.max_decode_steps_per_prefill = 16
        # EMA (weight 0.2 on the new value) of measured step seconds per kind.
        self._step_time_ema: dict[str, float] = {}
        # Per-prefill-bucket EMA of measured prefill step seconds (used by interleave_itl_guard).
        self._prefill_bucket_time_ema: dict[int, float] = {}
        # Tokens a request gets from one decode step (1 without drafts), averaged.
        self._decode_tokens_ema: float | None = None
        # id(SchedulerOutput) -> (kind, time it was scheduled, prefill_bucket), until its output.
        self._pending_step_kinds: dict[int, tuple[str, float, int]] = {}
        self._subchunk_warned: bool = False
        self._last_output_time: float | None = None
        self._logged_decode_steps: int | None = None
        self._clock = time.monotonic
        # Optional control file (VLLM_NEURON_SCHEDULER_CONTROL_FILE) for
        # benchmark sweeps: the options above are read from it again
        # while the server runs, so one server start serves several settings.
        # Step times are then measured from the start, so that a target set
        # later has measurements at once.
        self._control_file = envs.VLLM_NEURON_SCHEDULER_CONTROL_FILE or None
        # Optional eviction / admission log (VLLM_NEURON_EVICTION_LOG, rank 0) and
        # per-step trace (VLLM_NEURON_STEP_TRACE). The two variables are read here and
        # never again; they are the start-up values of the control file's
        # eviction_log and step_trace keys, which switch each log on or off while
        # the server runs. _diag_requested: the path last asked for (the variable at
        # first), so that a re-read of the control file acts only on a change.
        # Hand the runner only the output tail of a request it does not hold
        # (VLLM_NEURON_TAIL_TOKEN_IDS); see _make_cached_request_data.
        self._tail_token_ids = envs.VLLM_NEURON_TAIL_TOKEN_IDS
        self._startup_diag = {
            "eviction_log": envs.VLLM_NEURON_EVICTION_LOG or "",
            "step_trace": envs.VLLM_NEURON_STEP_TRACE or "",
        }
        self._diag_requested = dict(self._startup_diag)
        self._eviction_rank = getattr(
            vllm_config.parallel_config, "data_parallel_rank", 0
        )
        self._eviction_block_size = block_size
        self._eviction_log = EvictionLog.from_env(
            envs.VLLM_NEURON_EVICTION_LOG,
            self._eviction_rank,
            lambda: self._clock(),
            block_size,
        )
        self._attach_eviction_log()
        # None when off: schedule() and update_from_output() then do one attribute test.
        self._step_trace = self._open_step_trace(self._startup_diag["step_trace"])
        self._control_checked_at: float | None = None
        self._control_mtime: int | None = None
        self._log_scheduler_options()

        if not self.kv_cache_overcommit and 0 < max_concurrent < self.max_num_seqs:
            logger.warning(
                "max_num_seqs (%d) exceeds worst-case KV cache capacity (%d "
                "concurrent requests at max_model_len=%d, assuming no prefix "
                "cache hits). Effective concurrency will be capped at %d to "
                "prevent KV cache exhaustion and request preemption. To "
                "increase concurrency, %s",
                self.max_num_seqs,
                max_concurrent,
                self.max_model_len,
                max_concurrent,
                _kv_capacity_guidance(),
            )

        logger.info("Initialized NeuronAsyncScheduler for Neuron platform")
        logger.info("Max prefills per batch: %d", self.max_prefills_per_batch)

        # Maps mm_hash -> encoder-cache locator dict, carrying the locator from
        # the worker's ModelRunnerOutput (read in update_from_output) to the
        # response (emitted in _free_request). See those methods.
        #
        # TODO(vLLM PR #40695): this map and the update_from_output / _free_request
        # overrides below are an interim shim. When #40695 (ec_transfer_params on
        # EngineCoreOutput + scheduler-driven ec_connector.request_finished) lands
        # in the pinned vLLM, delete all three and use the stock path.
        self._ec_locator_by_mm_hash: dict[str, dict] = {}

    def _set_scheduler_options(self, options: dict) -> None:
        """Validate and apply prefill_chunks_per_decode_step,
        decode_steps_per_prefill and decode_target_ms; raise ValueError and
        change nothing when one is out of range."""
        n = int(options["prefill_chunks_per_decode_step"])
        m = int(options["decode_steps_per_prefill"])
        target_ms = float(options["decode_target_ms"])
        if n < 0:
            raise ValueError(f"prefill_chunks_per_decode_step must be >= 0, got {n}")
        if m < 1:
            raise ValueError(f"decode_steps_per_prefill must be >= 1, got {m}")
        if not target_ms >= 0:
            raise ValueError(f"decode_target_ms must be >= 0, got {target_ms}")
        refresh_s = float(options.get("prefix_refresh_s", 0.0))
        order = str(options.get("waiting_order", "fcfs")).strip().lower()
        if order not in ("fcfs", "uncached_first", "aged_cost", "hit_first", "sruw_yield"):
            raise ValueError(
                "waiting_order must be fcfs, uncached_first, aged_cost, hit_first "
                f"or sruw_yield, got {order!r}"
            )
        skip_s = float(options.get("waiting_skip_s", 600.0))
        if not (skip_s >= 0 and math.isfinite(skip_s)):
            raise ValueError(f"waiting_skip_s must be >= 0 and finite, got {skip_s}")
        pass_tokens = int(options.get("prefill_pass_tokens", 0))
        if pass_tokens < 0:
            raise ValueError(f"prefill_pass_tokens must be >= 0, got {pass_tokens}")
        pass_debt_ratio = float(options.get("prefill_pass_debt_ratio", 1.0))
        if not (pass_debt_ratio > 0.0 and math.isfinite(pass_debt_ratio)):
            raise ValueError(
                f"prefill_pass_debt_ratio must be > 0 and finite, got {pass_debt_ratio}"
            )
        pass_max_wait_s = float(options.get("prefill_pass_max_wait_s", 0.0))
        if not (pass_max_wait_s >= 0.0 and math.isfinite(pass_max_wait_s)):
            raise ValueError(
                f"prefill_pass_max_wait_s must be >= 0 and finite, got {pass_max_wait_s}"
            )
        order_boost = float(options.get("waiting_order_boost", 1000.0))
        if not (order_boost > 0 and math.isfinite(order_boost)):
            raise ValueError(
                f"waiting_order_boost must be > 0 and finite, got {order_boost}"
            )
        order_age_s = float(options.get("waiting_order_age_s", 0.0))
        if not order_age_s >= 0:
            raise ValueError(f"waiting_order_age_s must be >= 0, got {order_age_s}")
        guard_s = float(options.get("ttft_guard_s", 0.0))
        guard_target_ms = float(options.get("ttft_guard_target_ms", 0.0))
        for key, value in (
            ("prefix_refresh_s", refresh_s),
            ("ttft_guard_s", guard_s),
            ("ttft_guard_target_ms", guard_target_ms),
        ):
            if not value >= 0:
                raise ValueError(f"{key} must be >= 0, got {value}")
        def _parse_bool_opt(key: str, default: bool = False) -> bool:
            raw = options.get(key, default)
            if isinstance(raw, bool):
                return raw
            if isinstance(raw, (int, float)) and raw in (0, 1):
                return bool(raw)
            sval = str(raw).strip().lower()
            if sval in ("1", "true", "yes", "on"):
                return True
            if sval in ("0", "false", "no", "off", ""):
                return False
            raise ValueError(
                f"{key} must be boolean (0/1/true/false), got {raw!r}"
            )

        itl_guard = _parse_bool_opt("interleave_itl_guard", False)
        itl_subchunk_guard = _parse_bool_opt("interleave_subchunk_guard", False)
        waiting_fit_first = _parse_bool_opt("waiting_fit_first", False)
        prioritize_kv_holding = _parse_bool_opt(
            "prioritize_completed_kv_holding", False
        )
        interleave_elastic_tiers = _parse_bool_opt("interleave_elastic_tiers", False)
        adm_itl_margin_ms = float(options.get("decode_admission_itl_margin_ms", 0.0))
        if not (adm_itl_margin_ms >= 0.0 and math.isfinite(adm_itl_margin_ms)):
            raise ValueError(
                f"decode_admission_itl_margin_ms must be >= 0 and finite, got {adm_itl_margin_ms}"
            )
        adm_itl_min_seqs = int(options.get("decode_admission_itl_min_seqs", 8))
        if adm_itl_min_seqs < 1:
            raise ValueError(
                f"decode_admission_itl_min_seqs must be >= 1, got {adm_itl_min_seqs}"
            )
        itl_guard_osl = int(options.get("interleave_itl_guard_osl", 200))
        if itl_guard_osl < 1:
            raise ValueError(
                f"interleave_itl_guard_osl must be >= 1, got {itl_guard_osl}"
            )
        itl_max_steps = int(options.get("interleave_max_decode_steps", 24))
        if itl_guard:
            if itl_max_steps < m:
                raise ValueError(
                    f"interleave_max_decode_steps ({itl_max_steps}) must be >= "
                    f"decode_steps_per_prefill ({m})"
                )
        else:
            itl_max_steps = max(itl_max_steps, m)
        itl_subchunk = int(options.get("interleave_subchunk_tokens", 0))
        if itl_subchunk < 0:
            raise ValueError(
                f"interleave_subchunk_tokens must be >= 0, got {itl_subchunk}"
            )
        dcp_stride = getattr(self, "_dcp_stride", 1)
        if itl_subchunk > 0 and dcp_stride > 1 and itl_subchunk % dcp_stride != 0:
            raise ValueError(
                f"interleave_subchunk_tokens ({itl_subchunk}) must be a multiple of "
                f"DCP stride ({dcp_stride})"
            )
        itl_min_conc = int(options.get("interleave_min_decode_concurrency", 1))
        if itl_min_conc < 1:
            raise ValueError(
                f"interleave_min_decode_concurrency must be >= 1, got {itl_min_conc}"
            )
        self.prefill_chunks_per_decode_step = n
        self.decode_steps_per_prefill = m
        self.decode_target_s = target_ms / 1e3
        self.prefix_refresh_s = refresh_s
        self.ttft_guard_s = guard_s
        self.ttft_guard_target_s = guard_target_ms / 1e3
        self.waiting_order = order
        self.waiting_order_age_s = order_age_s
        self.waiting_order_boost = order_boost
        self.waiting_skip_s = skip_s
        self.prefill_pass_tokens = pass_tokens
        self.prefill_pass_debt_ratio = pass_debt_ratio
        self.prefill_pass_max_wait_s = pass_max_wait_s
        self.interleave_itl_guard = itl_guard
        self.interleave_itl_guard_osl = itl_guard_osl
        self.interleave_max_decode_steps = itl_max_steps
        self.interleave_subchunk_tokens = itl_subchunk
        self.interleave_min_decode_concurrency = itl_min_conc
        self.interleave_subchunk_guard = itl_subchunk_guard
        self.waiting_fit_first = waiting_fit_first
        self.prioritize_completed_kv_holding = prioritize_kv_holding
        self.interleave_elastic_tiers = interleave_elastic_tiers
        self.decode_admission_itl_margin_s = adm_itl_margin_ms / 1e3
        self.decode_admission_itl_min_seqs = adm_itl_min_seqs
        self._interleave_subchunk_latch: tuple[int, int] | None = None

    def _log_scheduler_options(self) -> None:
        if self.prefill_chunks_per_decode_step:
            logger.info(
                "Decode steps after every %d prefill chunk step(s) while a prefill "
                "is in progress (prefill_chunks_per_decode_step): %d per turn "
                "(decode_steps_per_prefill)%s.",
                self.prefill_chunks_per_decode_step,
                self.decode_steps_per_prefill,
                (
                    f", more when needed to keep {self.decode_target_s * 1e3:.0f} "
                    "ms per token (decode_target_ms)"
                    if self.decode_target_s
                    else ""
                ),
            )
        elif self._control_file:
            logger.info("Decode steps between prefill chunks: off.")
        if self.prefill_pass_tokens:
            logger.info(
                "Waiting requests with at most %d uncached prompt tokens may pass a "
                "longer prefill (prefill_pass_tokens).",
                self.prefill_pass_tokens,
            )
        if self.prefix_refresh_s:
            logger.info(
                "Waiting requests' cached prefixes moved to the MRU end of the "
                "free queue every %g s (prefix_refresh_s).",
                self.prefix_refresh_s,
            )
        if self.waiting_order == "aged_cost":
            logger.info(
                "Waiting requests ordered aged_cost when a prefill may start: "
                "waiting_order=aged_cost boost=%g tok/s (uncached tokens minus "
                "boost x seconds waited).",
                self.waiting_order_boost,
            )
            if self.waiting_order_age_s:
                logger.info(
                    "waiting_order_age_s=%g is not used with aged_cost.",
                    self.waiting_order_age_s,
                )
        elif self.waiting_order == "hit_first":
            logger.info(
                "Waiting requests ordered hit_first when a prefill may start: deepest "
                "cached prefix first%s; a request the KV cache refused is passed by "
                "others for at most %g s (waiting_skip_s).",
                f", after those waiting {self.waiting_order_age_s:g} s or more"
                if self.waiting_order_age_s
                else "",
                self.waiting_skip_s,
            )
        elif self.waiting_order != "fcfs":
            logger.info(
                "Waiting requests ordered %s when a prefill may start%s.",
                self.waiting_order,
                f", after those waiting {self.waiting_order_age_s:g} s or more"
                if self.waiting_order_age_s
                else "",
            )
        if self.ttft_guard_s:
            logger.info(
                "TTFT guard: while a request has waited %g s or more, decode turns "
                "use %s (ttft_guard_s, ttft_guard_target_ms).",
                self.ttft_guard_s,
                f"{self.ttft_guard_target_s * 1e3:g} ms per token"
                if self.ttft_guard_target_s
                else "decode_steps_per_prefill",
            )

    def _measures_step_times(self) -> bool:
        return bool(
            self.decode_target_s
            or self.ttft_guard_target_s
            or self._control_file
            or getattr(self, "interleave_itl_guard", False)
            or (self._rows_graphs and dspark_rows.is_confidence_adaptive_enabled())
        )

    def _track_waiting(self) -> None:
        """Remember when each waiting request that has not started was first
        seen; drop the ones that left. Kept under every waiting_order, so that
        a control-file flip to aged_cost finds the waits already counted."""
        now = self._clock()
        seen = self._waiting_seen
        self._waiting_seen = {
            req.request_id: seen.get(req.request_id, now)
            for req in self.waiting
            if req.num_computed_tokens == 0
        }

    def _update_ttft_guard(self) -> None:
        """ttft_guard_s: track when each waiting request was first seen and
        switch the guard on while the oldest has waited ttft_guard_s or more."""
        self._track_waiting()
        now = self._clock()
        if not self.ttft_guard_s:
            self._ttft_guard_on = False
            return
        oldest = min(self._waiting_seen.values(), default=now)
        on = now - oldest >= self.ttft_guard_s
        if on != self._ttft_guard_on:
            self._ttft_guard_on = on
            logger.info(
                "TTFT guard %s: oldest waiting request %.0f s, %d waiting.",
                "on" if on else "off",
                now - oldest,
                len(self._waiting_seen),
            )

    def _attach_eviction_log(self) -> None:
        """Wrap the block pool of the current KV cache manager for the eviction
        log. Does nothing when the log is off."""
        if self._eviction_log is not None:
            self._run_optional(
                "eviction_log",
                lambda: self._eviction_log.attach(
                    getattr(self.kv_cache_manager, "block_pool", None)
                ),
            )

    def _lookup_enabled(self, req) -> bool:
        """Whether get_computed_blocks would read the prefix cache for req."""
        manager = self.kv_cache_manager
        if not getattr(manager, "enable_caching", False):
            return False
        return not getattr(req, "skip_reading_prefix_cache", False)

    def _host_hit_tokens(self, req, hbm_hit_tokens: int) -> int:
        """Tokens of req that a host-tier load would supply past its HBM hit.

        Asks each KV connector (or MultiConnector child) that has ``peek_host_hit``;
        it reads the host index and changes no state. 0 without such a connector.
        Used only to order the waiting queue: the base scheduler still asks the
        connector for the real hit at admission, so output does not change.
        """
        if self.connector is None:
            return 0
        children = getattr(self.connector, "_connectors", None) or [self.connector]
        total = 0
        for child in children:
            peek = getattr(child, "peek_host_hit", None)
            if callable(peek):
                total += int(peek(req, hbm_hit_tokens) or 0)
        return min(total, max(req.num_prompt_tokens - hbm_hit_tokens, 0))

    def _run_optional(self, name: str, fn) -> None:
        """Run one of the optional TTFT features. If it raises, log it once and
        turn the feature off for the rest of the run instead of failing the
        engine step."""
        if name in self._optional_failed:
            return
        try:
            fn()
        except Exception:
            self._optional_failed.add(name)
            logger.exception(
                "%s failed and is switched off for the rest of this run.", name
            )

    def _order_waiting(self) -> None:
        """waiting_order uncached_first / aged_cost: when no prefill is in
        progress (a new one may start this step), put the waiting requests that
        have not started in order. uncached_first: by uncached prompt tokens,
        after any request waiting waiting_order_age_s or more (oldest first).
        aged_cost: by uncached tokens minus waiting_order_boost x seconds
        waited. Requests that have started or been preempted, grammar waiters and deferred requests keep their
        place at the front. A request's uncached count is its prompt minus its
        HBM prefix hit minus the host-tier hit past it (``peek_host_hit`` of the
        KV connector, when there is one). It is looked up at most every 5 s (one
        lookup walks its block hashes)."""
        if self._eviction_log is not None:
            # Flags of an earlier pass are stale once this step skips the pass.
            self._eviction_log.note_waiting_order({})
        if self.waiting_order == "fcfs" or len(self.waiting) < 2:
            return
        if self.has_prefill_in_running:
            return
        if self.waiting_order in ("hit_first", "sruw_yield"):
            self._order_hit_first()
            return
        manager = self.kv_cache_manager
        now = self._clock()
        fixed, movable = [], []
        for req in self.waiting:
            if (
                req.num_computed_tokens == 0
                and req.num_preemptions == 0
                and not self._is_structured_output_grammar_waiter(req)
                and req not in self.deferred_waiting
            ):
                movable.append(req)
            else:
                fixed.append(req)
        if len(movable) < 2:
            return
        if "ttft_guard" in self._optional_failed:
            # The waits are normally kept by _update_ttft_guard; without it
            # they would stay empty and aged_cost would never age.
            self._track_waiting()
        cache = self._uncached_tokens
        live = {}
        for req in movable:
            entry = cache.get(req.request_id)
            if entry is None or now - entry[1] >= 5.0:
                hit_tokens = 0
                if self._lookup_enabled(req) and req.block_hashes:
                    hit_tokens = manager.coordinator.find_longest_cache_hit(
                        req.block_hashes, req.num_tokens - 1
                    )[1]
                    # A host-tier hit past the HBM hit is not computed either.
                    hit_tokens += self._host_hit_tokens(req, hit_tokens)
                entry = (req.num_prompt_tokens - hit_tokens, now)
            live[req.request_id] = entry
        self._uncached_tokens = live
        age = self.waiting_order_age_s
        boost = self.waiting_order_boost
        aged_cost = self.waiting_order == "aged_cost"
        seen = self._waiting_seen

        def key(req):
            waited = now - seen.get(req.request_id, now)
            if aged_cost:
                return live[req.request_id][0] - boost * waited
            if age and waited >= age:
                return (0, -waited)
            return (1, live[req.request_id][0])

        movable.sort(key=key)  # stable: FCFS among equals
        self.waiting.clear()
        self.waiting.extend(fixed + movable)
        if self._eviction_log is not None:
            self._eviction_log.note_waiting_order(
                {
                    req.request_id: bool(
                        0
                        < live[req.request_id][0]
                        <= boost * (now - seen.get(req.request_id, now))
                        if aged_cost
                        else age and now - seen.get(req.request_id, now) >= age
                    )
                    for req in movable
                }
            )

    def _hit_first_eligible(self, req) -> bool:
        """Whether hit_first may move req: not started, not preempted, no grammar
        wait and not deferred (the same requests the other orders move)."""
        return (
            req.num_computed_tokens == 0
            and req.num_preemptions == 0
            and not self._is_structured_output_grammar_waiter(req)
            and req not in self.deferred_waiting
        )

    def _connector_children(self) -> list:
        if self.connector is None:
            return []
        return getattr(self.connector, "_connectors", None) or [self.connector]

    def _hit_cache_version(self) -> tuple[int, int]:
        """(HBM prefix cache version, host tier version): changes when the
        contents of either cache change. Attaches the counter to the current
        block pools, so a replaced KV cache manager is followed."""
        self._cache_version.attach_manager(self.kv_cache_manager)
        host = 0
        for child in self._connector_children():
            host += int(getattr(child, "host_cache_version", 0) or 0)
        return (self._cache_version.value, host)

    def _prefix_hit_pair(self, req) -> tuple[int, int]:
        """Return ``(total_hit_tokens, hbm_hit_tokens)`` for ``req`` in a single lookup."""
        self.hit_first_lookups += 1
        if not (self._lookup_enabled(req) and req.block_hashes):
            return (0, 0)
        hbm = int(
            self.kv_cache_manager.coordinator.find_longest_cache_hit(
                req.block_hashes, req.num_tokens - 1
            )[1]
        )
        return (hbm + self._host_hit_tokens(req, hbm), hbm)

    def _prefix_hit_tokens(self, req) -> int:
        """Prompt tokens of req that are cached: the HBM prefix hit plus the
        host-tier hit past it."""
        return self._prefix_hit_pair(req)[0]

    def _fit_first_pool_geometry(
        self,
    ) -> tuple[int, list[int], int, list[tuple[int, int]]]:
        """Return ``(free_global, global_group_tok_per_blk, free_sliding, sliding_groups)``.

        Subtracts ``watermark_blocks`` from ``free_global``, unwraps
        ``UniformTypeKVCacheSpecs`` wrappers, respects ``dcp_sharded``, and collects
        every global and sliding-window group (e.g. Ergo's 3 sliding-window groups)
        so hybrid models compute exact per-pool block needs without extra cache lookups.
        """
        manager = getattr(self, "kv_cache_manager", None)
        if manager is None:
            return (0, [1], 0, [])
        free_pools = self._free_kv_blocks()
        watermark = int(getattr(manager, "watermark_blocks", 0) or 0)
        free_global = max(0, int(free_pools[0]) - watermark) if free_pools else 0

        dcp_stride = max(1, int(getattr(self, "_dcp_stride", 1) or 1))
        cache_cfg = getattr(getattr(self, "vllm_config", None), "cache_config", None)
        base_bs = max(1, int(getattr(cache_cfg, "block_size", 16) or 16))
        dcp_size = max(
            1,
            int(
                getattr(
                    getattr(getattr(self, "vllm_config", None), "parallel_config", None),
                    "decode_context_parallel_size",
                    1,
                )
                or 1
            ),
        )
        global_groups: list[int] = []
        sliding_groups: list[tuple[int, int]] = []

        kv_cfg = getattr(self, "kv_cache_config", None)
        groups = getattr(kv_cfg, "kv_cache_groups", None) or ()
        for g in groups:
            spec = getattr(g, "kv_cache_spec", None)
            if spec is None:
                continue
            inner_map = getattr(spec, "kv_cache_specs", None)
            if isinstance(inner_map, dict) and inner_map:
                spec = next(iter(inner_map.values()))
            bs = int(getattr(spec, "block_size", 0) or 0)
            sw = int(getattr(spec, "sliding_window", 0) or 0)
            if sw > 0:
                sharded = bool(getattr(spec, "dcp_sharded", False))
                s_tok = max(1, (bs or base_bs) * (dcp_size if sharded else 1))
                sliding_groups.append((sw, s_tok))
            elif bs > 0:
                sharded = bool(getattr(spec, "dcp_sharded", True))
                g_tok = max(1, bs * (dcp_size if sharded else 1))
                global_groups.append(g_tok)

        if not global_groups:
            global_groups.append(max(1, base_bs * dcp_size, dcp_stride))

        coordinator = getattr(manager, "coordinator", None)
        sliding_pool = getattr(coordinator, "sliding_pool", None)
        free_sliding = (
            max(0, int(free_pools[-1])) if (sliding_pool is not None and len(free_pools) > 1) else -1
        )
        return (free_global, global_groups, free_sliding, sliding_groups)

    def _within_skip(self, req, now: float) -> bool:
        """Whether req has waited less than waiting_skip_s: others may still
        pass it when the KV cache refuses it."""
        waited = now - self._waiting_seen.get(req.request_id, now)
        return self.waiting_skip_s > 0 and waited < self.waiting_skip_s

    def _refusal_unmet(self, rid: str) -> bool:
        """Whether the free blocks are still fewer than the refusal of rid needed."""
        need = self._skip_needs.get(rid)
        if need is None:
            return False
        return any(free < n for free, n in zip(self._free_kv_blocks(), need))

    def _another_may_pass(self, refused: Request) -> bool:
        """waiting_order hit_first: whether the KV cache refused ``refused``, it is
        within waiting_skip_s and another waiting request has not been refused
        for blocks that are still missing. Then the next step tries that one."""
        if (
            not self._hit_first_eligible(refused)
            or not self._within_skip(refused, self._clock())
        ):
            return False
        for queue in (self.waiting, self.holdback_queue):
            for req in queue:
                if (
                    req is not refused
                    and self._hit_first_eligible(req)
                    and not self._refusal_unmet(req.request_id)
                ):
                    return True
        return False

    def _order_hit_first(self) -> None:
        """waiting_order hit_first: put the waiting requests that have not started
        in order of the deepest cached prefix (HBM plus host tier), arrival order
        among equals. Requests waiting waiting_order_age_s or more go first, in the
        same order among themselves; those waiting twice that go before them, oldest
        first, so that hits arriving later cannot keep a cold request waiting. A request the KV cache refused, still within
        waiting_skip_s and with the missing blocks still missing, goes last, so
        others pass it; after waiting_skip_s it keeps its place and nothing is
        tried behind it. A request's prefix lookup is kept until the cache version
        changes, and then for ``HIT_LOOKUP_KEEP_S`` at most: under load every step
        stores or evicts a block, and one lookup walks the whole prompt's hashes."""
        fixed, movable = [], []
        for req in self.waiting:
            (movable if self._hit_first_eligible(req) else fixed).append(req)
        waiting_ids = {req.request_id for req in self.waiting}
        self._skip_needs = {
            rid: need for rid, need in self._skip_needs.items() if rid in waiting_ids
        }
        fit_deferred = getattr(self, "_fit_deferred", None)
        if fit_deferred is None:
            fit_deferred = self._fit_deferred = set()
        else:
            fit_deferred.intersection_update(waiting_ids)
        if "ttft_guard" in self._optional_failed:
            self._track_waiting()
        if len(movable) < 2:
            self._hit_memo = {}
            fit_deferred.clear()
            return
        now = self._clock()
        version = self._hit_cache_version()
        live: dict[str, tuple[int, int, tuple[int, int], float]] = {}
        for req in movable:
            entry = self._hit_memo.get(req.request_id)
            if (
                entry is None
                or len(entry) != 4
                or (entry[2] != version and now - entry[3] >= HIT_LOOKUP_KEEP_S)
            ):
                total_hit, hbm_hit = self._prefix_hit_pair(req)
                entry = (total_hit, hbm_hit, version, now)
            live[req.request_id] = entry
        self._hit_memo = live
        age = self.waiting_order_age_s
        seen = self._waiting_seen
        arrival = self._arrival
        last = len(arrival) + 1
        passed = set()
        for req in movable:
            rid = req.request_id
            if rid in self._skip_needs:
                if not self._refusal_unmet(rid):
                    del self._skip_needs[rid]
                elif self._within_skip(req, now):
                    passed.add(rid)

        fit_first = bool(getattr(self, "waiting_fit_first", False))
        fit_unfit: set[str] = set()
        if fit_first:
            (
                free_global,
                global_groups,
                free_sliding,
                sliding_groups,
            ) = self._fit_first_pool_geometry()
            fit_skip_cap = min(self.waiting_skip_s, 2 * age) if age > 0 else self.waiting_skip_s
            for req in movable:
                rid = req.request_id
                if rid in passed:
                    continue
                waited = now - seen.get(rid, now)
                # Respect the 2 * waiting_order_age_s starvation ceiling and waiting_skip_s.
                if (age and waited >= 2 * age) or not (
                    fit_skip_cap > 0 and waited < fit_skip_cap
                ):
                    continue
                prompt_len = int(req.num_prompt_tokens)
                hbm_hit = live[rid][1]
                uncached_hbm = max(0, prompt_len - hbm_hit)
                need_global = (
                    sum((uncached_hbm + g_tok - 1) // g_tok for g_tok in global_groups)
                    if uncached_hbm > 0
                    else 0
                )
                need_sliding = 0
                if sliding_groups and prompt_len > 0:
                    for sw, s_tok in sliding_groups:
                        sw_tokens = min(prompt_len, sw)
                        if sw_tokens > 0:
                            need_sliding += (sw_tokens + s_tok - 1) // s_tok
                if free_sliding >= 0:
                    unfit = (need_global > free_global) or (need_sliding > free_sliding)
                else:
                    # Unified single pool (KV_SPLIT_POOL=0): sliding groups draw from free_global.
                    unfit = (need_global + need_sliding) > free_global
                if unfit:
                    fit_unfit.add(rid)
        fit_deferred.clear()
        fit_deferred.update(fit_unfit)

        sruw_yield = self.waiting_order == "sruw_yield"
        chunk_sz = max(
            1,
            int(
                getattr(
                    getattr(self, "scheduler_config", None),
                    "max_num_batched_tokens",
                    2048,
                )
                or 2048
            ),
        )

        def _prio(req) -> tuple[float, int]:
            rid = req.request_id
            total_hit = live[rid][0]
            if not sruw_yield:
                return (float(-total_hit), 0)
            prompt_len = max(1, int(req.num_prompt_tokens))
            uncached = max(1, prompt_len - total_hit)
            chunks_needed = max(1, (uncached + chunk_sz - 1) // chunk_sz)
            # SRUW-Yield: maximize prompt_len / chunks_needed**1.25 so high-hit 1-chunk
            # requests lead (deepest prompt first -> max tok/s/chip) while short prompts
            # always beat long cold prompts (zero HOL blocking).
            score = float(prompt_len) / (float(chunks_needed) ** 1.25)
            return (-score, uncached)

        def key(req):
            rid = req.request_id
            if rid in passed:
                return (5, (0.0, 0), arrival.get(rid, last))
            waited = now - seen.get(rid, now)
            if age and waited >= 2 * age:
                # Oldest first: a request that hits keep passing cannot wait longer.
                return (0, (0.0, 0), arrival.get(rid, last))
            if rid in fit_unfit:
                # Proactively demote prompts whose HBM block need exceeds current free
                # blocks behind fitting requests while preserving tier-1 aging among
                # unfit requests and keeping them ahead of refused requests.
                return (
                    3 if age and waited >= age else 4,
                    _prio(req),
                    arrival.get(rid, last),
                )
            return (
                1 if age and waited >= age else 2,
                _prio(req),
                arrival.get(rid, last),
            )

        movable.sort(key=key)
        self.waiting.clear()
        self.waiting.extend(fixed + movable)
        if self._eviction_log is not None:
            self._eviction_log.note_waiting_order(
                {
                    req.request_id: bool(age and now - seen.get(req.request_id, now) >= age)
                    for req in movable
                }
            )

    def _pool_needs(self, count_blocks) -> tuple[int, ...]:
        """Blocks of each pool for one ``get_num_blocks_to_allocate`` call, in the
        order of ``_free_kv_blocks()``. With the split KV pool the coordinator keeps
        the need of each pool; its count alone is a sentinel when the sliding pool
        is short."""
        count = count_blocks()
        coordinator = self.kv_cache_manager.coordinator
        if getattr(coordinator, "sliding_pool", None) is not None:
            return tuple(coordinator.last_pool_need)
        return (count,)

    def _pass_eligible(self, req) -> bool:
        """Whether a request in ``waiting`` may pass a long prompt: one that
        hit_first may move, or one whose connector lookup was deferred and would
        not be deferred again."""
        if req.lora_request is not None:
            return False
        if req not in self.deferred_waiting:
            return self._hit_first_eligible(req)
        return (
            req.status == RequestStatus.WAITING
            and req.num_computed_tokens == 0
            and req.num_preemptions == 0
            and not any(
                deferred(req.request_id)
                for deferred in self._connector_lookup_deferred()
            )
        )

    def _fits_beside(self, long_prefill: Request, need: tuple[int, ...]) -> bool:
        """Whether the free blocks of each pool hold ``need``, the rest of the long
        prompt and one block more for each running request, which decodes on."""
        rest = self._pool_needs(lambda: self._request_remaining_blocks(long_prefill))
        spare = len(self.running)
        return all(
            free >= a + b + spare
            for free, a, b in zip(self._free_kv_blocks(), rest, need)
        )

    def _pass_candidate(self, long_prefill: Request) -> Request | None:
        """The request that may pass ``long_prefill`` now: at most
        prefill_pass_tokens uncached prompt tokens, fewer than the long prompt has
        left, and the free KV blocks hold it and the rest of the long prompt (so
        that the long prompt is not preempted for it).

        A request with a host-tier hit passes twice: first the base scheduler
        starts its load, with no tokens, and parks it in ``kv_holding_waiting``;
        once the load is done it has its last chunk to run. Such a request holds KV
        blocks, so it goes before the longest waiting one. A prefix lookup is kept
        for ``HIT_LOOKUP_KEEP_S``; the chosen request is looked up again."""
        now = self._clock()
        left = self._prefill_end(long_prefill) - long_prefill.num_computed_tokens
        limit = min(self.prefill_pass_tokens, left - 1)
        for req in self._admissible_deferred_waiters([]):
            if (
                req.lora_request is None
                and self._prefill_end(req) - req.num_computed_tokens <= limit
                and self._kv_in_use() < self._max_kv_concurrent
                and self._fits_beside(
                    long_prefill,
                    self._pool_needs(
                        lambda req=req: self._request_remaining_blocks(req)
                    ),
                )
            ):
                return req
        loading = len(self.kv_holding_waiting)
        if (
            self._kv_in_use_for_admission() >= self._max_kv_concurrent
            or len(self.running) + loading >= self.max_num_active_reqs
        ):
            return self._no_pass("no free seat")
        if self._decode_admission_itl_governor_blocks():
            return self._no_pass("decode ITL governor")
        memo = {}
        found = None
        for req in self.waiting:
            if not self._pass_eligible(req):
                continue
            entry = self._pass_memo.get(req.request_id)
            if entry is None or now - entry[1] >= HIT_LOOKUP_KEEP_S:
                entry = (req.num_prompt_tokens - self._prefix_hit_tokens(req), now)
            memo[req.request_id] = entry
            if entry[0] <= limit and not self._refusal_unmet(req.request_id):
                if found is None or self._arrival_of(req) < self._arrival_of(found):
                    found = req
        self._pass_memo = memo
        if found is None:
            return self._no_pass("no nearly cached request")
        coordinator = self.kv_cache_manager.coordinator
        blocks, hbm = self.kv_cache_manager.empty_kv_cache_blocks.blocks, 0
        if self._lookup_enabled(found) and found.block_hashes:
            blocks, hbm = coordinator.find_longest_cache_hit(
                found.block_hashes, found.num_tokens - 1
            )[:2]
        cached = hbm + self._host_hit_tokens(found, hbm)
        uncached = found.num_prompt_tokens - cached
        memo[found.request_id] = (uncached, now)
        if uncached > limit:
            return self._no_pass("hit gone")
        num_tokens = min(found.num_tokens, self.max_model_len)
        need = self._pool_needs(
            lambda: coordinator.get_num_blocks_to_allocate(
                request_id=found.request_id,
                num_tokens=num_tokens,
                new_computed_blocks=blocks,
                num_encoder_tokens=0,
                total_computed_tokens=cached,
                num_local_computed_tokens=hbm,
                num_tokens_main_model=num_tokens,
                apply_admission_cap=True,
                prefill_end=max(found.num_prompt_tokens, found.num_tokens - 1),
            )
        )
        if not self._fits_beside(long_prefill, need):
            return self._no_pass("too few free KV blocks")
        return found

    def _no_pass(self, reason: str) -> None:
        """Count why nothing passed a long prompt in this step; the counts go to the
        log once a minute while prompts wait behind one."""
        self.prefill_pass_refusals[reason] = (
            self.prefill_pass_refusals.get(reason, 0) + 1
        )
        now = self._clock()
        if self._pass_logged_at is None or now - self._pass_logged_at >= 60.0:
            self._pass_logged_at = now
            logger.info(
                "prefill_pass_tokens: %d request(s) passed a long prompt so far; "
                "steps without a pass, by reason: %s",
                self.prefill_passes,
                self.prefill_pass_refusals,
            )

    def _arrival_of(self, req) -> int:
        return self._arrival.get(req.request_id, len(self._arrival) + 1)

    def _set_long_prefill_aside(self) -> Request | None:
        """prefill_pass_tokens: let a nearly cached request run between the chunks
        of a long prompt.

        One prompt with hundreds of thousands of uncached tokens takes every prefill
        chunk for minutes, and a request whose prompt is cached but for one chunk
        waits behind it. With prefill_pass_tokens > 0 such a request (see
        ``_pass_candidate``) starts while the long prompt is in progress: the long
        one leaves ``self.running`` for this call, as the decodes do in a prefill
        step, so a batch still holds one prefill. The passing request runs to the end
        of its prompt, then the long prompt gets as many chunks as it gave up before
        the next request may pass: it keeps at least half of the chunks.

        Returns:
            The request taken out of ``self.running`` (the caller puts it back), or
            None.
        """
        self._pass_only = None
        if self._pack > 1 or not (self.prefill_pass_tokens or self._passing):
            return None
        prefills = [
            req
            for req in self.running
            if self._is_prefill_request(req)
            and not self._is_bench_last_token_recompute(req)
        ]
        if len(prefills) == 2:
            # A passing request needs another chunk: the shorter of the two runs.
            aside = max(
                prefills, key=lambda r: self._prefill_end(r) - r.num_computed_tokens
            )
            self.running.remove(aside)
            return aside
        self._passing = False
        first_passed = getattr(self, "_long_prefill_first_passed_at", None)
        if first_passed is None:
            first_passed = self._long_prefill_first_passed_at = {}
        if len(prefills) != 1:
            self._pass_debt = 0.0
            first_passed.clear()
            return None
        long_prefill = prefills[0]
        if first_passed:
            for stale_id in [k for k in first_passed if k != long_prefill.request_id]:
                first_passed.pop(stale_id, None)
        if (
            not self.prefill_pass_tokens
            or self._pass_debt >= 1.0 - 1e-9
            or not (self.waiting or self.kv_holding_waiting)
            or self.pause_state != PauseState.UNPAUSED
            or long_prefill.lora_request is not None
        ):
            return None
        max_wait_s = float(getattr(self, "prefill_pass_max_wait_s", 0.0) or 0.0)
        if max_wait_s > 0.0:
            first_at = first_passed.get(long_prefill.request_id)
            if first_at is not None and (self._clock() - first_at) >= max_wait_s:
                return self._no_pass("long prefill max wait")
        if self.at_capacity:
            return self._no_pass("no free seat")
        if any(self._is_structured_output_grammar_waiter(r) for r in self.waiting):
            return self._no_pass("a grammar request waits")
        if (
            self.prefill_chunks_per_decode_step
            and self._prefill_steps_since_decode >= self.prefill_chunks_per_decode_step
            and len(self.running) > 1
        ):
            return None  # the decodes' turn
        candidate = self._pass_candidate(long_prefill)
        if candidate is None:
            return None
        first_passed.setdefault(long_prefill.request_id, self._clock())
        if candidate in self.waiting:
            self.waiting.remove(candidate)
            self.waiting.appendleft(candidate)
        self._pass_only = candidate
        self.running.remove(long_prefill)
        return long_prefill

    def _hide_from_pass(self) -> tuple[list[Request], list[Request]]:
        """Leave only the request chosen to pass a long prompt to the base scheduler.

        The base takes finished loads before ``waiting`` and scans both in order,
        so a deferred request could take the place of the chosen one. Loads in
        progress stay: the base only looks at them.

        Returns:
            The finished loads and the waiting requests taken out, for
            ``_restore_after_pass``.
        """
        chosen = self._pass_only
        loaded = [r for r in self._admissible_deferred_waiters([]) if r is not chosen]
        for req in loaded:
            self.kv_holding_waiting.remove(req)
        others = [r for r in self.waiting if r is not chosen]
        for req in others:
            self.waiting.remove(req)
        return loaded, others

    def _restore_after_pass(self, hidden: tuple[list, list]) -> None:
        loaded, others = hidden
        self.kv_holding_waiting.extendleft(reversed(loaded))
        self.waiting.extend(others)

    def _note_pass(self, aside: Request | None, scheduled: dict) -> None:
        """After a prefill step: count the chunks of passing requests (the debt to
        the long prompt) and take off the ones the long prompt has had since."""
        if aside is None:
            if self._pass_debt > 0.0 and scheduled:
                self._pass_debt = max(0.0, float(self._pass_debt) - 1.0)
            return
        ratio = float(getattr(self, "prefill_pass_debt_ratio", 1.0) or 1.0)
        self._pass_debt = float(self._pass_debt) + ratio  # also when the KV cache refused the request after all
        if scheduled and not self._passing:
            self._passing = True
            self.prefill_passes += 1
            logger.log(
                logging.INFO if self.prefill_passes == 1 else logging.DEBUG,
                "Request %s passes the prefill of %s, which has %d prompt tokens "
                "left (prefill_pass_tokens=%d).",
                next(iter(scheduled)),
                aside.request_id,
                self._prefill_end(aside) - aside.num_computed_tokens,
                self.prefill_pass_tokens,
            )

    def _protect_hit_paths(self) -> None:
        """waiting_order hit_first: keep the cached blocks on the hit path of the
        request that starts next, and of the requests that were refused and may be
        passed, out of LRU eviction: they move to the MRU end of the free queue (the
        next request last). The host chunks of the same hit are marked recently
        used in the host tier. Nothing is held, the free count does not change.
        Skipped while neither the waiting requests, the cache contents nor the
        free count changed since the last pass, and for ``HIT_PROTECT_EVERY_S``
        after a pass for the same requests: the blocks sit at the far end of the
        free queue, which takes many steps to turn over."""
        if self.waiting_order not in ("hit_first", "sruw_yield") or not self.waiting:
            return
        manager = self.kv_cache_manager
        if not getattr(manager, "enable_caching", False):
            return
        eligible = [req for req in self.waiting if self._hit_first_eligible(req)]
        if not eligible:
            return
        fit_deferred = getattr(self, "_fit_deferred", ())
        want = [eligible[0]] + [
            req
            for req in eligible[1:]
            if req.request_id in self._skip_needs or req.request_id in fit_deferred
        ]
        pool = manager.block_pool
        coordinator = getattr(manager, "coordinator", None)
        sliding_pool = getattr(coordinator, "sliding_pool", None)
        sliding_fbq = getattr(sliding_pool, "free_block_queue", None)
        stamp = (
            tuple(req.request_id for req in want),
            self._hit_cache_version(),
            pool.free_block_queue.num_free_blocks,
            sliding_fbq.num_free_blocks if sliding_fbq is not None else None,
        )
        if stamp == self._protected:
            return
        now = self._clock()
        if (
            self._protected is not None
            and stamp[0] == self._protected[0]
            and now - self._protected_at < HIT_PROTECT_EVERY_S
        ):
            return
        hits = []
        touchers = [
            touch
            for touch in (
                getattr(child, "touch_host_hit", None)
                for child in self._connector_children()
            )
            if callable(touch)
        ]
        for req in want:
            if not (self._lookup_enabled(req) and req.block_hashes):
                continue
            blocks, hbm_tokens = manager.coordinator.find_longest_cache_hit(
                req.block_hashes, req.num_tokens - 1
            )[:2]
            hits.append(blocks)
            for touch in touchers:
                touch(req, hbm_tokens)
        group_pools = [
            getattr(sub, "block_pool", None)
            for sub in getattr(coordinator, "single_type_managers", ()) or ()
        ] or None
        self.hit_first_blocks_protected += move_hit_blocks_to_mru(
            pool, hits, group_pools=group_pools
        )
        self._protected = stamp
        self._protected_at = now

    def _refresh_waiting_prefixes(self) -> None:
        """prefix_refresh_s: move the free cached blocks of every waiting
        request's prompt prefix to the MRU end of the free queue, the request at
        the head of the queue last (it is evicted last). Within a request the
        first block goes last, as vLLM frees a request's blocks."""
        if not self.prefix_refresh_s or not self.waiting:
            return
        now = self._clock()
        if (
            self._prefix_refreshed_at is not None
            and now - self._prefix_refreshed_at < self.prefix_refresh_s
        ):
            return
        self._prefix_refreshed_at = now
        manager = self.kv_cache_manager
        if not getattr(manager, "enable_caching", False):
            return
        started = time.perf_counter()
        pool = manager.block_pool
        # Requests can share prefix blocks (system prompt, a parent's context): such
        # a block is taken off the queue once and ends where the request nearest
        # the head puts it. Every lookup runs first and the queue is changed only
        # after all of them, so a failing lookup leaves the queue as it was.
        hits = []
        for req in self.waiting:
            if (
                req.num_computed_tokens
                or not req.block_hashes
                or not self._lookup_enabled(req)
            ):
                continue
            # HBM blocks only: a host-tier hit is loaded into new blocks at admission,
            # so there is nothing in the free queue to protect for it.
            hits.append(
                manager.coordinator.find_longest_cache_hit(
                    req.block_hashes, req.num_tokens - 1
                )[0]
            )
        group_pools = [
            getattr(sub, "block_pool", None)
            for sub in getattr(
                getattr(manager, "coordinator", None), "single_type_managers", ()
            )
            or ()
        ] or None
        self.prefix_refresh_blocks_moved += move_hit_blocks_to_mru(
            pool, hits, group_pools=group_pools
        )
        # Refreshes every KV pool (global and split sliding pool) on its own free queue.
        # Its cost on the scheduler thread, logged once a minute.
        self._refresh_calls += 1
        self._refresh_seconds += time.perf_counter() - started
        if self._refresh_logged_at is None:
            self._refresh_logged_at = now
        elif now - self._refresh_logged_at >= 60.0:
            logger.info(
                "prefix_refresh_s: %d refresh(es), %.1f ms each on average, "
                "%d blocks moved in all",
                self._refresh_calls,
                1e3 * self._refresh_seconds / self._refresh_calls,
                self.prefix_refresh_blocks_moved,
            )
            self._refresh_logged_at = now
            self._refresh_calls = 0
            self._refresh_seconds = 0.0

    def _reload_control_file(self) -> None:
        """Re-read the control file at most once a second, when its mtime has
        changed. Lines are key=value for the scheduler options; a key
        not in the file takes its start-up value, so an empty file restores
        them. A missing file or a bad value keeps the current options.
        eviction_log and step_trace take a file path (switch that log on, appending)
        or off (switch it off); their start-up value is the environment variable. They
        are applied after the numeric options, each on its own: a path that cannot be
        opened is logged and leaves that log off, the options still apply."""
        if not self._control_file:
            return
        now = self._clock()
        if (
            self._control_checked_at is not None
            and now - self._control_checked_at < 1.0
        ):
            return
        self._control_checked_at = now
        try:
            mtime = os.stat(self._control_file).st_mtime_ns
            if mtime == self._control_mtime:
                return
            with open(self._control_file, encoding="utf-8") as f:
                text = f.read()
        except OSError:
            return
        self._control_mtime = mtime
        options = dict(self._startup_scheduler_options)
        diag = dict(self._startup_diag)
        old = (
            self.prefill_chunks_per_decode_step,
            self.decode_steps_per_prefill,
            self.decode_target_s,
            self.interleave_itl_guard,
            self.interleave_subchunk_tokens,
            getattr(self, "interleave_subchunk_guard", False),
            getattr(self, "interleave_elastic_tiers", False),
        )
        try:
            for line in text.splitlines():
                line = line.split("#", 1)[0].strip()
                if not line:
                    continue
                if "=" not in line:
                    raise ValueError(f"not key=value: {line!r}")
                key, value = (part.strip() for part in line.split("=", 1))
                key = key.lower().removeprefix("vllm_neuron_")
                if key in diag:
                    diag[key] = value
                    continue
                if key not in options:
                    raise ValueError(f"unknown option {key!r}")
                options[key] = value
            self._set_scheduler_options(options)
        except ValueError as e:
            logger.warning(
                "Scheduler control file %s ignored: %s", self._control_file, e
            )
            return
        self._apply_diag_options(diag)
        new = (
            self.prefill_chunks_per_decode_step,
            self.decode_steps_per_prefill,
            self.decode_target_s,
            self.interleave_itl_guard,
            self.interleave_subchunk_tokens,
            getattr(self, "interleave_subchunk_guard", False),
            getattr(self, "interleave_elastic_tiers", False),
        )
        if new != old:
            # A new turn starts under the new options.
            self._prefill_steps_since_decode = 0
            self._interleave_decode_steps = 0
            self._logged_decode_steps = None
            self._subchunk_warned = False
        logger.info(
            "Scheduler control file %s read: prefill_chunks_per_decode_step=%d %s "
            "decode_steps_per_prefill=%d decode_target_ms=%g prefix_refresh_s=%g "
            "ttft_guard_s=%g ttft_guard_target_ms=%g waiting_order=%s "
            "waiting_order_age_s=%g waiting_order_boost=%g waiting_skip_s=%g "
            "waiting_fit_first=%s prioritize_completed_kv_holding=%s "
            "prefill_pass_tokens=%d prefill_pass_debt_ratio=%g prefill_pass_max_wait_s=%g "
            "interleave_itl_guard=%s interleave_subchunk_guard=%s "
            "interleave_elastic_tiers=%s interleave_max_decode_steps=%d "
            "decode_admission_itl_margin_ms=%g decode_admission_itl_min_seqs=%d",
            self._control_file,
            new[0],
            self._diag_state(),
            new[1],
            new[2] * 1e3,
            self.prefix_refresh_s,
            self.ttft_guard_s,
            self.ttft_guard_target_s * 1e3,
            self.waiting_order,
            self.waiting_order_age_s,
            self.waiting_order_boost,
            self.waiting_skip_s,
            self.waiting_fit_first,
            self.prioritize_completed_kv_holding,
            self.prefill_pass_tokens,
            self.prefill_pass_debt_ratio,
            self.prefill_pass_max_wait_s,
            self.interleave_itl_guard,
            self.interleave_subchunk_guard,
            self.interleave_elastic_tiers,
            self.interleave_max_decode_steps,
            self.decode_admission_itl_margin_s * 1e3,
            self.decode_admission_itl_min_seqs,
        )
        self._log_scheduler_options()

    def get_grammar_bitmask(self, scheduler_output):
        """Return the grammar bitmask of ``scheduler_output``, and build it one time only.

        With synchronous scheduling, schedule() builds the bitmask, and the engine core
        then asks for it again. No grammar accepts a token before the next
        update_from_output(), so the cached result is still current.
        """
        cache = self._grammar_output_cache
        if cache is not None and cache[0] is scheduler_output:
            return cache[1]
        grammar_output = super().get_grammar_bitmask(scheduler_output)
        self._grammar_output_cache = (scheduler_output, grammar_output)
        return grammar_output

    def _note_step_scheduled(self, scheduler_output) -> None:
        """decode_target_ms: remember a scheduled step's kind and time. A step
        with more tokens than requests carries a prefill chunk (Neuron batches
        are prefill-only or decode-only); a one-token last chunk counts as a
        decode step, which does not move the averages much. The draft tokens of
        a speculative verify step are not prompt tokens: a decode row carries one
        token plus its drafts, so the drafts are taken off the count."""
        num_reqs = len(scheduler_output.num_scheduled_tokens)
        num_drafts = sum(
            len(ids)
            for ids in (scheduler_output.scheduled_spec_decode_tokens or {}).values()
        )
        kind = (
            "prefill"
            if scheduler_output.total_num_scheduled_tokens - num_drafts > num_reqs
            else "decode"
        )
        prefill_bucket = 0
        if kind == "prefill":
            buckets = getattr(self, "num_batched_tokens_buckets", None)
            tot = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
            if buckets and tot > 0:
                prefill_bucket = next((b for b in buckets if b >= tot), buckets[-1])
        if len(self._pending_step_kinds) > 64:  # outputs that never came back
            self._pending_step_kinds.clear()
        self._pending_step_kinds[id(scheduler_output)] = (
            kind,
            self._clock(),
            prefill_bucket,
        )
        planned_graph = self._last_planned_rows_graph
        self._last_planned_rows_graph = None
        if planned_graph is not None and kind == "decode":
            if len(self._pending_step_rows_graph) > 64:
                self._pending_step_rows_graph.clear()
            self._pending_step_rows_graph[id(scheduler_output)] = planned_graph

    def _note_step_done(self, scheduler_output, model_runner_output=None) -> None:
        """decode_target_ms: a step's time is from when it could start (it was
        scheduled, and the previous step's output was back) to its own output.
        With async scheduling the next step is scheduled while one runs, so the
        later of the two is its start. A decode step also records how many tokens
        it gave a request: a verify step gives the accepted drafts and one more."""
        now = self._clock()
        entry = self._pending_step_kinds.pop(id(scheduler_output), None)
        rows_graph = self._pending_step_rows_graph.pop(id(scheduler_output), None)
        if entry is not None:
            if len(entry) == 3:
                kind, scheduled_at, prefill_bucket = entry
            else:
                kind, scheduled_at = entry
                prefill_bucket = 0
            start = scheduled_at
            if self._last_output_time is not None:
                start = max(start, self._last_output_time)
            seconds = now - start
            prev = self._step_time_ema.get(kind)
            self._step_time_ema[kind] = (
                seconds if prev is None else 0.8 * prev + 0.2 * seconds
            )
            if kind == "prefill" and prefill_bucket > 0 and seconds > 0:
                pb_prev = self._prefill_bucket_time_ema.get(prefill_bucket)
                self._prefill_bucket_time_ema[prefill_bucket] = (
                    seconds if pb_prev is None else 0.8 * pb_prev + 0.2 * seconds
                )
            if rows_graph is not None and kind == "decode" and seconds > 0:
                g_prev = self._rows_graph_time_ema.get(rows_graph)
                self._rows_graph_time_ema[rows_graph] = (
                    seconds if g_prev is None else 0.8 * g_prev + 0.2 * seconds
                )
            sampled = getattr(model_runner_output, "sampled_token_ids", None)
            if kind == "decode" and sampled:
                tokens = max(1.0, sum(len(ids) for ids in sampled) / len(sampled))
                prev = self._decode_tokens_ema
                self._decode_tokens_ema = (
                    tokens if prev is None else 0.8 * prev + 0.2 * tokens
                )
        self._last_output_time = now

    def _decode_steps_this_turn(self) -> int:
        """Decode steps per turn of the decodes: decode_steps_per_prefill, or with
        decode_target_ms enough that (N x prefill + M x decode) / (M x tokens per
        decode step) stays within the target, capped at
        max_decode_steps_per_prefill. When the target is below a decode step's
        time per token, the divisor stops at a quarter of a decode step."""
        steps = self.decode_steps_per_prefill
        pre = self._step_time_ema.get("prefill")
        dec = self._step_time_ema.get("decode")
        target = (
            self.ttft_guard_target_s if self._ttft_guard_on else self.decode_target_s
        )
        if target and pre is not None and dec is not None:
            tokens = self._decode_tokens_ema or 1.0
            need = (
                self.prefill_chunks_per_decode_step
                * pre
                / max(0.25 * dec, target * tokens - dec)
            )
            steps = max(steps, min(self.max_decode_steps_per_prefill, math.ceil(need)))
            if steps != self._logged_decode_steps:
                self._logged_decode_steps = steps
                logger.info(
                    "decode_target_ms: %d decode step(s) per turn (prefill step "
                    "%.0f ms, decode step %.0f ms, %.2f tokens per decode step, "
                    "measured averages)",
                    steps,
                    pre * 1e3,
                    dec * 1e3,
                    tokens,
                )
        return steps

    def _projected_itl_after(
        self, req: Request, now: float, delta_t: float
    ) -> float | None:
        """Projected per-request ITL (seconds/token) if paused by ``delta_t`` right now.

        Clamps the token denominator to >= 3 so 1-step ``--async-scheduling`` lag on
        brand-new requests does not cause single-step jitter.
        """
        first_ts = getattr(req, "_itl_guard_first_tok_ts", None)
        if first_ts is None:
            return None
        elapsed = max(0.0, now - float(first_ts))
        denom = max(3, int(getattr(req, "num_output_tokens", 0)) - 1)
        return (elapsed + max(0.0, delta_t)) / float(denom)

    def _interleave_prefill_duration_s(self) -> float | None:
        """Estimated full-chunk prefill duration in seconds (largest bucket EMA if available)."""
        buckets = getattr(self, "num_batched_tokens_buckets", None)
        if buckets:
            full_ema = self._prefill_bucket_time_ema.get(max(buckets))
            if full_ema is not None and full_ema > 0.0:
                return full_ema
        return self._step_time_ema.get("prefill")

    def _interleave_p25_al(self, running_decodes: list[Request]) -> float:
        """Lower-quantile (P25) accepted tokens/decode-step across active decodes.

        Avoids Jensen's-inequality underestimation from arithmetic-mean ``_decode_tokens_ema``
        when high-acceptance mature requests share the batch with lower-acceptance short ones.
        """
        als = sorted(
            float(al)
            for r in running_decodes
            if (al := getattr(r, "_itl_guard_al_ema", None)) is not None and al > 0.0
        )
        if als:
            return max(1.0, als[len(als) // 4])
        return max(1.0, float(self._decode_tokens_ema or 1.0))

    def _resolve_interleave_subchunk_bucket(self, *, warn: bool = False) -> int | None:
        """Return the smallest compiled DCP-aligned prefill bucket >= ``interleave_subchunk_tokens``
        and strictly below ``max_num_batched_tokens``, or ``None`` if unavailable."""
        requested = int(getattr(self, "interleave_subchunk_tokens", 0) or 0)
        if requested <= 0 or getattr(self, "_pack", 1) > 1:
            return None
        max_budget = int(self.scheduler_config.max_num_batched_tokens)
        dcp_stride = max(1, int(getattr(self, "_dcp_stride", 1)))
        buckets = sorted(getattr(self, "num_batched_tokens_buckets", None) or ())
        if buckets:
            cap = next(
                (
                    b
                    for b in buckets
                    if b >= requested and b < max_budget and b % dcp_stride == 0
                ),
                None,
            )
            if cap is None:
                if warn and not getattr(self, "_subchunk_warned", False):
                    logger.warning(
                        "interleave_subchunk_tokens=%d has no compiled smaller DCP-aligned "
                        "prefill bucket in %s (dcp_stride=%d); keeping full chunk %d. "
                        "Set VLLM_NEURON_PREFILL_TAIL_BUCKETS=%d to enable sub-chunking.",
                        requested,
                        buckets,
                        dcp_stride,
                        max_budget,
                        requested,
                    )
                    self._subchunk_warned = True
                return None
            return cap
        if requested >= max_budget or requested % dcp_stride != 0:
            return None
        return requested

    def _interleave_elastic_tier_buckets(self) -> list[int]:
        """Descending list of compiled DCP-aligned prefill buckets for elastic tiering."""
        if getattr(self, "_pack", 1) > 1:
            return []
        max_budget = int(self.scheduler_config.max_num_batched_tokens)
        dcp_stride = max(1, int(getattr(self, "_dcp_stride", 1)))
        min_cap = max(0, int(getattr(self, "interleave_subchunk_tokens", 0) or 0))
        buckets = sorted(
            {
                int(b)
                for b in (getattr(self, "num_batched_tokens_buckets", None) or ())
                if 0 < int(b) <= max_budget and int(b) % dcp_stride == 0
            },
            reverse=True,
        )
        if min_cap > 0:
            filtered = [b for b in buckets if b >= min_cap]
            if filtered:
                return filtered
        return buckets

    def _interleave_tier_duration_s(
        self, bucket: int, max_bucket: int, pre_full: float
    ) -> float:
        """Measured EMA duration for ``bucket`` if observed, else conservative upper estimate."""
        ema = self._prefill_bucket_time_ema.get(bucket)
        if ema is not None and ema > 0.0:
            return ema
        if bucket >= max_bucket or max_bucket <= 0:
            return pre_full
        ratio = float(bucket) / float(max_bucket)
        return pre_full * (0.25 + 0.75 * ratio)

    def _decode_admission_itl_governor_blocks(self) -> bool:
        """True when closed-loop decode ITL pressure should hold new waiting admissions.

        Livelock invariants:
          - Default OFF when ``decode_admission_itl_margin_s <= 0`` or ``decode_target_s <= 0``.
          - Never blocks when ``len(running_decodes) < decode_admission_itl_min_seqs``.
          - Only gates brand-new ``self.waiting`` admissions (never ``running_pre`` or
            ``kv_holding_waiting`` promotions).
          - Disabled automatically when ``_ttft_guard_on`` is active.
        """
        margin_s = float(getattr(self, "decode_admission_itl_margin_s", 0.0) or 0.0)
        if margin_s <= 0.0 or getattr(self, "_ttft_guard_on", False):
            return False
        target = float(getattr(self, "decode_target_s", 0.0) or 0.0)
        if target <= 0.0:
            return False
        min_seqs = int(getattr(self, "decode_admission_itl_min_seqs", 8) or 8)
        running_decodes = [
            r for r in self.running if not self._is_prefill_request(r)
        ]
        if len(running_decodes) < min_seqs:
            return False
        dec = self._step_time_ema.get("decode")
        if dec is None or dec <= 0.0:
            return False
        budget_s = max(0.0, target - margin_s)
        al_p25 = self._interleave_p25_al(running_decodes)
        if (dec / max(1.0, al_p25)) > budget_s:
            return True
        now = self._clock()
        cur_itls = sorted(
            itl
            for r in running_decodes
            if (itl := self._projected_itl_after(r, now, 0.0)) is not None
        )
        if len(cur_itls) >= min_seqs:
            p90_idx = min(len(cur_itls) - 1, math.ceil(0.9 * len(cur_itls)) - 1)
            # cur_itls already includes prefill interleaving; compare against full target
            # (not target - margin_s) so healthy interleaved serving below target is not
            # false-throttled, while pure decode ITL above still preserves margin_s headroom.
            if cur_itls[p90_idx] > target:
                return True
        return False

    def _interleave_decode_should_end(self, running_decodes: list[Request]) -> bool:
        """Decide whether the current interleaved decode turn should yield to prefill.

        When ``interleave_itl_guard`` is off (default), matches upstream
        ``self._interleave_decode_steps >= self._decode_steps_this_turn()`` exactly.
        When enabled with an active target:
          1. Opportunity-yielding: if NO active decode request would cross ``target``
             under a full prefill chunk, yield early after ``max(floor, 2)`` steps to
             drain prefills and recover TTFT / decode concurrency.
          2. Risk-deferring: if any young request (``OSL <= interleave_itl_guard_osl``)
             would cross ``target`` under a full prefill chunk (and ``ttft_guard`` is not
             active and concurrency >= ``interleave_min_decode_concurrency``):
             - If ``interleave_subchunk_guard`` is enabled and a compiled sub-chunk
               bucket's EMA ``pre_sub`` is measured, check whether every young request
               stays ``<= target`` under ``prefill_chunks_per_decode_step * pre_sub``.
               If all young requests are safe under the sub-chunk turn, yield on the
               ``pre_sub``-budgeted P25-AL cadence instead of stalling up to
               ``interleave_max_decode_steps``; otherwise hold up to
               ``interleave_max_decode_steps``.
          3. Otherwise, use the P25-acceptance-length target step budget.
        """
        if not getattr(self, "interleave_itl_guard", False):
            return self._interleave_decode_steps >= self._decode_steps_this_turn()
        target = (
            self.ttft_guard_target_s if self._ttft_guard_on else self.decode_target_s
        )
        pre_full = self._interleave_prefill_duration_s()
        dec = self._step_time_ema.get("decode")
        if not target or pre_full is None or dec is None:
            return self._interleave_decode_steps >= self._decode_steps_this_turn()

        now = self._clock()
        guard_osl = self.interleave_itl_guard_osl
        pre_full_turn = self.prefill_chunks_per_decode_step * pre_full
        any_at_risk = False
        young_at_risk = False
        has_measured_req = False
        for req in running_decodes:
            proj = self._projected_itl_after(req, now, pre_full_turn)
            if proj is None:
                continue
            has_measured_req = True
            if proj > target:
                any_at_risk = True
                if int(getattr(req, "num_output_tokens", 0)) <= guard_osl:
                    young_at_risk = True

        # 1. Opportunity-yielding: every measured active decode safely absorbs a full turn.
        if has_measured_req and not any_at_risk:
            yield_floor = max(self.decode_steps_per_prefill, 2)
            done = self._interleave_decode_steps >= yield_floor
            if done:
                self._interleave_subchunk_latch = None
            return done

        elastic_on = bool(getattr(self, "interleave_elastic_tiers", False))
        elastic_tiers = self._interleave_elastic_tier_buckets() if elastic_on else []
        max_budget = int(self.scheduler_config.max_num_batched_tokens)
        n_chunks = max(1, int(self.prefill_chunks_per_decode_step))

        # 2. Risk-deferring: protect young short-OSL requests from prefill phase-quantization spikes.
        if (
            young_at_risk
            and not self._ttft_guard_on
            and len(running_decodes) >= self.interleave_min_decode_concurrency
        ):
            if elastic_on and len(elastic_tiers) >= 2:
                top_b = elastic_tiers[0]
                for tier_b in elastic_tiers:
                    t_tier = self._interleave_tier_duration_s(tier_b, top_b, pre_full)
                    t_turn = n_chunks * t_tier
                    young_breach = False
                    for req in running_decodes:
                        if int(getattr(req, "num_output_tokens", 0)) > guard_osl:
                            continue
                        proj_t = self._projected_itl_after(req, now, t_turn)
                        if proj_t is not None and proj_t > target:
                            young_breach = True
                            break
                    if not young_breach:
                        al_p25 = self._interleave_p25_al(running_decodes)
                        need_t = t_turn / max(0.25 * dec, target * al_p25 - dec)
                        m_tier = max(
                            self.decode_steps_per_prefill,
                            min(self.interleave_max_decode_steps, math.ceil(need_t)),
                        )
                        done = self._interleave_decode_steps >= m_tier
                        if done:
                            self._interleave_subchunk_latch = (
                                (tier_b, n_chunks) if tier_b < max_budget else None
                            )
                        return done
                # Even the smallest compiled tier would breach a young request: hold up to
                # interleave_max_decode_steps, then force the gentlest tier on release.
                done = self._interleave_decode_steps >= self.interleave_max_decode_steps
                if done:
                    gentlest = elastic_tiers[-1]
                    self._interleave_subchunk_latch = (
                        (gentlest, n_chunks) if gentlest < max_budget else None
                    )
                return done
            if getattr(self, "interleave_subchunk_guard", False):
                sub_cap = self._resolve_interleave_subchunk_bucket(warn=False)
                pre_sub = (
                    self._prefill_bucket_time_ema.get(sub_cap)
                    if sub_cap is not None
                    else None
                )
                if pre_sub is not None and pre_sub > 0:
                    pre_sub_turn = self.prefill_chunks_per_decode_step * pre_sub
                    young_at_risk_sub = False
                    for req in running_decodes:
                        if int(getattr(req, "num_output_tokens", 0)) > guard_osl:
                            continue
                        proj_sub = self._projected_itl_after(req, now, pre_sub_turn)
                        if proj_sub is not None and proj_sub > target:
                            young_at_risk_sub = True
                            break
                    if not young_at_risk_sub:
                        al_p25 = self._interleave_p25_al(running_decodes)
                        need_sub = pre_sub_turn / max(
                            0.25 * dec, target * al_p25 - dec
                        )
                        m_sub = max(
                            self.decode_steps_per_prefill,
                            min(self.interleave_max_decode_steps, math.ceil(need_sub)),
                        )
                        done = self._interleave_decode_steps >= m_sub
                        if done:
                            # Latch sub_cap for the upcoming prefill turn so a young
                            # request crossing guard_osl between steps cannot cause a
                            # full 2048-token chunk to fire after only m_sub decode steps.
                            self._interleave_subchunk_latch = (
                                sub_cap,
                                max(1, int(self.prefill_chunks_per_decode_step)),
                            )
                        return done
            done = self._interleave_decode_steps >= self.interleave_max_decode_steps
            if done:
                self._interleave_subchunk_latch = None
            return done

        # 2.5 Elastic mature-decode opportunity tier: if a smaller tier keeps EVERY measured
        # decode safe under its turn latency, yield on that tier's steady-state cadence.
        if elastic_on and has_measured_req and len(elastic_tiers) >= 2:
            top_b = elastic_tiers[0]
            for tier_b in elastic_tiers[1:]:
                t_tier = self._interleave_tier_duration_s(tier_b, top_b, pre_full)
                t_turn = n_chunks * t_tier
                all_safe = True
                for req in running_decodes:
                    proj_t = self._projected_itl_after(req, now, t_turn)
                    if proj_t is not None and proj_t > target:
                        all_safe = False
                        break
                if all_safe:
                    al_p25 = self._interleave_p25_al(running_decodes)
                    need_t = t_turn / max(0.25 * dec, target * al_p25 - dec)
                    m_tier = max(
                        self.decode_steps_per_prefill,
                        min(self.interleave_max_decode_steps, math.ceil(need_t)),
                    )
                    done = self._interleave_decode_steps >= m_tier
                    if done:
                        self._interleave_subchunk_latch = (
                            (tier_b, n_chunks) if tier_b < max_budget else None
                        )
                    return done

        # 3. Baseline P25-acceptance-length step budget.
        al_p25 = self._interleave_p25_al(running_decodes)
        need = (
            pre_full_turn
            / max(0.25 * dec, target * al_p25 - dec)
        )
        m_base = max(
            self.decode_steps_per_prefill,
            min(self.interleave_max_decode_steps, math.ceil(need)),
        )
        done = self._interleave_decode_steps >= m_base
        if done:
            self._interleave_subchunk_latch = None
        return done

    def _interleave_prefill_chunk_cap(
        self, prefill_only_step: bool, running_holdback: list[Request]
    ) -> int | None:
        """Return a DCP-aligned compiled sub-chunk token cap when a prefill step must
        interrupt at-risk young decode requests, or ``None`` for a full chunk."""
        elastic_on = bool(getattr(self, "interleave_elastic_tiers", False))
        if (
            not prefill_only_step
            or not getattr(self, "interleave_itl_guard", False)
            or (not elastic_on and getattr(self, "interleave_subchunk_tokens", 0) <= 0)
            or getattr(self, "_pack", 1) > 1
            or not running_holdback
        ):
            return None
        latch = getattr(self, "_interleave_subchunk_latch", None)
        if latch is not None and latch[1] > 0:
            return latch[0]
        target = (
            self.ttft_guard_target_s if self._ttft_guard_on else self.decode_target_s
        )
        if not target:
            return None
        pre_full = self._interleave_prefill_duration_s()
        if pre_full is None:
            return None

        remaining_chunks = max(
            1,
            int(self.prefill_chunks_per_decode_step)
            - int(getattr(self, "_prefill_steps_since_decode", 0)),
        )
        now = self._clock()
        guard_osl = self.interleave_itl_guard_osl
        young_holdback = [
            req
            for req in running_holdback
            if not self._is_prefill_request(req)
            and int(getattr(req, "num_output_tokens", 0)) <= guard_osl
        ]
        if not young_holdback:
            return None

        if elastic_on:
            tiers = self._interleave_elastic_tier_buckets()
            if len(tiers) < 2:
                return None
            max_budget = int(self.scheduler_config.max_num_batched_tokens)
            top_b = tiers[0]
            for tier_b in tiers:
                t_tier = self._interleave_tier_duration_s(tier_b, top_b, pre_full)
                rem_t = remaining_chunks * t_tier
                if all(
                    (proj := self._projected_itl_after(req, now, rem_t)) is None
                    or proj <= target
                    for req in young_holdback
                ):
                    return None if tier_b >= max_budget else tier_b
            gentlest = tiers[-1]
            return None if gentlest >= max_budget else gentlest

        cap = self._resolve_interleave_subchunk_bucket(warn=True)
        if cap is None:
            return None

        pre_full_rem = remaining_chunks * pre_full
        for req in young_holdback:
            proj = self._projected_itl_after(req, now, pre_full_rem)
            if proj is not None and proj > target:
                return cap
        return None

    def _open_step_trace(self, path: str) -> "StepTrace | None":
        if not path:
            return None
        try:
            trace = StepTrace(path)
        except OSError:
            logger.exception("Step trace file %s cannot be opened; no trace.", path)
            return None
        logger.info("Step trace on: %s", path)
        return trace

    def _set_step_trace(self, path: str) -> None:
        """Control file step_trace: close the trace that is on, then open path for
        append (empty: leave it off). A path that cannot be opened leaves it off."""
        old, self._step_trace = self._step_trace, None
        if old is not None:
            old.close()
            logger.info("Step trace off: %s", old.path)
        self._step_trace = self._open_step_trace(path)

    def _set_eviction_log(self, path: str) -> None:
        """Control file eviction_log: switch off the log that is on (hooks taken off the
        block pool, file closed), then open path for append and hook the pool (empty
        path: leave it off). Rank != 0, or a path that cannot be opened, leaves it off."""
        old, self._eviction_log = self._eviction_log, None
        if old is not None:
            old.close()
            logger.info("Eviction log off: %s", old.path)
        self._optional_failed.discard("eviction_log")
        if not path:
            return
        log = EvictionLog.from_env(
            path, self._eviction_rank, lambda: self._clock(), self._eviction_block_size
        )
        if log is None:
            logger.warning(
                "Eviction log %s not opened: only data-parallel rank 0 writes it "
                "(this is rank %s).",
                path,
                self._eviction_rank,
            )
            return
        try:
            log.open()
        except OSError:
            logger.exception("Eviction log file %s cannot be opened; no log.", path)
            return
        log.note_start(self)
        self._eviction_log = log
        self._attach_eviction_log()
        logger.info("Eviction log on: %s", path)

    def _apply_diag_options(self, wanted: dict) -> None:
        """Switch the eviction log and the step trace to the paths the control file
        asks for ("off" or empty: off). A path already asked for is left alone, and a
        failure in one does not stop the other."""
        for key, setter in (
            ("eviction_log", self._set_eviction_log),
            ("step_trace", self._set_step_trace),
        ):
            path = wanted[key]
            if path.lower() == "off":
                path = ""
            if path == self._diag_requested[key]:
                continue
            self._diag_requested[key] = path
            try:
                setter(path)
            except Exception:
                logger.exception("Control file %s=%s failed; it stays off.", key, path)

    def _diag_state(self) -> str:
        """The two logs' state for the control-file read line: path or off. The read line
        puts them right after the first key, so a ``cut -c1-400`` of the line (the kit's
        ctl_line) keeps both paths; the later keys keep their order."""
        log = self._eviction_log
        evict = (
            log.path
            if log is not None
            and not log.failed
            and "eviction_log" not in self._optional_failed
            else "off"
        )
        trace = self._step_trace
        return f"eviction_log={evict} step_trace={trace.path if trace is not None else 'off'}"

    def update_from_output(self, scheduler_output, model_runner_output):
        trace = self._step_trace
        if trace is None:
            return self._update_from_output(scheduler_output, model_runner_output)
        started = trace.begin_update(scheduler_output)
        try:
            return self._update_from_output(scheduler_output, model_runner_output)
        finally:
            trace.end_update(
                scheduler_output, started, len(self.waiting) + len(self.running)
            )

    def _update_from_output(self, scheduler_output, model_runner_output):
        """Process output. Additionally, check if we can advance
        reqs with JF tokens in next iteration.
        """
        # The grammars accept the sampled tokens here, so a cached bitmask is stale.
        self._grammar_output_cache = None
        if self._measures_step_times():
            self._note_step_done(scheduler_output, model_runner_output)

        if self._rows_graphs and dspark_rows.is_confidence_adaptive_enabled():
            now = self._clock()
            draft_conf = getattr(model_runner_output, "draft_confidences", None)
            if isinstance(draft_conf, dict):
                for req_id, probs in draft_conf.items():
                    req = self.requests.get(req_id)
                    if req is not None:
                        req._dspark_conf = probs
            req_ids_out = getattr(model_runner_output, "req_ids", None) or ()
            sampled_out = getattr(model_runner_output, "sampled_token_ids", None) or ()
            spec_sent_map = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
            for req_id, tok_ids in zip(req_ids_out, sampled_out):
                if not tok_ids:
                    continue
                req = self.requests.get(req_id)
                if req is None:
                    continue
                if getattr(req, "_dspark_decode_started_at", None) is None:
                    req._dspark_decode_started_at = now
                # Only update per-draft acceptance-rate EMA on actual verify steps where drafts
                # were sent (never on prefill or plain decode steps where len(tok_ids) == 1).
                sent_drafts = len(spec_sent_map.get(req_id, ()))
                if sent_drafts > 0:
                    accepted = min(sent_drafts, max(0, len(tok_ids) - 1))
                    obs_rate = float(accepted) / float(sent_drafts)
                    prev_rate = getattr(req, "_dspark_acc_ema", None)
                    req._dspark_acc_ema = (
                        0.7 * 0.78 + 0.3 * obs_rate
                        if prev_rate is None
                        else 0.7 * prev_rate + 0.3 * obs_rate
                    )

        if getattr(self, "interleave_itl_guard", False) or getattr(
            self, "_control_file", None
        ):
            now_itl = self._clock()
            req_ids_itl = getattr(model_runner_output, "req_ids", None) or ()
            sampled_itl = getattr(model_runner_output, "sampled_token_ids", None) or ()
            spec_sent_itl = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
            num_sched_itl = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
            for req_id, tok_ids in zip(req_ids_itl, sampled_itl):
                if not tok_ids:
                    continue
                req = self.requests.get(req_id)
                if req is None:
                    continue
                first_ts = getattr(req, "_itl_guard_first_tok_ts", None)
                if first_ts is None:
                    req._itl_guard_first_tok_ts = now_itl
                else:
                    # Decode step (after first token was already emitted): track per-request
                    # accepted tokens per step (never contaminate with prefill steps).
                    n_spec = len(spec_sent_itl.get(req_id, ()))
                    n_sched = int(num_sched_itl.get(req_id, 1))
                    if n_sched - n_spec <= 1:
                        tok_cnt = float(max(1, len(tok_ids)))
                        prev_al = getattr(req, "_itl_guard_al_ema", None)
                        req._itl_guard_al_ema = (
                            tok_cnt
                            if prev_al is None
                            else 0.7 * prev_al + 0.3 * tok_cnt
                        )

        ec_out = getattr(model_runner_output, "ec_connector_output", None)
        worker_meta = getattr(ec_out, "ec_connector_worker_meta", None)
        embed_locator = getattr(worker_meta, "embed_locator", None)
        if embed_locator:
            self._ec_locator_by_mm_hash.update(embed_locator)

        # Rollback grammar by accepted JF tokens so we don't double accept.
        jf_decode_tokens = getattr(scheduler_output, "_jf_decode_tokens", None)
        if jf_decode_tokens:
            for req_id, jf_tokens in jf_decode_tokens.items():
                if not jf_tokens:
                    continue
                request = self.requests.get(req_id)
                if request is None:
                    continue
                if not self._grammar_constrains_now(request):
                    continue
                so_req = request.structured_output_request
                grammar = so_req.grammar if so_req is not None else None
                if grammar is not None:
                    grammar.rollback(len(jf_tokens))

        added_placeholders = getattr(
            scheduler_output, "_neuron_added_placeholders", None
        )
        placeholders_before: dict[str, int] | None = None
        if added_placeholders:
            placeholders_before = {}
            for req_id in added_placeholders:
                req = self.requests.get(req_id)
                if req is not None and req.status == RequestStatus.RUNNING:
                    placeholders_before[req_id] = int(
                        getattr(req, "num_output_placeholders", 0) or 0
                    )

        result = super().update_from_output(scheduler_output, model_runner_output)

        # Self-healing guard against async placeholder leaks: if a non-prefill-chunk
        # step that incremented ``num_output_placeholders`` returns empty sampled tokens
        # for a still-running request (and no KV load failure occurred), base vLLM skips
        # both rejection rollback and ``_update_request_with_output``, permanently leaking
        # placeholders until the request hits ``max_tokens - 1`` and wedges at the async
        # max_tokens holdback check. Roll back the leaked step's placeholders/computed
        # count and emit a diagnostic warning.
        if added_placeholders and placeholders_before:
            kv_out = getattr(model_runner_output, "kv_connector_output", None)
            has_invalid_blocks = bool(getattr(kv_out, "invalid_block_ids", None))
            req_id_to_index = getattr(model_runner_output, "req_id_to_index", None) or {}
            sampled_out = getattr(model_runner_output, "sampled_token_ids", None)
            if not has_invalid_blocks and getattr(
                self, "num_sampled_tokens_per_step", 1
            ) > 0:
                for req_id, added in added_placeholders.items():
                    before_ph = placeholders_before.get(req_id)
                    if before_ph is None or before_ph < added:
                        continue
                    req = self.requests.get(req_id)
                    if (
                        req is None
                        or req.status != RequestStatus.RUNNING
                        or req.is_finished()
                        or getattr(req, "pooling_params", None) is not None
                    ):
                        continue
                    req_idx = req_id_to_index.get(req_id)
                    if req_idx is None:
                        continue
                    gen_tokens = (
                        sampled_out[req_idx]
                        if sampled_out is not None and req_idx < len(sampled_out)
                        else []
                    )
                    if gen_tokens:
                        continue
                    cur_ph = int(getattr(req, "num_output_placeholders", 0) or 0)
                    if cur_ph >= before_ph and cur_ph >= added:
                        req.num_output_placeholders -= added
                        req.num_computed_tokens = max(
                            0, int(req.num_computed_tokens) - added
                        )
                        logger.warning(
                            "Async output returned 0 tokens for non-prefill-chunk "
                            "request %s (added_placeholders=%d, before_ph=%d, "
                            "num_scheduled=%d, prompt=%d, out=%d, max=%d, "
                            "computed_after_rollback=%d); rolled back placeholders "
                            "and computed tokens to prevent zombie decode.",
                            req_id,
                            added,
                            before_ph,
                            int(scheduler_output.num_scheduled_tokens.get(req_id, 0)),
                            int(getattr(req, "num_prompt_tokens", 0)),
                            int(getattr(req, "num_output_tokens", 0)),
                            int(getattr(req, "max_tokens", 0)),
                            int(req.num_computed_tokens),
                        )

        # Prefill-async pipeline: retire producers from the send-lane once their
        # KV send completes. super() above frees a finished-sending req and deletes
        # it from self.requests (lease expiry surfaces the same way), so
        # intersecting the lane with self.requests retires both normal and
        # aborted/expired sends in one shot.
        if self._pending_kv_send:
            self._pending_kv_send.intersection_update(self.requests)

        # Drop locators whose cache blocks the engine freed this step.
        freed = getattr(scheduler_output, "free_encoder_mm_hashes", None)
        if freed:
            for mm_hash in freed:
                self._ec_locator_by_mm_hash.pop(mm_hash, None)

        # Check if we can advance req with JF tokens
        if self.max_jump_forward_tokens > 0:
            tokenizer = getattr(self.structured_output_manager, "tokenizer", None)
            if tokenizer:
                for req_id in scheduler_output.num_scheduled_tokens:
                    # Skip if already has pending JF or is a JF step itself
                    if req_id in self._pending_jf_tokens:
                        continue
                    if getattr(scheduler_output, "_jf_decode_tokens", None):
                        if req_id in scheduler_output._jf_decode_tokens:
                            continue
                    request = self.requests.get(req_id)
                    if request is None or request.is_finished():
                        continue
                    if self._is_prefill_request(request):
                        continue
                    if not self._grammar_constrains_now(request):
                        continue
                    struct_output_request = request.structured_output_request
                    if struct_output_request is None:
                        continue
                    grammar = struct_output_request.grammar
                    if grammar is None or grammar.is_terminated():
                        continue

                    jf_tokens = self._compute_jump_forward_tokens(
                        grammar, tokenizer, list(request.output_token_ids)
                    )
                    if jf_tokens:
                        self._pending_jf_tokens[req_id] = jf_tokens

        return result

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int], is_stale: bool = False
    ) -> tuple[list[int], bool]:
        """Append the output tokens, then cache the blocks of the committed tokens.

        In the aligned recurrent mode (``mamba_cache_mode="align"``), a block
        holds a reusable recurrent state only at its end. A verify step can
        commit tokens past a block end, and the model then writes that state
        into the block (see ``aligned_speculative_write_page_ids``). The
        synchronous base scheduler caches blocks only in ``allocate_slots``,
        after ``remove_skipped_blocks``. When the committed tokens end 2 or more
        positions after a block end, that call frees the block before it caches
        it. With MTP K=2 or more, a step can do this, so the prefix cache loses
        block ends that the decode filled. Cache the committed tokens here,
        before the next allocation, as ``AsyncScheduler`` does. The committed
        count already excludes the rejected drafts.

        This override is a workaround for an upstream vLLM bug:
        https://github.com/vllm-project/vllm/issues/68258. Remove it when vLLM
        fixes that bug.

        Args:
            request: The request that received the output.
            new_token_ids: The sampled tokens of the request in this step.
            is_stale: Whether the output is stale. Only an asynchronous
                scheduler gives a stale output.

        Returns:
            The appended tokens and whether the request stopped.

        Example:
            >>> tokens, stopped = scheduler._update_request_with_output(  # doctest: +SKIP
            ...     request, [42]
            ... )
        """
        status_before_update = request.status
        new_token_ids, stopped = super()._update_request_with_output(
            request, new_token_ids, is_stale=is_stale
        )
        if (
            self._cache_committed_blocks_on_output
            and not is_stale
            and status_before_update == RequestStatus.RUNNING
        ):
            # A stop can drop drafts that the step computed, so cache only
            # the tokens that the request keeps.
            self.kv_cache_manager.cache_blocks(
                request, min(request.num_computed_tokens, request.num_tokens)
            )
        return new_token_ids, stopped

    def _grammar_constrains_now(self, request: Request) -> bool:
        """Whether ``request``'s grammar consumes the next token.

        ``StructuredOutputManager.accept_tokens`` latches ``reasoning_ended``, and the
        base ``update_from_output`` runs it before the post-``super()`` jump-forward
        scan, so this check sees the latched state. An empty draft list asks "is
        offset 0 constrained" (``constraint_start == 0``), the predicate the base
        ``grammar_bitmask`` uses for the bonus row.
        """
        if (
            not request.use_structured_output
            or request.structured_output_request is None
        ):
            return False
        bounds = self.structured_output_manager._get_constraint_bounds(request, ())
        return bounds.constraint_start == 0

    def add_request(self, request: Request) -> None:
        """Reject requests when we have logprobs and JF enabled."""
        if self.max_jump_forward_tokens > 0 and request.use_structured_output:
            sampling_params = request.sampling_params
            if sampling_params is not None and (
                sampling_params.logprobs is not None
                or sampling_params.prompt_logprobs is not None
            ):
                raise ValueError(
                    "Structured-output requests cannot request logprobs while "
                    "jump-forward decoding is enabled (max_jump_forward_tokens="
                    f"{self.max_jump_forward_tokens})."
                )
        self._arrival_no += 1
        self._arrival[request.request_id] = self._arrival_no
        super().add_request(request)

    def _free_request(self, request, delay_free_blocks: bool = False):
        """Attach this request's EC locators onto kv_transfer_params for the PD.

        The base _free_request returns a (kv_transfer_params, ec_transfer_params)
        tuple that the scheduler unpacks onto EngineCoreOutput; we merge this
        request's stashed locators under an "ec_locator" key in kv_transfer_params
        so they ride that already-wired field to the router/PD. Borrowing the
        field is not using the KV connector slot.

        TODO(vLLM PR #40695): remove this override (see __init__).
        """
        self._arrival.pop(request.request_id, None)
        self._skip_needs.pop(request.request_id, None)
        self._hit_memo.pop(request.request_id, None)
        fit_deferred = getattr(self, "_fit_deferred", None)
        if fit_deferred is not None:
            fit_deferred.discard(request.request_id)
        # clear jf tokens at req_id for removed request.
        self._pending_jf_tokens.pop(request.request_id, None)
        self._resumed_prefill_end.pop(request.request_id, None)

        kv_xfer_params, ec_xfer_params = super()._free_request(
            request, delay_free_blocks
        )
        if not self._ec_locator_by_mm_hash:
            return kv_xfer_params, ec_xfer_params
        # KNOWN LIMITATION (prototype): the emitted locator is not guaranteed
        # fresh at consume time -- the referenced VE block may be evicted/reused
        # before the PD pulls it (no transfer-completion pin; we rely on the VE
        # cache's min_hold_time window). The prod fix (stamp the block with
        # mm_hash so the PD validates the embedding, plus pin until consumed) is
        # planned for next milestone.
        ec_locator = {}
        for feature in getattr(request, "mm_features", None) or []:
            mm_hash = getattr(feature, "identifier", None)
            if mm_hash is not None and mm_hash in self._ec_locator_by_mm_hash:
                ec_locator[mm_hash] = self._ec_locator_by_mm_hash[mm_hash]
        if not ec_locator:
            return kv_xfer_params, ec_xfer_params
        params = dict(kv_xfer_params) if kv_xfer_params else {}
        params["ec_locator"] = ec_locator
        return params, ec_xfer_params

    def _instrument_encoder_cache_manager(self) -> None:
        """Wrap ``EncoderCacheManager.check_and_update_cache`` to emit metrics.

        This is the scheduler-level encoder cache boundary: the base
        ``_try_schedule_encoder_inputs`` calls ``check_and_update_cache(request,
        i)`` for each mm item, and a ``True`` return means the item was already
        encoded so the scheduler skips re-scheduling the encoder — a
        genuine encoder-cache hit (unlike the worker/device boundary, where the
        scheduler has already filtered hits out, so hits there are ~always 0).

        We wrap the bound method on the inherited manager instance rather than
        subclassing so we don't fork upstream scheduling logic. Guarded so a
        vLLM change that removes/renames the method degrades to a no-op instead
        of crashing startup.

        NOTE: coupled to upstream ``vllm.v1.core.sched.scheduler.Scheduler.
        _try_schedule_encoder_inputs`` calling ``check_and_update_cache``; if
        that entry point moves, these counters silently stop incrementing.
        """
        ecm = getattr(self, "encoder_cache_manager", None)
        orig = getattr(ecm, "check_and_update_cache", None)
        if orig is None:
            logger.warning(
                "EncoderCacheManager.check_and_update_cache not found; "
                "scheduler encoder cache metrics disabled."
            )
            return

        def _counting_check(request: "Request", input_id: int) -> bool:
            SCHEDULER_ENCODER_CACHE_QUERIES.inc()
            hit = orig(request, input_id)
            if hit:
                SCHEDULER_ENCODER_CACHE_HITS.inc()
            return hit

        ecm.check_and_update_cache = _counting_check
        logger.info("Instrumented scheduler encoder cache hit/query metrics.")

    def _cap_encoder_budget_to_bucket(self, vllm_config: "VllmConfig") -> None:
        """Limit encoder inputs per step so they fit one compiled encoder bucket.

        The encoder is compiled for fixed bucket sizes. If the scheduler sends
        more than the largest bucket can hold, embed_multimodal overflows.
        Capping the budget makes the base scheduler defer the excess to later
        prefill steps automatically.

        Budget (max_num_encoder_input_tokens) is embed (post-merge) token space.
        The bucket's capacity in that space is modality-specific, so the model
        computes it (SupportsEncoderBudget.get_max_encoder_embed_budget) — vision
        and audio state their buckets in different units.

        With long-video sharding on an engine that prefills, the budget is
        ``VideoShardConfig.prefill_encode_shards`` shards instead. An EPD
        encoder-only engine with sharding and an EPD language-only engine keep
        their budget.
        embed_multimodal encodes a step that exceeds one bucket in runs of one
        bucket, so no larger encoder graph is needed.
        """
        from vllm_neuron.utils.mm_utils import get_max_encoder_embed_budget

        encoder_config_dict = vllm_config.additional_config.get("encoder_neuron_config")
        if not encoder_config_dict or self.max_num_encoder_input_tokens <= 0:
            return
        if vllm_config.additional_config.get("mm_language_model_only"):
            # An EPD PD engine runs no encoder. It loads the embeds from the VE
            # engines, so only its encoder cache limits a step.
            return

        encoder_neuron_config = EncoderNeuronConfig.from_dict(encoder_config_dict)
        cap = get_max_encoder_embed_budget(
            vllm_config.model_config.hf_config, encoder_neuron_config
        )
        if cap is None:
            return
        cap = max(1, cap)

        # Long-video sharding: let the encoder make every shard that starts
        # inside a prefill step. With segmented prefill, the step then keeps its
        # full size, and the next step starts on a multiple of the KV segment
        # size. Without it, the step holds the whole prompt and all its shards.
        # embed_multimodal encodes such a step in runs of one bucket.
        from vllm_neuron.utils.video_sharding import (
            get_video_shard_config,
            prefill_shard_counts,
        )

        counts = prefill_shard_counts(vllm_config)
        if counts is None and get_video_shard_config() is not None:
            # An encoder-only engine (EPD VE) encodes all shards of a request in
            # one step. A shard that an earlier step freed loses its EC locator
            # before the request finishes.
            return
        if counts is not None:
            shard_budget = counts[0] * get_video_shard_config().shard_embeds
            if shard_budget > cap:
                logger.info(
                    "Encoder budget for long-video sharding: %d shards of %d embeds "
                    "per prefill step.",
                    counts[0],
                    get_video_shard_config().shard_embeds,
                )
                cap = shard_budget
                self.max_num_encoder_input_tokens = max(
                    self.max_num_encoder_input_tokens, cap
                )

        if self.max_num_encoder_input_tokens > cap:
            logger.info(
                "Capping encoder_compute_budget from %d to %d embeds (max_bucket=%d)",
                self.max_num_encoder_input_tokens,
                cap,
                max(encoder_neuron_config.num_encoder_input_buckets),
            )
            self.max_num_encoder_input_tokens = cap

    def _try_schedule_encoder_inputs(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int = 0,
    ) -> tuple[list[int], int, int, list[int], list[int]]:
        """Schedule the encoder inputs, and end a cut prefill chunk on a KV block.

        The base scheduler ends the prefill chunk at the start of the next
        multimodal item when the encoder cannot take that item in this step.
        That position is usually not a multiple of the KV block size. Segmented
        prefill attention needs a prior token count that is a multiple of the
        block size (``attention_segmented_cte``). A misaligned chunk start
        shifts the keys of every query in the chunk, and the output is wrong
        without an error.

        Move the end of such a chunk back to the last KV block boundary. The
        tokens after it run in the next step. If that boundary is the chunk
        start, the chunk would have no tokens, and the next step would make the
        same cut again. Then let the encoder also take the cut item in this
        step, so that the chunk passes it. The model encodes a step that needs
        more than one bucket in several encoder runs.

        Engines without segmented prefill, and encoder-only engines, keep the
        base result.

        Args:
            request: The request to schedule.
            num_computed_tokens: Tokens that are already computed.
            num_new_tokens: Tokens that the caller wants to schedule.
            encoder_compute_budget: Encoder embeddings left in this step.
            shift_computed_tokens: Lookahead shift of the encoder window.

        Returns:
            The base result, with the token count moved back to a KV block
            boundary when the base scheduler cut the chunk at an item. The
            other values of the base result pass through unchanged.

        Example:
            >>> scheduler._try_schedule_encoder_inputs(req, 0, 8192, 7680)  # doctest: +SKIP
            ([0], 7936, 0, [], [])
        """
        result = super()._try_schedule_encoder_inputs(
            request,
            num_computed_tokens,
            num_new_tokens,
            encoder_compute_budget,
            shift_computed_tokens,
        )
        if not self._align_cut_prefill_chunks:
            return result
        extra_budget = 0
        while True:
            cut_item = self._cut_item(
                request,
                num_computed_tokens,
                num_new_tokens,
                result[1],
                shift_computed_tokens,
            )
            if cut_item is None:
                break
            end = num_computed_tokens + result[1]
            aligned = end - end % self.block_size
            if aligned > num_computed_tokens:
                if self._can_end_chunk_at(request, cut_item, aligned):
                    result = (
                        result[0],
                        aligned - num_computed_tokens,
                        *result[2:],
                    )
                else:
                    self._warn_unaligned_chunk(request, end)
                break
            # The chunk would have no tokens. Let the encoder also take the cut
            # item in this step.
            extra_budget += request.get_num_encoder_embeds(cut_item)
            retry = super()._try_schedule_encoder_inputs(
                request,
                num_computed_tokens,
                num_new_tokens,
                encoder_compute_budget + extra_budget,
                shift_computed_tokens,
            )
            if retry[1] <= result[1]:
                # The encoder cache cannot take the cut item either.
                self._warn_unaligned_chunk(request, end)
                break
            result = retry
        if extra_budget:
            # The step uses more than its budget, so leave no budget for the
            # other requests of this step.
            result = (
                result[0],
                result[1],
                max(result[2] - extra_budget, 0),
                *result[3:],
            )
        return result

    def _cut_item(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        new_tokens: int,
        shift_computed_tokens: int,
    ) -> int | None:
        """Return the item at whose start the base scheduler cut the chunk.

        Returns None when the chunk is not cut off a KV block at an item: the
        chunk is empty or whole, ends the prompt, ends on a block, or ends for
        another reason.
        """
        end = num_computed_tokens + new_tokens
        if (
            new_tokens == 0
            or new_tokens >= num_new_tokens
            or end >= request.num_prompt_tokens
            or end % self.block_size == 0
        ):
            return None
        item_start = end + shift_computed_tokens
        for i, feature in enumerate(request.mm_features or []):
            if feature.mm_position.offset == item_start:
                return i
        return None

    def _warn_unaligned_chunk(self, request: Request, end: int) -> None:
        """Warn once that a prefill chunk keeps an end off a KV block."""
        if getattr(self, "_warned_unaligned_chunk", False):
            return
        self._warned_unaligned_chunk = True
        logger.warning(
            "A prefill chunk of request %s ends at token %d, which is not a "
            "multiple of the KV block size (%d). The encoder cache cannot hold the "
            "multimodal items at this end at the same time, so the chunk keeps "
            "this end. Segmented prefill can then give wrong output. Increase "
            "max_num_batched_tokens, which sets the encoder cache size.",
            request.request_id,
            end,
            self.block_size,
        )

    @staticmethod
    def _needs_chunk_alignment(vllm_config: "VllmConfig") -> bool:
        """Return True if a cut prefill chunk must end on a KV block.

        Only segmented prefill reads the earlier tokens of a prompt from the KV
        cache, so only it needs each chunk to start on a block. An encoder-only
        engine has no prefill.
        """
        model_config = vllm_config.model_config
        multimodal_config = getattr(model_config, "multimodal_config", None)
        if getattr(multimodal_config, "mm_encoder_only", False):
            return False
        from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

        return segmented_prefill_enabled(
            (vllm_config.additional_config or {}).get("neuron_config") or {},
            vllm_config.scheduler_config.max_num_batched_tokens,
            model_config.max_model_len,
            vllm_config.cache_config.cache_dtype,
        )

    def _can_end_chunk_at(self, request: Request, cut_item: int, aligned: int) -> bool:
        """Return True if a prefill chunk can end at ``aligned`` and still progress.

        The base scheduler cut the chunk at the start of ``cut_item``, an item
        that the encoder cannot take now. The new end can fall inside the item
        before it. That item is then not finished, so it stays in the encoder
        cache in the next step, next to the cut item. If the cache cannot hold
        both items, the cut item never fits, and the request stops forever.
        """
        features = request.mm_features or []
        spanned = [
            i
            for i, f in enumerate(features)
            if f.mm_position.offset
            < aligned
            < f.mm_position.offset + f.mm_position.length
        ]
        if not spanned:
            return True  # every item before the new end finishes in this step
        cache_size = getattr(self.encoder_cache_manager, "cache_size", None)
        if cache_size is None:
            return False
        needed = request.get_num_encoder_embeds(cut_item) + sum(
            request.get_num_encoder_embeds(i) for i in spanned
        )
        return needed <= cache_size

    @property
    def state(self) -> SchedulerState:
        """Get the current scheduler state.

        State is updated at the end of each schedule() call based on
        the scheduler output, using num_computed_tokens vs the prefill end
        (see _prefill_end()) to determine prefill vs decode phase.

        Returns:
            IDLE: No requests in system (waiting=[], running=[])
            ACTIVE_PREFILL: Last schedule() call scheduled prefill.
            This state indicates there are prefill request(s) in waiting or running queue,
            and we don't have a full batch of decode requests
            ACTIVE_DECODE: Last schedule() call scheduled decode,
            This state indicates the running queue only contains decode requests
        """
        return self._state

    @property
    def at_capacity(self) -> bool:
        """Check if the running queue is at capacity. The running queue
        may contain either prefill or decode requests.

        When at capacity, new prefill requests are blocked until decode
        requests complete and free up slots.

        Returns:
            True if running requests >= the admission cap, False otherwise.
        """
        # The base admits into RUNNING up to max_num_active_reqs
        # (--max-num-active-seqs, default max_num_seqs), not max_num_seqs.
        return len(self.running) >= self.max_num_active_reqs

    @property
    def has_prefill_in_running(self) -> bool:
        """Check if any requests in the running queue are prefills

        When there are ongoing prefill requests in the running queue,
        new prefill requests are blocks and ongoing decode requests
        are held back from the base scheduler.

        Returns:
            True if any requests in the running queue is in prefill
            phase, False otherwise.
        """
        return any(
            self._is_prefill_request(req)
            and not self._is_bench_last_token_recompute(req)
            for req in self.running
        )

    def _num_prefills_in_running(self) -> int:
        """Count the prefills of the running queue (the ones ``has_prefill_in_running`` looks for)."""
        return sum(
            1
            for req in self.running
            if self._is_prefill_request(req) and not self._is_bench_last_token_recompute(req)
        )

    def _reserve_prefill_lookahead(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        """End a piece that the row budget cuts on the ownership stride (packed prefill chunks only).

        The base scheduler calls this for every piece it schedules. A packed chunk holds the next pieces of several
        requests; the budget that is left cuts the last one wherever it ends, and the next piece of that request
        must start on the stride (DCP size x KV block size). A piece that reaches the end of its prefill is not cut.
        A result of 0 leaves the request for the next step.
        """
        num_new_tokens = super()._reserve_prefill_lookahead(
            request, num_computed_tokens, num_new_tokens
        )
        if self._pack_cut_stride and num_new_tokens > 0:
            num_new_tokens = prefill_pack.cut_to_stride(
                num_computed_tokens, num_new_tokens, request.num_tokens, self._pack_cut_stride
            )
        return num_new_tokens

    def _is_bench_last_token_recompute(self, request: Request) -> bool:
        """Report whether a request's only prompt work is the decode-bench last-token recompute.

        The decode-bench connector reports the whole prompt as external KV, so a request that
        returns from its pull recomputes only its final token. Compare against ``num_tokens``,
        not ``num_prompt_tokens``: a preempted request keeps its generated tokens, so one
        prompt token short of the prompt is not its tail.
        ``_apply_padding_and_log_stats`` runs that token as decode, so it can share a step with
        the running decodes. Given a step of its own, it stalls every running decode for a step.

        Args:
            request: The request to check.

        Returns:
            True when the decode-bench connector is active and one token is left.
        """
        return (
            self._is_decode_bench_connector
            and request.num_computed_tokens == request.num_tokens - 1
        )

    def _admissible_waiters_are_async_kv_pulls(self) -> bool:
        """Report whether every waiter the base scheduler could admit is a pure KV pull.

        A pure pull schedules no local prefill work. The holdback exists so a prefill can own the
        batch alone, so skipping it is only safe when the admitted request runs no forward pass.
        An empty queue qualifies.

        Returns:
            True when every admissible waiter is a pure asynchronous KV pull.
        """
        return all(self._is_async_kv_pull(request) for request in self.waiting)

    def _is_async_kv_pull(self, request: Request) -> bool:
        """Return True when the base scheduler admits ``request`` as a pure KV pull.

        ``load_kv_async`` decides that, but the base scheduler computes it from
        ``connector.get_num_new_matched_tokens`` after this point, so read the request's declared
        intent instead: both NIXL schedulers return ``load_async=True`` exactly when
        ``do_remote_prefill`` is set and the remaining pull count is above zero. The one-token
        margin covers the connector's sliding-window decode path, which decrements that count and
        falls back at zero.

        Conservative by design: any doubt gives False and the caller keeps the holdback, which is
        always correct and only slower.
        """
        if request.skip_reading_prefix_cache:
            # No external tokens load (for example with prompt_logprobs): a real prefill.
            return False
        if self._is_decode_bench_connector:
            # The decode-bench connector pulls a fresh prompt asynchronously, and a request
            # back from its pull recomputes only its last token as decode. Neither runs a
            # prefill, so neither needs the decodes held back. A preempted request is not
            # pulled again (the connector already filled it) and runs a real prefill.
            fresh_pull = request.num_computed_tokens == 0 and not getattr(
                request, "num_preemptions", 0
            )
            return bool(fresh_pull or self._is_bench_last_token_recompute(request))
        transfer_params = request.kv_transfer_params
        if not transfer_params or not transfer_params.get("do_remote_prefill", False):
            return False
        # Count the tokens the same way the connector does, from the token ids rather than
        # from num_prompt_tokens. A prompt_embeds request has no token ids, so
        # num_prompt_tokens is the embed count while the connector sees zero and returns
        # load_async=False, which is a real prefill and does need the holdback.
        prompt_token_ids = request.prompt_token_ids
        if not prompt_token_ids:
            return False
        return len(prompt_token_ids) - request.num_computed_tokens > 1

    def _is_prefill_request(self, request: Request) -> bool:
        """Check if a request is in prefill phase.

        A request is in prefill if it hasn't finished processing all prompt tokens.
        This is independent of which queue (waiting/running) it's in.

        Args:
            request: The request to check.

        Returns:
            True if request is in prefill phase, False if in decode phase.
        """
        return request.num_computed_tokens < self._prefill_end(request)

    def _prefill_end(self, request: Request) -> int:
        """Return the token count that the prefill of ``request`` computes.

        A new request prefills its prompt. A preempted request resumes with a
        prefill of its prompt and of every token that it generated before the
        preemption. The model runner also uses this end. So a resumed chunk
        after the prompt is a prefill and not a decode.

        The next input of a streaming session adds prompt tokens after the
        recorded end. Then the prompt is the end until the next admission
        records the end again.

        Args:
            request: The request to check.

        Returns:
            The prefill end of the last admission of ``request``, or its prompt
            length when the prompt is longer.

        Example:
            >>> scheduler._prefill_end(request)  # doctest: +SKIP
            833
        """
        return max(
            request.num_prompt_tokens,
            self._resumed_prefill_end.get(request.request_id, 0),
        )

    def _record_resumed_prefill_ends(self, scheduler_output: "SchedulerOutput") -> None:
        """Record the prefill end of each request that this step resumes.

        The base scheduler resumes a preempted request with all of its tokens.
        Model Runner V2 receives it as a new request. The V1 runner receives it
        in ``resumed_req_ids``.
        """
        resumed = [new_req.req_id for new_req in scheduler_output.scheduled_new_reqs]
        cached = scheduler_output.scheduled_cached_reqs
        if cached is not None:
            resumed.extend(cached.resumed_req_ids or ())
        for req_id in resumed:
            request = self.requests.get(req_id)
            if request is not None and request.num_preemptions:
                self._resumed_prefill_end[req_id] = request.num_tokens

    def _kv_in_use(self) -> int:
        """Requests currently pinning KV blocks against the worst-case cap
        (_max_kv_concurrent): those in the running batch plus any producers
        parked in the send-lane awaiting their NIXL handoff."""
        return len(self.running) + len(self._pending_kv_send)

    def _kv_in_use_for_admission(self) -> int:
        """Return the KV holders that a new admission must count.

        This is ``_kv_in_use()`` plus each request in ``kv_holding_waiting``.
        An asynchronous KV load holds its blocks there until the transfer is
        complete, and then it decodes. Without this count, a KV consumer
        admits more requests than the cap, and their decodes can preempt a
        running request. A paused streaming session also keeps its blocks in
        ``kv_holding_waiting``. Its next input can grow it to max_model_len,
        and the base scheduler admits that input without can_schedule().

        Use this count only to admit a new request. A finished load already
        holds its blocks, so its move into ``running`` adds no KV. If the move
        counts the loads, the loads alone can fill the cap with no request
        running, and the engine stops.

        Returns:
            The number of requests that hold KV blocks or load them.

        Example:
            >>> scheduler._kv_in_use_for_admission()  # doctest: +SKIP
            1
        """
        return self._kv_in_use() + len(self.kv_holding_waiting)

    def _track_failed_kv_allocations(self) -> None:
        """Record each failed KV block allocation of the base scheduler.

        ``KVCacheManager.allocate_slots`` returns None when the free blocks
        cannot hold the request. The base scheduler then stops the admission or
        preempts a request. The wrapper records the request and the blocks that
        the main pool did not have. ``schedule()`` reads the record after the
        base call.

        The wrappers are on this scheduler's manager and coordinator instances
        only. They are not a global patch of vLLM. The base scheduler sets
        ``kv_cache_manager`` once in ``__init__``. If code replaces the manager
        later, ``schedule()`` calls this method again, so the new manager is
        also tracked. A manager or a coordinator that this scheduler wraps
        already keeps its wrapper, for example when code puts back the first
        manager.

        Example:
            >>> scheduler._track_failed_kv_allocations()  # doctest: +SKIP
        """
        manager = getattr(self, "kv_cache_manager", None)
        allocate_slots = getattr(manager, "allocate_slots", None)
        if allocate_slots is None:
            return
        self._tracked_kv_cache_manager = manager
        self._track_kv_block_counts(getattr(manager, "coordinator", None))
        if getattr(allocate_slots, _KV_TRACKER_OWNER, None) is self:
            return

        def tracked_allocate_slots(request, *args, **kwargs):
            self._last_kv_block_count = None
            blocks = allocate_slots(request, *args, **kwargs)
            if blocks is None:
                self._failed_kv_allocation = (
                    request,
                    self._main_pool_shortfall(manager, request, kwargs),
                )
            return blocks

        setattr(tracked_allocate_slots, _KV_TRACKER_OWNER, self)
        manager.allocate_slots = tracked_allocate_slots

    def _track_kv_block_counts(self, coordinator) -> None:
        """Record the last block count of the KV cache coordinator.

        ``allocate_slots`` gets the block count of the request from
        ``coordinator.get_num_blocks_to_allocate()``. Then it compares the
        count with the free blocks, and it returns None when the free blocks
        are too few. So the last count before a refusal is the refused count.

        Args:
            coordinator: The coordinator of the tracked KV cache manager.

        Example:
            >>> scheduler._track_kv_block_counts(manager.coordinator)  # doctest: +SKIP
        """
        count_blocks = getattr(coordinator, "get_num_blocks_to_allocate", None)
        if (
            count_blocks is None
            or getattr(count_blocks, _KV_TRACKER_OWNER, None) is self
        ):
            return

        def counted_get_num_blocks_to_allocate(*args, **kwargs) -> int:
            count = count_blocks(*args, **kwargs)
            self._last_kv_block_count = count
            # In allocate_slots, only the full-sequence check sets this argument.
            self._last_kv_count_is_full_sequence = bool(
                kwargs.get("apply_admission_cap", False)
            )
            return count

        setattr(counted_get_num_blocks_to_allocate, _KV_TRACKER_OWNER, self)
        coordinator.get_num_blocks_to_allocate = counted_get_num_blocks_to_allocate

    def _main_pool_shortfall(
        self, manager, request: Request, allocate_kwargs: dict
    ) -> int | None:
        """Return the blocks that the main pool did not have for a failed allocation.

        ``allocate_slots`` refuses a request when the coordinator count, plus
        the watermark and the reserved blocks, is more than the free blocks of
        the main pool. This method adds the same terms. The full-sequence check
        of ``allocate_slots`` does not keep the reserved blocks free. So this
        method adds the reserved blocks only when the check of the new tokens
        refused the request.

        Args:
            manager: The KV cache manager that refused the allocation.
            request: The refused request.
            allocate_kwargs: The keyword arguments of the refused call.

        Returns:
            The missing blocks, or None when the count does not explain the
            refusal. For example, a count that is larger than the main pool
            can come from another pool.

        Example:
            >>> scheduler._main_pool_shortfall(manager, request, {})  # doctest: +SKIP
            7
        """
        count = self._last_kv_block_count
        pool = manager.block_pool
        if count is None or count > pool.num_gpu_blocks:
            return None
        watermark = 0
        # allocate_slots applies the watermark only in this case.
        if allocate_kwargs.get("has_scheduled_reqs", True) and request.status in (
            RequestStatus.WAITING,
            RequestStatus.PREEMPTED,
            RequestStatus.WAITING_FOR_REMOTE_KVS,
        ):
            watermark = getattr(manager, "watermark_blocks", 0)
        reserved = 0
        if not self._last_kv_count_is_full_sequence:
            reserved = allocate_kwargs.get("reserved_blocks", 0)
        shortfall = count + watermark + reserved - pool.get_num_free_blocks()
        return shortfall if shortfall > 0 else None

    def _free_kv_blocks(self) -> tuple[int, ...]:
        """Return the free block count of the main pool and of the state pool.

        Returns:
            One count for each block pool. The state pool count is present only
            when the recurrent-state groups have their own pool.

        Example:
            >>> scheduler._free_kv_blocks()  # doctest: +SKIP
            (16,)
        """
        pools = [self.kv_cache_manager.block_pool]
        # The compact state pool, when the scheduler has one, is a second pool.
        state_pool = getattr(self, "_state_pool", None)
        if state_pool is not None:
            pools.append(state_pool)
        # The sliding pool of the split KV pool (VLLM_NEURON_KV_SPLIT_POOL=1), last.
        sliding_pool = getattr(self.kv_cache_manager.coordinator, "sliding_pool", None)
        if sliding_pool is not None:
            pools.append(sliding_pool)
        return tuple(pool.get_num_free_blocks() for pool in pools)

    def _log_split_pool_free(self) -> None:
        """Log the free ids of the sliding pool, once a minute, with the split KV pool.

        KVCacheManager.usage covers the global pool only, so the sliding pool shows
        in no other metric. Without the split pool this logs nothing.
        """
        coordinator = getattr(self.kv_cache_manager, "coordinator", None)
        sliding_pool = getattr(coordinator, "sliding_pool", None)
        if sliding_pool is None:
            return
        now = self._clock()
        logged_at = getattr(self, "_split_free_logged_at", None)
        if logged_at is not None and now - logged_at < 60.0:
            return
        self._split_free_logged_at = now
        logger.info(
            "Split KV pool free ids: global %d of %d, sliding %d of %d",
            self.kv_cache_manager.block_pool.get_num_free_blocks(),
            self.kv_cache_manager.block_pool.num_gpu_blocks - 1,
            sliding_pool.get_num_free_blocks(),
            sliding_pool.num_gpu_blocks - 1,
        )

    def _note_prefill_refusal(
        self, running_holdback: list[Request], scheduler_output: "SchedulerOutput"
    ) -> None:
        """Record a prefill step that the KV cache stopped, and the need of the prefill.

        A prefill step hides the running decodes. When the base scheduler cannot
        allocate KV blocks for the prefill, it schedules nothing. It can also
        preempt the prefill, because the prefill is the only request it sees. The
        hidden decodes hold the blocks that the prefill needs, and they free
        blocks only when they run. If each step hides them again, no request
        makes progress and the engine loops on empty steps.

        The need has one free block count for each pool of ``_free_kv_blocks()``.
        The need of the main pool is its free count after the base call, plus
        the shortfall of the refused allocation. If the base scheduler preempts
        the prefill, that free count includes the blocks of the prefill. The
        need then covers the prefill up to the end of the refused chunk, not
        only the refused chunk.

        When the coordinator count does not explain the refusal, the shortfall
        is not known. The need is then one more free block in each pool. This
        is a conservative need: a retry can be refused again, but each retry
        comes after a running request frees blocks.

        Args:
            running_holdback: The running requests that this step hid.
            scheduler_output: The output of the base scheduler call.

        Example:
            >>> scheduler._note_prefill_refusal(running_holdback, output)  # doctest: +SKIP
        """
        failed = self._failed_kv_allocation
        if not (
            failed is not None
            and running_holdback
            and scheduler_output.total_num_scheduled_tokens == 0
        ):
            return
        request, shortfall = failed
        free = self._free_kv_blocks()
        coordinator = self.kv_cache_manager.coordinator
        pool_need = getattr(coordinator, "last_pool_need", None)
        if (
            shortfall is None
            and pool_need is not None
            and getattr(coordinator, "sliding_pool", None) is not None
            and len(free) == 2
        ):
            # Split KV pool: the coordinator kept the block need of each pool, so the
            # sliding shortfall behind its sentinel count is known.
            need = (max(free[0], pool_need[0]), max(free[1] + 1, pool_need[1]))
        elif shortfall is None:
            need = tuple(blocks + 1 for blocks in free)
        else:
            # The main pool explains the refusal. The other pools need no more
            # free blocks.
            need = (free[0] + shortfall,) + (0,) * (len(free) - 1)
        self._refused_prefill = request
        self._refused_prefill_need = need
        if self.waiting_order in ("hit_first", "sruw_yield"):
            self._skip_needs[request.request_id] = need
        if not self._prefill_refusal_warned:
            logger.warning(
                "Prefill deferred: the KV cache has too few free blocks for the "
                "next prefill. The %d running requests continue until they free "
                "enough blocks. To increase concurrency, %s",
                len(running_holdback),
                _kv_capacity_guidance(),
            )
            self._prefill_refusal_warned = True
        else:
            logger.debug(
                "Prefill deferred: request %s needs %s free KV blocks, and %s "
                "are free.",
                request.request_id,
                need,
                free,
            )

    def _preempt_request(
        self, request: Request, timestamp: float, drop_stale_output: bool = False
    ) -> None:
        """Record preempted request IDs so workers (e.g. DSpark ring slots) release them immediately."""
        pending = getattr(self, "_pending_preempted_req_ids", None)
        if pending is None:
            pending = self._pending_preempted_req_ids = set()
        pending.add(request.request_id)
        super()._preempt_request(request, timestamp, drop_stale_output=drop_stale_output)

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """Propagate prefix-cache resets to worker-side caches (e.g. DSpark ring prefix cache)."""
        ok = super().reset_prefix_cache(
            reset_running_requests=reset_running_requests,
            reset_connector=reset_connector,
        )
        if ok:
            self._prefix_cache_reset_gen = (
                int(getattr(self, "_prefix_cache_reset_gen", 0) or 0) + 1
            )
        return ok

    def _prefill_waits_for_kv_blocks(self) -> bool:
        """Report whether a prefill that the KV cache stopped must still wait.

        A refused prefill waits while all of these conditions are true:

        - A request runs. With no running request, no hidden request holds the
          blocks. So the prefill does not wait, and it never waits forever.
        - The refused request is still in a waiting state. An abort or a finish
          of the refused request ends the wait.
        - A block pool has fewer free blocks than the need that
          ``_note_prefill_refusal()`` recorded. With fewer free blocks, the base
          scheduler refuses the prefill again, and the step is empty.

        For example, a refused prefill needs 18 free blocks and 2 are free. A
        decode finishes and frees 5 blocks. The prefill still waits, because 7
        blocks are free. It runs after the free blocks reach 18.

        This method also clears the refusal when it returns False. A later call
        in the same step then returns False too, so the admission check and the
        prefill start check of one step always agree.

        Returns:
            True when the next step must run the running requests and admit no
            prefill.

        Example:
            >>> scheduler._prefill_waits_for_kv_blocks()  # doctest: +SKIP
            False
        """
        need = self._refused_prefill_need
        if need is None:
            return False
        request = self._refused_prefill
        if (
            self.running
            and request is not None
            and request.status
            in (
                RequestStatus.WAITING,
                RequestStatus.PREEMPTED,
                RequestStatus.WAITING_FOR_REMOTE_KVS,
            )
            and any(free < blocks for free, blocks in zip(self._free_kv_blocks(), need))
        ):
            # When prioritize_completed_kv_holding is on and a completed
            # kv_holding_waiting waiter (already pinning its KV blocks) is ready
            # to promote and wasn't itself refused, do not block it behind a
            # refused self.waiting request.
            if getattr(self, "prioritize_completed_kv_holding", False) and self.kv_holding_waiting:
                for kv_req in self.kv_holding_waiting:
                    if kv_req is request:
                        continue
                    kv_ready = (
                        kv_req.request_id in self.finished_recving_kv_req_ids
                        if kv_req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                        else not self._is_blocked_waiting_status(kv_req.status)
                    )
                    if kv_ready and not self._refusal_unmet(kv_req.request_id):
                        return False
            # hit_first / sruw_yield: another waiting request may go ahead of
            # the refused one for waiting_skip_s; the refusal stays recorded.
            return not (
                self.waiting_order in ("hit_first", "sruw_yield")
                and self._another_may_pass(request)
            )
        self._refused_prefill = None
        self._refused_prefill_need = None
        return False

    def _is_dispatched_producer(self, request: Request) -> bool:
        """A do_remote_decode producer past its (final) prefill chunk and safe to
        park: it holds KV blocks awaiting the async send but no longer needs the
        compute slot. Chunk-safe (False until the last prefill chunk is dispatched).

        Guard: a DI producer hands off after one prefill token, so the proxy sends
        max_tokens=1 (which stops it this step). A max_tokens>1 producer would NOT
        stop -- parking it strands it out of self.running forever (nothing
        re-admits it), leaking the send-lane and eventually wedging admission,
        which is worse than base (base just decodes it locally). So it is left in
        running for base to finish, and the contract breach is logged once.
        """
        kvt = request.kv_transfer_params
        if (
            kvt is None
            or not kvt.get("do_remote_decode", False)
            or self._is_prefill_request(request)
        ):
            return False
        if request.max_tokens > 1:
            if not self._warned_multitoken_producer:
                self._warned_multitoken_producer = True
                logger.warning(
                    "do_remote_decode producer request %s has max_tokens=%d (>1); "
                    "the disaggregation contract expects max_tokens=1 on the prefill "
                    "node. Not parking it in the send-lane (leaving it for base to "
                    "finish locally) to avoid a permanent send-lane leak. Check the "
                    "P/D proxy's max_tokens.",
                    request.request_id,
                    request.max_tokens,
                )
            return False
        return True

    def _release_dispatched_producers(self) -> list[str]:
        """Move fully-dispatched producers from the compute slot to the send-lane.

        Called at the end of schedule() (num_computed already advanced), so a
        producer dispatched this step frees the batch-1 slot for the next
        prefill's admission next step, while its KV blocks stay pinned (connector
        delay-free) for the in-flight NIXL send. It stays in self.requests, so
        base update_from_output still finishes it normally.

        Returns:
            The request IDs newly parked THIS call, so schedule() can publish them
            on the SchedulerOutput for a slot-stable runner to free the row.
        """
        parked: list[str] = []
        for request in list(self.running):
            if self._is_dispatched_producer(request):
                self.running.remove(request)
                self._pending_kv_send.add(request.request_id)
                parked.append(request.request_id)
        return parked

    def get_num_unfinished_requests(self) -> int:
        """Count send-lane producers as unfinished: their KV transfer is still in
        flight. Base counts only waiting + running; the lane is empty off a
        pure-producer engine, so this is a no-op there."""
        return super().get_num_unfinished_requests() + len(self._pending_kv_send)

    def _update_state(self, scheduler_output: "SchedulerOutput") -> None:
        """Update state based on scheduler output after scheduling.

        State is determined by checking if any scheduled request is in prefill
        phase using the SchedulerOutput's num_computed_tokens. This is different
        from the request.num_computed_tokens which gets incremented before
        going through model runner.

        Args:
            scheduler_output: The output from schedule().
        """
        old_state = self._state

        if len(self.waiting) == 0 and len(self.running) == 0:
            self._state = SchedulerState.IDLE
        elif scheduler_output.num_scheduled_tokens:
            # Check if any scheduled request is in prefill phase
            # Note: Need to use SchedulerOutput data which has pre-increment num_computed_tokens
            # The request.num_computed_tokens will already be incremented at this point
            has_prefill = False

            # Check new requests (NewRequestData has num_computed_tokens)
            for new_req in scheduler_output.scheduled_new_reqs:
                request = self.requests.get(new_req.req_id)
                if request is not None:
                    if new_req.num_computed_tokens < self._prefill_end(request):
                        has_prefill = True
                        break

            # Check cached requests if no prefill found yet
            if not has_prefill and scheduler_output.scheduled_cached_reqs is not None:
                cached_reqs = scheduler_output.scheduled_cached_reqs
                for i, req_id in enumerate(cached_reqs.req_ids):
                    request = self.requests.get(req_id)
                    if request is not None:
                        num_computed = cached_reqs.num_computed_tokens[i]
                        if num_computed < self._prefill_end(request):
                            has_prefill = True
                            break

            if has_prefill:
                self._state = SchedulerState.ACTIVE_PREFILL
            else:
                self._state = SchedulerState.ACTIVE_DECODE
        # else: keep previous state if nothing was scheduled

        if self._state != old_state:
            logger.debug(
                "State transition: %s -> %s",
                old_state,
                self._state,
            )

    def _fits_in_bucket(self, num_tokens: int) -> bool:
        """Check if token count fits within available buckets.

        Args:
            num_tokens: Number of tokens to check.

        Returns:
            True if tokens fit in any bucket, False otherwise.
        """
        if not self.num_batched_tokens_buckets:
            return True  # No buckets configured, allow all
        return num_tokens <= self.num_batched_tokens_buckets[-1]

    def _calculate_padded_count(self, token_count: int) -> int:
        """Calculate padded token count using bucket list.

        Finds the smallest bucket that can accommodate the token count.

        Args:
            token_count: Original number of tokens.

        Returns:
            Padded token count (from bucket list).
        """
        if token_count == 0:
            logger.warning("Request has zero tokens, skipping padding")
            return 0

        return get_bucket_for_count(token_count, self.num_batched_tokens_buckets)

    def can_schedule(self, request: Request) -> bool:
        """Admission control for scheduling requests.

        Determines if a new request can be scheduled based on:
        - Scheduler state
        - Decode batch capacity
        - Prefill batch capacity (max 1 prefill at a time)
        - KV cache concurrency cap (worst-case max_model_len per request)

        Note: We don't check bucket fit here because chunked prefill allows
        long prompts to be processed in multiple iterations. Each chunk will
        fit in a bucket. The max_model_len limit is enforced by vLLM.

        Args:
            request: The request to check.

        Returns:
            True if the new request can be scheduled, False otherwise.
        """
        # Scheduler is already running at capacity
        if self.at_capacity:
            return False

        if self._pack > 1:
            # Packed prefill: the prefills of the running queue and the waiters that may start share one
            # chunk, at most max_prefills_per_batch of them.
            if self._num_prefills_in_running() + len(self.waiting) >= self.max_prefills_per_batch:
                return False
        else:
            # There is already an active prefill request in the running queue
            if self.has_prefill_in_running:
                return False

            # Check prefill batch capacity (only 1 prefill at a time)
            if len(self.waiting) >= self.max_prefills_per_batch:
                return False

        # The KV cache stopped the last prefill. Let the running requests free
        # blocks first, or the prefill step schedules nothing again.
        if self._prefill_waits_for_kv_blocks():
            return False

        # Prevent livelock: don't admit a new prefill if running requests
        # already saturate KV cache capacity at worst-case (max_model_len).
        # This is conservative — it doesn't account for prefix cache sharing
        # — but guarantees no decode-decode preemption. When
        # kv_cache_overcommit is enabled, _max_kv_concurrent equals
        # max_num_seqs, so this gate is effectively "at capacity" and upstream
        # recompute preemption is what frees blocks instead.
        if self._kv_in_use_for_admission() >= self._max_kv_concurrent:
            if not self._kv_exhaustion_warned:
                logger.warning(
                    "Prefill deferred: %d requests already holding KV at the "
                    "cache concurrency limit (%d, assuming max_model_len=%d "
                    "per request). Waiting for decode requests to complete. "
                    "To increase concurrency, %s",
                    self._kv_in_use_for_admission(),
                    self._max_kv_concurrent,
                    self.max_model_len,
                    _kv_capacity_guidance(),
                )
                self._kv_exhaustion_warned = True
            else:
                logger.debug(
                    "Prefill deferred: %d holding KV >= limit %d.",
                    self._kv_in_use_for_admission(),
                    self._max_kv_concurrent,
                )
            return False

        # Closed-loop B-Cap decode admission ITL governor (opt-in; default off).
        # Never blocks running prefill continuations or completed kv_holding_waiting
        # promotions (those bypass can_schedule), and never blocks below min_seqs.
        if self._decode_admission_itl_governor_blocks():
            return False

        return True

    @staticmethod
    def _lora_id(request: Request) -> int:
        """Return the ``lora_int_id`` of a request, or 0 for the base model."""
        lora_request = request.lora_request
        return lora_request.lora_int_id if lora_request is not None else 0

    def _running_lora_ids(self) -> set[int]:
        """Return the adapter ids of the running requests (decodes included)."""
        if getattr(self, "lora_config", None) is None:
            return set()
        return {lora_id for req in self.running if (lora_id := self._lora_id(req)) > 0}

    def _fits_lora_slots(self, request: Request, active: set[int]) -> bool:
        """Return whether admitting ``request`` keeps the distinct adapters within ``max_loras``.

        The base scheduler checks this limit only against the running requests
        it can see. A prefill step hides the running decodes from it, so without
        this check it admits a request for a new adapter while the decodes hold
        all slots, and its next decode step fails ``len(scheduled_loras) <=
        max_loras``. A refused request waits until a running adapter finishes.

        Args:
            request: The waiting request.
            active: Adapter ids that are in use or already admitted in this
                step. Updated with the adapter of ``request`` when it fits.

        Returns:
            True if the request has no adapter, uses an adapter in ``active``, or
            a slot is free.
        """
        lora_config = getattr(self, "lora_config", None)
        lora_id = self._lora_id(request) if lora_config is not None else 0
        if lora_id <= 0 or lora_id in active:
            return True
        if len(active) < lora_config.max_loras:
            active.add(lora_id)
            return True
        logger.debug(
            "Prefill deferred: LoRA adapter %d needs a slot, and %d adapters "
            "(max_loras=%d) are in use.",
            lora_id,
            len(active),
            lora_config.max_loras,
        )
        return False

    @staticmethod
    def _is_structured_output_grammar_waiter(request: Request) -> bool:
        if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            return True
        # The base sets WAITING when the grammar is ready, and can still skip the
        # request (no KV blocks, or a pending transfer).
        return (
            request.status == RequestStatus.WAITING
            and request.use_structured_output
            and request.num_computed_tokens == 0
        )

    def _yield_to_older_grammar_waiter(self, candidate: Request) -> None:
        """Hold back the regular waiters when the ready ``candidate`` is older.

        Without this, a steady stream of regular requests can starve the
        structured-output requests. Step 5 puts the regular waiters back in order.
        """
        if self.waiting and candidate.arrival_time < self.waiting[0].arrival_time:
            self.holdback_queue.extendleft(reversed(self.waiting))
            self.waiting.clear()

    @staticmethod
    def _grammar(request: Request):
        """Return the grammar of a request, the compile error, or None while it compiles."""
        structured_output_req = request.structured_output_request
        return structured_output_req.grammar if structured_output_req else None

    @classmethod
    def _grammar_compiled(cls, request: Request) -> bool:
        """Return True when the grammar of a grammar waiter is compiled and usable."""
        grammar = cls._grammar(request)
        return grammar is not None and not isinstance(grammar, Exception)

    @classmethod
    def _grammar_failed(cls, request: Request) -> bool:
        """Return True when the grammar compile of a request raised an error."""
        return isinstance(cls._grammar(request), Exception)

    def _grammar_waiter_ready(self, request: Request) -> bool:
        """Return True when the grammar is compiled and the KV connector lookup does not defer."""
        return self._grammar_compiled(
            request
        ) and self._deferred_waiter_ready_to_prefill([request])

    def _grammar_waiter_candidate(self, so_waiters: list[Request]) -> Request | None:
        """Return the first grammar waiter in the queue that is ready, else the first one.

        A waiter is ready when its grammar is compiled and its KV connector lookup does
        not defer. The grammar of the first waiter can become ready during the base call.
        """
        for req in so_waiters:
            if self._grammar_waiter_ready(req):
                return req
        return so_waiters[0] if so_waiters else None

    @classmethod
    def _connector_meta_has_work(cls, meta: object) -> bool:
        """Return whether a KV connector metadata payload carries active transfer work.

        An empty ``OffloadingConnectorMetadata`` (``load_jobs={}``, ``store_jobs={}``,
        ``jobs_to_flush=[]``) carries no work and must not mask a zero-token livelock.
        Unknown metadata types with none of the standard transfer attributes are treated
        conservatively as having work so legitimate async pulls are never dropped.
        """
        if meta is None:
            return False
        children = getattr(meta, "connectors", None)
        if isinstance(children, dict):
            return any(cls._connector_meta_has_work(c) for c in children.values())
        if isinstance(children, (list, tuple)):
            return any(cls._connector_meta_has_work(c) for c in children)
        found_known_field = False
        for attr in (
            "load_jobs",
            "store_jobs",
            "jobs_to_flush",
            "reqs_to_load",
            "reqs_to_store",
            "reqs_to_recv",
            "reqs_to_save",
            "reqs_to_send",
        ):
            if hasattr(meta, attr):
                found_known_field = True
                if getattr(meta, attr):
                    return True
        if found_known_field:
            return False
        return True

    @classmethod
    def _scheduler_output_has_kv_work(cls, scheduler_output: "SchedulerOutput") -> bool:
        """Return whether a zero-token ``SchedulerOutput`` performed real connector/lifecycle work."""
        if (
            getattr(scheduler_output, "finished_req_ids", None)
            or getattr(scheduler_output, "free_encoder_mm_hashes", None)
            or getattr(scheduler_output, "scheduled_encoder_inputs", None)
        ):
            return True
        return cls._connector_meta_has_work(
            getattr(scheduler_output, "kv_connector_metadata", None)
        )

    def _admissible_deferred_waiters(
        self, deferred_passthrough: list[Request]
    ) -> list[Request]:
        """Return the deferred requests the base scheduler could admit inside this
        call, bypassing can_schedule().

        That is a finished asynchronous KV load in kv_holding_waiting, which it
        promotes in the same call, or a request deferred un-blocked, e.g. by the
        offloading connector deferring its lookup while its hit chunks are being
        loaded. Either schedules prompt tokens (a local offload load covers whole
        blocks only), so it needs a prefill step and must not join a decode
        batch. Structured-output grammar waiters are counted separately; a pure
        KV consumer is left to its existing async-pull handling.

        Args:
            deferred_passthrough: the deferred requests split off ``waiting``
                that stay visible to the base scheduler.

        Returns:
            Those requests, kv_holding_waiting first.
        """
        if self._skip_decode_holdback:
            return []
        admissible = []
        for req in self.kv_holding_waiting:
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                if req.request_id in self.finished_recving_kv_req_ids:
                    admissible.append(req)
            elif not self._is_blocked_waiting_status(req.status):
                admissible.append(req)
        admissible.extend(
            req
            for req in deferred_passthrough
            if not self._is_blocked_waiting_status(req.status)
        )
        return admissible

    def _deferred_waiter_ready_to_prefill(self, admissible: list[Request]) -> bool:
        """Return whether one of ``admissible`` can use a prefill step now.

        A request whose KV connector lookup was deferred, with no transfer job
        finished since, is left out: its lookup would defer again, so a prefill
        step forced for it schedules nothing and holds the decodes back. It still
        caps a decode step (see ``schedule``), and gets a prefill step once a
        transfer job finishes.
        """
        lookups = self._connector_lookup_deferred()
        return any(
            not any(deferred(req.request_id) for deferred in lookups)
            for req in admissible
        )

    def _connector_lookup_deferred(self) -> list:
        """``lookup_deferred`` of each KV connector (or MultiConnector child) that has one."""
        if self.connector is None:
            return []
        children = getattr(self.connector, "_connectors", None) or [self.connector]
        return [
            child.lookup_deferred
            for child in children
            if callable(getattr(child, "lookup_deferred", None))
        ]

    def _should_skip_prefilling_padding_in_di(
        self, scheduler_output: "SchedulerOutput", req_id: str
    ) -> bool:
        """Skip prefill padding on the decode node in disaggregated inference.

        In DI, the decode node receives KV transfers from the prefill node.
        Padding should only be applied on the prefill node, not the decode node.

        Args:
            scheduler_output: The scheduler output to check.
            req_id: The request ID to check.

        Returns:
            True if padding should be skipped (decode node in DI), False otherwise.
        """
        request = self.requests.get(req_id)
        if request is None:
            return False
        kv_transfer_params = request.kv_transfer_params
        return (
            scheduler_output.kv_connector_metadata is not None
            and kv_transfer_params is not None
            and not kv_transfer_params.get("do_remote_decode", False)
        )

    def _apply_padding_and_log_stats(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> "SchedulerOutput":
        """Apply padding to scheduler output for the prefill request.

        Since max_prefills_per_batch=1, there's at most one prefill request.
        We determine prefill status from SchedulerOutput data (which has
        pre-increment num_computed_tokens) rather than request state.

        Populates num_scheduled_tokens_padded for the prefill request while
        keeping num_scheduled_tokens as actual (unpadded) token counts.

        Args:
            scheduler_output: Original scheduler output.

        Returns:
            Modified scheduler output with padded token counts.
        """
        # Initialize padded counts dictionary if needed
        # Use getattr/setattr since num_scheduled_tokens_padded is not part of
        # the base vLLM SchedulerOutput dataclass
        if (
            not hasattr(scheduler_output, "num_scheduled_tokens_padded")
            or getattr(scheduler_output, "num_scheduled_tokens_padded") is None
        ):
            scheduler_output.num_scheduled_tokens_padded = {}

        # Build a map of req_id -> num_computed_tokens from SchedulerOutput
        # This has the pre-increment values (before _update_after_schedule)
        req_num_computed: dict[str, int] = {}

        # From new requests
        for new_req in scheduler_output.scheduled_new_reqs:
            req_num_computed[new_req.req_id] = new_req.num_computed_tokens

        # From cached requests
        if scheduler_output.scheduled_cached_reqs is not None:
            cached_reqs = scheduler_output.scheduled_cached_reqs
            for i, req_id in enumerate(cached_reqs.req_ids):
                req_num_computed[req_id] = cached_reqs.num_computed_tokens[i]

        prefill_count = 0
        decode_count = 0
        total_padding_this_batch = 0
        packed_pieces: list[tuple[str, int]] = []

        for req_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            request = self.requests.get(req_id)
            if request is None:
                continue

            # Use num_computed_tokens from SchedulerOutput (pre-increment value)
            num_computed = req_num_computed.get(req_id, request.num_computed_tokens)
            prefill_end = self._prefill_end(request)
            is_prefill = num_computed < prefill_end

            # A last-token re-compute (the prompt is already available; only
            # the final token is re-computed for sampling) is decode-shaped
            # work: classified as prefill it either mismatches the decode NEFF
            # shape on idle DP ranks or trips the separation guard below.
            # Width 1 is reclassified only for the decode-bench connector
            # (segmented prefill / regular DI 1-token re-computes stay
            # prefill). Width 1 + num_spec_tokens is reclassified for any
            # config: vLLM pads the re-compute to spec-decode width when it is
            # co-scheduled with running decodes (the lone-request padding
            # from vLLM 0.30 #55126 is undone in _drop_lone_spec_padding), so
            # the prefill classification always violates the guard.
            if is_prefill and num_computed == prefill_end - 1:
                if (num_tokens == 1 and self._is_decode_bench_connector) or (
                    self.num_spec_tokens > 0 and num_tokens == 1 + self.num_spec_tokens
                ):
                    is_prefill = False
                    logger.debug(
                        "Last-token re-compute for request %s: treating as "
                        "decode (num_tokens=%d, num_computed=%d)",
                        req_id,
                        num_tokens,
                        num_computed,
                    )

            if is_prefill:
                # Skip padding on decode node in DI setting
                if self._should_skip_prefilling_padding_in_di(scheduler_output, req_id):
                    decode_count += 1
                    scheduler_output.num_scheduled_tokens_padded[req_id] = num_tokens
                    logger.debug(
                        "DI decode node: skipping padding for prefill request %s",
                        req_id,
                    )
                    continue

                prefill_count += 1
                if self._pack > 1:
                    # Packed prefill: the pieces share one chunk and one bucket, padded below.
                    packed_pieces.append((req_id, num_tokens))
                    scheduler_output.num_scheduled_tokens_padded[req_id] = num_tokens
                    continue
                padded_tokens = self._calculate_padded_count(num_tokens)
                padding_added = padded_tokens - num_tokens

                # Store padded count separately
                scheduler_output.num_scheduled_tokens_padded[req_id] = padded_tokens

                # Observe padded token count metric
                bucket_name = f"prefill_s{padded_tokens}"
                NUM_BATCHED_TOKENS_PADDING.labels(
                    model_name=self.model_name,
                    bucket_name=bucket_name,
                ).observe(padded_tokens)

                # Track statistics
                self.total_padding_tokens += padding_added
                self.total_scheduled_tokens += num_tokens
                total_padding_this_batch += padding_added

                # Log padding info
                if num_tokens > 0:
                    overhead_pct = (padding_added / num_tokens) * 100
                    logger.debug(
                        "PADDING: Prefill request %s: %d -> %d tokens "
                        "(+%d padding, %.1f%% overhead)",
                        req_id,
                        num_tokens,
                        padded_tokens,
                        padding_added,
                        overhead_pct,
                    )
            else:
                decode_count += 1
                scheduler_output.num_scheduled_tokens_padded[req_id] = num_tokens
                logger.debug(
                    "Decode request %s: %d tokens (no padding)", req_id, num_tokens
                )

        if packed_pieces:
            # First fill the chunk with the pieces, then take the smallest bucket that holds all their rows. The
            # last piece also holds the padding rows, so the rows of the chunk follow each other.
            actual = [n for _, n in packed_pieces]
            bucket = self._calculate_padded_count(sum(actual))
            for (req_id, _), padded in zip(
                packed_pieces, prefill_pack.spread_padding(actual, bucket)
            ):
                scheduler_output.num_scheduled_tokens_padded[req_id] = padded
            padding_added = bucket - sum(actual)
            NUM_BATCHED_TOKENS_PADDING.labels(
                model_name=self.model_name, bucket_name=f"prefill_s{bucket}"
            ).observe(bucket)
            self.total_padding_tokens += padding_added
            self.total_scheduled_tokens += sum(actual)
            total_padding_this_batch += padding_added
            logger.debug(
                "PADDING: packed prefill chunk of %d request(s): %s -> %d rows",
                len(actual),
                actual,
                bucket,
            )

        # Log batch summary
        if prefill_count > 0 and total_padding_this_batch > 0:
            original_total = sum(
                num_tokens
                for req_id, num_tokens in scheduler_output.num_scheduled_tokens.items()
                if self.requests.get(req_id)
                and req_num_computed.get(req_id, 0)
                < self._prefill_end(self.requests[req_id])
            )
            if original_total > 0:
                batch_overhead_pct = (total_padding_this_batch / original_total) * 100
                logger.debug(
                    "Batch padding summary: %d prefill reqs, "
                    "%d padding tokens (%.1f%% overhead)",
                    prefill_count,
                    total_padding_this_batch,
                    batch_overhead_pct,
                )

        # Observe padded batch size metric for decode
        if decode_count > 0:
            padded_batch_size = get_bucket_for_count(
                decode_count, self.num_seqs_buckets
            )
            bucket_name = f"decode_b{padded_batch_size}"
            NUM_SEQS_PADDING.labels(
                model_name=self.model_name,
                bucket_name=bucket_name,
            ).observe(decode_count)

        # Safety check: Neuron requires prefill and decode to be separate
        if prefill_count > 0 and decode_count > 0:
            raise RuntimeError(
                f"Neuron constraint violated: Mixed prefill ({prefill_count}) "
                f"and decode ({decode_count}) in the same batch. This indicates a bug "
                "in the scheduling logic."
            )

        # Log cumulative statistics periodically
        if self.log_stats and self.total_scheduled_tokens > 0:
            overhead = (self.total_padding_tokens / self.total_scheduled_tokens) * 100
            logger.debug(
                "Cumulative padding overhead: %d / %d = %.2f%%",
                self.total_padding_tokens,
                self.total_scheduled_tokens,
                overhead,
            )

        return scheduler_output

    def schedule(self, throttle_prefills: bool = False) -> "SchedulerOutput":
        trace = self._step_trace
        if trace is None:
            return self._schedule(throttle_prefills)
        trace.begin_schedule()
        output = self._schedule(throttle_prefills)
        try:
            kind = step_kind(self, output)
        except Exception:
            kind = "unknown"
        trace.end_schedule(output, kind, len(self.waiting), len(self.running))
        return output

    def _schedule(self, throttle_prefills: bool = False) -> "SchedulerOutput":
        """Schedule requests with prefill/decode separation and bucket padding.

        Flow:
        1. Move all waiting requests to holdback queue
        2. Selectively restore based on can_schedule() (includes KV capacity check)
        3. Separate prefill and decode based on state
        4. Delegate to parent scheduler
        5. Restore queues
        6. Apply bucket padding to prefill request
        7. Attach grammar bitmask for structured outputs
        8. Update state

        Args:
            throttle_prefills: DP prefill-balancing hint from the engine core;
                forwarded unchanged to the base scheduler.

        Returns:
            SchedulerOutput with padded token counts for prefill requests.
        """
        self._reload_control_file()
        if self._eviction_log is not None:
            self._run_optional("eviction_log", self._track_waiting)
        self._run_optional("ttft_guard", self._update_ttft_guard)
        self._run_optional("prefix_refresh_s", self._refresh_waiting_prefixes)
        if self._step_trace is None:
            self._run_optional("waiting_order", self._order_waiting)
        else:
            order_started = time.perf_counter()
            self._run_optional("waiting_order", self._order_waiting)
            self._step_trace.note_order_waiting(time.perf_counter() - order_started)
        if self.waiting_order in ("hit_first", "sruw_yield"):
            self._run_optional("hit_first_protect", self._protect_hit_paths)
        if self.kv_cache_manager is not self._tracked_kv_cache_manager:
            # Code replaced the KV cache manager. Track the new one.
            self._track_failed_kv_allocations()
            self._attach_eviction_log()
        # A long prefill that others pass in this step (prefill_pass_tokens), hidden
        # like the decodes of a prefill step and put back in step 5.
        aside = self._set_long_prefill_aside()
        logger.debug(
            "schedule() called in state %s (waiting=%d, kv_holding_waiting=%d, "
            "deferred=%d, running=%d)",
            self._state,
            len(self.waiting),
            len(self.kv_holding_waiting),
            len(self.deferred_waiting),
            len(self.running),
        )

        # Step 1: Move all waiting to holdback queue (preserving priority).
        # KV-block holders (e.g. remote-KV loads) sit in kv_holding_waiting and stay
        # visible to the base. Other deferred requests stay in self.waiting; split
        # them off: grammar waiters go through step 3.5, and every other deferred
        # request (connector undecided, LoRA cap, stale output) stays visible to the
        # base without taking the prefill slot.
        #
        # A waiter that would need a LoRA slot while all max_loras adapters are in
        # use goes to lora_blocked: hidden from the base for this step (a prefill
        # step hides the running decodes, and the base would admit it past
        # max_loras), not counted as a pending prefill, and restored at the front
        # of waiting in step 5. The waiters behind it are still considered.
        so_waiters: list[Request] = []
        deferred_passthrough: list[Request] = []
        lora_blocked: list[Request] = []
        active_loras = self._running_lora_ids()
        # A paused base does not scan self.waiting. So it admits no request from that
        # queue, and it marks no failed grammar.
        admits_waiting = self.pause_state == PauseState.UNPAUSED
        while self.waiting:
            req = self.waiting.popleft()
            if self._is_structured_output_grammar_waiter(req):
                if self._grammar_failed(req):
                    # The base marks a failed compile only when its waiting scan gets
                    # to the request, and the step-3 caps can stop the scan first.
                    # So mark it here, as an unpaused base does. update_from_output()
                    # then ends it with the error. It takes no prefill slot.
                    if admits_waiting:
                        self.grammar_compile_error_reqs.add(req.request_id)
                    deferred_passthrough.append(req)
                # Check a copy, so a grammar waiter takes no slot from the regular
                # waiters. Step 3.5 shows it only in a step with no other prefill.
                elif self._fits_lora_slots(req, set(active_loras)):
                    so_waiters.append(req)
                else:
                    lora_blocked.append(req)
            elif req in self.deferred_waiting:
                if self._fits_lora_slots(req, active_loras):
                    deferred_passthrough.append(req)
                else:
                    lora_blocked.append(req)
            else:
                self.holdback_queue.append(req)

        # Step 2: Selectively restore based on can_schedule(). Skip a waiter that
        # only lacks a LoRA slot, so it does not block the waiters behind it.
        while self.holdback_queue:
            req = self.holdback_queue[0]
            if not self.can_schedule(req):
                # Stop to preserve priority order
                break
            self.holdback_queue.popleft()
            if self._fits_lora_slots(req, active_loras):
                self.waiting.append(req)
            else:
                lora_blocked.append(req)

        # Step 3: Separate prefill/decode. Upstream can promote ready
        # structured-output grammar requests in this step.
        # Step 3.5 shows the base at most one grammar waiter.
        so_candidate = self._grammar_waiter_candidate(so_waiters)
        has_structured_output_waiting = so_candidate is not None
        has_ready_structured_output_waiting = (
            so_candidate is not None and self._grammar_waiter_ready(so_candidate)
        )
        # Do this before the branch choice, so the branch sees the waiters the base gets.
        if admits_waiting and has_ready_structured_output_waiting:
            self._yield_to_older_grammar_waiter(so_candidate)
        # On a pure KV consumer, a grammar waiter can be a KV pull. A pull runs no
        # prefill, so the decodes need no holdback.
        so_candidate_is_kv_pull = (
            self._skip_decode_holdback
            and so_candidate is not None
            and self._is_async_kv_pull(so_candidate)
        )
        # A paused base admits no request from self.waiting, so only the KV-holding
        # waiters stay admissible then.
        admissible_deferred = self._admissible_deferred_waiters(
            deferred_passthrough if admits_waiting else []
        )
        num_deferred = len(so_waiters) + len(deferred_passthrough)
        # Do not hide the running requests for a prefill that a paused base will
        # not schedule.
        has_prefill_waiting = (
            admits_waiting
            and (bool(self.waiting) or has_ready_structured_output_waiting)
        ) or self._deferred_waiter_ready_to_prefill(admissible_deferred)
        # Deferred requests the base scheduler may admit inside this call
        # without passing can_schedule().
        cap_deferred_admission = has_structured_output_waiting or bool(
            admissible_deferred
        )
        can_start_prefill = (
            has_prefill_waiting
            and not self.at_capacity
            and not self.has_prefill_in_running
            and self._kv_in_use() < self._max_kv_concurrent
            and not self._prefill_waits_for_kv_blocks()
        )
        running_holdback: list[Request] = []
        max_num_running_reqs_override: int | None = None
        interleave_decode_step = False
        # True when the base scheduler sees prefill requests only (3.1 and 3.2): the
        # decodes are hidden, so no step row needs a drafting slot.
        prefill_only_step = False
        running_decodes = (
            [req for req in self.running if not self._is_prefill_request(req)]
            if self.prefill_chunks_per_decode_step
            else []
        )
        if (
            running_decodes
            and self._prefill_steps_since_decode >= self.prefill_chunks_per_decode_step
            and (self.has_prefill_in_running or can_start_prefill)
        ):
            # 3.0 The decodes have waited prefill_chunks_per_decode_step prefill
            # steps, either for chunks of one prompt (3.1) or for prompts started
            # back to back (3.2): run them this step and hide any prefill in
            # progress. The override keeps the base scheduler from admitting a
            # waiting request (or a grammar waiter) into this batch, so it holds
            # decodes only; the waiting prompt starts on the next step.
            interleave_decode_step = True
            running_holdback = [
                req for req in self.running if self._is_prefill_request(req)
            ]
            self.running = running_decodes
            max_num_running_reqs_override = len(self.running)
            logger.debug(
                "Scheduling interleaved decode step: %d decode(s) after %d prefill "
                "chunk step(s), hiding %d prefill",
                len(self.running),
                self._prefill_steps_since_decode,
                len(running_holdback),
            )
        elif self.has_prefill_in_running:
            # 3.1 Ongoing prefill segments in running queue - hide decode requests
            prefill_only_step = True
            running_holdback = [
                req for req in self.running if not self._is_prefill_request(req)
            ]
            self.running = [
                req for req in self.running if self._is_prefill_request(req)
            ]
            if cap_deferred_admission:
                max_num_running_reqs_override = len(self.running)
            logger.debug(
                "Scheduling prefill step: keeping %d prefill in running, "
                "hiding %d decode, %d in waiting, %d deferred, "
                "%d in holdback",
                len(self.running),
                len(running_holdback),
                len(self.waiting),
                num_deferred,
                len(self.holdback_queue),
            )
        elif (
            can_start_prefill
            and self._skip_decode_holdback
            and (not has_structured_output_waiting or so_candidate_is_kv_pull)
            and self._admissible_waiters_are_async_kv_pulls()
        ):
            # Take no holdback: every admissible waiter is a pure asynchronous KV pull, which
            # the base scheduler parks with zero tokens, so hiding the decodes would cost them
            # a step for nothing. ``running_holdback`` keeps its empty default, so the capacity
            # decrement is a no-op and the restore concatenates an empty list.
            logger.debug(
                "Scheduling decode step with an async KV pull: %d decode request(s), "
                "%d waiting, no holdback",
                len(self.running),
                len(self.waiting),
            )
        elif can_start_prefill:
            # 3.2 New requests waiting for prefill - hide decode requests
            prefill_only_step = True
            running_holdback = self.running
            self.running = []
            if cap_deferred_admission:
                available_slots = max(
                    0,
                    self.max_num_active_reqs
                    - len(running_holdback)
                    - (aside is not None),
                )
                max_num_running_reqs_override = min(
                    self.max_prefills_per_batch,
                    available_slots,
                )
            logger.debug(
                "Scheduling prefill step: %s request(s), "
                "%s deferred request(s), holding back %s waiting, %s running, "
                "temporary max running=%s",
                len(self.waiting),
                num_deferred,
                len(self.holdback_queue),
                len(running_holdback),
                max_num_running_reqs_override,
            )
        else:
            # 3.3 No prefill requests - no need to hide decodes
            if (
                (admits_waiting and has_ready_structured_output_waiting)
                or admissible_deferred
            ) and len(self.running) < self.max_num_active_reqs:
                # Prevent ready SO waiters and admissible deferred waiters from
                # admitting a prefill into a decode batch after the Neuron
                # pre-check. A paused base admits no SO waiter, so do not cap it
                # for one then.
                max_num_running_reqs_override = len(self.running)
            logger.debug(
                "Scheduling decode step: scheduling %d decode request(s), "
                "waiting=%d, deferred=%d, prefill_waiting=%s, "
                "structured_output_waiting=%s, temporary max running=%s",
                len(self.running),
                len(self.waiting),
                num_deferred,
                has_prefill_waiting,
                has_structured_output_waiting,
                max_num_running_reqs_override,
            )

        # Step 3.5: Cap the structured-output grammar waiters the base scheduler
        # can see to ensure <= 1 prefill per batch.
        #
        # Gated on has_structured_output_waiting (computed above): when there are
        # no SO grammar waiters this is a no-op, so we skip the drain/re-add
        # entirely and leave the common non-SO path (and waiting order)
        # untouched.
        skipped_holdback: list[Request] = []
        visible_so: list[Request] = []
        if has_structured_output_waiting:
            # Show the candidate next to running decodes only when it is a KV pull.
            # A grammar can become ready during the base call, and Neuron cannot
            # mix a prefill with decodes in one batch.
            # The base scheduler admits the shown candidate without can_schedule().
            # So count the KV holders as can_schedule() does, the hidden decodes too.
            can_admit = (
                admits_waiting
                and (not self.running or so_candidate_is_kv_pull)
                and len(self.waiting) < self.max_prefills_per_batch
                and not self.at_capacity
                and not self.has_prefill_in_running
                and self._kv_in_use_for_admission() + len(running_holdback)
                < self._max_kv_concurrent
            )
            for req in so_waiters:
                if can_admit and req is so_candidate:
                    visible_so.append(req)
                else:
                    skipped_holdback.append(req)
        # Deferred waiters stay visible to the base ahead of the regular waiters.
        # The policy is FCFS (enforced in __init__), so waiting is a deque;
        # extendleft reverses, so feed it reversed.
        self.waiting.extendleft(reversed(visible_so + deferred_passthrough))

        # Step 4: Delegate to parent scheduler (sync or async)
        # The base admits waiting requests against max_num_active_reqs but
        # asserts len(running) <= max_num_running_reqs, so lower both.
        def _restore_step_holdbacks() -> None:
            """Restore all requests temporarily hidden in Steps 2–3.5 if Step 4 raises."""
            self.running = self.running + running_holdback
            if aside is not None:
                self.running.insert(0, aside)
            while self.holdback_queue:
                self.waiting.append(self.holdback_queue.popleft())
            if skipped_holdback:
                restored = skipped_holdback
                if visible_so and visible_so[0] in self.waiting:
                    self.waiting.remove(visible_so[0])
                    restored = so_waiters
                self.waiting.extendleft(reversed(restored))
            if lora_blocked:
                self.waiting.extendleft(reversed(lora_blocked))

        def _is_promotable_kv_holding(req: Request) -> bool:
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                return req.request_id in self.finished_recving_kv_req_ids
            return not self._is_blocked_waiting_status(req.status)

        def _hide_excess_promotable_kv_holding(limit: int) -> list[Request]:
            """Temporarily hide promotable kv_holding_waiting entries beyond ``limit``
            in-place (preserving vLLM's FCFSRequestQueue subclass).

            When max_num_active_reqs is widened to ``limit + len(kv_holding_waiting)``
            while max_num_running_reqs == limit, promoting kv_holding_waiting -> running
            leaves ``len(running) + len(kv_holding_waiting)`` constant, so vLLM's base
            loop would otherwise promote EVERY ready entry and trip
            ``assert len(self.running) <= self.max_num_running_reqs``.

            When ``self._pass_only`` is a promotable entry in ``kv_holding_waiting``,
            keep it ahead of other promotable entries so ``_hide_from_pass()`` never
            sees an empty queue after hiding excess entries.
            """
            pass_target = self._pass_only
            pass_is_promotable = (
                pass_target is not None
                and limit > 0
                and any(
                    r is pass_target and _is_promotable_kv_holding(r)
                    for r in self.kv_holding_waiting
                )
            )
            kept: list[Request] = []
            hidden: list[Request] = []
            promotable_seen = 1 if pass_is_promotable else 0
            for req in self.kv_holding_waiting:
                if _is_promotable_kv_holding(req):
                    if pass_is_promotable and req is pass_target:
                        kept.append(req)
                    elif promotable_seen < limit:
                        kept.append(req)
                        promotable_seen += 1
                    else:
                        hidden.append(req)
                else:
                    kept.append(req)
            if hidden:
                self.kv_holding_waiting.clear()
                self.kv_holding_waiting.extend(kept)
            return hidden

        def _restore_hidden_kv_holding(hidden: list[Request]) -> None:
            if not hidden:
                return
            remaining = list(self.kv_holding_waiting)
            still_ready = [r for r in remaining if _is_promotable_kv_holding(r)]
            still_loading = [r for r in remaining if not _is_promotable_kv_holding(r)]
            self.kv_holding_waiting.clear()
            self.kv_holding_waiting.extend(still_ready)
            self.kv_holding_waiting.extend(hidden)
            self.kv_holding_waiting.extend(still_loading)

        prioritize_kv_holding = bool(
            getattr(self, "prioritize_completed_kv_holding", False)
        )
        ready_kv_holding: list[Request] = []
        if prioritize_kv_holding and self.kv_holding_waiting:
            still_loading: list[Request] = []
            for req in self.kv_holding_waiting:
                if _is_promotable_kv_holding(req):
                    ready_kv_holding.append(req)
                else:
                    still_loading.append(req)
            if ready_kv_holding and still_loading:
                # Mutate in-place to preserve vLLM's FCFSRequestQueue subclass!
                self.kv_holding_waiting.clear()
                self.kv_holding_waiting.extend(ready_kv_holding)
                self.kv_holding_waiting.extend(still_loading)

        original_max_num_running_reqs = self.max_num_running_reqs
        original_max_num_active_reqs = self.max_num_active_reqs
        pass1_widened = False
        pass1_hide_waiting = False
        pass1_saved_kv_holding: list[Request] = []
        if max_num_running_reqs_override is not None:
            self.max_num_running_reqs = max_num_running_reqs_override
            self.max_num_active_reqs = min(
                original_max_num_active_reqs, max_num_running_reqs_override
            )
            # Opt-in pass-1 promotion for already-completed kv_holding_waiting waiters
            # (strictly Branch 3.2: not self.running, never while an ongoing prefill runs).
            # Hides self.waiting and any excess ready kv_holding_waiting beyond
            # promo_slots so base scheduling can promote at most promo_slots entries
            # without tripping `assert len(self.running) <= self.max_num_running_reqs`
            # or over-admitting past original_max_num_active_reqs.
            if (
                prioritize_kv_holding
                and prefill_only_step
                and not self.running
                and cap_deferred_admission
                and max_num_running_reqs_override > 0
                and ready_kv_holding
                and (
                    self._pass_only is None
                    or any(r is self._pass_only for r in ready_kv_holding)
                )
            ):
                max_active_room = max(
                    0,
                    original_max_num_active_reqs
                    - len(running_holdback)
                    - (aside is not None),
                )
                promo_slots = min(max_num_running_reqs_override, max_active_room)
                if promo_slots > 0:
                    pass1_saved_kv_holding = _hide_excess_promotable_kv_holding(
                        promo_slots
                    )
                    self.max_num_running_reqs = promo_slots
                    self.max_num_active_reqs = promo_slots + len(
                        self.kv_holding_waiting
                    )
                    pass1_widened = True
                    pass1_hide_waiting = bool(self.waiting)
        else:
            # Reduce capacity by hidden requests so base scheduler doesn't
            # over-admit. Without this, the base scheduler sees self.running
            # == [] and admits up to the cap from waiting; step 5 then restores
            # the hidden decodes and the total exceeds the cap, tripping
            # `assert len(self.running) <= self.max_num_running_reqs`.
            # finally: both caps persist on the instance, so a raise from
            # _call_base_schedule must not leave them permanently decremented.
            hidden_count = len(running_holdback) + (aside is not None)
            if hidden_count > 0:
                self.max_num_running_reqs -= hidden_count
                self.max_num_active_reqs -= hidden_count
        self._failed_kv_allocation = None
        if self._rows_graphs:
            self._share_verify_rows()
        self._pack_cut_stride = self._dcp_stride if self._pack > 1 and prefill_only_step else 0
        hidden_from_pass = self._hide_from_pass() if self._pass_only else None
        pass1_saved_waiting = list(self.waiting) if pass1_hide_waiting else None
        if pass1_hide_waiting:
            self.waiting.clear()
        chunk_cap = self._interleave_prefill_chunk_cap(
            prefill_only_step, running_holdback
        )
        kv_holding_before = (
            len(self.kv_holding_waiting)
            + len(pass1_saved_kv_holding)
            + (len(hidden_from_pass[0]) if hidden_from_pass is not None else 0)
        )
        pass1_failed = False
        try:
            with self._prefill_chunk_budget(prefill_only_step, chunk_cap=chunk_cap):
                scheduler_output = self._call_base_schedule(throttle_prefills)
        except BaseException:
            pass1_failed = True
            raise
        finally:
            if pass1_saved_kv_holding:
                _restore_hidden_kv_holding(pass1_saved_kv_holding)
            if pass1_saved_waiting is not None:
                self.waiting.extend(pass1_saved_waiting)
            if hidden_from_pass is not None:
                self._restore_after_pass(hidden_from_pass)
            self._pack_cut_stride = 0
            self.max_num_running_reqs = original_max_num_running_reqs
            self.max_num_active_reqs = original_max_num_active_reqs
            if pass1_failed:
                _restore_step_holdbacks()
        if self._rows_cut:
            self._restore_unscheduled_drafts(scheduler_output)

        # Livelock guard (deferred KV-fetch + running_holdback):
        # When a prefill-only step returned 0 tokens with no admitted request
        # and no newly queued KV transfer work:
        # 1a) If cap_deferred_admission lowered max_num_active_reqs to <= len(kv_holding_waiting)
        #     and there are promotable kv_holding_waiting entries not yet retried, widen
        #     max_num_active_reqs while hiding self.waiting and excess ready entries so
        #     completed KV-fetch waiters can promote into running.
        # 1b) If STILL stalled and self.waiting is non-empty (either Pass 1 hid self.waiting
        #     and ready kv_holding failed, OR only still-loading kv_holding_waiting blocked
        #     self.waiting via max_num_active_reqs == 1), hide all promotable kv_holding_waiting
        #     (leaving only still-loading L entries) and retry self.waiting with
        #     max_num_active_reqs = waiting_slots + L where waiting_slots respects full capacity.
        # 2) If the prefill step STILL schedules 0 tokens, immediately fall back to
        #    scheduling the held-back decodes in this step so an unschedulable deferred
        #    waiter can never starve running decodes in an infinite empty-step loop.
        def _is_empty_no_kv_prefill() -> bool:
            return (
                prefill_only_step
                and scheduler_output.total_num_scheduled_tokens == 0
                and not self.running
                and len(self.kv_holding_waiting) <= kv_holding_before
                and not self._scheduler_output_has_kv_work(scheduler_output)
            )

        def _is_stalled_empty_prefill() -> bool:
            return _is_empty_no_kv_prefill() and self._failed_kv_allocation is None

        waiting_refusal_blocked_ready_kv = (
            prioritize_kv_holding
            and bool(ready_kv_holding)
            and _is_empty_no_kv_prefill()
            and self._failed_kv_allocation is not None
            and any(r is self._failed_kv_allocation[0] for r in self.waiting)
            and (
                self._pass_only is None
                or any(r is self._pass_only for r in ready_kv_holding)
            )
        )

        max_active_room = max(
            0,
            original_max_num_active_reqs
            - len(running_holdback)
            - (aside is not None),
        )

        if (
            (_is_stalled_empty_prefill() or waiting_refusal_blocked_ready_kv)
            and not pass1_widened
            and cap_deferred_admission
            and max_num_running_reqs_override is not None
            and max_num_running_reqs_override > 0
            and any(_is_promotable_kv_holding(r) for r in self.kv_holding_waiting)
            and (
                self._pass_only is None
                or any(
                    r is self._pass_only and _is_promotable_kv_holding(r)
                    for r in self.kv_holding_waiting
                )
            )
        ):
            promo_slots = min(max_num_running_reqs_override, max_active_room)
            # Promoting an already-KV-holding waiter moves its seat from
            # kv_holding_waiting -> running (+0 net active seats), whereas the
            # base scheduler checks len(running) + len(kv_holding_waiting) <
            # max_num_active_reqs BEFORE moving it. Always hide self.waiting and
            # any excess ready kv_holding_waiting beyond promo_slots whenever
            # widening max_num_active_reqs > max_num_running_reqs so base
            # scheduling can neither promote > promo_slots ready KV waiters nor
            # admit extra self.waiting requests (either of which would trip
            # `assert len(self.running) <= self.max_num_running_reqs`).
            widened_active = promo_slots + len(self.kv_holding_waiting)
            prev_active = min(
                original_max_num_active_reqs, max_num_running_reqs_override
            )
            if promo_slots > 0 and (
                widened_active > prev_active or waiting_refusal_blocked_ready_kv
            ):
                retry_saved_kv_holding = _hide_excess_promotable_kv_holding(
                    promo_slots
                )
                widened_active = promo_slots + len(self.kv_holding_waiting)
                self.max_num_running_reqs = promo_slots
                self.max_num_active_reqs = widened_active
                self._failed_kv_allocation = None
                self._pack_cut_stride = (
                    self._dcp_stride if self._pack > 1 and prefill_only_step else 0
                )
                hidden_from_pass = self._hide_from_pass() if self._pass_only else None
                hide_waiting = (
                    widened_active > promo_slots
                    or widened_active > max_active_room
                    or waiting_refusal_blocked_ready_kv
                ) and bool(self.waiting)
                saved_waiting = list(self.waiting) if hide_waiting else None
                if hide_waiting:
                    self.waiting.clear()
                retry1_failed = False
                try:
                    with self._prefill_chunk_budget(
                        prefill_only_step, chunk_cap=chunk_cap
                    ):
                        scheduler_output = self._call_base_schedule(throttle_prefills)
                except BaseException:
                    retry1_failed = True
                    raise
                finally:
                    if retry_saved_kv_holding:
                        _restore_hidden_kv_holding(retry_saved_kv_holding)
                    if saved_waiting is not None:
                        self.waiting.extend(saved_waiting)
                    if hidden_from_pass is not None:
                        self._restore_after_pass(hidden_from_pass)
                    self._pack_cut_stride = 0
                    self.max_num_running_reqs = original_max_num_running_reqs
                    self.max_num_active_reqs = original_max_num_active_reqs
                    if retry1_failed:
                        _restore_step_holdbacks()

        # Step 4a-2: Fallback admission from self.waiting when still-loading
        # kv_holding_waiting (or a Pass-1 ready-kv stall that hid self.waiting)
        # blocked self.waiting from being attempted under cap_deferred_admission.
        if (
            _is_empty_no_kv_prefill()
            and (pass1_hide_waiting or self._failed_kv_allocation is None)
            and bool(self.waiting)
            and cap_deferred_admission
            and max_num_running_reqs_override is not None
            and max_num_running_reqs_override > 0
            and len(self.kv_holding_waiting) > 0
        ):
            waiting_slots = min(
                max_num_running_reqs_override,
                max(0, max_active_room - len(self.kv_holding_waiting)),
            )
            if waiting_slots > 0:
                hidden_promotable = _hide_excess_promotable_kv_holding(0)
                # Only still-loading (unpromotable) entries remain in kv_holding_waiting,
                # so max_num_active_reqs = waiting_slots + L lets base admit at most
                # waiting_slots requests from self.waiting without over-admitting past
                # original_max_num_active_reqs or promoting hidden ready entries.
                self.max_num_running_reqs = waiting_slots
                self.max_num_active_reqs = waiting_slots + len(self.kv_holding_waiting)
                self._failed_kv_allocation = None
                self._pack_cut_stride = (
                    self._dcp_stride if self._pack > 1 and prefill_only_step else 0
                )
                hidden_from_pass = self._hide_from_pass() if self._pass_only else None
                retry2_failed = False
                try:
                    with self._prefill_chunk_budget(
                        prefill_only_step, chunk_cap=chunk_cap
                    ):
                        scheduler_output = self._call_base_schedule(throttle_prefills)
                except BaseException:
                    retry2_failed = True
                    raise
                finally:
                    if hidden_promotable:
                        _restore_hidden_kv_holding(hidden_promotable)
                    if hidden_from_pass is not None:
                        self._restore_after_pass(hidden_from_pass)
                    self._pack_cut_stride = 0
                    self.max_num_running_reqs = original_max_num_running_reqs
                    self.max_num_active_reqs = original_max_num_active_reqs
                    if retry2_failed:
                        _restore_step_holdbacks()

        # Livelock guard (Branch 3.0 interleaved decode scheduled 0 tokens):
        # If every decode in ``running_decodes`` was skipped by the base scheduler
        # (e.g. async max_tokens holdback or a stalled decode) and returned 0 tokens
        # with no KV work, Step 8 would not reset ``_prefill_steps_since_decode`` and
        # Branch 3.0 would re-enter on empty steps forever, locking out held-back
        # prefills and waiting requests. Yield the decode turn immediately, log full
        # diagnostics (rate-limited), and fall back to any held-back prefill in this
        # same step (or let the next step enter Branch 3.2 when none is held back).
        if (
            interleave_decode_step
            and scheduler_output.total_num_scheduled_tokens == 0
            and not self._scheduler_output_has_kv_work(scheduler_output)
        ):
            now = self._clock()
            last_log = getattr(self, "_empty_interleave_decode_logged_at", None)
            if last_log is None or now - last_log >= 60.0:
                self._empty_interleave_decode_logged_at = now
                diag = [
                    (
                        f"{r.request_id}(status={getattr(r, 'status', None)}, "
                        f"prompt={getattr(r, 'num_prompt_tokens', '?')}, "
                        f"out={getattr(r, 'num_output_tokens', '?')}, "
                        f"max={getattr(r, 'max_tokens', '?')}, "
                        f"comp={getattr(r, 'num_computed_tokens', '?')}, "
                        f"ph={getattr(r, 'num_output_placeholders', '?')}, "
                        f"spec={len(getattr(r, 'spec_token_ids', None) or ())}, "
                        f"elig={getattr(r, 'next_decode_eligible_step', '?')})"
                    )
                    for r in self.running
                ]
                logger.warning(
                    "Interleaved decode step scheduled 0 tokens with no KV work "
                    "(held_back_prefills=%d, waiting=%d, kv_holding_waiting=%d, "
                    "running_decodes=[%s]); yielding decode turn to prevent livelock.",
                    len(running_holdback),
                    len(self.waiting),
                    len(getattr(self, "kv_holding_waiting", ())),
                    ", ".join(diag),
                )
            self._prefill_steps_since_decode = 0
            self._interleave_decode_steps = 0
            if running_holdback:
                unschedulable_decodes = self.running
                self.running = running_holdback
                running_holdback = unschedulable_decodes
                interleave_decode_step = False
                prefill_only_step = True
                # Pin capacity strictly to the held-back prefill(s) so base
                # scheduling cannot admit a second prefill from waiting or
                # kv_holding_waiting alongside an ongoing prefill.
                self.max_num_running_reqs = len(self.running)
                self.max_num_active_reqs = min(
                    original_max_num_active_reqs, len(self.running)
                )
                self._failed_kv_allocation = None
                self._pack_cut_stride = (
                    self._dcp_stride if self._pack > 1 and prefill_only_step else 0
                )
                fallback_chunk_cap = self._interleave_prefill_chunk_cap(
                    prefill_only_step, running_holdback
                )
                decode_fallback_failed = False
                try:
                    with self._prefill_chunk_budget(
                        prefill_only_step, chunk_cap=fallback_chunk_cap
                    ):
                        scheduler_output = self._call_base_schedule(throttle_prefills)
                except BaseException:
                    decode_fallback_failed = True
                    raise
                finally:
                    self._pack_cut_stride = 0
                    self.max_num_running_reqs = original_max_num_running_reqs
                    self.max_num_active_reqs = original_max_num_active_reqs
                    if decode_fallback_failed:
                        _restore_step_holdbacks()

        self._note_prefill_refusal(running_holdback, scheduler_output)

        if running_holdback and _is_stalled_empty_prefill():
            decode_fallback = [
                req for req in running_holdback if not self._is_prefill_request(req)
            ]
            if decode_fallback:
                now = self._clock()
                last_log = getattr(self, "_empty_prefill_fallback_logged_at", None)
                if last_log is None or now - last_log >= 60.0:
                    self._empty_prefill_fallback_logged_at = now
                    logger.warning(
                        "Prefill step scheduled 0 tokens with no KV allocation failure "
                        "(waiting=%d, kv_holding_waiting=%d, deferred=%d, "
                        "finished_recving_kv=%d); falling back to %d held-back decode(s) "
                        "to prevent livelock.",
                        len(self.waiting),
                        len(self.kv_holding_waiting),
                        len(self.deferred_waiting),
                        len(self.finished_recving_kv_req_ids),
                        len(decode_fallback),
                    )
                running_holdback = [
                    req for req in running_holdback if self._is_prefill_request(req)
                ]
                self.running = decode_fallback
                prefill_only_step = False
                self.max_num_running_reqs = len(self.running)
                self.max_num_active_reqs = min(
                    original_max_num_active_reqs, len(self.running)
                )
                if self._rows_graphs:
                    self._share_verify_rows()
                fallback_failed = False
                try:
                    scheduler_output = self._call_base_schedule(throttle_prefills)
                except BaseException:
                    fallback_failed = True
                    raise
                finally:
                    self.max_num_running_reqs = original_max_num_running_reqs
                    self.max_num_active_reqs = original_max_num_active_reqs
                    if fallback_failed:
                        _restore_step_holdbacks()
                if self._rows_cut:
                    self._restore_unscheduled_drafts(scheduler_output)

        self._log_split_pool_free()
        self._record_resumed_prefill_ends(scheduler_output)

        # Step 5: Restore holdbacks
        self.running = self.running + running_holdback
        if aside is not None:
            self.running.insert(0, aside)
        if prefill_only_step and (self.prefill_pass_tokens or aside is not None):
            self._note_pass(aside, scheduler_output.num_scheduled_tokens)
        elif self._pass_only is not None:
            self._pass_debt += 1  # no prefill step came of it: the long prompt is next
        while self.holdback_queue:
            self.waiting.append(self.holdback_queue.popleft())
        # Put the grammar waiters back at the front, in their queue order. A
        # preemption can put a request in front of the shown waiter, so look for it
        # in the whole queue.
        if skipped_holdback:
            restored = skipped_holdback
            if visible_so and visible_so[0] in self.waiting:
                self.waiting.remove(visible_so[0])
                restored = so_waiters
            self.waiting.extendleft(reversed(restored))
        # Restore the waiters without a LoRA slot first in line, in their order.
        if lora_blocked:
            self.waiting.extendleft(reversed(lora_blocked))

        # Check if we can add JF tokens to requests (assuming we're in decode phase).
        is_jf_compatible = (
            not scheduler_output.scheduled_new_reqs and self.max_jump_forward_tokens > 0
        )
        if is_jf_compatible:
            self._inject_jump_forward_tokens(scheduler_output)

        # Step 6: Apply padding to prefill request
        scheduler_output = self._apply_padding_and_log_stats(scheduler_output)

        # Step 7: Attach grammar bitmask for structured outputs
        # Rows = logit rows (SO reqs + spec), NOT prompt tokens / prefill bucket
        # TODO: Consider upstreaming via SamplingMetadata instead of SchedulerOutput
        # With async scheduling, the engine gets the bitmask after it dispatches the
        # step and passes it to sample_tokens.
        if not self.scheduler_config.async_scheduling:
            grammar_output = self.get_grammar_bitmask(scheduler_output)
            if (
                grammar_output is not None
                and grammar_output.grammar_bitmask is not None
            ):
                scheduler_output._grammar_bitmask = grammar_output.grammar_bitmask
                scheduler_output._structured_output_request_ids = (
                    grammar_output.structured_output_request_ids
                )
                logger.debug(
                    "[SO] scheduler: attached bitmask ids=%s bitmask_shape=%s",
                    grammar_output.structured_output_request_ids,
                    grammar_output.grammar_bitmask.shape,
                )

        # Step 8: Update states
        self._update_state(scheduler_output)
        if scheduler_output.total_num_scheduled_tokens > 0:
            if self._measures_step_times():
                self._note_step_scheduled(scheduler_output)
            if interleave_decode_step:
                # The decodes' turn lasts decode_steps_per_prefill steps (more
                # with decode_target_ms / interleave_itl_guard).
                self._interleave_decode_steps += 1
                if self._interleave_decode_should_end(running_decodes):
                    self._prefill_steps_since_decode = 0
                    self._interleave_decode_steps = 0
            elif self._state == SchedulerState.ACTIVE_DECODE:
                self._prefill_steps_since_decode = 0
                self._interleave_decode_steps = 0
                self._interleave_subchunk_latch = None
            elif self._state == SchedulerState.ACTIVE_PREFILL:
                self._prefill_steps_since_decode += 1
                self._interleave_decode_steps = 0
                latch = getattr(self, "_interleave_subchunk_latch", None)
                if latch is not None:
                    self._interleave_subchunk_latch = (
                        (latch[0], latch[1] - 1) if latch[1] > 1 else None
                    )

        # Propagate preempted requests and prefix-cache resets so worker-side caches
        # (e.g. DSpark ring slots & ring prefix cache) stay strictly synchronized
        # across all TP ranks.
        pending_preempted = getattr(self, "_pending_preempted_req_ids", None)
        if pending_preempted:
            scheduler_output.preempted_req_ids = sorted(pending_preempted)
            pending_preempted.clear()
        reset_gen = int(getattr(self, "_prefix_cache_reset_gen", 0) or 0)
        if reset_gen > 0:
            scheduler_output.prefix_cache_reset_gen = reset_gen

        # Prefill-async pipeline: a producer whose prefill is now fully dispatched
        # no longer needs the batch-1 compute slot -- park it in the send-lane so
        # the next schedule() can admit the next prefill during this one's device
        # exec and NIXL send. Publish the parked IDs on the SchedulerOutput (custom
        # field, as with num_scheduled_tokens_padded): a parked request emits no
        # finished_req_ids, so a slot-stable runner needs this signal to free the row.
        # The V1 runner ignores it, already evicting unscheduled rows every step.
        if self._pure_producer:
            scheduler_output.parked_producer_req_ids = (
                self._release_dispatched_producers()
            )

        if self._eviction_log is not None and not self._eviction_log.failed:
            self._run_optional(
                "eviction_log",
                lambda: self._eviction_log.end_step(
                    self,
                    scheduler_output,
                    self.kv_cache_manager.block_pool.get_num_free_blocks(),
                ),
            )
        return scheduler_output

    def _share_verify_rows(self) -> None:
        """Cut each decoding request's drafts to its share of the verify rows (VLLM_NEURON_DSPARK_ROWS).

        Runs before the base scheduler on a step whose running requests all decode. The drafts are the ones the
        drafter proposed after the last step (``spec_token_ids``); the base scheduler then schedules a request's
        anchor and the drafts left, so the step's rows are the plan's. Drafts cut here are dropped (the drafter
        proposes anew after the step). A request whose last block accepted every draft ranks first. When the plan
        gives no request a draft, every request's drafts go and the step is a plain decode step.
        """
        self._rows_cut = []
        running = list(self.running)
        if not running or any(self._is_prefill_request(r) for r in running):
            return
        avail = [len(r.spec_token_ids or ()) for r in running]
        if not any(avail):
            return
        # Rank: the requests whose last block was accepted whole first, then the requests that had no block yet,
        # then the rest, the one drafted longest ago first (so no request starves behind others that keep missing).
        self._rows_clock += 1
        keys = []
        for i, r in enumerate(running):
            last = getattr(r, "_rows_last", None)  # (drafts sent, outputs before the step, step of the last draft)
            if last is None:
                keys.append((1, -1, i))
                continue
            sent, outputs, drafted_at = last
            whole = sent > 0 and r.num_output_tokens - outputs - 1 == sent
            keys.append((0 if whole else (1 if drafted_at < 0 else 2), drafted_at, i))
        rank = sorted(range(len(running)), key=keys.__getitem__)
        share_pad = dspark_rows.is_share_pad_enabled()
        planner_v2 = dspark_rows.is_planner_v2_enabled()
        min_per_req = dspark_rows.rows_min_per_req()
        padded_bucket = dspark_rows.padded_requests(len(running), self.num_seqs_buckets)
        ctx_bucket = 0
        if planner_v2:
            grid_map = getattr(self, "_decode_grid_ctx_by_bucket", None) or {}
            ctx_buckets = grid_map.get(padded_bucket) or getattr(self, "_decode_ctx_buckets", ())
            if ctx_buckets:
                max_len = max(
                    (
                        int(getattr(r, "num_computed_tokens", 0) or 0)
                        + 1
                        + len(getattr(r, "spec_token_ids", None) or ())
                        for r in running
                    ),
                    default=0,
                )
                ctx_bucket = next(
                    (c for c in ctx_buckets if c >= max_len),
                    int(getattr(self, "max_model_len", ctx_buckets[-1])),
                )
        if dspark_rows.is_confidence_adaptive_enabled():
            now = self._clock()
            confidences = []
            itls = []
            for r in running:
                c_vec = getattr(r, "_dspark_conf", None)
                if c_vec is None:
                    acc_rate = getattr(r, "_dspark_acc_ema", None)
                    if acc_rate is not None:
                        # Floor fallback conditional survival at 0.55 so a transient rejection
                        # streak dials down tail drafts without ever starving a request to 0-1
                        # drafts where it cannot recover.
                        p = min(0.95, max(0.55, float(acc_rate)))
                        c_vec = [p] * self.num_spec_tokens
                confidences.append(c_vec)
                started = getattr(r, "_dspark_decode_started_at", None)
                if started is not None and r.num_output_tokens > 0:
                    itls.append(max(1e-4, (now - started) / float(r.num_output_tokens)))
                else:
                    itls.append(None)
            valid_itls = sorted(v for v in itls if v is not None)
            med_itl = valid_itls[len(valid_itls) // 2] if valid_itls else None
            itl_weights = []
            for r, req_itl in zip(running, itls):
                out_toks = max(0, int(r.num_output_tokens))
                short_boost = (
                    1.25
                    if out_toks < 64
                    else (1.0 + 0.25 * max(0.0, (256.0 - out_toks) / 192.0))
                )
                lag_boost = (
                    min(1.6, max(1.0, req_itl / med_itl))
                    if (req_itl is not None and med_itl is not None and med_itl > 0.0)
                    else 1.0
                )
                itl_weights.append(short_boost * lag_boost)
            if planner_v2:
                bucket_costs = {
                    key[1]: t
                    for key, t in self._rows_graph_time_ema.items()
                    if len(key) == 3 and key[0] == padded_bucket and key[2] == ctx_bucket
                }
            else:
                bucket_costs = {
                    key[1]: t
                    for key, t in self._rows_graph_time_ema.items()
                    if len(key) == 2 and key[0] == padded_bucket
                }
            plan = dspark_rows.plan_step_confidence(
                avail,
                confidences,
                self.num_spec_tokens,
                self._rows_graphs,
                self.num_seqs_buckets,
                itl_weights=itl_weights,
                graph_costs=bucket_costs or None,
                min_prob=dspark_rows.confidence_min_prob(),
                share_pad_row=share_pad,
                planner_v2=planner_v2,
                min_drafts_per_req=min_per_req,
            )
        else:
            plan = dspark_rows.plan_step(
                avail,
                self.num_spec_tokens,
                self._rows_graphs,
                self.num_seqs_buckets,
                rank,
                share_pad_row=share_pad,
                min_drafts_per_req=min_per_req,
            )
        if plan is not None:
            self._last_planned_rows_graph = (
                (plan.padded_reqs, plan.graph_rows, ctx_bucket)
                if planner_v2
                else (plan.padded_reqs, plan.graph_rows)
            )
        else:
            self._last_planned_rows_graph = None
        drafts = plan.drafts if plan is not None else (0,) * len(running)
        self._rows_cut = []
        for r, d in zip(running, drafts):
            before = getattr(r, "_rows_last", None)
            if d < len(r.spec_token_ids or ()):
                self._rows_cut.append((r, list(r.spec_token_ids), before))
            r.spec_token_ids = list(r.spec_token_ids)[:d]
            r._rows_last = (
                d,
                r.num_output_tokens,
                self._rows_clock if d > 0 else (before[2] if before else -1),
            )
        if plan is None:
            self.rows_stats["plain_steps"] += 1
            self.rows_stats["plain_rows"] += len(running)
        else:
            self.rows_stats["spec_steps"] += 1

    def _restore_unscheduled_drafts(self, scheduler_output: "SchedulerOutput") -> None:
        """Give back the drafts that ``_share_verify_rows`` cut from a request the base scheduler did not schedule.

        The base clears ``spec_token_ids`` of each request it schedules, and the drafter proposes anew after the
        step. A request left out of the step (the token budget ran out first) keeps the cut list, and nothing
        proposes for it again, so its next step would start from fewer drafts than the drafter made. Its tokens did
        not move, so the whole proposal is still valid; its rank record goes back too, since no block was sent.
        """
        scheduled = scheduler_output.num_scheduled_tokens
        for r, drafts, last in self._rows_cut:
            if r.request_id in scheduled or r.request_id not in self.requests or r.status != RequestStatus.RUNNING:
                continue
            r.spec_token_ids = drafts
            r._rows_last = last
        self._rows_cut = []

    def _drafting_slots(self) -> int:
        """Return the input slots per request that the base scheduler keeps free for drafting.

        DSpark with K = 7 keeps K - 1 = 6. Zero without speculative decoding.
        """
        spec = self.vllm_config.speculative_config
        return spec.max_num_new_slots_for_drafting if spec is not None else 0

    @contextmanager
    def _prefill_chunk_budget(
        self, prefill_only_step: bool, chunk_cap: int | None = None
    ):
        """Give a prefill-only step the same chunk budget as a server without drafting,
        or temporarily cap it to a DCP-aligned compiled sub-chunk ``chunk_cap`` when
        ``interleave_itl_guard`` protects at-risk young decode requests."""
        slots = self._drafting_slots() if prefill_only_step else 0
        config = self.scheduler_config
        orig_budget = config.max_num_batched_tokens
        if prefill_only_step and chunk_cap is not None and 0 < chunk_cap < orig_budget:
            config.max_num_batched_tokens = chunk_cap + slots
            try:
                yield
            finally:
                config.max_num_batched_tokens = orig_budget
            return
        if slots <= 0:
            yield
            return
        config.max_num_batched_tokens = orig_budget + slots
        try:
            yield
        finally:
            config.max_num_batched_tokens = orig_budget

    def _call_base_schedule(self, throttle_prefills: bool = False) -> "SchedulerOutput":
        """Delegate to base vllm Scheduler. Override for async behavior."""
        return Scheduler.schedule(self, throttle_prefills)

    def _make_cached_request_data(
        self,
        running_reqs,
        resumed_reqs,
        num_scheduled_tokens,
        spec_decode_tokens,
        req_to_new_blocks,
    ):
        """Cached-request data whose ``all_token_ids`` holds only the output tail.

        The base scheduler copies the whole token list (prompt and output) of every request
        that the previous step did not schedule. With decode and prefill steps interleaved
        that is every request of the other kind at each switch: 0.2 ms per request at
        125,000 prompt tokens, 13 ms for 64 requests. The only reader, the model runner's
        ``_update_states``, takes ``all_token_ids[req_id][-num_output_tokens:]`` of a request
        that is not in its batch, so the last ``num_output_tokens`` entries are the same
        list that it gets from the full copy. The entry stays a snapshot (a slice), and
        ``VLLM_NEURON_TAIL_TOKEN_IDS=0`` gives back the full copy.
        """
        if not self._tail_token_ids or self.use_v2_model_runner:
            return super()._make_cached_request_data(
                running_reqs,
                resumed_reqs,
                num_scheduled_tokens,
                spec_decode_tokens,
                req_to_new_blocks,
            )
        # The base fills all_token_ids only when it is not the V2 runner's scheduler. Ask
        # for none, and fill the same requests here.
        self.use_v2_model_runner = True
        try:
            data = super()._make_cached_request_data(
                running_reqs,
                resumed_reqs,
                num_scheduled_tokens,
                spec_decode_tokens,
                req_to_new_blocks,
            )
        finally:
            self.use_v2_model_runner = False
        previous = self.prev_step_scheduled_req_ids
        for req in itertools.chain(running_reqs, resumed_reqs):
            req_id = req.request_id
            if req_id not in previous:
                n = req.num_output_tokens + req.num_output_placeholders
                data.all_token_ids[req_id] = req.all_token_ids[-n:] if n > 0 else []
        return data

    def _drop_lone_spec_padding(self, scheduler_output: "SchedulerOutput") -> None:
        """Undo #55126 padding when no running request is scheduled.

        Runs before the counts advance. With running decodes in the step the
        padding is the 0.29 behaviour and is kept.
        """
        spec = scheduler_output.scheduled_spec_decode_tokens
        if self.num_spec_tokens <= 0 or not spec:
            return
        cached = scheduler_output.scheduled_cached_reqs
        if any(rid not in cached.resumed_req_ids for rid in cached.req_ids):
            return
        width = 1 + self.num_spec_tokens
        for req_id, draft_ids in list(spec.items()):
            if any(t != -1 for t in draft_ids):
                continue
            if scheduler_output.num_scheduled_tokens.get(req_id) != width:
                continue
            scheduler_output.num_scheduled_tokens[req_id] = 1
            scheduler_output.total_num_scheduled_tokens -= len(draft_ids)
            del spec[req_id]

    def _update_after_schedule(self, scheduler_output: "SchedulerOutput") -> None:
        self._drop_lone_spec_padding(scheduler_output)
        super()._update_after_schedule(scheduler_output)

    def _inject_jump_forward_tokens(self, scheduler_output: "SchedulerOutput") -> None:
        """Update requests with JF tokens and advance grammar FSM so
        that we sample the next token correctly with the JF NEFF."""
        if not self._pending_jf_tokens:
            return

        # Reset this request's JF tokens to empty
        scheduler_output._jf_decode_tokens = {}

        # The JF graph gives every row of the step 1 + max_jump_forward_tokens
        # tokens, and the decode attention places them in the last positions
        # of the row's KV window, after its cached prefix. The window holds at
        # least max_model_len positions. A row whose cached prefix reaches into
        # those positions would lose part of it, so a step with such a row
        # runs without JF tokens. Drop the JF tokens of the scheduled requests:
        # the grammar accepts this step's sampled token, and update_from_output
        # computes new JF tokens after it.
        row_width = 1 + self.max_jump_forward_tokens
        for req_id, num_scheduled in scheduler_output.num_scheduled_tokens.items():
            request = self.requests.get(req_id)
            if (
                request is not None
                and request.num_computed_tokens - num_scheduled + row_width
                > self.max_model_len
            ):
                for scheduled_req_id in scheduler_output.num_scheduled_tokens:
                    self._pending_jf_tokens.pop(scheduled_req_id, None)
                return

        for req_id in list(scheduler_output.num_scheduled_tokens.keys()):
            if req_id not in self._pending_jf_tokens:
                continue

            # Take the min(len(jf_tokens[req]), self.max_jump_forward_tokens)
            # JF tokens for this req.
            jf_tokens = self._pending_jf_tokens.pop(req_id)[
                : self.max_jump_forward_tokens
            ]
            if not jf_tokens:
                continue

            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                continue

            # Check if we can fit JF tokens in remaining slots,
            # after accounting for the to-be-sampled token.
            allowed = self._jf_slots_available(request)
            if allowed <= 0:
                continue
            if allowed < len(jf_tokens):
                logger.info(
                    "JF: req=%s trimming jump span %d -> %d to fit KV/"
                    "max_model_len headroom.",
                    req_id,
                    len(jf_tokens),
                    allowed,
                )
                jf_tokens = jf_tokens[:allowed]

            # Advance the grammar FSM by the JF tokens
            # so we can properly sample the next token
            if self._grammar_constrains_now(request):
                so_req = request.structured_output_request
                grammar = so_req.grammar if so_req is not None else None
                if grammar is not None and not grammar.is_terminated():
                    prev_processed = grammar.num_processed_tokens
                    if not grammar.accept_tokens(req_id, jf_tokens):
                        # rollback on prev accepted so we don't mess up future FSM bitmasks
                        accepted = grammar.num_processed_tokens - prev_processed
                        if accepted > 0:
                            grammar.rollback(accepted)
                        logger.error(
                            "JF: grammar rejected its own jump tokens %s for "
                            "req=%s — skipping JF injection this step.",
                            jf_tokens,
                            req_id,
                        )
                        continue

            # Set the JF tokens we must processed for this request.
            # Advance request params such as (total) scheduled tokens
            # and compute tokens.
            scheduler_output._jf_decode_tokens[req_id] = jf_tokens
            scheduler_output.num_scheduled_tokens[req_id] += len(jf_tokens)
            scheduler_output.total_num_scheduled_tokens += len(jf_tokens)
            request.num_computed_tokens += len(jf_tokens)
            # update_from_output subtracts the scheduled count, JF tokens
            # included, from the in-flight count. Without this the count goes
            # negative, and the KV manager then treats tokens as processed
            # that are not and frees sliding-window blocks still in use.
            request.num_in_flight_tokens += len(jf_tokens)

            # JF statistics logging
            self._jf_total_injections += 1
            self._jf_total_tokens_injected += len(jf_tokens)
            avg = self._jf_total_tokens_injected / self._jf_total_injections
            logger.info(
                "Jump-forward: req=%s injecting %d tokens (avg=%.1f, total_inj=%d)",
                req_id,
                len(jf_tokens),
                avg,
                self._jf_total_injections,
            )

    def _compute_jump_forward_tokens(
        self, grammar, tokenizer, output_token_ids: list[int]
    ) -> list[int]:
        """Tokenize the jump forward string returned by xgrammar."""
        matcher = grammar.matcher
        jf_string = matcher.find_jump_forward_string()
        if not jf_string:
            return []

        old_decoded = tokenizer.decode(output_token_ids, skip_special_tokens=True)
        new_decoded = old_decoded + jf_string
        new_output_ids = tokenizer.encode(new_decoded, add_special_tokens=False)

        if len(new_output_ids) <= len(output_token_ids):
            return []

        # If the old and new prefix (after retokenization) have the same token
        # sequence, then we can just accept the newly generated tokens.
        # If not, naively tokenize the JF string.
        if new_output_ids[: len(output_token_ids)] != output_token_ids:
            token_ids = tokenizer.encode(jf_string, add_special_tokens=False)
        else:
            token_ids = new_output_ids[len(output_token_ids) :]

        return token_ids

    def _jf_slots_available(self, request) -> int:
        """Compute the number of slots we can use for JF tokens."""
        num_computed = request.num_computed_tokens
        managers = self.kv_cache_manager.coordinator.single_type_managers

        group_headroom = None
        for manager in managers:
            blocks = manager.req_to_blocks.get(request.request_id)
            if not blocks:
                # No blocks tracked for this group → no tail to ride in.
                return 0
            # -1 for the actual sampled token
            headroom = len(blocks) * manager.block_size - num_computed - 1
            if group_headroom is None or headroom < group_headroom:
                group_headroom = headroom

        if group_headroom is None:
            group_headroom = 0

        # Reserve one token of max_model_len headroom for
        # the truly-sampled token.
        model_len_headroom = self.max_model_len - num_computed - 1
        return max(0, min(group_headroom, model_len_headroom))


class NeuronAsyncScheduler(NeuronScheduler, AsyncScheduler):
    """
    Async Neuron scheduler combining:
    - NeuronScheduler: Neuron-specific scheduling (holdback, prefill/decode separation, padding)
    - AsyncScheduler: Output placeholders, async token handling
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        structured_output_manager: "StructuredOutputManager",
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: "MultiModalRegistry | None" = None,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=structured_output_manager,
            block_size=block_size,
            hash_block_size=hash_block_size,
            mm_registry=mm_registry,
            include_finished_set=include_finished_set,
            log_stats=log_stats,
        )

    def _call_base_schedule(self, throttle_prefills: bool = False) -> "SchedulerOutput":
        """Override to use AsyncScheduler.schedule() instead of Scheduler.schedule().

        NeuronScheduler.schedule() calls this method to delegate to the base scheduler.
        For async scheduling, we need AsyncScheduler's behavior.
        """
        return AsyncScheduler.schedule(self, throttle_prefills)

    def _update_after_schedule(self, scheduler_output: "SchedulerOutput") -> None:
        """Override to suppress spec-token placeholders near max_model_len.

        ``AsyncScheduler._update_after_schedule`` unconditionally sets
        ``request.spec_token_ids = [-1] * num_spec_tokens`` so the next
        scheduling step reserves ``1 + num_spec`` slots per request. Near
        ``max_model_len``, the scheduler's own trim logic
        (``num_new = min(1 + num_spec, max_model_len - 1 - num_computed)``)
        then produces partial shapes (e.g. 3 or 2 tokens instead of 4).
        Those partial shapes trigger a recompile against the target NEFF
        that was only warmed for the full ``1 + num_spec`` bucket.

        On Neuron the draft NEFF is a single compiled graph with fixed
        input shape, so we can't vary draft count per request. The clean
        transition is: near max_model_len, stop proposing drafts entirely
        and fall through to the non-spec target NEFF (which is warmed at
        ``decode_b{bs}_s1``). We signal "no drafts next step" by clearing
        ``spec_token_ids`` instead of setting placeholders, whenever the
        next step's full spec bucket wouldn't fit within max_model_len.

        Engine-core-side note: ``post_step`` only calls
        ``update_draft_token_ids`` when async scheduling is disabled
        (see ``vllm/v1/engine/core.py``). So the worker's
        ``take_draft_token_ids`` value is never propagated to the scheduler
        in async mode; the placeholder must be gated here instead.
        """
        # Advance num_computed_tokens via the plain Scheduler path, skipping
        # AsyncScheduler's unconditional placeholder injection.
        self._drop_lone_spec_padding(scheduler_output)
        Scheduler._update_after_schedule(self, scheduler_output)

        # Re-apply AsyncScheduler's bookkeeping. The placeholder-count
        # increment (``+= 1 + cur_num_spec_tokens``) is required for both
        # spec and non-spec async paths — ``_update_request_with_output``
        # decrements it once per emitted token, so skipping the increment
        # would assert-fail. The spec-only logic (sticky disable near
        # max_model_len, ``spec_token_ids`` placeholder injection) is
        # gated on ``num_spec_tokens > 0``.
        spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
        # Scheduler trims when `num_new = min(1 + num_spec, max_model_len - 1 - num_computed)`
        # falls below `1 + num_spec`. To avoid trim: `num_computed <= max_model_len - 2 - num_spec`.
        # Note: `num_computed` can TEMPORARILY go back down when
        # `update_from_output` applies rejection correction from an
        # in-flight step. That can make a previously-disabled spec
        # placeholder re-enable, producing positions that regress into
        # slots already written by later steps. We keep a sticky
        # ``_async_spec_disabled`` flag per request to prevent that
        # oscillation: once disabled, stays disabled for the rest of the
        # request's lifetime.
        # Extra margin (another 1+num_spec) so we transition to non-spec
        # before the last "safe" spec step. In async mode, the spec→non-spec
        # transition step fires the fallback path in the worker because the
        # previous step's sampled-token future has shape [bs, num_spec+1]
        # while the current non-spec input_ids is [bs]. That fallback
        # materializes async output and rebuilds inputs — but reads
        # input_ids from positions still reflecting the scheduler's
        # OPTIMISTIC num_computed_tokens (off by the previous step's
        # rejections). Transitioning earlier avoids the last spec step,
        # which tends to have heavy rejection near max_model_len.
        is_spec = self.num_spec_tokens > 0
        safe_num_computed = (
            self.max_model_len - 3 - 2 * self.num_spec_tokens if is_spec else 0
        )
        added_placeholders: dict[str, int] = {}
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[req_id]
            if request.is_prefill_chunk:
                continue

            scheduler_output.pending_structured_output_tokens |= (
                request.use_structured_output and request.num_output_placeholders > 0
            )
            cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))
            added = 1 + cur_num_spec_tokens
            request.num_output_placeholders += added
            added_placeholders[req_id] = added
            if not is_spec:
                continue
            # Sticky: once disabled for this request, stay disabled.
            disabled = getattr(request, "_async_spec_disabled", False)
            if not disabled and request.num_computed_tokens > safe_num_computed:
                disabled = True
                request._async_spec_disabled = True
            if disabled:
                request.spec_token_ids = []
            else:
                request.spec_token_ids = self._spec_token_placeholders
        if added_placeholders:
            scheduler_output._neuron_added_placeholders = added_placeholders
