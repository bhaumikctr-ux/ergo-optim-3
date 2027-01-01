# SPDX-License-Identifier: Apache-2.0
"""
vLLM Neuron Environment Variables Configuration

This module provides centralized environment variable management for vLLM Neuron

All environment variables are:
- Lazily evaluated when accessed
- Type-safe with proper validation
- Prefixed with VLLM_NEURON_ for namespace isolation
"""

import functools
import glob
import logging
import math
import os
import subprocess
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Optional

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    # Core System Variables
    VLLM_NEURON_CPU_MODE: bool = False
    VLLM_NEURON_CPU_COMPILE: bool = False
    VLLM_NEURON_LOG_LEVEL: str = "INFO"
    VLLM_NEURON_DEBUG_MODE: bool = False
    # Experimental: allow MoE / expert parallelism with data_parallel_size > 1
    # on the V2 runner. Single-phase traffic only: mixed prefill/decode phases
    # across the EP-spanning DP group raise at runtime (no cross-rank phase
    # coordination). The production posture is disaggregated inference, whose
    # decode fleet is phase-homogeneous by construction -- this gate is how a
    # DI decode fleet (or a single-phase test) opts in.
    VLLM_NEURON_ALLOW_V2_WIDE_EP: bool = False
    VLLM_NEURON_BARRIER_TIMEOUT: int = 3600
    VLLM_NEURON_DISABLE_PARALLEL_TRACE: bool = False
    # Select a guard filter for torch.compile. See
    # get_precompile_guard_filter_fn(). "" keeps every guard.
    VLLM_NEURON_PRECOMPILE_GUARD_FILTER: str = ""
    # Scheduler options; when set, each overrides the neuron_config key of the
    # same name. See NeuronScheduler.__init__.
    VLLM_NEURON_PREFILL_CHUNKS_PER_DECODE_STEP: Optional[str] = None
    VLLM_NEURON_DECODE_STEPS_PER_PREFILL: Optional[str] = None
    VLLM_NEURON_DECODE_TARGET_MS: Optional[str] = None
    VLLM_NEURON_PREFIX_REFRESH_S: Optional[str] = None
    VLLM_NEURON_TTFT_GUARD_S: Optional[str] = None
    VLLM_NEURON_TTFT_GUARD_TARGET_MS: Optional[str] = None
    VLLM_NEURON_WAITING_ORDER: Optional[str] = None
    VLLM_NEURON_WAITING_ORDER_AGE_S: Optional[str] = None
    VLLM_NEURON_WAITING_ORDER_BOOST: Optional[str] = None
    VLLM_NEURON_WAITING_SKIP_S: Optional[str] = None
    VLLM_NEURON_PREFILL_PASS_TOKENS: Optional[str] = None
    # Opt 5: adaptive prefill pass-through debt ratio and max-wait starvation bound (host-only).
    VLLM_NEURON_PREFILL_PASS_DEBT_RATIO: Optional[str] = None
    VLLM_NEURON_PREFILL_PASS_MAX_WAIT_S: Optional[str] = None
    # Per-request projected-ITL interleave guard + risk-gated prefill sub-chunking.
    # Default off (0); host-only scheduler options (hot-toggleable via control file).
    VLLM_NEURON_INTERLEAVE_ITL_GUARD: Optional[str] = None
    VLLM_NEURON_INTERLEAVE_ITL_GUARD_OSL: Optional[str] = None
    VLLM_NEURON_INTERLEAVE_MAX_DECODE_STEPS: Optional[str] = None
    VLLM_NEURON_INTERLEAVE_SUBCHUNK_TOKENS: Optional[str] = None
    VLLM_NEURON_INTERLEAVE_MIN_DECODE_CONCURRENCY: Optional[str] = None
    # Opt-in Stage 1 throughput scheduler controls (all default off; host-only).
    VLLM_NEURON_INTERLEAVE_SUBCHUNK_GUARD: Optional[str] = None
    VLLM_NEURON_WAITING_FIT_FIRST: Optional[str] = None
    VLLM_NEURON_PRIORITIZE_COMPLETED_KV_HOLDING: Optional[str] = None
    # Opt 4: 3-tier elastic ITL-guarded prefill chunking + closed-loop B-Cap decode admission governor (default off).
    VLLM_NEURON_INTERLEAVE_ELASTIC_TIERS: Optional[str] = None
    VLLM_NEURON_DECODE_ADMISSION_ITL_MARGIN_MS: Optional[str] = None
    VLLM_NEURON_DECODE_ADMISSION_ITL_MIN_SEQS: Optional[str] = None
    # Path of a key=value file the scheduler re-reads for the scheduler
    # options above while the server runs (benchmark sweeps). See NeuronScheduler.
    VLLM_NEURON_SCHEDULER_CONTROL_FILE: Optional[str] = None
    # Path of a jsonl file for the prefix-cache eviction and request admission log
    # (rank 0 only; unset: off). The control file's eviction_log key switches it on
    # and off while the server runs; this is its start-up value. See
    # vllm_neuron/vllm/core/eviction_log.py.
    VLLM_NEURON_EVICTION_LOG: Optional[str] = None
    # File the scheduler appends one jsonl record per engine step to (sched_ms, step
    # time, engine gap, kind, rows, tokens; engine-core process only, workers are not
    # timed). Unset: no trace, no file. See
    # vllm_neuron/vllm/core/step_trace.py. The control file's step_trace key switches
    # it on and off while the server runs; this is its start-up value.
    VLLM_NEURON_STEP_TRACE: Optional[str] = None
    # Path prefix of the worker-side per-step host trace: one jsonl line per step in
    # <prefix>.<pid>.jsonl (gap before the step, update, input preparation, launch,
    # sampling). Reads clocks only, never waits for the device. Unset: off, nothing is
    # wrapped. See vllm_neuron/vllm/worker/host_step_trace.py.
    VLLM_NEURON_HOST_TRACE: Optional[str] = None
    # Re-add an evicted request to the runner's persistent batch from numpy arrays kept
    # from its first add, not from its Python lists. Default 0: the stock InputBatch. See
    # vllm_neuron/vllm/worker/neuron_input_batch.py.
    VLLM_NEURON_INPUT_BATCH_CACHE: bool = False
    # Verify-step input preparation reuses what a step shares with the last one: the device
    # copies derived from a block table that did not change (the full-table clone, the
    # trimmed table, the row-to-request tensor of a repeated row layout), and the
    # sliding-window table check goes by table version, not by comparing the whole table.
    # The tensors keep the values and shapes of the old path. Default 0: rebuild each step.
    # See NeuronModelRunner._spec_prep_cache_on.
    VLLM_NEURON_SPEC_PREP_CACHE: bool = False
    # Sliding-window groups: upload the whole block table only for a step that reads it (a
    # prefill). A decode step uploads its window, and gets a constant in place of the whole
    # table, which no graph reads there unless async speculative decoding corrects positions
    # on the device (then this switch does nothing). Default 0: upload on every change.
    # See NeuronModelRunner._swa_table_on_demand.
    VLLM_NEURON_SWA_TABLE_ON_DEMAND: bool = False
    # Pipeline host async work across prefill steps: (1) on disjoint pure-prefill steps,
    # defer materializing the previous step's async output until after this prefill's
    # target forward is queued on the NPU and before draft proposal; (2) reap prefill
    # draft tensors at depth 2 after the next step submits instead of syncing .cpu()
    # inside sample_tokens().
    # Host only (no graph or compile-cache changes). Default 0: synchronous behavior.
    VLLM_NEURON_PREFILL_ASYNC_PIPELINE: bool = False
    # Opt-in fractional auto-sizing for the sliding-window pool under VLLM_NEURON_KV_SPLIT_POOL=1
    # when VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS is unset (e.g. 0.35 -> ~19K sliding / ~32K global
    # on MXFP4). Clamped above sliding_blocks_rule() and below total - min_global. Default 0: off.
    VLLM_NEURON_KV_SPLIT_SLIDING_AUTO_FRAC: float = 0.0
    # The scheduler hands the runner the output tail of a request it does not hold, not a
    # copy of the whole prompt and output. Default 0: the full copy. See
    # NeuronScheduler._make_cached_request_data.
    VLLM_NEURON_TAIL_TOKEN_IDS: bool = False
    # Extra prefill row buckets below max_num_batched_tokens, e.g. "512,1024": a short last
    # chunk then runs in the smallest bucket that holds it, not padded to the full chunk. The
    # scheduler, the runner and the warm-up all read it through resolve_num_batched_tokens_buckets.
    # Unset: the configured buckets only. See vllm_neuron/utils/bucket_utils.py.
    VLLM_NEURON_PREFILL_TAIL_BUCKETS: Optional[str] = None
    # Several requests in one prefill chunk: the most requests one chunk carries. Unset, empty,
    # 0 or 1: one request per chunk (stock). Needs the Ergo flat prefill path. See
    # vllm_neuron/utils/prefill_pack.py.
    VLLM_NEURON_PREFILL_PACK: Optional[str] = None
    # DSpark together with the split KV pool and packed prefill, which refuse speculative decoding while
    # this is off. Default 0. See vllm_neuron/utils/dspark_stack.py.
    VLLM_NEURON_DSPARK_STACK: bool = False
    # Give the draft model the target's embedding and LM head before the draft weights load, so
    # the load allocates no placeholder copies of them. Default 0: the placeholders, aliased later.
    # See vllm_neuron/vllm/spec_decode/dflash.py.
    VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD: bool = False
    # Opt-in async CPU offloading store coalescing & flush-priority reap (default 0).
    VLLM_NEURON_OFFLOAD_STORE_COALESCE: bool = False
    # Opt-in skip MADV_NOHUGEPAGE on host KV offload buffers (default 0).
    VLLM_NEURON_OFFLOAD_HUGEPAGES: bool = False
    # Number of spawn worker processes for the EPD Router's HF preprocessing pool.
    VLLM_NEURON_EPD_PREPROC_WORKERS: int = 8
    VLLM_NEURON_EPD_PREPROC_WORKER_THREADS: int = 4
    VLLM_NEURON_EPD_SHM_BUFFER_BYTES: int = 8 * 1024 * 1024 * 1024
    # TODO: Remove VLLM_NEURON_SWITCH_CC and derive topology from instance type.
    VLLM_NEURON_SWITCH_CC: bool = False
    VLLM_NEURON_MIN_KV_BUDGET_GIB: float = 1.0
    VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION: float = 0.30
    VLLM_NEURON_RESERVED_HEADROOM_GIB: float | None = None
    # Split KV block-id space: global (FP8) layers and sliding (BF16) layers get their
    # own block pools and buffers. Off by default. See patches/split_kv_pool_patch.py.
    VLLM_NEURON_KV_SPLIT_POOL: bool = False
    VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS: int = 4600
    VLLM_NEURON_KV_SPLIT_CONCURRENT_PREFILLS: int = 1
    VLLM_NEURON_WORKER_TERMINATION_TIMEOUT: int = 5
    VLLM_NEURON_NIXL_PROGRESS_THREAD_DELAY_US: int = 0
    # Build the NIXL agent with reader-writer thread sync. On by default; 0 keeps NIXL's NONE.
    VLLM_NEURON_NIXL_THREAD_SYNC_RW: bool = True
    VLLM_NEURON_BATCH_QUEUE_DEPTH: int = 0
    # Bound the vLLM shm_broadcast reader spin. On by default, because an unbounded
    # spin holds one core per reader. Set it to 0 to keep upstream's timing.
    VLLM_NEURON_SHM_READER_SPIN_PATCH: bool = True
    # sys.setswitchinterval for a worker process. 0 keeps CPython's default.
    VLLM_NEURON_GIL_SWITCH_INTERVAL_S: float = 0.0
    # Offset added to the MPExecutor collective and root-comm base ports.
    # `make test` sets a different offset per concurrent build-time pass so the
    # passes do not collide on a rendezvous port. Default 0 keeps the production
    # ports.
    VLLM_NEURON_MPEXECUTOR_PORT_OFFSET: int = 0
    VLLM_NEURON_DISABLE_NKI_KERNELS: bool = False
    # Give each internal-DP API worker its own SO_REUSEPORT listener so the kernel
    # spreads client connections evenly. ON by default; set "0" for the shared socket.
    VLLM_NEURON_API_SERVER_REUSEPORT: bool = True
    # The fused GPT-OSS tail has ONE flag, and it defaults ON. Its entry in
    # environment_variables below carries the default and the parsing.
    VLLM_NEURON_GPT_OSS_TAIL_KERNEL: bool = True
    # GPT-OSS decode giga-kernel fusions. Each one is OFF by default, because each
    # one removes a host computation and needs its own accuracy gate.
    VLLM_NEURON_MEGA_FUSE_EMBED: bool = False
    VLLM_NEURON_MEGA_FUSE_EMBED_HIDDEN: bool = False
    VLLM_NEURON_MEGA_FUSE_ROPE: bool = False
    VLLM_NEURON_QWEN3_INTREE_MLP: bool = True
    # In-tree Qwen3-32B BF16 decode MLP kernel. OFF by default: first draft,
    # needs hardware validation before it can default on.
    VLLM_NEURON_QWEN3_INTREE_MLP_BF16: bool = False
    # LNC1 a2a-fused sequence-parallel decode boundaries. ON by default; set "0"
    # to disable sequence-parallel decode entirely (kill switch): the a2a
    # composers are the only sequence-parallel decode path, so a refused shape
    # or a disabled flag keeps the all-reduce path.
    VLLM_NEURON_QWEN3_SP_A2A: bool = True
    # Route the Qwen3-ASR audio-encoder MLP through the shared nkilib NKI MLP
    # kernel (skip_gate + GELU) instead of raw aten matmuls. OFF by default: the
    # nkilib skip_gate/GELU kernel path is not yet exercised by a shipping model
    # (the Qwen3-VL vision tower keeps the raw-matmul path for the same reason),
    # so it needs a hardware accuracy gate before it can default on.
    VLLM_NEURON_ASR_AUDIO_MLP_NKI: bool = False
    # Gather the fused sampling tail's rows with ONE all_gather over the 128-rank lm_head TP
    # group, in place of all_gather[TP] followed by all_gather[lm_head_dp].
    VLLM_NEURON_TAIL_FLAT_ROW_GATHER: bool = False
    VLLM_NEURON_ATTN_MASK_TORCH: bool = False
    VLLM_NEURON_ATTN_PV_SWAP: bool = False
    # Run the whole EAGLE3 draft step of a GPT-OSS decode server as one fused NKI kernel.
    # OFF by default. The torch draft is the reference.
    VLLM_NEURON_DRAFT_GIGA_KERNEL: bool = False
    # Host RAM (tmpfs) directory for staged LoRA adapter files. All TP workers on
    # a host share one copy. The default is /dev/shm/vllm_neuron_lora_cache_<uid>.
    # An empty string reads adapter files in place.
    VLLM_NEURON_LORA_LOCAL_CACHE_DIR: str = "/dev/shm/vllm_neuron_lora_cache_<uid>"
    # Maximum number of staged LoRA adapter files to keep in that directory.
    VLLM_NEURON_LORA_LOCAL_CACHE_MAX: int = 64
    # Maximum total size of the staged LoRA adapter files, in GB. The files are
    # in host RAM and count against the memory limit of the container.
    VLLM_NEURON_LORA_LOCAL_CACHE_MAX_GB: float = 16.0
    # Attention window of the DSpark drafter, in tokens (capped by the
    # checkpoint's sliding_window). Its KV ring holds window + block_size rows
    # per tracked request. Unset (None) serves the window the checkpoint ships
    # (32768 for Amazon-FMR/Ergo-dspark); set 4096 for the earlier reduced window.
    VLLM_NEURON_DSPARK_WINDOW: int | None = None
    # DSpark drafter attention over its KV ring: 0 = torch (gathers every request's ring and runs in FP32),
    # 1 = NKI ring attention kernel (reads the ring in place and visits only the ring rows a request has
    # filled). Same math on the same BF16 ring.
    VLLM_NEURON_DSPARK_RING_KERNEL: int = 0
    # 1 = split DSpark NKI ring attention tiles across both LNC=2 NeuronCores (even/odd tiles + SBUF sendrecv
    # online-softmax merge) instead of running both cores redundantly. Requires VLLM_NEURON_DSPARK_RING_KERNEL=1
    # and LNC=2. Default 0 preserves the existing single-core-write kernel.
    VLLM_NEURON_DSPARK_RING_LNC2: int = 0
    # 1 = keep finished requests' DSpark KV rings warm in an LRU pool keyed by deterministic prompt-prefix
    # hashes so multi-turn prefix-cache hits inherit the parent turn's warm 32K draft ring instead of wiping it.
    # Default 0 preserves FIFO slot allocation and unconditional free_slot().
    VLLM_NEURON_DSPARK_RING_PREFIX_CACHE: int = 0
    # Optional extra standby HBM ring slots for VLLM_NEURON_DSPARK_RING_PREFIX_CACHE=1 (0 = reuse max_num_seqs
    # slots with zero extra HBM). Accounted in backbone.ring_bytes() for KV budget sizing.
    VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS: int = 0
    # Optional Host-RAM warm DSpark ring cache capacity in slots (0 = off; lives in CPU RAM with zero HBM cost).
    # Requires VLLM_NEURON_DSPARK_RING_PREFIX_CACHE=1.
    VLLM_NEURON_DSPARK_RING_HOST_SLOTS: int = 0
    # 1 = each ring slot lives on one group of ranks instead of all of them. With more ranks than draft KV heads
    # (64 ranks, 8 heads) every KV head is replicated on ranks / heads = 8 ranks, and so was its whole ring. Now a
    # slot's ring is on one rank of the 8, which computes all 8 query heads of its KV head for the requests it holds:
    # ring memory / 8 and ring reads / 8 at a full batch. Needs num_key_value_heads to divide the rank count.
    VLLM_NEURON_DSPARK_GROUP_RING: int = 0
    # 1 = allow single-DP (dp_size == 1) early partial-prefill DSpark skip even when
    # _group_spec_enabled would otherwise inhibit it, skipping dummy draft dispatch cleanly.
    # Default 0 preserves legacy behavior.
    VLLM_NEURON_DSPARK_GROUP_RING_EARLY_SKIP: int = 0
    # 1 = a DSpark server with an explicit num_seqs_buckets list also gets the small request buckets whose verify
    # steps stay at 64 rows or fewer (batch x (K + 1)), so a step with few requests does not pad to the largest one.
    VLLM_NEURON_DSPARK_VERIFY_BUCKETS: int = 0
    # DSpark drafts per step from the server's max_num_seqs, from a static table of "max_running:K" pairs, for
    # example "8:7,32:3". "default" = that table; empty = off (K as configured).
    VLLM_NEURON_DSPARK_K_TABLE: str = ""
    # DSpark verify steps on a fixed row budget: a list of verify row counts such as "32,64,128" (at most 128), one
    # graph for each. The scheduler shares the rows among the running requests each step instead of every request
    # drafting K. Empty = off (bucket x (K + 1) rows). Replaces VLLM_NEURON_DSPARK_K_TABLE (the two do not combine).
    VLLM_NEURON_DSPARK_ROWS: str = ""
    # 1 = map all padding slots in a VLLM_NEURON_DSPARK_ROWS verify graph to one shared tail padding row
    # (graph_rows - 1), reclaiming up to (padded_reqs - n_running - 1) draft rows per step. Default 0.
    VLLM_NEURON_DSPARK_ROWS_SHARE_PAD: int = 0
    # 1 = skip compiling/warming the separate no-spec (plain 1-tok/req) decode NEFF for any
    # request bucket covered by VLLM_NEURON_DSPARK_ROWS verify graphs, and route 0-draft decode
    # steps through the smallest warmed row graph instead (reclaims ~100-155 MiB HBM per decode
    # target; plain-only buckets with bucket >= max(rows) keep their no-spec NEFF). Default 0.
    VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC: int = 0
    # 1 = enable RowPlanner v2: context-bucketed (padded_bucket, graph_rows, ctx_bucket) graph
    # latency EMAs, zero-waste in-graph slack-row fill, unblocked rows=128 evaluation, and
    # O(B)-calibrated cost prior. Default 0 preserves legacy planner behavior.
    VLLM_NEURON_DSPARK_ROWS_PLANNER_V2: int = 0
    # Minimum drafts/request floor (0 = off; e.g. 3) that prunes undersized (bucket, rows) verify
    # NEFFs (such as (12, 32) and (16, 32)) from compile-time reachable_graphs and runtime dispatch.
    VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ: int = 0
    # 1 = enable DSpark's shipped confidence_head.proj and CoRe-Draft confidence-adaptive verify row/graph
    # allocation with P90-ITL priority weighting under VLLM_NEURON_DSPARK_ROWS. Default 0.
    VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE: int = 0
    # Minimum cumulative survival probability kept by VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE=1 before pruning
    # low-yield tail drafts (float in [0.0, 0.99], default 0.15).
    VLLM_NEURON_DSPARK_CONF_MIN_PROB: float = 0.15
    # Speculation off above this context length (tokens; 0 = no limit): when the
    # longest sequence in the batch reaches it, the batch decodes one token per
    # step, as near max_model_len. For comparing verify cost at long contexts.
    VLLM_NEURON_SPEC_MAX_CONTEXT: int = 0
    # Log speculation statistics (rows not speculated, accept-length histogram)
    # every N spec-decode steps; 0 = off. Reads the sampler output on the host
    # every step while on: for diagnosis, not for timed runs.
    VLLM_NEURON_SPEC_STATS_EVERY: int = 0
    # Path prefix: each worker appends one JSON line per model step (the time split
    # of the step: scheduler gap, target call, sampling, drafter, ring clear, host)
    # to <prefix>.<pid>.jsonl. Empty = off. See vllm_neuron/vllm/spec_decode/step_timing.py.
    VLLM_NEURON_SPEC_STEP_TIMING: str = ""
    VLLM_NEURON_SKIP_PREFILL_WARMUP: bool = False
    VLLM_NEURON_SKIP_DECODE_WARMUP: bool = False
    VLLM_NEURON_PROFILE_WARMUP_DECODE: bool = False
    VLLM_NEURON_SKIP_PREFILL_DECODE_WARMUP: bool = False
    VLLM_NEURON_SKIP_ENCODER_WARMUP: bool = False
    # Force the STATIC FP8 (non-MX) attention path on TRN3 even when STATIC_MX
    # kernels are available. Used by the llama3 factory as an escape hatch.
    VLLM_NEURON_FORCE_STATIC_FP8: bool = False
    # Snapshot Capture Variables
    VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_ENABLE: bool = False
    VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_AT_CALL: Optional[str] = None
    VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_TOKEN: Optional[str] = None
    VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_REQUEST: Optional[str] = None
    VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_MAX_CAPTURES: str = "4"
    VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_RANKS: Optional[str] = None
    VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_FORMAT: str = "pt"
    VLLM_NEURON_EFA_INSTANCE_FAMILY: str = ""
    # Compile-Artifact Manifest Variables
    # Directory where per-engine compile-artifact ledgers and manifests are
    # written. A path enables the feature; unset (None) or empty string ("")
    # disables it. There is no default location.
    VLLM_NEURON_MANIFEST_DIR: Optional[str] = None
    # GPT-OSS giga-kernel decode DMA-order schedule
    VLLM_NEURON_MEGA_DMA_ORDER_DERIVE: bool = False
    VLLM_NEURON_MEGA_DMA_ORDER_CONSTRAINTS_FILE: Optional[str] = None
    VLLM_NEURON_MEGA_SBUF_ALLOC: bool = True
    # "c512" or "c1024" on every process of a decode server with that GK variant, else unset.
    VLLM_NEURON_MEGA_GIGA: Optional[str] = None
    # Accumulate Ergo TP/EP collectives (attention, dense layer-0 MLP, MoE routed+shared)
    # in FP32 instead of BF16 so multi-hop ring reductions do not round at every hop.
    # Off by default (set to 1 to opt in).
    VLLM_NEURON_ERGO_FP32_COLLECTIVES: bool = False


def maybe_convert_bool(value: str | None) -> bool | None:
    """
    Safely convert string to boolean using numeric conversion.

    Args:
        value: String value to convert ("0", "1") or None

    Returns:
        True if value is "1", False if value is "0", None if value is None

    Raises:
        ValueError: If value cannot be converted to int

    Examples:
        >>> maybe_convert_bool("1")
        True
        >>> maybe_convert_bool("0")
        False
        >>> maybe_convert_bool(None)
        None
        >>> maybe_convert_bool("invalid")  # Raises ValueError
    """
    if value is None:
        return None
    return bool(int(value))


def maybe_convert_int(value: str | None) -> int | None:
    """
    Safely convert string to integer.

    Args:
        value: String value to convert or None

    Returns:
        Integer value if conversion successful, None if value is None

    Raises:
        ValueError: If value cannot be converted to int

    Examples:
        >>> maybe_convert_int("600")
        600
        >>> maybe_convert_int("0")
        0
        >>> maybe_convert_int(None)
        None
        >>> maybe_convert_int("invalid")  # Raises ValueError
    """
    if value is None:
        return None
    return int(value)


def _requested_sliding_blocks() -> int:
    """S of the split KV pool. The parser is the one the patch uses."""
    from vllm_neuron.vllm.patches.split_kv_pool_patch import requested_sliding_blocks

    return requested_sliding_blocks()


def _optional_perf_flag_int(name: str) -> int:
    """Parse an opt-in 0/1 boolean or nonzero-integer flag safely (matches inductor_cache._env_truthy)."""
    raw = (os.getenv(name) or "").strip().lower()
    if not raw or raw in ("0", "false", "off", "no"):
        return 0
    if raw in ("1", "true", "on", "yes"):
        return 1
    try:
        return 1 if int(raw) != 0 else 0
    except ValueError:
        logger.warning("%s=%r is not a recognised flag value, so 0 is kept.", name, raw)
        return 0


def _optional_perf_float_default(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        logger.warning("%s=%r is not a number, so %s is kept.", name, raw, default)
        return default
    if not math.isfinite(val):
        logger.warning("%s=%r is not finite, so %s is kept.", name, raw, default)
        return default
    return val


def _optional_int_or_none(name: str) -> int | None:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        logger.warning("%s=%r is not an integer, so it is ignored.", name, raw)
        return None


def optional_perf_int(name: str) -> int:
    """Read an opt-in performance knob, and return 0 for anything unusable.

    These knobs turn off at 0 and are read while the platform registers, so a raise there takes
    the server down before it serves. An operator who exports the name empty, or with a typo,
    means "leave it alone". A malformed value warns, because it was an attempt to set something.

    Args:
        name: Environment variable name.

    Returns:
        The value, or 0 when unset, empty or not an integer.

    Examples:
        >>> optional_perf_int("VLLM_NEURON_NOT_SET_ANYWHERE")
        0
    """
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return 0
    try:
        return int(raw)
    except ValueError:
        logger.warning("%s=%r is not an integer, so it is ignored.", name, raw)
        return 0


def optional_perf_bool(name: str, default: bool) -> bool:
    """Read an on/off performance knob, and fall back to ``default`` for anything unusable.

    The boolean member of the :func:`optional_perf_int` family, and it exists for the same
    reason: these knobs are read while the platform registers, so a raise there takes the server
    down before it serves. That matters most for a knob that is on by default, because the
    variable is then the documented way to turn the behaviour off, and an operator reaching for
    it must not be able to stop the server with a spelling.

    Accepts 0/1, true/false, on/off and yes/no in any case.

    Args:
        name: Environment variable name.
        default: Value to use when unset, empty or unrecognised.

    Returns:
        The requested setting, or ``default``.

    Examples:
        >>> optional_perf_bool("VLLM_NEURON_NOT_SET_ANYWHERE", True)
        True
    """
    raw = (os.getenv(name) or "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "on", "yes"):
        return True
    if raw in ("0", "false", "off", "no"):
        return False
    logger.warning(
        "%s=%r is not a recognised on/off value, so %s is kept.", name, raw, default
    )
    return default


def optional_perf_float(name: str) -> float:
    """Read an opt-in performance knob that takes a fraction, and return 0.0 if unusable.

    The float counterpart of :func:`optional_perf_int`, with the same contract: 0.0 means leave
    the behaviour alone, and a malformed value warns rather than raising.

    Args:
        name: Environment variable name.

    Returns:
        The value, or 0.0 when unset, empty or not a number.

    Examples:
        >>> optional_perf_float("VLLM_NEURON_NOT_SET_ANYWHERE")
        0.0
    """
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return 0.0
    try:
        return float(raw)
    except ValueError:
        logger.warning("%s=%r is not a number, so it is ignored.", name, raw)
        return 0.0


def maybe_convert_float(value: str | None) -> float | None:
    """Safely convert string to float."""
    if value is None:
        return None
    return float(value)


environment_variables: dict[str, Callable[[], Any]] = {
    # ================== Core System Variables ==================
    # Enable CPU fallback mode instead of using Neuron accelerators
    "VLLM_NEURON_CPU_MODE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_CPU_MODE")) or False
    ),
    # Enable CPU graph capture and compilation
    "VLLM_NEURON_CPU_COMPILE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_CPU_COMPILE")) or False
    ),
    # Logging level for vLLM Neuron components
    "VLLM_NEURON_LOG_LEVEL": lambda: os.getenv("VLLM_NEURON_LOG_LEVEL", "INFO").upper(),
    # Enable debug mode for verbose output and additional diagnostics
    "VLLM_NEURON_DEBUG_MODE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_DEBUG_MODE")) or False
    ),
    "VLLM_NEURON_ALLOW_V2_WIDE_EP": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_ALLOW_V2_WIDE_EP")) or False
    ),
    # Admit the packed-PV (P-stationary) MM2 attention path at d_head 128. Off by default.
    "VLLM_NEURON_ATTN_PV_SWAP": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_ATTN_PV_SWAP")) or False
    ),
    # Run the EAGLE3 draft decode step as one fused NKI kernel: the fc fold, then each draft
    # pass with its embedding, input norms, attention, dense MLP and sampling tail. Off by
    # default. A host that can run NKI kernels and cannot import the kernel fails at model
    # construction. A step that the kernel gate refuses takes the torch draft.
    "VLLM_NEURON_DRAFT_GIGA_KERNEL": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_DRAFT_GIGA_KERNEL")) or False
    ),
    # Default: a per-user directory on /dev/shm.
    "VLLM_NEURON_LORA_LOCAL_CACHE_DIR": lambda: os.getenv(
        "VLLM_NEURON_LORA_LOCAL_CACHE_DIR",
        f"/dev/shm/vllm_neuron_lora_cache_{os.getuid()}",
    ),
    "VLLM_NEURON_LORA_LOCAL_CACHE_MAX": lambda: int(
        os.getenv("VLLM_NEURON_LORA_LOCAL_CACHE_MAX", "64")
    ),
    "VLLM_NEURON_LORA_LOCAL_CACHE_MAX_GB": lambda: float(
        os.getenv("VLLM_NEURON_LORA_LOCAL_CACHE_MAX_GB", "16")
    ),
    "VLLM_NEURON_DSPARK_WINDOW": lambda: _optional_int_or_none(
        "VLLM_NEURON_DSPARK_WINDOW"
    ),
    "VLLM_NEURON_DSPARK_RING_KERNEL": lambda: _optional_perf_flag_int(
        "VLLM_NEURON_DSPARK_RING_KERNEL"
    ),
    "VLLM_NEURON_DSPARK_RING_LNC2": lambda: _optional_perf_flag_int(
        "VLLM_NEURON_DSPARK_RING_LNC2"
    ),
    "VLLM_NEURON_DSPARK_RING_PREFIX_CACHE": lambda: _optional_perf_flag_int(
        "VLLM_NEURON_DSPARK_RING_PREFIX_CACHE"
    ),
    "VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS": lambda: optional_perf_int(
        "VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS"
    ),
    "VLLM_NEURON_DSPARK_RING_HOST_SLOTS": lambda: optional_perf_int(
        "VLLM_NEURON_DSPARK_RING_HOST_SLOTS"
    ),
    "VLLM_NEURON_DSPARK_GROUP_RING": lambda: _optional_perf_flag_int(
        "VLLM_NEURON_DSPARK_GROUP_RING"
    ),
    "VLLM_NEURON_DSPARK_GROUP_RING_EARLY_SKIP": lambda: _optional_perf_flag_int(
        "VLLM_NEURON_DSPARK_GROUP_RING_EARLY_SKIP"
    ),
    "VLLM_NEURON_DSPARK_VERIFY_BUCKETS": lambda: _optional_perf_flag_int(
        "VLLM_NEURON_DSPARK_VERIFY_BUCKETS"
    ),
    "VLLM_NEURON_DSPARK_K_TABLE": lambda: os.getenv("VLLM_NEURON_DSPARK_K_TABLE", "").strip(),
    "VLLM_NEURON_DSPARK_ROWS": lambda: os.getenv("VLLM_NEURON_DSPARK_ROWS", "").strip(),
    "VLLM_NEURON_DSPARK_ROWS_SHARE_PAD": lambda: _optional_perf_flag_int(
        "VLLM_NEURON_DSPARK_ROWS_SHARE_PAD"
    ),
    "VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC": lambda: _optional_perf_flag_int(
        "VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC"
    ),
    "VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE": lambda: _optional_perf_flag_int(
        "VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE"
    ),
    "VLLM_NEURON_DSPARK_CONF_MIN_PROB": lambda: _optional_perf_float_default(
        "VLLM_NEURON_DSPARK_CONF_MIN_PROB", 0.15
    ),
    "VLLM_NEURON_DSPARK_ROWS_PLANNER_V2": lambda: _optional_perf_flag_int(
        "VLLM_NEURON_DSPARK_ROWS_PLANNER_V2"
    ),
    "VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ": lambda: optional_perf_int(
        "VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ", 0
    ),
    "VLLM_NEURON_SPEC_MAX_CONTEXT": lambda: int(
        os.getenv("VLLM_NEURON_SPEC_MAX_CONTEXT", "0")
    ),
    "VLLM_NEURON_SPEC_STATS_EVERY": lambda: int(
        os.getenv("VLLM_NEURON_SPEC_STATS_EVERY", "0")
    ),
    "VLLM_NEURON_SPEC_STEP_TIMING": lambda: os.getenv(
        "VLLM_NEURON_SPEC_STEP_TIMING", ""
    ),
    # Guard filter for torch.compile: "", "off", "portable" or "skip_all"
    "VLLM_NEURON_PRECOMPILE_GUARD_FILTER": lambda: (
        os.getenv("VLLM_NEURON_PRECOMPILE_GUARD_FILTER", "").strip().lower()
    ),
    # Scheduler options (prefill_chunks_per_decode_step, decode_steps_per_prefill,
    # decode_target_ms). When set, each overrides the neuron_config key of the
    # same name. Environment variables are not part of vLLM's config hash, so
    # switching a scheduler option this way keeps the precompile cache warm;
    # the same option in --additional-config changes the hash and the next
    # start traces the model again.
    "VLLM_NEURON_PREFILL_CHUNKS_PER_DECODE_STEP": lambda: os.getenv(
        "VLLM_NEURON_PREFILL_CHUNKS_PER_DECODE_STEP"
    ),
    "VLLM_NEURON_DECODE_STEPS_PER_PREFILL": lambda: os.getenv(
        "VLLM_NEURON_DECODE_STEPS_PER_PREFILL"
    ),
    "VLLM_NEURON_DECODE_TARGET_MS": lambda: os.getenv("VLLM_NEURON_DECODE_TARGET_MS"),
    # prefix_refresh_s, ttft_guard_s, ttft_guard_target_ms: see NeuronScheduler.
    "VLLM_NEURON_PREFIX_REFRESH_S": lambda: os.getenv("VLLM_NEURON_PREFIX_REFRESH_S"),
    "VLLM_NEURON_TTFT_GUARD_S": lambda: os.getenv("VLLM_NEURON_TTFT_GUARD_S"),
    "VLLM_NEURON_TTFT_GUARD_TARGET_MS": lambda: os.getenv(
        "VLLM_NEURON_TTFT_GUARD_TARGET_MS"
    ),
    # waiting_order (fcfs | uncached_first | aged_cost), waiting_order_age_s,
    # waiting_order_boost: see NeuronScheduler.
    "VLLM_NEURON_WAITING_ORDER": lambda: os.getenv("VLLM_NEURON_WAITING_ORDER"),
    "VLLM_NEURON_WAITING_ORDER_AGE_S": lambda: os.getenv(
        "VLLM_NEURON_WAITING_ORDER_AGE_S"
    ),
    "VLLM_NEURON_WAITING_ORDER_BOOST": lambda: os.getenv(
        "VLLM_NEURON_WAITING_ORDER_BOOST"
    ),
    # waiting_skip_s: how long others may pass a refused request under
    # waiting_order=hit_first (default 600).
    "VLLM_NEURON_WAITING_SKIP_S": lambda: os.getenv("VLLM_NEURON_WAITING_SKIP_S"),
    # prefill_pass_tokens: a waiting request with at most this many uncached prompt
    # tokens may run between the chunks of a longer prompt (default 0: off).
    "VLLM_NEURON_PREFILL_PASS_TOKENS": lambda: os.getenv(
        "VLLM_NEURON_PREFILL_PASS_TOKENS"
    ),
    "VLLM_NEURON_PREFILL_PASS_DEBT_RATIO": lambda: os.getenv(
        "VLLM_NEURON_PREFILL_PASS_DEBT_RATIO"
    ),
    "VLLM_NEURON_PREFILL_PASS_MAX_WAIT_S": lambda: os.getenv(
        "VLLM_NEURON_PREFILL_PASS_MAX_WAIT_S"
    ),
    # Opportunity-yielding projected-ITL interleave guard + risk-gated prefill sub-chunking (off by default).
    "VLLM_NEURON_INTERLEAVE_ITL_GUARD": lambda: os.getenv(
        "VLLM_NEURON_INTERLEAVE_ITL_GUARD"
    ),
    "VLLM_NEURON_INTERLEAVE_ITL_GUARD_OSL": lambda: os.getenv(
        "VLLM_NEURON_INTERLEAVE_ITL_GUARD_OSL"
    ),
    "VLLM_NEURON_INTERLEAVE_MAX_DECODE_STEPS": lambda: os.getenv(
        "VLLM_NEURON_INTERLEAVE_MAX_DECODE_STEPS"
    ),
    "VLLM_NEURON_INTERLEAVE_SUBCHUNK_TOKENS": lambda: os.getenv(
        "VLLM_NEURON_INTERLEAVE_SUBCHUNK_TOKENS"
    ),
    "VLLM_NEURON_INTERLEAVE_MIN_DECODE_CONCURRENCY": lambda: os.getenv(
        "VLLM_NEURON_INTERLEAVE_MIN_DECODE_CONCURRENCY"
    ),
    # Stage 1 throughput scheduler flags (kept Optional[str] so _scheduler_option honors neuron_config).
    "VLLM_NEURON_INTERLEAVE_SUBCHUNK_GUARD": lambda: os.getenv(
        "VLLM_NEURON_INTERLEAVE_SUBCHUNK_GUARD"
    ),
    "VLLM_NEURON_WAITING_FIT_FIRST": lambda: os.getenv(
        "VLLM_NEURON_WAITING_FIT_FIRST"
    ),
    "VLLM_NEURON_PRIORITIZE_COMPLETED_KV_HOLDING": lambda: os.getenv(
        "VLLM_NEURON_PRIORITIZE_COMPLETED_KV_HOLDING"
    ),
    "VLLM_NEURON_INTERLEAVE_ELASTIC_TIERS": lambda: os.getenv(
        "VLLM_NEURON_INTERLEAVE_ELASTIC_TIERS"
    ),
    "VLLM_NEURON_DECODE_ADMISSION_ITL_MARGIN_MS": lambda: os.getenv(
        "VLLM_NEURON_DECODE_ADMISSION_ITL_MARGIN_MS"
    ),
    "VLLM_NEURON_DECODE_ADMISSION_ITL_MIN_SEQS": lambda: os.getenv(
        "VLLM_NEURON_DECODE_ADMISSION_ITL_MIN_SEQS"
    ),
    "VLLM_NEURON_SCHEDULER_CONTROL_FILE": lambda: os.getenv(
        "VLLM_NEURON_SCHEDULER_CONTROL_FILE"
    ),
    "VLLM_NEURON_EVICTION_LOG": lambda: os.getenv("VLLM_NEURON_EVICTION_LOG"),
    # Per-step jsonl trace of the engine loop; unset (or empty) is off.
    "VLLM_NEURON_STEP_TRACE": lambda: os.getenv("VLLM_NEURON_STEP_TRACE") or None,
    # Worker-side per-step host trace (path prefix); unset (or empty) is off.
    "VLLM_NEURON_HOST_TRACE": lambda: os.getenv("VLLM_NEURON_HOST_TRACE") or None,
    # Cached arrays for re-adding an evicted request to the persistent batch; 0 is stock.
    "VLLM_NEURON_INPUT_BATCH_CACHE": lambda: optional_perf_bool(
        "VLLM_NEURON_INPUT_BATCH_CACHE", False
    ),
    # Whole block table of a sliding-window group only for a step that reads it; 0 uploads each change.
    "VLLM_NEURON_SWA_TABLE_ON_DEMAND": lambda: optional_perf_bool(
        "VLLM_NEURON_SWA_TABLE_ON_DEMAND", False
    ),
    # Defer disjoint prefill materialize and depth-2 reap prefill draft tensors; 0 is stock.
    "VLLM_NEURON_PREFILL_ASYNC_PIPELINE": lambda: optional_perf_bool(
        "VLLM_NEURON_PREFILL_ASYNC_PIPELINE", False
    ),
    # Opt-in auto-sizing fraction for split KV sliding pool when SLIDING_BLOCKS is unset; 0 is off.
    "VLLM_NEURON_KV_SPLIT_SLIDING_AUTO_FRAC": lambda: _optional_perf_float_default(
        "VLLM_NEURON_KV_SPLIT_SLIDING_AUTO_FRAC", 0.0
    ),
    # Reuse of the device tensors that did not change in verify-step preparation; 0 rebuilds.
    "VLLM_NEURON_SPEC_PREP_CACHE": lambda: optional_perf_bool(
        "VLLM_NEURON_SPEC_PREP_CACHE", False
    ),
    # Output tail, not the whole token list, in the cached-request data; 0 is stock.
    "VLLM_NEURON_TAIL_TOKEN_IDS": lambda: optional_perf_bool(
        "VLLM_NEURON_TAIL_TOKEN_IDS", False
    ),
    # Extra prefill row buckets, comma separated; unset or empty adds none.
    "VLLM_NEURON_PREFILL_TAIL_BUCKETS": lambda: (
        os.getenv("VLLM_NEURON_PREFILL_TAIL_BUCKETS", "").strip() or None
    ),
    # Most requests in one prefill chunk; unset or empty is one per chunk.
    "VLLM_NEURON_PREFILL_PACK": lambda: (
        os.getenv("VLLM_NEURON_PREFILL_PACK", "").strip() or None
    ),
    # DSpark with the split pool and packed prefill; 0 keeps their refusals.
    "VLLM_NEURON_DSPARK_STACK": lambda: os.getenv("VLLM_NEURON_DSPARK_STACK", "0")
    .strip()
    .lower()
    in ("1", "true", "yes", "on"),
    # The draft takes the target's embedding and LM head before its own weights load; 0 is stock.
    "VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD": lambda: optional_perf_bool(
        "VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD", False
    ),
    # Opt-in async offload store coalescing & flush-priority reap; strict bool parse (default False).
    "VLLM_NEURON_OFFLOAD_STORE_COALESCE": lambda: bool(
        _optional_perf_flag_int("VLLM_NEURON_OFFLOAD_STORE_COALESCE")
    ),
    # Opt-in skip MADV_NOHUGEPAGE on host KV buffers; strict bool parse (default False).
    "VLLM_NEURON_OFFLOAD_HUGEPAGES": lambda: bool(
        _optional_perf_flag_int("VLLM_NEURON_OFFLOAD_HUGEPAGES")
    ),
    # tp_barrier timeout in seconds (raise for long serial warmups)
    "VLLM_NEURON_BARRIER_TIMEOUT": lambda: (
        maybe_convert_int(os.getenv("VLLM_NEURON_BARRIER_TIMEOUT")) or 3600
    ),
    # Offset for the MPExecutor collective and root-comm base ports. `make test`
    # sets a different offset per concurrent build-time pass to prevent a
    # rendezvous-port collision between the passes.
    "VLLM_NEURON_MPEXECUTOR_PORT_OFFSET": lambda: (
        maybe_convert_int(os.getenv("VLLM_NEURON_MPEXECUTOR_PORT_OFFSET")) or 0
    ),
    # Number of spawn worker processes for EPD Router HF preprocessing
    "VLLM_NEURON_EPD_PREPROC_WORKERS": lambda: (
        maybe_convert_int(os.getenv("VLLM_NEURON_EPD_PREPROC_WORKERS"))
        if os.getenv("VLLM_NEURON_EPD_PREPROC_WORKERS") is not None
        else 8
    ),
    "VLLM_NEURON_EPD_PREPROC_WORKER_THREADS": lambda: (
        maybe_convert_int(os.getenv("VLLM_NEURON_EPD_PREPROC_WORKER_THREADS")) or 4
    ),
    # Per-worker shm ring size (bytes) for the Router->VE shm pixel handoff.
    "VLLM_NEURON_EPD_SHM_BUFFER_BYTES": lambda: (
        maybe_convert_int(os.getenv("VLLM_NEURON_EPD_SHM_BUFFER_BYTES"))
        or 8 * 1024 * 1024 * 1024
    ),
    # When True, disable the parallel-trace fork pool entirely and run
    # graph extraction sequentially in the parent process.
    "VLLM_NEURON_DISABLE_PARALLEL_TRACE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_DISABLE_PARALLEL_TRACE")) or False
    ),
    # Minimum KV budget (GiB) guardrail
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": lambda: (
        maybe_convert_float(os.getenv("VLLM_NEURON_MIN_KV_BUDGET_GIB"))
        if os.getenv("VLLM_NEURON_MIN_KV_BUDGET_GIB") is not None
        else 1.0
    ),
    # Default KV cap for the memory-utilization budget.
    "VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION": lambda: (
        maybe_convert_float(os.getenv("VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION"))
        if os.getenv("VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION") is not None
        else 0.30
    ),
    # An explicit reserve enables headroom sizing for this worker.
    "VLLM_NEURON_RESERVED_HEADROOM_GIB": lambda: (
        maybe_convert_float(os.getenv("VLLM_NEURON_RESERVED_HEADROOM_GIB"))
        if os.getenv("VLLM_NEURON_RESERVED_HEADROOM_GIB") is not None
        else None
    ),
    # Split KV pool (FP8 global layers / BF16 sliding layers in separate block pools).
    "VLLM_NEURON_KV_SPLIT_POOL": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_KV_SPLIT_POOL")) or False
    ),
    # Block ids of the sliding pool (S). One parser: requested_sliding_blocks() in
    # patches/split_kv_pool_patch.py (unset or empty is 4600; 0 or invalid raises).
    "VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS": lambda: _requested_sliding_blocks(),
    # Prefills that run at the same time, for the start-up check of S only.
    "VLLM_NEURON_KV_SPLIT_CONCURRENT_PREFILLS": lambda: (
        maybe_convert_int(os.getenv("VLLM_NEURON_KV_SPLIT_CONCURRENT_PREFILLS")) or 1
    ),
    # Local cache directory for model checkpoints
    "VLLM_NEURON_CHECKPOINT_CACHE": lambda: os.getenv(
        "NXDI_CHECKPOINT_CACHE", "/tmp/vllm_neuron-checkpoints"
    ),
    # Golden cache directory (disk tier)
    "VLLM_NEURON_GOLDEN_CACHE_DIR": lambda: os.path.expandvars(
        os.getenv("VLLM_NEURON_GOLDEN_CACHE_DIR", "/tmp/vllm_neuron-goldens-$USER")
    ),
    # Golden cache S3 URI (secondary tier, empty = disabled)
    "VLLM_NEURON_S3_GOLDENS_URI": lambda: os.getenv("VLLM_NEURON_S3_GOLDENS_URI", ""),
    # TODO: Remove VLLM_NEURON_SWITCH_CC and derive topology from instance type.
    # When True, uses contiguous groups for 8x8 topology instead of custom TRN2 mesh.
    "VLLM_NEURON_SWITCH_CC": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_SWITCH_CC")) or False
    ),
    # Timeout in seconds for worker termination (SIGTERM→SIGKILL).
    # Default is 5s (upstream vLLM uses 4s for workers, 5s for API servers).
    # Increase when system profiling is enabled (NEURON_RT_INSPECT_ENABLE=1),
    # as the Neuron runtime needs time to flush profiling data after SIGTERM.
    "VLLM_NEURON_WORKER_TERMINATION_TIMEOUT": lambda: (
        maybe_convert_int(os.getenv("VLLM_NEURON_WORKER_TERMINATION_TIMEOUT")) or 5
    ),
    # Sleep between two sweeps of the NIXL libfabric progress thread, in microseconds.
    # 0 keeps NIXL's own default, which never sleeps and holds a core per rank. Opt-in only:
    # it reaches into NIXL's bindings, so a performance run sets it, not a service.
    "VLLM_NEURON_NIXL_PROGRESS_THREAD_DELAY_US": lambda: optional_perf_int(
        "VLLM_NEURON_NIXL_PROGRESS_THREAD_DELAY_US"
    ),
    # Build the NIXL agent with NIXL_THREAD_SYNC_RW in place of NIXL's NONE. On by default,
    # because NONE leaves the agent's remote-agent map unlocked while two threads use it: the
    # handshake thread loads a new remote (loadRemoteMD) as the main thread posts a read
    # (postXferReq, which releases the GIL). A lookup during a rehash then fails with
    # NIXL_ERR_NOT_FOUND or segfaults the worker, as in the GPT-OSS 120B DI throughput run.
    # Set it to 0 to keep NIXL's own default.
    "VLLM_NEURON_NIXL_THREAD_SYNC_RW": lambda: optional_perf_bool(
        "VLLM_NEURON_NIXL_THREAD_SYNC_RW", True
    ),
    # Number of batches the async engine keeps in flight. 0 keeps the upstream depth, which is
    # the only depth every configuration can serve: the runner holds one step of sampled tokens,
    # and upstream's 2 leaves exactly one step outstanding. A deeper queue hides more host time,
    # but it makes the runner read a stale step. Opt-in, per configuration, once measured.
    "VLLM_NEURON_BATCH_QUEUE_DEPTH": lambda: optional_perf_int(
        "VLLM_NEURON_BATCH_QUEUE_DEPTH"
    ),
    # Bound the shm_broadcast reader spin. On by default, unlike the two knobs above, because
    # upstream's one-second spin window is never reached at a millisecond step, so every reader
    # holds a core it is not using. Measured worth on the GPT-OSS 120B decode reference config:
    # 2.3x the request throughput and a third of the p99. Non-raising on purpose: this variable
    # is the documented way to turn a default-on behaviour off, so a misspelling must not take
    # the server down before it serves.
    "VLLM_NEURON_SHM_READER_SPIN_PATCH": lambda: optional_perf_bool(
        "VLLM_NEURON_SHM_READER_SPIN_PATCH", True
    ),
    # sys.setswitchinterval for a worker process, in seconds. 0 keeps CPython's own default.
    # Opt-in, like the two knobs above: the setting is global to the interpreter, so it changes
    # thread scheduling for every model the worker ever serves, not only the one it was measured
    # on. Measured worth on the GPT-OSS 120B decode reference config: nothing. 5 legs at 0.0001 s
    # and 5 legs at CPython's 0.005 s both read p50 4.64 ms, so a service pays no price for
    # leaving it alone.
    "VLLM_NEURON_GIL_SWITCH_INTERVAL_S": lambda: optional_perf_float(
        "VLLM_NEURON_GIL_SWITCH_INTERVAL_S"
    ),
    # Disable NKI kernels — forces can_run_kernel() to return False
    "VLLM_NEURON_DISABLE_NKI_KERNELS": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_DISABLE_NKI_KERNELS")) or False
    ),
    # Fuse the GPT-OSS decode tail into NKI kernels (norm + lm_head + top-k +
    # sampler). ON by default; set the variable to 0 to take the torch tail back.
    # `is not False` rather than `or True`: maybe_convert_bool returns None when the
    # variable is unset, and `False or True` is True, so `or` cannot express default-on
    # and would make "=0" impossible to honour. Grep "[gpt_oss_tail]" for the per-trace
    # decision and, on a fallback, the reason.
    "VLLM_NEURON_GPT_OSS_TAIL_KERNEL": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_GPT_OSS_TAIL_KERNEL")) is not False
    ),
    # Build the token embedding inside the GPT-OSS decode giga-kernel, which keeps the hidden
    # state out of HBM. Needs embedding_dp_size == 1, which the model asserts.
    "VLLM_NEURON_MEGA_FUSE_EMBED": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_MEGA_FUSE_EMBED")) or False
    ),
    # Shard the fused embedding by the HIDDEN dim, not the vocab dim, so each rank holds
    # [vocab, H/tp_size] and the kernel does one hidden-dim all_gather. Needs the fused embedding.
    "VLLM_NEURON_MEGA_FUSE_EMBED_HIDDEN": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_MEGA_FUSE_EMBED_HIDDEN")) or False
    ),
    # Compute the RoPE cos/sin tables inside the GPT-OSS decode giga-kernel, from
    # pos_ids and inv_freq. The host then does not run the rotary embedding.
    "VLLM_NEURON_MEGA_FUSE_ROPE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_MEGA_FUSE_ROPE")) or False
    ),
    # Use the in-tree Qwen3-32B MXFP8 decode MLP kernel. On by default; set to 0
    # to fall back to the shared nkilib kernel. Unset means on, so default to
    # True unless the value is explicitly false.
    "VLLM_NEURON_QWEN3_INTREE_MLP": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_QWEN3_INTREE_MLP")) is not False
    ),
    "VLLM_NEURON_QWEN3_INTREE_MLP_BF16": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_QWEN3_INTREE_MLP_BF16")) or False
    ),
    "VLLM_NEURON_QWEN3_SP_A2A": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_QWEN3_SP_A2A")) is not False
    ),
    "VLLM_NEURON_ASR_AUDIO_MLP_NKI": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_ASR_AUDIO_MLP_NKI")) or False
    ),
    # Read in every API worker at startup, so an unusual spelling must not raise.
    "VLLM_NEURON_API_SERVER_REUSEPORT": lambda: optional_perf_bool(
        "VLLM_NEURON_API_SERVER_REUSEPORT", True
    ),
    # Gather the fused sampling tail's rows with ONE all_gather over the 128-rank lm_head TP group,
    # in place of all_gather[TP=8] in the giga-kernel followed by all_gather[lm_head_dp=16].
    "VLLM_NEURON_TAIL_FLAT_ROW_GATHER": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_TAIL_FLAT_ROW_GATHER")) or False
    ),
    # Build the decode attention mask in torch, because gen_mask_tkg_hbm gives NaN
    # logits on the packed-FP8 QK-swap path (NKI-1460). Off by default.
    "VLLM_NEURON_ATTN_MASK_TORCH": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_ATTN_MASK_TORCH")) or False
    ),
    # Skip prefill warmup/compilation without requiring kv-transfer-config.
    # Useful for decode-only profiling workflows.
    "VLLM_NEURON_SKIP_PREFILL_WARMUP": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_SKIP_PREFILL_WARMUP")) or False
    ),
    # Skip both prefill and decode (language-model) warmup without requiring a
    # transfer config. Used by EPD vision-only (VE) pools, which have no
    # language model (mirrors the prefill/decode levers).
    "VLLM_NEURON_SKIP_PREFILL_DECODE_WARMUP": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_SKIP_PREFILL_DECODE_WARMUP")) or False
    ),
    # Skip encoder warmup without requiring a transfer config. Used by
    # EPD language-only (PD) pools, which have no encoder.
    "VLLM_NEURON_SKIP_ENCODER_WARMUP": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_SKIP_ENCODER_WARMUP")) or False
    ),
    # Skip decode warmup/compilation without requiring kv-transfer-config.
    # Useful for prefill-only profiling workflows.
    "VLLM_NEURON_SKIP_DECODE_WARMUP": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_SKIP_DECODE_WARMUP")) or False
    ),
    # Wrap decode warmup in an NRT profile capture. Warmup drives the decode
    # NEFF on-device with synthetic inputs, so this reliably records the decode
    # kernel's execution into the neuron_profiler output_dir (a /start_profile
    # window around `vllm bench serve` can miss it and produce an empty NTFF).
    # Requires --profiler-config '{"profiler":"cuda"}' + additional-config
    # neuron_profiler.output_dir.
    "VLLM_NEURON_PROFILE_WARMUP_DECODE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_PROFILE_WARMUP_DECODE")) or False
    ),
    # Force the STATIC FP8 (non-MX) attention path on TRN3 even when STATIC_MX
    # kernels are available (llama3 factory escape hatch).
    "VLLM_NEURON_FORCE_STATIC_FP8": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_FORCE_STATIC_FP8")) or False
    ),
    # ================== Snapshot Capture Variables ==================
    # Master switch for NRT-boundary input snapshot capture; off by default.
    "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_ENABLE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_ENABLE"))
        or False
    ),
    # Comma-separated 0-based call indices to capture (-1 = all); unset selects
    # the first post-warmup call.
    "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_AT_CALL": lambda: os.getenv(
        "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_AT_CALL", None
    ),
    # Comma-separated generated-token indices to capture (decode only); the
    # forward whose inputs *produce* the token is captured. Unset disables it.
    "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_TOKEN": lambda: os.getenv(
        "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_TOKEN", None
    ),
    # Comma-separated request_ids to capture; fires on any forward whose batch
    # contains the request. Matched against the caller's base id, ignoring the
    # unique suffix vLLM appends. Unset disables it.
    "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_REQUEST": lambda: os.getenv(
        "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_REQUEST", None
    ),
    # Hard cap on captured calls per process, so a broad rule cannot fill disk
    # or stall the engine. Defaults to 4; a non-positive or malformed override
    # falls back to that default.
    "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_MAX_CAPTURES": lambda: os.getenv(
        "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_MAX_CAPTURES", "4"
    ),
    # Comma-separated tp_rank set to capture; unset captures all ranks (each
    # worker writes its own global-rank directory). Filtered on tp_rank, so
    # with DP>1 a value selects that tp position in every DP group.
    "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_RANKS": lambda: os.getenv(
        "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_RANKS", None
    ),
    # On-disk artifact format the serialize op writes for each tensor{i}:
    # "pt" (pickled, any dtype) or "npy" (raw element bytes, value-preserving;
    # bf16/fp8 stored as |V2/|V1). "npy" pulls in a numpy read dependency on
    # replay. Defaults "pt". Validated against the write_tensors op's accepted
    # formats, so an unsupported value fails at startup.
    "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_FORMAT": lambda: os.getenv(
        "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_FORMAT", "pt"
    ),
    # Explicit instance-family override. When set, get_instance_family()
    # returns this verbatim instead of resolving from the sysfs product_name
    # (which defaults any trn3* to trn3pds and any trn2* to trn2).
    "VLLM_NEURON_EFA_INSTANCE_FAMILY": lambda: os.getenv(
        "VLLM_NEURON_EFA_INSTANCE_FAMILY", ""
    ),
    # Directory where per-engine compile-artifact ledgers and manifests are
    # written. Returns the raw configured value: a path enables the feature,
    # while None (unset) or "" (empty) disables it.
    "VLLM_NEURON_MANIFEST_DIR": lambda: os.getenv("VLLM_NEURON_MANIFEST_DIR"),
    # Emit the compiler's OWN DMA order for the GPT-OSS giga-kernel decode graph, as a
    # constraint JSON, instead of applying one.
    "VLLM_NEURON_MEGA_DMA_ORDER_DERIVE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_MEGA_DMA_ORDER_DERIVE")) or False
    ),
    # Path of a DMA-order constraint JSON to apply to that graph. Unset or "" applies none.
    "VLLM_NEURON_MEGA_DMA_ORDER_CONSTRAINTS_FILE": lambda: os.getenv(
        "VLLM_NEURON_MEGA_DMA_ORDER_CONSTRAINTS_FILE"
    ),
    # Pair the DMA-order constraint file with the BIR SBUF allocator, so the pass reads the
    # file's own ``sbuf_alloc_limit``. ON by default; set the variable to 0 to turn it off.
    "VLLM_NEURON_MEGA_SBUF_ALLOC": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_MEGA_SBUF_ALLOC")) is not False
    ),
    # Marker of a c512 or c1024 giga-kernel decode server: the variant on every process of that
    # server, else unset. vllm_neuron/__init__.py reads it before the first kernel import, and
    # MegaDecodeRunner raises when it does not agree with neuron_config.gk_variant.
    "VLLM_NEURON_MEGA_GIGA": lambda: os.getenv("VLLM_NEURON_MEGA_GIGA"),
    # Accumulate Amazon Ergo TP/EP collectives (attention reduce-scatter/all-reduce and
    # dense/MoE FFN reduce-scatter/all-reduce) in FP32 so 64-rank ring reductions do not
    # round partial sums to BF16 at each hop or downcast FP32 routed-expert partials before
    # reducing. Off by default; set VLLM_NEURON_ERGO_FP32_COLLECTIVES=1 to enable.
    "VLLM_NEURON_ERGO_FP32_COLLECTIVES": lambda: optional_perf_bool(
        "VLLM_NEURON_ERGO_FP32_COLLECTIVES", False
    ),
}


def _force_attn_tkg_no_swap() -> None:
    """nkilib's attention_tkg QK-swap MM1 path (packed FP8 KV) has a
    vector-DGE out-of-bounds defect that swap-on/off testing has not fully
    cleared. Kept off unconditionally rather than gated by a vllm_neuron
    flag, so no CI manifest/config has to opt in.

    nkilib's attention_tkg reads NKILIB_EXPERIMENTAL_ATTN_TKG_NO_SWAP as a
    module-level constant the moment attention_tkg_utils is first imported,
    before any vLLM CLI arg or NeuronConfig is parsed. That import happens
    while vllm_neuron/model/registry.py loads the model modules (which import
    attention_decode -> attention_tkg_utils), so setting the flag from any
    model's own code, or from anywhere reachable only after the registry
    loads, is always too late. This module is imported at the top of
    vllm_neuron/__init__.py, before vllm_neuron.model.registry is ever
    touched, so this is the earliest point in this package where the write is
    guaranteed to land before that import chain.

    setdefault keeps an explicit value from the environment for every engine
    except one. The GPT-OSS decode giga-kernel is correct only on the kernel's
    default QK-swap path, so NeuronPlatform.check_and_update_config always sets
    the variable to "0" for that engine before its worker processes start. An
    explicit "1" from the environment does not reach the giga-kernel decode.
    """
    os.environ.setdefault("NKILIB_EXPERIMENTAL_ATTN_TKG_NO_SWAP", "1")


_force_attn_tkg_no_swap()


def set_unsafe_fp8fncast_for_target() -> None:
    """Set ``UNSAFE_FP8FNCAST=1`` on Trn2, before the process traces a kernel.

    Trn2 has only the legacy FP8 type. Without ``UNSAFE_FP8FNCAST``, NKI cannot
    compile a kernel that has a ``torch.float8_e4m3fn`` operand on Trn2. Trn3
    uses the OCP FP8 type natively, and on Trn3 the variable puts legacy FP8 in
    the graph. So set the variable on Trn2 only.

    ``vllm_neuron/__init__.py`` calls this function at package import, so each
    process that imports vLLM Neuron gets the value before its first kernel
    trace. The NKI bridge reads the variable at each call. Child processes, for
    example trace forks and compiler subprocesses, inherit the value. Without FP8 tensors, the variable has no effect, so the function
    does not check for FP8. Lite applies the same rule to the compiler flag
    ``--experimental-unsafe-fp8e4m3fn-as-fp8e4m3``.

    The function does not change a value that the user sets. It does nothing
    if the host has no Neuron device and no ``NEURON_PLATFORM_TARGET_OVERRIDE``,
    if Lite is not installed, or if Lite cannot detect the platform.

    Example:
        >>> from vllm_neuron import envs
        >>> envs.set_unsafe_fp8fncast_for_target()  # doctest: +SKIP
    """
    if "UNSAFE_FP8FNCAST" in os.environ:
        return
    if "NEURON_PLATFORM_TARGET_OVERRIDE" not in os.environ and not glob.glob(
        "/dev/neuron*"
    ):
        # Without a device or an override, the platform probe only logs runtime errors.
        return
    try:
        # Lite reads NEURON_PLATFORM_TARGET_OVERRIDE first, then asks the runtime.
        from libtorch_neuronx_lite.utils.utils import get_platform_target
    except ImportError:
        # Without Lite, this process traces no NKI kernel.
        return
    try:
        target = get_platform_target()
    except Exception:
        # Keep the environment if the platform is not known. The except clause is
        # broad because a probe failure must not stop the caller.
        return
    if target.startswith("trn2"):
        os.environ["UNSAFE_FP8FNCAST"] = "1"
        logger.info(
            "vLLM Neuron set UNSAFE_FP8FNCAST=1 for %s. This target has only the "
            "legacy FP8 type.",
            target,
        )


def set_nki_cache_urls_default() -> None:
    """Set the Lite default NKI cache URLs at package import.

    Each process resolves an NKI kernel path ``{nki_cache}/...`` from its own
    ``NKI_COMPILE_CACHE_URL``, so the compiler process and the tracing process must
    get the same value. A value that the user sets is kept.
    """
    try:
        from libtorch_neuronx_lite.envs import default_nki_cache_urls
    except ImportError:
        return
    default_nki_cache_urls()


def __getattr__(name: str) -> Any:
    """
    Gets environment variables lazily.

    Falls through to libtorch_neuronx_lite.envs for NEURON_LIBTORCH_* names
    so callers can access libtorch env vars via this module.

    Args:
        name: Name of the environment variable to retrieve

    Returns:
        Value of the environment variable (type depends on variable)

    Raises:
        AttributeError: If environment variable name is not defined

    Examples:
        >>> import vllm_neuron.envs as envs
        >>> cpu_mode = envs.VLLM_NEURON_CPU_MODE  # Returns bool
        >>> log_level = envs.VLLM_NEURON_LOG_LEVEL  # Returns str
        >>> envs.VLLM_NEURON_NONEXISTENT  # Raises AttributeError
    """
    if name in environment_variables:
        return environment_variables[name]()
    if name.startswith("NEURON_LIBTORCH_"):
        import libtorch_neuronx_lite.envs as libtorch_envs

        return getattr(libtorch_envs, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """
    Return list of available environment variables.

    Returns:
        List of all defined environment variable names

    Examples:
        >>> import vllm_neuron.envs as envs
        >>> variables = dir(envs)
        >>> 'VLLM_NEURON_CPU_MODE' in variables
        True
    """
    return list(environment_variables.keys())


def is_set(name: str) -> bool:
    """
    Check if an environment variable is explicitly set.

    Args:
        name: Name of the environment variable to check

    Returns:
        True if environment variable is explicitly set, False otherwise

    Raises:
        AttributeError: If environment variable name is not defined

    Examples:
        >>> import os
        >>> import vllm_neuron.envs as envs
        >>> os.environ['VLLM_NEURON_CPU_MODE'] = '1'
        >>> envs.is_set('VLLM_NEURON_CPU_MODE')
        True
        >>> envs.is_set('VLLM_NEURON_LOG_LEVEL')  # Not set, uses default
        False
        >>> envs.is_set('VLLM_NEURON_NONEXISTENT')  # Raises AttributeError
    """
    if name in environment_variables:
        return name in os.environ
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@functools.lru_cache
def _valid_backend_values() -> tuple[str, ...]:
    """Return the route names that VLLM_NEURON_BACKEND accepts.

    The names come from `vllm_neuron.backend.NeuronBackend`, which is the one
    definition of the routes. A second copy of the names here can drift from
    that enum, so this function reads the enum instead.

    The import is local, because the `vllm_neuron` package imports this module.
    A module-level import makes an import cycle.

    Returns:
        The accepted values of VLLM_NEURON_BACKEND, in lower case.

    Examples:
        >>> import vllm_neuron.envs as envs
        >>> envs._valid_backend_values()
        ('vllm_neuron', 'neuron_native')
    """
    from vllm_neuron.backend import NeuronBackend

    return tuple(member.value.lower() for member in NeuronBackend)


# Short names that also select a route. `ci/dispatch.py` accepts the same 2
# aliases in `canonical_backend`, and `ci/buildspec/pre-build.sh` rewrites
# `neuron_native` to `neuron` for the image tag. That build alias reaches the
# container, because `Dockerfile.plugin` copies it into VLLM_NEURON_BACKEND. So
# this module must accept `neuron`, or a native image warns and takes the other
# route. Keep this map equal to `_BACKEND_ALIASES` in `ci/dispatch.py`.
_BACKEND_ALIASES = {"neuron": "neuron_native", "nxdi": "vllm_neuron"}


def _canonical_backend(value: str) -> str:
    """Return the route that a VLLM_NEURON_BACKEND value names.

    An alias maps to its route. Any other value passes through, so the caller
    still sees an invalid value and can warn about it.

    Args:
        value: The value of VLLM_NEURON_BACKEND, in lower case.

    Returns:
        The route name, or the value itself when the value is not an alias.

    Examples:
        >>> import vllm_neuron.envs as envs
        >>> envs._canonical_backend("neuron")
        'neuron_native'
        >>> envs._canonical_backend("nxdi")
        'vllm_neuron'
        >>> envs._canonical_backend("neuron_native")
        'neuron_native'
        >>> envs._canonical_backend("neuron_libtorch")
        'neuron_libtorch'
    """
    return _BACKEND_ALIASES.get(value, value)


@functools.lru_cache
def _warn_invalid_backend(value: str) -> None:
    """Write one warning for an invalid VLLM_NEURON_BACKEND value.

    `functools.lru_cache` holds the values that already got a warning, so each
    distinct value gets one warning only. This matters because some callers run
    `is_native_backend()` for each step, and one of them is a per-test fixture.
    A warning on every call floods the log.

    A test that asserts on the warning must call
    `envs._warn_invalid_backend.cache_clear()` first.

    Args:
        value: The invalid value of VLLM_NEURON_BACKEND, in lower case.

    Examples:
        >>> import vllm_neuron.envs as envs
        >>> envs._warn_invalid_backend.cache_clear()
        >>> envs._warn_invalid_backend("neuron_libtorch")
    """
    logger.warning(
        "VLLM_NEURON_BACKEND='%s' is not a valid route. The native route runs "
        "now. Set VLLM_NEURON_BACKEND to one of %s, or to an alias of %s. To "
        "use the default native route, remove the variable.",
        value,
        ", ".join(repr(name) for name in _valid_backend_values()),
        ", ".join(repr(name) for name in sorted(_BACKEND_ALIASES)),
    )


def is_native_backend() -> bool:
    """Return True for the native route.

    The native route is the default. Only VLLM_NEURON_BACKEND=vllm_neuron and
    its alias `nxdi` select the XLA route, which is on the deprecation path.

    This function accepts the 2 aliases of `_BACKEND_ALIASES`, so `neuron`
    selects the native route. A native image carries `VLLM_NEURON_BACKEND=neuron`
    in its own environment, because the build normalizes the route name for the
    image tag. Without the alias that image warns and then takes the XLA route.

    This function writes a warning for a value that is not a route and not an
    alias, because a silent fallback hides the mistake. One example is a
    `torch.compile` backend name such as `neuron_libtorch`. An unknown value
    gets the default route. `vllm_neuron.backend.get_backend()` rejects such a
    value, but the plugin entry point does not call that function, so this
    check is the only one that runs.

    Returns:
        True for the native route. False for the XLA route.

    Examples:
        >>> import os
        >>> import vllm_neuron.envs as envs
        >>> os.environ['VLLM_NEURON_BACKEND'] = 'neuron_native'
        >>> envs.is_native_backend()
        True
        >>> os.environ['VLLM_NEURON_BACKEND'] = 'vllm_neuron'
        >>> envs.is_native_backend()
        False
        >>> os.environ['VLLM_NEURON_BACKEND'] = 'neuron'
        >>> envs.is_native_backend()
        True
        >>> del os.environ['VLLM_NEURON_BACKEND']
        >>> envs.is_native_backend()
        True
    """
    value = os.getenv("VLLM_NEURON_BACKEND", "").lower()
    if not value:
        return True
    route = _canonical_backend(value)
    if route not in _valid_backend_values():
        _warn_invalid_backend(value)
        return True
    return route == "neuron_native"


def get_compile_backend_name() -> str:
    """Return the torch.compile backend name.

    The native route registers lite's backend on demand and returns its name.
    That name is intentionally not "neuron": "neuron" stays reserved for the
    torch_neuronx package so a separate install keeps upstream semantics.
    The XLA route uses "neuron_libtorch", registered at lite import.
    """
    if is_native_backend() and not environment_variables["VLLM_NEURON_CPU_MODE"]():
        from libtorch_neuronx_lite.compile.native_backend import register

        # register() is idempotent: repeated calls return the same name
        # without re-registering, so calling it from this getter is safe.
        return register()
    return "neuron_libtorch"


# The guard filter that each VLLM_NEURON_PRECOMPILE_GUARD_FILTER value selects.
# The value maps to a torch.compiler function name.
_GUARD_FILTERS: dict[str, str] = {
    "portable": "keep_portable_guards_unsafe",
    "skip_all": "skip_all_guards_unsafe",
}


def get_precompile_guard_filter_fn() -> Optional[Callable]:
    """Return the torch.compile guard filter. Return None to keep every guard.

    VLLM_NEURON_PRECOMPILE_GUARD_FILTER selects the filter. "off" or "" keeps
    every guard. "portable" keeps the tensor-metadata, dynamic-shape and
    global-context guards. "skip_all" drops every guard. A filter makes the
    warm start faster, because torch pickles fewer guards.

    A filter that drops the shape guards is NOT safe. Dynamo selects a compiled
    entry by running that entry's guards, so an empty guard set matches every
    call and the first installed entry answers all of them: a 256-token prefill
    then executes the 128-token graph. Warmup running every shape bucket
    populates the entries; it does not make dispatch choose among them. Prefer
    "portable", which keeps the tensor-metadata and dynamic-shape guards.

    Examples:
        >>> if (fn := get_precompile_guard_filter_fn()) is not None:
        ...     compile_options = {"guard_filter_fn": fn}
    """
    value = environment_variables["VLLM_NEURON_PRECOMPILE_GUARD_FILTER"]()
    if value in ("", "off"):
        return None

    name = _GUARD_FILTERS.get(value)
    if name is None:
        logger.warning(
            "VLLM_NEURON_PRECOMPILE_GUARD_FILTER='%s' is not a valid filter. "
            "Every guard is kept. Set the variable to 'off', or to one of %s.",
            value,
            sorted(_GUARD_FILTERS),
        )
        return None

    import torch

    filter_fn = getattr(torch.compiler, name, None)
    if filter_fn is None:
        logger.warning(
            "torch.compiler.%s is not available in torch %s. Every guard is "
            "kept. Upgrade torch, or set "
            "VLLM_NEURON_PRECOMPILE_GUARD_FILTER=off.",
            name,
            torch.__version__,
        )
        return None

    logger.info("torch.compile drops guards with torch.compiler.%s", name)
    return filter_fn


def get_dist_backend() -> str:
    """Return the world process group's backend, which is Gloo on every route.

    Neuron model-parallel groups do not come from here; they hardcode Gloo in
    neuron_parallel_state.py. Collectives are traced into the NEFF rather than
    dispatched at runtime, so no route needs a "neuron" process group -- and
    asking for one would initialize the Neuron runtime, which a driverless
    compile host does not have.
    """
    return "gloo"


def get_kv_headroom_env() -> str | None:
    """Return the explicit headroom variable for either backend.

    An unset reserve keeps the memory-utilization and fractional-cap policy.
    Native, XLA, and CPU use the same variable. Zero enables headroom sizing.

    Returns:
        The active variable name, or None for fractional-cap sizing.

    Examples:
        >>> get_kv_headroom_env()  # doctest: +SKIP
        'VLLM_NEURON_RESERVED_HEADROOM_GIB'
    """
    module = sys.modules[__name__]
    if module.VLLM_NEURON_RESERVED_HEADROOM_GIB is not None:
        return "VLLM_NEURON_RESERVED_HEADROOM_GIB"
    return None


def get_neuron_compile_cache_dir() -> str:
    """Return the local compile cache directory derived from VLLM_CACHE_ROOT.

    If ``VLLM_CACHE_ROOT`` is explicitly set by the user, returns
    ``$VLLM_CACHE_ROOT/neuron/compile_cache`` unconditionally — the user's
    explicit choice is always respected.

    If ``VLLM_CACHE_ROOT`` is not set (default ``~/.cache/vllm``), probes
    the home directory filesystem type.  On multi-node clusters,the home directory
    can be NFS-mounted, which is incompatible with FileLock semantics.  In that case
    the function falls back to ``/tmp/vllm_neuron_wdir_$USER/neuron/compile_cache`` and logs a warning.

    Returns:
        str: Absolute path to the local Neuron compile cache directory.

    Examples:
        >>> import os
        >>> os.environ["VLLM_CACHE_ROOT"] = "/tmp/my_cache"
        >>> get_neuron_compile_cache_dir()
        '/tmp/my_cache/neuron/compile_cache'
    """
    # Cache by VLLM_CACHE_ROOT so the FS probe + NFS-fallback warning only
    # runs once per cache root per process.
    return _resolve_neuron_cache_subdir(
        os.environ.get("VLLM_CACHE_ROOT"), "neuron/compile_cache"
    )


@functools.lru_cache
def _resolve_neuron_cache_subdir(cache_root_override: Optional[str], leaf: str) -> str:
    """Resolve ``<cache_root>/<leaf>``, honoring VLLM_CACHE_ROOT with an NFS fallback.

    An explicit ``VLLM_CACHE_ROOT`` is honored unconditionally. Otherwise the
    default home location is used, with a ``/tmp`` fallback when home is on a
    remote filesystem (NFS or Lustre), which is incompatible with FileLock. The
    result is cached per (override, leaf), so the FS probe runs once each.
    """
    if cache_root_override is not None:
        return os.path.join(cache_root_override, leaf)

    # Probe ~ (guaranteed to exist), not ~/.cache/vllm (may not exist yet).
    if _path_is_remote_filesystem(os.path.expanduser("~")):
        fallback = os.path.join(os.path.expandvars("/tmp/vllm_neuron_wdir_$USER"), leaf)
        logger.warning(
            "Default cache path ~/.cache/vllm/%s is on a remote filesystem "
            "(NFS or Lustre). Falling back to %s.",
            leaf,
            fallback,
        )
        return fallback

    return os.path.join(os.path.expanduser("~/.cache/vllm"), leaf)


def _path_is_remote_filesystem(path: str) -> bool:
    """Return True if *path* is on a remote filesystem (NFS or Lustre).

    Args:
        path: An existing filesystem path to check.

    Returns:
        bool: True if the filesystem is NFS (any variant) or Lustre
        (including FSx for Lustre), False otherwise.
    """
    result = subprocess.check_output(
        ["stat", "-f", "-c", "%T", path],
        stderr=subprocess.STDOUT,
        text=True,
    )
    fs_type = result.strip().lower()
    return fs_type.startswith("nfs") or fs_type == "lustre"


def get_neuron_snapshot_dir() -> str:
    """Return the snapshot bundle root, derived like the compile cache dir.

    Snapshots reference the HLO/NEFF that live under the compile cache, so they
    resolve off the same ``VLLM_CACHE_ROOT`` base and inherit the same NFS/Lustre
    fallback. The two trees sit side by side (``neuron/compile_cache`` and
    ``neuron/snapshots``) under one root.

    Examples:
        >>> import os
        >>> os.environ["VLLM_CACHE_ROOT"] = "/tmp/my_cache"
        >>> get_neuron_snapshot_dir()
        '/tmp/my_cache/neuron/snapshots'
    """
    return _resolve_neuron_cache_subdir(
        os.environ.get("VLLM_CACHE_ROOT"), "neuron/snapshots"
    )


def get_neuron_torch_compile_cache_dir() -> str:
    """Return the TorchInductor cache root under ``VLLM_CACHE_ROOT``.

    The TorchInductor cache holds the FX-level artifacts of ``torch.compile``.
    It sits beside ``neuron/compile_cache`` and ``neuron/snapshots`` under one
    ``VLLM_CACHE_ROOT``. This function returns the shared root only. The caller
    adds the per-configuration and per-rank sub-path. See
    ``vllm_neuron/vllm/inductor_cache.py``.

    Returns:
        str: Absolute path to the TorchInductor cache root.

    Examples:
        >>> import os
        >>> os.environ["VLLM_CACHE_ROOT"] = "/tmp/my_cache"
        >>> get_neuron_torch_compile_cache_dir()
        '/tmp/my_cache/neuron/torch_compile'
    """
    return _resolve_neuron_cache_subdir(
        os.environ.get("VLLM_CACHE_ROOT"), "neuron/torch_compile"
    )
