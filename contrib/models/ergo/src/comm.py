# SPDX-License-Identifier: Apache-2.0
"""2-level hierarchical all-reduce (stride-1 x stride-4) for Amazon Ergo on Trn2 LNC=2.

Opt-in via ``VLLM_NEURON_ERGO_HIERARCHICAL_AR=1`` (default ``0``: standard flat
``tp_group.all_reduce``).

Under ``VLLM_NEURON_ERGO_FP32_REDUCE=all`` (FP32 decode collectives), 64-rank
all-reduce payloads double (e.g. 1–2 MiB at ``T=32..64``). Splitting a 64-rank
all-reduce into two strictly Trn2-LNC=2-legal subgroups — intra-chip stride-1
(size 4: ``[0,1,2,3], [4,5,6,7], ...``) and inter-chip stride-4 (size 16:
``[0,4,8,...], [1,5,9,...], ...``) — via::

    shard = intra_group.reduce_scatter(x, dim=-1)
    shard = inter_group.all_reduce(shard)
    out   = intra_group.all_gather(shard, dim=-1)

reduces cross-chip collective traffic by 4x while preserving exact FP32
accumulation semantics. Process groups are pre-initialized once outside
``torch.device("meta")`` via ``model.initialize_runtime_process_groups()``.
"""

from __future__ import annotations

import os

import torch

# Cache of 2-level hierarchical AR groups keyed by (world_size, intra_size, id(tp_group))
_HIER_AR_GROUPS: dict[tuple[int, int, int], tuple[object, object]] = {}


def hierarchical_ar_enabled() -> bool:
    """Whether ``VLLM_NEURON_ERGO_HIERARCHICAL_AR=1`` is enabled (off by default)."""
    return os.environ.get("VLLM_NEURON_ERGO_HIERARCHICAL_AR", "0").strip() == "1"


def clear_hierarchical_ar_cache() -> None:
    """Clear cached hierarchical process groups (for unit tests)."""
    _HIER_AR_GROUPS.clear()


def resolve_hierarchical_intra_size() -> int:
    """Return the Trn2-legal intra-chip stride-1 group size for the current LNC config.

    Trn2 LNC=2 has 4 logical cores per chip (legal strides 1, 4, 16 -> intra_size=4).
    Trn2 LNC=1 has 8 logical cores per chip (stride 4 is refused; legal strides 1, 8, 32 -> intra_size=8).
    """
    try:
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        lnc = int(get_logical_nc_config())
    except Exception:
        lnc = 2
    return 8 if lnc == 1 else 4


def get_hierarchical_ar_groups(tp_group, intra_size: int | None = None):
    """Return Trn2-legal 2-level hierarchical AR subgroups:
    * ``intra_group``: stride 1 (size ``intra_size``: 4 at LNC=2, 8 at LNC=1)
    * ``inter_group``: stride ``intra_size``

    Builds global rank tables across ALL DP/PP TP replicas when ``global_world_size > W``
    so ``dist.new_group()`` never deadlocks under DP > 1. Returns ``(None, None)``
    when ``world_size <= intra_size`` or not divisible by ``intra_size``.
    """
    if intra_size is None:
        intra_size = resolve_hierarchical_intra_size()
    W = tp_group.world_size
    if W <= intra_size or W % intra_size != 0:
        return None, None
    key = (W, intra_size, id(tp_group))
    cached = _HIER_AR_GROUPS.get(key)
    if cached is not None:
        return cached
    if torch.compiler.is_compiling():
        # Creating a process group is a collective plus host I/O (Trn2 group-shape
        # check reads sysfs); it cannot run inside a traced forward.
        raise RuntimeError(
            f"Hierarchical AR groups (world_size={W}, intra_size={intra_size}) were not "
            "created before tracing. Call model.initialize_runtime_process_groups() "
            "after exiting the meta device context, not in forward."
        )

    from vllm_neuron import envs
    from vllm_neuron.parallel.neuron_parallel_state import init_model_parallel_group

    ranks = list(tp_group.ranks)
    # Build global group tables across all TP replicas so DP > 1 / PP > 1 invokes
    # dist.new_group() in identical order on every rank in the world.
    global_world_size = W
    try:
        from vllm.distributed.parallel_state import get_world_group

        wg = get_world_group()
        if wg is not None and int(wg.world_size) >= W and int(wg.world_size) % W == 0:
            global_world_size = int(wg.world_size)
    except Exception:
        global_world_size = W

    if global_world_size > W:
        num_tp_groups = global_world_size // W
        intra_ranks = []
        inter_ranks = []
        for g in range(num_tp_groups):
            base = g * W
            tp_r = [base + i for i in range(W)]
            intra_ranks.extend(
                tp_r[i : i + intra_size] for i in range(0, W, intra_size)
            )
            inter_ranks.extend(tp_r[off::intra_size] for off in range(intra_size))
    else:
        intra_ranks = [ranks[i : i + intra_size] for i in range(0, W, intra_size)]
        inter_ranks = [ranks[off::intra_size] for off in range(intra_size)]
    local_rank = getattr(tp_group, "local_rank", tp_group.rank_in_group)
    backend = envs.get_dist_backend()
    intra_g = init_model_parallel_group(
        group_ranks=intra_ranks,
        local_rank=local_rank,
        backend=backend,
        group_name=f"ergo_hier_intra_{intra_size}",
        mesh=intra_ranks,
    )
    inter_g = init_model_parallel_group(
        group_ranks=inter_ranks,
        local_rank=local_rank,
        backend=backend,
        group_name=f"ergo_hier_inter_{W // intra_size}",
        mesh=inter_ranks,
    )
    _HIER_AR_GROUPS[key] = (intra_g, inter_g)
    return intra_g, inter_g


def hierarchical_all_reduce(
    tp_group, tensor: torch.Tensor, intra_size: int | None = None
) -> torch.Tensor:
    """All-reduce ``tensor`` over ``tp_group``, using pre-initialized 2-level
    hierarchical AR when ``VLLM_NEURON_ERGO_HIERARCHICAL_AR=1``."""
    if intra_size is None:
        intra_size = resolve_hierarchical_intra_size()
    W = getattr(tp_group, "world_size", 1)
    if (
        hierarchical_ar_enabled()
        and W > intra_size
        and W % intra_size == 0
        and tensor.dim() >= 1
        and tensor.shape[-1] % intra_size == 0
    ):
        cached = _HIER_AR_GROUPS.get((W, intra_size, id(tp_group)))
        if cached is None:
            raise RuntimeError(
                "VLLM_NEURON_ERGO_HIERARCHICAL_AR=1 requires pre-initialized hierarchical AR "
                "process groups. Call model.initialize_runtime_process_groups() after exiting "
                "the meta device context and before graph tracing/forward."
            )
        intra_g, inter_g = cached
        if intra_g is not None and inter_g is not None:
            shard = intra_g.reduce_scatter(tensor, dim=-1)
            out_s = inter_g.all_reduce(shard)
            shard = shard if out_s is None else out_s
            return intra_g.all_gather(shard, dim=-1)
    out = tp_group.all_reduce(tensor)
    return tensor if out is None else out
