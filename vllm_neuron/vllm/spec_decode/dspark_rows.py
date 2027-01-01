# SPDX-License-Identifier: Apache-2.0
"""DSpark verify steps on a fixed row budget (``VLLM_NEURON_DSPARK_ROWS``).

Without the switch a verify step has ``bucket x (K + 1)`` rows: every request drafts the server's K. With it the
verify graph has a fixed number of rows (one graph per entry of the list, for example ``32,64,128``), and the
scheduler shares those rows among the running requests each step:

* the rows of a step are the live requests' rows, one row for each padding request of the request bucket (or one
  shared tail padding row when ``VLLM_NEURON_DSPARK_ROWS_SHARE_PAD=1``), and padding after them; the graph takes
  the smallest listed row count that holds them;
* every request gets the same number of drafts while they fit; when they do not, the requests whose last block
  was fully accepted come first, and a request left without drafts decodes plain in the same step;
* with ``VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE=1``, :func:`plan_step_confidence` allocates rows by cumulative
  draft survival probability weighted by P90-ITL priority and downshifts graphs when tail rows are low-yield;
* when no request would get a draft (more requests than rows), the step is the plain decode step.

This module holds the pure parts: parsing, the sharing rule, the list of graphs a server can reach, the index
arrays of one step, and the grouped-block packing (:func:`build_block_layout`) for
``VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=1``. The scheduler (``vllm_neuron/vllm/core/scheduler.py``) cuts each
request's drafts with :func:`plan_step` or :func:`plan_step_confidence`; the runner builds the step with
:func:`build_layout`.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

# The decode MoE path serves up to this many rows of one step (32-token chunks of the busy-expert kernel); more
# rows leave it for the prefill kernel.
MAX_ROWS = 128

ENV = "VLLM_NEURON_DSPARK_ROWS"
_TRUTHY = ("1", "true", "yes", "on")
_FALSY = ("0", "false", "no", "off")


def _env_flag_enabled(env: Mapping[str, str], name: str) -> bool:
    """Match ``envs._optional_perf_flag_int`` and ``inductor_cache._env_truthy`` exactly."""
    raw = str(env.get(name, "0")).strip().lower()
    if not raw or raw in _FALSY:
        return False
    if raw in _TRUTHY:
        return True
    try:
        return int(raw) != 0
    except ValueError:
        return False


def is_share_pad_enabled(environ=None) -> bool:
    """Whether ``VLLM_NEURON_DSPARK_ROWS_SHARE_PAD=1`` is enabled (default off)."""
    env = os.environ if environ is None else environ
    return _env_flag_enabled(env, "VLLM_NEURON_DSPARK_ROWS_SHARE_PAD")


def is_confidence_adaptive_enabled(environ=None) -> bool:
    """Whether ``VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE=1`` is enabled (default off)."""
    env = os.environ if environ is None else environ
    return _env_flag_enabled(env, "VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE")


def confidence_min_prob(environ=None) -> float:
    """Minimum cumulative survival probability kept by confidence-adaptive verify (default 0.15)."""
    env = os.environ if environ is None else environ
    raw = str(env.get("VLLM_NEURON_DSPARK_CONF_MIN_PROB", "0.15")).strip()
    try:
        val = float(raw) if raw else 0.15
    except ValueError:
        val = 0.15
    if not math.isfinite(val):
        val = 0.15
    return min(0.99, max(0.0, val))


def is_planner_v2_enabled(environ=None) -> bool:
    """Whether ``VLLM_NEURON_DSPARK_ROWS_PLANNER_V2=1`` is enabled (default off).

    Enables context-bucketed graph latency EMAs, zero-waste in-graph slack-row fill,
    unblocked evaluation of larger verify graphs (e.g. ``rows=128``), and an O(B)-calibrated
    latency prior for ``VERIFY_BLOCK_ROWS=1`` + ``MXFP4_MID_T=1``.
    """
    env = os.environ if environ is None else environ
    return _env_flag_enabled(env, "VLLM_NEURON_DSPARK_ROWS_PLANNER_V2")


def rows_min_per_req(environ=None) -> int:
    """Minimum drafts/request floor from ``VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ`` (default 0: off).

    When > 0 (e.g. 3), prunes small verify row graphs (such as ``(12, 32)`` and ``(16, 32)``)
    from both compile-time ``reachable_graphs`` and runtime ``plan_step`` / ``plan_step_confidence``
    so high-B buckets never compile deadweight NEFFs or collapse to K=1 verify steps.
    """
    env = os.environ if environ is None else environ
    raw = str(env.get("VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ", "0")).strip()
    if not raw:
        return 0
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ must be a non-negative integer, got {raw!r}"
        ) from exc
    if val < 0:
        raise ValueError(
            f"VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ must be >= 0, got {val}"
        )
    return min(val, MAX_ROWS)


def min_graph_for_bucket(
    padded: int,
    graphs: Sequence[int],
    k: int,
    buckets: Sequence[int],
    *,
    share_pad_row: bool = False,
    min_drafts_per_req: int = 0,
) -> int | None:
    """Minimum allowed row graph for request bucket ``padded`` under ``min_drafts_per_req``.

    Depends strictly on compile-time bucket geometry (never on runtime ``avail`` or live
    request count inside the bucket) so compile-time ``reachable_graphs`` and runtime
    ``plan_step`` / ``plan_step_confidence`` / ``_rows_plan_step`` always agree on the exact
    set of warmed graphs for ``padded``.
    """
    if not graphs:
        return None
    min_k = max(0, int(min_drafts_per_req))
    if min_k <= 0:
        return graphs[0]
    sorted_b = sorted(set(int(b) for b in buckets if int(b) > 0))
    prev_b = 0
    for b in sorted_b:
        if b < padded:
            prev_b = b
        else:
            break
    n_lo = prev_b + 1
    if n_lo > padded:
        n_lo = 1
    pad_rows = (1 if n_lo < padded else 0) if share_pad_row else (padded - n_lo)
    eff_min_k = min(max(0, int(k)), min_k)
    lo_min = max(padded, n_lo * (1 + eff_min_k) + pad_rows)
    floor_g = graph_rows_for(min(lo_min, graphs[-1]), graphs)
    return floor_g if floor_g is not None else graphs[-1]


def parse_rows(text: str) -> tuple[int, ...]:
    """Parse ``"32,64,128"`` (verify row counts, ascending) into a tuple; empty text is off (empty tuple).

    Raises:
        ValueError: An entry is not a positive whole number, the list does not ascend, or an entry is above
            :data:`MAX_ROWS`.

    Example:
        >>> parse_rows("32, 64,128")
        (32, 64, 128)
        >>> parse_rows("")
        ()
    """
    text = (text or "").strip()
    if not text:
        return ()
    out = []
    for item in text.split(","):
        item = item.strip()
        if not item.isdigit() or int(item) < 2:
            raise ValueError(f"{ENV} must be a list of row counts such as '32,64,128', got {text!r}")
        out.append(int(item))
    if any(b <= a for a, b in zip(out, out[1:])):
        raise ValueError(f"{ENV} entries must ascend, got {text!r}")
    if out[-1] > MAX_ROWS:
        raise ValueError(
            f"{ENV} entries must be at most {MAX_ROWS} rows (what the decode MoE path serves), got {text!r}"
        )
    return tuple(out)


def padded_requests(n: int, buckets: Sequence[int]) -> int:
    """The request bucket of ``n`` live requests: the smallest bucket that holds them, else ``n``.

    Example:
        >>> [padded_requests(n, [1, 2, 4, 8, 32]) for n in (1, 3, 8, 9, 33)]
        [1, 4, 8, 32, 33]
    """
    for b in sorted(buckets):
        if b >= n:
            return b
    return n


def graph_rows_for(rows: int, graphs: Sequence[int]) -> int | None:
    """The smallest listed row count that holds ``rows``, or None when none does.

    Example:
        >>> graph_rows_for(20, (32, 64)), graph_rows_for(33, (32, 64)), graph_rows_for(65, (32, 64))
        (32, 64, None)
    """
    for g in graphs:
        if g >= rows:
            return g
    return None


def share_rows(caps: Sequence[int], free: int) -> list[int]:
    """Share ``free`` draft rows among requests, in rank order (best first); ``caps[i]`` is what request i can take.

    Every request gets the same number while they fit (the largest level L with ``sum(min(cap, L)) <= free``);
    the rows left go to the first requests, each up to its cap: a few long blocks and many short ones, the long ones
    for the best ranked.

    Example:
        >>> share_rows([7, 7, 7], 30)  # all fit at 7? 21 <= 30
        [7, 7, 7]
        >>> share_rows([7, 7, 7, 7], 10)  # level 2 uses 8, two rows left go to the first request
        [4, 2, 2, 2]
        >>> share_rows([7, 7, 7], 2)  # fewer rows than requests: the first two get one draft
        [1, 1, 0]
        >>> share_rows([0, 7, 2], 6)
        [0, 4, 2]
    """
    caps = [max(0, int(c)) for c in caps]
    free = max(0, int(free))
    out = [0] * len(caps)
    if not caps or free == 0:
        return out
    level = 0
    while level < max(caps) and sum(min(c, level + 1) for c in caps) <= free:
        level += 1
    out = [min(c, level) for c in caps]
    left = free - sum(out)
    for i, c in enumerate(caps):
        if left <= 0:
            break
        # fewer rows than requests: one draft each for the first ones (the first draft is the likeliest to be accepted)
        give = min(c - out[i], left if level else 1)
        out[i] += give
        left -= give
    return out


@dataclass(frozen=True)
class RowPlan:
    """What one verify step does: the graph's row count, the request bucket, and each request's drafts."""

    graph_rows: int
    padded_reqs: int
    drafts: tuple[int, ...]  # per request, in the order given to plan_step

    @property
    def live_rows(self) -> int:
        return len(self.drafts) + sum(self.drafts)


def plan_step(
    avail: Sequence[int],
    k: int,
    graphs: Sequence[int],
    buckets: Sequence[int],
    rank: Sequence[int] | None = None,
    share_pad_row: bool = False,
    min_drafts_per_req: int = 0,
) -> RowPlan | None:
    """Plan a verify step: how many drafts each request takes, and which graph runs it. None = plain decode step.

    ``avail[i]`` is the drafts request i has (0 for a request that has none yet), ``k`` the most one request may
    use, ``graphs`` the listed row counts, ``buckets`` the request buckets, ``rank`` the request indices best first
    (default: in order; the best are the requests whose last block was fully accepted).

    The rows of the step are one per live request plus its drafts, one per padding request of the bucket (or one
    shared tail row when ``share_pad_row=True``), and padding up to the graph. The graph is the smallest listed
    row count that holds every wanted draft; when even the largest cannot, the requests share the rows of the
    largest (:func:`share_rows`).

    Example (graphs 32, 64, 128; K = 7; buckets 1, 2, 4, 8, 16, 32):
        >>> g, b = (32, 64, 128), (1, 2, 4, 8, 16, 32)
        >>> p = plan_step([7], 7, g, b)  # one request: 8 rows, the 32-row graph
        >>> (p.graph_rows, p.padded_reqs, p.drafts)
        (32, 1, (7,))
        >>> p = plan_step([7] * 24, 7, g, b)  # 24 requests, 8 padding: 128 rows, drafts of 4 and 5
        >>> (p.graph_rows, p.padded_reqs, sorted(set(p.drafts)), p.live_rows + 8)
        (128, 32, [4], 128)
        >>> plan_step([7] * 40, 7, (64,), (64,)) is None  # 40 requests, 24 padding rows: 64 rows hold no draft
        True
    """
    n = len(avail)
    if n == 0 or not graphs:
        return None
    padded = padded_requests(n, buckets)
    eff_graphs = tuple(graphs)
    if min_drafts_per_req > 0:
        floor_g = min_graph_for_bucket(
            padded,
            eff_graphs,
            k,
            buckets,
            share_pad_row=share_pad_row,
            min_drafts_per_req=min_drafts_per_req,
        )
        if floor_g is not None:
            eff_graphs = tuple(g for g in eff_graphs if g >= floor_g)
        if not eff_graphs:
            return None
    pad_rows = (1 if n < padded else 0) if share_pad_row else (padded - n)
    caps = [min(k, max(0, int(a))) for a in avail]
    if sum(caps) == 0:
        return None
    want = max(n + sum(caps) + pad_rows, padded)
    graph = graph_rows_for(want, eff_graphs)
    if graph is not None:
        return RowPlan(graph, padded, tuple(caps))
    graph = eff_graphs[-1]
    if graph < padded:
        return None
    free = graph - pad_rows - n
    if free < 1:
        return None
    order = list(rank) if rank is not None else list(range(n))
    given = share_rows([caps[i] for i in order], free)
    drafts = [0] * n
    for i, d in zip(order, given):
        drafts[i] = d
    if sum(drafts) == 0:
        return None
    return RowPlan(graph, padded, tuple(drafts))


def survival_probs(cap: int, conf: Sequence[float] | None) -> list[float]:
    """Cumulative draft survival probabilities ``S_j = prod_{m <= j} clamp(c_m, 0.01, 0.99)``.

    When ``conf`` is ``None`` or empty (first step before a request has a confidence output),
    falls back to a neutral geometric decay ``0.75 ** (j + 1)``.
    """
    cap = max(0, int(cap))
    if cap == 0:
        return []
    if not conf:
        p = 1.0
        out: list[float] = []
        for _ in range(cap):
            p *= 0.75
            out.append(p)
        return out
    p = 1.0
    out = []
    last_c = 0.75
    for j in range(cap):
        c = float(conf[j]) if j < len(conf) else last_c
        if not np.isfinite(c):
            c = 0.5
        c = min(0.99, max(0.01, c))
        last_c = c
        p *= c
        out.append(p)
    return out


def allocate_confidence_rows(
    caps: Sequence[int],
    survivals: Sequence[Sequence[float]],
    free: int,
    itl_weights: Sequence[float] | None = None,
) -> list[int]:
    """Exact greedy max-marginal-gain draft allocation across requests.

    Maximizes ``sum_i w_i * sum_{j < d_i} S_{i,j}`` subject to ``sum_i d_i <= free`` and
    ``0 <= d_i <= caps[i]``. Because ``S_{i,j}`` is non-increasing in ``j``, greedy selection
    of the highest weighted marginal survival gain is globally optimal.
    """
    n = len(caps)
    free = max(0, int(free))
    out = [0] * n
    if n == 0 or free == 0:
        return out
    weights = [max(0.01, float(w)) for w in itl_weights] if itl_weights is not None else [1.0] * n
    budget = min(free, sum(max(0, int(c)) for c in caps))
    for _ in range(budget):
        best_i = -1
        best_key = (-1.0, 0, 0)
        for i in range(n):
            d = out[i]
            if d >= caps[i]:
                continue
            gain = weights[i] * float(survivals[i][d])
            key = (gain, -d, -i)
            if key > best_key:
                best_key = key
                best_i = i
        if best_i < 0:
            break
        out[best_i] += 1
    return out


def plan_step_confidence(
    avail: Sequence[int],
    confidences: Sequence[Sequence[float] | None],
    k: int,
    graphs: Sequence[int],
    buckets: Sequence[int],
    *,
    itl_weights: Sequence[float] | None = None,
    graph_costs: Mapping[int, float] | None = None,
    min_prob: float = 0.15,
    share_pad_row: bool = False,
    planner_v2: bool = False,
    min_drafts_per_req: int = 0,
) -> RowPlan | None:
    """CoRe-Draft confidence-adaptive verify planner over ``VLLM_NEURON_DSPARK_ROWS``.

    Uses per-token cumulative survival probabilities ``S_{i,j}`` from DSpark's confidence head
    (weighted by P90-ITL priority ``itl_weights``) to:
      1. Prune low-probability tail drafts with ``S_{i,j} < min_prob``;
      2. Allocate verify rows to maximize expected weighted accepted tokens for each candidate graph ``g``;
      3. Select the graph ``g`` maximizing expected weighted tokens per unit step latency
         ``R(g) / C(g)`` (downshifting e.g. 128->64 or 64->32 when extra tail rows are low-yield).

    When ``planner_v2=True`` (``VLLM_NEURON_DSPARK_ROWS_PLANNER_V2=1``):
      - Never leaves already-paid slack rows inside a chosen graph ``g`` empty (pass 1 fills
        ``S_{i,j} >= min_prob``, pass 2 fills remaining paid slack up to ``caps[i]`` in
        descending weighted survival order);
      - Does NOT prematurely break before evaluating larger graphs (e.g. ``g=128``) when
        ``eff_caps`` fits in ``g=64``, breaking only when full ``caps`` are satisfied;
      - Uses an O(B)-calibrated prior (``1.0 + 0.0011 * g``) matching ``VERIFY_BLOCK_ROWS=1`` +
        ``MXFP4_MID_T=1`` scaling;
      - Never returns ``None`` on transient low-confidence streaks while ``sum(caps) > 0``.

    When ``min_drafts_per_req > 0`` (``VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ``), restricts
    candidate graphs to ``>= min_graph_for_bucket(...)`` so runtime never selects a pruned
    ``(padded, g)`` NEFF.

    Composes directly with ``VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=1`` (compact ``RowLayout`` packed by
    :func:`build_block_layout`) and ``VLLM_NEURON_DSPARK_ROWS_SHARE_PAD=1``.
    """
    n = len(avail)
    if n == 0 or not graphs:
        return None
    padded = padded_requests(n, buckets)
    caps = [min(k, max(0, int(a))) for a in avail]
    if sum(caps) == 0:
        return None
    weights = [max(0.01, float(w)) for w in itl_weights] if itl_weights is not None else [1.0] * n
    thresh = min(0.99, max(0.0, float(min_prob)))

    survivals: list[list[float]] = []
    eff_caps: list[int] = []
    for i in range(n):
        c_vec = confidences[i] if i < len(confidences) else None
        s_vec = survival_probs(caps[i], c_vec)
        survivals.append(s_vec)
        ec = 0
        for p in s_vec:
            if p >= thresh:
                ec += 1
            else:
                break
        eff_caps.append(ec)

    if not planner_v2 and sum(eff_caps) == 0:
        return None

    pad_rows = (1 if n < padded else 0) if share_pad_row else (padded - n)
    floor_g = (
        min_graph_for_bucket(
            padded,
            graphs,
            k,
            buckets,
            share_pad_row=share_pad_row,
            min_drafts_per_req=min_drafts_per_req,
        )
        if min_drafts_per_req > 0
        else None
    )
    feasible_graphs = [
        g
        for g in graphs
        if g >= padded and (g - pad_rows - n) >= 1 and (floor_g is None or g >= floor_g)
    ]
    if not feasible_graphs:
        return None

    if planner_v2 and min_drafts_per_req > 0 and n >= 2:
        # Runtime P90 floor: skip undersized graphs that would truncate requests below
        # min(caps[i], min_drafts_per_req) when a larger feasible graph fits actual_need.
        # Capping by sum(min(c, min_drafts_per_req)) guarantees the chosen graph's allocated
        # rows exceed every skipped smaller graph, so the runner dispatches the exact same NEFF.
        min_k_eff = min(k, int(min_drafts_per_req))
        actual_need = sum(min(c, min_k_eff) for c in caps)
        wide_enough = [g for g in feasible_graphs if (g - pad_rows - n) >= actual_need]
        if wide_enough:
            feasible_graphs = wide_enough

    # Dimensionless latency prior. When graph_costs has measured latencies (e.g. seconds)
    # for only a subset of candidate graphs, anchor unobserved graphs onto the SAME unit
    # scale instead of mixing measured seconds with unitless fallback costs.
    prior_slope = 0.0011 if planner_v2 else 0.002

    def _prior_cost(g_val: int) -> float:
        return 1.0 + prior_slope * float(g_val)

    observed: dict[int, float] = {}
    if graph_costs is not None:
        for g in feasible_graphs:
            val = graph_costs.get(g)
            if val is not None and float(val) > 0.0:
                observed[g] = float(val)

    if observed:
        ratios = sorted(observed[g] / _prior_cost(g) for g in observed)
        anchor_scale = ratios[len(ratios) // 2]
    else:
        anchor_scale = 1.0

    best_plan: RowPlan | None = None
    best_rate = -1.0
    prev_cost = 0.0

    for g in feasible_graphs:
        raw_cost = observed[g] if g in observed else anchor_scale * _prior_cost(g)
        # Keep candidate graph costs strictly non-decreasing so noisy timing EMAs never prefer a
        # larger graph for identical draft counts.
        cost = max(raw_cost, prev_cost * 1.01) if prev_cost > 0.0 else raw_cost
        prev_cost = cost

        free = g - pad_rows - n
        if planner_v2:
            # Pass 1: fill high-confidence drafts (S_{i,j} >= min_prob).
            drafts = allocate_confidence_rows(eff_caps, survivals, free, weights)
            # Pass 2: zero-waste slack fill — fill remaining paid verify rows up to full caps
            # in descending weighted marginal survival order (zero extra latency!).
            rem_free = free - sum(drafts)
            if rem_free > 0:
                rem_caps = [caps[i] - drafts[i] for i in range(n)]
                rem_surv = [survivals[i][drafts[i] :] for i in range(n)]
                extra = allocate_confidence_rows(rem_caps, rem_surv, rem_free, weights)
                drafts = [drafts[i] + extra[i] for i in range(n)]
        else:
            drafts = allocate_confidence_rows(eff_caps, survivals, free, weights)
        if sum(drafts) == 0:
            continue

        reward = sum(
            weights[i] * (1.0 + sum(survivals[i][: drafts[i]]))
            for i in range(n)
        )
        rate = reward / cost
        if rate > best_rate:
            best_rate = rate
            best_plan = RowPlan(g, padded, tuple(drafts))

        sat_caps = caps if planner_v2 else eff_caps
        if all(drafts[i] >= sat_caps[i] for i in range(n)):
            break

    return best_plan


def reachable_graphs(
    k: int,
    graphs: Sequence[int],
    buckets: Sequence[int],
    max_num_seqs: int,
    share_pad_row: bool = False,
    min_drafts_per_req: int = 0,
) -> list[tuple[int, int]]:
    """Every ``(request bucket, graph rows)`` pair a verify step can take: what the warm-up compiles.

    A step with ``n`` live requests has between ``n + 1`` (one draft) and ``min(n * (K + 1), budget)`` rows, plus
    the padding requests' rows (or 1 shared row when ``share_pad_row=True``); the graphs it can take are the
    listed row counts from the smallest that holds the first to the smallest that holds the last.

    When ``min_drafts_per_req > 0`` (``VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ``), graphs below
    :func:`min_graph_for_bucket` are pruned for that bucket.

    Example:
        >>> reachable_graphs(7, (32, 64, 128), (1, 2, 4, 8, 16, 32), 32)
        [(1, 32), (2, 32), (4, 32), (8, 32), (8, 64), (16, 32), (16, 64), (16, 128), (32, 64), (32, 128)]
    """
    out: set[tuple[int, int]] = set()
    if not graphs:
        return []
    top = graphs[-1]
    for n in range(1, max_num_seqs + 1):
        padded = padded_requests(n, buckets)
        pad_rows = (1 if n < padded else 0) if share_pad_row else (padded - n)
        lo = max(n + 1 + pad_rows, padded)
        hi = min(max(n * (k + 1) + pad_rows, padded), top)
        if lo > hi:
            continue
        first, last = graph_rows_for(lo, graphs), graph_rows_for(hi, graphs)
        if first is None or last is None:
            continue
        if min_drafts_per_req > 0:
            floor_g = min_graph_for_bucket(
                padded,
                graphs,
                k,
                buckets,
                share_pad_row=share_pad_row,
                min_drafts_per_req=min_drafts_per_req,
            )
            if floor_g is not None:
                first = max(first, floor_g)
                last = max(last, floor_g)
        out.update((padded, g) for g in graphs if first <= g <= last)
    return sorted(out)


@dataclass
class RowLayout:
    """The index arrays of one verify step on a row graph (numpy, request-major, all of fixed shape per graph).

    ``row_req`` [graph_rows]: the request slot of each row (padding rows name the last slot).
    ``num_draft`` [padded_reqs]: drafts of each slot (0 for padding slots).
    ``cu_draft`` / ``cu_sampled`` [padded_reqs]: running totals of drafts and of ``drafts + 1``.
    ``bonus`` [padded_reqs]: the row of each slot's last sampled token.
    ``target`` [graph_rows - padded_reqs] (or ``[graph_rows - 1]`` when ``share_pad_row=True``): the row of each
        draft's target token (padding entries name row 0).
    ``live_rows``: rows of the live requests; the rest are the padding slots' rows and padding.
    ``share_pad_row``: whether all padding slots share the single tail padding row ``graph_rows - 1``.
    """

    graph_rows: int
    padded_reqs: int
    row_req: np.ndarray
    num_draft: np.ndarray
    cu_draft: np.ndarray
    cu_sampled: np.ndarray
    bonus: np.ndarray
    target: np.ndarray
    live_rows: int
    share_pad_row: bool = False

    def draft_source_indices(self, k: int) -> np.ndarray:
        """Flat gather indices ``[graph_rows]`` int64 into a ``[padded_reqs, 1 + k]`` draft tensor.

        Row ``j`` (``0 <= j <= num_draft[i]``) of request slot ``i`` reads ``i * (1 + k) + j``
        (column 0 = anchor/bonus token, columns 1.. = drafts). Trailing padding rows read 0.
        """
        stride = 1 + int(k)
        src = np.zeros(self.graph_rows, dtype=np.int64)
        pos = 0
        limit = self.live_rows if self.share_pad_row else self.graph_rows
        for i in range(self.padded_reqs):
            cnt = int(self.num_draft[i]) + 1
            if pos + cnt > limit:
                break
            src[pos : pos + cnt] = i * stride + np.arange(cnt, dtype=np.int64)
            pos += cnt
        return src


def build_layout(
    drafts: Sequence[int],
    padded_reqs: int,
    graph_rows: int,
    share_pad_row: bool = False,
) -> RowLayout:
    """Index arrays of a step whose live requests hold ``drafts[i]`` drafts each, on a graph of ``graph_rows``.

    Rows run request after request (a request's rows are its anchor and its drafts), then one row for each padding
    slot (or one shared tail row ``graph_rows - 1`` when ``share_pad_row=True``), then padding rows. Every row is
    sampled, so the sampler sees ``graph_rows`` rows, and the rejection sampler gets one slot per bucket entry.

    Raises:
        ValueError: The rows do not fit the graph.

    Example:
        >>> lay = build_layout([2, 0, 1], 4, 12)
        >>> lay.row_req.tolist()
        [0, 0, 0, 1, 2, 2, 3, 3, 3, 3, 3, 3]
        >>> lay.num_draft.tolist(), lay.cu_draft.tolist(), lay.cu_sampled.tolist()
        ([2, 0, 1, 0], [2, 2, 3, 3], [3, 4, 6, 7])
        >>> lay.bonus.tolist(), lay.target.tolist()
        ([2, 3, 5, 6], [0, 1, 4, 0, 0, 0, 0, 0])
    """
    n = len(drafts)
    if padded_reqs < n:
        raise ValueError(f"{n} requests do not fit {padded_reqs} request slots")
    num_draft = np.zeros(padded_reqs, dtype=np.int64)
    num_draft[:n] = np.asarray(drafts, dtype=np.int64)
    counts = num_draft + 1  # one row for a padding slot too
    cu_draft = np.cumsum(num_draft)
    cu_sampled = np.cumsum(counts)
    if share_pad_row:
        cu_sampled = np.minimum(cu_sampled, graph_rows)
    live = n + int(num_draft.sum())
    if share_pad_row:
        pad_rows = 1 if n < padded_reqs else 0
        total = live + pad_rows
        if total > graph_rows:
            raise ValueError(f"a step of {total} rows does not fit the {graph_rows}-row graph")
        row_req = np.full(graph_rows, padded_reqs - 1, dtype=np.int32)
        row_req[:live] = np.repeat(np.arange(n, dtype=np.int32), counts[:n])
        bonus = np.full(padded_reqs, graph_rows - 1, dtype=np.int64)
        bonus[:n] = cu_sampled[:n] - 1
        target_len = max(graph_rows - 1, 0)
    else:
        total = int(counts.sum())
        if total > graph_rows:
            raise ValueError(f"a step of {total} rows does not fit the {graph_rows}-row graph")
        row_req = np.full(graph_rows, padded_reqs - 1, dtype=np.int32)
        row_req[:total] = np.repeat(np.arange(padded_reqs, dtype=np.int32), counts)
        bonus = cu_sampled - 1
        target_len = max(graph_rows - padded_reqs, 0)
    target = np.zeros(target_len, dtype=np.int64)
    t = 0
    for i in range(n):
        d = int(num_draft[i])
        start = int(cu_sampled[i]) - d - 1
        target[t : t + d] = np.arange(start, start + d)
        t += d
    return RowLayout(
        graph_rows,
        padded_reqs,
        row_req,
        num_draft,
        cu_draft,
        cu_sampled,
        bonus,
        target,
        live,
        share_pad_row=share_pad_row,
    )


def validate_config(vllm_config) -> bool:
    """Check the server config against ``VLLM_NEURON_DSPARK_ROWS`` and say whether the switch is on.

    The switch needs DSpark, synchronous scheduling (the drafts of a step are cut on the host, from the drafter's
    last output), and no K table (the table sets K per server; here the rows set the drafts per step) and no synthetic
    acceptance length (it is defined for a fixed number of drafts per step).

    Raises:
        ValueError: The switch is set and one of those does not hold, or the list is malformed.
    """
    from vllm_neuron import envs

    text = envs.VLLM_NEURON_DSPARK_ROWS
    if not parse_rows(text):
        return False
    spec = vllm_config.speculative_config
    if spec is None or getattr(spec, "method", None) != "dspark":
        raise ValueError(f"{ENV} needs speculative decoding with method dspark")
    if envs.VLLM_NEURON_DSPARK_K_TABLE:
        raise ValueError(f"{ENV} replaces VLLM_NEURON_DSPARK_K_TABLE: unset one of them")
    if getattr(spec, "rejection_sample_method", "standard") == "synthetic":
        raise ValueError(f"{ENV} does not combine with rejection_sample_method='synthetic'")
    if getattr(getattr(vllm_config, "parallel_config", None), "data_parallel_size", 1) > 1:
        raise ValueError(f"{ENV} does not combine with data parallelism (an idle rank would run another graph)")
    if vars(vllm_config).get("use_v2_model_runner") is True:
        raise ValueError(f"{ENV} is built for the V1 model runner")
    return True


# Maximum active query tokens per request supported by nkilib attention_block_tkg.
VERIFY_BLOCK_MAX_S = 8
# Default request-block chunk width for length-stratified tiered global DCP verify (matches dcp_row_chunks).
TIERED_CHUNK_SIZE = 8
# Default minimum context bucket for tiered global DCP verify.
TIERED_MIN_CTX = 131072
# Coarse sequence-length tier boundaries (global tokens) for stable block-sort caching.
TIERED_BOUNDARIES = (0, 65536, 131072, 262144)


def verify_tiered_chunk_size(environ=None) -> int:
    """Chunk width (in request blocks) for ``VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED=1``.

    Controlled by ``VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE`` (default ``8``; allowed ``4`` or ``8``).
    Setting ``4`` enables 4-block tiering on ``B=12`` (3x4) and ``B=16`` (4x4), isolating a small
    number of >262K requests without forcing an entire 8-request half-batch onto 524K reads.
    """
    env = os.environ if environ is None else environ
    raw = str(env.get("VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE", str(TIERED_CHUNK_SIZE))).strip()
    if not raw:
        return TIERED_CHUNK_SIZE
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE must be 4 or 8, got {raw!r}"
        ) from exc
    if val not in (4, 8):
        raise ValueError(
            f"VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE must be 4 or 8, got {val}"
        )
    return val


def verify_tiered_min_ctx(environ=None) -> int:
    """Minimum ``ctx_bucket`` that compiles tiered profiles (default ``131072``).

    Controlled by ``VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_CTX``. Setting ``524288`` restricts
    multi-profile tiered compilation to 524K targets only, avoiding NEFF HBM expansion on
    smaller 65K/262K targets.
    """
    env = os.environ if environ is None else environ
    raw = str(env.get("VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_CTX", str(TIERED_MIN_CTX))).strip()
    if not raw:
        return TIERED_MIN_CTX
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_CTX must be a non-negative integer, got {raw!r}"
        ) from exc
    if val < 0:
        raise ValueError(
            f"VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_CTX must be >= 0, got {val}"
        )
    return val


def verify_tiered_min_blocks(environ=None) -> int:
    """Minimum ``num_blocks`` that compiles tiered profiles (default ``0`` -> ``2 * chunk_size``).

    Controlled by ``VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_BLOCKS``. Setting ``12`` with
    ``CHUNK_SIZE=4`` applies tiered profiles to ``B=12`` and ``B=16`` while keeping ``B=8``
    as a single untiered NEFF to save HBM.
    """
    env = os.environ if environ is None else environ
    raw = str(env.get("VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_BLOCKS", "0")).strip()
    if not raw:
        return 0
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_BLOCKS must be a non-negative integer, got {raw!r}"
        ) from exc
    if val < 0:
        raise ValueError(
            f"VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_BLOCKS must be >= 0, got {val}"
        )
    return val


def tiered_profiles_for_bucket(
    num_blocks: int,
    ctx_bucket: int,
    *,
    chunk_size: int | None = None,
    min_ctx: int | None = None,
    min_blocks: int | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Return the small static menu of per-chunk global context-width profiles for
    ``(num_blocks, ctx_bucket)`` under ``VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED=1``.

    Applies when ``num_blocks >= max(2 * chunk_size, min_blocks)`` and divisible by ``chunk_size``
    (default ``8``, or ``4`` via ``VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE=4``) and
    ``ctx_bucket >= min_ctx`` (default ``131072``). Every profile has length
    ``num_blocks // chunk_size``, ascending widths in ``{0, 65536, 131072, 262144, ctx_bucket}``
    with ``max(profile) == ctx_bucket`` (so each profile belongs uniquely to ``ctx_bucket``'s
    ``block_table_tensor`` width), and the final entry is always the uniform fallback
    ``(ctx_bucket,) * n_chunks``.
    """
    cs = verify_tiered_chunk_size() if chunk_size is None else int(chunk_size)
    if cs not in (4, 8):
        raise ValueError(f"tiered chunk_size must be 4 or 8, got {cs}")
    mc = verify_tiered_min_ctx() if min_ctx is None else int(min_ctx)
    mb_raw = verify_tiered_min_blocks() if min_blocks is None else int(min_blocks)
    mb = max(2 * cs, mb_raw)
    if num_blocks < mb or num_blocks % cs != 0 or ctx_bucket < mc:
        return ()
    n_chunks = num_blocks // cs
    full = (int(ctx_bucket),) * n_chunks
    if n_chunks == 2:
        raw = [
            (0, ctx_bucket),
            (131072, ctx_bucket) if ctx_bucket > 131072 else (65536, ctx_bucket),
            full,
        ]
    elif n_chunks == 3:
        if ctx_bucket >= 524288:
            raw = [
                (0, 131072, ctx_bucket),
                (131072, 262144, ctx_bucket),
                full,
            ]
        elif ctx_bucket >= 262144:
            raw = [
                (0, 131072, ctx_bucket),
                (131072, 131072, ctx_bucket),
                full,
            ]
        else:
            raw = [(0, 65536, ctx_bucket), full]
    elif n_chunks == 4:
        if ctx_bucket >= 524288:
            raw = [
                (0, 131072, 262144, ctx_bucket),
                (65536, 131072, 262144, ctx_bucket),
                (131072, 262144, ctx_bucket, ctx_bucket),
                full,
            ]
        elif ctx_bucket >= 262144:
            raw = [
                (0, 131072, 262144, ctx_bucket),
                (65536, 131072, 262144, ctx_bucket),
                full,
            ]
        else:
            raw = [(0, 65536, ctx_bucket, ctx_bucket), full]
    else:
        raw = [
            (0,) * (n_chunks - 2) + (min(131072, ctx_bucket), ctx_bucket),
            full,
        ]
    # Deduplicate while preserving order and guaranteeing every entry <= ctx_bucket.
    out: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for prof in raw:
        norm = tuple(min(int(w), int(ctx_bucket)) for w in prof)
        if norm not in seen:
            seen.add(norm)
            out.append(norm)
    return tuple(out)


def select_tier_profile(
    chunk_max_lens: Sequence[int],
    profiles: Sequence[tuple[int, ...]],
) -> tuple[int, ...]:
    """Select the minimum-total-width profile from ``profiles`` whose per-chunk capacities
    cover every chunk's required length ``chunk_max_lens[c] <= profile[c]``."""
    if not profiles:
        return ()
    best: tuple[int, ...] | None = None
    best_sum: int | None = None
    for prof in profiles:
        if len(prof) != len(chunk_max_lens):
            continue
        if all(int(m) <= int(w) for m, w in zip(chunk_max_lens, prof)):
            s = sum(prof)
            if best_sum is None or s < best_sum:
                best_sum = s
                best = prof
    return best if best is not None else profiles[-1]


def coarse_tier_rank(needed_len: int, boundaries: Sequence[int] = TIERED_BOUNDARIES) -> int:
    """Map a required context length (0 for padding) to its coarse tier index for stable sorting."""
    val = max(0, int(needed_len))
    for rank, bound in enumerate(boundaries):
        if val <= bound:
            return rank
    return len(boundaries)


def block_geometry(
    padded_reqs: int,
    graph_rows: int,
    k: int,
    max_s: int = VERIFY_BLOCK_MAX_S,
    share_pad_row: bool = False,
) -> tuple[int, int]:
    """Fixed ``(num_blocks, block_s)`` for grouped-block DCP verify on ``(padded_reqs, graph_rows)``.

    Depends only on ``(padded_reqs, graph_rows, k, share_pad_row)`` so warmup and every runtime step
    on the same row graph keep identical static tensor shapes.

    ``block_s`` rounds up to a power of two in ``{2, 4, 8}`` (capped at ``max_s``) so
    ``q_heads * block_s`` divides ``P_MAX`` (128) cleanly on DCP=8. Every request slot of
    ``1 .. k + 1`` tokens occupies ``1 + num_draft // block_s`` contiguous blocks; when
    ``k < block_s`` (for example ``k <= 7`` with ``block_s = 8`` or ``k <= 3`` with
    ``block_s = 4``), every request fits in one block so ``num_blocks == padded_reqs``.
    """
    if padded_reqs < 1 or graph_rows < padded_reqs:
        raise ValueError(
            f"invalid row graph geometry: padded_reqs={padded_reqs}, graph_rows={graph_rows}"
        )
    raw_s = min(max(int(k) + 1, 2), int(max_s))
    block_s = 2 if raw_s <= 2 else (4 if raw_s <= 4 else min(8, int(max_s)))
    extra_budget = max(0, graph_rows - 1) if share_pad_row else max(0, graph_rows - padded_reqs)
    extra = min(
        padded_reqs * (int(k) // block_s),
        extra_budget // block_s,
    )
    return padded_reqs + extra, block_s


@dataclass
class RowBlockLayout:
    """Grouped-block packing of a ``RowLayout`` into fixed ``[num_blocks, block_s]`` request blocks.

    Every block belongs to a single request slot (``block_req[m]``), so DCP global layers read
    each request's KV cache once per block instead of once per row. Unused lanes inside a block
    have ``block_valid[m, j] == 0.0`` and are masked out in ``gen_dcp_verify_mask``.
    """

    num_blocks: int
    block_s: int
    block_req: np.ndarray    # [num_blocks] int64
    block_src: np.ndarray    # [num_blocks * block_s] int64 into [graph_rows]
    block_valid: np.ndarray  # [num_blocks, block_s] float32 (1.0 live, 0.0 masked)
    block_dst: np.ndarray    # [graph_rows] int64 into [num_blocks * block_s]
    chunk_max_lens: tuple[int, ...] = ()


def build_block_layout(
    layout: RowLayout,
    k: int,
    max_s: int = VERIFY_BLOCK_MAX_S,
    slot_needed_lens: Sequence[int] | None = None,
    tier_boundaries: Sequence[int] = TIERED_BOUNDARIES,
    tiered_chunk_size: int | None = None,
) -> RowBlockLayout:
    """Pack a ``RowLayout`` into fixed-shape ``[num_blocks, block_s]`` request-aligned blocks.

    Supports both stock per-slot padding (``share_pad_row=False``) and shared tail padding
    (``VLLM_NEURON_DSPARK_ROWS_SHARE_PAD=1``): when ``share_pad_row=True``, all padding slots map
    to masked blocks pointing at ``graph_rows - 1`` with ``block_valid == 0.0`` while live requests
    keep their full contiguous rows packed into ``[num_blocks, block_s]``.

    When ``slot_needed_lens`` (length ``padded_reqs``, 0 for padding slots) is provided, blocks are
    stable-sorted ascending by coarse length tier so all-padding blocks land in the leading
    8-block chunks and short requests separate from long requests, populating ``chunk_max_lens``.
    """
    num_blocks, block_s = block_geometry(
        layout.padded_reqs,
        layout.graph_rows,
        k,
        max_s=max_s,
        share_pad_row=layout.share_pad_row,
    )
    block_req = np.full(num_blocks, layout.padded_reqs - 1, dtype=np.int64)
    block_src = np.zeros(num_blocks * block_s, dtype=np.int64)
    block_valid = np.zeros((num_blocks, block_s), dtype=np.float32)
    block_dst = np.zeros(layout.graph_rows, dtype=np.int64)

    m = 0
    pos = 0
    for i in range(layout.padded_reqs):
        cnt = int(layout.num_draft[i]) + 1
        if layout.share_pad_row and pos >= layout.live_rows:
            if m >= num_blocks:
                raise ValueError(
                    f"row layout (padded_reqs={layout.padded_reqs}, graph_rows={layout.graph_rows}, "
                    f"k={k}, share_pad_row=True) exceeded num_blocks={num_blocks}"
                )
            block_req[m] = i
            block_src[m * block_s] = layout.graph_rows - 1
            block_valid[m, 0] = 0.0
            m += 1
            continue
        start = pos
        pos += cnt
        off = 0
        while off < cnt:
            if m >= num_blocks:
                raise ValueError(
                    f"row layout (padded_reqs={layout.padded_reqs}, graph_rows={layout.graph_rows}, "
                    f"k={k}) exceeded num_blocks={num_blocks}"
                )
            take = min(block_s, cnt - off)
            block_req[m] = i
            base = m * block_s
            for j in range(take):
                row_idx = start + off + j
                block_src[base + j] = row_idx
                block_valid[m, j] = 1.0 if row_idx < layout.live_rows else 0.0
                block_dst[row_idx] = base + j
            m += 1
            off += take

    chunk_max_lens: tuple[int, ...] = ()
    if slot_needed_lens is not None:
        if len(slot_needed_lens) != layout.padded_reqs:
            raise ValueError(
                f"slot_needed_lens len {len(slot_needed_lens)} != padded_reqs {layout.padded_reqs}"
            )
        block_lens = [
            int(slot_needed_lens[int(block_req[b])]) if float(block_valid[b].sum()) > 0.0 else 0
            for b in range(num_blocks)
        ]
        order = sorted(
            range(num_blocks),
            key=lambda b: (coarse_tier_rank(block_lens[b], tier_boundaries), b),
        )
        inv_order = [0] * num_blocks
        for new_b, old_b in enumerate(order):
            inv_order[old_b] = new_b
        order_arr = np.asarray(order, dtype=np.int64)
        block_req = block_req[order_arr].copy()
        block_src = block_src.reshape(num_blocks, block_s)[order_arr].reshape(-1).copy()
        block_valid = block_valid[order_arr].copy()
        sorted_lens = [block_lens[b] for b in order]
        # Remap every block_dst entry from old_block * block_s + lane -> new_block * block_s + lane.
        old_blk = block_dst // block_s
        lane = block_dst % block_s
        inv_arr = np.asarray(inv_order, dtype=np.int64)
        block_dst = inv_arr[old_blk] * block_s + lane
        cs = verify_tiered_chunk_size() if tiered_chunk_size is None else int(tiered_chunk_size)
        if cs > 0 and num_blocks % cs == 0:
            chunk_max_lens = tuple(
                max(sorted_lens[c : c + cs])
                for c in range(0, num_blocks, cs)
            )

    total = layout.live_rows if layout.share_pad_row else (int(layout.cu_sampled[-1]) if layout.padded_reqs > 0 else 0)
    if total < layout.graph_rows:
        flat_valid = block_valid.reshape(-1)
        zero_slots = np.flatnonzero(flat_valid == 0.0)
        pad_dst = int(zero_slots[-1]) if zero_slots.size > 0 else 0
        block_dst[total : layout.graph_rows] = pad_dst

    return RowBlockLayout(
        num_blocks=num_blocks,
        block_s=block_s,
        block_req=block_req,
        block_src=block_src,
        block_valid=block_valid,
        block_dst=block_dst,
        chunk_max_lens=chunk_max_lens,
    )
