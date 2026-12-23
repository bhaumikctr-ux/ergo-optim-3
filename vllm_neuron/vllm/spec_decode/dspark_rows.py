# SPDX-License-Identifier: Apache-2.0
"""DSpark verify steps on a fixed row budget (``VLLM_NEURON_DSPARK_ROWS``).

Without the switch a verify step has ``bucket x (K + 1)`` rows: every request drafts the server's K. With it the
verify graph has a fixed number of rows (one graph per entry of the list, for example ``32,64,128``), and the
scheduler shares those rows among the running requests each step:

* the rows of a step are the live requests' rows, one row for each padding request of the request bucket, and
  padding after them; the graph takes the smallest listed row count that holds them;
* every request gets the same number of drafts while they fit; when they do not, the requests whose last block
  was fully accepted come first, and a request left without drafts decodes plain in the same step;
* when no request would get a draft (more requests than rows), the step is the plain decode step.

With ``VLLM_NEURON_ERGO_VERIFY_ATTN=block_rows`` (default ``rows``), live requests are aligned to a static
block width ``S = block_verify_width(padded_reqs, graph_rows)`` (2, 4, or 8) so every ``S``-row slice belongs
to a single request and runs through grouped block-verify attention (``s_active = S``) on the DCP global layers,
eliminating ``S``-fold redundant KV HBM reads while compiling zero extra NEFFs.

This module holds the pure parts: parsing, the sharing rule, the list of graphs a server can reach, and the
index arrays of one step. The scheduler (``vllm_neuron/vllm/core/scheduler.py``) cuts each request's drafts with
:func:`plan_step`; the runner builds the step with :func:`build_layout`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

# The decode MoE path serves up to this many rows of one step (32-token chunks of the busy-expert kernel); more
# rows leave it for the prefill kernel.
MAX_ROWS = 128

ENV = "VLLM_NEURON_DSPARK_ROWS"
BLOCK_VERIFY_MAX_S = 8
_TRUTHY = ("1", "true", "yes", "on")


def is_block_rows_enabled(environ=None) -> bool:
    """Whether ``VLLM_NEURON_ERGO_VERIFY_ATTN=block_rows`` is enabled (default off = ``rows``)."""
    env = os.environ if environ is None else environ
    return str(env.get("VLLM_NEURON_ERGO_VERIFY_ATTN", "rows")).strip() == "block_rows"


def is_share_pad_enabled(environ=None) -> bool:
    """Whether ``VLLM_NEURON_DSPARK_ROWS_SHARE_PAD=1`` is enabled (default off)."""
    env = os.environ if environ is None else environ
    return str(env.get("VLLM_NEURON_DSPARK_ROWS_SHARE_PAD", "0")).strip().lower() in _TRUTHY


def is_confidence_adaptive_enabled(environ=None) -> bool:
    """Whether ``VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE=1`` is enabled (default off)."""
    env = os.environ if environ is None else environ
    return str(env.get("VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE", "0")).strip().lower() in _TRUTHY


def confidence_min_prob(environ=None) -> float:
    """Minimum cumulative survival probability kept by confidence-adaptive verify (default 0.15)."""
    env = os.environ if environ is None else environ
    raw = str(env.get("VLLM_NEURON_DSPARK_CONF_MIN_PROB", "0.15")).strip()
    try:
        val = float(raw) if raw else 0.15
    except ValueError:
        val = 0.15
    return min(0.99, max(0.0, val))


def block_verify_width(padded_reqs: int, graph_rows: int) -> int:
    """Static block width ``S`` (in ``{8, 4, 2}``) for a ``(padded_reqs, graph_rows)`` verify graph, or ``1``.

    Chooses the largest ``S <= 8`` dividing ``graph_rows`` such that ``graph_rows // S >= padded_reqs``,
    so every live request is guaranteed at least one ``S``-token block while compiling zero extra NEFFs.

    Example:
        >>> [block_verify_width(b, g) for b, g in ((8, 64), (8, 32), (16, 64), (24, 128), (24, 64), (4, 32))]
        [8, 4, 4, 4, 2, 8]
    """
    if padded_reqs <= 0 or graph_rows <= 0:
        return 1
    for s in (8, 4, 2):
        if graph_rows % s == 0 and (graph_rows // s) >= padded_reqs:
            return s
    return 1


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
    block_width: int = 1

    @property
    def live_rows(self) -> int:
        return len(self.drafts) + sum(self.drafts)


def _plan_step_block_aligned(
    caps: list[int],
    padded: int,
    graphs: Sequence[int],
    order: list[int],
    share_pad_row: bool = False,
) -> RowPlan | None:
    """Plan a verify step whose requests are aligned to ``S = block_verify_width(padded, graph)`` blocks."""
    n = len(caps)
    pad_slots = padded - n
    # Pick the smallest graph where every wanted draft fits in block-aligned spans.
    for g in graphs:
        s = block_verify_width(padded, g)
        b_blocks = g // s
        pad_blocks = (1 if pad_slots > 0 else 0) if share_pad_row else (
            (pad_slots + s - 1) // s if pad_slots > 0 else 0
        )
        need_blocks = sum((c + 1 + s - 1) // s for c in caps)
        if need_blocks + pad_blocks <= b_blocks:
            return RowPlan(g, padded, tuple(caps), block_width=s)

    # Otherwise share the blocks of the largest graph.
    g = graphs[-1]
    s = block_verify_width(padded, g)
    if s <= 1:
        return None
    b_blocks = g // s
    pad_blocks = (1 if pad_slots > 0 else 0) if share_pad_row else (
        (pad_slots + s - 1) // s if pad_slots > 0 else 0
    )
    avail_blocks = b_blocks - pad_blocks
    if avail_blocks < n:
        return None
    blocks = [1] * n
    extra = avail_blocks - n
    while extra > 0:
        progressed = False
        for i in order:
            if extra <= 0:
                break
            if caps[i] > blocks[i] * s - 1:
                blocks[i] += 1
                extra -= 1
                progressed = True
        if not progressed:
            break
    drafts = tuple(min(caps[i], blocks[i] * s - 1) for i in range(n))
    if sum(drafts) == 0:
        return None
    return RowPlan(g, padded, drafts, block_width=s)


def plan_step(
    avail: Sequence[int],
    k: int,
    graphs: Sequence[int],
    buckets: Sequence[int],
    rank: Sequence[int] | None = None,
    block_aligned: bool = False,
    share_pad_row: bool = False,
) -> RowPlan | None:
    """Plan a verify step: how many drafts each request takes, and which graph runs it. None = plain decode step.

    ``avail[i]`` is the drafts request i has (0 for a request that has none yet), ``k`` the most one request may
    use, ``graphs`` the listed row counts, ``buckets`` the request buckets, ``rank`` the request indices best first
    (default: in order; the best are the requests whose last block was fully accepted).

    The rows of the step are one per live request plus its drafts, one per padding request of the bucket (or one
    shared padding row when ``share_pad_row=True``), and padding up to the graph. The graph is the smallest listed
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
    pad_rows = (1 if n < padded else 0) if share_pad_row else (padded - n)
    caps = [min(k, max(0, int(a))) for a in avail]
    if sum(caps) == 0:
        return None
    order = list(rank) if rank is not None else list(range(n))
    if block_aligned:
        plan = _plan_step_block_aligned(caps, padded, graphs, order, share_pad_row=share_pad_row)
        if plan is not None:
            return plan
    want = n + sum(caps) + pad_rows
    graph = graph_rows_for(want, graphs)
    if graph is not None:
        return RowPlan(graph, padded, tuple(caps))
    graph = graphs[-1]
    free = graph - pad_rows - n
    if free < 1:
        return None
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
            # Prefer higher gain; break ties by smaller current draft count (fairness), then lower index.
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
    block_aligned: bool = False,
    share_pad_row: bool = False,
) -> RowPlan | None:
    """CoRe-Draft confidence-adaptive verify planner over ``VLLM_NEURON_DSPARK_ROWS``.

    Uses per-token cumulative survival probabilities ``S_{i,j}`` from DSpark's confidence head
    (weighted by P90-ITL priority ``itl_weights``) to:
      1. Prune low-probability tail drafts with ``S_{i,j} < min_prob``;
      2. Allocate verify rows (or ``S``-token blocks when ``block_aligned=True``) to maximize
         expected weighted accepted tokens for each candidate row graph ``g``;
      3. Select the graph ``g`` maximizing expected weighted tokens per unit step latency
         ``R(g) / C(g)`` (downshifting e.g. 128->64 or 64->32 when extra tail rows are low-yield).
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

    if sum(eff_caps) == 0:
        return None

    pad_slots = padded - n
    pad_rows = (1 if pad_slots > 0 else 0) if share_pad_row else pad_slots
    best_plan: RowPlan | None = None
    best_rate = -1.0
    prev_cost = 0.0

    for g in graphs:
        raw_cost = (
            float(graph_costs[g])
            if (graph_costs is not None and g in graph_costs and float(graph_costs[g]) > 0.0)
            else 1.0 + 0.005 * float(g)
        )
        # Keep candidate graph costs strictly non-decreasing so noisy timing EMAs never prefer a
        # larger graph for identical draft counts.
        cost = max(raw_cost, prev_cost * 1.01) if prev_cost > 0.0 else raw_cost
        prev_cost = cost

        drafts: list[int] | None = None
        bw = 1
        if block_aligned:
            s = block_verify_width(padded, g)
            if s > 1:
                b_blocks = g // s
                pad_blocks = (
                    (1 if pad_slots > 0 else 0)
                    if share_pad_row
                    else ((pad_slots + s - 1) // s if pad_slots > 0 else 0)
                )
                avail_blocks = b_blocks - pad_blocks
                if avail_blocks >= n:
                    blocks = [1] * n
                    extra = avail_blocks - n
                    for _ in range(extra):
                        best_i = -1
                        best_key = (0.0, 0, 0)
                        for i in range(n):
                            cur_d = blocks[i] * s - 1
                            if cur_d >= eff_caps[i]:
                                continue
                            nxt_d = min(eff_caps[i], (blocks[i] + 1) * s - 1)
                            gain = weights[i] * sum(survivals[i][cur_d:nxt_d])
                            key = (gain, -blocks[i], -i)
                            if key > best_key:
                                best_key = key
                                best_i = i
                        if best_i < 0:
                            break
                        blocks[best_i] += 1
                    drafts = [min(eff_caps[i], blocks[i] * s - 1) for i in range(n)]
                    bw = s

        if drafts is None:
            free = g - pad_rows - n
            if free < 1:
                continue
            drafts = allocate_confidence_rows(eff_caps, survivals, free, weights)
            bw = 1

        if sum(drafts) == 0:
            continue

        reward = sum(
            weights[i] * (1.0 + sum(survivals[i][: drafts[i]]))
            for i in range(n)
        )
        rate = reward / cost
        if rate > best_rate:
            best_rate = rate
            best_plan = RowPlan(g, padded, tuple(drafts), block_width=bw)

        if all(drafts[i] >= eff_caps[i] for i in range(n)):
            # Every surviving draft already fits in g; larger graphs add cost without more reward.
            break

    return best_plan


def reachable_graphs(
    k: int,
    graphs: Sequence[int],
    buckets: Sequence[int],
    max_num_seqs: int,
    share_pad_row: bool = False,
) -> list[tuple[int, int]]:
    """Every ``(request bucket, graph rows)`` pair a verify step can take: what the warm-up compiles.

    A step with ``n`` live requests has between ``n + 1`` (one draft) and ``min(n * (K + 1), budget)`` rows, plus
    the padding requests' rows (or 1 shared row when ``share_pad_row=True``); the graphs it can take are the
    listed row counts from the smallest that holds the first to the smallest that holds the last.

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
        lo = n + 1 + pad_rows
        hi = min(n * (k + 1) + pad_rows, top)
        if lo > hi:
            continue
        first, last = graph_rows_for(lo, graphs), graph_rows_for(hi, graphs)
        if first is None or last is None:
            continue
        out.update((padded, g) for g in graphs if first <= g <= last)
    return sorted(out)


@dataclass
class RowLayout:
    """The index arrays of one verify step on a row graph (numpy, request-major, all of fixed shape per graph).

    ``row_req`` [graph_rows]: the request slot of each row (padding rows name the last slot).
    ``num_draft`` [padded_reqs]: drafts of each slot (0 for padding slots).
    ``cu_draft`` / ``cu_sampled`` [padded_reqs]: running totals of drafts and of ``drafts + 1``.
    ``bonus`` [padded_reqs]: the row of each slot's last sampled token.
    ``target`` [graph_rows - padded_reqs] (or ``[graph_rows - 1]`` when ``share_pad_row=True``): the row of
        each draft's target token (padding entries name row 0).
    ``live_rows``: rows of the live requests; the rest are the padding slots' rows and padding.
    ``block_width``: block alignment width (1 = compact rows; 2/4/8 = block-aligned for ``block_rows`` verify).
    ``live_row_indices``: flat row positions of the ``live_rows`` live tokens.
    ``gap_prev_row`` / ``gap_pos_offset``: for any non-live gap row inside a partial ``block_width`` block, the
        index of its request's last live row and the positive position offset from it (so positions stay monotonic).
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
    block_width: int = 1
    live_row_indices: np.ndarray | None = None
    gap_prev_row: np.ndarray | None = None
    gap_pos_offset: np.ndarray | None = None
    share_pad_row: bool = False

    @property
    def is_contiguous(self) -> bool:
        if self.live_row_indices is None or self.live_rows == 0:
            return True
        return int(self.live_row_indices[-1]) == self.live_rows - 1

    def draft_source_indices(self, k: int) -> np.ndarray:
        """Flat gather indices ``[graph_rows]`` int64 into a ``[padded_reqs, 1 + k]`` draft tensor.

        Row ``j`` (``0 <= j <= num_draft[i]``) of request slot ``i`` reads ``i * (1 + k) + j``
        (column 0 = anchor/bonus token, columns 1.. = drafts). Gap and trailing padding rows read 0.
        """
        stride = 1 + int(k)
        src = np.zeros(self.graph_rows, dtype=np.int64)
        if self.block_width <= 1 or self.is_contiguous:
            pos = 0
            limit = self.live_rows if self.share_pad_row else self.graph_rows
            for i in range(self.padded_reqs):
                cnt = int(self.num_draft[i]) + 1
                if pos + cnt > limit:
                    break
                src[pos : pos + cnt] = i * stride + np.arange(cnt, dtype=np.int64)
                pos += cnt
            return src
        assert self.live_row_indices is not None
        live_src = []
        offset = 0
        for i in range(self.padded_reqs):
            cnt = int(self.num_draft[i]) + 1
            if offset + cnt <= self.live_rows:
                live_src.append(i * stride + np.arange(cnt, dtype=np.int64))
                offset += cnt
            else:
                break
        if live_src:
            src[self.live_row_indices] = np.concatenate(live_src)
        return src


def build_layout(
    drafts: Sequence[int],
    padded_reqs: int,
    graph_rows: int,
    block_width: int = 1,
    share_pad_row: bool = False,
) -> RowLayout:
    """Index arrays of a step whose live requests hold ``drafts[i]`` drafts each, on a graph of ``graph_rows``.

    Rows run request after request (a request's rows are its anchor and its drafts), then one row for each padding
    slot (or one shared tail row ``graph_rows - 1`` when ``share_pad_row=True``), then padding rows. When
    ``block_width > 1``, each live request is aligned to a multiple of ``block_width`` rows so every
    ``block_width``-row slice belongs to a single request slot.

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
    bw = int(block_width)
    target_len = max(graph_rows - 1, 0) if share_pad_row else max(graph_rows - padded_reqs, 0)

    if bw <= 1:
        if share_pad_row:
            pad_rows = 1 if n < padded_reqs else 0
            total = live + pad_rows
            if total > graph_rows:
                raise ValueError(f"a step of {total} rows does not fit the {graph_rows}-row graph")
            row_req = np.full(graph_rows, padded_reqs - 1, dtype=np.int32)
            row_req[:live] = np.repeat(np.arange(n, dtype=np.int32), counts[:n])
            bonus = np.full(padded_reqs, graph_rows - 1, dtype=np.int64)
            bonus[:n] = cu_sampled[:n] - 1
        else:
            total = int(counts.sum())
            if total > graph_rows:
                raise ValueError(f"a step of {total} rows does not fit the {graph_rows}-row graph")
            row_req = np.full(graph_rows, padded_reqs - 1, dtype=np.int32)
            row_req[:total] = np.repeat(np.arange(padded_reqs, dtype=np.int32), counts)
            bonus = cu_sampled - 1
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

    if graph_rows % bw != 0:
        raise ValueError(f"block_width={bw} does not divide graph_rows={graph_rows}")
    row_req = np.full(graph_rows, padded_reqs - 1, dtype=np.int32)
    bonus = np.zeros(padded_reqs, dtype=np.int64)
    target = np.zeros(target_len, dtype=np.int64)
    live_indices = np.empty(live, dtype=np.int64)
    gap_prev = np.full(graph_rows, -1, dtype=np.int64)
    gap_off = np.zeros(graph_rows, dtype=np.int64)

    pos = 0
    live_cursor = 0
    t = 0
    for i in range(n):
        d = int(num_draft[i])
        cnt = d + 1
        span = ((cnt + bw - 1) // bw) * bw
        if pos + span > graph_rows:
            raise ValueError(
                f"block-aligned step (block_width={bw}) exceeds graph_rows={graph_rows} at req {i}"
            )
        row_req[pos : pos + span] = i
        live_indices[live_cursor : live_cursor + cnt] = np.arange(pos, pos + cnt, dtype=np.int64)
        live_cursor += cnt
        bonus[i] = pos + cnt - 1
        if d > 0:
            target[t : t + d] = np.arange(pos, pos + d, dtype=np.int64)
            t += d
        for g_row in range(pos + cnt, pos + span):
            gap_prev[g_row] = pos + cnt - 1
            gap_off[g_row] = g_row - (pos + cnt - 1)
        pos += span

    pad_slots = padded_reqs - n
    if share_pad_row:
        need_pad_rows = bw if pad_slots > 0 else 0
        if pos + need_pad_rows > graph_rows:
            raise ValueError(
                f"block-aligned step needs {pos + need_pad_rows} rows (with shared pad block) > graph_rows={graph_rows}"
            )
        for p in range(n, padded_reqs):
            bonus[p] = graph_rows - 1
    else:
        if pos + pad_slots > graph_rows:
            raise ValueError(
                f"block-aligned step needs {pos + pad_slots} rows (with {pad_slots} pad slots) > graph_rows={graph_rows}"
            )
        for p in range(n, padded_reqs):
            bonus[p] = pos + (p - n)
    return RowLayout(
        graph_rows=graph_rows,
        padded_reqs=padded_reqs,
        row_req=row_req,
        num_draft=num_draft,
        cu_draft=cu_draft,
        cu_sampled=cu_sampled,
        bonus=bonus,
        target=target,
        live_rows=live,
        block_width=bw,
        live_row_indices=live_indices,
        gap_prev_row=gap_prev,
        gap_pos_offset=gap_off,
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
