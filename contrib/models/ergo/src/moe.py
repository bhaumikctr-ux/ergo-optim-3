# SPDX-License-Identifier: Apache-2.0
"""Ergo mixture of experts: sigmoid router, 256 non-gated ReLU^2 experts each
followed by its own RMSNorm, and a shared expert with its own RMSNorm.

Layout (TP world of W cores):

* Router weights on every core; each core routes all tokens (fp32 maths).
* Routed experts: expert parallel, ``E / W`` whole experts per core, so the
  per-expert RMSNorm (applied to each expert's output before the weighted sum)
  needs nothing from other cores. Weights are FP8 (e5m2 by default, e4m3 on request) plus one fp32 scale
  per output row: the exact image of the MXFP4 checkpoint (``mxfp4.py``).
* Shared expert: TP over its intermediate dim; returns a partial sum.

``forward`` returns two partial sums, ``(routed, shared)``: the caller reduces
both over the cores in one collective, then applies ``shared_norm`` to the
shared part (its RMSNorm needs the full sum) and adds the two.
"""

import logging
import math
import os

import torch
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from . import mx4
from .config import ErgoConfig

# Routed experts run on two NKI kernels: the block-sparse prefill kernel
# (kernels/moe_cte.py, or kernels/moe_cte_mx.py when VLLM_NEURON_ERGO_EXPERTS_MXFP4=1)
# for more than 128 tokens, and the busy-expert decode kernel (kernels/moe_tkg.py, or
# kernels/moe_tkg_mx.py) for up to 32 (a kernel limit). 33 to 128 tokens
# (speculative verify steps: num_seqs x (K + 1), e.g. 8 x 8 and 16 x 8) run the
# decode kernel on 32-token chunks. With VLLM_NEURON_ERGO_MOE_ROWS_KERNEL=1
# (kernels/moe_tkg_rows.py, each busy expert read once) or VLLM_NEURON_ERGO_MOE_COMPACT=1
# (kernels/moe_compact.py + kernels/moe_tkg_compact.py, each expert on its routed rows
# only; wins over the rows switch) 33 to 256 tokens take that kernel instead; both
# switches are off by default. With VLLM_NEURON_ERGO_MOE_REFERENCE=1 (to
# check the kernels' accuracy) every size uses the dense-masked torch path:
# every local expert on every token.
_REFERENCE = os.environ.get("VLLM_NEURON_ERGO_MOE_REFERENCE", "0") == "1"
_EXPERTS_MXFP4 = os.environ.get("VLLM_NEURON_ERGO_EXPERTS_MXFP4", "0") == "1"
# VLLM_NEURON_ERGO_MXFP4_POST_SCALE=1: opt-in 1D block-diagonal Post-Matmul Block
# Scaling decode kernels (kernels/moe_tkg_mx_opt.py) when VLLM_NEURON_ERGO_EXPERTS_MXFP4=1.
_MXFP4_POST_SCALE = os.environ.get("VLLM_NEURON_ERGO_MXFP4_POST_SCALE", "0") == "1"
# VLLM_NEURON_ERGO_MXFP4_CTE_OPT=1: opt-in adaptive weight-stationary multi-block
# (B=128/256/512) MXFP4 prefill kernel with in-kernel compaction (kernels/moe_cte_mx_opt.py)
# when VLLM_NEURON_ERGO_EXPERTS_MXFP4=1.
_MXFP4_CTE_OPT = os.environ.get("VLLM_NEURON_ERGO_MXFP4_CTE_OPT", "0") == "1"


def _parse_mxfp4_verify_chunk_t(raw: str) -> int:
    """Parse ``VLLM_NEURON_ERGO_MXFP4_VERIFY_CHUNK_T``: ``0`` (off, 32-token chunks) or ``1|2|4|8`` (single-pass)."""
    val = raw.strip()
    if val in ("", "0"):
        return 0
    if val in ("1", "2", "4", "8"):
        return int(val)
    raise ValueError(
        f"VLLM_NEURON_ERGO_MXFP4_VERIFY_CHUNK_T must be 0 (off) or one of 1, 2, 4, 8; got {raw!r}"
    )


# VLLM_NEURON_ERGO_MXFP4_VERIFY_CHUNK_T in {1, 2, 4, 8}: run 33..128 verify rows in a single
# ergo_moe_tkg_mx_pm_fused_kernel pass (instead of 32-token chunks) when MXFP4_POST_SCALE=1.
_MXFP4_VERIFY_CHUNK_T = _parse_mxfp4_verify_chunk_t(
    os.environ.get("VLLM_NEURON_ERGO_MXFP4_VERIFY_CHUNK_T", "0")
)
# VLLM_NEURON_ERGO_MXFP4_MID_T=1: opt-in weight-stationary adaptive mid-T MXFP4
# kernel (kernels/moe_tkg_mx_mid_t.py) for T = 16..256 decode & speculative verify
# when VLLM_NEURON_ERGO_EXPERTS_MXFP4=1 (reads each busy expert's weights once).
_MXFP4_MID_T = os.environ.get("VLLM_NEURON_ERGO_MXFP4_MID_T", "0") == "1"
_MXFP4_MID_T_MIN = 16
_MX_SHARDS = 2  # physical NeuronCores per logical core (LNC=2)
# Single-pass decode kernel for 33..256 rows (kernels/moe_tkg_rows.py); off until a device run shows it faster.
_ROWS_KERNEL = os.environ.get("VLLM_NEURON_ERGO_MOE_ROWS_KERNEL", "0") == "1"
# Row-compaction path for 33..256 rows (kernels/moe_compact.py + kernels/moe_tkg_compact.py): each local expert runs on
# its own routed rows only. Off until a device run shows it faster; wins over the rows-kernel switch when both are on.
_COMPACT = os.environ.get("VLLM_NEURON_ERGO_MOE_COMPACT", "0") == "1"
# VLLM_NEURON_ERGO_PREFILL_FP32_ACC=1: opt-in fp32 expert accumulation in the prefill kernel (SA-3).
_PREFILL_FP32_ACC = os.environ.get("VLLM_NEURON_ERGO_PREFILL_FP32_ACC", "0") == "1"
_TKG_MAX_T = 32
_ROWS_MAX_T = 256
_PREFILL_MIN_T = 129
_PREFILL_BLOCK = 256
_PREFILL_BLOCK_MODES = ("256", "128", "auto")
_PREFILL_BLOCK_DEFAULT = "256"
_PREFILL_B128_AUTO_MAX_T = 4096
_TKG_DGE_MODES = ("auto", "hw", "hw2")
_TKG_DGE_DEFAULT = "auto"
_TKG_NBUF_DEFAULT = 6
_DENSE4_MAX_T = 128
from .mxfp4 import expert_fp8_format, fp8_dtype, max_shift, mxfp4_to_fp8_rows


def dense4_min_t() -> int:
    """Explicit minimum token count ``VLLM_NEURON_ERGO_DENSE4_MIN_T`` for the K3 static
    dense-4 mid-T MoE kernel (``0`` = disabled by default; ``1..128`` enables K3 for
    ``min_t <= T <= 128``)."""
    raw = os.environ.get("VLLM_NEURON_ERGO_DENSE4_MIN_T", "").strip()
    if not raw:
        return 0
    try:
        val = int(raw)
    except ValueError:
        raise ValueError(
            f"VLLM_NEURON_ERGO_DENSE4_MIN_T must be an integer in 0..{_DENSE4_MAX_T}, got {raw!r}"
        ) from None
    if val < 0 or val > _DENSE4_MAX_T:
        raise ValueError(
            f"VLLM_NEURON_ERGO_DENSE4_MIN_T must be in 0..{_DENSE4_MAX_T}, got {val}"
        )
    return val


def dense4_auto_crossover() -> bool:
    """``VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER=1``: analytically choose the decode ``T``
    crossover where ``E[max_r busy_experts(r)] >= E_local - 0.5`` (off by default)."""
    return os.environ.get("VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER", "0").strip() == "1"


def fused_shared_expert() -> bool:
    """``VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT=1``: run the K1c fused LNC=2 shared-expert
    NKI kernel (``kernels/shared_expert.py``) for ``1 <= T <= 128`` (off by default)."""
    return os.environ.get("VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT", "0").strip() == "1"


def fp8_cte_opt() -> bool:
    """``VLLM_NEURON_ERGO_FP8_CTE_OPT=1``: run the adaptive weight-stationary multi-block
    (``B=128/256/512``) + in-kernel compaction FP8 prefill MoE kernel
    (``kernels/moe_cte_fp8_opt.py``) with SA-3 FP32 accumulation (off by default)."""
    return os.environ.get("VLLM_NEURON_ERGO_FP8_CTE_OPT", "0").strip() == "1"


def mxfp4_cte_dge() -> str:
    """DMA descriptor mode for ``ergo_moe_cte_mx_opt_kernel`` (``VLLM_NEURON_ERGO_MXFP4_CTE_DGE``):
    ``auto`` (default), ``hw``, or ``hw2`` (dual-queue Sync + Scalar hardware DGE)."""
    raw = os.environ.get("VLLM_NEURON_ERGO_MXFP4_CTE_DGE", "").strip().lower()
    if not raw:
        return _TKG_DGE_DEFAULT
    if raw not in _TKG_DGE_MODES:
        raise ValueError(
            f"VLLM_NEURON_ERGO_MXFP4_CTE_DGE must be one of {_TKG_DGE_MODES}, got {raw!r}"
        )
    return raw


def compute_expected_max_busy_experts(
    T: int, num_experts: int = 256, top_k: int = 8, num_ranks: int = 64
) -> float:
    """Analytical expected straggler ``E[max_{r in 0..R-1} busy_experts(r)]`` under
    uniform top-k routing across ``num_ranks`` EP ranks."""
    el = num_experts // max(1, num_ranks)
    if T <= 0 or el <= 0 or num_experts <= 0:
        return 0.0
    p_busy = 1.0 - (1.0 - min(top_k, num_experts) / float(num_experts)) ** T
    pmf = [
        math.comb(el, k) * (p_busy**k) * ((1.0 - p_busy) ** (el - k))
        for k in range(el + 1)
    ]
    cdf = []
    acc = 0.0
    for p in pmf:
        acc += p
        cdf.append(min(1.0, acc))
    return sum(1.0 - (cdf[k - 1] ** max(1, num_ranks)) for k in range(1, el + 1))


def resolve_dense4_min_t(num_experts: int, top_k: int, world_size: int) -> int:
    """Resolve active K3 dense-4 minimum ``T`` (``0`` when disabled)."""
    explicit = dense4_min_t()
    if explicit > 0:
        return explicit
    if not dense4_auto_crossover():
        return 0
    num_ranks = max(1, world_size)
    el = num_experts // num_ranks
    for t in range(1, _TKG_MAX_T + 1):
        if compute_expected_max_busy_experts(t, num_experts, top_k, num_ranks) >= el - 0.5:
            return t
    return _TKG_MAX_T + 1

logger = logging.getLogger(__name__)


def prefill_moe_block_mode() -> str:
    """Prefill FP8 MoE CTE block size mode (``VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK``):
    ``256`` (default), ``128``, or ``auto`` (128 for ``T <= 4096``, else 256)."""
    raw = os.environ.get("VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK", "").strip().lower()
    if not raw:
        return _PREFILL_BLOCK_DEFAULT
    if raw not in _PREFILL_BLOCK_MODES:
        raise ValueError(
            f"VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK must be one of {_PREFILL_BLOCK_MODES}, got {raw!r}"
        )
    return raw


def prefill_moe_block_size(num_tokens: int) -> int:
    """Resolve the FP8 prefill MoE CTE block size for ``num_tokens`` tokens."""
    mode = prefill_moe_block_mode()
    if mode == "128":
        return 128
    if mode == "256":
        return 256
    return 128 if num_tokens <= _PREFILL_B128_AUTO_MAX_T else 256


def tkg_dge_mode() -> str:
    """Decode MoE weight DMA descriptor mode (``VLLM_NEURON_ERGO_TKG_DGE``): ``auto`` (default), ``hw``, or ``hw2``.

    ``hw2`` alternates hardware DGE across Sync and Scalar queues instead of GpSimd software DGE.
    Read at trace time so compile-cache fingerprints and unit tests stay consistent.
    """
    raw = os.environ.get("VLLM_NEURON_ERGO_TKG_DGE", "").strip().lower()
    if not raw:
        return _TKG_DGE_DEFAULT
    if raw not in _TKG_DGE_MODES:
        raise ValueError(f"VLLM_NEURON_ERGO_TKG_DGE must be one of {_TKG_DGE_MODES}, got {raw!r}")
    return raw


def tkg_nbuf() -> int:
    """Decode MoE weight multi-buffer count (``VLLM_NEURON_ERGO_TKG_NBUF``, default ``6``).

    On Trn2 at full Ergo dimensions (H=8192, I=4096, LNC=2), ``nbuf=6`` is the SBUF-safe default;
    ``nbuf=8`` exceeds per-partition SBUF capacity.
    """
    raw = os.environ.get("VLLM_NEURON_ERGO_TKG_NBUF", "").strip()
    if not raw:
        return _TKG_NBUF_DEFAULT
    try:
        val = int(raw)
    except ValueError:
        raise ValueError(f"VLLM_NEURON_ERGO_TKG_NBUF must be a positive integer, got {raw!r}") from None
    if val < 1:
        raise ValueError(f"VLLM_NEURON_ERGO_TKG_NBUF must be >= 1, got {val}")
    return val


def moe_path(num_tokens: int, reference: bool = False) -> str:
    """Which routed-expert path ``num_tokens`` tokens take."""
    if reference:
        return "reference"
    if _TKG_MAX_T < num_tokens <= _ROWS_MAX_T:
        if _COMPACT:  # wins over the rows switch
            return "compacted"
        if _ROWS_KERNEL:
            return "tkg_rows"
    if num_tokens >= _PREFILL_MIN_T:
        return "blocksparse"
    return "tkg" if num_tokens <= _TKG_MAX_T else "tkg_chunks"


def relu2(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x).square()


def route(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ergo's router. Returns ``(topk_weights fp32 [T, k], topk_ids [T, k])``.

    Same maths as the reference: fp32 logits from bf16 operands, sigmoid,
    the bias only picks the experts, renormalise, scale, round to bf16.
    """
    logits = x.float() @ router_weight.float()
    scores = torch.sigmoid(logits)
    ids = torch.topk(scores + router_bias, top_k, dim=-1).indices
    w = torch.gather(scores, 1, ids)
    w = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * scale
    return w.to(x.dtype).float(), ids


def dense_routing(weights: torch.Tensor, ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """``[T, E]`` fp32 with each token's routing weight on its chosen experts, 0 elsewhere."""
    dense = torch.zeros(ids.shape[0], num_experts, dtype=torch.float32, device=ids.device)
    return dense.scatter(1, ids, weights)


def local_dense_routing(
    weights: torch.Tensor,
    ids: torch.Tensor,
    num_local: int,
    tp_group,
) -> torch.Tensor:
    """``[T, El]`` fp32 local-expert routing weights without scattering into ``[T, E]``.

    Bit-exact with ``shard_select(dense_routing(weights, ids, E), 1, tp_group)`` for distinct top-k
    expert ids per token, and SPMD-safe via ``tp_group.rank_in_group_tensor``.
    """
    rank = getattr(tp_group, "rank_in_group_tensor", None)
    if rank is None:
        start = torch.tensor(tp_group.rank_in_group * num_local, dtype=ids.dtype, device=ids.device)
    else:
        # Keep rank_in_group_tensor 1-D (1,) to prevent torch.compile from constant-folding
        # a 0-D scalar per rank under chunked prefill (SPMD invariant).
        start = rank.to(device=ids.device, dtype=ids.dtype) * num_local
    local_ids = start + torch.arange(num_local, dtype=ids.dtype, device=ids.device)
    match = ids.unsqueeze(-1) == local_ids  # [T, k, El]
    return (weights.unsqueeze(-1) * match.to(weights.dtype)).sum(dim=1)


def expert_ffn(
    x: torch.Tensor,
    up_w: torch.Tensor,
    up_s: torch.Tensor,
    down_w: torch.Tensor,
    down_s: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """One expert on all tokens: ``rmsnorm(relu2(x Wu) Wd) * g``, fp32 ``[T, H]``.

    ``up_w [H, I]`` / ``down_w [I, H]`` are FP8 (e5m2 or e4m3, as the tensor holds) with per-output-column scales
    (powers of two, so scaling the bf16 product is exact).
    """
    h = (x @ up_w.to(x.dtype)) * up_s.to(x.dtype)
    h = relu2(h)
    y = (h @ down_w.to(x.dtype)).float() * down_s
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
    return y * norm_w


# ---------------------------------------------------------------------------
# Weight loaders (rank is a Python int at load time)
# ---------------------------------------------------------------------------


def _ep_rows(slice_obj, rank: int, n: int, perm: list[int] | None = None) -> torch.Tensor:
    base = rank * n
    if perm is None:
        return slice_obj[base : base + n]
    # Slice one expert at a time so both PySafeSlice (safetensors) and torch.Tensor work identically.
    return torch.stack([slice_obj[e : e + 1].squeeze(0) for e in perm[base : base + n]], dim=0)


def _expert_fp8_loader(
    n_local: int, stats: dict, fmt: str, perm: list[int] | None = None
) -> SafetensorsWeightLoader:
    """[blocks, scales] -> FP8 ``[n_local, in, out]`` (transposed for ``x @ W``)."""

    def transform(slices, rank):
        blocks = _ep_rows(slices[0], rank, n_local, perm)
        scales = _ep_rows(slices[1], rank, n_local, perm)
        out = []
        for e in range(n_local):  # one expert at a time keeps host memory small
            w, _, n_clamped = mxfp4_to_fp8_rows(blocks[e], scales[e], fmt)
            stats["clamped"] = stats.get("clamped", 0) + n_clamped
            out.append(w.t().contiguous())
        return torch.stack(out)

    return SafetensorsWeightLoader(transform=transform)


def _expert_scale_loader(
    n_local: int, fmt: str, perm: list[int] | None = None
) -> SafetensorsWeightLoader:
    """scales -> fp32 ``[n_local, out]`` row scale ``2 ** (max(s) - max_shift - 127)``."""

    def transform(slices, rank):
        s = _ep_rows(slices[0], rank, n_local, perm).to(torch.int32)
        S = s.amax(dim=-1) - max_shift(fmt)
        return torch.exp2((S - 127).to(torch.float32))

    return SafetensorsWeightLoader(transform=transform)


def _expert_mx4_codes_loader(
    n_local: int, n_shards: int, perm: list[int] | None = None
) -> SafetensorsWeightLoader:
    """[blocks] -> uint8 packed MXFP4 codes (``mx4.pack_expert_codes``), one expert at a time."""

    def transform(slices, rank):
        blocks = slices[0]
        base = rank * n_local
        idxs = perm[base : base + n_local] if perm is not None else range(base, base + n_local)
        return torch.stack(
            [
                mx4.pack_expert_codes(blocks[e : e + 1].squeeze(0), n_shards=n_shards)
                for e in idxs
            ]
        )

    return SafetensorsWeightLoader(transform=transform)


def _expert_mx4_scale_loader(
    n_local: int, n_shards: int, perm: list[int] | None = None
) -> SafetensorsWeightLoader:
    """[blocks, scales] -> uint8 validated E8M0 scales (``mx4.pack_expert_scales``), one expert at a time."""

    def transform(slices, rank):
        blocks, scales = slices[0], slices[1]
        base = rank * n_local
        idxs = perm[base : base + n_local] if perm is not None else range(base, base + n_local)
        return torch.stack(
            [
                mx4.pack_expert_scales(
                    blocks[e : e + 1].squeeze(0),
                    scales[e : e + 1].squeeze(0),
                    n_shards=n_shards,
                )
                for e in idxs
            ]
        )

    return SafetensorsWeightLoader(transform=transform)


def _ep_loader(
    n_local: int, dtype: torch.dtype, perm: list[int] | None = None
) -> SafetensorsWeightLoader:
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: _ep_rows(slices[0], rank, n_local, perm).to(dtype)
    )


# ---------------------------------------------------------------------------
# Module
# ---------------------------------------------------------------------------


class ErgoMoE(nn.Module):
    def __init__(self, config: ErgoConfig, layer_idx: int | None = None):
        super().__init__()
        self.tp_group = get_tp_group()
        tp = self.tp_group.world_size
        H, E, I = config.hidden_size, config.num_experts, config.moe_intermediate_size
        Is = config.shared_intermediate_size
        assert E % tp == 0, f"{E} experts do not split over {tp} cores"
        assert Is % tp == 0
        self.layer_idx = layer_idx
        self.num_experts = E
        self.num_local = El = E // tp
        self.top_k = config.num_experts_per_tok
        self.scale = float(config.moe_routed_scaling_factor)
        self.eps = config.rms_norm_eps
        self.dtype = config.torch_dtype
        self.experts_mxfp4 = _EXPERTS_MXFP4
        self.mxfp4_post_scale = _MXFP4_POST_SCALE
        self.mxfp4_cte_opt = _MXFP4_CTE_OPT
        self.mxfp4_verify_chunk_t = _MXFP4_VERIFY_CHUNK_T
        self.mxfp4_mid_t = _MXFP4_MID_T
        self.load_stats: dict = {}
        self.expert_fp8 = fmt = expert_fp8_format()
        fp8 = fp8_dtype(fmt)

        # Optional offline per-layer hot-expert rank-load-balancing permutation
        # (VLLM_NEURON_ERGO_EXPERT_PERM_PATH; off by default, 100% bit-exact).
        self.expert_perm: list[int] | None = None
        from .expert_placement import expert_perm_path, load_layer_expert_permutation

        perm_path = expert_perm_path()
        if perm_path is not None:
            self.expert_perm = load_layer_expert_permutation(perm_path, layer_idx, E)

        # Router: gate_kernel is stored (in, out) = [H, E].
        self.router_weight = nn.Parameter(torch.empty(H, E, dtype=self.dtype))
        self.router_bias = nn.Parameter(torch.zeros(E, dtype=torch.float32))
        if self.expert_perm is not None:
            perm_idx = list(self.expert_perm)
            set_weight_loader(
                self.router_weight,
                SafetensorsWeightLoader(
                    transform=lambda slices, _rank, _p=perm_idx: slices[0][:][:, _p].contiguous()
                ),
            )
            set_weight_loader(
                self.router_bias,
                SafetensorsWeightLoader(
                    transform=lambda slices, _rank, _p=perm_idx: slices[0][:][_p].contiguous()
                ),
            )

        # Routed experts, this core's slice.
        if self.experts_mxfp4:
            assert H % mx4.MX_BLOCK == 0 and I % (_MX_SHARDS * mx4.MX_BLOCK) == 0, (H, I)
            self.up_codes = nn.Parameter(
                torch.empty(El, _MX_SHARDS, H, I // (2 * _MX_SHARDS), dtype=torch.uint8),
                requires_grad=False,
            )
            self.up_sc = nn.Parameter(
                torch.empty(El, _MX_SHARDS, H // mx4.MX_BLOCK, I // _MX_SHARDS, dtype=torch.uint8),
                requires_grad=False,
            )
            self.dn_codes = nn.Parameter(
                torch.empty(El, I, H // 2, dtype=torch.uint8),
                requires_grad=False,
            )
            self.dn_sc = nn.Parameter(
                torch.empty(El, I // mx4.MX_BLOCK, H, dtype=torch.uint8),
                requires_grad=False,
            )
            set_weight_loader(self.up_codes, _expert_mx4_codes_loader(El, n_shards=_MX_SHARDS, perm=self.expert_perm))
            set_weight_loader(self.up_sc, _expert_mx4_scale_loader(El, n_shards=_MX_SHARDS, perm=self.expert_perm))
            set_weight_loader(self.dn_codes, _expert_mx4_codes_loader(El, n_shards=1, perm=self.expert_perm))
            set_weight_loader(self.dn_sc, _expert_mx4_scale_loader(El, n_shards=1, perm=self.expert_perm))
        else:
            self.up_weight = nn.Parameter(torch.empty(El, H, I, dtype=fp8))
            self.up_scale = nn.Parameter(torch.empty(El, I, dtype=torch.float32))
            self.down_weight = nn.Parameter(torch.empty(El, I, H, dtype=fp8))
            self.down_scale = nn.Parameter(torch.empty(El, H, dtype=torch.float32))
            set_weight_loader(self.up_weight, _expert_fp8_loader(El, self.load_stats, fmt, perm=self.expert_perm))
            set_weight_loader(self.down_weight, _expert_fp8_loader(El, self.load_stats, fmt, perm=self.expert_perm))
            set_weight_loader(self.up_scale, _expert_scale_loader(El, fmt, perm=self.expert_perm))
            set_weight_loader(self.down_scale, _expert_scale_loader(El, fmt, perm=self.expert_perm))
        # Pre-packed [El, 2, I] scale for prefill CTE kernel (slot 0 = 0, slot 1 = up_scale);
        # populated after weight load so prefill avoids 63x runtime 196 KB concatenates.
        self.register_buffer("up_scale_cte", None, persistent=False)
        self.expert_norm = nn.Parameter(torch.ones(El, H, dtype=torch.float32))
        set_weight_loader(self.expert_norm, _ep_loader(El, torch.float32, perm=self.expert_perm))

        # Shared expert: stored (in, out); TP over the intermediate dim.
        n = Is // tp
        self.shared_up = nn.Parameter(torch.empty(H, n, dtype=self.dtype))
        self.shared_down = nn.Parameter(torch.empty(n, H, dtype=self.dtype))
        self.shared_norm_weight = nn.Parameter(torch.ones(H, dtype=torch.float32))
        set_weight_loader(self.shared_up, sharding_weight_loader(shard_dim=1, shard_size=n, num_shards=tp))
        set_weight_loader(self.shared_down, sharding_weight_loader(shard_dim=0, shard_size=n, num_shards=tp))

    def mappings(self, prefix: str, ckpt: str) -> dict:
        f = f"{ckpt}.feed_forward"
        p = f"{prefix}.mlp"
        m = {
            f"{p}.router_weight": f"{f}.gate_kernel",
            f"{p}.router_bias": f"{f}.router_bias",
            f"{p}.expert_norm": f"{f}.expert_output_norm.scale",
            f"{p}.shared_up": f"{f}.shared_up_proj",
            f"{p}.shared_down": f"{f}.shared_down_proj",
            f"{p}.shared_norm_weight": f"{f}.shared_expert_output_norm.scale",
        }
        if self.experts_mxfp4:
            m[f"{p}.up_codes"] = f"{f}.up_proj"
            m[f"{p}.up_sc"] = [f"{f}.up_proj", f"{f}.up_proj_scale"]
            m[f"{p}.dn_codes"] = f"{f}.down_proj"
            m[f"{p}.dn_sc"] = [f"{f}.down_proj", f"{f}.down_proj_scale"]
        else:
            m[f"{p}.up_weight"] = [f"{f}.up_proj", f"{f}.up_proj_scale"]
            m[f"{p}.up_scale"] = f"{f}.up_proj_scale"
            m[f"{p}.down_weight"] = [f"{f}.down_proj", f"{f}.down_proj_scale"]
            m[f"{p}.down_scale"] = f"{f}.down_proj_scale"
        return m

    def materialize_cte_scales(self) -> None:
        """Build the pre-packed ``[El, 2, I]`` scale buffer for prefill CTE once after weight load."""
        if self.experts_mxfp4:
            return
        self.up_scale_cte = torch.stack([torch.zeros_like(self.up_scale), self.up_scale], dim=1).contiguous()

    def shared_norm(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return x * self.shared_norm_weight

    def _routed_tkg(self, x: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """Local experts at decode, skipping experts no token picked. fp32 ``[T, H]``."""
        from .kernels.moe_tkg import ergo_moe_tkg_ctl_kernel

        return self._routed_busy_experts(x, comb, ergo_moe_tkg_ctl_kernel)

    def _routed_dense4(self, x: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """Static Dense-4 mid-T NKI kernel (K3) covering ``1 <= T <= 128``. fp32 ``[T, H]``."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .kernels.moe_tkg import ergo_moe_mid_t_kernel

        out = wrap_nki(ergo_moe_mid_t_kernel)[2](
            x=x.contiguous(),
            up_weight=self.up_weight,
            up_scale=self.up_scale,
            down_weight=self.down_weight,
            down_scale=self.down_scale,
            expert_norm=self.expert_norm,
            comb=comb.contiguous(),
            eps=self.eps,
            dge=tkg_dge_mode(),
            nbuf=tkg_nbuf(),
        )
        return out[0] if isinstance(out, (tuple, list)) else out

    def _routed_tkg_rows(self, x: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """33..256 rows in one kernel call: each busy expert's weights are read once. fp32 ``[T, H]``."""
        # At production hidden dim (H >= 4096), ergo_moe_tkg_rows_kernel keeps NT tiles of
        # y_half/y_send pinned to partitions 0..31, exceeding Trn2's 192 KiB/partition SBUF
        # for T > 128 (194-210 KiB at T=192..256). Fall back to blocksparse cleanly.
        if x.shape[0] > _DENSE4_MAX_T and x.shape[1] >= 4096:
            return self._routed_blocksparse(x, comb)
        from .kernels.moe_tkg_rows import ergo_moe_tkg_rows_kernel

        return self._routed_busy_experts(x, comb, ergo_moe_tkg_rows_kernel)

    def _routed_compacted(self, x: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """33..256 rows: every local expert runs on the rows routed to it, 32 rows per kernel item. fp32 ``[T, H]``.

        ``comb [T, El]`` fixes which rows each expert gets (nonzero weight). The compaction kernel lists them per
        expert in ascending row order; expert ``e``'s ``k``-th row sits in item ``e * L + k // 32``, slot ``k % 32``.
        Items are listed busy first (an expert needs ``ceil(n_e / 32)`` of them), the kernel runs the first ``count``.
        The epilogue then reads each (row, expert) result back by its rank and applies what ``_routed_busy_experts``
        applies: the down scale, the expert RMSNorm, the routing weight, the sum over experts.
        """
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .kernels.moe_compact import ROW_TILE, ergo_moe_compact_kernel, tile_count
        from .kernels.moe_tkg_compact import ergo_moe_tkg_compact_kernel

        T, El = comb.shape
        L = tile_count(T)
        NI = El * L
        routed = comb != 0                                                 # [T, El]
        n = routed.sum(0)                                                  # [El] rows per expert
        rank = (torch.cumsum(routed.to(torch.int32), 0) - 1).clamp(min=0)  # [T, El] position in the expert's list
        busy = (n.view(El, 1) > ROW_TILE * torch.arange(L, device=x.device).view(1, L)).reshape(NI)
        item = torch.argsort((~busy).to(torch.int32) * NI + torch.arange(NI, dtype=torch.int32, device=x.device))
        item = item.to(torch.int32)
        idx, _ = wrap_nki(ergo_moe_compact_kernel)[2](comb=comb.contiguous())
        out = wrap_nki(ergo_moe_tkg_compact_kernel)[2](
            x=x, idx=idx.view(NI, ROW_TILE), item_expert=(item // L).view(1, NI, 1), item_id=item.view(1, NI, 1),
            count=busy.sum().to(torch.int32).view(1, 1),
            up_weight=self.up_weight, up_scale=self.up_scale, down_weight=self.down_weight,
            dge=tkg_dge_mode(), nbuf=tkg_nbuf(),
        )
        out = out[0] if isinstance(out, (tuple, list)) else out
        y = out.sum(0).view(El, L * ROW_TILE, -1) * self.down_scale.unsqueeze(1)   # [El, L * 32, H]
        flat = (torch.arange(El, device=x.device).view(1, El) * (L * ROW_TILE) + rank)      # [T, El] row of y
        z = y.reshape(El * L * ROW_TILE, -1)[flat.reshape(-1)].view(T, El, -1)             # [T, El, H]
        z = torch.where(routed.unsqueeze(-1), z, 0.0)       # unrouted pairs and items that did not run: unwritten
        r = torch.rsqrt(z.square().mean(dim=-1) + self.eps)                                 # [T, El]
        w = comb * r
        return (z * w.unsqueeze(-1) * self.expert_norm.unsqueeze(0)).sum(1)

    def _routed_busy_experts(self, x: torch.Tensor, comb: torch.Tensor, kernel) -> torch.Tensor:
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        active = (comb != 0).any(dim=0)                                   # [El]
        El = active.shape[0]
        key = (~active).to(torch.int32) * El + torch.arange(El, dtype=torch.int32, device=x.device)
        ids = torch.argsort(key).to(torch.int32).view(1, El, 1)          # busy experts first
        out = wrap_nki(kernel)[2](
            x=x, ids=ids, count=active.sum().to(torch.int32).view(1, 1),
            up_weight=self.up_weight, up_scale=self.up_scale, down_weight=self.down_weight,
            down_scale=self.down_scale, expert_norm=self.expert_norm,
            comb=comb.t().contiguous(), eps=self.eps,
            dge=tkg_dge_mode(), nbuf=tkg_nbuf(),
        )
        return out[0] if isinstance(out, (tuple, list)) else out

    def _routed_tkg_mx_pm_fused(
        self, x: torch.Tensor, comb: torch.Tensor, chunk_t: int
    ) -> torch.Tensor:
        """Token-selective 1D post-matmul block-scaling MXFP4 decode in one pass. fp32 ``[T, H]``."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .kernels.moe_tkg_mx_opt import (
            build_decode_chunks_torch,
            ergo_moe_tkg_mx_pm_fused_kernel,
        )

        chunk_exp, chunk_tok, chunk_aff, num_chunks = build_decode_chunks_torch(comb, chunk_t=chunk_t)
        out = wrap_nki(ergo_moe_tkg_mx_pm_fused_kernel)[2](
            x=x,
            chunk_exp=chunk_exp,
            chunk_tok=chunk_tok,
            chunk_aff=chunk_aff,
            num_chunks=num_chunks,
            up_codes=self.up_codes,
            up_sc=self.up_sc,
            dn_codes=self.dn_codes,
            dn_sc=self.dn_sc,
            expert_norm=self.expert_norm,
            eps=self.eps,
            dge=tkg_dge_mode(),
            nbuf=4,
            nconv=2,
            scalar_scale=True,
            tile_mode="1d",
        )
        out = out[0] if isinstance(out, (tuple, list)) else out
        return out.float()

    def _routed_tkg_mx(self, x: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """Local MXFP4 experts at decode, skipping experts no token picked. fp32 ``[T, H]``."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        T = x.shape[0]
        if self.mxfp4_post_scale:
            if T in (1, 2, 4):
                from .kernels.moe_tkg_mx_opt import ergo_moe_tkg_mx_pm_kernel

                active = (comb != 0).any(dim=0)                                   # [El]
                El = active.shape[0]
                key = (~active).to(torch.int32) * El + torch.arange(El, dtype=torch.int32, device=x.device)
                ids = torch.argsort(key).to(torch.int32).view(1, El, 1)          # busy experts first
                out = wrap_nki(ergo_moe_tkg_mx_pm_kernel)[2](
                    x=x, ids=ids, count=active.sum().to(torch.int32).view(1, 1),
                    up_codes=self.up_codes, up_sc=self.up_sc,
                    dn_codes=self.dn_codes, dn_sc=self.dn_sc,
                    dge=tkg_dge_mode(), nbuf=4, nconv=2, scalar_scale=True, tile_mode="1d",
                )
                out = out[0] if isinstance(out, (tuple, list)) else out
                y = out.sum(0).transpose(1, 2)                                    # [El, H, T]
                y = torch.where(active.view(-1, 1, 1), y, 0.0)
                r = torch.rsqrt(y.square().mean(dim=1) + self.eps)                # [El, T]
                w = comb.t() * r                                                  # [El, T]
                return (y * w.unsqueeze(1) * self.expert_norm.unsqueeze(2)).sum(0).t()

            chunk_t = 2 if T <= 8 else 4
            return self._routed_tkg_mx_pm_fused(x, comb, chunk_t=chunk_t)
        from .kernels.moe_tkg_mx import ergo_moe_tkg_mx_kernel

        active = (comb != 0).any(dim=0)                                   # [El]
        El = active.shape[0]
        key = (~active).to(torch.int32) * El + torch.arange(El, dtype=torch.int32, device=x.device)
        ids = torch.argsort(key).to(torch.int32).view(1, El, 1)          # busy experts first
        out = wrap_nki(ergo_moe_tkg_mx_kernel)[2](
            x=x, ids=ids, count=active.sum().to(torch.int32).view(1, 1),
            up_codes=self.up_codes, up_sc=self.up_sc,
            dn_codes=self.dn_codes, dn_sc=self.dn_sc,
            dge=tkg_dge_mode(), nbuf=4, nconv=2,
        )
        out = out[0] if isinstance(out, (tuple, list)) else out
        y = out.sum(0).transpose(1, 2)                                    # [El, H, T] (exact weights, no down_scale)
        y = torch.where(active.view(-1, 1, 1), y, 0.0)  # skipped: never written
        r = torch.rsqrt(y.square().mean(dim=1) + self.eps)                # [El, T]
        w = comb.t() * r                                                  # [El, T]
        return (y * w.unsqueeze(1) * self.expert_norm.unsqueeze(2)).sum(0).t()

    def _routed_mx_mid_t(self, x: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """Weight-stationary adaptive mid-T MXFP4 kernel for T = 16..256. fp32 ``[T, H]``."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .kernels.moe_tkg_mx_mid_t import (
            SBUF_BUDGET,
            ergo_moe_tkg_mx_mid_t_kernel,
            mid_t_sbuf_bytes,
        )

        T, H = x.shape
        Ih = 2 * self.up_codes.shape[3]
        h_blk, ih_blk = H // 32, Ih // 32
        mx4_ok = (
            H % 2048 == 0
            and Ih % 512 == 0
            and Ih <= 2048
            and (h_blk % 128 == 0 or 128 % h_blk == 0)
            and (ih_blk % 128 == 0 or 128 % ih_blk == 0)
        )
        if not mx4_ok or mid_t_sbuf_bytes(T, H, Ih, comb.shape[1]) > SBUF_BUDGET:
            if self.mxfp4_post_scale and self.mxfp4_verify_chunk_t:
                return self._routed_tkg_mx_pm_fused(x, comb, chunk_t=self.mxfp4_verify_chunk_t)
            return self._routed_tkg_mx_chunks(x, comb)

        out = wrap_nki(ergo_moe_tkg_mx_mid_t_kernel)[2](
            x=x.contiguous(),
            comb=comb.contiguous(),
            up_codes=self.up_codes,
            up_sc=self.up_sc,
            dn_codes=self.dn_codes,
            dn_sc=self.dn_sc,
            expert_norm=self.expert_norm,
            eps=self.eps,
            dge=tkg_dge_mode(),
            nbuf=4,
            nconv=2,
            scalar_scale=True,
        )
        out = out[0] if isinstance(out, (tuple, list)) else out
        return out.float()

    def _routed_blocksparse_mx(self, x: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """Local MXFP4 experts on their routed tokens only (prefill). fp32 ``[T, H]``."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        if self.mxfp4_cte_opt:
            from .kernels.moe_cte_mx_opt import (
                SBUF_BUDGET,
                cte_opt_sbuf_bytes,
                ergo_moe_cte_mx_opt_kernel,
            )

            T, H = x.shape
            I = self.dn_codes.shape[1]
            Ih = I // 2
            h_blk, ih_blk = H // 32, Ih // 32
            # For T <= 512 (mean 16 tokens/expert at E=256, top_k=8), omit the B=512
            # loop (_body_512) to avoid ~96 static DMA descriptors x 63 MoE layers and
            # drop loop SBUF from 184.88 -> 164.85 KiB while preserving exact output.
            max_block_tiles = 2 if T <= 512 else 4
            if (
                H % 1024 == 0
                and I % 1024 == 0
                and (h_blk % 128 == 0 or 128 % h_blk == 0)
                and (ih_blk % 128 == 0 or 128 % ih_blk == 0)
                and cte_opt_sbuf_bytes(
                    T,
                    H,
                    I,
                    comb.shape[1],
                    max_block_tiles=max_block_tiles,
                )
                <= SBUF_BUDGET
            ):
                out = wrap_nki(ergo_moe_cte_mx_opt_kernel)[2](
                    hidden_states=x,
                    comb=comb.contiguous(),
                    up_codes=self.up_codes,
                    up_sc=self.up_sc,
                    dn_codes=self.dn_codes,
                    dn_sc=self.dn_sc,
                    expert_norm=self.expert_norm,
                    eps=self.eps,
                    dge=mxfp4_cte_dge(),
                    max_block_tiles=max_block_tiles,
                )
                out = out[0] if isinstance(out, (tuple, list)) else out
                return out.float()

        import vllm_neuron.functional as NF
        from .kernels.moe_cte_mx import ergo_moe_cte_mx_kernel

        aff, tok, blk, cond = NF.build_blockwise_mapping(
            expert_affinities=comb,
            num_local_experts=self.num_local,
            num_experts_per_token=self.top_k,
            block_size=_PREFILL_BLOCK,
            moe_group=self.tp_group,
            tp_degree=1,
        )
        out = wrap_nki(ergo_moe_cte_mx_kernel)[2](
            hidden_states=x,
            expert_affinities_masked=aff,
            up_codes=self.up_codes,
            up_sc=self.up_sc,
            dn_codes=self.dn_codes,
            dn_sc=self.dn_sc,
            expert_norm=self.expert_norm,
            token_position_to_id=tok,
            block_to_expert=blk,
            conditions=cond,
            block_size=_PREFILL_BLOCK,
            eps=self.eps,
        )
        out = out[0] if isinstance(out, (tuple, list)) else out
        return out.float()

    def _routed_reference_mx(self, x: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """Every local MXFP4 expert on every token, unpacked from HBM, in torch. fp32 ``[T, H]``."""
        routed = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
        xf = x.float()
        for e in range(self.num_local):
            up_w = mx4.dequant_packed_kn(self.up_codes[e], self.up_sc[e])
            dn_w = mx4.dequant_packed_kn(self.dn_codes[e], self.dn_sc[e])
            h = relu2(xf @ up_w).to(x.dtype)
            y = h.float() @ dn_w
            y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
            routed = routed + (y * self.expert_norm[e]) * comb[:, e : e + 1]
        return routed

    def _routed_blocksparse(self, x: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """Local experts on their routed tokens only (prefill). fp32 ``[T, H]``."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        if (
            fp8_cte_opt()
            and x.shape[1] >= 1024
            and x.shape[1] % 1024 == 0
            and self.up_weight.shape[2] >= 1024
            and self.up_weight.shape[2] % 1024 == 0
        ):
            from .kernels.moe_cte_fp8_opt import (
                SBUF_BUDGET,
                ergo_moe_cte_fp8_opt_kernel,
                fp8_cte_opt_sbuf_bytes,
            )

            # For T <= 512 (mean 16 tokens/expert at E=256, top_k=8), omit the B=512
            # loop (_body_512) to avoid ~96 static DMA descriptors x 63 MoE layers in
            # the sub-chunk prefill NEFF while preserving exact numerical output.
            max_block_tiles = 2 if x.shape[0] <= 512 else 4
            if (
                fp8_cte_opt_sbuf_bytes(
                    x.shape[0],
                    x.shape[1],
                    self.up_weight.shape[2],
                    comb.shape[1],
                    max_block_tiles=max_block_tiles,
                )
                <= SBUF_BUDGET
            ):
                out = wrap_nki(ergo_moe_cte_fp8_opt_kernel)[2](
                    hidden_states=x,
                    comb=comb.contiguous(),
                    up_weight=self.up_weight,
                    up_scale=self.up_scale,
                    down_weight=self.down_weight,
                    down_scale=self.down_scale,
                    expert_norm=self.expert_norm,
                    eps=self.eps,
                    dge=tkg_dge_mode(),
                    max_block_tiles=max_block_tiles,
                )
                out = out[0] if isinstance(out, (tuple, list)) else out
                return out.float()

        import vllm_neuron.functional as NF

        from .kernels.moe_cte import ergo_moe_cte_b128_kernel, ergo_moe_cte_kernel

        block_size = prefill_moe_block_size(x.shape[0])
        aff, tok, blk, cond = NF.build_blockwise_mapping(
            expert_affinities=comb,
            num_local_experts=self.num_local,
            num_experts_per_token=self.top_k,
            block_size=block_size,
            moe_group=self.tp_group,
            tp_degree=1,
        )
        cond = torch.cat([cond, cond.new_zeros(2)])
        if block_size == 128:
            out = wrap_nki(ergo_moe_cte_b128_kernel)[2](
                hidden_states=x,
                expert_affinities_masked=aff.float(),
                up_weight=self.up_weight,
                up_scale=self.up_scale,
                down_weight=self.down_weight,
                down_scale=self.down_scale,
                expert_norm=self.expert_norm,
                token_position_to_id=tok,
                block_to_expert=blk,
                conditions=cond,
                block_size=128,
                eps=self.eps,
                fp32_acc=_PREFILL_FP32_ACC,
            )
            out = out[0] if isinstance(out, (tuple, list)) else out
            return out.float()

        # The kernel reads the gate/up scale as [E, 2, I]; Ergo has no gate.
        up_s = (
            self.up_scale_cte
            if self.up_scale_cte is not None
            else torch.stack([torch.zeros_like(self.up_scale), self.up_scale], dim=1)
        )
        out = wrap_nki(ergo_moe_cte_kernel)[2](
            hidden_states=x,
            expert_affinities_masked=aff.to(x.dtype),
            up_weight=self.up_weight,
            up_scale=up_s,
            down_weight=self.down_weight,
            down_scale=self.down_scale.view(self.num_local, 1, -1),
            expert_norm=self.expert_norm,
            token_position_to_id=tok,
            block_to_expert=blk,
            conditions=cond,
            block_size=block_size,
            num_static_block=0,
            eps=self.eps,
            fp32_acc=_PREFILL_FP32_ACC,
        )
        out = out[0] if isinstance(out, (tuple, list)) else out
        return out.float()

    def route_rows(self, x: torch.Tensor) -> torch.Tensor:
        """Route ``x`` (bf16 ``[n, H]``, this core's own rows); returns ``[n, 2k]`` fp32: the routing
        weights, then the expert ids (below 2^24, exact in fp32), so one gather carries both."""
        weights, ids = route(x, self.router_weight, self.router_bias, self.top_k, self.scale)
        return torch.cat([weights, ids.to(torch.float32)], dim=-1)

    def forward_shared(self, x: torch.Tensor) -> torch.Tensor:
        """Shared expert partial sum: bf16 ``[T, H]``."""
        n_shared = self.shared_up.shape[1]
        if (
            fused_shared_expert()
            and not _REFERENCE
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and 1 <= x.shape[0] <= _DENSE4_MAX_T
            and x.shape[1] % 256 == 0
            and 1 <= n_shared <= 512
            and n_shared % 128 == 0
        ):
            from vllm_neuron.utils.neuron_utils import can_run_kernel

            if can_run_kernel(x):
                from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
                from vllm_neuron.utils.hardware_config import get_logical_nc_config

                from .kernels.shared_expert import ergo_shared_expert_kernel

                lnc = get_logical_nc_config()
                out = wrap_nki(ergo_shared_expert_kernel)[lnc](
                    x=x.contiguous(),
                    shared_up=self.shared_up,
                    shared_down=self.shared_down,
                )
                return out[0] if isinstance(out, (tuple, list)) else out
        return relu2(x @ self.shared_up) @ self.shared_down

    def forward_routed(self, x: torch.Tensor, token_mask=None, routing=None) -> torch.Tensor:
        """Routed experts partial sum: fp32 ``[T, H]``."""
        if routing is None:
            weights, ids = route(x, self.router_weight, self.router_bias, self.top_k, self.scale)
        else:
            weights, ids = routing[:, : self.top_k], routing[:, self.top_k :].to(torch.int64)
        if token_mask is not None and token_mask.shape[0] == x.shape[0]:
            weights = weights * token_mask.unsqueeze(1).to(weights.dtype)  # padding: route nowhere
        if self.tp_group.world_size > 1:
            comb = local_dense_routing(weights, ids, self.num_local, self.tp_group)  # [T, El]
        else:
            comb = dense_routing(weights, ids, self.num_experts)                     # [T, E]

        path = moe_path(x.shape[0], _REFERENCE)
        if self.experts_mxfp4:
            if path == "reference":
                return self._routed_reference_mx(x, comb)
            if (
                self.mxfp4_mid_t
                and _MXFP4_MID_T_MIN <= x.shape[0] <= _ROWS_MAX_T
                and self.num_local <= 8
            ):
                return self._routed_mx_mid_t(x, comb)
            if x.shape[0] >= _PREFILL_MIN_T:
                return self._routed_blocksparse_mx(x, comb)
            if x.shape[0] <= _TKG_MAX_T:
                return self._routed_tkg_mx(x, comb)
            if self.mxfp4_post_scale and self.mxfp4_verify_chunk_t:
                return self._routed_tkg_mx_pm_fused(x, comb, chunk_t=self.mxfp4_verify_chunk_t)
            return self._routed_tkg_mx_chunks(x, comb)
        if path == "compacted":
            return self._routed_compacted(x, comb)
        if path == "tkg_rows":
            return self._routed_tkg_rows(x, comb)
        if path == "blocksparse":
            return self._routed_blocksparse(x, comb)
        if path in ("tkg", "tkg_chunks"):
            min_t = resolve_dense4_min_t(self.num_experts, self.top_k, self.tp_group.world_size)
            if min_t > 0 and min_t <= x.shape[0] <= _DENSE4_MAX_T:
                return self._routed_dense4(x, comb)
        if path == "tkg":
            return self._routed_tkg(x, comb)
        if path == "tkg_chunks":
            return self._routed_tkg_chunks(x, comb)
        return self._routed_reference(x, comb)

    def forward(self, x: torch.Tensor, token_mask=None, routing=None) -> tuple[torch.Tensor, torch.Tensor]:
        """x: bf16 ``[T, H]``, every token; token_mask: bool ``[T]``, False for
        bucket padding; routing: ``route_rows`` of every row, gathered (None routes here).
        Returns partial sums (fp32 routed, bf16 shared)."""
        shared = ErgoMoE.forward_shared(self, x)
        routed = ErgoMoE.forward_routed(self, x, token_mask, routing)
        return routed, shared

    def _routed_tkg_mx_chunks(self, x: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """Native MXFP4 decode kernel on 32-token chunks for 33 to 128 tokens. fp32 ``[T, H]``."""
        T = x.shape[0]
        return torch.cat(
            [self._routed_tkg_mx(x[i : i + _TKG_MAX_T], comb[i : i + _TKG_MAX_T]) for i in range(0, T, _TKG_MAX_T)],
            dim=0,
        )

    def _routed_tkg_chunks(self, x: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """The decode kernel on 32-token chunks (it takes at most 32), for 33 to 128 tokens.
        Each chunk loads only the experts its own tokens picked. fp32 ``[T, H]``."""
        T = x.shape[0]
        return torch.cat(
            [self._routed_tkg(x[i : i + _TKG_MAX_T], comb[i : i + _TKG_MAX_T]) for i in range(0, T, _TKG_MAX_T)],
            dim=0,
        )

    def _routed_reference(self, x: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """Every local expert on every token, in torch. fp32 ``[T, H]``."""
        routed = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
        for e in range(self.num_local):
            y = expert_ffn(
                x,
                self.up_weight[e],
                self.up_scale[e],
                self.down_weight[e],
                self.down_scale[e],
                self.expert_norm[e],
                self.eps,
            )
            routed = routed + y * comb[:, e : e + 1]
        return routed
