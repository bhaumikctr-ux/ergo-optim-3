# SPDX-License-Identifier: Apache-2.0
"""Ergo's attention layer (``ErgoAttention``) and the switches only it reads.

Moved out of ``model.py`` without a change. Each switch constant below is read once, at import, as before;
a test that sets one patches it on this module (``ergo_neuron.attention``), not on ``ergo_neuron.model``.
"""

import logging
import os

import torch
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.envs as envs
import vllm_neuron.functional as NF
from nkilib.core.utils.common_types import NormType
from vllm_neuron.model.kv_cache import paged_slot_indices
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX
from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader, set_weight_loader

from .config import (
    ErgoConfig,
    decode_flat,
    prefill_global_flat,
)
from . import prefill_flat as _prefill_flat
from . import reduce as _reduce
from .dcp_rows import _dcp_row_state, _kernel_call_fits_one_tile, dcp_row_chunks
from .fp8_kv_write import (
    _clamp_rows_narrow,
    _decode_write_index,
    _widen_block_table_for_packed_fp8,
    _write_packed_k,
    _write_packed_k_bytes,
    _write_packed_k_bytes_lane_scatter,
    _write_packed_k_bytes_one_pass,
    _write_packed_k_bytes_one_pass_hoisted,
    _write_packed_k_words,
)

logger = logging.getLogger(__name__)

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_DCP_MASK_KEY = "_ergo_dcp_decode_mask"  # per-step cache inside attn_metadata
_DCP_FLAT_KEY = "_ergo_dcp_flat_decode"  # per-step cache inside attn_metadata (VLLM_NEURON_ERGO_DECODE_FLAT)
# The decode kernel splits the table's slots over the 2 cores of an LNC 2 pair, and each core walks its half in flash tiles of 8,192
# slots. The loop bound only means something when a core has more than one tile, and the kernel refuses it unless a core's half is a
# whole number of tiles: the table must be wider than 16,384 slots and a multiple of 16,384.
_FLASH_ROUND_SLOTS = 2 * 8192
# nkilib 2.34 attention_block_tkg with CP and the loop bound (max_context_len): a call with 128 or more query rows (rows x the 8 heads
# gathered over the DCP group, so 16 rows at DCP 8) returns NaN, while up to 14 rows (112 query rows, verified in W=8 multi-rank sim
# and trn2 BIRSim) and the same call without the bound are right. Larger batches run in even chunks capped at _BOUND_CALL_ROWS.
_BOUND_Q_ROWS_LIMIT = 128
_BOUND_CALL_ROWS = 14
# Global-layer prefill with a packed FP8 KV cache. On trn2 the KV-parallel segmented
# kernel's packed-FP8 read gave a degenerate first token for every prompt past the
# first 256 tokens (2026-12-13), while the same kernel on a BF16 cache is correct.
# With this switch on (default), prefill dequantizes the FP8 cache to a BF16
# standard-layout copy and runs the BF16 kernel: the attention reads the same values
# (FP8 -> BF16 is exact; the scale divides only when it is not 1). Off restores the
# packed-FP8 kernel read. Read once: a compiled graph keeps the path of its trace.
_FP8_PREFILL_BF16 = os.environ.get("VLLM_NEURON_ERGO_FP8_PREFILL_BF16", "1") == "1"
# With the BF16 prefill copy on, convert only the blocks the request's block table names
# (index_select, table remapped to arange) instead of the whole per-core pool. Output is
# identical: the kernel reads only table entries. Off by default until a device TTFT
# comparison shows a gain; a table as large as the pool is never gathered.
_FP8_PREFILL_GATHER = os.environ.get("VLLM_NEURON_ERGO_FP8_PREFILL_GATHER", "0") == "1"
# Decode writes one token per request, so no two live rows share a packed K slot and
# the two-parity write can be one gather and one scatter (byte-identical cache).
_FP8_DECODE_ONE_PASS = os.environ.get("VLLM_NEURON_ERGO_FP8_DECODE_ONE_PASS", "1") == "1"
# The decode kernel hands back the new K/V rows already scaled. Clamp them to the
# largest finite FP8 value of the target before the cast, as the prefill write does:
# on trn2 (max finite 240) an unclamped |x| > 240 casts to a byte that the kernels
# read as inf/NaN, and that byte stays in the cache for every later read of the slot.
_FP8_DECODE_CLAMP = os.environ.get("VLLM_NEURON_ERGO_FP8_DECODE_CLAMP", "1") == "1"
# Off by default. With the decode clamp on, do it without the float32 round trip where the
# result is byte-identical: clamp in the dtype the rows already have (BF16 / FP16 / FP32), or on
# the bytes of an FP8 row. Rows or limits the helper does not know keep the float32 path.
_FP8_DECODE_CLAMP_NARROW = os.environ.get("VLLM_NEURON_ERGO_FP8_DECODE_CLAMP_NARROW", "0") == "1"
# Off by default. The write indices of a decode step (blocks, heads, positions, live, odd, take)
# depend only on the slot mapping, which the 16 global layers share. With this on, the first
# FP8 layer of a KV cache group builds them and stores them in the group's metadata dict under
# _WRITE_INDEX_KEY; the other layers reuse them. The written bytes do not change.
_FP8_DECODE_HOIST_INDEX = os.environ.get("VLLM_NEURON_ERGO_FP8_DECODE_HOIST_INDEX", "0") == "1"
_WRITE_INDEX_KEY = "_ergo_decode_write_index"  # per-step, per-KV-cache-group cache inside md
_SLOT_INDEX_KEY = "_ergo_slot_write_index"  # per-step slot indices for non-FP8 / prefill / verify KV writes
# Off by default, and not to be turned on before a device microbench (tools/fp8_write_bench.py):
# it writes one byte per K element at a stride of 2, which may lower to more or smaller DMA
# descriptors than the contiguous [n, D, 2] scatter it replaces. With this on, the decode K
# write of a packed cache is one scatter of the new bytes into their lanes, with no gather of
# the stored slot and no merge. Needs the one-pass switch on (decode rows of distinct requests).
_FP8_DECODE_LANE_SCATTER = os.environ.get("VLLM_NEURON_ERGO_FP8_DECODE_LANE_SCATTER", "0") == "1"
# On a device the decode K write of a packed FP8 global layer is a kernel
# (kernels/kv_write.py), not torch ops: the torch write made the compiler copy the K pool twice per step. 0 = torch write.
_KV_WRITE_KERNEL = os.environ.get("VLLM_NEURON_ERGO_KV_WRITE_KERNEL", "1") == "1"
# Off by default. Use the in-place single-lane NKI packed-FP8 K-write kernels in prefill
# (even pass then odd pass) instead of two-pass torch ``_write_packed_k``, avoiding
# pool-sized K layout copies on every prefill chunk. Requires ``_KV_WRITE_KERNEL``.
_FP8_PREFILL_KV_WRITE_KERNEL = os.environ.get("VLLM_NEURON_ERGO_FP8_PREFILL_KV_WRITE_KERNEL", "0") == "1"
# Prefill o_proj: the library kernel writes its output as FP32 (its BF16-rounded tile widened in the output DMA) and the
# FP32 reduce-scatter takes it as it is, which drops the x.float() copy in front of the collective (182 us per layer,
# compiler estimate). Same values as the BF16 output upcast. Only when the reduce-scatter is FP32; off by default.
_OPROJ_FP32_OUT = os.environ.get("VLLM_NEURON_ERGO_OPROJ_FP32_OUT", "0") == "1"
# Prefill QKV: load the hidden states with a plain DMA and transpose them on the tensor engine (an option of the library
# kernel) instead of a DMA transpose, which is 512 descriptors of 64 KiB per layer and core at a chunk of 2,048.
_PREFILL_QKV_PE_TRANSPOSE = os.environ.get("VLLM_NEURON_ERGO_PREFILL_QKV_PE_TRANSPOSE", "0") == "1"
# The kernel computes slot numbers on the chip, exact below 2^24; a larger pool
# keeps the torch write, whose graphs hold pool-sized copies.
_KV_WRITE_MAX_SLOTS = 1 << 24


def _diag_skip_kv_write(environ=os.environ) -> bool:
    """Timing experiments only: skip the K and V cache writes of every global layer in decode.

    ``VLLM_NEURON_ERGO_DIAG_SKIP_KV_WRITE=1`` leaves the cache without the new token, so every
    output after the first decode step is wrong. It is refused unless
    ``VLLM_NEURON_ERGO_DIAG_ALLOW_WRONG_OUTPUT=1`` is also set, and then it logs a loud warning.
    Raises RuntimeError at import (the start of the server) when the second variable is missing.
    """
    if environ.get("VLLM_NEURON_ERGO_DIAG_SKIP_KV_WRITE", "0") != "1":
        return False
    if environ.get("VLLM_NEURON_ERGO_DIAG_ALLOW_WRONG_OUTPUT", "0") != "1":
        raise RuntimeError(
            "VLLM_NEURON_ERGO_DIAG_SKIP_KV_WRITE=1 makes every decode output wrong (the KV cache of the "
            "global layers is never written). It is for timing experiments only. Refusing to start; set "
            "VLLM_NEURON_ERGO_DIAG_ALLOW_WRONG_OUTPUT=1 as well if that is what you want."
        )
    banner = "!" * 78
    for line in (
        banner,
        "VLLM_NEURON_ERGO_DIAG_SKIP_KV_WRITE=1: the K and V cache writes of the global layers are SKIPPED.",
        "WRONG OUTPUT: every token after the first decode step is garbage. Timing experiment only.",
        "Do not use any result of this server for accuracy, quality or a benchmark claim.",
        banner,
    ):
        logger.warning(line)
    return True


_DIAG_SKIP_KV_WRITE = _diag_skip_kv_write()


def verify_attn_mode() -> str:
    """How the DCP global layers run a speculative verify block: ``rows`` (default) or ``block``.

    ``rows``: B x S one-token rows, every row reads the whole local KV of its request.
    ``block``: B requests of S query tokens, one KV read and one merge per request (K01). Read at trace time;
    set ``VLLM_NEURON_ERGO_VERIFY_ATTN=block`` to switch it on once it has run on a device.
    """
    mode = os.environ.get("VLLM_NEURON_ERGO_VERIFY_ATTN", "rows")
    if mode not in ("rows", "block"):
        raise ValueError(f"VLLM_NEURON_ERGO_VERIFY_ATTN must be 'rows' or 'block', got {mode!r}")
    return mode


def verify_block_rows_enabled() -> bool:
    """Opt-in grouped-block DCP verify attention for ``VLLM_NEURON_DSPARK_ROWS`` steps (default off).

    When ``VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=1``, DCP global layers pack ragged row-budget
    verify steps into fixed ``[num_blocks, block_s]`` request-aligned blocks (``block_s <= 8``)
    so each request's KV cache is read once per block instead of once per row. Read at trace time.
    """
    return os.environ.get("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "0") == "1"


def verify_block_swa_enabled() -> bool:
    """Opt-in grouped-block sliding-window verify attention + fused single-pass KV write
    for ``VLLM_NEURON_DSPARK_ROWS`` steps (default off).

    When ``VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA=1``, all 48 sliding-window layers (``dcp_size=1``)
    pack ragged row-budget verify steps into ``[num_blocks, block_s]`` blocks, cutting SWA KV
    reads by up to 8x and eliminating redundant ``_write_block_kv`` K/V projections when each
    request fits in a single block (``K < block_s``). Read at trace time.
    """
    return os.environ.get("VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA", "0") == "1"


def verify_block_tiered_enabled() -> bool:
    """Opt-in length-stratified multi-width global DCP block verify + zero-padding chunk
    skipping for ``VLLM_NEURON_DSPARK_ROWS`` steps (default off).

    When ``VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED=1`` (alongside ``VERIFY_BLOCK_ROWS=1``), global
    DCP layers slice each 8-block chunk's block table and mask to its static tier width (or skip
    an all-padding ``width == 0`` chunk completely). Read at trace time.
    """
    return os.environ.get("VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED", "0") == "1"


def fp8_prefill_kv_gather_kernel_enabled() -> bool:
    """Opt-in single-pass runtime-bounded LNC=2 NKI FP8 prefill KV gather+dequant+unswizzle
    kernel (``kernels/kv_gather.py``, ``VLLM_NEURON_ERGO_FP8_PREFILL_KV_GATHER_KERNEL=1``).
    Default off (preserves torch ``index_select`` + ``_prefill_bf16_cache``). Read at trace time.
    """
    return os.environ.get("VLLM_NEURON_ERGO_FP8_PREFILL_KV_GATHER_KERNEL", "0") == "1"


# nkilib's attention_block_tkg takes at most 8 new tokens per request (its docstring: S_tkg <= 8).
_BLOCK_VERIFY_MAX_S = 8
# With fewer than 4 DCP ranks attention_decode resolves the CP output collective to REDUCE_SCATTER, and nkilib 2.34's
# reduce-scatter combine is wrong for more than one query token per request (CPU simulator, test_nki_sim_verify_block.py); the all-to-all
# combine, used from 4 ranks, is right. Ergo serves DCP 8. Below 4 ranks the block stays rows.
_BLOCK_VERIFY_MIN_DCP = 4


def _rope_perm(head_dim: int) -> torch.Tensor:
    """Interleaved pairs (0,1),(2,3),... -> halves: new j <- old 2j, new j+D/2 <- old 2j+1.

    Always on CPU: loaders are built in ``__init__``, which the runner calls
    under ``torch.device("meta")``. A meta index silently gives zeros.
    """
    cpu = torch.device("cpu")
    return torch.cat([torch.arange(0, head_dim, 2, device=cpu), torch.arange(1, head_dim, 2, device=cpu)])


# neuronx-cc 2.29 Vector DGE lowering decomposes a dim-0 index_select into descending
# power-of-2 partition tiles (<= 128). When a single gather exceeds 128 rows with
# multiple remainder tiles (e.g. 216 = 128+64+16+8 or 248 = 128+64+32+16+8 for
# padded_reqs=24, K=8, block_s=8), the compiler can place a remainder tile's index
# tensor at partition 64 instead of 0 and abort with [NCC_EBIR026]. Splitting into
# exact power-of-2 chunks <= 128 ensures every gather lowers as one partition-0 tile,
# while leaving power-of-2 lengths <= 128 as a single unchanged index_select.
_SAFE_GATHER_MAX_CHUNK = 128


def _pow2_gather_chunks(n: int, max_chunk: int = _SAFE_GATHER_MAX_CHUNK) -> tuple[int, ...]:
    """Decompose ``n > 0`` into descending powers of 2, each at most ``max_chunk``."""
    if n <= 0:
        return ()
    chunks: list[int] = []
    rem = int(n)
    while rem >= max_chunk:
        chunks.append(max_chunk)
        rem -= max_chunk
    bit = max_chunk >> 1
    while rem > 0 and bit > 0:
        if rem >= bit:
            chunks.append(bit)
            rem -= bit
        bit >>= 1
    return tuple(chunks)


def _safe_index_select_0(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``x.index_select(0, index)`` chunked into powers of 2 <= 128 to avoid ``[NCC_EBIR026]``."""
    n = int(index.shape[0])
    if n <= _SAFE_GATHER_MAX_CHUNK and (n & (n - 1)) == 0:
        return x.index_select(0, index)
    return torch.cat([x.index_select(0, s) for s in index.split(_pow2_gather_chunks(n))], dim=0)


class ErgoAttention(nn.Module):
    """GQA 64 Q / 8 KV heads, head_dim 128, QK-norm, TP head sharding.

    Sliding layers: window 512, RoPE. Global layers: whole context, no RoPE
    (an identity rotation, cos=1 / sin=0, keeps one kernel path for both).
    """

    def __init__(self, config: ErgoConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.dtype = config.torch_dtype
        self.scaling = config.head_dim**-0.5
        self.eps = config.rms_norm_eps
        self.sliding_window = config.sliding_window if config.is_sliding(layer_idx) else None

        self.tp_group = get_tp_group()
        self.world_size = tp = self.tp_group.world_size
        self.fp32_collectives = bool(envs.VLLM_NEURON_ERGO_FP32_COLLECTIVES)
        nq, nkv = config.num_attention_heads, config.num_key_value_heads
        assert nq % tp == 0, f"{nq} Q heads do not split over TP={tp}"
        self.num_heads_per_rank = nq // tp
        if tp >= nkv:
            assert tp % nkv == 0
            self.num_kv_heads_per_rank = 1
            self.num_kv_replicas = tp // nkv
        else:
            assert nkv % tp == 0
            self.num_kv_heads_per_rank = nkv // tp
            self.num_kv_replicas = 1
        self.num_kv_groups = self.num_heads_per_rank // self.num_kv_heads_per_rank
        self.q_size = self.num_heads_per_rank * self.head_dim
        self.kv_size = self.num_kv_heads_per_rank * self.head_dim
        self.qkv_split = [self.q_size, self.q_size + self.kv_size]

        # DCP: the TP ranks that share one KV head (consecutive ranks, the vLLM
        # DCP group) each keep 1/dcp of the tokens instead of a full copy.
        # Only global layers: vLLM keeps sliding-window KV replicated.
        from vllm.distributed.parallel_state import get_dcp_group

        dcp = get_dcp_group()
        self.dcp_size = dcp.world_size if self.sliding_window is None else 1
        self.dcp_group = dcp if self.dcp_size > 1 else None
        if self.dcp_size > 1:
            assert self.num_kv_replicas % self.dcp_size == 0

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.q_size + 2 * self.kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.q_size, self.hidden_size, dtype=self.dtype)
        )
        # Kernel-side gammas are bf16; the checkpoint's are fp32 (rounded once).
        self.q_norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=self.dtype))
        self.k_norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=self.dtype))

        # (cache dtype, packed K) when the runner binds this layer's FP8 cache as a
        # uint8 (or legacy BF16) carrier (--kv-cache-dtype-skip-layers); None otherwise.
        self._kv_view = None
        self.k_cache = None
        self.v_cache = None
        self.k_scale = None
        self.v_scale = None
        self.k_scale_float = 1.0
        self.v_scale_float = 1.0
        # Packed FP8 K cache ([blocks, heads, block_size // 2, D, 2]); set by
        # bind_kv_cache from the cache shape (neuron_config fp8_packed_kv).
        self.fp8_packed = False
        # Dequantization scales for segmented_attention_cp: [128, 1], one
        # repeated scalar, applied as cached * scale (k_scale is the write-side
        # multiplier, so these are its reciprocal).
        self.k_dequant = None
        self.v_dequant = None
        self._setup_weight_loaders(nq, nkv)

    # The cache tensors are stored in _k_store / _v_store. A global layer with an FP8
    # cache is bound by the runner as a carrier of the same bytes, and k_cache /
    # v_cache reinterpret it here for the kernels (one bitcast per read, no reshape
    # after it). The default carrier is uint8, already in the FP8 shape (V and plain K
    # [nb, heads, block, D], packed K [nb, heads, block // 2, D, 2]): the bitcast is
    # same-width. The legacy carrier is bf16 ([nb, heads, block // 2, D]), which needs
    # a width-changing bitcast that the device compiler rejects at 2,048 or more
    # blocks. Writes never go through these properties: they stay on the carrier
    # (_write_kv_carrier), so the graph input keeps its dtype and no cache-sized
    # bitcast surrounds a write.
    @property
    def k_cache(self):
        c = self._k_store
        if c is None or self._kv_view is None:
            return c
        dtype, packed = self._kv_view
        if c.dtype == torch.uint8:
            # uint8 carrier: already the final shape ([nb, heads, block, D], packed K
            # [nb, heads, block // 2, D, 2]); a same-width bitcast.
            return c.view(dtype)
        if packed:
            # [nb, heads, block // 2, D] bf16 -> [.., D, 2] fp8: the trailing-dim
            # (add-dim) bitcast, with no reshape after it.
            return c.unsqueeze(-1).view(dtype)
        return self._as_rows(c).view(dtype)

    @k_cache.setter
    def k_cache(self, value):
        self._k_store = value

    @property
    def v_cache(self):
        c = self._v_store
        if c is None or self._kv_view is None:
            return c
        if c.dtype == torch.uint8:
            return c.view(self._kv_view[0])
        return self._as_rows(c).view(self._kv_view[0])

    @v_cache.setter
    def v_cache(self, value):
        self._v_store = value

    def _prefill_bf16_cache(self, k_cache, v_cache):
        """Packed FP8 global cache -> BF16 standard-layout K and V for the BF16 prefill kernel.

        K [nb, heads, block // 2, D, 2] (positions 2j, 2j + 1 in lanes 0, 1) becomes
        [nb, heads, block, D]; V [nb, heads, block, D] keeps its shape. The values are the
        stored FP8 values divided by the write-side scale, which is what the packed-FP8
        kernel dequantizes to (k_dequant = 1 / k_scale); FP8 -> BF16 is exact, so with a
        scale of 1 the kernel reads the same numbers. The copy is cache-sized and lives
        only for this layer's attention.
        """
        # Convert right after the read's same-width bitcast (elementwise); every reshape
        # is on the BF16 copy, never on an FP8 view of the cache.
        nb, heads, half, d, _ = k_cache.shape
        k, v = self._dequant(k_cache, self.k_scale_float), self._dequant(v_cache, self.v_scale_float)
        k = k.transpose(3, 4).reshape(nb, heads, half * 2, d)
        return k.contiguous(), v.contiguous()

    def _fp8_prefill_gather_by_kernel(self, k_cache, v_cache, n_blocks: int) -> bool:
        """Whether ``_prefill_bf16_cache_for`` uses ``kernels/kv_gather.py`` (LNC=2 single-pass)."""
        if not fp8_prefill_kv_gather_kernel_enabled():
            return False
        if (
            self.num_kv_heads_per_rank != 1
            or self.dtype != torch.bfloat16
            or k_cache.dtype not in _FP8_DTYPES
            or v_cache.dtype not in _FP8_DTYPES
            or k_cache.dim() != 5
            or v_cache.dim() != 4
            or n_blocks <= 0
            or n_blocks % 2 != 0
        ):
            return False
        from vllm_neuron.utils.neuron_utils import can_run_kernel

        return can_run_kernel(k_cache)

    def _prefill_bf16_cache_for(
        self, k_cache, v_cache, block_table, *, prior_tokens=None, num_tokens: int = 0
    ):
        """``_prefill_bf16_cache`` for the blocks of ``block_table`` only.

        Returns (k, v, table): the BF16 copy of the gathered blocks and the table remapped
        to index them (entry i of the flattened table -> row i; negative entries stay
        negative, read as the first block would be by ``clamp``). Shapes are static (the
        table's size), so the graph traces the same for every request. Falls back to the
        whole pool when the table has at least as many entries as the pool has blocks.

        With ``VLLM_NEURON_ERGO_FP8_PREFILL_KV_GATHER_KERNEL=1``, fuses indirect gather,
        dequant, and K-unswizzle into one runtime-bounded LNC=2 NKI kernel pass over only
        the segment-aligned active blocks covering ``prior_tokens // dcp_size + num_tokens``.
        """
        n = block_table.numel()
        if not _FP8_PREFILL_GATHER or n >= k_cache.shape[0]:
            k, v = self._prefill_bf16_cache(k_cache, v_cache)
            return k, v, block_table
        flat = block_table.reshape(-1).to(torch.int64)
        if self._fp8_prefill_gather_by_kernel(k_cache, v_cache, n):
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
            from vllm_neuron.functional.attention.attention_segmented_cte import _get_cp_seg_size
            from vllm_neuron.utils.hardware_config import get_logical_nc_config

            from .kernels.kv_gather import ergo_fp8_prefill_kv_gather_kernel

            block_size = int(v_cache.shape[2])
            lnc = get_logical_nc_config()
            seg_size = _get_cp_seg_size(int(num_tokens)) if num_tokens > 0 else 0
            total_heads = int(getattr(self, "num_heads_per_rank", 1)) * int(self.dcp_size)
            # Only bound n_live_blocks below n when segmented_attention_cp will execute the
            # NKI kernel (which stops at active_block_offset + seg_size // block_size). When
            # the torch fallback would run (seg_size == 0 or total_heads % lnc != 0), gather
            # all n blocks so full-table bmm never reads uninitialized HBM.
            if (
                prior_tokens is not None
                and seg_size > 0
                and int(num_tokens) % seg_size == 0
                and total_heads % lnc == 0
            ):
                prior_local = (
                    prior_tokens.reshape(-1)[:1].reshape(1, 1).to(torch.int32) // int(self.dcp_size)
                ).clamp(min=0)
                num_q_chunks = max(1, int(num_tokens) // seg_size)
                max_prior_chunk = prior_local + (num_q_chunks - 1) * (seg_size // int(self.dcp_size))
                num_active_blks = seg_size // max(1, block_size)
                raw_blks = (max_prior_chunk // max(1, block_size)) + num_active_blks
                # +2 block cushion, rounded up to a multiple of lnc (even for LNC=2).
                live_blocks = (
                    ((raw_blks + 2 + lnc - 1) // lnc) * lnc
                ).clamp(min=min(n, max(lnc, num_active_blks)), max=n)
            else:
                live_blocks = torch.full((1, 1), n, dtype=torch.int32, device=flat.device)
            k, v = wrap_nki(ergo_fp8_prefill_kv_gather_kernel)[lnc](
                K_cache=k_cache,
                V_cache=v_cache,
                block_ids=flat.to(torch.int32).reshape(n, 1),
                n_live_blocks=live_blocks,
                inv_k_scale=1.0 / float(self.k_scale_float),
                inv_v_scale=1.0 / float(self.v_scale_float),
            )
            rows = torch.arange(n, dtype=torch.int64, device=flat.device)
            table = torch.where(flat < 0, flat, rows).reshape(block_table.shape)
            return k, v, table.to(block_table.dtype)
        ids = flat.clamp(min=0)
        # Exact multiples of _SAFE_GATHER_MAX_CHUNK (128) — such as 2,048 global blocks at
        # 524K context — lower with zero remainder tiles on neuronx-cc 2.29 (no [NCC_EBIR026])
        # and avoid splitting each layer's K/V gather into 16x index_select(128) + torch.cat
        # (~175 ms/chunk regression across 16 global layers). Non-multiples still route through
        # _safe_index_select_0.
        if n > 0 and n % _SAFE_GATHER_MAX_CHUNK == 0:
            k_g, v_g = k_cache.index_select(0, ids), v_cache.index_select(0, ids)
        else:
            k_g, v_g = _safe_index_select_0(k_cache, ids), _safe_index_select_0(v_cache, ids)
        k, v = self._prefill_bf16_cache(k_g, v_g)
        rows = torch.arange(n, dtype=torch.int64, device=flat.device)
        table = torch.where(flat < 0, flat, rows).reshape(block_table.shape)
        return k, v, table.to(block_table.dtype)

    def _dequant(self, cache, scale: float):
        if scale != 1.0:
            return (cache.to(torch.float32) / scale).to(self.dtype)
        return cache.to(self.dtype)

    @staticmethod
    def _as_rows(c):
        """[nb, heads, block // 2, D] bf16 carrier -> [nb, heads, block, D // 2] bf16.

        A same-dtype reshape (the bytes are position-major), done BEFORE any dtype
        view so that no reshape follows a width-changing bitcast.
        """
        nb, h, half, d = c.shape
        return c.view(nb, h, half * 2, d // 2)

    def set_kv_cache_scales(self, k_scale: float, v_scale: float, device) -> None:
        """Set every form of the K/V cache scales together.

        k_scale / v_scale multiply K / V before the FP8 cast (write side);
        k_scale_float / v_scale_float fold the inverse into softmax_scale and
        W_out (decode, sliding prefill); k_dequant / v_dequant are the [128, 1]
        dequant tensors segmented_attention_cp multiplies the cache by (global
        prefill), i.e. 1 / scale. Any loader of calibrated scales must use this
        method so the forms cannot disagree. Scales are rounded to BF16 first and every
        form is derived from the rounded value. W_out = o_proj_weight / v_scale is still
        rounded to BF16 per element unless v_scale is a power of two (decode path).
        """
        # The write-side multiplier is a BF16 tensor (the kernels take it in BF16), so it is
        # the value every other form must be derived from: with a scale BF16 cannot hold
        # (0.7), write and read would otherwise disagree by up to 2^-9 relative.
        k_scale = float(torch.tensor(k_scale, dtype=torch.bfloat16))
        v_scale = float(torch.tensor(v_scale, dtype=torch.bfloat16))
        self.k_scale = torch.full((1, 1), k_scale, dtype=torch.bfloat16, device=device)
        self.v_scale = torch.full((1, 1), v_scale, dtype=torch.bfloat16, device=device)
        self.k_scale_float, self.v_scale_float = float(k_scale), float(v_scale)
        self.k_dequant = torch.full((128, 1), 1.0 / k_scale, dtype=torch.float32, device=device)
        self.v_dequant = torch.full((128, 1), 1.0 / v_scale, dtype=torch.float32, device=device)

    def _setup_weight_loaders(self, nq: int, nkv: int):
        D, hpr, kvpr = self.head_dim, self.num_heads_per_rank, self.num_kv_heads_per_rank
        reps, perm = self.num_kv_replicas, _rope_perm(self.head_dim)

        def qkv(slices, rank):
            # wqkv rows: [Q heads 0..63 | K heads 0..7 | V heads 0..7], each 128 rows.
            w = slices[0]
            q0 = rank * hpr
            kv0 = (rank // reps) * kvpr if reps > 1 else rank * kvpr
            q = w[q0 * D : (q0 + hpr) * D, :]
            k = w[(nq + kv0) * D : (nq + kv0 + kvpr) * D, :]
            v = w[(nq + nkv + kv0) * D : (nq + nkv + kv0 + kvpr) * D, :]
            q = q.reshape(hpr, D, -1)[:, perm].reshape(hpr * D, -1)
            k = k.reshape(kvpr, D, -1)[:, perm].reshape(kvpr * D, -1)
            return torch.cat([q, k, v], dim=0).t().contiguous()

        def o_proj(slices, rank):
            # wo [H, nq*D]: this rank's heads are input columns.
            return slices[0][:, rank * hpr * D : (rank + 1) * hpr * D].t().contiguous()

        def qk_norm(slices, rank):
            return slices[0][:][perm].to(self.dtype)

        set_weight_loader(self.qkv_proj_weight, SafetensorsWeightLoader(transform=qkv))
        set_weight_loader(self.o_proj_weight, SafetensorsWeightLoader(transform=o_proj))
        set_weight_loader(self.q_norm_weight, SafetensorsWeightLoader(transform=qk_norm))
        set_weight_loader(self.k_norm_weight, SafetensorsWeightLoader(transform=qk_norm))

    # -- helpers --------------------------------------------------------------

    def _rope(self, position_embeddings):
        cos, sin = position_embeddings
        if self.sliding_window is None:  # global layer: no RoPE
            return torch.ones_like(cos), torch.zeros_like(sin)
        return cos, sin

    def _hoisted_write_index(self, md, slot_mapping, block_size: int):
        """The write indices of this step, computed once per KV cache group and shared by its layers.

        ``md`` is the metadata dict the runner hands to every layer of one KV cache group,
        so a bundle stored in it under a private key (as the DCP mask is stored in
        attn_metadata) is built by the first layer and reused by the other layers of the group.
        The key holds what the indices depend on besides the slot mapping.
        """
        view = getattr(self, "_kv_view", None)
        num_blocks = (self._k_store if view is not None else self.k_cache).shape[0]
        nkh = self.num_kv_heads_per_rank
        shared = md.get(_WRITE_INDEX_KEY)
        if shared is None:
            shared = md[_WRITE_INDEX_KEY] = {}
        key = (num_blocks, block_size, nkh)
        bundle = shared.get(key)
        if bundle is None:
            bundle = shared[key] = _decode_write_index(
                slot_mapping, block_size, num_blocks, nkh, slot_mapping.device
            )
        return bundle

    def _hoisted_slot_index(self, md, slot_mapping, block_size: int):
        """Cached ``(index, blocks, pos)`` for non-FP8 / prefill / verify KV writes, shared across layers of a group."""
        view = getattr(self, "_kv_view", None)
        num_blocks = (self._k_store if view is not None else self.k_cache).shape[0]
        nkh = self.num_kv_heads_per_rank
        shared = md.get(_SLOT_INDEX_KEY)
        if shared is None:
            shared = md[_SLOT_INDEX_KEY] = {}
        key = ("slot", num_blocks, block_size, nkh)
        held = shared.get(key)
        if held is None or held[0] is not slot_mapping:
            blocks, pos = paged_slot_indices(slot_mapping, block_size, num_blocks)
            heads = torch.arange(nkh, dtype=torch.long, device=slot_mapping.device).repeat_interleave(
                slot_mapping.shape[0]
            )
            index = (blocks.repeat(nkh), heads, pos.repeat(nkh))
            slot_i32 = torch.where(blocks > 0, blocks.to(torch.int32) * block_size + pos.to(torch.int32), -1)
            verify_slots = (
                torch.where((pos & 1) == 0, slot_i32, -1),
                torch.where((pos & 1) == 1, slot_i32, -1),
            )
            held = shared[key] = (slot_mapping, index, blocks, pos, slot_i32, verify_slots)
        return held

    def _decode_write(self, k_rows, v_rows, md, slot_mapping, block_size: int, S: int, fp8_kv: bool):
        """The cache write of a decode step (one token per request when S == 1)."""
        if _DIAG_SKIP_KV_WRITE and getattr(self, "sliding_window", None) is None:
            return  # timing experiment: no K or V write on a global layer (output is wrong)
        write_index = None
        slot_cache = None
        if _FP8_DECODE_HOIST_INDEX and fp8_kv:
            write_index = self._hoisted_write_index(md, slot_mapping, block_size)
        elif not fp8_kv and md is not None:
            slot_cache = self._hoisted_slot_index(md, slot_mapping, block_size)
        self._write_kv(
            k_rows, v_rows, slot_mapping, block_size, prescaled=fp8_kv, one_row_per_slot=(S == 1),
            write_index=write_index, slot_cache=slot_cache,
        )

    def _write_kv(
        self, k, v, slot_mapping, block_size: int, prescaled: bool = False, one_row_per_slot: bool = False,
        write_index=None, verify_rows: bool = False, slot_cache=None, prefill_rows: bool = False,
    ):
        """Write rows in head-major (head, token) order into the paged cache.

        one_row_per_slot: the caller guarantees one token per request (decode), so a
        packed K slot gets at most one live row and the one-pass K write is exact.
        verify_rows: the rows of a speculative verify step: several tokens of one request, so
        positions 2j and 2j + 1 of a packed K slot can both be in the step.
        write_index: the indices of this step from ``_decode_write_index`` (hoisted); None
        computes them here from slot_mapping.
        """
        nkh, D = self.num_kv_heads_per_rank, self.head_dim
        view = getattr(self, "_kv_view", None)  # (dtype, packed) of a carrier
        cache_dtype = view[0] if view is not None else self.k_cache.dtype
        if cache_dtype in _FP8_DTYPES and not prescaled:
            k_flat = (k.reshape(-1, D) * self.k_scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
            v_flat = (v.reshape(-1, D) * self.v_scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
        elif cache_dtype in _FP8_DTYPES and _FP8_DECODE_CLAMP and _FP8_DECODE_CLAMP_NARROW:
            k_flat = _clamp_rows_narrow(k.reshape(-1, D), FP8_CLAMP_MAX)
            v_flat = _clamp_rows_narrow(v.reshape(-1, D), FP8_CLAMP_MAX)
        elif cache_dtype in _FP8_DTYPES and _FP8_DECODE_CLAMP:
            # Prescaled rows (decode): no scale, but the same saturation. Through float32
            # so rows that come back as FP8 already are clamped by value, not by byte.
            k_flat = k.reshape(-1, D).float().clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
            v_flat = v.reshape(-1, D).float().clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
        else:
            k_flat, v_flat = k.reshape(-1, D), v.reshape(-1, D)
        blocks_1h = pos_1h = k_slot_i32 = k_verify_slots = None
        if write_index is not None:
            index = write_index["index"]
            if nkh == 1:
                blocks_1h, pos_1h = write_index["blocks"], write_index["positions"]
        elif slot_cache is not None:
            _, index, blocks_1h, pos_1h, k_slot_i32, k_verify_slots = slot_cache
        else:
            num_blocks = (self._k_store if view is not None else self.k_cache).shape[0]
            blocks_1h, pos_1h = paged_slot_indices(slot_mapping, block_size, num_blocks)
            heads = torch.arange(nkh, dtype=torch.long, device=k.device).repeat_interleave(
                slot_mapping.shape[0]
            )
            index = (blocks_1h.repeat(nkh), heads, pos_1h.repeat(nkh))
        if view is not None:
            self._write_kv_carrier(k_flat, v_flat, index, one_row_per_slot, write_index)
            return
        self.v_cache.index_put_(index, v_flat.to(self.v_cache.dtype))
        if self.fp8_packed:
            # A plain FP8 cache (FP8-only buffer, or VLLM_NEURON_FP8_KV_CARRIER=separate_fp8).
            # The one-pass write only gathers, selects and scatters, so it works on FP8
            # elements as on bytes.
            use_prefill_kernel = prefill_rows and _FP8_PREFILL_KV_WRITE_KERNEL
            if (one_row_per_slot or verify_rows or use_prefill_kernel) and self._k_write_by_kernel(k_flat, nkh):
                self._write_packed_k_kernel(
                    k_flat, slot_mapping, block_size,
                    per_lane=(verify_rows or use_prefill_kernel),
                    single_lane=use_prefill_kernel,
                    blocks=blocks_1h, pos=pos_1h, slot_i32=k_slot_i32, verify_slots=k_verify_slots,
                )
            elif one_row_per_slot and _FP8_DECODE_ONE_PASS and _FP8_DECODE_LANE_SCATTER:
                _write_packed_k_bytes_lane_scatter(
                    self.k_cache, k_flat.to(self.k_cache.dtype), *index, pre=write_index
                )
            elif one_row_per_slot and _FP8_DECODE_ONE_PASS and write_index is not None:
                _write_packed_k_bytes_one_pass_hoisted(
                    self.k_cache, k_flat.to(self.k_cache.dtype), write_index
                )
            elif one_row_per_slot and _FP8_DECODE_ONE_PASS:
                _write_packed_k_bytes_one_pass(self.k_cache, k_flat.to(self.k_cache.dtype), *index)
            else:
                _write_packed_k(self.k_cache, k_flat.to(self.k_cache.dtype), *index)
        else:
            self.k_cache.index_put_(index, k_flat.to(self.k_cache.dtype))

    def _k_write_by_kernel(self, k_flat, nkh: int) -> bool:
        """Whether the decode K write of this layer is ``kernels/kv_write.py`` (a device, one KV head, a plain FP8 pool).

        Written as torch ops the packed K write made the device compiler lay the K pool out again twice around the
        scatter; the kernel writes the pool as it is bound."""
        from vllm_neuron.utils.neuron_utils import can_run_kernel

        return (
            _KV_WRITE_KERNEL
            and getattr(self, "sliding_window", None) is None
            and nkh == 1
            and self.k_cache.dtype in _FP8_DTYPES
            and self.k_cache.dim() == 5
            and self.k_cache.shape[0] * self.k_cache.shape[2] * 2 < _KV_WRITE_MAX_SLOTS
            and can_run_kernel(k_flat)
        )

    def _write_packed_k_kernel(
        self, k_flat, slot_mapping, block_size: int, per_lane: bool = False,
        blocks=None, pos=None, slot_i32=None, verify_slots=None, single_lane: bool = False,
    ):
        """Write the K rows into their lanes of the packed pool, in place, through the kernel.

        One call takes rows of distinct slots: each row gathers its slot, replaces one lane and scatters the slot back, and
        the two cores of a pair share the rows, so two rows of one slot in a call could lose a byte lane. A plain decode
        step has one row per request. ``per_lane`` is for a verify or prefill step, where a request writes positions 2j
        and 2j + 1 together: the even positions go in a first call and the odd ones in a second, which gathers what the
        first wrote. With ``single_lane=True`` (opt-in prefill path), each parity pass runs its single-lane kernel."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        from .kernels.kv_write import (
            kv_write_packed_k_even_kernel,
            kv_write_packed_k_kernel,
            kv_write_packed_k_odd_kernel,
        )

        pool = self.k_cache
        if per_lane and verify_slots is not None:
            calls = verify_slots
        elif not per_lane and slot_i32 is not None:
            calls = (slot_i32,)
        else:
            if blocks is None or pos is None:
                blocks, pos = paged_slot_indices(slot_mapping, block_size, pool.shape[0])
            slot = torch.where(blocks > 0, blocks.to(torch.int32) * block_size + pos.to(torch.int32), -1)
            calls = [torch.where((pos & 1) == lane, slot, -1) for lane in (0, 1)] if per_lane else [slot]
        rows = k_flat.to(pool.dtype).view(torch.uint8)
        kernels = (
            (kv_write_packed_k_even_kernel, kv_write_packed_k_odd_kernel)
            if (per_lane and single_lane)
            else (kv_write_packed_k_kernel,) * len(calls)
        )
        for kernel_fn, part in zip(kernels, calls):
            wrap_nki(kernel_fn)[get_logical_nc_config()](
                K=pool, k_new=rows, slot=part.reshape(-1, 1).to(torch.int32)
            )

    def _write_kv_carrier(self, k_flat, v_flat, index, one_row_per_slot: bool = False, write_index=None):
        """Write into a carrier-bound FP8 cache (uint8 or BF16) at the carrier level.

        The cache is never reinterpreted as FP8 on the write path: only the new rows
        are (T x D bytes), bitcast to the BF16 words that hold them and index_put_
        onto the graph input, as a BF16 layer does. So the traced graph has no
        cache-sized dtype view around the write, and the mutated input stays the
        bf16 tensor the runner bound.
        """
        dtype, packed = self._kv_view
        if self._k_store.dtype == torch.uint8:
            # uint8 carrier: the new rows are bitcast to uint8 (same width) and written
            # onto the graph input as it is bound; the cache is never viewed.
            self._v_store.index_put_(index, v_flat.to(dtype).view(torch.uint8))
            if packed:
                one_pass = one_row_per_slot and _FP8_DECODE_ONE_PASS
                if one_pass and _FP8_DECODE_LANE_SCATTER:
                    _write_packed_k_bytes_lane_scatter(
                        self._k_store, k_flat.to(dtype).view(torch.uint8), *index, pre=write_index
                    )
                    return
                if one_pass and write_index is not None:
                    _write_packed_k_bytes_one_pass_hoisted(
                        self._k_store, k_flat.to(dtype).view(torch.uint8), write_index
                    )
                    return
                write = _write_packed_k_bytes_one_pass if one_pass else _write_packed_k_bytes
                write(self._k_store, k_flat.to(dtype).view(torch.uint8), *index)
            else:
                self._k_store.index_put_(index, k_flat.to(dtype).view(torch.uint8))
            return
        self._as_rows(self._v_store).index_put_(index, v_flat.to(dtype).view(torch.bfloat16))
        if packed:
            _write_packed_k_words(self._k_store, k_flat.to(dtype), *index)
        else:
            self._as_rows(self._k_store).index_put_(
                index, k_flat.to(dtype).view(torch.bfloat16)
            )

    # -- forward --------------------------------------------------------------

    def forward(self, hidden_states, positions, position_embeddings, attn_metadata, is_decode):
        if is_decode:
            return self.forward_decode(hidden_states, positions, position_embeddings, attn_metadata)
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def forward_prefill(self, hidden_states, position_embeddings, attn_metadata):
        md = attn_metadata[self.layer_name]
        if md.get("prefill_query_lens") is not None and self.sliding_window and self.num_kv_heads_per_rank != 1:
            raise RuntimeError("a packed prefill chunk needs one KV head per core in the sliding-window layers")
        tokens = hidden_states.shape[0]
        cos, sin = self._rope(position_embeddings)

        qkv = NF.qkv_proj(
            hidden=hidden_states.to(self.dtype).unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
            num_q_heads=self.num_heads_per_rank,
            num_kv_heads=self.num_kv_heads_per_rank,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.eps,
            qk_norm_pre_rope_q_gamma=self.q_norm_weight.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_norm_weight.view(1, -1),
            use_dma_transpose=not _PREFILL_QKV_PE_TRANSPOSE,
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split, dim=-1)
        q = q.view(tokens, self.num_heads_per_rank, self.head_dim).transpose(0, 1)
        k = k.view(tokens, self.num_kv_heads_per_rank, self.head_dim).transpose(0, 1)
        v = v.view(tokens, self.num_kv_heads_per_rank, self.head_dim).transpose(0, 1)

        slot_cache = ErgoAttention._hoisted_slot_index(self, md, md["slot_mapping"], md["block_size"])
        self._write_kv(k, v, md["slot_mapping"], md["block_size"], slot_cache=slot_cache, prefill_rows=True)

        kv_segment_size = md.get("kv_segment_size")
        if self.dcp_size > 1:
            # Non-owned tokens were written to the null block (slot mapping);
            # attend gathered Q heads to the local token shard, LSE-merge.
            prior = md.get("cached_seq_len")
            if self.fp8_packed and (self.k_dequant is None or self.v_dequant is None):
                raise RuntimeError(
                    "packed FP8 KV cache without dequant scales; set them with set_kv_cache_scales"
                )
            if prefill_global_flat() and self._flat_prefill_fits(md, tokens):
                out = self._flat_prefill_out(q, md, prior, tokens)
                return self._prefill_o_proj(out)
            if md.get("prefill_query_lens") is not None:
                raise RuntimeError(
                    "a packed prefill chunk (VLLM_NEURON_PREFILL_PACK) needs the flat prefill path of the global "
                    "layers: set VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT=1 and keep the request tables within the flat "
                    "key buffer"
                )
            k_cache, v_cache, fp8_packed = self.k_cache, self.v_cache, self.fp8_packed
            block_tables = md["block_table_tensor"]
            if fp8_packed and _FP8_PREFILL_BF16:
                k_cache, v_cache, block_tables = self._prefill_bf16_cache_for(
                    k_cache, v_cache, block_tables, prior_tokens=prior, num_tokens=tokens
                )
                fp8_packed = False
            out = NF.segmented_attention_cp(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                block_tables=block_tables,
                prior_tokens=prior // self.dcp_size if prior is not None else None,
                block_size=md["block_size"],
                cp_rank=self.dcp_group.rank_in_group_tensor.reshape(1, 1).to(torch.int32),
                cp_world_size=self.dcp_size,
                cp_kv_cache_interleave_size=md["block_size"],
                cp_group=self.dcp_group,
                scale=self.scaling,
                tp_q=True,
                tp_out=True,
                fp8_packed=fp8_packed,
                k_scale=self.k_dequant if fp8_packed else None,
                v_scale=self.v_dequant if fp8_packed else None,
            )
        elif md.get("prefill_query_lens") is not None and self.sliding_window:
            # a packed chunk: the rows of several requests, each over the blocks of its own window
            if self.fp8_packed:
                raise RuntimeError("a packed prefill chunk needs a BF16 cache in the sliding-window layers")
            out = _prefill_flat.flat_window_prefill(
                q, self.k_cache, self.v_cache, md["block_table_tensor"], md["prefill_prior_tokens"],
                md["prefill_query_lens"], md["block_size"], self.sliding_window, self.scaling / self.k_scale_float,
            )
            if self.v_scale_float != 1.0:
                out = out / self.v_scale_float
        elif kv_segment_size:
            out = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=md["block_table_tensor"],
                prior_tokens=md.get("cached_seq_len"),
                block_size=md["block_size"],
                kv_segment_size=kv_segment_size,
                scale=self.scaling / self.k_scale_float,
                sliding_window=self.sliding_window,
                tp_q=True,
                tp_out=True,
                fp8_packed=self.fp8_packed,
            )
            if self.v_scale_float != 1.0:
                out = out / self.v_scale_float
        else:
            k = k.repeat_interleave(self.num_kv_groups, dim=0)
            v = v.repeat_interleave(self.num_kv_groups, dim=0)
            out = NF.flash_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v,
                scale=self.scaling,
                sliding_window=self.sliding_window,
                tp_q=False,
                tp_out=True,
            )

        return self._prefill_o_proj(out)

    def _prefill_o_proj(self, out):
        if _OPROJ_FP32_OUT and self.world_size > 1 and _reduce.fp32_reduce(False):
            out32 = NF.o_proj(out.unsqueeze(0), self.o_proj_weight, None, output_dtype=torch.float32).squeeze(0)
            out_dt = torch.float32 if getattr(self, "fp32_collectives", False) else out.dtype
            return _reduce.reduce_scatter_f32(self.tp_group, out32, out_dt, dim=0)
        out = NF.o_proj(out.unsqueeze(0), self.o_proj_weight, None).squeeze(0)
        if self.world_size > 1:
            if getattr(self, "fp32_collectives", False):
                out = out.float()
            out = _reduce.reduce_scatter(self.tp_group, out, is_decode=False, dim=0)
        return out

    def _flat_prefill_fits(self, md, tokens) -> bool:
        """Whether the flat key buffer of this chunk fits the library kernel (shapes are static).

        The gathered query heads map to the KV heads by blocks, which holds for one KV head per core (the served
        layout); any other layout keeps the segmented kernel."""
        if self.num_kv_heads_per_rank != 1:
            return False
        tables = md["block_table_tensor"]
        n = md["prefill_query_lens"].shape[0] if md.get("prefill_query_lens") is not None else 1
        return _prefill_flat.eligible(n, tables.shape[1], md["block_size"], self.num_heads_per_rank * self.dcp_size)

    def _flat_prefill_out(self, q, md, prior, tokens):
        """Global-layer prefill attention over a flat key buffer (``prefill_flat.py``); ``q`` [Nh, S, D].

        One request per chunk unless the metadata carries ``prefill_query_lens`` ([R] rows per request, in
        order; ``block_table_tensor`` [R, NB] and ``cached_seq_len`` [R] then hold one entry per request).
        """
        if self.fp8_packed and (self.k_dequant is None or self.v_dequant is None):
            raise RuntimeError("packed FP8 KV cache without dequant scales; set them with set_kv_cache_scales")
        tables = md["block_table_tensor"]
        q_lens = md.get("prefill_query_lens")
        if q_lens is None:
            tables = tables[:1]
            q_lens = torch.full((1,), tokens, dtype=torch.int64, device=q.device)
            prior = torch.zeros(1, dtype=torch.int64, device=q.device) if prior is None else prior.reshape(-1)[:1]
        else:
            prior = md.get("prefill_prior_tokens")
            if prior is None:
                prior = torch.zeros_like(q_lens)
        return _prefill_flat.flat_global_prefill(
            q, self.k_cache, self.v_cache, tables, prior, q_lens, md["block_size"],
            self.dcp_group.rank_in_group_tensor, self.dcp_size, self.dcp_group, self.scaling,
            to_bf16=self._prefill_bf16_cache if self.fp8_packed else None,
        )

    def _dcp_decode_mask(self, positions, attn_metadata, B, S, block_size, s_prior):
        """Prior-slot mask for this rank's interleaved token shard; shared by
        all global layers of a step (same positions and table geometry)."""
        mask = attn_metadata.get(_DCP_MASK_KEY)
        if mask is not None:
            return mask
        local_filled, owner = _dcp_row_state(positions, B, S, block_size, self.dcp_size, self.dcp_group)
        mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, B * S).to(torch.float32),
            bs=B,
            q_head=self.num_heads_per_rank * self.dcp_size,
            s_active=S,
            s_prior=s_prior,
            start_pos=None,
            block_len=block_size,
            local_filled_slots=local_filled,
            dcp_active_mask=owner,
        )
        attn_metadata[_DCP_MASK_KEY] = mask
        return mask

    def _dcp_flat_state(self, positions, attn_metadata, B, S, block_size):
        """Inputs of the flat decode graph, shared by all global layers of a step: the rows' filled slots, the owner
        gate, and the loop bound ``max_context_len`` (int32 [1]).

        The bound is the same on every rank: the slots the longest row would fill if its block ended on this
        rank's last block. It never falls below a rank's real fill, so no row loses a key."""
        state = attn_metadata.get(_DCP_FLAT_KEY)
        if state is not None:
            return state
        local_filled, owner = _dcp_row_state(positions, B, S, block_size, self.dcp_size, self.dcp_group)
        vblock = block_size * self.dcp_size
        if vblock > 0 and (vblock & (vblock - 1)) == 0:
            v_shift = vblock.bit_length() - 1
            n_int = positions.view(B, S)[:, 0:1].to(torch.int32).clamp(min=0)
            bound = (((n_int + (vblock - 1)) >> v_shift) * block_size).max()
        else:
            n = positions.view(B, S)[:, 0:1].to(torch.float32)
            bound = (torch.div(n + (vblock - 1), vblock, rounding_mode="trunc") * block_size).max()
        state = (local_filled, owner, bound.to(torch.int32).view(1))
        attn_metadata[_DCP_FLAT_KEY] = state
        return state

    def _dcp_verify_masks(
        self,
        positions,
        attn_metadata,
        chunks,
        B,
        S,
        block_size,
        s_prior,
        valid=None,
        chunk_s_priors=None,
        tier_tag_len=None,
    ):
        """Masks of a verify block of S tokens per request, one per kernel call (``chunks`` requests each).

        Same ownership rule as ``_dcp_decode_mask``, per query token instead of per row: query j of request b sits at
        position n + j, reads this rank's slots below ``local_filled[b, j]`` and gates its own active token by
        ``owner[b, j]``. When ``valid`` ([B, S] float32, 1.0 live / 0.0 padded lane) is provided, padded lanes have
        ``local_filled = 0`` and ``owner = 0`` so they attend only to the finite sink logit. When ``chunk_s_priors``
        gives per-chunk local slot widths (``VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED=1``), a chunk with width 0
        produces ``None`` (skipped) and narrower chunks generate proportionally smaller masks. Shared by all global
        layers of a step.
        """
        tier_tag = "" if chunk_s_priors is None else ("_t_" + "_".join(map(str, chunk_s_priors)))
        if tier_tag_len is not None:
            tier_tag += f"_p{tier_tag_len}"
        key = f"{_DCP_MASK_KEY}_block_{S}_" + "_".join(map(str, chunks)) + ("_v" if valid is not None else "") + tier_tag
        cached = attn_metadata.get(key)
        if cached is not None:
            return cached
        W = self.dcp_size
        R = self.dcp_group.rank_in_group_tensor.to(torch.float32)
        vblock = block_size * W
        if (
            block_size > 0
            and (block_size & (block_size - 1)) == 0
            and W > 0
            and (W & (W - 1)) == 0
        ):
            pos_int = positions.view(B, S).to(torch.int32).clamp(min=0)
            b_shift = block_size.bit_length() - 1
            v_shift = vblock.bit_length() - 1
            full = (pos_int >> v_shift).to(torch.float32)
            rem = (pos_int & (vblock - 1)).to(torch.float32)
            local_filled = full * block_size + torch.clamp(rem - R * block_size, min=0, max=block_size)
            owner = (((pos_int >> b_shift) & (W - 1)).to(torch.float32) == R).float()
        else:
            pos = positions.view(B, S).to(torch.float32)
            full = torch.div(pos, vblock, rounding_mode="trunc")
            rem = pos - full * vblock
            local_filled = full * block_size + torch.clamp(rem - R * block_size, min=0, max=block_size)
            owner = (torch.div(rem, block_size, rounding_mode="trunc") % W == R).float()
        if valid is not None:
            v = valid.to(torch.float32).view(B, S)
            local_filled = local_filled * v
            owner = owner * v
        masks, i = [], 0
        for c, n in enumerate(chunks):
            sp_c = s_prior if chunk_s_priors is None else int(chunk_s_priors[c])
            if sp_c <= 0:
                masks.append(None)
                i += n
                continue
            masks.append(
                NF.gen_dcp_verify_mask(
                    local_filled[i : i + n],
                    owner[i : i + n],
                    bs=n,
                    q_head=self.num_heads_per_rank * W,
                    s_active=S,
                    s_prior=sp_c,
                    block_len=block_size,
                )
            )
            i += n
        attn_metadata[key] = masks
        return masks

    def _write_block_kv(self, hidden_states, slot_mapping, block_size, position_embeddings=None):
        """K/V of every token of a verify block, written before any row reads.

        Same maths as the decode kernel's K/V: projection, the per-head RMSNorm of K in fp32, and for a
        sliding-window layer the rotation of K (``position_embeddings``, the half-split cos/sin of each row's
        position; a global layer has no RoPE). Under DCP the slot mapping sends a token to the null block on every
        rank but its owner.
        """
        assert self.sliding_window is None or position_embeddings is not None, (
            "a sliding-window layer rotates K: it needs the rows' cos/sin"
        )
        q, kv = self.q_size, self.kv_size
        x = hidden_states.to(self.dtype)
        # Single fused KV projection avoids two separate strided column-slice matmuls
        # (and their GpSimd overhead) on every verify layer.
        kv_out = x @ self.qkv_proj_weight[:, q:]
        k, v = kv_out.split(kv, dim=-1)
        k32 = k.float()
        k32 = k32 * torch.rsqrt(k32.pow(2).mean(-1, keepdim=True) + self.eps)
        k32 = k32 * self.k_norm_weight.float().view(-1)
        if self.sliding_window is not None:
            cos, sin = (t.float() for t in position_embeddings)
            half = self.head_dim // 2
            k32 = k32.view(-1, self.num_kv_heads_per_rank, self.head_dim)
            c, sn = cos[:, None, :], sin[:, None, :]
            rot = torch.cat((-k32[..., half:], k32[..., :half]), dim=-1)
            k32 = (k32 * c + rot * sn).reshape(-1, self.kv_size)
        k = k32.to(self.dtype)
        self._write_kv(k, v, slot_mapping, block_size, verify_rows=True)

    def forward_decode(self, hidden_states, positions, position_embeddings, attn_metadata):
        md = attn_metadata[self.layer_name]
        slot_mapping = md["slot_mapping"]
        block_size = md["block_size"]
        block_table = md["block_table_tensor"]
        # VLLM_NEURON_DSPARK_ROWS: the step is a flat run of rows, request after request, each request with its own
        # number of tokens (see vllm_neuron/vllm/spec_decode/dspark_rows.py); ``verify_row_req`` names the request
        # slot of each row.
        row_req = md.get("verify_row_req")
        orig_B = B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        swa_off = md.get("swa_kv_pos_offset")
        block_src = md.get("verify_block_src")
        block_valid = md.get("verify_block_valid")
        block_dst = md.get("verify_block_dst")
        block_req = md.get("verify_block_req")
        has_block_tensors = (
            row_req is not None
            and block_src is not None
            and block_valid is not None
            and block_dst is not None
            and block_valid.shape[1] <= _BLOCK_VERIFY_MAX_S
            and block_valid.shape[0] < tokens
        )
        block_rows_global = (
            has_block_tensors
            and verify_block_rows_enabled()
            and self.dcp_size >= _BLOCK_VERIFY_MIN_DCP
        )
        block_rows_swa = (
            has_block_tensors
            and verify_block_swa_enabled()
            and self.sliding_window is not None
            and self.dcp_size == 1
        )
        block_rows = block_rows_global or block_rows_swa
        if row_req is not None and not block_rows:  # every row is a one-token row with its request's table (and window offset)
            row_idx = row_req.to(torch.int64)
            block_table = self._verify_rows_table(attn_metadata, block_table, 1, row_req)
            if swa_off is not None:
                swa_off = _safe_index_select_0(swa_off, row_idx)
            B = tokens
        if block_rows:
            if block_req is not None:
                req_idx = block_req.to(torch.int64)
                block_table = _safe_index_select_0(block_table, req_idx)
                if swa_off is not None:
                    swa_off = _safe_index_select_0(swa_off, req_idx)
            B, S = int(block_valid.shape[0]), int(block_valid.shape[1])
        else:
            S = tokens // B
            assert tokens == B * S
        if self.fp8_packed and self.dcp_size == 1:
            # Sliding-window layers: the trimmed table (768 tokens) is too narrow
            # for the packed FP8 kernel. Global (DCP) layers use the 64K/256K
            # decode_context_length_buckets, which are viable; widening them would
            # also have to widen the shared DCP decode mask, so it is not done here.
            block_table = _widen_block_table_for_packed_fp8(
                block_table, block_size, self.num_heads_per_rank, S
            )
        half_d = self.head_dim // 2

        # DCP keeps one active token per decode row: its prior-slot mask and its
        # owner gate are per row. A speculative verify block (S > 1 tokens per
        # request) therefore runs as B * S rows of one token, each with its own
        # position and its request's block table. All rows' K/V go to the cache
        # first, so row j reads rows 0..j-1 of its block as prior tokens.
        #
        # K01: with VLLM_NEURON_ERGO_VERIFY_ATTN=block the block stays B requests of S tokens (S <= 8): one call
        # reads each request's KV once and merges once, instead of S times. With
        # VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=1, ragged VLLM_NEURON_DSPARK_ROWS steps pack each request's tokens into
        # fixed [M, S] blocks (masked on unused lanes) with the same single-pass KV read and merge. The block's K/V
        # are still written first, so a later token reads the earlier ones from the cache exactly as a row does.
        verify = (self.dcp_size > 1 and S > 1) or row_req is not None
        block = block_rows or (
            verify
            and row_req is None
            and verify_attn_mode() == "block"
            and S <= _BLOCK_VERIFY_MAX_S
            and self.dcp_size >= _BLOCK_VERIFY_MIN_DCP
        )
        rows = verify and not block
        # On SWA grouped-block verify when every request fits in one block (B == orig_B,
        # i.e. K < block_s), skip _write_block_kv and write K_new/V_new returned by
        # attention_decode once via block_dst (eliminates 48x redundant W_kv + K-norm + RoPE).
        # When K >= block_s (B > orig_B, 2 blocks/req), keep pre-write so block 2 reads block 1.
        swa_single_pass = block_rows_swa and (B == orig_B)
        pre_write_kv = verify and not swa_single_pass
        if pre_write_kv:
            self._write_block_kv(hidden_states, slot_mapping, block_size, position_embeddings if row_req is not None else None)
        if rows and S > 1:
            block_table = self._verify_rows_table(attn_metadata, block_table, S)
            B, S = B * S, 1

        if block_rows:
            src_idx = block_src.to(torch.int64)
            if self.sliding_window is None:
                cos_k = torch.ones((half_d, B, S), dtype=self.dtype, device=hidden_states.device)
                sin_k = torch.zeros((half_d, B, S), dtype=self.dtype, device=hidden_states.device)
            else:
                cos, sin = self._rope(position_embeddings)
                cos_k = _safe_index_select_0(cos, src_idx)[:, :half_d].view(B, S, half_d).permute(2, 0, 1).contiguous().to(self.dtype)
                sin_k = _safe_index_select_0(sin, src_idx)[:, :half_d].view(B, S, half_d).permute(2, 0, 1).contiguous().to(self.dtype)
            pos_src = _safe_index_select_0(positions, src_idx)
            if block_rows_swa:
                # Set unused lanes' position to lane 0 (the block's anchor position) so
                # attention_decode's min_pos = pos_ids.min(dim=1) equals the exact anchor
                # position and never masks out prior tokens < anchor.
                pos_blk = pos_src.view(B, S)
                pos_blk = torch.where(block_valid > 0, pos_blk, pos_blk[:, 0:1])
                pos_src = pos_blk.reshape(-1)
        else:
            cos, sin = self._rope(position_embeddings)
            cos_k = cos[:, :half_d].view(B, S, half_d).permute(2, 0, 1).contiguous().to(self.dtype)
            sin_k = sin[:, :half_d].view(B, S, half_d).permute(2, 0, 1).contiguous().to(self.dtype)
            pos_src = positions

        pos_ids = pos_src.view(1, B * S)
        start_pos = None
        if self.sliding_window is not None:
            # The runner trimmed this layer's block table to the window and
            # gives the per-sequence offset of the first kept block.
            off = swa_off
            if off is not None:
                pos_ids = pos_ids - off.view(B, 1).expand(B, S).reshape(1, B * S)
                pos_ids = torch.clamp(pos_ids, min=0)
            start_pos = torch.clamp(pos_ids - self.sliding_window + 1, min=0)
        pos_k = pos_ids.view(B, S).to(torch.float32)
        swa_k = start_pos.view(B, S).to(torch.float32) if start_pos is not None else None
        mask = sink = None
        s_prior = block_table.shape[1] * block_size
        # Verify rows can outgrow one kernel batch tile (see dcp_row_chunks): run them in row chunks.
        # Every row only reads the cache here (update_cache=False, the block's K/V are already written), so the
        # chunks are independent and their outputs ([rows, hidden] each) concatenate in row order. A block of
        # S tokens per request is chunked by requests with the same rule (s_active = S).
        chunks = [B]
        if rows or block:
            chunks = dcp_row_chunks(B, self.num_heads_per_rank * self.dcp_size, s_prior, s_active=S)
        chunk_s_priors: tuple[int, ...] | None = None
        tier_tag_len: int | None = None
        if block_rows_global and verify_block_tiered_enabled():
            raw_widths = md.get("verify_chunk_widths")
            tier_tag = md.get("verify_tier_tag")
            if tier_tag is not None:
                # Read the 1D shape so TorchDynamo (including portable guard filter) records
                # a tensor-shape guard distinguishing each tier profile.
                tier_tag_len = int(tier_tag.shape[0])
            if raw_widths is not None:
                # Match the tiered chunk width (4 or 8 blocks/call) when dcp_row_chunks
                # permits it (never exceeding dcp_row_chunks's SBUF-safe batch tile limit).
                n_w = len(raw_widths)
                if n_w > 0 and B % n_w == 0:
                    chunk_sz = B // n_w
                    if (
                        chunk_sz in (4, 8)
                        and n_w >= len(chunks)
                        and all(c >= chunk_sz for c in chunks)
                        and _kernel_call_fits_one_tile(
                            chunk_sz,
                            self.num_heads_per_rank * self.dcp_size,
                            s_prior,
                            s_active=S,
                        )
                    ):
                        chunks = [chunk_sz] * n_w
                if len(raw_widths) == len(chunks):
                    align = max(block_size, 128)
                    chunk_s_priors = tuple(
                        0
                        if int(w) <= 0
                        else min(s_prior, (((int(w) // self.dcp_size) + align - 1) // align) * align)
                        for w in raw_widths
                    )
        masks = None
        owner_k = ctx_bound = None
        # VLLM_NEURON_ERGO_DECODE_FLAT: a one-token row (plain decode, or a verify block run as rows) reads the full-width
        # table with the prior mask built on the chip from its own filled-slot count, and the flash loop stops after the
        # tiles the longest row fills. The graph no longer depends on the context bucket.
        flat = self.dcp_size > 1 and S == 1 and not block and decode_flat()
        if self.dcp_size > 1:
            assert S == 1 or block, "DCP decode takes one token per row"
            if block:
                masks = self._dcp_verify_masks(
                    pos_src, attn_metadata, chunks, B, S, block_size, s_prior,
                    valid=block_valid if block_rows else None,
                    chunk_s_priors=chunk_s_priors,
                    tier_tag_len=tier_tag_len,
                )
            elif flat:
                pos_k, owner_k, bound = self._dcp_flat_state(positions, attn_metadata, B, S, block_size)
                if s_prior > _FLASH_ROUND_SLOTS and s_prior % _FLASH_ROUND_SLOTS == 0:
                    ctx_bound = bound
                    heads = self.num_heads_per_rank * self.dcp_size
                    if max(chunks) * heads >= _BOUND_Q_ROWS_LIMIT:
                        # The kernel's loop bound gives NaN once a call holds 128 query rows (see the note at the constant):
                        # split into the largest even chunks <= _BOUND_CALL_ROWS that stay below _BOUND_Q_ROWS_LIMIT.
                        step = min(_BOUND_CALL_ROWS, max(1, (_BOUND_Q_ROWS_LIMIT - 1) // heads))
                        if step >= 2 and step % 2 == 1:
                            step -= 1
                        chunks = [step] * (B // step) + ([B % step] if B % step else [])
            else:
                mask = self._dcp_decode_mask(positions, attn_metadata, B, S, block_size, s_prior)
            if not flat:
                pos_k = None  # the full mask replaces on-chip mask generation
            # A rank can hold no keys yet (fewer than block * (dcp - 1) tokens):
            # its softmax max is -inf and the merge turns that into NaN. A sink
            # logit of -1e4 gives every rank a finite max and adds exp(-1e4 - m)
            # = 0 (fp32) to every real sum, so it changes nothing else.
            sink = torch.full(
                (self.num_heads_per_rank * self.dcp_size, 1), -1e4,
                dtype=self.dtype, device=hidden_states.device,
            )

        view = getattr(self, "_kv_view", None)
        fp8_kv = (view[0] if view is not None else self.k_cache.dtype) in _FP8_DTYPES
        # One KV head per core: drop the head dim (packed K is one dim higher).
        assert self.num_kv_heads_per_rank == 1, "decode path assumes 1 KV head per core"

        # The pools keep their head dim: the library kernel drops it inside. Dropped here, the view is one value that all
        # calls of the step read, and once a batch runs in several calls (the loop bound: calls of 8 rows) the device
        # compiler materialised it as a copy of the whole pool.
        k_cache, v_cache = self.k_cache, self.v_cache
        x_in = _safe_index_select_0(hidden_states, src_idx) if block_rows else hidden_states
        x3 = x_in.to(self.dtype).view(B, S, hidden)
        table = block_table.to(torch.int32)
        if len(chunks) == 1:  # one call, unsliced: the plain decode graph stays as it was
            out, K_new, V_new = self._attention_decode_call(
                x3, cos_k, sin_k, table, masks[0] if masks else mask, pos_k, swa_k, sink, k_cache, v_cache, fp8_kv,
                owner_k, ctx_bound,
            )
        else:
            outs, ks, vs, i = [], [], [], 0
            for c, n in enumerate(chunks):
                j = i + n
                sp_c = None if chunk_s_priors is None else chunk_s_priors[c]
                if sp_c == 0:
                    # VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED: all-padding chunk (0 live requests);
                    # skip attention kernel + DCP collectives completely.
                    outs.append(x3[i:j].new_zeros(n * S, hidden))
                    i = j
                    continue
                table_c = (
                    table[i:j, : sp_c // block_size].contiguous()
                    if (sp_c is not None and sp_c < s_prior)
                    else table[i:j]
                )
                part, k_part, v_part = self._attention_decode_call(
                    x3[i:j], cos_k[:, i:j], sin_k[:, i:j], table_c,
                    masks[c] if masks else (None if mask is None else mask[:, i:j]),
                    None if pos_k is None else pos_k[i:j],
                    None if swa_k is None else swa_k[i:j],
                    sink, k_cache, v_cache, fp8_kv,
                    None if owner_k is None else owner_k[i:j], ctx_bound,
                )
                outs.append(part)
                ks.append(k_part)
                vs.append(v_part)
                i = j
            out = torch.cat(outs, dim=0)
            if not pre_write_kv:  # plain decode in chunks or single-pass SWA verify
                K_new, V_new = torch.cat(ks, dim=1), torch.cat(vs, dim=0)
        if block_rows:
            dst_idx = block_dst.to(torch.int64)
            out = _safe_index_select_0(out, dst_idx)
            valid_mask = md.get("verify_row_valid_mask")
            if valid_mask is not None:
                out = torch.where(valid_mask.unsqueeze(-1), out, torch.zeros_like(out))
        if swa_single_pass:
            # Single-pass SWA KV write: gather active K_new/V_new back to flat row order
            # via block_dst (padding rows point to null block 0 via slot_mapping).
            # K_new/V_new from _attention_decode_call are already prescaled when fp8_kv=True.
            k_rows = _safe_index_select_0(K_new.permute(1, 2, 0).reshape(B * S, self.head_dim), dst_idx)
            v_rows = _safe_index_select_0(V_new.reshape(B * S, self.head_dim), dst_idx)
            self._write_kv(k_rows, v_rows, slot_mapping, block_size, prescaled=fp8_kv, verify_rows=True)
        elif not verify:  # a verify block already wrote its K/V before the read
            # New tokens: K_new [D, B, S], V_new [B, 1, S, D] -> rows in (b, s) order.
            k_rows = K_new.permute(1, 2, 0).reshape(B * S, self.head_dim)
            v_rows = V_new.reshape(B * S, self.head_dim)
            self._decode_write(k_rows, v_rows, md, slot_mapping, block_size, S, fp8_kv)
        if self.world_size > 1:
            if getattr(self, "fp32_collectives", False):
                out = out.float()
            out = _reduce.all_reduce(self.tp_group, out, is_decode=True)
        return out

    def _verify_rows_table(self, attn_metadata, block_table, S: int, row_req=None):
        """Block table of a verify step's one-token rows: each request's table once for each of its ``S`` rows, or,
        with ``row_req`` (VLLM_NEURON_DSPARK_ROWS: the request slot of each row), the table of each row's request."""
        if row_req is not None:
            return _safe_index_select_0(block_table, row_req.to(torch.int64))
        return block_table.repeat_interleave(S, dim=0)

    def _attention_decode_call(
        self, x, cos_k, sin_k, block_table, mask, pos_k, swa_k, sink, k_cache, v_cache, fp8_kv,
        owner=None, ctx_bound=None,
    ):
        """One fused decode-attention kernel call (QKV projection, attention, output projection) over x's rows.

        ``owner`` and ``ctx_bound`` belong to the flat decode graph (mask on the chip from ``pos_k``): the rows'
        owner gate and the loop bound."""
        return NF.attention_decode(
            X=x,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.eps,
            rmsnorm_QK_pre_rope_W_Q=self.q_norm_weight.view(1, -1),
            rmsnorm_QK_pre_rope_W_K=self.k_norm_weight.view(1, -1),
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_k,
            sin=sin_k,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table,
            K_cache=k_cache,
            V_cache=v_cache,
            attention_mask=mask,
            pos_ids=pos_k,
            swa_start_pos_ids=swa_k,
            softmax_scale=self.scaling / self.k_scale_float,
            sink=sink,
            update_cache=False,
            W_out=self.o_proj_weight / self.v_scale_float,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=self.k_scale if fp8_kv else None,
            v_scale=self.v_scale if fp8_kv else None,
            fp8_packed=self.fp8_packed,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
            dcp_size=self.dcp_size,
            dcp_group=self.dcp_group,
            dcp_active_owner=owner,
            fp8_fused_mask_allowed=owner is not None,
            max_context_len=ctx_bound,
        )
