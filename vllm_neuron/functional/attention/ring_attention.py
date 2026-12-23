# SPDX-License-Identifier: Apache-2.0
"""NKI kernel for the DSpark drafter's attention over its per-request KV ring.

The drafter (``vllm_neuron/model/qwen3/dspark_model.py``) keeps its K/V in a ring
``[slots + 1, R, kv_heads, head_dim]`` per layer and reads, for each request, the
ring rows of that request's slot. This kernel reads those rows in place (one
request, one 512-position tile at a time, straight from the ring buffer), runs an
online softmax in FP32, and writes the attention output of the request's query
block. It replaces the torch path that gathers the whole ring of every request
(``index_select``), upcasts it to FP32 and builds ``[B, kv_heads, g, N, R]`` scores.

Precision. Ring K/V and the queries are BF16 as stored; the scores, the softmax
statistics and the output accumulator are FP32 (the torch path computes the
whole attention in FP32 on the same BF16 inputs). The probabilities are rounded
to BF16 for the P V matmul, as in a standard flash-attention kernel; the PSUM
accumulation is FP32. Nothing is quantized below BF16.

Layout of one call (per rank; ``M = g * N`` query rows of a kv head, ``M <= 128``):

* ``q [B, NKV, M, D]`` BF16, rows ordered ``(q head of the group, block row)``.
* ``k_ring, v_ring [S1, R, NKV, D]`` BF16, the ring buffers themselves.
* ``mask [B, N, W]`` BF16 additive bias, 0 where the key is visible and -1e30
  where it is not. ``W = ceil(R / 512) * 512``. Column ``c`` of tile ``t`` is ring
  row ``min(t * 512, R - 512) + c % 512``; when ``R`` is not a multiple of 512 the last tile is
  shifted back to end at row ``R``, and the columns of it that the tile before already
  covered are -1e30 (see :func:`build_ring_mask`).
* ``row_base [B, 128]`` int32, ``slot * R`` in every column: the first ring row of the request.
* ``n_tiles [B, 128]`` int32, the same value in every column: tiles to visit, ``ceil(min(last position + 1, R) / 512)``.
  Ring rows past the last position hold nothing a query can see, so a request
  with a short history reads only its first tiles.
* returns ``out [B, NKV, M, D]`` BF16.

The ring must hold at least 512 rows (``R >= 512``).
"""

import logging

import torch

from vllm_neuron import envs
from vllm_neuron.utils.hardware_config import get_logical_nc_config

logger = logging.getLogger(__name__)

TILE = 512  # key positions per step: one PSUM bank of FP32 scores
SCALAR_PAD = 128  # width of the one-value int32 rows passed to the kernel
SUB = 128  # key positions per transpose / PV matmul (partition count)
NEG = -1.0e30  # additive bias of a masked key (finite: BF16 holds it, the sum stays finite)
M_INIT = -1.0e30  # running max before the first tile (finite: no inf - inf NaN in a fully masked tile)

try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    _NKI_AVAILABLE = True
except Exception as e:  # noqa: BLE001
    _NKI_AVAILABLE = False
    logger.debug("NKI unavailable for the ring attention kernel: %s", e)


def ring_attention_tiles(ring_len: int) -> int:
    """Number of 512-position tiles that cover a ring of ``ring_len`` rows."""
    return -(-ring_len // TILE)


def ring_attention_supported(ring_len: int, rows: int, head_dim: int) -> bool:
    """Whether the kernel handles this geometry (else the caller keeps the torch path)."""
    return _NKI_AVAILABLE and ring_len >= TILE and 1 <= rows <= SUB and head_dim == SUB


def build_ring_mask(visible: torch.Tensor, ring_len: int) -> torch.Tensor:
    """Turn a boolean visibility ``[B, N, R]`` into the kernel's additive mask ``[B, N, W]`` (BF16).

    Args:
        visible: ``True`` where query ``n`` of request ``b`` may read ring row ``r``.
        ring_len: ``R``.

    Returns:
        ``[B, N, ceil(R / 512) * 512]``: tile ``t`` holds ring rows ``min(t * 512, R - 512) ..`` + 512, with the
        columns that an earlier tile already covered set to -1e30.
    """
    B, N, R = visible.shape
    assert R == ring_len
    bias = torch.where(
        visible,
        torch.zeros((), dtype=torch.bfloat16, device=visible.device),
        torch.full((), NEG, dtype=torch.bfloat16, device=visible.device),
    )
    tail = R % TILE
    if tail == 0:
        return bias
    full = R - tail
    overlap = TILE - tail
    pad = torch.full((B, N, overlap), NEG, dtype=torch.bfloat16, device=visible.device)
    return torch.cat([bias[..., :full], pad, bias[..., full:]], dim=-1)


def _scalar_rows(x: torch.Tensor) -> torch.Tensor:
    """``[B]`` int32 -> ``[B, 128]`` (the value repeated). A one-element int32 tensor that a graph computes and
    only a kernel reads has been read wrong on the device; a 128-wide row is not."""
    return x.to(torch.int32).reshape(-1, 1).expand(-1, SCALAR_PAD).contiguous()


def ring_attention_n_tiles(last_position: torch.Tensor, ring_len: int) -> torch.Tensor:
    """Tiles to visit per request: ``ceil(min(last_position + 1, R) / 512)``, as ``[B, 128]`` int32."""
    rows = torch.clamp(last_position.to(torch.int32) + 1, min=1, max=ring_len)
    return _scalar_rows((rows + (TILE - 1)) // TILE)


def ring_attention_row_base(ring_slots: torch.Tensor, ring_len: int) -> torch.Tensor:
    """First ring row of each request's slot, ``slot * R``, as ``[B, 128]`` int32."""
    return _scalar_rows(ring_slots.to(torch.int32) * ring_len)


if _NKI_AVAILABLE:

    @nki.jit
    def ring_attention_kernel(q, k_ring, v_ring, mask, row_base, n_tiles, scale: float = 1.0):
        """Attention of a query block over its ring rows. See the module docstring for the layout."""
        B, NKV, M, D = q.shape
        S1, R, NKV2, D2 = k_ring.shape
        assert NKV2 == NKV and D2 == D and D == SUB
        assert M <= SUB and R >= TILE
        N = mask.shape[1]
        G = M // N
        assert G * N == M
        Mp = M + (M % 2)  # query rows padded to an even count (4-byte aligned PSUM slabs of BF16)
        n_total = -(-R // TILE)
        last_start = R - TILE
        row_w = NKV * D
        bf16 = nl.bfloat16
        f32 = nl.float32
        i32 = nl.int32

        out = nl.ndarray((B, NKV, M, D), dtype=q.dtype, buffer=nl.shared_hbm)
        # At LNC 2 the launch grid is 2 and both programs trace this body. neuronx-cc requires the same control
        # flow on both cores (NCC_IXGM002: the same basic blocks), and the tile loop below is dynamic, so program 1
        # cannot return early. It runs the same loops and writes its copy to a buffer of its own core; program 0
        # alone writes ``out``, so the two programs never write one output row.
        spare = nl.ndarray((B, NKV, M, D), dtype=q.dtype, buffer=nl.private_hbm)
        dst = out
        if nl.program_ndim() != 0 and nl.program_id(axis=0) == 1:
            dst = spare
        k2 = k_ring.reshape((S1 * R, row_w))
        v2 = v_ring.reshape((S1 * R, row_w))

        # Identity-free transposes go through the tensor engine (nc_transpose).
        for b in nl.static_range(B):
            base_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=base_sb, src=row_base[b : b + 1, 0:1])
            nt_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=nt_sb, src=n_tiles[b : b + 1, 0:1])
            nt_reg = nisa.register_alloc()
            nisa.register_load(nt_reg, nt_sb)

            for h in nl.static_range(NKV):
                # q block [M, D] -> qT [D, M]
                q_sb = nl.ndarray((M, D), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=q_sb, src=q[b, h])
                qT_ps = nl.ndarray((D, M), dtype=bf16, buffer=nl.psum)
                nisa.nc_transpose(dst=qT_ps, data=q_sb)
                qT = nl.ndarray((D, M), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=qT, src=qT_ps)

                m_run = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                l_run = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                acc = nl.ndarray((M, D), dtype=f32, buffer=nl.sbuf)
                nisa.memset(dst=m_run, value=M_INIT)
                nisa.memset(dst=l_run, value=0.0)
                nisa.memset(dst=acc, value=0.0)

                # tile counters: column offset into the mask, ring row (slot base + tile start)
                off_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                nisa.memset(dst=off_sb, value=0)
                row_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)

                def tile_body(_):
                    # ring row of this tile: slot base + min(tile start, R - 512)
                    nisa.tensor_scalar(
                        dst=row_sb, data=off_sb, op0=nl.minimum, operand0=float(last_start)
                    )
                    nisa.tensor_tensor(dst=row_sb, data1=row_sb, data2=base_sb, op=nl.add)

                    k4 = nl.ndarray((SUB, TILE // SUB, D), dtype=bf16, buffer=nl.sbuf)
                    v4 = nl.ndarray((SUB, TILE // SUB, D), dtype=bf16, buffer=nl.sbuf)
                    for j in nl.static_range(TILE // SUB):
                        nisa.dma_copy(
                            dst=k4[:, j, :],
                            src=k2.ap(
                                pattern=[[row_w, SUB], [1, D]],
                                offset=j * SUB * row_w + h * D,
                                scalar_offset=row_sb,
                                indirect_dim=0,
                            ),
                        )
                        nisa.dma_copy(
                            dst=v4[:, j, :],
                            src=v2.ap(
                                pattern=[[row_w, SUB], [1, D]],
                                offset=j * SUB * row_w + h * D,
                                scalar_offset=row_sb,
                                indirect_dim=0,
                            ),
                        )
                    mk = nl.ndarray((M, TILE), dtype=bf16, buffer=nl.sbuf)
                    for g in nl.static_range(G):
                        nisa.dma_copy(
                            dst=mk[g * N : (g + 1) * N, :],
                            src=mask.ap(
                                pattern=[[mask.shape[2], N], [1, TILE]],
                                offset=b * N * mask.shape[2],
                                scalar_offset=off_sb,
                                indirect_dim=2,
                            ),
                        )

                    # K tile transposed: kT [D, 512]
                    kT_ps = nl.ndarray((D, TILE), dtype=bf16, buffer=nl.psum)
                    for j in nl.static_range(TILE // SUB):
                        nisa.nc_transpose(dst=kT_ps[:, j * SUB : (j + 1) * SUB], data=k4[:, j, :])
                    kT = nl.ndarray((D, TILE), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=kT, src=kT_ps)

                    # raw scores [M, 512] (FP32 in PSUM), then + mask and the row max of the tile
                    s_ps = nl.ndarray((M, TILE), dtype=f32, buffer=nl.psum)
                    nisa.nc_matmul(dst=s_ps, stationary=qT, moving=kT)
                    s_sb = nl.ndarray((M, TILE), dtype=f32, buffer=nl.sbuf)
                    t_max = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=s_sb, data1=s_ps, data2=mk, op=nl.add)
                    nisa.tensor_reduce(dst=t_max, op=nl.maximum, data=s_sb, axis=1)
                    m_new = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=m_new, data1=m_run, data2=t_max, op=nl.maximum)
                    # bias = -scale * m_new; alpha = exp(scale * (m_old - m_new)); p = exp(scale * (s - m_new))
                    nbias = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=nbias, data=m_new, op0=nl.multiply, operand0=-scale)
                    alpha = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.activation(dst=alpha, op=nl.exp, data=m_run, bias=nbias, scale=scale)
                    p_bf = nl.ndarray((M, TILE), dtype=bf16, buffer=nl.sbuf)
                    p_sum = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.activation(
                        dst=p_bf,
                        op=nl.exp,
                        data=s_sb,
                        bias=nbias,
                        scale=scale,
                        reduce_op=nl.add,
                        reduce_res=p_sum,
                        reduce_cmd=nisa.reduce_cmd.reset_reduce,
                    )
                    nisa.tensor_copy(dst=m_run, src=m_new)
                    # l = l * alpha + sum(p)
                    nisa.scalar_tensor_tensor(
                        dst=l_run, data=l_run, op0=nl.multiply, operand0=alpha, op1=nl.add, operand1=p_sum
                    )

                    # P V: transpose P in 128-column blocks, accumulate [M, D] in PSUM
                    # Each 128-row block lands in its own slab of PSUM; a PSUM access must be 4-byte aligned, so
                    # a slab is padded to an even number of BF16 columns (M = 7 is rejected by the compiler).
                    pT_ps = nl.ndarray((SUB, TILE // SUB, Mp), dtype=bf16, buffer=nl.psum)
                    for j in nl.static_range(TILE // SUB):
                        nisa.nc_transpose(dst=pT_ps[:, j, 0:M], data=p_bf[:, j * SUB : (j + 1) * SUB])
                    pT = nl.ndarray((SUB, TILE // SUB, Mp), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=pT[:, :, 0:M], src=pT_ps[:, :, 0:M])
                    pv_ps = nl.ndarray((M, D), dtype=f32, buffer=nl.psum)
                    for j in nl.static_range(TILE // SUB):
                        nisa.nc_matmul(
                            dst=pv_ps, stationary=pT[:, j, 0:M], moving=v4[:, j, :], accumulate=(j > 0)
                        )
                    # acc = acc * alpha + pv
                    nisa.scalar_tensor_tensor(
                        dst=acc, data=acc, op0=nl.multiply, operand0=alpha, op1=nl.add, operand1=pv_ps
                    )
                    nisa.tensor_scalar(dst=off_sb, data=off_sb, op0=nl.add, operand0=float(TILE))

                nl.fori_loop(0, nt_reg, tile_body)

                # out = acc / l
                inv_l = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_l, data=l_run)
                o_sb = nl.ndarray((M, D), dtype=q.dtype, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=o_sb, data=acc, op0=nl.multiply, operand0=inv_l)
                nisa.dma_copy(dst=dst[b, h], src=o_sb)
        return out

    @nki.jit
    def ring_attention_lnc2_kernel(q, k_ring, v_ring, mask, row_base, n_tiles_half, scale: float = 1.0):
        """LNC=2 tile-split ring attention: Core 0 visits even 512-pos tiles, Core 1 odd tiles,
        then both merge online-softmax statistics ``(m, l, acc)`` in SBUF via ``nisa.sendrecv``.

        Cuts per-core ring KV HBM reads by ~2x on long contexts (e.g. 32K ring) with zero extra
        HBM scratch and identical FP32 accumulation precision. Both cores execute the exact same
        ``n_tiles_half = ceil(n_tiles / 2)`` dynamic loop iterations (satisfying neuronx-cc's
        per-loop CoreBarrier contract, ``NCC_ISIM264``); ``mask`` has an even number of 512-pos
        tiles (padded with one ``-1e30`` tile when ``ceil(R / 512)`` is odd), so any odd trailing
        iteration on Core 1 reads a fully masked tile with zero contribution to ``(m, l, acc)``.
        """
        B, NKV, M, D = q.shape
        S1, R, NKV2, D2 = k_ring.shape
        assert NKV2 == NKV and D2 == D and D == SUB
        assert M <= SUB and R >= TILE
        N = mask.shape[1]
        G = M // N
        assert G * N == M
        Mp = M + (M % 2)
        last_start = R - TILE
        row_w = NKV * D
        bf16 = nl.bfloat16
        f32 = nl.float32
        i32 = nl.int32

        out = nl.ndarray((B, NKV, M, D), dtype=q.dtype, buffer=nl.shared_hbm)
        spare = nl.ndarray((B, NKV, M, D), dtype=q.dtype, buffer=nl.private_hbm)

        is_lnc2 = nl.program_ndim() != 0 and nl.num_programs(0) == 2
        pid = nl.program_id(axis=0) if is_lnc2 else 0
        peer = 1 - pid
        dst = out if (not is_lnc2 or pid == 0) else spare
        stride_tiles = 2 * TILE if is_lnc2 else TILE

        k2 = k_ring.reshape((S1 * R, row_w))
        v2 = v_ring.reshape((S1 * R, row_w))

        for b in nl.static_range(B):
            base_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=base_sb, src=row_base[b : b + 1, 0:1])
            nt_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=nt_sb, src=n_tiles_half[b : b + 1, 0:1])
            nt_reg = nisa.register_alloc()
            nisa.register_load(nt_reg, nt_sb)

            for h in nl.static_range(NKV):
                q_sb = nl.ndarray((M, D), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=q_sb, src=q[b, h])
                qT_ps = nl.ndarray((D, M), dtype=bf16, buffer=nl.psum)
                nisa.nc_transpose(dst=qT_ps, data=q_sb)
                qT = nl.ndarray((D, M), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=qT, src=qT_ps)

                m_run = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                l_run = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                acc = nl.ndarray((M, D), dtype=f32, buffer=nl.sbuf)
                nisa.memset(dst=m_run, value=M_INIT)
                nisa.memset(dst=l_run, value=0.0)
                nisa.memset(dst=acc, value=0.0)

                off_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                if is_lnc2 and pid == 1:
                    nisa.memset(dst=off_sb, value=TILE)
                else:
                    nisa.memset(dst=off_sb, value=0)
                row_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)

                def tile_body(_):
                    nisa.tensor_scalar(
                        dst=row_sb, data=off_sb, op0=nl.minimum, operand0=float(last_start)
                    )
                    nisa.tensor_tensor(dst=row_sb, data1=row_sb, data2=base_sb, op=nl.add)

                    k4 = nl.ndarray((SUB, TILE // SUB, D), dtype=bf16, buffer=nl.sbuf)
                    v4 = nl.ndarray((SUB, TILE // SUB, D), dtype=bf16, buffer=nl.sbuf)
                    for j in nl.static_range(TILE // SUB):
                        nisa.dma_copy(
                            dst=k4[:, j, :],
                            src=k2.ap(
                                pattern=[[row_w, SUB], [1, D]],
                                offset=j * SUB * row_w + h * D,
                                scalar_offset=row_sb,
                                indirect_dim=0,
                            ),
                        )
                        nisa.dma_copy(
                            dst=v4[:, j, :],
                            src=v2.ap(
                                pattern=[[row_w, SUB], [1, D]],
                                offset=j * SUB * row_w + h * D,
                                scalar_offset=row_sb,
                                indirect_dim=0,
                            ),
                        )
                    mk = nl.ndarray((M, TILE), dtype=bf16, buffer=nl.sbuf)
                    for g in nl.static_range(G):
                        nisa.dma_copy(
                            dst=mk[g * N : (g + 1) * N, :],
                            src=mask.ap(
                                pattern=[[mask.shape[2], N], [1, TILE]],
                                offset=b * N * mask.shape[2],
                                scalar_offset=off_sb,
                                indirect_dim=2,
                            ),
                        )

                    kT_ps = nl.ndarray((D, TILE), dtype=bf16, buffer=nl.psum)
                    for j in nl.static_range(TILE // SUB):
                        nisa.nc_transpose(dst=kT_ps[:, j * SUB : (j + 1) * SUB], data=k4[:, j, :])
                    kT = nl.ndarray((D, TILE), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=kT, src=kT_ps)

                    s_ps = nl.ndarray((M, TILE), dtype=f32, buffer=nl.psum)
                    nisa.nc_matmul(dst=s_ps, stationary=qT, moving=kT)
                    s_sb = nl.ndarray((M, TILE), dtype=f32, buffer=nl.sbuf)
                    t_max = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=s_sb, data1=s_ps, data2=mk, op=nl.add)
                    nisa.tensor_reduce(dst=t_max, op=nl.maximum, data=s_sb, axis=1)
                    m_new = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=m_new, data1=m_run, data2=t_max, op=nl.maximum)
                    nbias = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=nbias, data=m_new, op0=nl.multiply, operand0=-scale)
                    alpha = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.activation(dst=alpha, op=nl.exp, data=m_run, bias=nbias, scale=scale)
                    p_bf = nl.ndarray((M, TILE), dtype=bf16, buffer=nl.sbuf)
                    p_sum = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.activation(
                        dst=p_bf,
                        op=nl.exp,
                        data=s_sb,
                        bias=nbias,
                        scale=scale,
                        reduce_op=nl.add,
                        reduce_res=p_sum,
                        reduce_cmd=nisa.reduce_cmd.reset_reduce,
                    )
                    nisa.tensor_copy(dst=m_run, src=m_new)
                    nisa.scalar_tensor_tensor(
                        dst=l_run, data=l_run, op0=nl.multiply, operand0=alpha, op1=nl.add, operand1=p_sum
                    )

                    pT_ps = nl.ndarray((SUB, TILE // SUB, Mp), dtype=bf16, buffer=nl.psum)
                    for j in nl.static_range(TILE // SUB):
                        nisa.nc_transpose(dst=pT_ps[:, j, 0:M], data=p_bf[:, j * SUB : (j + 1) * SUB])
                    pT = nl.ndarray((SUB, TILE // SUB, Mp), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=pT[:, :, 0:M], src=pT_ps[:, :, 0:M])
                    pv_ps = nl.ndarray((M, D), dtype=f32, buffer=nl.psum)
                    for j in nl.static_range(TILE // SUB):
                        nisa.nc_matmul(
                            dst=pv_ps, stationary=pT[:, j, 0:M], moving=v4[:, j, :], accumulate=(j > 0)
                        )
                    nisa.scalar_tensor_tensor(
                        dst=acc, data=acc, op0=nl.multiply, operand0=alpha, op1=nl.add, operand1=pv_ps
                    )
                    nisa.tensor_scalar(dst=off_sb, data=off_sb, op0=nl.add, operand0=float(stride_tiles))

                nl.fori_loop(0, nt_reg, tile_body)

                if is_lnc2:
                    # Symmetric SBUF sendrecv online-softmax merge across Core 0 (even tiles) and Core 1 (odd tiles).
                    m_peer = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    l_peer = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    acc_peer = nl.ndarray((M, D), dtype=f32, buffer=nl.sbuf)
                    nisa.sendrecv(src=m_run, dst=m_peer, send_to_rank=peer, recv_from_rank=peer, pipe_id=0)
                    nisa.sendrecv(src=l_run, dst=l_peer, send_to_rank=peer, recv_from_rank=peer, pipe_id=0)
                    nisa.sendrecv(src=acc, dst=acc_peer, send_to_rank=peer, recv_from_rank=peer, pipe_id=0)

                    m_max = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=m_max, data1=m_run, data2=m_peer, op=nl.maximum)
                    nbias_m = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=nbias_m, data=m_max, op0=nl.multiply, operand0=-scale)
                    w_self = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    w_peer = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.activation(dst=w_self, op=nl.exp, data=m_run, bias=nbias_m, scale=scale)
                    nisa.activation(dst=w_peer, op=nl.exp, data=m_peer, bias=nbias_m, scale=scale)

                    l_self_w = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    l_peer_w = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=l_self_w, data1=l_run, data2=w_self, op=nl.multiply)
                    nisa.tensor_tensor(dst=l_peer_w, data1=l_peer, data2=w_peer, op=nl.multiply)
                    nisa.tensor_tensor(dst=l_run, data1=l_self_w, data2=l_peer_w, op=nl.add)

                    acc_self_w = nl.ndarray((M, D), dtype=f32, buffer=nl.sbuf)
                    acc_peer_w = nl.ndarray((M, D), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=acc_self_w, data=acc, op0=nl.multiply, operand0=w_self)
                    nisa.tensor_scalar(dst=acc_peer_w, data=acc_peer, op0=nl.multiply, operand0=w_peer)
                    nisa.tensor_tensor(dst=acc, data1=acc_self_w, data2=acc_peer_w, op=nl.add)

                inv_l = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_l, data=l_run)
                o_sb = nl.ndarray((M, D), dtype=q.dtype, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=o_sb, data=acc, op0=nl.multiply, operand0=inv_l)
                nisa.dma_copy(dst=dst[b, h], src=o_sb)
        return out


# Wrapped once at import, as the other kernel wrappers do: a module global assigned inside a traced
# call would be a side effect of the compiled graph.
_wrapped_kernel = None
_wrapped_lnc2_kernel = None
if _NKI_AVAILABLE:
    try:
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        _wrapped_kernel = wrap_nki(ring_attention_kernel)
        _wrapped_lnc2_kernel = wrap_nki(ring_attention_lnc2_kernel)
    except Exception as e:  # noqa: BLE001
        logger.debug("ring attention kernel not wrapped for torch: %s", e)


def ring_attention_lnc2_inputs(mask: torch.Tensor, n_tiles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare even-tile-padded ``mask`` and symmetric ``n_tiles_half = ceil(n_tiles / 2)`` for LNC=2."""
    if (mask.shape[2] // TILE) % 2 == 1:
        pad = torch.full(
            (mask.shape[0], mask.shape[1], TILE), NEG, dtype=mask.dtype, device=mask.device
        )
        mask = torch.cat([mask, pad], dim=2)
    n_tiles_half = ((n_tiles + 1) // 2).to(torch.int32).contiguous()
    return mask, n_tiles_half


def ring_attention_call(q, k_ring, v_ring, mask, row_base, n_tiles, scale: float):
    """Launch the kernel from torch (compiled graph on the device). Returns ``[B, NKV, M, D]``."""
    # The grid must equal the compile's LNC degree: neuronx-cc rejects a grid-1 kernel in an LNC-2 graph
    # (NCC_EVRF066). With VLLM_NEURON_DSPARK_RING_LNC2=1 and LNC=2, even/odd tiles are split across the two
    # cores and merged in SBUF via nisa.sendrecv; otherwise program 0 runs all tiles (default).
    grid = 1 if envs.VLLM_NEURON_CPU_MODE else get_logical_nc_config()
    if envs.VLLM_NEURON_DSPARK_RING_LNC2 and grid == 2 and _wrapped_lnc2_kernel is not None:
        mask_even, n_tiles_half = ring_attention_lnc2_inputs(mask, n_tiles)
        return _wrapped_lnc2_kernel[grid](
            q, k_ring, v_ring, mask_even, row_base, n_tiles_half, scale=scale
        )
    return _wrapped_kernel[grid](q, k_ring, v_ring, mask, row_base, n_tiles, scale=scale)
