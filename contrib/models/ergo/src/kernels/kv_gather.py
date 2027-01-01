# SPDX-License-Identifier: Apache-2.0
"""Vectorized 128-block, runtime-bounded LNC=2 NKI FP8 prefill KV gather + dequant + K-unswizzle kernel.

Replaces the 3-pass torch pipeline in ``ErgoAttention._prefill_bf16_cache_for`` when
``VLLM_NEURON_ERGO_FP8_PREFILL_KV_GATHER_KERNEL=1``:
  1. Full-table ``index_select(0, ids)`` over all 2,048 table entries (even on a 2K-token prompt);
  2. Separate FP8 -> BF16 dequant pass;
  3. Separate ``transpose(3, 4).reshape(...).contiguous()`` HBM copy to unswizzle packed K
     ``[half, D, 2] -> [2 * half, D]``.

Hardware design (Trn2 LNC=2):
  - Processes ``B_TILE`` blocks in parallel across SBUF partitions (``B_TILE = 128`` for Ergo
    524K ``N = 2048, LNC = 2``), loading ``B_TILE`` block IDs in one contiguous DMA and
    gathering ``B_TILE`` K blocks (``512 KiB``) + ``B_TILE`` V blocks (``512 KiB``) via single
    ``vector_offset`` indirect DMAs at 100% partition width (128/128 partitions).
  - Overlaps K and V gather DMAs with VectorE FP8->BF16 dequant + plain-slice K unswizzle,
    and writes contiguous ``1 MiB`` BF16 output bursts via ``scalar_offset``.
  - Bounds ``nl.fori_loop`` to ``ceil(n_live_blocks / (n_prg * B_TILE))`` iterations (at most
    8 iterations/core at 524K, 4 at 256K, 1 at 64K). Both LNC=2 cores execute identical trip
    counts (obeying ``NCC_ISIM264``) and write strictly disjoint ``B_TILE``-block chunks
    (zero cross-core barriers, <= 48 KiB/partition SBUF, zero PSUM, zero HBM scratch).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

P_MAX = 128
# Cap free-dim per SBUF buffer at 4096 elems (4 KiB FP8 / 8 KiB BF16 / 16 KiB FP32 per partition)
# so K + V + optional FP32 scale stay <= 48 KiB/partition even for block_size=256.
_MAX_CHUNK_ELEMS = 4096


def kv_gather_block_tile(n_blocks: int, n_prg: int) -> int:
    """Compile-time power-of-2 partition tile ``B_TILE <= 128`` dividing ``n_blocks // n_prg``.

    Guarantees ``step = n_prg * B_TILE`` is a power of 2 dividing ``n_blocks``, so exact integer
    ``ceil(n_live_blocks / step)`` via shift never writes past ``n_blocks`` on either core.
    """
    per_core = int(n_blocks) // int(n_prg)
    tile = 1
    while (tile * 2) <= P_MAX and per_core % (tile * 2) == 0:
        tile *= 2
    return tile


@nki.jit
def ergo_fp8_prefill_kv_gather_kernel(
    K_cache,
    V_cache,
    block_ids,
    n_live_blocks,
    inv_k_scale: float = 1.0,
    inv_v_scale: float = 1.0,
):
    """Gather, dequantize, and unswizzle ``n_live_blocks`` packed-FP8 KV blocks into BF16.

    Args:
        K_cache: ``[pages, 1, half, D, 2]`` (or ``[pages, half, D, 2]``) FP8 packed K pool.
        V_cache: ``[pages, 1, block_size, D]`` (or ``[pages, block_size, D]``) FP8 V pool,
            with ``block_size == 2 * half``.
        block_ids: ``[N, 1]`` int32 block indices into ``K_cache``/``V_cache``. Negative entries
            are clamped to ``0`` (matching ``flat.clamp(min=0)`` in ``_prefill_bf16_cache_for``).
        n_live_blocks: ``[1, 1]`` int32 runtime active block count (clamped inside ``[0, N]``
            and rounded up to a multiple of ``n_prg * B_TILE <= N``). Both LNC=2 cores read
            the identical value so their ``nl.fori_loop`` trip counts match.
        inv_k_scale: ``1.0 / k_scale_float`` (compile-time constant; ``1.0`` skips FP32 scale).
        inv_v_scale: ``1.0 / v_scale_float`` (compile-time constant; ``1.0`` skips FP32 scale).

    Returns:
        ``(K_out, V_out)`` of shape ``[N, 1, block_size, D]`` in ``nl.bfloat16``.
    """
    pages = K_cache.shape[0]
    half = K_cache.shape[-3]
    D = K_cache.shape[-2]
    block_size = 2 * half
    N = block_ids.shape[0]

    assert K_cache.shape[-1] == 2, f"Expected packed K trailing dim 2, got {K_cache.shape}"
    assert V_cache.shape[0] == pages and V_cache.shape[-2] == block_size and V_cache.shape[-1] == D, (
        f"K_cache {K_cache.shape} vs V_cache {V_cache.shape} mismatch"
    )
    assert block_ids.shape == (N, 1), f"Expected block_ids [N, 1], got {block_ids.shape}"
    assert n_live_blocks.shape == (1, 1), f"Expected n_live_blocks [1, 1], got {n_live_blocks.shape}"

    prg = nl.program_id(axis=0)
    n_prg = nl.num_programs(axes=0)
    assert n_prg in (1, 2), f"Expected LNC 1 or 2, got {n_prg}"
    assert N % n_prg == 0, f"Table length N={N} must be divisible by n_prg={n_prg}"

    b_tile = kv_gather_block_tile(N, n_prg)
    step = n_prg * b_tile
    step_shift = step.bit_length() - 1
    row_elems = block_size * D  # == half * 2 * D

    K_2d = K_cache.reshape((pages, row_elems))
    V_2d = V_cache.reshape((pages, row_elems))

    K_out = nl.ndarray((N, 1, block_size, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    V_out = nl.ndarray((N, 1, block_size, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    # [N, 1, 2 * half, D] has identical row-major layout to [N, half * 2 * D] where each
    # half-block slice [j*2*D : (j+1)*2*D] holds even token 2*j in [0:D] and odd token 2*j+1 in [D:2*D].
    K_out_2d = K_out.reshape((N, row_elems))
    V_out_2d = V_out.reshape((N, row_elems))

    # Load dynamic loop count symmetrically on all cores and compute exact integer ceil(live / step).
    live_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=live_sb, src=n_live_blocks[0:1, 0:1])
    nisa.tensor_scalar(
        dst=live_sb,
        data=live_sb,
        op0=nl.maximum,
        operand0=0,
        op1=nl.minimum,
        operand1=int(N),
    )
    iters_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    if step > 1:
        # Keep as two separate integer tensor_scalar ops (op0+op1 fusion widens to f32).
        nisa.tensor_scalar(dst=iters_sb, data=live_sb, op0=nl.add, operand0=int(step - 1))
        nisa.tensor_scalar(dst=iters_sb, data=iters_sb, op0=nl.right_shift, operand0=int(step_shift))
    else:
        nisa.tensor_copy(dst=iters_sb, src=live_sb)

    # Core prg owns disjoint b_tile-block chunks: prg*b_tile + it*(n_prg*b_tile) .. + b_tile.
    dst_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst_sb, value=int(prg * b_tile))
    b_ids_sb = nl.ndarray((b_tile, 1), dtype=nl.int32, buffer=nl.sbuf)

    chunk_h = max(1, min(half, _MAX_CHUNK_ELEMS // (2 * D)))
    buf_cols = chunk_h * 2 * D
    k_fp8_buf = nl.ndarray((b_tile, buf_cols), dtype=K_cache.dtype, buffer=nl.sbuf)
    v_fp8_buf = nl.ndarray((b_tile, buf_cols), dtype=V_cache.dtype, buffer=nl.sbuf)
    k_bf16_buf = nl.ndarray((b_tile, buf_cols), dtype=nl.bfloat16, buffer=nl.sbuf)
    k_un_buf = nl.ndarray((b_tile, buf_cols), dtype=nl.bfloat16, buffer=nl.sbuf)
    v_bf16_buf = nl.ndarray((b_tile, buf_cols), dtype=nl.bfloat16, buffer=nl.sbuf)

    scale_k = float(inv_k_scale) != 1.0
    scale_v = float(inv_v_scale) != 1.0
    f32_buf = nl.ndarray((b_tile, buf_cols), dtype=nl.float32, buffer=nl.sbuf) if (scale_k or scale_v) else None

    def _body(_it):
        # 1. Load b_tile block IDs in one contiguous DMA and clamp to [0, pages - 1] in parallel.
        nisa.dma_copy(
            dst=b_ids_sb,
            src=block_ids.ap(
                pattern=[[1, b_tile], [1, 1]],
                offset=0,
                scalar_offset=dst_sb,
                indirect_dim=0,
            ),
        )
        nisa.tensor_scalar(
            dst=b_ids_sb,
            data=b_ids_sb,
            op0=nl.maximum,
            operand0=0,
            op1=nl.minimum,
            operand1=int(pages - 1),
        )

        # 2. Gather K & V back-to-back via 128-partition vector_offset DMA, overlap compute & stores.
        for j0 in range(0, half, chunk_h):
            th = min(chunk_h, half - j0)
            elems = th * 2 * D
            col_off = j0 * (2 * D)

            # Issue K and V gather DMAs back-to-back to keep HBM saturated while VectorE runs K.
            nisa.dma_copy(
                dst=k_fp8_buf[0:b_tile, 0:elems],
                src=K_2d.ap(
                    pattern=[[row_elems, b_tile], [1, elems]],
                    offset=col_off,
                    vector_offset=b_ids_sb,
                    indirect_dim=0,
                ),
            )
            nisa.dma_copy(
                dst=v_fp8_buf[0:b_tile, 0:elems],
                src=V_2d.ap(
                    pattern=[[row_elems, b_tile], [1, elems]],
                    offset=col_off,
                    vector_offset=b_ids_sb,
                    indirect_dim=0,
                ),
            )

            # Dequant + unswizzle K across all b_tile blocks simultaneously.
            if scale_k:
                nisa.tensor_copy(dst=f32_buf[0:b_tile, 0:elems], src=k_fp8_buf[0:b_tile, 0:elems])
                nisa.tensor_scalar(
                    dst=f32_buf[0:b_tile, 0:elems],
                    data=f32_buf[0:b_tile, 0:elems],
                    op0=nl.multiply,
                    operand0=float(inv_k_scale),
                )
                nisa.tensor_copy(dst=k_bf16_buf[0:b_tile, 0:elems], src=f32_buf[0:b_tile, 0:elems])
            else:
                nisa.tensor_copy(dst=k_bf16_buf[0:b_tile, 0:elems], src=k_fp8_buf[0:b_tile, 0:elems])

            # Plain contiguous dst slices (matching nkilib load_kv_cache) so neuronx-cc 2.29's
            # partition-stride validator always inspects the direct bf16 extent.
            for j in range(th):
                base = j * (2 * D)
                nisa.tensor_copy(
                    dst=k_un_buf[0:b_tile, base : base + D],
                    src=k_bf16_buf.ap(pattern=[[buf_cols, b_tile], [2, D]], offset=base),
                )
                nisa.tensor_copy(
                    dst=k_un_buf[0:b_tile, base + D : base + 2 * D],
                    src=k_bf16_buf.ap(pattern=[[buf_cols, b_tile], [2, D]], offset=base + 1),
                )

            # Contiguous burst store of b_tile BF16 K blocks while VectorE dequants V.
            nisa.dma_copy(
                dst=K_out_2d.ap(
                    pattern=[[row_elems, b_tile], [1, elems]],
                    offset=col_off,
                    scalar_offset=dst_sb,
                    indirect_dim=0,
                ),
                src=k_un_buf[0:b_tile, 0:elems],
            )

            # Dequant V across all b_tile blocks simultaneously and burst-store to V_out.
            if scale_v:
                nisa.tensor_copy(dst=f32_buf[0:b_tile, 0:elems], src=v_fp8_buf[0:b_tile, 0:elems])
                nisa.tensor_scalar(
                    dst=f32_buf[0:b_tile, 0:elems],
                    data=f32_buf[0:b_tile, 0:elems],
                    op0=nl.multiply,
                    operand0=float(inv_v_scale),
                )
                nisa.tensor_copy(dst=v_bf16_buf[0:b_tile, 0:elems], src=f32_buf[0:b_tile, 0:elems])
            else:
                nisa.tensor_copy(dst=v_bf16_buf[0:b_tile, 0:elems], src=v_fp8_buf[0:b_tile, 0:elems])

            nisa.dma_copy(
                dst=V_out_2d.ap(
                    pattern=[[row_elems, b_tile], [1, elems]],
                    offset=col_off,
                    scalar_offset=dst_sb,
                    indirect_dim=0,
                ),
                src=v_bf16_buf[0:b_tile, 0:elems],
            )

        nisa.tensor_scalar(dst=dst_sb, data=dst_sb, op0=nl.add, operand0=int(step))

    r_iters = nisa.register_alloc()
    nisa.register_load(r_iters, iters_sb[0:1, 0:1])
    nl.fori_loop(0, r_iters, _body)

    return K_out, V_out
