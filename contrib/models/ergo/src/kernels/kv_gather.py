# SPDX-License-Identifier: Apache-2.0
"""Single-pass, runtime-bounded LNC=2 NKI FP8 prefill KV gather + dequant + K-unswizzle kernel.

Replaces the 3-pass torch pipeline in ``ErgoAttention._prefill_bf16_cache_for`` when
``VLLM_NEURON_ERGO_FP8_PREFILL_KV_GATHER_KERNEL=1``:
  1. Full-table ``index_select(0, ids)`` over all 2,048 table entries (even on a 2K-token prompt);
  2. Separate FP8 -> BF16 dequant pass;
  3. Separate ``transpose(3, 4).reshape(...).contiguous()`` HBM copy to unswizzle packed K
     ``[half, D, 2] -> [2 * half, D]``.

Instead, this kernel fuses indirect gather, FP8 -> BF16 optional-scale dequantization, and
packed-K lane unswizzling inside SBUF (< 3 KiB/partition, zero PSUM, zero HBM scratch) and
bounds the dynamic ``nl.fori_loop`` to ``n_live_blocks`` (segment-aligned runtime active block
count). Both cores of an LNC=2 pair execute identical trip counts (obeying ``NCC_ISIM264``) and
write strictly disjoint even/odd output blocks (zero cross-core barriers).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

P_MAX = 128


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
        n_live_blocks: ``[1, 1]`` int32 runtime active block count (clamped inside ``[0, N]``;
            under LNC=2 rounded up via ``(n_live_blocks + 1) >> 1`` so odd counts cover all
            ``[0, n_live_blocks)`` blocks without skipping the tail or exceeding even ``N``).
            Both LNC=2 cores read the identical value so their ``nl.fori_loop`` trip counts match.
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

    K_flat = K_cache.reshape((pages, half, 2 * D))
    V_flat = V_cache.reshape((pages, block_size, D))

    K_out = nl.ndarray((N, 1, block_size, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    V_out = nl.ndarray((N, 1, block_size, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    # [N, 1, 2 * half, D] has identical row-major memory layout to [N, half, 2 * D]
    # where lane 0 occupies [0:D] and lane 1 occupies [D:2*D] of each half-block row.
    K_out_flat = K_out.reshape((N, half, 2 * D))
    V_out_flat = V_out.reshape((N, block_size, D))

    # Load dynamic loop count symmetrically on all cores and clamp to [0, N // n_prg].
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
    if n_prg == 2:
        # Ceil division (live + 1) >> 1: safe because N is even and live <= N implies
        # ((live + 1) >> 1) <= N // 2, so dst_sb = prg + 2 * it stays strictly < N.
        # Keep as two separate integer tensor_scalar ops (op0+op1 fusion widens to f32).
        nisa.tensor_scalar(dst=iters_sb, data=live_sb, op0=nl.add, operand0=1)
        nisa.tensor_scalar(dst=iters_sb, data=iters_sb, op0=nl.right_shift, operand0=1)
    else:
        nisa.tensor_copy(dst=iters_sb, src=live_sb)

    dst_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst_sb, value=int(prg))
    b_id_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    th_max = min(half, P_MAX // 2)  # <= 64 partitions
    tv_max = min(block_size, P_MAX)  # <= 128 partitions
    k_fp8_buf = nl.ndarray((th_max, 2 * D), dtype=K_cache.dtype, buffer=nl.sbuf)
    k_bf16_buf = nl.ndarray((th_max, 2 * D), dtype=nl.bfloat16, buffer=nl.sbuf)
    k_un_buf = nl.ndarray((th_max, 2 * D), dtype=nl.bfloat16, buffer=nl.sbuf)
    v_fp8_buf = nl.ndarray((tv_max, D), dtype=V_cache.dtype, buffer=nl.sbuf)
    v_bf16_buf = nl.ndarray((tv_max, D), dtype=nl.bfloat16, buffer=nl.sbuf)

    scale_k = float(inv_k_scale) != 1.0
    scale_v = float(inv_v_scale) != 1.0
    k_f32_buf = nl.ndarray((th_max, 2 * D), dtype=nl.float32, buffer=nl.sbuf) if scale_k else None
    v_f32_buf = nl.ndarray((tv_max, D), dtype=nl.float32, buffer=nl.sbuf) if scale_v else None

    def _body(_it):
        # Fetch block_ids[dst_sb] and clamp negative/OOB entries into [0, pages - 1].
        nisa.dma_copy(
            dst=b_id_sb,
            src=block_ids.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=dst_sb, indirect_dim=0),
        )
        nisa.tensor_scalar(
            dst=b_id_sb,
            data=b_id_sb,
            op0=nl.maximum,
            operand0=0,
            op1=nl.minimum,
            operand1=int(pages - 1),
        )

        # Gather + dequant + SBUF-unswizzle packed K: [half, D, 2] -> [half, 2, D] == [block_size, D]
        for j0 in range(0, half, th_max):
            th = min(th_max, half - j0)
            nisa.dma_copy(
                dst=k_fp8_buf[0:th, 0 : 2 * D],
                src=K_flat.ap(
                    pattern=[[2 * D, th], [1, 2 * D]],
                    offset=j0 * (2 * D),
                    scalar_offset=b_id_sb,
                    indirect_dim=0,
                ),
            )
            if scale_k:
                nisa.tensor_copy(dst=k_f32_buf[0:th, 0 : 2 * D], src=k_fp8_buf[0:th, 0 : 2 * D])
                nisa.tensor_scalar(
                    dst=k_f32_buf[0:th, 0 : 2 * D],
                    data=k_f32_buf[0:th, 0 : 2 * D],
                    op0=nl.multiply,
                    operand0=float(inv_k_scale),
                )
                nisa.tensor_copy(dst=k_bf16_buf[0:th, 0 : 2 * D], src=k_f32_buf[0:th, 0 : 2 * D])
            else:
                nisa.tensor_copy(dst=k_bf16_buf[0:th, 0 : 2 * D], src=k_fp8_buf[0:th, 0 : 2 * D])

            # Even tokens (lane 0: indices 0, 2, ..., 2*D-2) -> [0:th, 0:D]
            # Plain contiguous dst slices (matching nkilib load_kv_cache) so neuronx-cc 2.29's
            # partition-stride validator always inspects the direct bf16 extent.
            nisa.tensor_copy(
                dst=k_un_buf[0:th, 0:D],
                src=k_bf16_buf.ap(pattern=[[2 * D, th], [2, D]], offset=0),
            )
            # Odd tokens (lane 1: indices 1, 3, ..., 2*D-1) -> [0:th, D:2*D]
            nisa.tensor_copy(
                dst=k_un_buf[0:th, D : 2 * D],
                src=k_bf16_buf.ap(pattern=[[2 * D, th], [2, D]], offset=1),
            )
            nisa.dma_copy(
                dst=K_out_flat.ap(
                    pattern=[[2 * D, th], [1, 2 * D]],
                    offset=j0 * (2 * D),
                    scalar_offset=dst_sb,
                    indirect_dim=0,
                ),
                src=k_un_buf[0:th, 0 : 2 * D],
            )

        # Gather + dequant V: [block_size, D] FP8 -> [block_size, D] BF16
        for r0 in range(0, block_size, tv_max):
            tv = min(tv_max, block_size - r0)
            nisa.dma_copy(
                dst=v_fp8_buf[0:tv, 0:D],
                src=V_flat.ap(
                    pattern=[[D, tv], [1, D]],
                    offset=r0 * D,
                    scalar_offset=b_id_sb,
                    indirect_dim=0,
                ),
            )
            if scale_v:
                nisa.tensor_copy(dst=v_f32_buf[0:tv, 0:D], src=v_fp8_buf[0:tv, 0:D])
                nisa.tensor_scalar(
                    dst=v_f32_buf[0:tv, 0:D],
                    data=v_f32_buf[0:tv, 0:D],
                    op0=nl.multiply,
                    operand0=float(inv_v_scale),
                )
                nisa.tensor_copy(dst=v_bf16_buf[0:tv, 0:D], src=v_f32_buf[0:tv, 0:D])
            else:
                nisa.tensor_copy(dst=v_bf16_buf[0:tv, 0:D], src=v_fp8_buf[0:tv, 0:D])
            nisa.dma_copy(
                dst=V_out_flat.ap(
                    pattern=[[D, tv], [1, D]],
                    offset=r0 * D,
                    scalar_offset=dst_sb,
                    indirect_dim=0,
                ),
                src=v_bf16_buf[0:tv, 0:D],
            )

        nisa.tensor_scalar(dst=dst_sb, data=dst_sb, op0=nl.add, operand0=int(n_prg))

    r_iters = nisa.register_alloc()
    nisa.register_load(r_iters, iters_sb[0:1, 0:1])
    nl.fori_loop(0, r_iters, _body)

    return K_out, V_out
