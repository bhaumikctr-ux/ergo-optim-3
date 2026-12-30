# SPDX-License-Identifier: Apache-2.0
"""Fused LNC2 NKI kernels for Ergo FP32 RMSNorm and ErgoResidualGate.

Ergo keeps its residual stream in FP32 and runs four FP32 RMSNorms and two
residual gates (``a * branch + b * residual``) per decoder layer. Unfused torch
ops serialize on the vector/GpSimd engines and spill SBUF between ops.

Here ``T`` rows (``T = 32`` in SP prefill, ``T = 1..32`` in plain decode,
``T = 32..128`` in DSpark verify) are sharded across the two physical cores of
an LNC2 logical core and processed in SBUF-resident tiles of up to ``P_TILE = 64``
rows with zero HBM roundtrips between post-norm, residual gate, and pre-norm.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

P_TILE = 64  # <= 128 partitions; at H=8192 fp32 each tile is 2 MiB (fits 4+ tiles comfortably in 28 MiB SBUF)


def _broadcast_row(src_1_h, dst_t_h):
    """Broadcast a (1, H) SBUF row onto all rows of a (t, H) SBUF tile via nc_stream_shuffle."""
    t, h = dst_t_h.shape
    mask = [0] * 32
    for i in range((t + 31) // 32):
        cur = min(32, t - i * 32)
        nisa.nc_stream_shuffle(
            src=src_1_h[0:1, 0:h],
            dst=dst_t_h[i * 32 : i * 32 + cur, 0:h],
            shuffle_mask=mask,
        )


def _load_fp32_tile(src_hbm, s: int, t: int, h: int):
    """DMA [s:s+t, 0:h] from HBM into an FP32 SBUF tile, casting BF16->FP32 in SBUF when needed."""
    if src_hbm.dtype == nl.float32:
        dst = nl.ndarray((t, h), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=dst, src=src_hbm[nl.ds(s, t), 0:h])
        return dst
    raw = nl.ndarray((t, h), dtype=src_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=raw, src=src_hbm[nl.ds(s, t), 0:h])
    dst = nl.ndarray((t, h), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=dst, src=raw)
    return dst


def _rmsnorm_in_sbuf(x_fp32, w_bcast, eps: float):
    """Compute ``x * rsqrt(mean(x^2, -1) + eps) * w`` completely in FP32 SBUF.

    Uses fused ``activation_reduce(op=nl.square)`` and ``scalar_tensor_tensor`` so
    there is no same-operand ``tensor_tensor(x, x)`` dual-port read and peak live
    SBUF stays at 3 ``(t, H)`` FP32 tiles (96 KiB/partition at H=8192).
    """
    t, h = x_fp32.shape
    sq = nl.ndarray((t, h), dtype=nl.float32, buffer=nl.sbuf)
    sum_sq = nl.ndarray((t, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(
        dst=sq, op=nl.square, data=x_fp32, reduce_op=nl.add, reduce_res=sum_sq
    )
    mean_eps = nl.ndarray((t, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=mean_eps,
        data=sum_sq,
        op0=nl.multiply,
        operand0=1.0 / float(h),
        op1=nl.add,
        operand1=float(eps),
    )
    inv_rms = nl.ndarray((t, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=inv_rms, op=nl.rsqrt, data=mean_eps)
    out = nl.ndarray((t, h), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=out,
        data=x_fp32,
        op0=nl.multiply,
        operand0=inv_rms,
        op1=nl.multiply,
        operand1=w_bcast,
    )
    return out


def _shard_rows(T: int):
    prg, n_prg = nl.program_id(axis=0), nl.num_programs(axes=0)
    if T % n_prg == 0:
        return prg * (T // n_prg), (prg + 1) * (T // n_prg)
    return (0, T) if prg == 0 else (0, 0)


@nki.jit(mode="trace")
def ergo_rmsnorm_kernel(x, weight, eps: float, out_bf16: bool = False):
    """Fused LNC2 FP32 RMSNorm: ``x [T, H]``, ``weight [1, H]`` fp32 -> ``[T, H]`` fp32 or bf16."""
    T, H = x.shape
    out_dtype = nl.bfloat16 if out_bf16 else nl.float32
    out = nl.ndarray((T, H), dtype=out_dtype, buffer=nl.shared_hbm)
    lo, hi = _shard_rows(T)
    if lo == hi:
        return out
    w_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_row, src=weight[0:1, 0:H])
    for s in range(lo, hi, P_TILE):
        t = min(P_TILE, hi - s)
        x_sb = _load_fp32_tile(x, s, t, H)
        w_bcast = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
        _broadcast_row(w_row, w_bcast)
        y_fp32 = _rmsnorm_in_sbuf(x_sb, w_bcast, eps)
        if out_bf16:
            y_out = nl.ndarray((t, H), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=y_out, src=y_fp32)
            nisa.dma_copy(dst=out[nl.ds(s, t), 0:H], src=y_out)
        else:
            nisa.dma_copy(dst=out[nl.ds(s, t), 0:H], src=y_fp32)
    return out


@nki.jit(mode="trace")
def ergo_post_norm_gate_kernel(branch, residual, post_w, gate_a, gate_b, eps: float):
    """Fused LNC2 ``gate_a * rms_norm_fp32(branch, post_w, eps) + gate_b * residual`` -> FP32 ``[T, H]``.

    Pre-multiplies ``eff_w = post_w * gate_a`` once on ``(1, H)`` before broadcasting across ``T``.
    """
    T, H = branch.shape
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    lo, hi = _shard_rows(T)
    if lo == hi:
        return out
    for s in range(lo, hi, P_TILE):
        t = min(P_TILE, hi - s)
        # Stage 1: post-norm on branch (load residual & gate_b AFTER so live tiles stay <= 4 x 32 KiB).
        pw_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
        ga_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pw_row, src=post_w[0:1, 0:H])
        nisa.dma_copy(dst=ga_row, src=gate_a[0:1, 0:H])
        eff_w_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=eff_w_row, data1=pw_row, data2=ga_row, op=nl.multiply)
        b_sb = _load_fp32_tile(branch, s, t, H)
        ew_bcast = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
        _broadcast_row(eff_w_row, ew_bcast)
        norm_scaled = _rmsnorm_in_sbuf(b_sb, ew_bcast, eps)

        # Stage 2: residual gate (b_sb & ew_bcast are now dead -> peak <= 128 KiB/partition).
        gb_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gb_row, src=gate_b[0:1, 0:H])
        r_sb = _load_fp32_tile(residual, s, t, H)
        gb_bcast = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
        _broadcast_row(gb_row, gb_bcast)
        res_scaled = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=res_scaled, data1=r_sb, data2=gb_bcast, op=nl.multiply)
        y = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=y, data1=norm_scaled, data2=res_scaled, op=nl.add)
        nisa.dma_copy(dst=out[nl.ds(s, t), 0:H], src=y)
    return out


@nki.jit(mode="trace")
def ergo_post_norm_gate_pre_norm_kernel(branch, residual, post_w, gate_a, gate_b, pre_w, eps: float):
    """Fused LNC2 post-norm + residual-gate + pre-FFN-norm (to BF16).

    Computes:
      ``hidden = gate_a * rms_norm_fp32(branch, post_w, eps) + gate_b * residual`` (FP32)
      ``normed = rms_norm_fp32(hidden, pre_w, eps).to(bf16)`` (BF16)
    in a single SBUF-resident pass with zero HBM roundtrips between gate and pre-norm.
    """
    T, H = branch.shape
    hidden_out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    normed_out = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    lo, hi = _shard_rows(T)
    if lo == hi:
        return hidden_out, normed_out
    for s in range(lo, hi, P_TILE):
        t = min(P_TILE, hi - s)
        # Stage 1: post-norm on branch (defer residual/gate_b/pre_w loads to stay <= 160 KiB/partition).
        pw_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
        ga_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pw_row, src=post_w[0:1, 0:H])
        nisa.dma_copy(dst=ga_row, src=gate_a[0:1, 0:H])
        eff_w_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=eff_w_row, data1=pw_row, data2=ga_row, op=nl.multiply)
        b_sb = _load_fp32_tile(branch, s, t, H)
        ew_bcast = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
        _broadcast_row(eff_w_row, ew_bcast)
        norm_scaled = _rmsnorm_in_sbuf(b_sb, ew_bcast, eps)

        # Stage 2: residual gate + store FP32 hidden_out.
        gb_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gb_row, src=gate_b[0:1, 0:H])
        r_sb = _load_fp32_tile(residual, s, t, H)
        gb_bcast = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
        _broadcast_row(gb_row, gb_bcast)
        res_scaled = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=res_scaled, data1=r_sb, data2=gb_bcast, op=nl.multiply)
        h_fp32 = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=h_fp32, data1=norm_scaled, data2=res_scaled, op=nl.add)
        nisa.dma_copy(dst=hidden_out[nl.ds(s, t), 0:H], src=h_fp32)

        # Stage 3: pre-FFN RMSNorm + BF16 cast (all Stage 1/2 tiles are dead).
        pre_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pre_row, src=pre_w[0:1, 0:H])
        pre_bcast = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
        _broadcast_row(pre_row, pre_bcast)
        n_fp32 = _rmsnorm_in_sbuf(h_fp32, pre_bcast, eps)
        n_bf16 = nl.ndarray((t, H), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=n_bf16, src=n_fp32)
        nisa.dma_copy(dst=normed_out[nl.ds(s, t), 0:H], src=n_bf16)
    return hidden_out, normed_out
