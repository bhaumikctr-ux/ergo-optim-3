# SPDX-License-Identifier: Apache-2.0
"""Fused H-Split Sandwich-Norm, Residual Gate, and Sigmoid Router Prologue (K1) for Ergo.

For decode and DSpark verify steps (``T <= 128``), replaces the unfused PyTorch ops
between attention and MoE across all 63 MoE layers:
  1. ``h_mid = gate_branch * rms_norm_fp32(attn_out, w_post_attn, eps) + gate_residual * residual``
  2. ``x_ffn = rms_norm_fp32(h_mid, w_pre_ffn, eps).to(bf16)``
  3. ``router_scores = sigmoid(x_ffn.float() @ router_weight.float())``

Both physical cores of an LNC=2 logical core split ``H`` in half (``Hh = H // 2 = 4096``),
keeping both cores active even at ``T = 1``, and exchange the two ``[T, 1]`` norm sums and
``[T, E]`` partial router logits via SBUF-to-SBUF ``nisa.sendrecv`` (zero HBM scratch,
zero cross-core barriers).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
import torch

from .post_ffn_epilogue import _lnc2_rmsnorm_h_split, _load_fp32_slice

P = 128


@nki.jit(mode="trace")
def ergo_prologue_router_kernel(
    attn_out,
    residual,
    w_post_attn,
    gate_branch,
    gate_residual,
    w_pre_ffn,
    router_weight,
    eps: float = 1e-12,
):
    """Fused K1 H-split prologue + sigmoid router kernel on LNC=2 for ``T <= 128``.

    Args:
        attn_out: bf16 or fp32 ``[T, H]`` attention output.
        residual: fp32 ``[T, H]`` pre-attention residual stream.
        w_post_attn: fp32 ``[H]`` post-attention RMSNorm weight.
        gate_branch: fp32 ``[H]`` attention residual gate branch scale ``a``.
        gate_residual: fp32 ``[H]`` attention residual gate residual scale ``b``.
        w_pre_ffn: fp32 ``[H]`` pre-feedforward RMSNorm weight.
        router_weight: bf16 ``[H, E]`` router projection weight (``E <= 512``).
        eps: RMSNorm epsilon (``1e-12`` for Ergo).

    Returns:
        ``(h_mid_fp32 [T, H], x_ffn_bf16 [T, H], router_scores_fp32 [T, E])``.
    """
    T, H = attn_out.shape
    _, E = router_weight.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    assert 1 <= T <= P, f"ergo_prologue_router_kernel requires 1 <= T <= {P}, got {T}"
    assert residual.shape == (T, H)
    assert n_shards in (1, 2) and H % n_shards == 0
    Hh = H // n_shards
    assert Hh % P == 0, f"H / n_shards ({Hh}) must be divisible by {P}"
    assert 1 <= E <= 512, f"router E={E} must fit in one 512-col FP32 PSUM bank"
    HT = Hh // P
    col_off = s * Hh

    h_mid_out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    x_ffn_out = nl.ndarray((T, H), dtype=router_weight.dtype, buffer=nl.shared_hbm)
    scores_out = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.shared_hbm)

    eps_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=float(eps))

    # 1) post_attention_layernorm (fp32) on core s's half of H
    a_sb = _load_fp32_slice(attn_out, T, col_off, Hh)
    a_norm = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    _lnc2_rmsnorm_h_split(
        a_sb, w_post_attn, eps_sb, s, n_shards, T, H, Hh, col_off, 0, a_norm
    )

    # attention_residual_gate: h_mid = gate_branch * a_norm + gate_residual * residual
    gb_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    gr_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gb_sb, src=gate_branch.ap(pattern=[[0, T], [1, Hh]], offset=col_off))
    nisa.dma_copy(dst=gr_sb, src=gate_residual.ap(pattern=[[0, T], [1, Hh]], offset=col_off))
    res_sb = _load_fp32_slice(residual, T, col_off, Hh)

    nisa.tensor_tensor(dst=a_norm, data1=a_norm, data2=gb_sb, op=nl.multiply)
    nisa.tensor_tensor(dst=res_sb, data1=res_sb, data2=gr_sb, op=nl.multiply)
    h_mid_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=h_mid_sb, data1=a_norm, data2=res_sb, op=nl.add)
    nisa.dma_copy(dst=h_mid_out[0:T, col_off : col_off + Hh], src=h_mid_sb)

    # 2) pre_feedforward_layernorm (fp32 -> bf16)
    x_ffn_fp32 = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    _lnc2_rmsnorm_h_split(
        h_mid_sb, w_pre_ffn, eps_sb, s, n_shards, T, H, Hh, col_off, 1, x_ffn_fp32
    )
    x_ffn_bf16 = nl.ndarray((T, Hh), dtype=router_weight.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=x_ffn_bf16, src=x_ffn_fp32)
    nisa.dma_copy(dst=x_ffn_out[0:T, col_off : col_off + Hh], src=x_ffn_bf16)

    # 3) Router projection: partial logits_s = x_ffn_bf16[T, Hh] @ router_weight[Hh, E] (fp32 accum)
    ident = nl.shared_identity_matrix(T, dtype=router_weight.dtype)
    TS = ((T + 1) // 2) * 2
    ps_logits = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.psum)
    w_tile = nl.ndarray((P, E), dtype=router_weight.dtype, buffer=nl.sbuf)
    x_t = nl.ndarray((P, T), dtype=router_weight.dtype, buffer=nl.sbuf)
    for j in range(HT):
        row0 = col_off + j * P
        nisa.dma_copy(dst=w_tile, src=router_weight[row0 : row0 + P, 0:E])
        tp = nl.ndarray((P, TS), dtype=router_weight.dtype, buffer=nl.psum)
        nisa.nc_matmul(
            dst=tp[0:P, 0:T],
            stationary=x_ffn_bf16[0:T, j * P : (j + 1) * P],
            moving=ident,
            is_transpose=True,
        )
        nisa.tensor_copy(dst=x_t, src=tp[0:P, 0:T])
        nisa.nc_matmul(dst=ps_logits, stationary=x_t, moving=w_tile)

    logits_sb = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=logits_sb, src=ps_logits)

    if n_shards == 2:
        peer_logits = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.sendrecv(
            src=logits_sb,
            dst=peer_logits,
            send_to_rank=(1 - s),
            recv_from_rank=(1 - s),
            pipe_id=2,
        )
        if s == 0:
            nisa.tensor_tensor(dst=logits_sb, data1=logits_sb, data2=peer_logits, op=nl.add)
            exp_neg = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=exp_neg, op=nl.exp, data=logits_sb, scale=-1.0)
            nisa.tensor_scalar(dst=exp_neg, data=exp_neg, op0=nl.add, operand0=1.0)
            nisa.activation(dst=logits_sb, op=nl.reciprocal, data=exp_neg)
            nisa.dma_copy(dst=scores_out, src=logits_sb)
    else:
        exp_neg = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=exp_neg, op=nl.exp, data=logits_sb, scale=-1.0)
        nisa.tensor_scalar(dst=exp_neg, data=exp_neg, op0=nl.add, operand0=1.0)
        nisa.activation(dst=logits_sb, op=nl.reciprocal, data=exp_neg)
        nisa.dma_copy(dst=scores_out, src=logits_sb)

    return h_mid_out, x_ffn_out, scores_out


def pack_router_scores(
    scores: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int,
    scale: float,
    x_dtype: torch.dtype,
) -> torch.Tensor:
    """Convert FP32 router ``scores [T, E]`` into the ``[T, 2 * top_k]`` FP32 ``routing`` tensor
    expected by ``ErgoMoE.forward_routed`` (weights followed by expert ids, matching ``moe.route``)."""
    ids = torch.topk(scores + router_bias, top_k, dim=-1).indices
    w = torch.gather(scores, 1, ids)
    w = (w / (w.sum(dim=-1, keepdim=True) + 1e-20) * scale).to(x_dtype).float()
    return torch.cat([w, ids.to(torch.float32)], dim=-1)


def prologue_router_reference(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_post_attn: torch.Tensor,
    gate_branch: torch.Tensor,
    gate_residual: torch.Tensor,
    w_pre_ffn: torch.Tensor,
    router_weight: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch FP32 reference matching ``ergo_prologue_router_kernel``."""
    a = attn_out.float()
    a_norm = a * torch.rsqrt(a.square().mean(-1, keepdim=True) + eps) * w_post_attn.float()
    h_mid = gate_branch.float() * a_norm + gate_residual.float() * residual.float()
    x_ffn = (
        h_mid * torch.rsqrt(h_mid.square().mean(-1, keepdim=True) + eps) * w_pre_ffn.float()
    ).to(router_weight.dtype)
    scores = torch.sigmoid(x_ffn.float() @ router_weight.float())
    return h_mid, x_ffn, scores
