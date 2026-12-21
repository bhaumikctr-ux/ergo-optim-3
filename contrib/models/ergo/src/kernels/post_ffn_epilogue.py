# SPDX-License-Identifier: Apache-2.0
"""Fused Post-FFN Epilogue + Residual Gate + Next-Layer Input RMSNorm (K1b) for Ergo.

In decode and DSpark verify steps (``T <= 128``), across 62 MoE-to-layer boundaries,
the unfused path materializes four FP32 ``[T, H]`` HBM round-trips per layer:
  1. ``x_ffn = routed + rms_norm_fp32(shared, w_shared_norm, eps)``
  2. ``x_post = rms_norm_fp32(x_ffn, w_post_ffn, eps)``
  3. ``h_next = gate_branch * x_post + gate_residual * residual``
  4. ``x_next_attn = rms_norm_fp32(h_next, w_next_input_norm, eps).to(bf16)``

``ergo_post_ffn_epilogue_kernel`` fuses all four stages in one LNC=2 H-split SBUF
pass (``Hh = H // 2 = 4096`` per physical core, keeping both cores active even at
``T = 1``). It accepts separate ``routed`` and ``shared`` tensors (FP32 or BF16) so
it composes cleanly with upstream decode ``split_overlap`` and ``FP32_REDUCE=all``,
and exchanges only three tiny ``[T, 1]`` sum-of-squares vectors across the two
physical cores via SBUF-to-SBUF ``nisa.sendrecv`` (zero HBM scratch, zero barriers).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
import torch

P = 128


def _load_fp32_slice(src_hbm, T: int, col_off: int, Hh: int):
    """DMA ``src_hbm[0:T, col_off:col_off+Hh]`` into an FP32 SBUF tile."""
    if src_hbm.dtype == nl.float32:
        dst = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=dst, src=src_hbm[0:T, col_off : col_off + Hh])
        return dst
    raw = nl.ndarray((T, Hh), dtype=src_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=raw, src=src_hbm[0:T, col_off : col_off + Hh])
    dst = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=dst, src=raw)
    return dst


def _lnc2_rmsnorm_h_split(
    x_sb,
    w_hbm,
    eps_sb,
    s,
    n_shards: int,
    T: int,
    H: int,
    Hh: int,
    col_off: int,
    pipe_id: int,
    dst_sb,
):
    """Exact full-H FP32 RMSNorm on core ``s``'s ``Hh`` slice using SBUF ``sendrecv``."""
    sq = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    ss = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(
        dst=sq, op=nl.square, data=x_sb, reduce_op=nl.add, reduce_res=ss
    )

    if n_shards == 2:
        ss_peer = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.sendrecv(
            src=ss,
            dst=ss_peer,
            send_to_rank=(1 - s),
            recv_from_rank=(1 - s),
            pipe_id=pipe_id,
        )
        nisa.tensor_tensor(dst=ss, data1=ss, data2=ss_peer, op=nl.add)

    r = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=r, op=nl.rsqrt, data=ss, scale=1.0 / float(H), bias=eps_sb)

    w_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=w_hbm.ap(pattern=[[0, T], [1, Hh]], offset=col_off))
    nisa.scalar_tensor_tensor(
        dst=dst_sb,
        data=x_sb,
        op0=nl.multiply,
        operand0=r,
        op1=nl.multiply,
        operand1=w_sb,
    )


@nki.jit(mode="trace")
def ergo_post_ffn_epilogue_kernel(
    routed,
    shared,
    residual,
    w_shared_norm,
    w_post_ffn,
    gate_branch,
    gate_residual,
    w_next_input_norm,
    eps: float = 1e-12,
):
    """Fused LNC=2 H-split post-FFN epilogue + next-layer input RMSNorm (``T <= 128``).

    Args:
        routed: fp32 or bf16 ``[T, H]`` reduced routed-expert output.
        shared: fp32 or bf16 ``[T, H]`` reduced shared-expert output.
        residual: fp32 ``[T, H]`` pre-FFN residual stream.
        w_shared_norm: fp32 ``[H]`` shared-expert output RMSNorm weight.
        w_post_ffn: fp32 ``[H]`` post-feedforward RMSNorm weight.
        gate_branch: fp32 ``[H]`` FFN residual gate branch scale ``a``.
        gate_residual: fp32 ``[H]`` FFN residual gate residual scale ``b``.
        w_next_input_norm: fp32 ``[H]`` next decoder layer's ``input_layernorm`` weight.
        eps: RMSNorm epsilon (``1e-12`` for Ergo).

    Returns:
        ``(h_next_fp32 [T, H], x_next_attn_bf16 [T, H])``.
    """
    T, H = routed.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    assert 1 <= T <= P, f"ergo_post_ffn_epilogue_kernel requires 1 <= T <= {P}, got {T}"
    assert shared.shape == (T, H) and residual.shape == (T, H)
    assert n_shards in (1, 2) and H % n_shards == 0
    Hh = H // n_shards
    col_off = s * Hh

    h_next_out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    x_next_out = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)

    eps_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=float(eps))

    # 1) Load routed & shared slices for core s, apply shared_norm, add routed + shared_normed
    routed_sb = _load_fp32_slice(routed, T, col_off, Hh)
    shared_sb = _load_fp32_slice(shared, T, col_off, Hh)

    shared_normed = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    _lnc2_rmsnorm_h_split(
        shared_sb, w_shared_norm, eps_sb, s, n_shards, T, H, Hh, col_off, 0, shared_normed
    )
    ffn_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ffn_sb, data1=routed_sb, data2=shared_normed, op=nl.add)

    # 2) post_feedforward_layernorm (fp32)
    post_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    _lnc2_rmsnorm_h_split(
        ffn_sb, w_post_ffn, eps_sb, s, n_shards, T, H, Hh, col_off, 1, post_sb
    )

    # 3) feedforward_residual_gate: h_next = gate_branch * post_sb + gate_residual * residual
    gb_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    gr_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gb_sb, src=gate_branch.ap(pattern=[[0, T], [1, Hh]], offset=col_off))
    nisa.dma_copy(dst=gr_sb, src=gate_residual.ap(pattern=[[0, T], [1, Hh]], offset=col_off))
    res_sb = _load_fp32_slice(residual, T, col_off, Hh)

    nisa.tensor_tensor(dst=post_sb, data1=post_sb, data2=gb_sb, op=nl.multiply)
    nisa.tensor_tensor(dst=res_sb, data1=res_sb, data2=gr_sb, op=nl.multiply)
    h_next_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=h_next_sb, data1=post_sb, data2=res_sb, op=nl.add)
    nisa.dma_copy(dst=h_next_out[0:T, col_off : col_off + Hh], src=h_next_sb)

    # 4) Next layer's input_layernorm (fp32 -> bf16)
    x_next_fp32 = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    _lnc2_rmsnorm_h_split(
        h_next_sb, w_next_input_norm, eps_sb, s, n_shards, T, H, Hh, col_off, 2, x_next_fp32
    )
    x_next_bf16 = nl.ndarray((T, Hh), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=x_next_bf16, src=x_next_fp32)
    nisa.dma_copy(dst=x_next_out[0:T, col_off : col_off + Hh], src=x_next_bf16)

    return h_next_out, x_next_out


def post_ffn_epilogue_reference(
    routed: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    w_shared_norm: torch.Tensor,
    w_post_ffn: torch.Tensor,
    gate_branch: torch.Tensor,
    gate_residual: torch.Tensor,
    w_next_input_norm: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch FP32 reference matching ``ergo_post_ffn_epilogue_kernel``."""
    routed_f = routed.float()
    shared_f = shared.float()
    shared_n = (
        shared_f
        * torch.rsqrt(shared_f.square().mean(-1, keepdim=True) + eps)
        * w_shared_norm.float()
    )
    ffn = routed_f + shared_n
    post = ffn * torch.rsqrt(ffn.square().mean(-1, keepdim=True) + eps) * w_post_ffn.float()
    h_next = gate_branch.float() * post + gate_residual.float() * residual.float()
    x_next = (
        h_next
        * torch.rsqrt(h_next.square().mean(-1, keepdim=True) + eps)
        * w_next_input_norm.float()
    ).to(torch.bfloat16)
    return h_next, x_next
