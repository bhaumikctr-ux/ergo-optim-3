# SPDX-License-Identifier: Apache-2.0
"""Ergo MoE prefill (CTE): block-sparse, dropless, FP8 expert weights.

This is nkilib's shard-on-I blockwise kernel with the hybrid static/dynamic
block loop (``blockwise_mm_baseline_shard_intermediate_hybrid``), adapted to
Ergo's experts:

* ungated ReLU^2, so there is only an up weight, ``[E, H, I]`` (the library
  loads a fused ``[E, H, 2, I]`` gate/up tensor);
* every expert output gets its own RMSNorm, times the expert's weight vector,
  *before* the routing weight and the sum over experts.

A block holds up to ``block_size`` tokens routed to one local expert. Its
tokens are gathered, run through up -> ReLU^2 -> down with the FP8 weights
upcast in SBUF (bf16 matmuls, activations stay bf16), normalized, scaled by
their routing weight and added into their output rows. With ``fp32_acc`` (the
default) the output rows are float32, so the sum over a token's local experts
is not rounded to bf16 at every add (SemiAnalysis SA-3); the caller wants
float32 anyway. Only real blocks run:
the loop count is read on device, so the work follows the routing instead of
``T x E_local`` as a dense masked MoE does.

The Ergo changes are hooks around three library functions. They act only
while an Ergo kernel is being traced; otherwise they call the originals.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.moe.moe_cte import bwmm_shard_on_I as _K
from nkilib.core.moe.moe_cte.moe_cte_utils import (
    PSUM_SIZE,
    TILE_SIZE,
    ActivationQuantMode,
    Configs,
    InputTensors,
    SkipMode,
    div_ceil,
    stream_shuffle_broadcast,
)
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode

from . import expert_fp8_dtype

# Set while an Ergo kernel is traced: {"norm": HBM [E, H] fp32, "eps": float,
# "own_tiles": row tiles per core in a block, or None}. Shared by both cores'
# programs (the simulator runs them together), so nothing per core goes here.
_ctx: dict = {}
# Dtype of the cross-expert sum and of the exchanged partial sums: FP32, per POLICY.md. The tests
# set bfloat16 to rebuild the earlier behaviour for an error comparison.
_ACC_DTYPE = nl.float32
_orig_load_up = _K.load_gate_up_proj_weights_shard_intermediate
_orig_down = _K.compute_down_proj_shard_on_intermediate
_orig_load_old = _K.load_old_block


def _load_up(gate_or_up, w, block_expert, cfg, num_shards, shard_id, load_dst=None):
    """Load this shard's slice of an ``[E, H, I]`` up weight in the library's
    SBUF layout ``[h_outer][TILE, h_inner, 1, I / num_shards]``."""
    if not _ctx or len(w.shape) != 3:
        return _orig_load_up(gate_or_up, w, block_expert, cfg, num_shards, shard_id, load_dst)
    _, H, I = w.shape
    per = I // num_shards
    h_outer = div_ceil(H, PSUM_SIZE)
    h_inner = PSUM_SIZE // TILE_SIZE
    if load_dst is None:
        load_dst = [
            nl.ndarray((TILE_SIZE, h_inner, 1, per), dtype=cfg.weight_dtype, buffer=nl.sbuf)
            for _ in range(h_outer)
        ]
    for h_i in range(h_outer):
        for h_j in range(h_inner):
            row = PSUM_SIZE * h_i + TILE_SIZE * h_j
            nisa.dma_copy(
                dst=load_dst[h_i][0:TILE_SIZE, h_j, 0:1, 0:per],
                src=w.ap(
                    pattern=[[I, TILE_SIZE], [I, 1], [1, per]],
                    offset=row * I + per * shard_id,
                    scalar_offset=block_expert,
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.error,
            )
    return load_dst


def _down(intermediate_states, inps, dims, cfg, block_expert, expert_affinity, block_old, shard_id, **kw):
    """Down projection, then Ergo's per-expert RMSNorm, routing weight and
    accumulation: ``old + w * g_e * y / rms(y)`` for each of this core's rows."""
    if not _ctx:
        return _orig_down(
            intermediate_states, inps, dims, cfg, block_expert, expert_affinity, block_old, shard_id, **kw
        )
    # Without affinity and old block the library returns the raw expert rows.
    rows = _orig_down(intermediate_states, inps, dims, cfg, block_expert, None, None, shard_id, **kw)
    H = dims.H
    g_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=g_row[0:1, 0:H],
        src=_ctx["norm"].ap(pattern=[[H, 1], [1, H]], offset=0, scalar_offset=block_expert, indirect_dim=0),
        oob_mode=nisa.oob_mode.error,
    )
    g = nl.ndarray((TILE_SIZE, H), dtype=nl.float32, buffer=nl.sbuf)
    stream_shuffle_broadcast(g_row, g)
    eps = nl.ndarray((TILE_SIZE, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps, value=_ctx["eps"])
    first = dims.NUM_B_TILES_SHARDED * shard_id
    for b in range(dims.NUM_B_TILES_SHARDED):
        y = rows[b]
        sq = nl.ndarray((TILE_SIZE, H), dtype=nl.bfloat16, buffer=nl.sbuf)  # unused squares; the sum is fp32
        ss = nl.ndarray((TILE_SIZE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=sq, op=nl.square, data=y, reduce_op=nl.add, reduce_res=ss)
        r = nl.ndarray((TILE_SIZE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=r, op=nl.rsqrt, data=ss, scale=1.0 / H, bias=eps)
        nisa.tensor_tensor(dst=r, data1=r, data2=expert_affinity[first + b][0:TILE_SIZE, 0:1], op=nl.multiply)
        nisa.scalar_tensor_tensor(dst=y, data=y, op0=nl.multiply, operand0=r, op1=nl.multiply, operand1=g)
        if block_old is not None:
            nisa.tensor_tensor(dst=y, data1=y, data2=block_old[first + b][0:TILE_SIZE, 0:H], op=nl.add)
    return rows


def _load_old(output, token_indices, num_tiles, dtype, skip_dma, **kw):
    """Load only the old output rows this core adds to and stores; the library
    loads the whole block on both cores. With an fp32 output this keeps the old
    rows at the bytes of main's bf16 block, in SBUF and in HBM reads."""
    count = _ctx.get("own_tiles")
    if count is None or kw:
        return _orig_load_old(output, token_indices, num_tiles, dtype, skip_dma, **kw)
    first = count * nl.program_id(axis=0)
    mine = _orig_load_old(output, token_indices, count, dtype, skip_dma, token_indices_offset=first)
    return [None] * first + mine + [None] * (num_tiles - first - count)


_K.load_gate_up_proj_weights_shard_intermediate = _load_up
_K.compute_down_proj_shard_on_intermediate = _down
_K.load_old_block = _load_old


@nki.jit(mode="trace")
def ergo_moe_cte_kernel(
    hidden_states,
    expert_affinities_masked,
    up_weight,
    up_scale,
    down_weight,
    down_scale,
    expert_norm,
    token_position_to_id,
    block_to_expert,
    conditions,
    block_size: int,
    num_static_block: int = 0,
    eps: float = 1e-6,
    fp32_acc: bool = True,
):
    """Routed experts for one core's ``E`` local experts.

    Args:
        hidden_states: bf16 ``[T, H]``.
        expert_affinities_masked: bf16 ``[T * E, 1]``, routing weight of token t
            for local expert e at ``t * E + e`` (0 if not routed).
        up_weight: fp8 ``[E, H, I]``. up_scale: fp32 ``[E, 2, I]``, slot 1 used.
        down_weight: fp8 ``[E, I, H]``. down_scale: fp32 ``[E, 1, H]``.
        expert_norm: fp32 ``[E, H]``, each expert's RMSNorm weight.
        token_position_to_id: int32 ``[N * B]``, -1 for padding slots.
        block_to_expert: int32 ``[N]``. conditions: int32 ``[N + 2]``, 1 for
            real blocks (which come first), 0 after.
        block_size: B, a multiple of 256. num_static_block: blocks run in the
            static loop (must be real); the rest run in the dynamic loop.
        fp32_acc: sum the experts in an fp32 output (default). False sums in
            a bf16 output, rounding at every add (the kernel before SA-3).

    Returns:
        ``[T, H]`` sum over local experts of ``w * g_e * y / rms(y)``: fp32 with
        ``fp32_acc``, else bf16.
    """
    T, H = hidden_states.shape
    E, I, _ = down_weight.shape
    N = token_position_to_id.shape[0] // block_size
    # e5m2 weights stay e5m2; e4m3fn ones are read as Trn2's legacy e4m3 (same bits below 240).
    f8 = expert_fp8_dtype(up_weight)
    assert expert_fp8_dtype(down_weight) == f8, "up and down weights must share one FP8 format"
    up_weight = up_weight.view(f8)
    down_weight = down_weight.view(f8)
    shard = nl.program_id(axis=0)
    acc = nl.float32 if fp32_acc else hidden_states.dtype
    dims = _K.DimensionSizes(T=T, H=H, B=block_size, E=E, N=N, I_TP=I)
    dims.derive_all_dims()
    inps = InputTensors(
        hidden_states=hidden_states,
        gate_up_proj_weight=up_weight,
        gate_and_up_proj_bias=None,
        down_proj_bias=None,
        down_proj_weight=down_weight,
        gate_up_proj_scale=up_scale,
        down_proj_scale=down_scale,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        expert_affinities_masked=expert_affinities_masked,
    )
    cfg = Configs(
        skip_dma=SkipMode(skip_token=True, skip_weight=False),
        compute_dtype=nl.bfloat16,
        scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        weight_dtype=up_weight.dtype,
        io_dtype=hidden_states.dtype,
        is_tensor_update_accumulating=True,
        use_dynamic_while=False,
        linear_bias=False,
        activation_function=ActFnType.SquaredReLU,
        is_quant=True,
        fuse_gate_and_up_load=False,
        gate_clamp_upper_limit=None,
        gate_clamp_lower_limit=None,
        up_clamp_lower_limit=None,
        up_clamp_upper_limit=None,
        skip_gate_proj=True,
        quant_activation_mode=ActivationQuantMode.NONE,
        quant_is_per_tensor=False,
        is_block_quant=False,
        accumulation_dtype=acc,  # with fp32: block rows, partial sums and the output (SA-3)
    )
    _K.check_blockwise_mm_shard_I_kernel_compatibility(dims, cfg)
    output = nl.ndarray(hidden_states.shape, dtype=acc, buffer=nl.shared_hbm)
    outs = _K.OutputTensors(gate_up_activations_T=None, down_activations=None, output=output)
    _K.output_initialization(output)

    _ctx["norm"] = expert_norm
    _ctx["eps"] = eps
    _ctx["own_tiles"] = dims.NUM_B_TILES_SHARDED if fp32_acc else None
    try:
        for block_idx in nl.sequential_range(num_static_block):
            _K.compute_one_block(block_idx, dims, inps, outs, cfg, shard)
            nisa.core_barrier(output, (0, 1))

        # Dynamic loop over the remaining real blocks; the count is read on device.
        cfg.use_dynamic_while = True
        cond_sbuf = nl.ndarray((1, 1), buffer=nl.sbuf, dtype=nl.int32)
        conditions_sbuf = nl.ndarray((1, conditions.shape[0]), buffer=nl.sbuf, dtype=nl.int32)
        nisa.dma_copy(dst=conditions_sbuf, src=conditions.reshape((1, conditions.shape[0])))
        nisa.tensor_reduce(dst=cond_sbuf, data=conditions_sbuf, op=nl.add, axis=1)
        cond_reg = nisa.register_alloc()
        nisa.register_load(cond_reg, cond_sbuf)
        block_idx = nl.ndarray((1, 1), buffer=nl.sbuf, dtype=nl.int32)
        nisa.memset(block_idx, value=num_static_block)

        def _body(i):
            _K.compute_one_block(block_idx, dims, inps, outs, cfg, shard)
            nisa.core_barrier(output, (0, 1))
            nisa.tensor_scalar(dst=block_idx, data=block_idx, op0=nl.add, operand0=1)
            nisa.core_barrier(block_idx, (0, 1))

        nl.fori_loop(num_static_block, cond_reg, _body)
    finally:
        _ctx.clear()
    return output


@nki.jit(mode="trace")
def ergo_moe_cte_b128_kernel(
    hidden_states,
    expert_affinities_masked,
    up_weight,
    up_scale,
    down_weight,
    down_scale,
    expert_norm,
    token_position_to_id,
    block_to_expert,
    conditions,
    block_size: int = 128,
    eps: float = 1e-12,
    fp32_acc: bool = False,
):
    """Block-128 LNC=2 prefill MoE CTE kernel for Amazon Ergo (K4).

    Solves ``bwmm_shard_on_I``'s ``NUM_B_TILES_SHARDED = (B // 128) // 2 == 0``
    limitation at ``block_size = 128`` on ``LNC = 2``, halving block-padding waste
    for prefill chunks ``128 < T <= 4096``:

    * Supports both ``e5m2`` (default) and ``e4m3`` FP8 weights via ``expert_fp8_dtype``.
    * Supports both BF16 and SA-3 FP32 cross-expert output accumulation (``fp32_acc``).
    * Exchanges partial ``[128, H/2]`` down outputs and ``[128, 1]`` norm sum-of-squares
      across LNC=2 cores via SBUF-to-SBUF ``nisa.sendrecv`` (zero HBM scratch tensors).
    * Reuses 5 PSUM banks total (4 accumulators + 1 transpose bank) inside ``nl.fori_loop``.
    """
    T, H = hidden_states.shape
    E, I, _ = down_weight.shape
    P = TILE_SIZE  # 128
    assert block_size == P, f"ergo_moe_cte_b128_kernel requires block_size=128, got {block_size}"
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    assert n_shards in (1, 2) and H % n_shards == 0 and I % n_shards == 0
    Ih = I // n_shards
    Hh = H // n_shards
    HT = H // P
    IT = Ih // P
    CT_N = 512  # one 2 KiB fp32 PSUM bank width
    assert Ih % CT_N == 0 and H % CT_N == 0
    NQ = Ih // CT_N
    HQ = H // CT_N
    assert NQ <= 4, f"ergo_moe_cte_b128_kernel requires Ih/512 <= 4, got {NQ}"

    f8 = expert_fp8_dtype(up_weight)
    assert expert_fp8_dtype(down_weight) == f8, "up and down weights must share one FP8 format"
    up_w = up_weight.view(f8)
    dn_w = down_weight.view(f8)

    acc_dtype = nl.float32 if fp32_acc else hidden_states.dtype
    output = nl.ndarray((T, H), dtype=acc_dtype, buffer=nl.shared_hbm)
    col_off = s * Hh

    # Each core zeroes its own disjoint half of H in output
    zero_tile = nl.ndarray((P, Hh), dtype=acc_dtype, buffer=nl.sbuf)
    nisa.memset(zero_tile, value=0.0)
    for t0 in range(0, T, P):
        tw = min(P, T - t0)
        nisa.dma_copy(dst=output[t0 : t0 + tw, col_off : col_off + Hh], src=zero_tile[0:tw, 0:Hh])

    # Read dynamic active block count from conditions
    cond_sbuf = nl.ndarray((1, 1), buffer=nl.sbuf, dtype=nl.int32)
    conditions_sbuf = nl.ndarray((1, conditions.shape[0]), buffer=nl.sbuf, dtype=nl.int32)
    nisa.dma_copy(dst=conditions_sbuf, src=conditions.reshape((1, conditions.shape[0])))
    nisa.tensor_reduce(dst=cond_sbuf, data=conditions_sbuf, op=nl.add, axis=1)
    cond_reg = nisa.register_alloc()
    nisa.register_load(cond_reg, cond_sbuf)

    blk_idx = nl.ndarray((1, 1), buffer=nl.sbuf, dtype=nl.int32)
    nisa.memset(blk_idx, value=0)
    blk_exp = nl.ndarray((1, 1), buffer=nl.sbuf, dtype=nl.int32)
    tok_ids = nl.ndarray((P, 1), buffer=nl.sbuf, dtype=nl.int32)
    aff_idx = nl.ndarray((P, 1), buffer=nl.sbuf, dtype=nl.int32)
    aff_sb = nl.ndarray((P, 1), buffer=nl.sbuf, dtype=nl.float32)

    eps_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=float(eps))

    up_g = 4 if (HT % 4 == 0) else 1
    dn_g = 4 if (IT % 4 == 0) else 1
    dn_w_cols = min(4, HQ) * CT_N
    x_blk = nl.ndarray((P, H), dtype=hidden_states.dtype, buffer=nl.sbuf)
    x_t = nl.ndarray((P, P), dtype=hidden_states.dtype, buffer=nl.sbuf)
    wu_tile = nl.ndarray((P, up_g, Ih), dtype=f8, buffer=nl.sbuf)
    wd_tile = nl.ndarray((P, dn_g, dn_w_cols), dtype=f8, buffer=nl.sbuf)
    usb = nl.ndarray((P, Ih), dtype=nl.float32, buffer=nl.sbuf)
    hpre = nl.ndarray((P, Ih), dtype=nl.float32, buffer=nl.sbuf)
    h_blk = nl.ndarray((P, Ih), dtype=hidden_states.dtype, buffer=nl.sbuf)
    h_t = nl.ndarray((P, P), dtype=hidden_states.dtype, buffer=nl.sbuf)
    y_blk = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
    y_half = nl.ndarray((P, Hh), dtype=nl.float32, buffer=nl.sbuf)
    y_other = nl.ndarray((P, Hh), dtype=nl.float32, buffer=nl.sbuf)
    ds_half = nl.ndarray((P, Hh), dtype=nl.float32, buffer=nl.sbuf)
    en_half = nl.ndarray((P, Hh), dtype=nl.float32, buffer=nl.sbuf)
    ss_local = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    ss_peer = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    ss_tot = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    r_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    blk_exp_bcast = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    old_half = nl.ndarray((P, Hh), dtype=acc_dtype, buffer=nl.sbuf)
    out_half = nl.ndarray((P, Hh), dtype=acc_dtype, buffer=nl.sbuf)
    zero_ps = nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(zero_ps, value=0.0)

    def _body(i):
        # Load block_to_expert[blk_idx] and token_position_to_id[blk_idx * 128 : +128]
        nisa.dma_copy(
            dst=blk_exp,
            src=block_to_expert.ap(
                pattern=[[1, 1], [1, 1]],
                offset=0,
                scalar_offset=blk_idx,
                indirect_dim=0,
            ),
        )
        nisa.dma_copy(
            dst=tok_ids,
            src=token_position_to_id.reshape((token_position_to_id.shape[0] // P, P)).ap(
                pattern=[[1, P], [1, 1]],
                offset=0,
                scalar_offset=blk_idx,
                indirect_dim=0,
            ),
        )

        # Gather block tokens (skip -1 padding slots, zero-initialized)
        nisa.memset(x_blk, value=0.0)
        nisa.dma_copy(
            dst=x_blk,
            src=hidden_states.ap(
                pattern=[[H, P], [1, H]],
                offset=0,
                vector_offset=tok_ids,
                indirect_dim=0,
            ),
            oob_mode=nisa.oob_mode.skip,
        )

        # Load up_scale[blk_exp, s*Ih:(s+1)*Ih] broadcast to [P, Ih]
        nisa.dma_copy(
            dst=usb,
            src=up_scale.ap(
                pattern=[[0, P], [1, Ih]],
                offset=s * Ih,
                scalar_offset=blk_exp,
                indirect_dim=0,
            ),
        )

        # Reuse 5 PSUM banks total (4 accumulators + 1 transpose bank) inside nl.fori_loop
        n_ps = max(NQ, min(4, HQ))
        ps = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(n_ps)]
        tp = nl.ndarray((P, P), dtype=hidden_states.dtype, buffer=nl.psum)

        # Up projection: clear PSUM accumulators, then direct bf16 x fp8 matmul on Tensor Engine
        for q in range(NQ):
            nisa.tensor_copy(dst=ps[q], src=zero_ps)
        for g in range(HT // up_g):
            nisa.dma_copy(
                dst=wu_tile,
                src=up_w.ap(
                    pattern=[[I, P], [P * I, up_g], [1, Ih]],
                    offset=g * up_g * P * I + s * Ih,
                    scalar_offset=blk_exp,
                    indirect_dim=0,
                ),
            )
            for jj in range(up_g):
                j = g * up_g + jj
                nisa.nc_transpose(dst=tp, data=x_blk[0:P, j * P : (j + 1) * P])
                nisa.tensor_copy(dst=x_t, src=tp)
                for q in range(NQ):
                    nisa.nc_matmul(
                        dst=ps[q],
                        stationary=x_t,
                        moving=wu_tile[0:P, jj, q * CT_N : (q + 1) * CT_N],
                    )
        for q in range(NQ):
            cols = slice(q * CT_N, (q + 1) * CT_N)
            nisa.tensor_tensor(dst=hpre[0:P, cols], data1=ps[q], data2=usb[0:P, cols], op=nl.multiply)
        nisa.activation(dst=hpre, op=nl.relu, data=hpre)
        nisa.activation(dst=h_blk, op=nl.square, data=hpre)

        # Down projection: stream down_w in 4-bank (2048-col) groups reusing ps[0..nk-1]
        for k0 in range(0, HQ, 4):
            nk = min(4, HQ - k0)
            for kk in range(nk):
                nisa.tensor_copy(dst=ps[kk], src=zero_ps)
            c_start = k0 * CT_N
            c_width = nk * CT_N
            for g in range(IT // dn_g):
                nisa.dma_copy(
                    dst=wd_tile[0:P, 0:dn_g, 0:c_width],
                    src=dn_w.ap(
                        pattern=[[H, P], [P * H, dn_g], [1, c_width]],
                        offset=(s * Ih + g * dn_g * P) * H + c_start,
                        scalar_offset=blk_exp,
                        indirect_dim=0,
                    ),
                )
                for jj in range(dn_g):
                    it = g * dn_g + jj
                    nisa.nc_transpose(dst=tp, data=h_blk[0:P, it * P : (it + 1) * P])
                    nisa.tensor_copy(dst=h_t, src=tp)
                    for kk in range(nk):
                        nisa.nc_matmul(
                            dst=ps[kk],
                            stationary=h_t,
                            moving=wd_tile[0:P, jj, kk * CT_N : (kk + 1) * CT_N],
                        )
            for kk in range(nk):
                c0 = c_start + kk * CT_N
                nisa.tensor_copy(dst=y_blk[0:P, c0 : c0 + CT_N], src=ps[kk])

        # Half-H LNC=2 SBUF sendrecv partial reduction (zero HBM scratch)
        if n_shards == 2:
            nisa.sendrecv(
                src=y_blk[0:P, (1 - s) * Hh : (2 - s) * Hh],
                dst=y_other,
                send_to_rank=(1 - s),
                recv_from_rank=(1 - s),
                pipe_id=0,
            )
            nisa.tensor_tensor(
                dst=y_half,
                data1=y_blk[0:P, col_off : col_off + Hh],
                data2=y_other,
                op=nl.add,
            )
        else:
            nisa.tensor_copy(dst=y_half, src=y_blk[0:P, 0:Hh])

        nisa.dma_copy(
            dst=ds_half,
            src=down_scale.ap(
                pattern=[[0, P], [1, Hh]],
                offset=col_off,
                scalar_offset=blk_exp,
                indirect_dim=0,
            ),
        )
        nisa.dma_copy(
            dst=en_half,
            src=expert_norm.ap(
                pattern=[[0, P], [1, Hh]],
                offset=col_off,
                scalar_offset=blk_exp,
                indirect_dim=0,
            ),
        )
        nisa.tensor_tensor(dst=y_half, data1=y_half, data2=ds_half, op=nl.multiply)

        nisa.activation_reduce(dst=y_other, op=nl.square, data=y_half, reduce_op=nl.add, reduce_res=ss_local)
        if n_shards == 2:
            nisa.sendrecv(
                src=ss_local,
                dst=ss_peer,
                send_to_rank=(1 - s),
                recv_from_rank=(1 - s),
                pipe_id=1,
            )
            nisa.tensor_tensor(dst=ss_tot, data1=ss_local, data2=ss_peer, op=nl.add)
        else:
            nisa.tensor_copy(dst=ss_tot, src=ss_local)

        nisa.activation(dst=r_sb, op=nl.rsqrt, data=ss_tot, scale=1.0 / float(H), bias=eps_sb)

        # Gather expert_affinities_masked[tok_ids * E + blk_exp] (0 for -1 padding)
        stream_shuffle_broadcast(blk_exp, blk_exp_bcast)
        nisa.tensor_scalar(dst=aff_idx, data=tok_ids, op0=nl.multiply, operand0=E)
        nisa.tensor_tensor(dst=aff_idx, data1=aff_idx, data2=blk_exp_bcast, op=nl.add)
        nisa.memset(aff_sb, value=0.0)
        nisa.dma_copy(
            dst=aff_sb,
            src=expert_affinities_masked.ap(
                pattern=[[1, P], [1, 1]],
                offset=0,
                vector_offset=aff_idx,
                indirect_dim=0,
            ),
            oob_mode=nisa.oob_mode.skip,
        )
        nisa.tensor_tensor(dst=r_sb, data1=r_sb, data2=aff_sb, op=nl.multiply)
        nisa.scalar_tensor_tensor(
            dst=y_half, data=y_half, op0=nl.multiply, operand0=r_sb, op1=nl.multiply, operand1=en_half
        )

        # Disjoint per-core accumulation into output[tok_ids, col_off:col_off+Hh]
        nisa.memset(old_half, value=0.0)
        nisa.dma_copy(
            dst=old_half,
            src=output.ap(
                pattern=[[H, P], [1, Hh]],
                offset=col_off,
                vector_offset=tok_ids,
                indirect_dim=0,
            ),
            oob_mode=nisa.oob_mode.skip,
        )
        if fp32_acc:
            nisa.tensor_tensor(dst=out_half, data1=y_half, data2=old_half, op=nl.add)
        else:
            nisa.tensor_copy(dst=out_half, src=y_half)
            nisa.tensor_tensor(dst=out_half, data1=out_half, data2=old_half, op=nl.add)
        nisa.dma_copy(
            dst=output.ap(
                pattern=[[H, P], [1, Hh]],
                offset=col_off,
                vector_offset=tok_ids,
                indirect_dim=0,
            ),
            src=out_half,
            oob_mode=nisa.oob_mode.skip,
        )
        nisa.tensor_scalar(dst=blk_idx, data=blk_idx, op0=nl.add, operand0=1)

    nl.fori_loop(0, cond_reg, _body)
    return output
