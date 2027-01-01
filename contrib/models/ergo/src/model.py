# SPDX-License-Identifier: Apache-2.0
"""Amazon Ergo (ErgoForCausalLM) for Trainium 2.

Layout on one trn2.48xlarge (TP = 64 logical cores):

* Attention: TP head sharding, one Q head per core, KV heads copied 8x.
  Sliding-window layers (window 512, RoPE) and global layers (every 4th, no
  RoPE). The checkpoint's interleaved-pair RoPE is turned into the half-split
  RoPE the fork's kernels use by permuting each head's Q/K rows at load time
  (``_rope_perm``); q.k is unchanged by a shared permutation.
* Routed experts: expert parallel, 256 / TP experts per core, each expert whole,
  so its output RMSNorm runs locally. MXFP4 experts are stored as exact FP8 +
  one scale per output row (``mxfp4.py``).
* Shared expert and the layer-0 dense MLP: TP over the intermediate dim.
* Residual stream in fp32 with Ergo's sandwich norms and gated residual.
* Prefill runs sequence parallel (tokens split over cores between layers);
  decode keeps tokens replicated.

Reference for the maths: transformers ``models/ergo/modeling_ergo.py``.

Files of the model: ``attention.py`` (``ErgoAttention`` and the switches only it reads), ``fp8_kv_write.py``
(the packed FP8 K write helpers), ``dcp_rows.py`` (DCP row chunking). This file keeps the norms, the dense MLP,
the decoder layer, the model, the loader and the registration, and imports the moved names again.
"""

import hashlib
import logging
import os

import numpy as np
import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group
from vllm.model_executor.models.interfaces import SupportsEagle3

import vllm_neuron.envs as envs
import vllm_neuron.functional as NF  # noqa: F401  (tests patch NF.<function> through this name)
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.prefill_pack import pack_size
from vllm_neuron.vllm.spec_decode.decorator import async_speculative_decoding
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from . import decode_opt as _decode_opt
from . import moe as _moe
from . import reduce as _reduce
from .config import (
    ErgoConfig,
    decode_flat,
    embed_dtype,
    head_rows,
    last_layer_attn_only,
    prefill_global_flat,
    route_local,
)
from .attention import (
    ErgoAttention,
    verify_attn_mode,
    verify_block_rows_enabled,
    verify_block_swa_enabled,
    verify_block_tiered_enabled,
)
# Names that moved out of this file and that tests, tools or other modules still import from it. The switch
# constants of attention.py are not here on purpose: a test that sets one patches ``ergo_neuron.attention``,
# the module that reads it. Neither are the three helpers a test replaces (_clamp_rows_narrow,
# _decode_write_index, _write_packed_k_bytes_lane_scatter): the replacement must go where ErgoAttention calls them.
from .attention import _rope_perm  # noqa: F401
from .dcp_rows import (  # noqa: F401
    _dcp_row_state,
    _kernel_call_fits_one_tile,
    dcp_row_chunks,
    dcp_rows_per_kernel_call,
)
from .fp8_kv_write import (  # noqa: F401
    _merge_packed_k_slots,
    _widen_block_table_for_packed_fp8,
    _write_packed_k,
    _write_packed_k_bytes,
    _write_packed_k_bytes_one_pass,
    _write_packed_k_bytes_one_pass_hoisted,
    _write_packed_k_words,
)
from .moe import ErgoMoE, relu2
from .mxfp4 import expert_fp8_format

logger = logging.getLogger(__name__)

_SHARD_LAYOUT = 2  # bump when a weight loader changes its output
# Prefill, MoE layers: reduce the routed and the shared partial in two collectives instead of joining them for one.
# The join copies both (128 MiB for a chunk of 2,048 in FP32) and the sum is split again at once; a second collective
# costs less than the copy by the published collective times. Off by default: no device timing yet.
_PREFILL_SPLIT_REDUCE = os.environ.get("VLLM_NEURON_ERGO_PREFILL_SPLIT_REDUCE", "0") == "1"
# Fused LNC2 NKI kernels for Ergo FP32 RMSNorm + ErgoResidualGate (kernels/norm_gate.py). Off by default until device-verified.
_FUSED_NORM_GATE = os.environ.get("VLLM_NEURON_ERGO_FUSED_NORM_GATE", "0") == "1"


def fused_post_ffn() -> bool:
    """``VLLM_NEURON_ERGO_FUSED_POST_FFN=1``: fuse MoE shared_norm + post_ffn_norm + FFN residual gate +
    next layer's input_layernorm in one LNC2 H-split NKI kernel (``kernels/post_ffn_epilogue.py``) for
    decode/verify steps with ``T <= 128``. Off by default."""
    return os.environ.get("VLLM_NEURON_ERGO_FUSED_POST_FFN", "0") == "1"


def fused_router() -> bool:
    """``VLLM_NEURON_ERGO_FUSED_ROUTER=1``: fuse post-attention RMSNorm + attention residual gate +
    pre-FFN RMSNorm + MoE router matmul + sigmoid in one LNC2 H-split NKI kernel
    (``kernels/prologue_router.py``) for decode/verify steps with ``T <= 128``. Off by default."""
    return os.environ.get("VLLM_NEURON_ERGO_FUSED_ROUTER", "0") == "1"


def prefill_fused_epilogue() -> bool:
    """``VLLM_NEURON_ERGO_PREFILL_FUSED_EPILOGUE=1``: extend ``FUSED_ROUTER`` (K1) and
    ``FUSED_POST_FFN`` (K1b) to SP prefill chunks where each core's local shard satisfies
    ``1 <= T_local <= 128`` (e.g. ``T=512..4096`` at ``TP=64``). Off by default."""
    return os.environ.get("VLLM_NEURON_ERGO_PREFILL_FUSED_EPILOGUE", "0") == "1"


def _use_fused_norm_gate(x: torch.Tensor) -> bool:
    if not _FUSED_NORM_GATE or x.dim() != 2 or x.shape[1] < 128:
        return False
    from vllm_neuron.utils.neuron_utils import can_run_kernel

    return can_run_kernel(x)


def _use_fused_router(
    x: torch.Tensor,
    is_decode: bool,
    dense: bool,
    attn_only: bool,
    dtype: torch.dtype,
    num_experts: int,
    sp: bool = False,
) -> bool:
    phase_ok = is_decode or (sp and prefill_fused_epilogue())
    if (
        not fused_router()
        or not phase_ok
        or dense
        or attn_only
        or dtype != torch.bfloat16
        or x.dim() != 2
        or not (1 <= x.shape[0] <= 128)
        or x.shape[1] % 256 != 0
        or not (1 <= num_experts <= 512)
    ):
        return False
    from vllm_neuron.utils.neuron_utils import can_run_kernel

    return can_run_kernel(x)


def _use_fused_post_ffn(
    x: torch.Tensor,
    is_decode: bool,
    dense: bool,
    attn_only: bool,
    has_next_norm: bool,
    dtype: torch.dtype,
    sp: bool = False,
) -> bool:
    phase_ok = is_decode or (sp and prefill_fused_epilogue())
    if (
        not fused_post_ffn()
        or not phase_ok
        or dense
        or attn_only
        or not has_next_norm
        or dtype != torch.bfloat16
        or x.dim() != 2
        or not (1 <= x.shape[0] <= 128)
        or x.shape[1] % 2 != 0
    ):
        return False
    from vllm_neuron.utils.neuron_utils import can_run_kernel

    return can_run_kernel(x)


def warn_block_verify_with_flat() -> bool:
    """Log (and return True) when ``VLLM_NEURON_ERGO_DECODE_FLAT=1`` meets ``VLLM_NEURON_ERGO_VERIFY_ATTN=block``.

    A plain decode step is then flat, but a DSpark verify block keeps the mask of the whole table width: the flat
    step builds its mask on the chip from one-token rows only. The default ``rows`` form serves verify steps through
    the flat path through the fused library decode kernel."""
    if not (decode_flat() and verify_attn_mode() == "block"):
        return False
    logger.warning(
        "[ergo] VLLM_NEURON_ERGO_DECODE_FLAT=1 with VLLM_NEURON_ERGO_VERIFY_ATTN=block: a plain decode step is flat, "
        "but a DSpark verify block keeps the mask of the whole table width, without the flat or exact gain. "
        "VLLM_NEURON_ERGO_VERIFY_ATTN=rows (the default) serves verify steps through both."
    )
    return True


def _checkpoint_fingerprint(path: str) -> str:
    """Short id of a checkpoint: its real path plus the size and mtime of its config and index."""
    h = hashlib.sha1(os.path.realpath(path).encode())
    for name in ("config.json", "model.safetensors.index.json"):
        f = os.path.join(path, name)
        if os.path.exists(f):
            st = os.stat(f)
            h.update(f"{name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:10]


# =============================================================================
# Norms, gates, RoPE
# =============================================================================


def rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x * weight.float() if weight is not None else x


class ErgoRMSNorm(nn.Module):
    """RMSNorm in fp32 with an fp32 weight (the checkpoint stores fp32)."""

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_fp32(x, self.weight, self.eps)


def _gate_loader(which: str) -> SafetensorsWeightLoader:
    """Ergo's residual gate ``a * branch + b * residual`` from the learned
    ``w``: ``a = sigmoid(w)``, ``b = sqrt(1 + a) * exp(-softplus(w) / 2)``.
    Both are constants, so they are computed once at load."""

    def transform(slices, rank):
        w = slices[0][:].to(torch.float64)
        a = torch.sigmoid(w)
        if which == "branch":
            return a.float()
        return (torch.sqrt(1.0 + a) * torch.exp(-0.5 * nn.functional.softplus(w))).float()

    return SafetensorsWeightLoader(transform=transform)


class ErgoResidualGate(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.branch = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.residual = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        set_weight_loader(self.branch, _gate_loader("branch"))
        set_weight_loader(self.residual, _gate_loader("residual"))

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return self.branch * branch + self.residual * residual


def _rope_tables(theta: float, head_dim: int) -> tuple[torch.Tensor, ...]:
    """cos/sin of f_i * (1024 * h) and f_i * l, h, l in [0, 1024), made in float64.

    The device then only multiplies and adds table rows (angle addition), so
    positions up to 1M keep ~1e-7 phase error, like the reference's fp64
    angles, and no large-argument sin/cos runs on the device.
    """
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    idx = np.arange(1024, dtype=np.float64)[:, None]
    hi, lo = idx * 1024.0 * inv[None, :], idx * inv[None, :]
    return tuple(
        torch.tensor(t, dtype=torch.float32)
        for t in (np.cos(hi), np.sin(hi), np.cos(lo), np.sin(lo))
    )


class ErgoRotaryEmbedding(nn.Module):
    """Half-split cos/sin ``[T, head_dim]`` (``cat(freqs, freqs)`` layout).

    The tables are buffers (not module-level state) so torch.compile sees plain
    graph inputs and installs no guards on Python containers.
    """

    _NAMES = ("cos_hi", "sin_hi", "cos_lo", "sin_lo")

    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.theta, self.head_dim = config.rope_theta, config.head_dim
        for name, t in zip(self._NAMES, _rope_tables(self.theta, self.head_dim)):
            self.register_buffer(name, t, persistent=False)

    def materialize(self) -> None:
        """(Re)build the tables as real CPU tensors. The runner builds the model
        on the meta device, so the buffers made in __init__ hold no data."""
        for name, t in zip(self._NAMES, _rope_tables(self.theta, self.head_dim)):
            setattr(self, name, t)

    def forward(self, positions: torch.Tensor, dtype: torch.dtype):
        pos = positions.to(torch.int64)
        hi = torch.clamp(torch.div(pos, 1024, rounding_mode="floor"), 0, 1023)
        lo = pos - hi * 1024
        ch, sh = self.cos_hi.index_select(0, hi), self.sin_hi.index_select(0, hi)
        cl, sl = self.cos_lo.index_select(0, lo), self.sin_lo.index_select(0, lo)
        cos = ch * cl - sh * sl
        sin = sh * cl + ch * sl
        cos = torch.cat((cos, cos), dim=-1)
        sin = torch.cat((sin, sin), dim=-1)
        return cos.to(dtype), sin.to(dtype)




# =============================================================================
# Layer-0 dense MLP (ReLU^2, no gate), TP over the intermediate dim
# =============================================================================


class ErgoDenseMLP(nn.Module):
    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        tp = self.tp_group.world_size
        inter = config.first_dense_intermediate_size // tp
        self.up_weight = nn.Parameter(torch.empty(config.hidden_size, inter, dtype=config.torch_dtype))
        self.down_weight = nn.Parameter(torch.empty(inter, config.hidden_size, dtype=config.torch_dtype))
        # checkpoint: up [I, H] (out, in), down [H, I]
        set_weight_loader(
            self.up_weight,
            sharding_weight_loader(shard_dim=1, shard_size=inter, num_shards=tp, is_storage_transposed=True),
        )
        set_weight_loader(
            self.down_weight,
            sharding_weight_loader(shard_dim=0, shard_size=inter, num_shards=tp, is_storage_transposed=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [T, H] bf16 (all tokens). Returns the partial sum [T, H]."""
        return relu2(x @ self.up_weight).to(x.dtype) @ self.down_weight


# =============================================================================
# Decoder layer
# =============================================================================


class ErgoDecoderLayer(nn.Module):
    def __init__(self, config: ErgoConfig, layer_idx: int):
        super().__init__()
        H, eps = config.hidden_size, config.rms_norm_eps
        self.layer_idx = layer_idx
        self.dtype = config.torch_dtype
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.fp32_collectives = envs.VLLM_NEURON_ERGO_FP32_COLLECTIVES
        self.self_attn = ErgoAttention(config, layer_idx)
        self.dense = config.is_dense(layer_idx)
        self.mlp = ErgoDenseMLP(config) if self.dense else ErgoMoE(config, layer_idx=layer_idx)
        self.input_layernorm = ErgoRMSNorm(H, eps)
        self.post_attention_layernorm = ErgoRMSNorm(H, eps)
        self.pre_feedforward_layernorm = ErgoRMSNorm(H, eps)
        self.post_feedforward_layernorm = ErgoRMSNorm(H, eps)
        self.attention_residual_gate = ErgoResidualGate(H)
        self.feedforward_residual_gate = ErgoResidualGate(H)
        # Layer trace (debug): stop after the attention block. Set by ErgoModel on the
        # last layer only; a plain Python bool, so a traced forward specialises on it.
        self.attn_only = False

    def _ffn_moe_partials(
        self, x: torch.Tensor, is_decode: bool, token_mask=None, routing=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduced MoE ``(routed, shared)`` FP32 tensors before ``shared_norm`` and sum."""
        sp = not is_decode and self.world_size > 1
        if sp and routing is not None:
            # Fused prefill prologue router (VLLM_NEURON_ERGO_PREFILL_FUSED_EPILOGUE=1) produced
            # this core's [T_local, 2k] routing shard; all-gather to [T, 2k] before MoE.
            routing = self.tp_group.all_gather(routing, dim=0)
        elif sp and routing is None and route_local():
            # Route this core's own rows and gather the routing (weights and ids, [T, 2k] fp32), not
            # route every row on every core. Rows are independent, so the values are the same.
            routing = self.tp_group.all_gather(self.mlp.route_rows(x), dim=0)
        if sp:
            x = self.tp_group.all_gather(x, dim=0)
        # MoE: routed partial (EP) and shared partial (TP).
        # The kernels return the routed partial in FP32: with FP32 accumulation on it enters the
        # collective unrounded (no BF16 downcast in between); off keeps the old BF16 tensor.
        dt = torch.float32 if (_reduce.fp32_reduce(is_decode) or getattr(self, "fp32_collectives", False)) else self.dtype
        # Split & overlap shared collective before routed MoE when:
        #   - decode (world_size > 1): keeping each ALLREDUCE at 1x hidden (1.05 MB at T=32) stays on
        #     the Mesh collective (~0.06 ms) instead of crossing into RDH (~0.22 ms at 2.10 MB), and
        #     launching shared first overlaps its collective with moe_tkg;
        #   - prefill with VLLM_NEURON_ERGO_PREFILL_SPLIT_REDUCE=1: launching the TP-balanced shared
        #     reduce_scatter before bwmm_shard_on_I overlaps it with routed MoE compute (~0.37 ms/layer).
        split_overlap = self.world_size > 1 and (is_decode or (sp and _PREFILL_SPLIT_REDUCE))
        if split_overlap:
            reduce_fn = _reduce.reduce_scatter if sp else _reduce.all_reduce
            if "forward" in self.mlp.__dict__ or not hasattr(self.mlp, "forward_shared"):
                routed, shared = self.mlp(x, token_mask) if routing is None else self.mlp(x, token_mask, routing)
                shared = reduce_fn(self.tp_group, shared.to(dt), is_decode, **({"dim": 0} if sp else {})).float()
                routed = reduce_fn(self.tp_group, routed.to(dt), is_decode, **({"dim": 0} if sp else {})).float()
            else:
                shared = self.mlp.forward_shared(x).to(dt)
                shared = reduce_fn(self.tp_group, shared, is_decode, **({"dim": 0} if sp else {})).float()
                routed = self.mlp.forward_routed(x, token_mask, routing).to(dt)
                routed = reduce_fn(self.tp_group, routed, is_decode, **({"dim": 0} if sp else {})).float()
            return routed, shared
        routed, shared = self.mlp(x, token_mask) if routing is None else self.mlp(x, token_mask, routing)
        both = torch.cat([routed.to(dt), shared.to(dt)], dim=-1)
        if self.world_size > 1:
            if sp:
                both = _reduce.reduce_scatter(self.tp_group, both, is_decode, dim=0)
            else:
                both = _reduce.all_reduce(self.tp_group, both, is_decode)
        routed, shared = both.float().chunk(2, dim=-1)
        return routed, shared

    def _ffn(self, x: torch.Tensor, is_decode: bool, token_mask=None, routing=None) -> torch.Tensor:
        """x: this core's tokens (all tokens in decode, a token shard in prefill)."""
        sp = not is_decode and self.world_size > 1
        if self.dense:
            if sp:
                x = self.tp_group.all_gather(x, dim=0)
            out = self.mlp(x)
            if self.world_size > 1:
                if getattr(self, "fp32_collectives", False):
                    out = out.float()
                if sp:
                    out = _reduce.reduce_scatter(self.tp_group, out, is_decode, dim=0)
                else:
                    out = _reduce.all_reduce(self.tp_group, out, is_decode)
            return out.float()
        routed, shared = self._ffn_moe_partials(x, is_decode, token_mask, routing)
        return routed + self.mlp.shared_norm(shared)

    def forward(
        self,
        hidden_states,
        positions,
        position_embeddings,
        attn_metadata,
        is_decode,
        token_mask=None,
        pre_normed_x=None,
        next_input_norm_weight=None,
    ):
        residual = hidden_states
        sp = not is_decode and self.world_size > 1
        use_k1 = _use_fused_router(
            hidden_states,
            is_decode=is_decode,
            dense=self.dense,
            attn_only=self.attn_only,
            dtype=self.dtype,
            num_experts=0 if self.dense else self.mlp.num_experts,
            sp=sp,
        )
        use_k1b = _use_fused_post_ffn(
            hidden_states,
            is_decode=is_decode,
            dense=self.dense,
            attn_only=self.attn_only,
            has_next_norm=next_input_norm_weight is not None,
            dtype=self.dtype,
            sp=sp,
        )
        if _use_fused_norm_gate(hidden_states):
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
            from vllm_neuron.utils.hardware_config import get_logical_nc_config

            from .kernels.norm_gate import (
                ergo_post_norm_gate_kernel,
                ergo_post_norm_gate_pre_norm_kernel,
                ergo_rmsnorm_kernel,
            )

            lnc = get_logical_nc_config()
            if pre_normed_x is not None:
                x = pre_normed_x
            else:
                x = wrap_nki(ergo_rmsnorm_kernel)[lnc](
                    hidden_states,
                    self.input_layernorm.weight.unsqueeze(0),
                    self.input_layernorm.eps,
                    self.dtype == torch.bfloat16,
                )
                x = x[0] if isinstance(x, (tuple, list)) else x
                if self.dtype != torch.bfloat16:
                    x = x.to(self.dtype)
            x = self.self_attn(x, positions, position_embeddings, attn_metadata, is_decode)
            if self.attn_only:
                out = wrap_nki(ergo_post_norm_gate_kernel)[lnc](
                    x,
                    residual,
                    self.post_attention_layernorm.weight.unsqueeze(0),
                    self.attention_residual_gate.branch.unsqueeze(0),
                    self.attention_residual_gate.residual.unsqueeze(0),
                    self.post_attention_layernorm.eps,
                )
                return out[0] if isinstance(out, (tuple, list)) else out
            routing = None
            if use_k1:
                from .kernels.prologue_router import ergo_prologue_router_kernel, pack_router_scores

                hidden_states, x, scores = wrap_nki(ergo_prologue_router_kernel)[lnc](
                    x.contiguous(),
                    residual.contiguous(),
                    self.post_attention_layernorm.weight,
                    self.attention_residual_gate.branch,
                    self.attention_residual_gate.residual,
                    self.pre_feedforward_layernorm.weight,
                    self.mlp.router_weight,
                    self.post_attention_layernorm.eps,
                )
                routing = pack_router_scores(
                    scores, self.mlp.router_bias, self.mlp.top_k, self.mlp.scale, self.dtype
                )
            elif self.dtype == torch.bfloat16:
                hidden_states, x = wrap_nki(ergo_post_norm_gate_pre_norm_kernel)[lnc](
                    x,
                    residual,
                    self.post_attention_layernorm.weight.unsqueeze(0),
                    self.attention_residual_gate.branch.unsqueeze(0),
                    self.attention_residual_gate.residual.unsqueeze(0),
                    self.pre_feedforward_layernorm.weight.unsqueeze(0),
                    self.post_attention_layernorm.eps,
                )
            else:
                hidden_states = wrap_nki(ergo_post_norm_gate_kernel)[lnc](
                    x,
                    residual,
                    self.post_attention_layernorm.weight.unsqueeze(0),
                    self.attention_residual_gate.branch.unsqueeze(0),
                    self.attention_residual_gate.residual.unsqueeze(0),
                    self.post_attention_layernorm.eps,
                )
                hidden_states = (
                    hidden_states[0] if isinstance(hidden_states, (tuple, list)) else hidden_states
                )
                x = self.pre_feedforward_layernorm(hidden_states).to(self.dtype)
            residual = hidden_states
            if use_k1b:
                from .kernels.post_ffn_epilogue import ergo_post_ffn_epilogue_kernel

                routed, shared = self._ffn_moe_partials(x, is_decode, token_mask, routing=routing)
                return wrap_nki(ergo_post_ffn_epilogue_kernel)[lnc](
                    routed.contiguous(),
                    shared.contiguous(),
                    residual.contiguous(),
                    self.mlp.shared_norm_weight,
                    self.post_feedforward_layernorm.weight,
                    self.feedforward_residual_gate.branch,
                    self.feedforward_residual_gate.residual,
                    next_input_norm_weight,
                    self.post_feedforward_layernorm.eps,
                )
            x = self._ffn(x, is_decode, token_mask, routing=routing)
            out = wrap_nki(ergo_post_norm_gate_kernel)[lnc](
                x,
                residual,
                self.post_feedforward_layernorm.weight.unsqueeze(0),
                self.feedforward_residual_gate.branch.unsqueeze(0),
                self.feedforward_residual_gate.residual.unsqueeze(0),
                self.post_feedforward_layernorm.eps,
            )
            return out[0] if isinstance(out, (tuple, list)) else out

        x = pre_normed_x if pre_normed_x is not None else self.input_layernorm(hidden_states).to(self.dtype)
        x = self.self_attn(x, positions, position_embeddings, attn_metadata, is_decode)
        routing = None
        if use_k1:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
            from vllm_neuron.utils.hardware_config import get_logical_nc_config

            from .kernels.prologue_router import ergo_prologue_router_kernel, pack_router_scores

            lnc = get_logical_nc_config()
            hidden_states, x, scores = wrap_nki(ergo_prologue_router_kernel)[lnc](
                x.contiguous(),
                residual.contiguous(),
                self.post_attention_layernorm.weight,
                self.attention_residual_gate.branch,
                self.attention_residual_gate.residual,
                self.pre_feedforward_layernorm.weight,
                self.mlp.router_weight,
                self.post_attention_layernorm.eps,
            )
            routing = pack_router_scores(
                scores, self.mlp.router_bias, self.mlp.top_k, self.mlp.scale, self.dtype
            )
            residual = hidden_states
        else:
            x = self.post_attention_layernorm(x)
            hidden_states = self.attention_residual_gate(x, residual)
            if self.attn_only:
                return hidden_states

            residual = hidden_states
            x = self.pre_feedforward_layernorm(hidden_states).to(self.dtype)
        if use_k1b:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
            from vllm_neuron.utils.hardware_config import get_logical_nc_config

            from .kernels.post_ffn_epilogue import ergo_post_ffn_epilogue_kernel

            routed, shared = self._ffn_moe_partials(x, is_decode, token_mask, routing=routing)
            lnc = get_logical_nc_config()
            return wrap_nki(ergo_post_ffn_epilogue_kernel)[lnc](
                routed.contiguous(),
                shared.contiguous(),
                residual.contiguous(),
                self.mlp.shared_norm_weight,
                self.post_feedforward_layernorm.weight,
                self.feedforward_residual_gate.branch,
                self.feedforward_residual_gate.residual,
                next_input_norm_weight,
                self.post_feedforward_layernorm.eps,
            )
        x = self._ffn(x, is_decode, token_mask, routing=routing)
        x = self.post_feedforward_layernorm(x)
        return self.feedforward_residual_gate(x, residual)


# =============================================================================
# Backbone + LM head
# =============================================================================


def head_rows_apply(sp: bool, num_sampled, num_tokens: int) -> bool:
    """Whether a chunk of ``num_tokens`` rows takes the sampled-rows head (VLLM_NEURON_ERGO_HEAD_ROWS).

    Only a prefill chunk split over the cores, and only when the sampled rows are at most half
    the chunk (the sum over cores costs about two gathers per byte). Static shapes only, so the
    graph traces the same every time.
    """
    return bool(sp) and head_rows() and num_sampled is not None and 2 * num_sampled <= num_tokens


def gather_sampled_rows(group, local: torch.Tensor, positions: torch.Tensor, rank) -> torch.Tensor:
    """Rows ``positions`` of the chunk whose token shards ``local`` ([n, H], core ``rank`` holds rows
    ``rank * n`` onwards) sit on the cores of ``group``; every core gets all of them, ``[S, H]``.

    Each core fills the rows it owns and zeros the rest, then the sum over cores adds one value to
    exact zeros: the result equals the gather of the whole chunk followed by an ``index_select``.
    """
    n = local.shape[0]
    local_pos = positions.to(torch.int64).reshape(-1) - torch.as_tensor(rank).to(torch.int64).reshape(-1)[:1] * n
    owned = (local_pos >= 0) & (local_pos < n)
    rows = local.index_select(0, local_pos.clamp(0, n - 1))
    rows = torch.where(owned.unsqueeze(1), rows, torch.zeros_like(rows))
    out = group.all_reduce(rows)  # in place or out of place, depending on the communicator
    return rows if out is None else out


class ErgoModel(nn.Module):
    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=embed_dtype(),
            tp_group=self.tp_group.device_group,
            reduce_dtype=torch.float32,
        )  # vocab-sharded; the table is FP32 unless VLLM_NEURON_ERGO_EMBED_DTYPE=bf16; the sum over ranks
        # (one nonzero row plus zeros) and the output are FP32 in both cases; the module sets its own loader
        self.layers = nn.ModuleList(
            [ErgoDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = ErgoRotaryEmbedding(config)
        # Layers whose input stream a speculative drafter reads (set by the runner).
        self.aux_hidden_state_layers: list[int] = []
        if last_layer_attn_only():
            self.layers[-1].attn_only = True
        # One line per start, for the run log (the gate's evidence of FP32 reductions).
        logger.info(_reduce.describe(self.world_size, config.num_hidden_layers, config.num_dense_blocks))

    def initialize_runtime_process_groups(self) -> None:
        """Pre-initialize opt-in runtime collective subgroups outside ``torch.device('meta')``
        and before graph tracing (no-op when ``VLLM_NEURON_ERGO_HIERARCHICAL_AR=0``)."""
        from .comm import get_hierarchical_ar_groups, hierarchical_ar_enabled

        if hierarchical_ar_enabled():
            get_hierarchical_ar_groups(self.tp_group)

    def forward(self, input_ids, positions, attn_metadata, rank, is_decode, sampling_positions=None):
        """Returns ``(hidden_states, aux)``: the final normed states of all tokens,
        and the residual stream entering each layer of ``aux_hidden_state_layers``
        (BF16, all tokens), concatenated on the last dim, or None.

        With VLLM_NEURON_ERGO_HEAD_ROWS=1 and ``sampling_positions`` given (see
        ``head_rows_apply``), a split prefill chunk returns only those rows of the states:
        ``[S, H]`` instead of all tokens."""
        sp = not is_decode and self.world_size > 1
        hidden_states = self.embed_tokens(input_ids, scatter_tokens=sp, rank=rank).float()
        position_embeddings = self.rotary_emb(positions, dtype=self.config.torch_dtype)
        # Bucket padding rows write to the null block (slot 0). Layer 0 is a
        # sliding-window layer, never DCP-sharded, so every real token there has
        # a real slot. The MoE drops padding rows from routing, so they wake no
        # expert (decode skips idle experts; prefill runs routed blocks only).
        md0 = attn_metadata.get(self.layers[0].self_attn.layer_name) if attn_metadata else None
        token_mask = md0["slot_mapping"] > 0 if md0 is not None else None
        aux = []
        pre_normed_x = None
        use_post_ffn_flag = (is_decode or (sp and prefill_fused_epilogue())) and fused_post_ffn()
        num_layers = len(self.layers)
        for idx, layer in enumerate(self.layers):
            if idx in self.aux_hidden_state_layers:
                aux.append(hidden_states.to(self.config.torch_dtype))
            next_norm_w = (
                self.layers[idx + 1].input_layernorm.weight
                if (use_post_ffn_flag and idx + 1 < num_layers and not layer.dense and not layer.attn_only)
                else None
            )
            if pre_normed_x is not None or next_norm_w is not None:
                out = layer(
                    hidden_states,
                    positions,
                    position_embeddings,
                    attn_metadata,
                    is_decode,
                    token_mask,
                    pre_normed_x=pre_normed_x,
                    next_input_norm_weight=next_norm_w,
                )
                if isinstance(out, tuple) and len(out) == 2:
                    hidden_states, pre_normed_x = out
                else:
                    hidden_states = out[0] if isinstance(out, (tuple, list)) else out
                    pre_normed_x = None
            else:
                hidden_states = layer(
                    hidden_states, positions, position_embeddings, attn_metadata, is_decode, token_mask
                )
        hidden_states = self.norm(hidden_states)
        aux = torch.cat(aux, dim=-1) if aux else None
        if sp:
            if head_rows_apply(sp, None if sampling_positions is None else sampling_positions.shape[0],
                               hidden_states.shape[0] * self.world_size):
                hidden_states = gather_sampled_rows(self.tp_group, hidden_states, sampling_positions, rank)
            else:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            if aux is not None:  # one gather for all captured layers
                aux = self.tp_group.all_gather(aux, dim=0)
        return hidden_states, aux


@async_speculative_decoding
class ErgoForCausalLM(nn.Module, SupportsEagle3):
    """Ergo target. SupportsEagle3 here means "returns auxiliary hidden states":
    a DSpark drafter reads the residual stream of the layers it names
    (set_aux_hidden_state_layers). @async_speculative_decoding appends the last
    accepted token on verify steps, as the runner expects."""
    # --kv-cache-dtype-skip-layers: _load_kv_cache_scales and the attention
    # read/write follow kv_cache_dtype_for_layer per layer (the runner checks this).
    supports_kv_cache_dtype_skip_layers = True

    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.config = config
        if len(config.layer_types) != config.num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(config.layer_types)} entries for "
                f"{config.num_hidden_layers} layers"
            )
        if pack_size() > 1 and not prefill_global_flat():
            raise ValueError(
                "VLLM_NEURON_PREFILL_PACK needs VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT=1: the global layers read "
                "several requests' priors in one chunk only through the flat prefill path"
            )
        warn_block_verify_with_flat()
        if prefill_global_flat() and config.max_position_embeddings >= 262144:
            logger.warning(
                "[ergo] VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT=1 with max_position_embeddings=%d "
                "statically unrolls nkilib attention_cte across all %d global layers "
                "(4 heads x 8 sections x S/128 Q-groups), which can inflate prefill NEFF "
                "DMA-ring HBM spill to ~1.5 GB at T=2048. For multi-bucket decode on 24 GiB/core "
                "HBM, prefer VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT=0 with "
                "VLLM_NEURON_ERGO_PREFILL_QKV_PE_TRANSPOSE=1 and VLLM_NEURON_CP_SEG_MAX=1024.",
                config.max_position_embeddings,
                sum(1 for t in config.layer_types if t != "sliding_attention"),
            )
        if os.environ.get("VLLM_NEURON_ERGO_NUM_LAYERS", "").strip():
            logger.warning(
                "[ergo] VLLM_NEURON_ERGO_NUM_LAYERS is set: building only the first %d decoder "
                "layers. The output is not that of the full model.", config.num_hidden_layers,
            )
        if last_layer_attn_only():
            logger.warning(
                "[ergo] VLLM_NEURON_ERGO_LAST_LAYER_ATTN_ONLY is set: the last built layer "
                "skips its MLP. The output is not that of the full model."
            )
        self.model = ErgoModel(config)
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
        )
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config, process_group=self.tp_group.device_group
            )
        # speculative_config rejection_sample_method="synthetic": per-position
        # conditional rates for the traced rejection sampler (None => real
        # acceptance). Read at construction, where the worker sets the vLLM config.
        from vllm_neuron.nn.rejection_sampler import resolve_synthetic_conditional_rates

        self._synthetic_conditional_rates = resolve_synthetic_conditional_rates()
        self._log_decode_opt_level()

    def initialize_runtime_process_groups(self) -> None:
        """Forward runtime process-group initialization to ``ErgoModel``."""
        self.model.initialize_runtime_process_groups()

    def _log_decode_opt_level(self) -> None:
        """Check VLLM_NEURON_DECODE_OPT_LEVEL at construction, so a typo fails before the
        weights load, and say once what the switch does."""
        level = _decode_opt.decode_opt_level()
        if level is None:
            return
        explicit = False
        try:
            from vllm.config import get_current_vllm_config

            explicit = bool(
                getattr(get_current_vllm_config(), "_neuron_optimization_level_explicit", False)
            )
        except Exception:  # noqa: BLE001 (no engine config, e.g. host tests)
            pass
        if explicit:
            logger.warning(
                "[ergo] %s=%d has no effect: --optimization-level was given, so every graph "
                "keeps that level.", _decode_opt.ENV_VAR, level,
            )
        else:
            logger.warning(
                "[ergo] decode graphs compile at -O%d (%s); prefill and the other graphs keep "
                "the base level. The NEFF cache key may not include the compiler flags, so a "
                "cache directory that holds NEFFs of another level can serve them here or be "
                "overwritten. Use an empty TORCH_NEURONX_NEFF_CACHE_DIR (now %r) for this level "
                "only.", level, _decode_opt.ENV_VAR,
                os.environ.get("TORCH_NEURONX_NEFF_CACHE_DIR", "(unset: backend default)"),
            )

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Per-graph neuronx-cc arguments (the runner calls this unless ``--optimization-level``
        is given). ``None`` means "base arguments": every graph but the plain decode graph, and
        the decode graph too while ``VLLM_NEURON_DECODE_OPT_LEVEL`` is unset (see
        ``decode_opt.py``)."""
        return _decode_opt.compiler_args_for(graph_type, base)

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        return cls(ErgoConfig.from_configs(hf_config, neuron_config))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ):
        positions = positions.to(torch.int32)
        md0 = attn_metadata["layers.0.self_attn"]
        max_query_len = md0["max_query_len"]
        is_decode = max_query_len <= md0["decode_token_threshold"]
        T = input_ids.shape[0]
        if not is_decode and self.world_size > 1 and T % self.world_size:
            raise ValueError(f"prefill bucket {T} must be a multiple of TP={self.world_size}")

        rows_only = head_rows_apply(
            not is_decode and self.world_size > 1,
            None if sampling_positions is None else sampling_positions.shape[0],
            T,
        )
        if rows_only:  # the model returns only the sampled rows
            h, aux = self.model(input_ids, positions, attn_metadata, rank, is_decode, sampling_positions)
        else:
            hidden_states, aux = self.model(input_ids, positions, attn_metadata, rank, is_decode)
            if is_decode and max_query_len == 1 and spec_decode_metadata is None and (
                hidden_states.shape[0] == sampling_positions.shape[0]
            ):
                h = hidden_states
            else:
                h = torch.index_select(hidden_states, 0, sampling_positions)
        logits = self.lm_head(h.to(self.config.torch_dtype))

        # Return shapes the V1 runner parses (neuron_model_runner, model output
        # parsing): with aux states the runner expects them in second place.
        if self.on_device_sampling_config is None:
            return (logits.float(), aux) if aux is not None else logits.float()
        sampled = self.sampler(logits, sampling_params, logit_mask=logit_mask, tp_rank=rank)
        gathered = self.tp_group.all_gather(logits, dim=1) if self._gather_logits else None
        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            accepted = rejection_sampler(
                spec_decode_metadata,
                sampled,
                synthetic_conditional_rates=self._synthetic_conditional_rates,
            )
            return (accepted, aux, gathered) if aux is not None else accepted
        if aux is not None:
            return sampled, aux, gathered
        return sampled, gathered

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        if layers is not None:
            self.model.aux_hidden_state_layers = list(layers)

    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        if self.model.aux_hidden_state_layers:
            return tuple(self.model.aux_hidden_state_layers)
        num_layers = len(self.model.layers)
        return (2, num_layers // 2, num_layers - 3)

    # -- KV cache -------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        return KVSpec(
            layers=[
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_kv_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=layer.self_attn.sliding_window,
                    chunk_size=None,
                )
                for i, layer in enumerate(self.model.layers)
            ]
        )

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            name = f"layers.{i}.self_attn"
            if name not in kv_caches:
                raise KeyError(f"KV cache for layer {name} not initialized")
            k_cache, v_cache = kv_caches[name][0], kv_caches[name][1]
            attn = layer.self_attn
            # FP8 layer bound as a uint8 carrier (runner, --kv-cache-dtype-skip-layers).
            attn._kv_view = getattr(self, "_kv_cache_views", {}).get(name)
            attn.k_cache = k_cache
            attn.v_cache = v_cache
            # The runner allocates K one dim higher (swizzled pairs) when
            # neuron_config fp8_packed_kv is set with an FP8 KV cache.
            attn.fp8_packed = attn.k_cache.dim() == attn.v_cache.dim() + 1

    # -- weights --------------------------------------------------------------

    def _mappings(self) -> dict:
        m = {
            "model.embed_tokens.weight": "tok_embeddings.weight",
            "model.norm.weight": "norm.weight",
            "lm_head.weight": "output.weight",
        }
        for i, layer in enumerate(self.model.layers):
            p, c = f"model.layers.{i}", f"layers.{i}"
            m[f"{p}.self_attn.qkv_proj_weight"] = f"{c}.attention.wqkv.weight"
            m[f"{p}.self_attn.o_proj_weight"] = f"{c}.attention.wo.weight"
            m[f"{p}.self_attn.q_norm_weight"] = f"{c}.attention.q_norm.weight"
            m[f"{p}.self_attn.k_norm_weight"] = f"{c}.attention.k_norm.weight"
            m[f"{p}.input_layernorm.weight"] = f"{c}.attention_norm.weight"
            m[f"{p}.post_attention_layernorm.weight"] = f"{c}.post_attention_norm.weight"
            m[f"{p}.pre_feedforward_layernorm.weight"] = f"{c}.ffn_norm.weight"
            m[f"{p}.post_feedforward_layernorm.weight"] = f"{c}.post_ffn_norm.weight"
            for g, key in (
                ("attention_residual_gate", "post_attention_residual"),
                ("feedforward_residual_gate", "post_ffn_residual"),
            ):
                m[f"{p}.{g}.branch"] = f"{c}.{key}.scale"
                m[f"{p}.{g}.residual"] = f"{c}.{key}.scale"
            if layer.dense:
                m[f"{p}.mlp.up_weight"] = f"{c}.feed_forward.up.weight"
                m[f"{p}.mlp.down_weight"] = f"{c}.feed_forward.down.weight"
            else:
                m.update(layer.mlp.mappings(p, c))
        return m

    def _shard_cache_path(self, checkpoint_path: str) -> str | None:
        """Per-rank cache of converted weights (MXFP4->FP8 done once), opt-in
        via VLLM_NEURON_ERGO_SHARD_CACHE=<dir>. Keyed by the checkpoint and the
        expert FP8 format (VLLM_NEURON_ERGO_EXPERT_FP8) and the embedding dtype
        (VLLM_NEURON_ERGO_EMBED_DTYPE; the tag of the default FP32 is unchanged), so
        another checkpoint or format never loads these. Bump _SHARD_LAYOUT when a loader
        changes what it produces."""
        root = os.environ.get("VLLM_NEURON_ERGO_SHARD_CACHE")
        if not root:
            return None
        tag = (
            f"tp{self.world_size}_L{len(self.model.layers)}_v{_SHARD_LAYOUT}_{expert_fp8_format()}"
            f"{'_embbf16' if self.model.embed_tokens.weight.dtype == torch.bfloat16 else ''}"
            f"_{_checkpoint_fingerprint(checkpoint_path)}"
        )
        if _moe._EXPERTS_MXFP4:
            tag += "_mx4"
        from .expert_placement import expert_perm_path, permutation_file_fingerprint

        perm_path = expert_perm_path()
        if perm_path is not None:
            tag += f"_perm{permutation_file_fingerprint(perm_path)}"
        return os.path.join(root, tag, f"rank{self.rank:02d}.safetensors")

    def load_weights(self, checkpoint_path: str, device: torch.device, cache_dir: str | None) -> None:
        from safetensors.torch import load_file, save_file

        self.model.rotary_emb.materialize()
        cached = self._shard_cache_path(checkpoint_path)
        if cached and os.path.exists(cached):
            state = load_file(cached, device=str(device) if device.type == "cpu" else "cpu")
            logger.info("[ergo] rank %d: weights from shard cache %s", self.rank, cached)
        else:
            checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
            state = checkpoint.load_sharded_pipelined(
                self.rank, self.world_size, self, self._mappings(), device
            ).state_dict
            flushed = sum(
                getattr(layer.mlp, "load_stats", {}).get("clamped", 0) for layer in self.model.layers
            )
            if _moe._EXPERTS_MXFP4:
                logger.info(
                    "[ergo] rank %d: loaded native MXFP4 routed experts (0 blocks set to zero; see mx4.py)",
                    self.rank,
                )
            elif flushed:
                logger.info(
                    "[ergo] rank %d: set %d MXFP4 blocks to zero (e4m3 experts: scale more than 13 binades "
                    "below their row's largest; see mxfp4.py)", self.rank, flushed,
                )
            if cached:
                os.makedirs(os.path.dirname(cached), exist_ok=True)
                save_file({k: v.detach().cpu().contiguous() for k, v in state.items()}, cached + ".tmp")
                os.replace(cached + ".tmp", cached)
        self._load_kv_cache_scales(device)
        missing, unexpected = self.load_state_dict(state, strict=False, assign=True)
        missing = [k for k in missing if "k_cache" not in k and "v_cache" not in k]
        if missing:
            logger.warning("[ergo] params without checkpoint data: %s", missing[:20])
        for layer in self.model.layers:
            if hasattr(layer.mlp, "materialize_cte_scales"):
                layer.mlp.materialize_cte_scales()
        logger.info("[ergo] loaded %d tensors on rank %d", len(state), self.rank)

    def load_weights_lite(self, checkpoint_path: str, device: torch.device, cache_dir: str | None) -> None:
        self.model.rotary_emb.materialize()
        # CPU compile moves the model to meta afterwards, but the KV scales are plain attributes, not buffers: built on
        # the CPU they meet meta K/V rows in _write_kv ("Tensor device mismatch"). Build them on meta there.
        from vllm_neuron import envs as _neuron_envs
        self._load_kv_cache_scales(torch.device("meta") if _neuron_envs.VLLM_NEURON_CPU_COMPILE else device)
        for layer in self.model.layers:
            if hasattr(layer.mlp, "materialize_cte_scales"):
                layer.mlp.materialize_cte_scales()

    def _load_kv_cache_scales(self, device):
        from vllm.config import get_current_vllm_config
        from vllm_neuron.utils.dtype_utils import (
            QUANTIZED_KV_CACHE_DTYPES,
            kv_cache_dtype_for_layer,
        )

        cache_config = get_current_vllm_config().cache_config
        for layer in self.model.layers:
            attn = layer.self_attn
            # Only layers whose KV cache is quantized (the same rule as the runner's
            # specs). A BF16 layer (--kv-cache-dtype-skip-layers) keeps no scales,
            # so its read never divides by a scale its write did not apply.
            dtype = kv_cache_dtype_for_layer(cache_config, attn.layer_idx, attn.sliding_window)
            if dtype not in QUANTIZED_KV_CACHE_DTYPES:
                continue
            # The checkpoint has no KV scales; a calibrated loader would pass them here.
            attn.set_kv_cache_scales(1.0, 1.0, device)
