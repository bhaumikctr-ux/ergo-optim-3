# SPDX-License-Identifier: Apache-2.0
"""Qwen3-based DSpark drafter (vLLM ``qwen3_dspark``), with its KV in a per-request ring.

DSpark drafts ``K`` tokens per request in one pass of its decoder layers, then
adds a dependency between them with a low-rank Markov head sampled left to
right. The math follows vLLM 0.32 ``model_executor/models/qwen3_dspark.py`` and
``v1/worker/gpu/spec_decode/dspark/speculator.py`` (``sample_from_anchor``):

* Context: each target token's auxiliary hidden states ``[n * H]`` go through
  ``hidden_norm(fc(.))`` and each draft layer's K/V projection, ``k_norm`` and
  RoPE at the token's position. Only K/V are kept.
* Query block: ``[anchor, mask x (K - 1)]`` at positions ``s .. s + K - 1``,
  where the anchor is the token the target sampled last and ``s`` its position.
  Every query predicts the next token. The block attends causally: a query reads
  the context and the block rows at or before its own position, within the
  sliding window (all checkpoint layers are ``sliding_attention``).
* Drafts: ``logits_i = lm_head(h_i) + markov_w2(markov_w1[prev])``, greedy, with
  ``prev`` the anchor for ``i = 0`` and draft ``i - 1`` after.

Embedding and LM head come from the target (the checkpoint has neither). The
confidence head of the checkpoint is not loaded.

Draft KV does not live in vLLM's paged cache. Each tracked request owns one
slot of a ring ``[slots + 1, RING, kv_heads, head_dim]`` per layer; a token at
position ``p`` is stored at ``p % RING`` and ``ring_pos`` keeps ``p``. A read
masks by stored position (``qpos - window < pos <= qpos``), so rows of rejected
drafts need no rollback: they are either overwritten by the next block or lie
above every later query. The last slot is scratch: rows that must not be stored
(batch padding, context rows that fall out of the window within one write) go
there and are never read by a real request. ``RING = window + block_size``, so
writing a block never evicts a position its own anchor still reads.

With ``VLLM_NEURON_DSPARK_GROUP_RING=1`` and more ranks than KV heads, the ranks that
hold the same KV head share its slots instead of each keeping all of them: slot ``s``
is on replica ``s % G`` (``G`` = ranks / KV heads) as local slot ``s // G``. That rank
computes the attention of all query heads of its KV head for the requests it holds,
and the sum over the ranks that already follows the output projection hands the rows
to everybody. Ring memory and ring reads per rank fall by ``G``.
"""

import logging
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.nn as neuron_nn
from vllm_neuron import envs
from vllm_neuron.functional.attention.ring_attention import (
    build_ring_mask,
    ring_attention_call,
    ring_attention_n_tiles,
    ring_attention_row_base,
    ring_attention_supported,
)
from vllm_neuron.model.kv_cache import KVSpec
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.model.qwen3.config import DFlashConfig
from vllm_neuron.model.qwen3.dflash_model import (
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
    _correct_target_positions_for_async,
    _current_seq_lens,
    _rotate_half,
)
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.parallel.neuron_parallel_state import try_get_rank_in_group_tensor
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    with_rank_override,
)
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.neuron_utils import can_run_kernel

logger = logging.getLogger(__name__)

# Position of an empty ring row. Far below any window start, and an int32
# (an int64 sentinel such as -2**40 wraps on device and looks like position 0).
RING_EMPTY = -(1 << 30)

# Checkpoint tensors this implementation does not use.
_UNUSED_CHECKPOINT_PREFIXES = ("confidence_head.", "mask_embedding")


@dataclass
class DSparkConfig(DFlashConfig):
    """Config of a Qwen3 DSpark draft checkpoint (``DSparkDraftModel``)."""

    block_size: int = 8
    mask_token_id: int | None = 4
    markov_rank: int = 256
    # Ring geometry, set by the proposer on the HF config before construction.
    dspark_window: int = 4096
    dspark_ring_slots: int = 1

    @classmethod
    def from_configs(cls, hf_config, neuron_config: NeuronConfig = None):
        config_dict = (
            hf_config.to_dict() if hasattr(hf_config, "to_dict") else dict(hf_config)
        )
        if getattr(hf_config, "torch_dtype", None) is not None:
            config_dict["torch_dtype"] = hf_config.torch_dtype
        nested = config_dict.get("dflash_config", {}) or {}
        if "markov_rank" in nested:
            config_dict["markov_rank"] = nested["markov_rank"]
        return super().from_configs(config_dict, neuron_config)


def dspark_window_record(
    draft_hf_config, requested: int | None, window: int, slots: int, backbone
) -> dict:
    """Facts of the served draft window, for the log line the promotion gate reads.

    Args:
        draft_hf_config: Draft model Hugging Face configuration.
        requested: ``VLLM_NEURON_DSPARK_WINDOW`` (None when unset).
        window: The effective window, from ``dspark_ring_window``.
        slots: Ring slots (``max_num_seqs``).
        backbone: The drafter backbone with its ring allocated.

    Returns:
        A JSON-able dict: effective and shipped window, where the value came from,
        ring geometry, draft KV dtype (read off the allocated ring) and ring bytes.
    """
    shipped = getattr(draft_hf_config, "sliding_window", None)
    kv = backbone.k_ring[0] if backbone.k_ring else None
    return {
        "effective_window": window,
        "shipped_window": shipped,
        "window_source": "env" if requested is not None else "checkpoint",
        "meets_shipped_window": shipped is not None and window == shipped,
        "ring_len": backbone.ring_len,
        "ring_slots": slots,
        "ring_slots_per_core": backbone.num_local_slots,
        "draft_kv_dtype": str(kv.dtype).removeprefix("torch.") if kv is not None else None,
        "draft_weight_dtype": str(backbone.config.torch_dtype).removeprefix("torch."),
        "ring_bytes_per_core": backbone.ring_bytes(),
    }


def dspark_ring_window(draft_hf_config, requested: int | None) -> int:
    """Return the draft attention window: ``requested``, capped by the trained window.

    Args:
        draft_hf_config: Draft model Hugging Face configuration.
        requested: Window asked for (``VLLM_NEURON_DSPARK_WINDOW``), or None.

    Returns:
        The window in tokens.

    Example:
        >>> from types import SimpleNamespace
        >>> dspark_ring_window(SimpleNamespace(sliding_window=32768), 4096)
        4096
        >>> dspark_ring_window(SimpleNamespace(sliding_window=1024), 4096)
        1024
    """
    trained = getattr(draft_hf_config, "sliding_window", None)
    if requested is not None and requested <= 0:
        raise ValueError(
            f"VLLM_NEURON_DSPARK_WINDOW must be a positive number of tokens, got {requested} "
            f"(leave it unset to serve the checkpoint's window, {trained})"
        )
    window = requested if requested is not None else trained
    if window is None:
        raise ValueError("DSpark needs a draft window: set VLLM_NEURON_DSPARK_WINDOW")
    return min(window, trained) if trained else window


class DSparkQwen3Model(DFlashQwen3Model):
    """DFlash backbone with causal, windowed block attention over a KV ring."""

    def __init__(self, config: DSparkConfig, start_layer_idx: int = 0):
        super().__init__(config, start_layer_idx=start_layer_idx)
        self.window = config.dspark_window
        self.ring_len = config.dspark_window + config.block_size
        self.num_slots = config.dspark_ring_slots
        self.scratch_slot = config.dspark_ring_slots
        # The ring and the fused context K/V weight live on the device next to the weights. As non-persistent
        # buffers they are counted by model.buffers(), which the worker subtracts from the KV budget, and they
        # stay out of the state dict.
        for i in range(len(self.layers)):
            self.register_buffer(f"k_ring_{i}", None, persistent=False)
            self.register_buffer(f"v_ring_{i}", None, persistent=False)
        self.register_buffer("ring_pos", None, persistent=False)
        self.register_buffer("_fused_kv_weight", None, persistent=False)
        self._ring_copy_failed = False
        self._ring_kernel_refused = False
        self.ring_groups = self._ring_groups()
        # Slots on this rank: all of them, or its share when the KV head's replicas split them.
        self.num_local_slots = -(-self.num_slots // self.ring_groups)
        if self.ring_groups > 1:
            for layer in self.layers:
                self._widen_to_kv_head(layer.self_attn)

    @property
    def k_ring(self) -> list[torch.Tensor] | None:
        if self.ring_pos is None:
            return None
        return [getattr(self, f"k_ring_{i}") for i in range(len(self.layers))]

    @property
    def v_ring(self) -> list[torch.Tensor] | None:
        if self.ring_pos is None:
            return None
        return [getattr(self, f"v_ring_{i}") for i in range(len(self.layers))]

    def ring_bytes(self) -> int:
        """Device bytes of the ring (K, V and positions) on this rank."""
        if self.ring_pos is None:
            return 0
        return self.ring_pos.nbytes + sum(t.nbytes for t in self.k_ring + self.v_ring)

    # -- slots shared by the replicas of a KV head ---------------------------

    def _ring_groups(self) -> int:
        """``G``: over how many ranks the ring slots are split (1 = every rank holds every slot)."""
        if not envs.VLLM_NEURON_DSPARK_GROUP_RING:
            return 1
        attn = self.layers[0].self_attn
        world, heads = attn.world_size, attn.num_key_value_heads
        if world <= heads:
            logger.info("DSpark: VLLM_NEURON_DSPARK_GROUP_RING=1 changes nothing: no KV head is replicated (%d ranks, %d heads)",
                        world, heads)
            return 1
        if world % heads or attn.num_attention_heads % world:
            raise ValueError(
                f"VLLM_NEURON_DSPARK_GROUP_RING=1 needs the rank count to be a multiple of the KV heads and the query "
                f"heads a multiple of the rank count, got {world} ranks, {heads} KV heads, {attn.num_attention_heads} query heads"
            )
        return world // heads

    def _widen_to_kv_head(self, attn) -> None:
        """Give ``attn`` the query and output weights of every query head of this rank's KV head.

        Afterwards the module looks like one rank of a ``num_key_value_heads``-way split, which is what the
        replicas are; only the sum after the output projection still runs over all ranks.
        """
        heads = attn.num_key_value_heads
        nh = attn.num_attention_heads // heads
        attn.num_attention_heads_per_rank = nh
        attn.num_key_value_groups = nh
        attn.q_size = nh * attn.head_dim
        attn.qkv_split_indices = [attn.q_size, attn.q_size + attn.kv_size]
        old = attn.qkv_proj_weight
        attn.qkv_proj_weight = nn.Parameter(old.new_empty(attn.hidden_size, attn.q_size + 2 * attn.kv_size))
        attn.o_proj_weight = nn.Parameter(old.new_empty(attn.q_size, attn.hidden_size))
        head = attn.rank // self.ring_groups
        set_weight_loader(
            attn.qkv_proj_weight,
            with_rank_override(
                fused_qkv_weight_loader(
                    q_size=attn.q_size, kv_size=attn.kv_size, shard_dim=1, num_shards=heads, is_storage_transposed=True
                ),
                head,
            ),
        )
        set_weight_loader(
            attn.o_proj_weight,
            with_rank_override(
                sharding_weight_loader(
                    shard_dim=0, shard_size=attn.q_size, num_shards=heads, is_storage_transposed=True
                ),
                head,
            ),
        )

    def _replica(self, device) -> torch.Tensor:
        """This rank's replica index ``[1]``, from the stamped rank tensor (one traced graph for all ranks)."""
        group = get_tp_group()
        rank = try_get_rank_in_group_tensor(group)
        if rank is None:
            rank = torch.tensor([group.rank_in_group], dtype=torch.int32)
        return rank.to(device=device, dtype=torch.int32).view(1) % self.ring_groups

    def _is_local(self, slots: torch.Tensor) -> torch.Tensor:
        """Which of ``slots`` this rank holds (never the scratch slot)."""
        slots = slots.to(torch.int32)
        return (slots < self.num_slots) & (slots % self.ring_groups == self._replica(slots.device))

    def local_slots(self, slots: torch.Tensor) -> torch.Tensor:
        """Map slots to this rank's ring rows; a slot of another replica and the scratch slot give the local scratch row."""
        if self.ring_groups == 1:
            return slots
        slots = slots.to(torch.int32)
        return torch.where(self._is_local(slots), slots // self.ring_groups, torch.full_like(slots, self.num_local_slots))

    def _local_rows(self, ring_slots: torch.Tensor) -> dict:
        """Which batch rows this rank computes, as fixed-size index lists.

        Returns:
            ``rows [b]``: batch row of each local row (0 for an unused one), ``slots [b]``: its ring row (the local
            scratch for an unused one), ``back [B]``: local row of each batch row, ``b`` for a row of another
            replica. ``min(B, local slots)`` rows always suffice: two requests never share a slot. At least 2 rows:
            the compiler fails on the gathers of a single local row (NCC_ILSM902).
        """
        B = ring_slots.shape[0]
        b = max(2, min(B, self.num_local_slots))
        dev = ring_slots.device
        mine = self._is_local(ring_slots)
        order = torch.arange(B, dtype=torch.int32, device=dev)
        # number of local rows before each row (no cumsum: a small comparison table)
        before = ((order[None, :] < order[:, None]) & mine[None, :]).sum(dim=1).to(torch.int32)
        back = torch.where(mine, before, torch.full_like(before, b))
        hit = back[None, :] == torch.arange(b, dtype=torch.int32, device=dev)[:, None]  # [b, B], at most one per row
        rows = (hit.to(torch.int32) * order[None, :]).sum(dim=1).to(torch.int32)
        local = self.local_slots(ring_slots)
        # Reduce with the 0/1 hit mask instead of index_select: neuronx-cc hits NCC_ILSM902
        # (LegalizeSundaMacro) on the split-ring gathers at batch bucket B=4.
        slots = torch.where(
            hit.any(dim=1),
            (hit.to(torch.int32) * local[None, :]).sum(dim=1),
            torch.full_like(rows, self.num_local_slots),
        )
        return {"rows": rows.long(), "slots": slots, "back": back.long(), "hit": hit}

    # -- ring --------------------------------------------------------------

    def allocate_ring(self, device: torch.device) -> None:
        """Allocate the ring (every row empty) and the fused context K/V weight."""
        attn0 = self.layers[0].self_attn
        shape = (
            self.num_local_slots + 1,
            self.ring_len,
            attn0.num_key_value_heads_per_rank,
            attn0.head_dim,
        )
        dtype = self.config.torch_dtype
        for i in range(len(self.layers)):
            setattr(self, f"k_ring_{i}", torch.zeros(shape, dtype=dtype, device=device))
            setattr(self, f"v_ring_{i}", torch.zeros(shape, dtype=dtype, device=device))
        self.ring_pos = torch.full(
            (self.num_local_slots + 1, self.ring_len),
            RING_EMPTY,
            dtype=torch.int32,
            device=device,
        )
        self._build_fused_kv_buffers()

    def free_slot(self, slot: int) -> None:
        """Mark every row of ``slot`` empty, for the request that takes it next.

        Runs eagerly, between compiled steps. The Neuron device refuses an in-place
        op on a view of the ring ("Can't call ReserveSpace on shared storage"), so
        the row is cleared in a host copy and the whole buffer is written back in
        one ``copy_``. The buffer holds ``(slots + 1) x window`` int32, a few
        hundred KiB, once per new request. If the device also refuses that copy,
        a new tensor with the same contents takes the buffer's place.
        """
        if self.ring_groups > 1:
            if slot % self.ring_groups != get_tp_group().rank_in_group % self.ring_groups:
                return  # another replica holds it
            slot //= self.ring_groups
        host = self.ring_pos.detach().to("cpu", copy=True)
        host[slot] = RING_EMPTY
        self._write_ring_pos_from_host(host)

    def _write_ring_pos_from_host(
        self, host: torch.Tensor, *, allow_replace: bool = True
    ) -> bool:
        try:
            self.ring_pos.copy_(host)
            return True
        except RuntimeError as e:
            if not self._ring_copy_failed:
                logger.warning(
                    "DSpark: ring_pos.copy_ refused (%s)%s",
                    e,
                    "; the cleared ring replaces the buffer"
                    if allow_replace
                    else "; keeping NEFF-bound ring_pos intact",
                )
                self._ring_copy_failed = True
            if allow_replace:
                self.ring_pos = host.to(self.ring_pos.device)
            return False

    def _local_slot_if_owned(self, slot: int) -> int | None:
        """Return this rank's local slot index for ``slot``, or None if another KV replica owns it."""
        if self.ring_groups > 1:
            if slot % self.ring_groups != get_tp_group().rank_in_group % self.ring_groups:
                return None
            return slot // self.ring_groups
        return slot

    def truncate_slot(self, slot: int, keep_before_pos: int) -> None:
        """Preserve warm ring rows strictly below ``keep_before_pos`` and mark all other rows empty.

        Used by prefix-persistent DSpark ring caching (``VLLM_NEURON_DSPARK_RING_PREFIX_CACHE=1``):
        zero K/V bytes are copied; only ``ring_pos`` entries ``>= keep_before_pos`` (or already empty)
        are set to ``RING_EMPTY`` so any post-prefix continuation from the previous turn is invisible.
        """
        local = self._local_slot_if_owned(slot)
        if local is None:
            return
        host = self.ring_pos.detach().to("cpu", copy=True)
        row = host[local]
        keep = (row >= 0) & (row < int(keep_before_pos))
        host[local] = torch.where(keep, row, torch.full_like(row, RING_EMPTY))
        self._write_ring_pos_from_host(host)

    def snapshot_slot_to_host(
        self, slot: int
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor] | None:
        """Copy one ring slot's K/V and ``ring_pos`` to Host RAM on its owning replica rank (None on others)."""
        local = self._local_slot_if_owned(slot)
        if local is None or self.ring_pos is None:
            return None
        k_host = [kr[local].detach().to("cpu", copy=True) for kr in self.k_ring]
        v_host = [vr[local].detach().to("cpu", copy=True) for vr in self.v_ring]
        pos_host = self.ring_pos[local].detach().to("cpu", copy=True)
        return (k_host, v_host, pos_host)

    def restore_slot_from_host(
        self,
        slot: int,
        snapshot: tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor] | None,
        keep_before_pos: int,
    ) -> bool:
        """Restore a Host-RAM ring snapshot into ``slot`` on its owning replica rank, truncated to ``< keep_before_pos``.

        Returns ``True`` if the slot was restored cleanly in-place into the compiled NEFF's bound
        ring buffers (or if this rank does not own ``slot``), and ``False`` if an in-place device
        copy was refused (in which case ``slot`` is cleared cleanly via :meth:`free_slot` rather
        than detaching the buffer from the compiled NEFF).
        """
        local = self._local_slot_if_owned(slot)
        if local is None:
            return True
        if snapshot is None:
            self.free_slot(slot)
            return False
        k_host, v_host, pos_host = snapshot
        for i in range(len(self.layers)):
            kr = self.k_ring[i]
            vr = self.v_ring[i]
            try:
                kr[local].copy_(k_host[i])
                vr[local].copy_(v_host[i])
            except RuntimeError:
                # Neuron devices refuse in-place copies on tensor views ("Can't call ReserveSpace
                # on shared storage"). Stage into a host copy of the full ring and write back
                # IN-PLACE into the NEFF-bound device buffer via full-tensor copy_, NEVER
                # replacing k_ring_i/v_ring_i (which would silently detach the compiled NEFF from
                # the restored data and cause corrupted drafts).
                full_k = kr.detach().to("cpu", copy=True)
                full_v = vr.detach().to("cpu", copy=True)
                full_k[local].copy_(k_host[i])
                full_v[local].copy_(v_host[i])
                try:
                    kr.copy_(full_k)
                    vr.copy_(full_v)
                except RuntimeError as e:
                    if not getattr(self, "_host_restore_failed", False):
                        logger.warning(
                            "DSpark: in-place full-tensor k_ring/v_ring copy_ refused (%s); "
                            "falling back to clean empty ring slot",
                            e,
                        )
                        self._host_restore_failed = True
                    self.free_slot(slot)
                    return False
        host_pos = self.ring_pos.detach().to("cpu", copy=True)
        keep = (pos_host >= 0) & (pos_host < int(keep_before_pos))
        host_pos[local] = torch.where(keep, pos_host, torch.full_like(pos_host, RING_EMPTY))
        if not self._write_ring_pos_from_host(host_pos, allow_replace=False):
            self.free_slot(slot)
            return False
        return True

    def _ring_write(self, layer: int, slots, positions, k, v) -> None:
        """Store K/V ``[T, nkv, D]`` of tokens at ``positions`` in ``slots`` of one layer."""
        idx = (slots.long(), (positions % self.ring_len).long())
        self.k_ring[layer].index_put_(idx, k.to(self.k_ring[layer].dtype))
        self.v_ring[layer].index_put_(idx, v.to(self.v_ring[layer].dtype))
        self.ring_pos.index_put_(idx, positions.to(torch.int32))

    @torch.no_grad()
    def write_context_kv_to_ring(
        self, context_states, context_positions, context_slots
    ):
        """Project target auxiliary states into every draft layer's ring.

        Args:
            context_states: ``[C, n * H]`` target auxiliary hidden states.
            context_positions: ``[C]`` position of each context token.
            context_slots: ``[C]`` ring slot of each token; the scratch slot for a
                token that must not be stored.
        """
        L = len(self.layers)
        context_slots = self.local_slots(context_slots)
        attn0 = self.layers[0].self_attn
        nkv, hd = attn0.num_key_value_heads_per_rank, attn0.head_dim
        C = context_states.shape[0]
        ctx = self.hidden_norm(self.fc(context_states.to(self.config.torch_dtype)))
        kv = nn.functional.linear(ctx, self._fused_kv_weight).view(C, L, 2, nkv, hd)
        cos, sin = self.rotary_emb(
            context_positions, device=ctx.device, dtype=ctx.dtype
        )
        cos, sin = cos[:, None, :], sin[:, None, :]
        for i, layer in enumerate(self.layers):
            k = layer.self_attn.k_norm(kv[:, i, 0])
            k = k * cos + _rotate_half(k) * sin
            self._ring_write(i, context_slots, context_positions, k, kv[:, i, 1])

    # -- block forward -----------------------------------------------------

    def _use_ring_kernel(self) -> bool:
        """Whether the NKI ring attention kernel serves this model (``VLLM_NEURON_DSPARK_RING_KERNEL=1``).

        Falls back to the torch path, once logged, where the kernel cannot run (no NKI, a CPU device without
        the simulator, a ring under 512 rows, a head dim other than 128).
        """
        if not envs.VLLM_NEURON_DSPARK_RING_KERNEL:
            return False
        attn = self.layers[0].self_attn
        rows = attn.num_attention_heads_per_rank // attn.num_key_value_heads_per_rank
        # The kernel keeps the ring in BF16 (the checkpoint's dtype); another dtype reads through torch.
        ok = self.config.torch_dtype == torch.bfloat16 and ring_attention_supported(
            self.ring_len, rows * self.config.block_size, attn.head_dim
        )
        if ok and not can_run_kernel(self.ring_pos, is_lnc1_kernel=True):
            ok = False
        if not ok and not self._ring_kernel_refused:
            logger.warning("DSpark: VLLM_NEURON_DSPARK_RING_KERNEL=1 but the kernel cannot serve this setup; torch path")
            self._ring_kernel_refused = True
        return ok

    def _gather_ring_pos(self, slots: torch.Tensor) -> torch.Tensor:
        """Select ``self.ring_pos[slots]`` without triggering indirect-DMA storms on small split rings.

        With split rings (``GROUP_RING=1``), ``self.ring_pos`` has shape ``[num_local_slots + 1, R]``
        (e.g. ``[4, 32768]`` int32 = 512 KiB). ``index_select`` lowers to thousands of 8-byte GpSimd
        ``DMA_INDIRECT`` ops on Trn2 (~9.76 ms/step). Cascaded ``torch.where`` over the <= 8 rows keeps
        every read contiguous and bit-exact in int32.
        """
        n_rows, R = self.ring_pos.shape
        if n_rows <= 8:
            B = slots.shape[0]
            rp = self.ring_pos[0].unsqueeze(0).expand(B, R)
            for r in range(1, n_rows):
                rp = torch.where((slots == r).unsqueeze(1), self.ring_pos[r].unsqueeze(0), rp)
            return rp
        return self.ring_pos.index_select(0, slots)

    def _ring_attention_nki(self, i, attn, q, ring_slots, positions, state):
        """Kernel form of the ring read: ``q`` is ``[B * N, nh, hd]`` (roped, normed), returns ``[B, N, nkv, g, hd]``.

        The additive mask and the tile counts depend only on the ring positions, which every layer writes alike,
        so the first layer builds them and the others reuse them (``state`` lives for one forward).
        """
        B = ring_slots.shape[0]
        N = q.shape[0] // B
        nkv, hd = attn.num_key_value_heads_per_rank, attn.head_dim
        g = attn.num_attention_heads_per_rank // nkv
        R = self.ring_len
        if state.get("mask") is None:
            slots = ring_slots.long()
            rp = self._gather_ring_pos(slots)  # [B, R]
            qpos = positions.view(B, N, 1).to(torch.int32)
            visible = (rp[:, None, :] <= qpos) & (rp[:, None, :] > qpos - self.window)
            state["mask"] = build_ring_mask(visible, R)
            state["n_tiles"] = ring_attention_n_tiles(positions.view(B, N).max(dim=1).values, R)
            state["row_base"] = ring_attention_row_base(ring_slots, R)
        # rows of one kv head: (q head of its group, block row)
        qk = q.view(B, N, nkv, g, hd).permute(0, 2, 3, 1, 4).reshape(B, nkv, g * N, hd).contiguous()
        o = ring_attention_call(
            qk,
            self.k_ring[i],
            self.v_ring[i],
            state["mask"],
            state["row_base"],
            state["n_tiles"],
            float(attn.scaling),
        )
        return o.view(B, nkv, g, N, hd).permute(0, 3, 1, 2, 4)

    def _ring_attention(self, i, attn, x, cos, sin, ring_slots, positions, state=None):
        """Causal windowed attention of a query block over its request's ring.

        ``x`` is ``[B * N, H]`` (normed layer input), ``N`` queries per request.
        The block's own K/V are stored first, then every query reads the ring.
        ``state`` is a dict shared by the layers of one forward (the kernel path keeps its mask in it).
        """
        if state is None:
            state = {}
        split = state.get("split")
        if split is not None:  # only the rows whose ring is on this rank
            all_rows, N = ring_slots.shape[0], x.shape[0] // ring_slots.shape[0]
            x = (split["hit"].to(x.dtype) @ x.view(all_rows, -1)).reshape(-1, x.shape[-1])
            positions, cos, sin, ring_slots = split["positions"], split["cos"], split["sin"], split["slots"]
        B = ring_slots.shape[0]
        T = x.shape[0]
        N = T // B
        nh, nkv, hd = (
            attn.num_attention_heads_per_rank,
            attn.num_key_value_heads_per_rank,
            attn.head_dim,
        )
        qkv = x.to(attn.dtype) @ attn.qkv_proj_weight
        q, k, v = torch.tensor_split(qkv, attn.qkv_split_indices, dim=-1)
        q = attn.q_norm(q.reshape(T, nh, hd))
        k = attn.k_norm(k.reshape(T, nkv, hd))
        v = v.reshape(T, nkv, hd)
        c, s = cos[:, None, :], sin[:, None, :]
        q = q * c + _rotate_half(q) * s
        k = k * c + _rotate_half(k) * s

        row_slots = ring_slots.repeat_interleave(N)
        self._ring_write(i, row_slots, positions, k, v)

        g = nh // nkv
        if self._use_ring_kernel():
            out = self._ring_attention_nki(i, attn, q, ring_slots, positions, state)
        else:
            K = self.k_ring[i].index_select(0, ring_slots.long())  # [B, R, nkv, hd]
            V = self.v_ring[i].index_select(0, ring_slots.long())
            rp = self._gather_ring_pos(ring_slots.long())  # [B, R]
            qpos = positions.view(B, N, 1).to(torch.int32)
            visible = (rp[:, None, :] <= qpos) & (rp[:, None, :] > qpos - self.window)

            qh = q.view(B, N, nkv, g, hd).float()
            scores = torch.einsum("bnkgd,brkd->bkgnr", qh, K.float()) * attn.scaling
            scores = scores.masked_fill(
                ~visible[:, None, None], torch.finfo(scores.dtype).min
            )
            probs = torch.softmax(scores, dim=-1)
            out = torch.einsum("bkgnr,brkd->bnkgd", probs, V.float())
        out = out.reshape(T, nh * hd).to(attn.dtype) @ attn.o_proj_weight
        if split is not None:  # back to the batch rows; a row of another replica adds zero to the sum below
            out = (split["hit"].T.to(out.dtype) @ out.view(B, -1)).reshape(all_rows * N, -1)
        if attn.world_size > 1:
            # Use the result: GroupCoordinator.all_reduce may be out of place.
            out = attn.tp_group.all_reduce(out)
        return out

    @torch.no_grad()
    def forward(self, input_ids, positions, ring_slots):
        """Run the query blocks; returns the final normed hidden states ``[B * N, H]``.

        Args:
            input_ids: ``[B * N]`` block token ids, ``[anchor, mask, ...]`` per request.
            positions: ``[B * N]`` block positions.
            ring_slots: ``[B]`` ring slot of each request (scratch for padding).
        """
        dtype = self.config.torch_dtype
        # The target's embedding table may be FP32 (Ergo); the drafter runs BF16. The vocab range comes from the
        # stamped rank tensor, so the traced graph is the same on every rank (one SPMD graph, one cache entry).
        rank = try_get_rank_in_group_tensor(get_tp_group())
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=False, rank=rank
        ).to(dtype)
        cos, sin = self.rotary_emb(positions, device=hidden_states.device, dtype=dtype)
        state: dict = {}
        if self.ring_groups > 1:
            split = self._local_rows(ring_slots)
            B = ring_slots.shape[0]
            hit = split["hit"]

            def take(t):  # [B * N, ...] -> the local rows
                flat = t.view(B, -1)
                if flat.is_floating_point():
                    return (hit.to(flat.dtype) @ flat).reshape(-1, *t.shape[1:])
                return (hit.to(flat.dtype)[:, :, None] * flat[None, :, :]).sum(dim=1).reshape(-1, *t.shape[1:])

            split.update(positions=take(positions), cos=take(cos), sin=take(sin))
            state["split"] = split
        for i, layer in enumerate(self.layers):
            residual = hidden_states
            h = layer.input_layernorm(hidden_states)
            h = self._ring_attention(
                i, layer.self_attn, h, cos, sin, ring_slots, positions, state
            )
            hidden_states = residual + h
            residual = hidden_states
            h = layer.post_attention_layernorm(hidden_states)
            hidden_states = residual + layer.mlp(h, is_prefill=False)
        return self.norm(hidden_states)


class DSparkQwen3ForCausalLM(DFlashQwen3ForCausalLM):
    """DSpark drafter: block forward over the ring, then sequential Markov sampling."""

    def __init__(self, config: DSparkConfig, start_layer_idx: int = 0):
        nn.Module.__init__(self)
        # DFlashQwen3ForCausalLM.__init__ builds the DFlash backbone; build ours.
        self.config = config
        self.model = DSparkQwen3Model(config, start_layer_idx=start_layer_idx)
        self._init_heads(config)
        # Drafts per step; the proposer sets the configured value. A causal block
        # makes the first K queries of a longer block exact, so any K <= block_size works.
        self.num_speculative_tokens = config.block_size
        tp = self.tp_group.device_group
        self.markov_w1 = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.markov_rank,
            dtype=config.torch_dtype,
            tp_group=tp,
        )
        # Sharded over the vocabulary like the LM head, so the Markov bias adds
        # to each rank's logit shard and the distributed sampler reads the sum.
        self.markov_w2 = neuron_nn.ColumnParallelLinear(
            config.markov_rank,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=self.on_device_sampling_config is None,
            tp_group=tp,
        )
        # Opt-in shipped confidence head (VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE=1):
        # predicts per-draft acceptance probability from [hidden_i, markov_w1(prev)].
        self._confidence_adaptive = bool(envs.VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE)
        if self._confidence_adaptive:
            self.confidence_head_proj = nn.Linear(
                config.hidden_size + config.markov_rank,
                1,
                bias=True,
                dtype=config.torch_dtype,
            )
            nn.init.zeros_(self.confidence_head_proj.weight)
            nn.init.constant_(self.confidence_head_proj.bias, math.log(0.80 / 0.20))
            self._confidence_head_loaded = True
        else:
            self.confidence_head_proj = None
            self._confidence_head_loaded = False

    def _init_heads(self, config):
        from vllm_neuron.nn.sampler import Sampler

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._return_logits = nc is not None and nc.debug_logits_dir is not None
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=self.on_device_sampling_config is None,
            tp_group=self.tp_group.device_group,
        )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config, process_group=self.tp_group.device_group
            )

    @classmethod
    def from_configs(
        cls, config, start_layer_idx: int = 0, neuron_config: NeuronConfig | None = None
    ):
        return cls(
            DSparkConfig.from_configs(config, neuron_config),
            start_layer_idx=start_layer_idx,
        )

    # -- proposal ----------------------------------------------------------

    @torch.no_grad()
    def forward(
        self,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        last_token_indices: torch.Tensor,
        attn_metadata: dict,
        raw_sampled_token_ids: torch.Tensor,
        prev_sampled_token_ids: torch.Tensor,
        prev_num_draft_tokens: torch.Tensor,
        req_indices_per_token: torch.Tensor,
        cur_num_draft_tokens: torch.Tensor,
        ring_slots: torch.Tensor,
    ):
        """Store this step's context K/V, draft K tokens per request.

        Args (as :meth:`DFlashQwen3ForCausalLM.forward`, plus):
            attn_metadata: Unused (the drafter keeps no paged KV).
            ring_slots: ``[B]`` ring slot of each request; padding rows name the
                scratch slot.

        Returns:
            ``(draft_and_bonus [B, 1 + K], drafts [B, K])``, plus the logits when
            debug logits are on.
        """
        del attn_metadata
        B = last_token_indices.shape[0]
        K = self.num_speculative_tokens
        device = target_hidden_states.device
        vocab = self.config.vocab_size
        backbone = self.model

        valid = (raw_sampled_token_ids != -1) & (raw_sampled_token_ids < vocab)
        valid_count = valid.sum(dim=1)
        target_positions = _correct_target_positions_for_async(
            target_positions,
            prev_sampled_token_ids,
            prev_num_draft_tokens,
            req_indices_per_token,
            vocab,
        )
        # Position of the anchor: the token the target sampled last.
        anchor_pos = _current_seq_lens(
            target_positions[last_token_indices],
            raw_sampled_token_ids,
            prev_sampled_token_ids,
            prev_num_draft_tokens,
            cur_num_draft_tokens,
            vocab,
            K,
            valid_per_req=valid_count,
        )

        # Context rows: every target row of a real request below its anchor, and
        # not so old that a later row of the same write lands on its ring row.
        C = target_hidden_states.shape[0]
        rows = torch.arange(C, device=device)
        ctx_req = (rows[:, None] > last_token_indices[None, :]).sum(dim=1)
        is_pad = ctx_req >= B
        ctx_req = torch.clamp(ctx_req, max=B - 1)
        req_anchor = anchor_pos[ctx_req]
        keep = (
            ~is_pad
            & (target_positions < req_anchor)
            & (target_positions >= req_anchor - backbone.ring_len)
        )
        scratch = torch.full_like(ctx_req, backbone.scratch_slot)
        ctx_slots = torch.where(keep, ring_slots.to(ctx_req.dtype)[ctx_req], scratch)
        backbone.write_context_kv_to_ring(
            target_hidden_states, target_positions, ctx_slots
        )

        # Query block [anchor, mask x (K - 1)] at anchor_pos .. anchor_pos + K - 1.
        last = torch.clamp(valid_count - 1, min=0)
        anchor = (
            raw_sampled_token_ids.gather(1, last.unsqueeze(1).long())
            .squeeze(1)
            .to(torch.int32)
        )
        anchor = torch.where(valid_count > 0, anchor, torch.zeros_like(anchor))
        masks = torch.full(
            (B, K - 1), self.config.mask_token_id, dtype=torch.int32, device=device
        )
        input_ids = torch.cat([anchor.view(B, 1), masks], dim=1).reshape(-1)
        positions = (
            anchor_pos[:, None] + torch.arange(K, device=device)[None, :]
        ).reshape(-1)

        hidden = backbone(input_ids, positions, ring_slots)
        base_logits = self.lm_head(hidden).view(B, K, -1)
        hidden_b = hidden.view(B, K, -1) if self.confidence_head_proj is not None else None
        drafts, conf_logits, prev = [], [], anchor
        rank = try_get_rank_in_group_tensor(self.tp_group)
        for i in range(K):
            prev_emb = self.markov_w1(prev, scatter_tokens=False, rank=rank)
            if self.confidence_head_proj is not None:
                w_dtype = self.confidence_head_proj.weight.dtype
                c_in = torch.cat(
                    [hidden_b[:, i].to(w_dtype), prev_emb.to(w_dtype)], dim=-1
                )
                conf_logits.append(self.confidence_head_proj(c_in).squeeze(-1))
            bias = self.markov_w2(prev_emb)
            drafts.append(self._sample_draft_tokens(base_logits[:, i] + bias))
            prev = drafts[-1]
        drafts = torch.stack(drafts, dim=1).to(torch.int32)
        out = torch.cat([anchor.view(B, 1), drafts], dim=1)
        if self.confidence_head_proj is not None:
            conf_probs = torch.sigmoid(torch.stack(conf_logits, dim=1).float()).to(torch.float16)
            if self._return_logits:
                return out, drafts, base_logits, conf_probs
            return out, drafts, conf_probs
        if self._return_logits:
            return out, drafts, base_logits
        return out, drafts

    # -- weights and caches ------------------------------------------------

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load a DSpark checkpoint: DFlash backbone weights plus the Markov head."""
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir=cache_dir)
        # strict=False: embed_tokens and lm_head are not in the checkpoint;
        # assign_checkpoint checks that nothing else is missing.
        result = checkpoint.load_sharded_pipelined(
            get_tensor_model_parallel_rank(),
            get_tensor_model_parallel_world_size(),
            self,
            self.checkpoint_mappings(),
            device,
            strict=False,
        )
        self.assign_checkpoint(result, device)

    def checkpoint_mappings(self) -> dict:
        """Module parameter name -> checkpoint tensor name(s)."""
        m = {
            "model.fc.weight": "fc.weight",
            "model.hidden_norm.weight": "hidden_norm.weight",
            "model.norm.weight": "norm.weight",
            "markov_w1.weight": "markov_head.markov_w1.weight",
            "markov_w2.weight": "markov_head.markov_w2.weight",
        }
        if self.confidence_head_proj is not None:
            m["confidence_head_proj.weight"] = "confidence_head.proj.weight"
            m["confidence_head_proj.bias"] = "confidence_head.proj.bias"
        for i in range(len(self.model.layers)):
            p, c = f"model.layers.{i}", f"layers.{i}"
            m[f"{p}.self_attn.qkv_proj_weight"] = [
                f"{c}.self_attn.q_proj.weight",
                f"{c}.self_attn.k_proj.weight",
                f"{c}.self_attn.v_proj.weight",
            ]
            m[f"{p}.self_attn.o_proj_weight"] = f"{c}.self_attn.o_proj.weight"
            m[f"{p}.self_attn.q_norm.weight"] = f"{c}.self_attn.q_norm.weight"
            m[f"{p}.self_attn.k_norm.weight"] = f"{c}.self_attn.k_norm.weight"
            for proj in ("gate", "up", "down"):
                m[f"{p}.mlp.{proj}_proj_weight"] = f"{c}.mlp.{proj}_proj.weight"
            m[f"{p}.input_layernorm.weight"] = f"{c}.input_layernorm.weight"
            m[f"{p}.post_attention_layernorm.weight"] = (
                f"{c}.post_attention_layernorm.weight"
            )
        return m

    def assign_checkpoint(self, result, device) -> None:
        """Assign a loaded checkpoint (``CheckpointLoadResult``) to the parameters.

        Raises:
            ValueError: The checkpoint holds a tensor that is neither mapped nor
                known to be unused (the confidence head).
            AssertionError: A drafter weight other than the borrowed embedding
                and LM head is missing.
        """
        unknown = [
            k
            for k in result.unexpected_keys
            if not k.startswith(_UNUSED_CHECKPOINT_PREFIXES)
        ]
        if unknown:
            raise ValueError(
                f"DSpark checkpoint has tensors this drafter does not map: {sorted(unknown)}"
            )
        missing, unexpected = self.load_state_dict(
            result.state_dict, strict=False, assign=True
        )
        borrowed = {"model.embed_tokens.weight", "lm_head.weight"}
        optional_conf = {"confidence_head_proj.weight", "confidence_head_proj.bias"}
        real_missing = (
            set(missing)
            - borrowed
            - (optional_conf if self.confidence_head_proj is not None else set())
        )
        assert not real_missing, f"missing DSpark weights: {sorted(real_missing)}"
        assert not unexpected, f"unexpected DSpark weights: {sorted(unexpected)}"
        if self.confidence_head_proj is not None:
            if set(missing) & optional_conf:
                self._confidence_head_loaded = False
                logger.warning(
                    "DSpark checkpoint lacks confidence_head.proj weights; disabling raw "
                    "confidence publication (bias initialized to neutral 0.80 prior) and "
                    "using calibrated acceptance-rate scheduling fallback"
                )
                with torch.no_grad():
                    self.confidence_head_proj.weight = nn.Parameter(
                        torch.zeros(
                            self.confidence_head_proj.weight.shape,
                            dtype=self.config.torch_dtype,
                            device=device,
                        ),
                        requires_grad=False,
                    )
                    self.confidence_head_proj.bias = nn.Parameter(
                        torch.full(
                            self.confidence_head_proj.bias.shape,
                            math.log(0.80 / 0.20),
                            dtype=self.config.torch_dtype,
                            device=device,
                        ),
                        requires_grad=False,
                    )
            else:
                self._confidence_head_loaded = True
                with torch.no_grad():
                    if self.confidence_head_proj.weight.dtype != self.config.torch_dtype:
                        self.confidence_head_proj.weight = nn.Parameter(
                            self.confidence_head_proj.weight.to(self.config.torch_dtype),
                            requires_grad=False,
                        )
                    if self.confidence_head_proj.bias.dtype != self.config.torch_dtype:
                        self.confidence_head_proj.bias = nn.Parameter(
                            self.confidence_head_proj.bias.to(self.config.torch_dtype),
                            requires_grad=False,
                        )
        with torch.no_grad():
            # Placeholders until alias_target_head binds the target's tensors.
            for owner, name in (
                (self.model.embed_tokens, "weight"),
                (self.lm_head, "weight"),
            ):
                if getattr(owner, name).is_meta:
                    setattr(
                        owner,
                        name,
                        nn.Parameter(
                            torch.empty_like(getattr(owner, name), device=device),
                            requires_grad=False,
                        ),
                    )

    def alias_target_head(self, target_model: nn.Module) -> None:
        """Borrow the target's embedding and LM head (shapes must match; dtype may not)."""
        src = target_model.model.embed_tokens.weight
        dst = self.model.embed_tokens.weight
        assert dst.shape == src.shape, (
            f"embed alias shape {tuple(dst.shape)} != {tuple(src.shape)}"
        )
        self.model.embed_tokens.weight = src
        head = target_model.lm_head
        assert (self.lm_head.in_features, self.lm_head.out_features) == (
            head.in_features,
            head.out_features,
        ), "lm_head alias dim mismatch"
        self.lm_head.weight_layout = getattr(head, "weight_layout", "out_in")
        self.lm_head.weight = head.weight

    def get_kv_spec(self) -> KVSpec:
        # The draft KV lives in the ring, outside vLLM's KV cache groups.
        return KVSpec(layers=[])

    def bind_kv_cache(self, kv_caches) -> None:
        """No paged KV. The ring is allocated by :meth:`DSparkQwen3Model.allocate_ring`."""
        del kv_caches
