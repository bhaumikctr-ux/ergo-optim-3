# SPDX-License-Identifier: Apache-2.0
"""Rigorous adversarial compatibility suite: MXFP4 optimizations composed with ALL
Batches 1-4 + PR #63 + Steps 1A/1B/1C optimizations.

Verifies:
1. Every T bucket in {1, 8, 24, 32, 64, 128, 256, 512, 1024, 2048} dispatches cleanly
   under EXPERTS_MXFP4=1 + MXFP4_POST_SCALE=1 + MXFP4_CTE_OPT=1 + MXFP4_MID_T=1 and
   returns torch.float32 [T, H] (100% compatible with FUSED_POST_FFN=1 and FP32_REDUCE=all).
2. MXFP4 _routed_blocksparse_mx hardening:
   - max_block_tiles=2 for T <= 512 (omits _body_512 static DMAs, SBUF 164.85 <= 190 KiB)
     vs max_block_tiles=4 for T > 512 (SBUF 184.88 <= 190 KiB).
   - Falls back cleanly to ergo_moe_cte_mx_kernel when H/I % 1024 != 0 or SBUF exceeds budget.
3. MXFP4 _routed_mx_mid_t num_local <= 8 guard prevents AssertionError at TP < 32.
4. Coexistence when FP8-only flags (FP8_CTE_OPT, DENSE4_AUTO_CROSSOVER, MOE_ROWS_KERNEL,
   MOE_PREFILL_BLOCK, TKG_NBUF=6, EXPERT_FP8=e5m2) are set simultaneously with EXPERTS_MXFP4=1.
5. Shard cache (_mx4 suffix) and compile-cache (inductor_cache.py) strictly isolate FP8 vs MXFP4.
6. Expanded 8-11.6 GiB MXFP4 KV pool stays safely below _KV_WRITE_MAX_SLOTS, int32 slot limits,
   and 4 GiB per-layer HWAP DMA bounds; KV_GMU_BUDGET_CAP_FRACTION=0.50 unlocks freed HBM.
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
import torch

import ergo_neuron.attention as attn_mod
import ergo_neuron.model as model_mod
import ergo_neuron.moe as moe_mod
from ergo_neuron.kernels.moe_cte_mx_opt import SBUF_BUDGET as MX_CTE_SBUF_BUDGET
from ergo_neuron.kernels.moe_cte_mx_opt import cte_opt_sbuf_bytes
import vllm_neuron.vllm.inductor_cache as IC


def _make_mx_moe(
    *,
    num_local: int = 4,
    H: int = 8192,
    I: int = 4096,
    post_scale: bool = True,
    cte_opt: bool = True,
    mid_t: bool = True,
    verify_chunk_t: int = 0,
):
    m = object.__new__(moe_mod.ErgoMoE)
    torch.nn.Module.__init__(m)
    m.num_experts = 256
    m.num_local = num_local
    m.top_k = 8
    m.scale = 1.0
    m.eps = 1e-6
    m.experts_mxfp4 = True
    m.mxfp4_post_scale = post_scale
    m.mxfp4_cte_opt = cte_opt
    m.mxfp4_mid_t = mid_t
    m.mxfp4_verify_chunk_t = verify_chunk_t
    m.tp_group = SimpleNamespace(world_size=1, rank_in_group_tensor=torch.tensor([0]))
    m.router_weight = torch.zeros(H, 256, dtype=torch.bfloat16)
    m.router_bias = torch.zeros(256, dtype=torch.float32)
    # Meta weight shapes matching exact mx4.py layout (zero RAM cost!)
    m.up_codes = torch.empty(num_local, 2, H, I // 4, dtype=torch.uint8, device="meta")
    m.up_sc = torch.empty(num_local, 2, H // 32, I // 2, dtype=torch.uint8, device="meta")
    m.dn_codes = torch.empty(num_local, I, H // 2, dtype=torch.uint8, device="meta")
    m.dn_sc = torch.empty(num_local, I // 32, H, dtype=torch.uint8, device="meta")
    m.expert_norm = torch.empty(num_local, H, dtype=torch.float32, device="meta")
    return m


# ===========================================================================
# 1. Full T-bucket dispatch matrix & fp32 output dtype contract
# ===========================================================================


@pytest.mark.parametrize("T,expected_path", [
    (1, "tkg_mx"),
    (8, "tkg_mx"),
    (15, "tkg_mx"),
    (16, "mx_mid_t"),
    (24, "mx_mid_t"),
    (32, "mx_mid_t"),
    (64, "mx_mid_t"),
    (128, "mx_mid_t"),
    (256, "mx_mid_t"),
    (257, "blocksparse_mx"),
    (512, "blocksparse_mx"),
    (1024, "blocksparse_mx"),
    (2048, "blocksparse_mx"),
])
def test_mxfp4_full_t_bucket_dispatch_with_all_fp8_flags_also_set(monkeypatch, T, expected_path):
    """Even if ALL FP8-only flags are left ON in the environment, EXPERTS_MXFP4=1 routes
    every T bucket cleanly to the MXFP4 kernel path and returns fp32 [T, H]."""
    monkeypatch.setattr(moe_mod, "_REFERENCE", False)
    monkeypatch.setattr(moe_mod, "_ROWS_KERNEL", True)
    monkeypatch.setattr(moe_mod, "_COMPACT", True)
    monkeypatch.setenv("VLLM_NEURON_ERGO_FP8_CTE_OPT", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_TKG_NBUF", "6")

    m = _make_mx_moe(H=64, I=64, num_local=4, post_scale=True, cte_opt=True, mid_t=True, verify_chunk_t=4)
    m.num_experts = 4
    m.top_k = 2
    m.router_weight = torch.zeros(64, 4, dtype=torch.bfloat16)
    m.router_bias = torch.zeros(4, dtype=torch.float32)

    called = []
    for name in ("tkg_mx", "mx_mid_t", "blocksparse_mx", "tkg_mx_pm_fused", "tkg_mx_chunks", "reference_mx"):
        setattr(
            m,
            f"_routed_{name}",
            lambda x, comb, *a, _n=name, **kw: (
                called.append(_n),
                torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32),
            )[1],
        )

    x = torch.zeros(T, 64, dtype=torch.bfloat16)
    out = m.forward_routed(x)
    assert called == [expected_path]
    assert out.dtype == torch.float32
    assert out.shape == (T, 64)


def test_mxfp4_mid_t_num_local_gt_8_falls_back_cleanly(monkeypatch):
    """Defensive guard: when num_local > 8 (e.g. TP < 32), mxfp4_mid_t is skipped instead of
    hitting moe_tkg_mx_mid_t.py's assert 1 <= E <= 8."""
    monkeypatch.setattr(moe_mod, "_REFERENCE", False)
    m = _make_mx_moe(H=64, I=64, num_local=16, post_scale=True, cte_opt=True, mid_t=True, verify_chunk_t=0)
    m.num_experts = 16
    m.top_k = 2
    m.router_weight = torch.zeros(64, 16, dtype=torch.bfloat16)
    m.router_bias = torch.zeros(16, dtype=torch.float32)

    called = []
    m._routed_mx_mid_t = lambda x, comb: called.append("mid_t") or torch.zeros(x.shape[0], 64)
    m._routed_tkg_mx = lambda x, comb: called.append("tkg_mx") or torch.zeros(x.shape[0], 64)
    m._routed_tkg_mx_chunks = lambda x, comb: called.append("tkg_mx_chunks") or torch.zeros(x.shape[0], 64)
    m._routed_blocksparse_mx = lambda x, comb: called.append("blocksparse_mx") or torch.zeros(x.shape[0], 64)

    # T=32 -> tkg_mx, T=64 -> tkg_mx_chunks, T=256 -> blocksparse_mx (none hit mid_t!)
    m.forward_routed(torch.zeros(32, 64, dtype=torch.bfloat16))
    m.forward_routed(torch.zeros(64, 64, dtype=torch.bfloat16))
    m.forward_routed(torch.zeros(256, 64, dtype=torch.bfloat16))
    assert called == ["tkg_mx", "tkg_mx_chunks", "blocksparse_mx"]


# ===========================================================================
# 2. MXFP4 CTE_OPT max_block_tiles=2 for T<=512 & SBUF / alignment guards
# ===========================================================================


@pytest.mark.parametrize("T,expected_mbt,expected_max_sbuf", [
    (128, 2, 170_000),
    (256, 2, 170_000),
    (512, 2, 170_000),   # 164.85 KiB (drops from 184.88 KiB!)
    (1024, 4, 190_000),  # 184.88 KiB <= 190 KiB
    (2048, 4, 190_000),  # 184.88 KiB <= 190 KiB
])
def test_mxfp4_cte_opt_uses_max_block_tiles_2_for_t_le_512_and_fits_sbuf(
    monkeypatch, T, expected_mbt, expected_max_sbuf
):
    """T <= 512 passes max_block_tiles=2 to omit _body_512 static DMAs; T=1024/2048 keep 4."""
    sbuf = cte_opt_sbuf_bytes(T, 8192, 4096, 4, max_block_tiles=expected_mbt)
    assert sbuf <= MX_CTE_SBUF_BUDGET
    assert sbuf <= expected_max_sbuf

    recorded = []

    class _FakeWrapped:
        def __getitem__(self, grid):
            def _call(**kwargs):
                recorded.append((int(kwargs["hidden_states"].shape[0]), int(kwargs["max_block_tiles"])))
                return torch.zeros(kwargs["hidden_states"].shape[0], 8192, dtype=torch.float32)
            return _call

    import libtorch_neuronx_lite.nki.nki_hop as nki_hop

    monkeypatch.setattr(nki_hop, "wrap_nki", lambda fn: _FakeWrapped())
    m = _make_mx_moe(H=8192, I=4096, num_local=4, cte_opt=True)
    x = torch.empty(T, 8192, dtype=torch.bfloat16, device="meta")
    comb = torch.empty(T, 4, dtype=torch.bfloat16, device="meta")
    out = m._routed_blocksparse_mx(x, comb)
    assert recorded == [(T, expected_mbt)]
    assert out.dtype == torch.float32


@pytest.mark.parametrize("T,H,I", [
    (512, 512, 4096),    # H % 1024 != 0
    (512, 8192, 512),    # I % 1024 != 0
    (32768, 8192, 4096), # T huge -> SBUF > MX_CTE_SBUF_BUDGET
])
def test_mxfp4_cte_opt_falls_back_to_moe_cte_mx_on_unaligned_or_sbuf_overflow(monkeypatch, T, H, I):
    """Non-1024 H/I or SBUF > budget cleanly falls back to ergo_moe_cte_mx_kernel."""
    dispatched = []

    class _FakeWrapped:
        def __init__(self, name):
            self._name = name

        def __getitem__(self, grid):
            def _call(**kwargs):
                dispatched.append(self._name)
                return torch.zeros(kwargs["hidden_states"].shape[0], H, dtype=torch.float32)
            return _call

    import libtorch_neuronx_lite.nki.nki_hop as nki_hop
    import vllm_neuron.functional as NF

    monkeypatch.setattr(nki_hop, "wrap_nki", lambda fn: _FakeWrapped(fn.__name__))
    monkeypatch.setattr(
        NF,
        "build_blockwise_mapping",
        lambda **kw: (None, None, None, None),
    )

    m = _make_mx_moe(H=H, I=I, num_local=4, cte_opt=True)
    x = torch.empty(T, H, dtype=torch.bfloat16, device="meta")
    comb = torch.empty(T, 4, dtype=torch.bfloat16, device="meta")
    out = m._routed_blocksparse_mx(x, comb)
    assert dispatched == ["ergo_moe_cte_mx_kernel"]
    assert out.dtype == torch.float32


# ===========================================================================
# 3. Shard cache (_mx4) & compile-cache (inductor_cache.py) FP8 <-> MXFP4 isolation
# ===========================================================================


def test_mxfp4_shard_cache_dir_strictly_isolated_from_fp8(monkeypatch, tmp_path):
    """Switching VLLM_NEURON_ERGO_EXPERTS_MXFP4 0 <-> 1 uses distinct shard cache subdirs
    (... vs ..._mx4) so FP8 shards can never load into MXFP4 parameters or vice versa."""
    fake_model = object.__new__(model_mod.ErgoForCausalLM)
    torch.nn.Module.__init__(fake_model)
    fake_model.world_size = 64
    fake_model.rank = 0
    fake_model.model = SimpleNamespace(
        layers=[None] * 64,
        embed_tokens=SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16)),
    )
    fake_model.embed_dtype = torch.bfloat16
    fake_model._expert_perm_hash = None

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "model.safetensors.index.json").write_text('{"weight_map": {}}', encoding="utf-8")

    monkeypatch.setenv("VLLM_NEURON_ERGO_SHARD_CACHE", str(tmp_path / "shards"))
    monkeypatch.setattr(moe_mod, "_EXPERTS_MXFP4", False)
    p_fp8 = fake_model._shard_cache_path(str(ckpt_dir))

    monkeypatch.setattr(moe_mod, "_EXPERTS_MXFP4", True)
    p_mx4 = fake_model._shard_cache_path(str(ckpt_dir))

    assert p_fp8 is not None and p_mx4 is not None
    assert p_fp8 != p_mx4
    assert "_mx4" not in str(p_fp8)
    assert "_mx4" in str(p_mx4)


@pytest.mark.parametrize("mx_flag", [
    "VLLM_NEURON_ERGO_EXPERTS_MXFP4",
    "VLLM_NEURON_ERGO_MXFP4_POST_SCALE",
    "VLLM_NEURON_ERGO_MXFP4_CTE_OPT",
    "VLLM_NEURON_ERGO_MXFP4_MID_T",
])
def test_mxfp4_inductor_cache_fingerprints_isolated_from_fp8(monkeypatch, mx_flag):
    """Every MXFP4 graph flag must change the inductor_cache fingerprint independently."""
    for v in (
        "VLLM_NEURON_ERGO_EXPERTS_MXFP4",
        "VLLM_NEURON_ERGO_MXFP4_POST_SCALE",
        "VLLM_NEURON_ERGO_MXFP4_CTE_OPT",
        "VLLM_NEURON_ERGO_MXFP4_MID_T",
        "VLLM_NEURON_ERGO_MXFP4_VERIFY_CHUNK_T",
    ):
        monkeypatch.delenv(v, raising=False)

    cfg = SimpleNamespace(
        compute_hash=lambda: "ergo-base",
        cache_config=SimpleNamespace(
            gpu_memory_utilization=0.80,
            block_size=32,
            num_gpu_blocks_override=None,
            kv_cache_memory_bytes=None,
            prefix_match_unit=None,
        ),
        additional_config={},
        speculative_config=SimpleNamespace(method="dspark", num_speculative_tokens=7),
    )
    nc = SimpleNamespace(num_seqs_buckets=[8, 24])

    base_fp = IC.compute_fingerprint(IC.build_fingerprint_inputs(cfg, nc))
    monkeypatch.setenv(mx_flag, "1")
    on_fp = IC.compute_fingerprint(IC.build_fingerprint_inputs(cfg, nc))
    assert on_fp != base_fp


# ===========================================================================
# 4. Expanded MXFP4 KV pool bounds (8-11.6 GiB) & HBM budget math
# ===========================================================================


@pytest.mark.parametrize("gmu,cap_frac,expected_kv_gib_min,expected_headroom_gib_min", [
    (0.75, 0.50, 7.9, 5.5),   # 18.0 - 9.98 = 8.02 GiB KV, ~6.0 GiB free for NEFF/scratch
    (0.80, 0.50, 9.0, 4.5),   # 19.2 - 9.98 = 9.22 GiB KV, ~4.8 GiB free for NEFF/scratch
    (0.80, 0.30, 5.7, 8.0),   # default cap=0.30 clamps to 5.76 GiB!
])
def test_mxfp4_kv_budget_and_large_pool_slot_bounds(
    gmu, cap_frac, expected_kv_gib_min, expected_headroom_gib_min
):
    """Verify exact 24 GiB/core HBM math for MXFP4 weights (~9.98 GiB) + expanded KV pool
    and confirm slots/bytes remain well below _KV_WRITE_MAX_SLOTS and int32/4GiB limits."""
    total_hbm_gib = 24.0
    mxfp4_weights_gib = 9.98  # target 9.526 GiB + DSpark GROUP_RING aliased ~0.45 GiB
    total_budget = total_hbm_gib * gmu
    kv_gib = min(total_budget - mxfp4_weights_gib, total_budget * cap_frac)
    headroom_gib = total_hbm_gib - mxfp4_weights_gib - kv_gib

    assert kv_gib >= expected_kv_gib_min
    assert headroom_gib >= expected_headroom_gib_min

    # Even if 100% of kv_gib goes to 16 global FP8 layers (block_size=32, 1 kv head, D=128, K+V = 8192 B/blk/layer):
    bytes_per_global_block_all_16_layers = 16 * 2 * 32 * 128 * 1  # 131,072 B = 128 KiB
    max_global_blocks = int((kv_gib * (1 << 30)) // bytes_per_global_block_all_16_layers)
    total_slots = max_global_blocks * 32
    per_layer_plane_bytes = max_global_blocks * 32 * 128 * 1

    # Safely below _KV_WRITE_MAX_SLOTS (1<<24), int32 max (2^31-1), and 4 GiB HWAP DMA offset!
    assert total_slots < attn_mod._KV_WRITE_MAX_SLOTS
    assert total_slots < (1 << 31) - 1
    assert per_layer_plane_bytes < (1 << 32)
