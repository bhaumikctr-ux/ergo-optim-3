# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Fix A (FP8 CTE max_block_tiles=2 for T<=512 + flat prefill spill warning)
and Fix C (exhaustive NCC_EBIR026 pow2 gather verification across all B x rows x K x share_pad
buckets + NEFF multiplier accounting for VERIFY_BLOCK_ROWS/SWA/TIERED).
"""

from __future__ import annotations

import ast
import logging
import pathlib
import types

import pytest
import torch

from ergo_neuron.attention import _pow2_gather_chunks, _safe_index_select_0
from ergo_neuron.config import ErgoConfig
from ergo_neuron.kernels.moe_cte_fp8_opt import fp8_cte_opt_sbuf_bytes, SBUF_BUDGET
from vllm_neuron.vllm.spec_decode import dspark_rows


# ---------------------------------------------------------------------------
# Fix A: FP8 CTE max_block_tiles slimming + flat prefill HBM spill warning
# ---------------------------------------------------------------------------


def test_fp8_cte_opt_uses_max_block_tiles_2_for_subchunk_512(monkeypatch):
    """T <= 512 must pass max_block_tiles=2 to omit _body_512 static DMAs; T=2048 keeps 4."""
    import ergo_neuron.moe as moe_mod

    monkeypatch.setenv("VLLM_NEURON_ERGO_FP8_CTE_OPT", "1")
    monkeypatch.delenv("VLLM_NEURON_ERGO_TKG_DGE", raising=False)

    recorded: list[tuple[int, int]] = []

    class _FakeWrapped:
        def __getitem__(self, grid):
            def _call(**kwargs):
                recorded.append((int(kwargs["hidden_states"].shape[0]), int(kwargs["max_block_tiles"])))
                return torch.zeros_like(kwargs["hidden_states"], dtype=torch.float32)

            return _call

    import libtorch_neuronx_lite.nki.nki_hop as nki_hop

    monkeypatch.setattr(nki_hop, "wrap_nki", lambda fn: _FakeWrapped())

    moe = object.__new__(moe_mod.ErgoMoE)
    moe.up_weight = torch.empty(4, 1024, 1024, dtype=torch.uint8)
    moe.up_scale = torch.ones(4, 1024, dtype=torch.float32)
    moe.down_weight = torch.empty(4, 1024, 1024, dtype=torch.uint8)
    moe.down_scale = torch.ones(4, 1024, dtype=torch.float32)
    moe.expert_norm = torch.ones(4, 1024, dtype=torch.float32)
    moe.eps = 1e-6

    for T, expected_mbt in ((128, 2), (256, 2), (512, 2), (1024, 4), (2048, 4)):
        x = torch.zeros(T, 1024, dtype=torch.bfloat16)
        comb = torch.zeros(T, 4, dtype=torch.bfloat16)
        out = moe._routed_blocksparse(x, comb)
        assert out.shape == (T, 1024)
        assert recorded[-1] == (T, expected_mbt)


def test_fp8_cte_opt_sbuf_budget_max_block_tiles_2_and_4():
    """Real Ergo shape (H=8192, I=1024, E=4) fits SBUF with both max_block_tiles=2 (T=512) and 4 (T=2048)."""
    sbuf_512 = fp8_cte_opt_sbuf_bytes(512, 8192, 1024, 4, max_block_tiles=2)
    sbuf_2048 = fp8_cte_opt_sbuf_bytes(2048, 8192, 1024, 4, max_block_tiles=4)
    assert sbuf_512 <= SBUF_BUDGET
    assert sbuf_2048 <= SBUF_BUDGET
    # Dropping B=512 strictly reduces SBUF footprint as well as static DMA code size.
    assert sbuf_512 < sbuf_2048


def test_prefill_global_flat_large_ctx_warning(monkeypatch, caplog):
    """PREFILL_GLOBAL_FLAT=1 at >=262K ctx logs an HBM spill warning; OFF logs nothing."""
    import ergo_neuron.model as model_mod

    monkeypatch.setattr(model_mod, "ErgoModel", lambda cfg: torch.nn.Module())
    monkeypatch.setattr(
        model_mod,
        "get_tp_group",
        lambda: types.SimpleNamespace(world_size=1, rank_in_group=0, device_group=None),
    )

    from ergo_neuron.config import ErgoHFConfig

    hf_cfg = ErgoHFConfig(
        vocab_size=256,
        hidden_size=128,
        first_dense_intermediate_size=256,
        moe_intermediate_size=128,
        shared_intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        sliding_window=128,
        max_position_embeddings=524288,
    )
    cfg = ErgoConfig.from_configs(hf_cfg, None)

    monkeypatch.setenv("VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT", "0")
    with caplog.at_level(logging.WARNING, logger="ergo_neuron.model"):
        caplog.clear()
        model_mod.ErgoForCausalLM(cfg)
    assert not any("PREFILL_GLOBAL_FLAT" in r.message for r in caplog.records)

    monkeypatch.setenv("VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT", "1")
    with caplog.at_level(logging.WARNING, logger="ergo_neuron.model"):
        caplog.clear()
        model_mod.ErgoForCausalLM(cfg)
    assert any("PREFILL_GLOBAL_FLAT=1" in r.message and "1.5 GB" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Fix C: Exhaustive NCC_EBIR026 verification + NEFF multiplier check
# ---------------------------------------------------------------------------


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@pytest.mark.parametrize("B", [8, 16, 24])
@pytest.mark.parametrize("rows", [32, 64])
@pytest.mark.parametrize("K", [7, 8])
@pytest.mark.parametrize("share_pad", [False, True])
def test_fix_c_all_24_bucket_combos_pow2_safe_gather(B, rows, K, share_pad):
    """Every (B, rows, K, share_pad) combo decomposes all dim-0 gathers into pow2 tiles <= 128."""
    num_blocks, block_s = dspark_rows.block_geometry(B, rows, K, share_pad_row=share_pad)
    bs_total = num_blocks * block_s

    # All three gather lengths used in ErgoAttention.forward_decode:
    for length in (bs_total, rows, num_blocks):
        chunks = _pow2_gather_chunks(length)
        assert sum(chunks) == length
        assert all(_is_pow2(c) and c <= 128 for c in chunks), (
            f"Non-pow2 or >128 chunk in {chunks} for B={B}, rows={rows}, K={K}, share_pad={share_pad}"
        )

    # Exact parity against torch.Tensor.index_select for block_src, block_dst, block_req.
    layout = dspark_rows.build_layout([0] * B, B, rows, share_pad_row=share_pad)
    bl = dspark_rows.build_block_layout(layout, K)
    assert bl.num_blocks == num_blocks and bl.block_s == block_s

    x_rows = torch.randn(rows, 16, dtype=torch.bfloat16)
    src_idx = torch.from_numpy(bl.block_src.reshape(-1)).to(torch.int64)
    dst_idx = torch.from_numpy(bl.block_dst).to(torch.int64)
    req_idx = torch.from_numpy(bl.block_req).to(torch.int64)

    got_src = _safe_index_select_0(x_rows, src_idx)
    assert torch.equal(got_src, x_rows.index_select(0, src_idx))

    x_blocks = torch.randn(bs_total, 16, dtype=torch.bfloat16)
    got_dst = _safe_index_select_0(x_blocks, dst_idx)
    assert torch.equal(got_dst, x_blocks.index_select(0, dst_idx))

    bt = torch.arange(B * 4, dtype=torch.int32).view(B, 4)
    got_req = _safe_index_select_0(bt, req_idx)
    assert torch.equal(got_req, bt.index_select(0, req_idx))

    # For K=7 (K < block_s=8), num_blocks == B so SWA single-pass (no pre-write _write_block_kv) is active!
    if K == 7:
        assert num_blocks == B
        assert block_s == 8
    else:
        assert num_blocks > B


def test_fix_c_no_unprotected_decode_index_select_in_attention():
    """Audit attention.py AST: every decode/verify dim-0 index_select must go through _safe_index_select_0."""
    import ergo_neuron.attention as attn_mod

    src = pathlib.Path(attn_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)

    # Allowed raw .index_select(0, ...) sites: inside _safe_index_select_0 itself and prefill-only _prefill_bf16_cache_for.
    allowed_funcs = {"_safe_index_select_0", "_prefill_bf16_cache_for"}
    offenders: list[tuple[str, int]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self):
            self.stack: list[str] = []

        def visit_FunctionDef(self, node: ast.FunctionDef):
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        def visit_Call(self, node: ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "index_select"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == 0
            ):
                owner = self.stack[-1] if self.stack else "<module>"
                if owner not in allowed_funcs:
                    offenders.append((owner, node.lineno))
            self.generic_visit(node)

    _Visitor().visit(tree)
    assert offenders == [], f"Unprotected dim-0 index_select in attention.py: {offenders}"


def test_fix_c_tiered_neff_multiplier_accounting():
    """Confirm VERIFY_BLOCK_TIERED=1 multiplies verify NEFFs for B>=16 (3x at 262K/524K), 1x for B=8."""
    # B=8, K=7 -> num_blocks=8 (1 chunk -> tiered returns () -> 1 verify NEFF, no blowup).
    assert dspark_rows.tiered_profiles_for_bucket(8, 262144) == ()
    assert dspark_rows.tiered_profiles_for_bucket(8, 524288) == ()
    # B=24, K=7 -> num_blocks=24 (3 chunks -> 3 static tier profiles = 3x verify NEFFs!).
    p262 = dspark_rows.tiered_profiles_for_bucket(24, 262144)
    p524 = dspark_rows.tiered_profiles_for_bucket(24, 524288)
    assert len(p262) == 3
    assert len(p524) == 3
