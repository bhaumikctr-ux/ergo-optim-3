# SPDX-License-Identifier: Apache-2.0
"""Unit, NKI-simulator, and opt-in Trn2 BIRSim tests for K4 block-128 LNC=2 prefill MoE CTE
(``VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK``).

Covers:
1. Default-off (``256``) vs opt-in (``128``, ``auto``) switch parsing and invalid-value rejection.
2. ``ErgoMoE._routed_blocksparse`` dispatch wiring (default -> ``ergo_moe_cte_kernel``;
   ``128`` / ``auto`` for ``T <= 4096`` -> ``ergo_moe_cte_b128_kernel``; ``auto`` for ``T > 4096``
   -> ``ergo_moe_cte_kernel``; MXFP4 remains on block 256; ``fp32_acc`` propagates).
3. ``nki.simulate`` numerical parity vs exact FP32 reference for both ``e5m2`` and ``e4m3`` weights,
   both ``fp32_acc=False`` and ``fp32_acc=True``, LNC=2 and LNC=1, padding tokens (``-1``),
   multi-expert tokens, idle experts, and zero-active-blocks.
4. Opt-in (``ERGO_RUN_BIRSIM=1``) real ``neuronx-cc`` Trn2 LNC=2 compilation & BIRSim at full
   Ergo production dimensions (``H=8192, I=4096, E=4``), verifying no FP8 x FP8 matmul and
   idle-expert safety.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np
import pytest
import torch

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

ml_dtypes = pytest.importorskip("ml_dtypes")
nki = pytest.importorskip("nki")
nisa = pytest.importorskip("nki.isa")

from ergo_neuron.config import ErgoConfig  # noqa: E402
from ergo_neuron.kernels.moe_cte import (  # noqa: E402
    ergo_moe_cte_b128_kernel,
    ergo_moe_cte_kernel,
)
from ergo_neuron.moe import (  # noqa: E402
    ErgoMoE,
    prefill_moe_block_mode,
    prefill_moe_block_size,
)
from ergo_neuron.mxfp4 import mxfp4_dequant_reference, mxfp4_to_fp8_rows  # noqa: E402

BF16 = ml_dtypes.bfloat16
LEGACY_E4M3 = ml_dtypes.float8_e4m3
_NP_FP8 = {
    torch.float8_e5m2: ml_dtypes.float8_e5m2,
    torch.float8_e4m3fn: LEGACY_E4M3,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_np(t: torch.Tensor):
    if t.dtype in _NP_FP8:
        return t.contiguous().view(torch.uint8).numpy().view(_NP_FP8[t.dtype])
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16).numpy().view(BF16)
    return t.contiguous().numpy()


def _make_experts(E: int, H: int, I: int, seed: int, fmt: str = "e5m2", lo: int = 116, hi: int = 125):
    rng = np.random.default_rng(seed)
    ub = torch.from_numpy(rng.integers(0, 256, (E, I, H // 2), dtype=np.uint8))
    us = torch.from_numpy(rng.integers(lo, hi + 1, (E, I, H // 32), dtype=np.uint8))
    db = torch.from_numpy(rng.integers(0, 256, (E, H, I // 2), dtype=np.uint8))
    ds = torch.from_numpy(rng.integers(lo, hi + 1, (E, H, I // 32), dtype=np.uint8))
    up, up_s, dn, dn_s = [], [], [], []
    for e in range(E):
        w, r, n = mxfp4_to_fp8_rows(ub[e], us[e], fmt)
        assert n == 0
        up.append(w.t().contiguous())
        up_s.append(r)
        w, r, n = mxfp4_to_fp8_rows(db[e], ds[e], fmt)
        assert n == 0
        dn.append(w.t().contiguous())
        dn_s.append(r)
    return (
        dict(up=torch.stack(up), up_s=torch.stack(up_s), dn=torch.stack(dn), dn_s=torch.stack(dn_s)),
        dict(ub=ub, us=us, db=db, ds=ds),
    )


def _build_routing(T: int, E: int, counts: list[int], seed: int, routed_rows: int | None = None):
    rng = np.random.default_rng(seed)
    rows = routed_rows if routed_rows is not None else T
    comb = torch.zeros(T, E, dtype=torch.float32)
    for e, n in enumerate(counts):
        if n > 0:
            pick = torch.from_numpy(rng.permutation(rows)[:n])
            comb[pick, e] = torch.from_numpy((0.4 + 0.6 * rng.random(n)).astype(np.float32))
    return comb


def _build_blockwise(comb: torch.Tensor, B: int):
    T, E = comb.shape
    tok: list[int] = []
    blk: list[int] = []
    for e in range(E):
        ids = (comb[:, e] != 0).nonzero().flatten().tolist()
        for i in range(0, len(ids), B):
            chunk = ids[i : i + B]
            tok += chunk + [-1] * (B - len(chunk))
            blk.append(e)
    n_real = len(blk)
    # Trailing dummy block + 2 zero condition slots matching build_blockwise_mapping + moe.py
    tok += [-1] * B
    blk.append(0)
    cond = [1] * n_real + [0] * 3
    return (
        torch.tensor(tok, dtype=torch.int32),
        torch.tensor(blk, dtype=torch.int32),
        torch.tensor(cond, dtype=torch.int32),
        n_real,
    )


def _reference_cte(x: torch.Tensor, comb: torch.Tensor, orig: dict, norm_w: torch.Tensor, eps: float):
    T, H = x.shape
    E = comb.shape[1]
    ref = torch.zeros(T, H, dtype=torch.float32)
    for e in range(E):
        rows = (comb[:, e] != 0).nonzero().flatten()
        if len(rows) == 0:
            continue
        wu = mxfp4_dequant_reference(orig["ub"][e], orig["us"][e])  # [I, H]
        h = torch.relu(x[rows].float() @ wu.t()).square()
        wd = mxfp4_dequant_reference(orig["db"][e], orig["ds"][e])  # [H, I]
        y = h @ wd.t()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * norm_w[e]
        ref[rows] += y * comb[rows, e : e + 1]
    return ref


def _rel_err(got: torch.Tensor, ref: torch.Tensor) -> float:
    denom = float(ref.abs().max())
    if denom == 0.0:
        return float((got - ref).abs().max())
    return float((got - ref).abs().max()) / denom


class _MatmulLog:
    def __init__(self):
        self.calls: list[tuple[str, str, bool, str]] = []

    def __enter__(self):
        self._orig = nisa.nc_matmul
        log = self

        def spy(*args, **kw):
            stat = kw.get("stationary", args[1] if len(args) > 1 else None)
            mov = kw.get("moving", args[2] if len(args) > 2 else None)
            s_dt = str(getattr(stat, "dtype", "?"))
            m_dt = str(getattr(mov, "dtype", "?"))
            perf = str(kw.get("perf_mode", "none"))
            log.calls.append((s_dt, m_dt, ("float8" in s_dt and "float8" in m_dt), perf))
            return log._orig(*args, **kw)

        nisa.nc_matmul = spy
        return self

    def __exit__(self, *exc):
        nisa.nc_matmul = self._orig

    def fp8_x_fp8(self):
        return [c for c in self.calls if c[2] or "double" in c[3].lower()]


# ---------------------------------------------------------------------------
# 1. Switch parsing tests (default-off & opt-in)
# ---------------------------------------------------------------------------


def test_prefill_block_default_is_256(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK", raising=False)
    assert prefill_moe_block_mode() == "256"
    for T in (129, 256, 512, 2048, 4096, 8192):
        assert prefill_moe_block_size(T) == 256


def test_prefill_block_modes_and_auto_threshold(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK", "128")
    assert prefill_moe_block_mode() == "128"
    for T in (129, 512, 2048, 4096, 8192):
        assert prefill_moe_block_size(T) == 128

    monkeypatch.setenv("VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK", " AUTO ")
    assert prefill_moe_block_mode() == "auto"
    for T in (129, 512, 2048, 4096):
        assert prefill_moe_block_size(T) == 128
    for T in (4097, 8192):
        assert prefill_moe_block_size(T) == 256

    monkeypatch.setenv("VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK", "256")
    assert prefill_moe_block_mode() == "256"
    assert prefill_moe_block_size(512) == 256


@pytest.mark.parametrize("bad", ["64", "512", "true", "1", "b128"])
def test_prefill_block_invalid_raises(monkeypatch, bad):
    monkeypatch.setenv("VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK", bad)
    with pytest.raises(ValueError, match="VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK"):
        prefill_moe_block_mode()


# ---------------------------------------------------------------------------
# 2. ErgoMoE._routed_blocksparse dispatch wiring
# ---------------------------------------------------------------------------


class _FakeTP:
    world_size = 1
    rank_in_group = 0
    rank_in_group_tensor = None


def _make_stub_moe(monkeypatch, *, experts_mxfp4: bool = False):
    import ergo_neuron.moe as moe_mod

    monkeypatch.setattr(moe_mod, "get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr(moe_mod, "_EXPERTS_MXFP4", experts_mxfp4)
    cfg = ErgoConfig(
        hidden_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=256,
        shared_intermediate_size=256,
        vocab_size=512,
        max_position_embeddings=512,
    )
    return ErgoMoE(cfg)


def test_routed_blocksparse_dispatch_default_and_opt_in(monkeypatch):
    import ergo_neuron.moe as moe_mod
    import libtorch_neuronx_lite.nki.nki_hop as nki_hop

    moe = _make_stub_moe(monkeypatch)
    calls: list[tuple[object, dict]] = []
    mapping_blocks: list[int] = []

    def fake_build_mapping(**kw):
        mapping_blocks.append(kw["block_size"])
        T = kw["expert_affinities"].shape[0]
        E = kw["num_local_experts"]
        B = kw["block_size"]
        return (
            torch.zeros(T * E, 1),
            torch.full((B,), -1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
        )

    import vllm_neuron.functional as nf

    monkeypatch.setattr(nf, "build_blockwise_mapping", fake_build_mapping)

    def fake_wrap(kernel):
        class _Launcher:
            def __getitem__(self, grid):
                def _run(**kw):
                    calls.append((kernel, kw))
                    return torch.zeros_like(kw["hidden_states"], dtype=torch.float32)

                return _run

        return _Launcher()

    monkeypatch.setattr(nki_hop, "wrap_nki", fake_wrap)

    x_small = torch.zeros(512, 256, dtype=torch.bfloat16)
    comb_small = torch.zeros(512, 2, dtype=torch.float32)
    x_big = torch.zeros(8192, 256, dtype=torch.bfloat16)
    comb_big = torch.zeros(8192, 2, dtype=torch.float32)

    # Default (unset): upstream block-256 kernel
    monkeypatch.delenv("VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK", raising=False)
    moe._routed_blocksparse(x_small, comb_small)
    assert mapping_blocks[-1] == 256
    assert calls[-1][0] is ergo_moe_cte_kernel
    assert calls[-1][1]["block_size"] == 256

    # Opt-in "128": K4 block-128 kernel even at T=8192, respects _PREFILL_FP32_ACC
    monkeypatch.setenv("VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK", "128")
    monkeypatch.setattr(moe_mod, "_PREFILL_FP32_ACC", True)
    moe._routed_blocksparse(x_small, comb_small)
    assert mapping_blocks[-1] == 128
    assert calls[-1][0] is ergo_moe_cte_b128_kernel
    assert calls[-1][1]["block_size"] == 128
    assert calls[-1][1]["fp32_acc"] is True
    assert calls[-1][1]["up_scale"].shape == (2, 256)
    assert calls[-1][1]["down_scale"].shape == (2, 256)
    assert calls[-1][1]["expert_affinities_masked"].dtype == torch.float32

    # Opt-in "auto": block 128 for T <= 4096, block 256 for T > 4096
    monkeypatch.setenv("VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK", "auto")
    monkeypatch.setattr(moe_mod, "_PREFILL_FP32_ACC", False)
    moe._routed_blocksparse(x_small, comb_small)
    assert mapping_blocks[-1] == 128 and calls[-1][0] is ergo_moe_cte_b128_kernel
    assert calls[-1][1]["fp32_acc"] is False

    moe._routed_blocksparse(x_big, comb_big)
    assert mapping_blocks[-1] == 256 and calls[-1][0] is ergo_moe_cte_kernel

    # Other Batch 1 flags must NOT implicitly activate K4
    monkeypatch.delenv("VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK", raising=False)
    monkeypatch.setenv("VLLM_NEURON_ERGO_TKG_DGE", "hw2")
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_ROUTER", "1")
    moe._routed_blocksparse(x_small, comb_small)
    assert mapping_blocks[-1] == 256 and calls[-1][0] is ergo_moe_cte_kernel


def test_mxfp4_prefill_stays_on_block_256(monkeypatch):
    import libtorch_neuronx_lite.nki.nki_hop as nki_hop

    moe = _make_stub_moe(monkeypatch, experts_mxfp4=True)
    mapping_blocks: list[int] = []
    seen_kernels: list[object] = []

    def fake_build_mapping(**kw):
        mapping_blocks.append(kw["block_size"])
        T = kw["expert_affinities"].shape[0]
        E = kw["num_local_experts"]
        B = kw["block_size"]
        return (
            torch.zeros(T * E, 1),
            torch.full((B,), -1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
        )

    import vllm_neuron.functional as nf

    monkeypatch.setattr(nf, "build_blockwise_mapping", fake_build_mapping)

    def fake_wrap(kernel):
        class _Launcher:
            def __getitem__(self, grid):
                def _run(**kw):
                    seen_kernels.append((kernel, kw["block_size"]))
                    return torch.zeros_like(kw["hidden_states"], dtype=torch.float32)

                return _run

        return _Launcher()

    monkeypatch.setattr(nki_hop, "wrap_nki", fake_wrap)
    monkeypatch.setenv("VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK", "128")
    moe._routed_blocksparse_mx(torch.zeros(512, 256, dtype=torch.bfloat16), torch.zeros(512, 2))
    assert mapping_blocks == [256]
    assert seen_kernels[0][1] == 256 and seen_kernels[0][0] is not ergo_moe_cte_b128_kernel


# ---------------------------------------------------------------------------
# 3. NKI simulator numerical parity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["e5m2", "e4m3"])
@pytest.mark.parametrize("fp32_acc", [False, True])
@pytest.mark.parametrize("lnc", [2, 1])
def test_b128_nki_simulate_parity(fmt, fp32_acc, lnc):
    # Small shape satisfying H % (n_shards * 512) == 0 and I % (n_shards * 512) == 0
    T, H, I, E = 300, 1024, 1024, 4
    eps = 1e-6
    stored, orig = _make_experts(E, H, I, seed=11 if fmt == "e5m2" else 13, fmt=fmt)
    rng = np.random.default_rng(101)
    x = torch.from_numpy(rng.standard_normal((T, H)).astype(np.float32)).to(torch.bfloat16)
    norm_w = torch.from_numpy((1.0 + 0.1 * rng.standard_normal((E, H))).astype(np.float32))
    # Skewed routing: expert 0 has 190 tokens (1 full + 1 partial block), expert 1 has 128 exact,
    # expert 2 is idle (0 tokens), expert 3 has 50 tokens; last 40 rows are unrouted padding.
    comb = _build_routing(T, E, [190, 128, 0, 50], seed=42, routed_rows=260)
    # Ensure multiple tokens route to >1 local expert so cross-expert accumulation is exercised
    assert int(((comb != 0).sum(dim=1) >= 2).sum()) > 10

    # Poison idle expert 2 with NaN bytes: kernel must never read expert 2
    up_w = stored["up"].clone()
    dn_w = stored["dn"].clone()
    up_w[2] = torch.full(up_w[2].shape, 0x7F, dtype=torch.uint8).view(up_w.dtype)
    dn_w[2] = torch.full(dn_w[2].shape, 0x7F, dtype=torch.uint8).view(dn_w.dtype)

    tok, blk, cond, _ = _build_blockwise(comb, 128)
    log = _MatmulLog()
    with log:
        out = nki.simulate(ergo_moe_cte_b128_kernel)[lnc](
            hidden_states=_to_np(x),
            expert_affinities_masked=comb.reshape(-1, 1).numpy(),
            up_weight=_to_np(up_w),
            up_scale=stored["up_s"].numpy(),
            down_weight=_to_np(dn_w),
            down_scale=stored["dn_s"].numpy(),
            expert_norm=norm_w.numpy(),
            token_position_to_id=tok.numpy(),
            block_to_expert=blk.numpy(),
            conditions=cond.numpy(),
            block_size=128,
            eps=eps,
            fp32_acc=fp32_acc,
        )

    expected_dtype = np.float32 if fp32_acc else BF16
    assert out.dtype == expected_dtype, (out.dtype, expected_dtype)
    got = torch.from_numpy(np.asarray(out, np.float32).copy())
    assert got.shape == (T, H)
    assert not torch.isnan(got).any(), "NaN in output"
    # Unrouted tail rows must remain exact zero
    assert float(got[260:].abs().max()) == 0.0

    ref = _reference_cte(x, comb, orig, norm_w, eps)
    err = _rel_err(got, ref)
    assert err < 0.025, f"fmt={fmt} fp32_acc={fp32_acc} lnc={lnc} max rel err={err:.5f}"
    # No FP8 x FP8 matmul or double-row perf_mode
    assert log.calls and not log.fp8_x_fp8(), log.fp8_x_fp8()


def test_b128_nki_simulate_zero_active_blocks():
    """Zero real blocks (conditions all 0) must return exact zeros without touching weights."""
    T, H, I, E = 256, 1024, 1024, 4
    stored, _ = _make_experts(E, H, I, seed=19, fmt="e5m2")
    x = torch.randn(T, H, dtype=torch.bfloat16)
    norm_w = torch.ones(E, H, dtype=torch.float32)
    comb = torch.zeros(T, E, dtype=torch.float32)
    tok, blk, cond, n_real = _build_blockwise(comb, 128)
    assert n_real == 0

    out = nki.simulate(ergo_moe_cte_b128_kernel)[2](
        hidden_states=_to_np(x),
        expert_affinities_masked=comb.reshape(-1, 1).numpy(),
        up_weight=_to_np(stored["up"]),
        up_scale=stored["up_s"].numpy(),
        down_weight=_to_np(stored["dn"]),
        down_scale=stored["dn_s"].numpy(),
        expert_norm=norm_w.numpy(),
        token_position_to_id=tok.numpy(),
        block_to_expert=blk.numpy(),
        conditions=cond.numpy(),
        block_size=128,
        eps=1e-6,
        fp32_acc=True,
    )
    got = np.asarray(out, np.float32)
    assert got.shape == (T, H) and float(np.abs(got).max()) == 0.0


# ---------------------------------------------------------------------------
# 4. Opt-in real neuronx-cc Trn2 LNC=2 BIRSim at full Ergo production shape
# ---------------------------------------------------------------------------


def _backend_missing_libs():
    try:
        import neuronxcc
    except ImportError:
        return "neuronxcc is not installed"
    walrus = os.path.join(os.path.dirname(neuronxcc.__file__), "starfish", "bin", "walrus_driver")
    if not os.path.exists(walrus) or shutil.which("ldd") is None:
        return None
    out = subprocess.run(["ldd", walrus], capture_output=True, text=True).stdout
    missing = [line.split()[0] for line in out.splitlines() if "not found" in line]
    return f"walrus_driver needs {', '.join(missing)}" if missing else None


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("ERGO_RUN_BIRSIM") != "1", reason="opt-in: set ERGO_RUN_BIRSIM=1")
@pytest.mark.parametrize("T,fp32_acc", [(512, False), (512, True), (2048, False)])
def test_b128_birsim_production_shape(T, fp32_acc):
    missing = _backend_missing_libs()
    if missing:
        pytest.skip(missing)
    from nki.framework.compiled import StandaloneKernel

    H, I, E = 8192, 4096, 4
    eps = 1e-6
    stored, orig = _make_experts(E, H, I, seed=29 + T, fmt="e5m2")
    rng = np.random.default_rng(77 + T)
    x = torch.from_numpy(rng.standard_normal((T, H)).astype(np.float32)).to(torch.bfloat16)
    norm_w = torch.from_numpy((1.0 + 0.1 * rng.standard_normal((E, H))).astype(np.float32))
    routed_rows = int(T * 0.8)
    # Skewed routing with multi-block hot expert, exact-128 expert, idle expert, and partial tail
    counts = [min(300, routed_rows), 128, 0, 25]
    comb = _build_routing(T, E, counts, seed=T, routed_rows=routed_rows)
    up_w = stored["up"].clone()
    dn_w = stored["dn"].clone()
    up_w[2] = torch.full(up_w[2].shape, 0x7F, dtype=torch.uint8).view(up_w.dtype)
    dn_w[2] = torch.full(dn_w[2].shape, 0x7F, dtype=torch.uint8).view(dn_w.dtype)
    tok, blk, cond, _ = _build_blockwise(comb, 128)

    log = _MatmulLog()
    with log:
        out = StandaloneKernel(
            func=ergo_moe_cte_b128_kernel.func,
            target="trn2",
            _enable_simulation=True,
            lnc=2,
        )(
            hidden_states=_to_np(x),
            expert_affinities_masked=comb.reshape(-1, 1).numpy(),
            up_weight=_to_np(up_w),
            up_scale=stored["up_s"].numpy(),
            down_weight=_to_np(dn_w),
            down_scale=stored["dn_s"].numpy(),
            expert_norm=norm_w.numpy(),
            token_position_to_id=tok.numpy(),
            block_to_expert=blk.numpy(),
            conditions=cond.numpy(),
            block_size=128,
            eps=eps,
            fp32_acc=fp32_acc,
        )

    got = torch.from_numpy(np.asarray(out, np.float32).copy())
    assert got.shape == (T, H)
    assert not torch.isnan(got).any(), "NaN in BIRSim output"
    assert float(got[routed_rows:].abs().max()) == 0.0
    ref = _reference_cte(x, comb, orig, norm_w, eps)
    err = _rel_err(got, ref)
    assert err < 0.025, f"BIRSim K4 T={T} fp32_acc={fp32_acc} max rel err={err:.5f}"
    assert log.calls and not log.fp8_x_fp8(), log.fp8_x_fp8()
