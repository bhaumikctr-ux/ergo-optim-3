# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Fix B (VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC + duplicate no_spec fix)
and Fix D (inductor_cache DSpark switches + drafter redecorate guard_filter_fn + trace graph_type).
"""

from __future__ import annotations

import os
import types
from contextlib import contextmanager
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

from vllm_neuron import envs
from vllm_neuron.nn.rejection_sampler import rejection_sampler
from vllm_neuron.utils.bucket_utils import resolve_decode_ctx, validate_decode_grid_buckets
from vllm_neuron.vllm import inductor_cache as IC
from vllm_neuron.vllm.spec_decode import dspark_rows
from vllm_neuron.vllm.spec_decode.dflash import DFlashProposer
from vllm_neuron.vllm.worker.dspark_rows_runner import DSparkRowsRunnerMixin
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner
from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker


class _StubRunner(DSparkRowsRunnerMixin):
    """Minimal harness exposing DSparkRowsRunnerMixin + warmup/extract hooks."""

    def __init__(self, buckets=(8, 24), k=7):
        self.speculative_config = types.SimpleNamespace(
            method="dspark", num_speculative_tokens=k
        )
        self.neuron_config = types.SimpleNamespace(
            num_seqs_buckets=list(buckets),
            max_jump_forward_tokens=0,
        )
        self.drafter = MagicMock()
        self.drafter.num_speculative_tokens = k
        self.device = torch.device("cpu")
        self.lora_enabled = False
        self.use_async_scheduling = False
        self._tensor_replacer = None
        self.kv_cache_config = object()
        self._dcp_size = 8
        self.plain_calls: list[dict] = []
        self.verify_calls: list[dict] = []
        self.draft_calls: list[tuple] = []
        self.model = self._fake_model
        self.capture_backend_model = self._fake_capture

    def _fake_model(self, **kwargs):
        self.verify_calls.append(kwargs)
        return (torch.zeros(1),)

    def _fake_capture(self, **kwargs):
        self.verify_calls.append(kwargs)
        return None

    @contextmanager
    def _plain_decode_forward(self):
        def _run(**kwargs):
            self.plain_calls.append(kwargs)
            return (torch.zeros(1),)

        yield _run

    @contextmanager
    def _plain_decode_capture(self):
        def _run(**kwargs):
            self.plain_calls.append(kwargs)
            return None

        yield _run

    def _build_decode_synthetic_inputs(
        self,
        batch_size,
        context_len=256,
        spec_decode_enabled=False,
        decode_token_threshold=None,
        ctx_bucket=None,
        device=None,
        compiled_graph_input=False,
        rows_graph=None,
        verify_chunk_widths=None,
    ):
        n = rows_graph if rows_graph is not None else batch_size
        return {
            "input_ids": torch.ones(n, dtype=torch.int32),
            "batch_size": batch_size,
            "spec_decode_enabled": spec_decode_enabled,
            "decode_token_threshold": decode_token_threshold,
            "rows_graph": rows_graph,
            "ctx_bucket": ctx_bucket,
        }

    def _build_warmup_attention_metadata(
        self,
        num_tokens,
        num_reqs,
        ctx_bucket=None,
        device=None,
        rows_layout=None,
    ):
        return {"num_tokens": num_tokens, "num_reqs": num_reqs, "rows": rows_layout is not None}


# ---------------------------------------------------------------------------
# Fix B: VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC + duplicate no_spec fix
# ---------------------------------------------------------------------------


def test_skip_no_spec_default_off(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC", raising=False)
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64")
    assert envs.VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC == 0
    r = _StubRunner(buckets=(8, 24), k=7)
    assert r._rows_skip_no_spec_for(8) is False
    assert r._rows_skip_no_spec_for(24) is False
    # 0-draft step returns None when flag is OFF.
    layout = r._rows_plan_step(
        np.ones(4, dtype=np.int64), 8, has_spec_tokens=False, padded_or_packed=False, is_decode=True
    )
    assert layout is None


def test_skip_no_spec_enabled_skips_covered_buckets_keeps_plain_only(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC", "1")
    r = _StubRunner(buckets=(8, 24, 64), k=7)
    assert r._rows_skip_no_spec_for(8) is True
    assert r._rows_skip_no_spec_for(24) is True
    # Bucket 64 >= max(rows)=64 is plain-only: MUST keep its no_spec NEFF.
    assert r._rows_plain_only(64) is True
    assert r._rows_skip_no_spec_for(64) is False


@pytest.mark.parametrize("share_pad", [False, True])
@pytest.mark.parametrize("bucket,n_live", [(8, 1), (8, 8), (24, 1), (24, 16), (24, 24)])
def test_skip_no_spec_zero_draft_routing_and_rejection_sampler_parity(
    monkeypatch, share_pad, bucket, n_live
):
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC", "1")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SHARE_PAD", "1" if share_pad else "0")

    r = _StubRunner(buckets=(8, 24), k=7)
    actual = np.ones(n_live, dtype=np.int64)
    layout = r._rows_plan_step(
        actual, bucket, has_spec_tokens=False, padded_or_packed=False, is_decode=True
    )
    assert layout is not None
    assert layout.graph_rows == 32
    assert layout.padded_reqs == bucket
    assert layout.live_rows == n_live
    assert int(layout.num_draft.sum()) == 0

    # Prefill or multi-token or padded/packed steps must NEVER route here.
    assert (
        r._rows_plan_step(
            actual, bucket, has_spec_tokens=False, padded_or_packed=False, is_decode=False
        )
        is None
    )
    assert (
        r._rows_plan_step(
            np.array([512], dtype=np.int64),
            bucket,
            has_spec_tokens=False,
            padded_or_packed=False,
            is_decode=True,
        )
        is None
    )
    assert (
        r._rows_plan_step(
            actual, bucket, has_spec_tokens=False, padded_or_packed=True, is_decode=True
        )
        is None
    )

    # Rejection sampler with 0-draft rows layout must emit exact [bonus, -1, -1, ...] per live req.
    input_ids = torch.arange(100, 100 + n_live, dtype=torch.int32)
    md = r._rows_spec_metadata(layout, input_ids)
    sampled = torch.arange(1000, 1000 + layout.graph_rows, dtype=torch.int32)
    accepted = rejection_sampler(md, sampled)
    assert accepted.shape == (bucket, 8)
    for i in range(n_live):
        assert int(accepted[i, 0]) == int(sampled[layout.bonus[i]])
        assert torch.all(accepted[i, 1:] == -1)


def test_warmup_and_extract_no_duplicate_no_spec_and_skip_when_enabled(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64")

    # 1) Flag OFF: plain no_spec must run ONCE (not twice!) per bucket.
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC", "0")
    r_off = _StubRunner(buckets=(8, 24), k=7)
    NeuronModelRunner.warmup_decode(r_off, batch_size=8, ctx_bucket=262144)
    assert len(r_off.plain_calls) == 1
    assert [c["rows_graph"] for c in r_off.verify_calls] == [32, 64]

    r_off_cap = _StubRunner(buckets=(8, 24), k=7)
    NeuronModelRunner.extract_decode_graphs(r_off_cap, batch_size=8, ctx_bucket=262144)
    assert len(r_off_cap.plain_calls) == 1
    assert [c["rows_graph"] for c in r_off_cap.verify_calls] == [32, 64]

    # 2) Flag ON: plain no_spec is completely skipped for covered buckets (0 calls).
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC", "1")
    r_on = _StubRunner(buckets=(8, 24), k=7)
    NeuronModelRunner.warmup_decode(r_on, batch_size=24, ctx_bucket=262144)
    assert len(r_on.plain_calls) == 0
    assert [c["rows_graph"] for c in r_on.verify_calls] == [32, 64]

    r_on_cap = _StubRunner(buckets=(8, 24), k=7)
    NeuronModelRunner.extract_decode_graphs(r_on_cap, batch_size=24, ctx_bucket=262144)
    assert len(r_on_cap.plain_calls) == 0
    assert [c["rows_graph"] for c in r_on_cap.verify_calls] == [32, 64]


def test_decode_trace_jobs_skip_no_spec_and_rows_graph_type_none(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64")

    def _make_worker(buckets=(8, 24, 64)):
        w = object.__new__(NeuronWorker)
        w.vllm_config = types.SimpleNamespace(use_v2_model_runner=False)
        w.model_runner = _StubRunner(buckets=buckets, k=7)
        recorded = []

        def _fake_build_trace_job(model_input, *, native_compile_only=False, graph_type=None):
            recorded.append((model_input, graph_type))
            return (model_input, graph_type)

        w._build_trace_job = _fake_build_trace_job
        return w, recorded

    # Flag OFF: rows jobs use graph_type=None, no_spec uses graph_type="decode".
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC", "0")
    w_off, rec_off = _make_worker(buckets=(8, 24))
    w_off._build_decode_trace_jobs([(8, 262144)], native_compile_only=True)
    rows_jobs = [(inp, gt) for inp, gt in rec_off if inp["rows_graph"] is not None]
    nospec_jobs = [(inp, gt) for inp, gt in rec_off if inp["rows_graph"] is None]
    assert [inp["rows_graph"] for inp, _ in rows_jobs] == [32, 64]
    assert all(gt is None for _, gt in rows_jobs)
    assert len(nospec_jobs) == 1 and nospec_jobs[0][1] == "decode"

    # Flag ON: covered buckets skip no_spec, plain-only bucket (64) keeps no_spec.
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC", "1")
    w_on, rec_on = _make_worker(buckets=(8, 24, 64))
    w_on._build_decode_trace_jobs(
        [(8, 262144), (24, 262144), (64, 262144)], native_compile_only=True
    )
    nospec_batches = [inp["batch_size"] for inp, _ in rec_on if inp["rows_graph"] is None]
    assert nospec_batches == [64]
    rows_gts = [gt for inp, gt in rec_on if inp["rows_graph"] is not None]
    assert all(gt is None for gt in rows_gts)


def test_sparse_decode_grid_buckets_five_targets():
    grid = [
        [8, 65536],
        [8, 262144],
        [8, 524288],
        [24, 262144],
        [24, 524288],
    ]
    parsed = validate_decode_grid_buckets(
        grid,
        num_seqs_buckets=[8, 24],
        decode_context_length_buckets=[65536, 262144],
        max_model_len=524288,
    )
    assert len(parsed) == 5
    assert resolve_decode_ctx(parsed, 8, 65536) == 65536
    assert resolve_decode_ctx(parsed, 8, 262144) == 262144
    assert resolve_decode_ctx(parsed, 8, 524288) == 524288
    # Batch 24 has no 65536 bucket: cleanly rounds up to 262144.
    assert resolve_decode_ctx(parsed, 24, 65536) == 262144
    assert resolve_decode_ctx(parsed, 24, 262144) == 262144
    assert resolve_decode_ctx(parsed, 24, 524288) == 524288


# ---------------------------------------------------------------------------
# Fix D: inductor_cache DSpark switches + drafter redecorate guard_filter_fn
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "env_name,probe",
    [
        ("VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC", "1"),
        ("VLLM_NEURON_DSPARK_RING_KERNEL", "1"),
        ("VLLM_NEURON_DSPARK_GROUP_RING", "1"),
        ("VLLM_NEURON_DSPARK_WINDOW", "4096"),
    ],
)
def test_inductor_cache_keys_dspark_graph_switches(monkeypatch, env_name, probe):
    for attr, value in (
        ("_collect_buckets", {}),
        ("_kv_cache_sizing", {}),
        ("_prefix_match_unit", None),
        ("_platform_target", "trn2"),
        ("_compiler_options", {}),
        ("_versions", {}),
        ("_neff_cache_dir", ""),
    ):
        monkeypatch.setattr(IC, attr, lambda *a, _v=value, **k: _v)

    for k in (
        "VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC",
        "VLLM_NEURON_DSPARK_RING_KERNEL",
        "VLLM_NEURON_DSPARK_GROUP_RING",
        "VLLM_NEURON_DSPARK_WINDOW",
        "VLLM_NEURON_DSPARK_ROWS",
        "VLLM_NEURON_DSPARK_ROWS_SHARE_PAD",
        "VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE",
        "VLLM_NEURON_DSPARK_RING_LNC2",
        "VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS",
    ):
        monkeypatch.delenv(k, raising=False)

    spec = types.SimpleNamespace(method="dspark", num_speculative_tokens=7)
    cfg = types.SimpleNamespace(compute_hash=lambda: "h", speculative_config=spec)
    base = IC.build_fingerprint_inputs(cfg, None).get("model_switches", {})
    assert env_name not in base

    monkeypatch.setenv(env_name, probe)
    changed = IC.build_fingerprint_inputs(cfg, None).get("model_switches", {})
    assert changed.get(env_name) == probe
    assert IC.compute_fingerprint({"s": changed}) != IC.compute_fingerprint({"s": base})


def test_drafter_compile_and_redecorate_preserves_guard_filter_fn(monkeypatch):
    seen_guard_filters = []
    sentinel_filter = object()

    def _fake_torch_compile(model, **kwargs):
        opts = kwargs.get("options")
        if isinstance(opts, dict):
            # Simulate real torch.compile popping guard_filter_fn in-place!
            seen_guard_filters.append(opts.pop("guard_filter_fn", None))
        else:
            seen_guard_filters.append(None)
        wrapped = types.SimpleNamespace(_orig_mod=model)
        return wrapped

    monkeypatch.setattr(torch, "compile", _fake_torch_compile)
    monkeypatch.setattr(envs, "get_precompile_guard_filter_fn", lambda: sentinel_filter)

    import vllm_neuron.vllm.spec_decode.dflash as dflash_mod

    class _DummyDraftModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)

        @classmethod
        def from_configs(cls, **kwargs):
            return cls()

    monkeypatch.setattr(dflash_mod, "get_models", lambda: {"DummyDraft": _DummyDraftModel})
    monkeypatch.setattr(envs, "get_compile_backend_name", lambda: "eager")
    monkeypatch.setenv("VLLM_NEURON_CPU_COMPILE", "1")

    drafter = object.__new__(DFlashProposer)
    drafter.draft_model_config = types.SimpleNamespace(
        architecture="DummyDraft",
        hf_config=types.SimpleNamespace(hidden_size=4),
    )
    drafter.speculative_config = types.SimpleNamespace(model="dummy")
    drafter.on_device_sampling = False
    drafter.num_speculative_tokens = 7
    drafter.vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(enforce_eager=False),
        load_config=types.SimpleNamespace(download_dir=None),
    )
    compile_opts = {"guard_filter_fn": sentinel_filter, "other": 1}
    drafter.model = drafter.compile_and_load_draft_model(
        start_layer_idx=0, target_hidden_size=4, compile_options=compile_opts
    )
    # compile_and_load_draft_model must NOT have popped guard_filter_fn from self.compile_kwargs["options"].
    assert drafter.compile_kwargs["options"]["guard_filter_fn"] is sentinel_filter
    assert seen_guard_filters[-1] is sentinel_filter

    # Now redecorate via NeuronModelRunner.redecorate_compiled_model().
    runner = object.__new__(NeuronModelRunner)
    runner.model = types.SimpleNamespace(_orig_mod=torch.nn.Linear(4, 4))
    runner.compile_options = {}
    runner._fullgraph_enabled = True
    runner._compiled_encoder_attr = None
    runner._target_tensor_capture = None
    runner._draft_tensor_capture = None
    runner.drafter = drafter
    runner.redecorate_compiled_model()

    # Both the target model and the drafter must have received sentinel_filter!
    assert seen_guard_filters[-2] is sentinel_filter
    assert seen_guard_filters[-1] is sentinel_filter
    # And drafter.compile_kwargs["options"] must STILL retain guard_filter_fn for any future call.
    assert drafter.compile_kwargs["options"]["guard_filter_fn"] is sentinel_filter
