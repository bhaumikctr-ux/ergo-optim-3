# SPDX-License-Identifier: Apache-2.0
"""Every environment switch the Ergo source reads, in one table.

This module is data only: the code still reads each switch where it always did. The table says, for
each ``VLLM_NEURON_*`` name, its default, its kind, where the value is read, and the README section
that holds its row. ``test/unit/test_switches_complete.py`` keeps the table honest:

* every ``VLLM_NEURON_*`` name that appears in ``contrib/models/ergo/src`` is in the table;
* every ``graph`` name, set to its ``probe`` value, changes the compile-cache key
  (``vllm_neuron.vllm.inductor_cache``), and none changes it while unset;
* every non-``diag`` name has a row in ``contrib/models/ergo/README.md``, in the section named here.

Kinds:

``graph``
    The value changes the traced or compiled graph (an op, a shape, a dtype, a layer count, a
    compiler argument, or how a cache is bound). The compile-cache key must list it while it is
    set to a value other than the default, or a restart with another value restores the package
    of the other graph and the switch does nothing.
``host``
    Host-side behaviour only (a path, a mode of the start-up); the graphs are the same.
``diag``
    Diagnostics that do not change a graph (a permission, a log).

A switch that exists only for a diagnostic but changes the traced graph is ``graph``: the key,
not the purpose, decides (``DIAG_SKIP_KV_WRITE``).

To add a switch: add one row here, one row to the README section named by ``anchor`` and, for a
``graph`` switch, one line in ``_model_graph_switches()`` of ``inductor_cache.py``. The test names
whichever of the three is missing.

Examples:
    >>> SWITCHES["VLLM_NEURON_ERGO_DECODE_FLAT"].kind
    'graph'
    >>> sorted(graph_names())[:2]
    ['VLLM_NEURON_CP_SEG_MAX', 'VLLM_NEURON_DECODE_OPT_LEVEL']
"""

from typing import NamedTuple

SETTINGS = "settings"
FP8_WRITE = "fp8-decode-write-switches"


class Switch(NamedTuple):
    """One environment switch.

    Attributes:
        default: What the code does when the variable is unset, as the README writes it.
        kind: ``"graph"``, ``"host"`` or ``"diag"`` (module docstring).
        anchor: GitHub slug of the README heading whose table holds the row.
        probe: For a ``graph`` switch, a valid value other than the default (the test sets it).
        read_in: The file that reads the value (relative to ``src`` for Ergo files).
        evidence: Why the kind is what it is, where the code does not say so by itself.
    """

    default: str
    kind: str
    anchor: str
    probe: str = ""
    read_in: str = ""
    evidence: str = ""


def _graph(default, probe, read_in, anchor=SETTINGS, evidence=""):
    return Switch(default, "graph", anchor, probe, read_in, evidence)


_P = "VLLM_NEURON_"
_E = "VLLM_NEURON_ERGO_"

SWITCHES: dict[str, Switch] = {
    # --- Ergo graph switches, on when "1" (read in config.py) ---
    _E + "HEAD_ROWS": _graph("0", "1", "config.py"),
    _E + "ROUTE_LOCAL": _graph("0", "1", "config.py"),
    _E + "DECODE_FLAT": _graph("0", "1", "config.py"),
    _E + "PREFILL_GLOBAL_FLAT": _graph("0", "1", "config.py"),
    _E + "EMBED_DTYPE": _graph("fp32", "bf16", "config.py"),
    # --- Ergo graph switches, off by default, read as "1" (model.py / attention.py / moe.py) ---
    _E + "FP8_PREFILL_GATHER": _graph("0", "1", "attention.py"),
    _E + "FP8_PREFILL_KV_WRITE_KERNEL": _graph("0", "1", "attention.py"),
    _E + "FP8_PREFILL_KV_GATHER_KERNEL": _graph("0", "1", "attention.py"),
    _E + "PREFILL_FUSED_EPILOGUE": _graph("0", "1", "model.py"),
    _E + "PREFILL_SPLIT_REDUCE": _graph("0", "1", "model.py"),
    _E + "FUSED_NORM_GATE": _graph("0", "1", "model.py"),
    _E + "FUSED_POST_FFN": _graph("0", "1", "model.py"),
    _E + "FUSED_ROUTER": _graph("0", "1", "model.py"),
    _E + "FUSED_SHARED_EXPERT": _graph("0", "1", "moe.py"),
    _E + "HIERARCHICAL_AR": _graph("0", "1", "comm.py"),
    _E + "PREFILL_QKV_PE_TRANSPOSE": _graph("0", "1", "attention.py"),
    _E + "OPROJ_FP32_OUT": _graph("0", "1", "attention.py"),
    _E + "MOE_COMPACT": _graph("0", "1", "moe.py"),
    _E + "MOE_ROWS_KERNEL": _graph("0", "1", "moe.py"),
    _E + "DENSE4_AUTO_CROSSOVER": _graph("0", "1", "moe.py"),
    _E + "MOE_REFERENCE": _graph("0", "1", "moe.py"),
    _E + "PREFILL_FP32_ACC": _graph("0", "1", "moe.py"),
    _E + "FP32_COLLECTIVES": _graph("0", "1", "attention.py"),
    _E + "EXPERTS_MXFP4": _graph("0", "1", "moe.py"),
    _E + "MXFP4_POST_SCALE": _graph("0", "1", "moe.py"),
    _E + "MXFP4_CTE_OPT": _graph("0", "1", "moe.py"),
    _E + "FP8_CTE_OPT": _graph("0", "1", "moe.py"),
    _E + "MXFP4_VERIFY_CHUNK_T": _graph("0", "4", "moe.py"),
    _E + "MXFP4_MID_T": _graph("0", "1", "moe.py"),
    _E + "VERIFY_BLOCK_ROWS": _graph("0", "1", "attention.py"),
    _E + "VERIFY_BLOCK_SWA": _graph("0", "1", "attention.py"),
    _E + "VERIFY_BLOCK_TIERED": _graph("0", "1", "attention.py"),
    _E + "VERIFY_TIERED_CHUNK_SIZE": _graph("8", "4", "vllm_neuron/vllm/spec_decode/dspark_rows.py"),
    _E + "VERIFY_TIERED_MIN_CTX": _graph("131072", "524288", "vllm_neuron/vllm/spec_decode/dspark_rows.py"),
    _E + "VERIFY_TIERED_MIN_BLOCKS": _graph("0", "12", "vllm_neuron/vllm/spec_decode/dspark_rows.py"),
    _E + "FP8_DECODE_HOIST_INDEX": _graph("0", "1", "attention.py", FP8_WRITE),
    _E + "FP8_DECODE_LANE_SCATTER": _graph("0", "1", "attention.py", FP8_WRITE),
    _E + "FP8_DECODE_CLAMP_NARROW": _graph("0", "1", "attention.py", FP8_WRITE),
    # --- Ergo graph switches, on by default ---
    _E + "KV_WRITE_KERNEL": _graph("1", "0", "attention.py"),
    _E + "FP8_PREFILL_BF16": _graph("1", "0", "attention.py"),
    _E + "FP8_DECODE_ONE_PASS": _graph("1", "0", "attention.py", FP8_WRITE),
    _E + "FP8_DECODE_CLAMP": _graph("1", "0", "attention.py", FP8_WRITE),
    # --- Ergo graph switches with a value list ---
    _E + "FP32_REDUCE": _graph("all", "off", "reduce.py"),
    _E + "VERIFY_ATTN": _graph("rows", "block", "attention.py"),
    _E + "TKG_DGE": _graph("auto", "hw2", "moe.py"),
    _E + "MXFP4_CTE_DGE": _graph("auto", "hw2", "moe.py"),
    _E + "TKG_NBUF": _graph("6", "4", "moe.py"),
    _E + "DENSE4_MIN_T": _graph("0", "16", "moe.py"),
    _E + "MOE_PREFILL_BLOCK": _graph("256", "auto", "moe.py"),
    _E + "EXPERT_FP8": _graph(
        "e5m2", "e4m3", "mxfp4.py",
        evidence="moe.py:189 takes the dtype of the routed expert weights from expert_fp8_format(): a "
        "parameter dtype is part of the graph (the rule in the docstring of _model_graph_switches). "
        "The vLLM config hash is over config fields and cannot see an environment variable.",
    ),
    _E + "NUM_LAYERS": _graph(
        "unset", "2", "config.py",
        evidence="config.py layer_limit() cuts ErgoHFConfig.num_hidden_layers, so the traced model has fewer "
        "layers; the model path, and with it the vLLM config hash, stay the same.",
    ),
    _E + "LAST_LAYER_ATTN_ONLY": _graph(
        "0", "1", "config.py",
        evidence="model.py ErgoModel.__init__ sets layers[-1].attn_only: the traced last layer has no MLP.",
    ),
    _E + "DIAG_SKIP_KV_WRITE": _graph(
        "0", "1", "attention.py", FP8_WRITE,
        evidence="attention.py ErgoAttention branches on _DIAG_SKIP_KV_WRITE inside the attention forward, so the K and V "
        "write ops of every global layer are absent from the traced graph; a restored package of the "
        "normal graph would give a timing that skips nothing.",
    ),
    # --- Ergo diagnostics and host-only ---
    _E + "DIAG_ALLOW_WRONG_OUTPUT": Switch(
        "0", "diag", FP8_WRITE, read_in="attention.py",
        evidence="Only the permission DIAG_SKIP_KV_WRITE needs (attention.py _diag_skip_kv_write): alone it "
        "changes nothing; with it the graph change is keyed through DIAG_SKIP_KV_WRITE.",
    ),
    _E + "SHARD_CACHE": Switch(
        "unset", "host", SETTINGS, read_in="model.py",
        evidence="A directory for the converted weights; the cache tag already carries the layer count, "
        "the layout version, the expert FP8 format and the embedding dtype (model.py).",
    ),
    _E + "EXPERT_PERM_PATH": Switch(
        "unset", "host", SETTINGS, read_in="expert_placement.py",
        evidence="Load-time per-layer bijection on expert ownership (permutes router columns and EP expert "
        "slices); graph shapes, dtypes and ops are unchanged, and the shard-cache tag hashes the file.",
    ),
    # --- other VLLM_NEURON_* names that the Ergo source reads or names ---
    _P + "DECODE_OPT_LEVEL": _graph(
        "unset", "3", "decode_opt.py",
        evidence="decode_opt.compiler_args_for() gives the decode graphs another neuronx-cc -O level: "
        "another compiled artifact of the same trace.",
    ),
    _P + "CPU_COMPILE": Switch(
        "0", "host", SETTINGS, read_in="vllm_neuron/envs.py",
        evidence="model.py reads it only to load the KV cache scales on the meta device while compiling "
        "without a device; the graphs are the same.",
    ),
    _P + "PREFILL_PACK": _graph("unset", "2", "vllm_neuron/utils/prefill_pack.py"),
    _P + "DSPARK_ROWS": _graph("unset", "32,64", "vllm_neuron/envs.py"),
    _P + "FP8_KV_CARRIER": _graph(
        "uint8", "bf16", "vllm_neuron/vllm/worker/neuron_model_runner.py",
        evidence="neuron_model_runner._fp8_kv_carrier() chooses the dtype and the bitcast of the FP8 layers' "
        "KV graph inputs (uint8, bf16, separate, separate_fp8); attention.py ErgoAttention branches on the bound dtype.",
    ),
    # --- read outside src, listed in the compile-cache key function ---
    _P + "CP_SEG_MAX": _graph("0", "1024", "vllm_neuron/functional/attention/attention_segmented_cte.py"),
    _P + "DSPARK_STACK": _graph("0", "1", "vllm_neuron/utils/dspark_stack.py"),
    _P + "DSPARK_K_TABLE": _graph("unset", "default", "vllm_neuron/envs.py"),
    _P + "DSPARK_WINDOW": _graph("unset", "4096", "vllm_neuron/envs.py"),
    _P + "DSPARK_RING_KERNEL": _graph("0", "1", "vllm_neuron/envs.py"),
    _P + "DSPARK_GROUP_RING": _graph("0", "1", "vllm_neuron/envs.py"),
    _P + "DSPARK_GROUP_RING_EARLY_SKIP": Switch(
        "0", "host", SETTINGS, read_in="vllm_neuron/envs.py",
        evidence="Host-side single-DP guard permitting early partial-prefill DSpark skip without dummy draft dispatch.",
    ),
    _P + "DSPARK_RING_LNC2": _graph("0", "1", "vllm_neuron/functional/attention/ring_attention.py"),
    _P + "DSPARK_RING_EXTRA_SLOTS": _graph("0", "8", "vllm_neuron/envs.py"),
    _P + "DSPARK_RING_PREFIX_CACHE": Switch(
        "0", "host", SETTINGS, read_in="vllm_neuron/vllm/spec_decode/dspark.py",
        evidence="Host-side HBM LRU slot affinity and Host-RAM ring snapshot/restore; graph shapes unchanged when EXTRA_SLOTS=0.",
    ),
    _P + "DSPARK_RING_HOST_SLOTS": Switch(
        "0", "host", SETTINGS, read_in="vllm_neuron/vllm/spec_decode/dspark.py",
        evidence="Host CPU RAM snapshot pool size for warm DSpark ring restore; no device graph change.",
    ),
    _P + "DSPARK_ROWS_SHARE_PAD": _graph("0", "1", "vllm_neuron/vllm/spec_decode/dspark_rows.py"),
    _P + "DSPARK_ROWS_SKIP_NO_SPEC": _graph("0", "1", "vllm_neuron/envs.py"),
    _P + "DSPARK_ROWS_MIN_PER_REQ": _graph("0", "3", "vllm_neuron/vllm/spec_decode/dspark_rows.py"),
    _P + "DSPARK_ROWS_PLANNER_V2": Switch(
        "0", "host", SETTINGS, read_in="vllm_neuron/vllm/spec_decode/dspark_rows.py",
        evidence="Host-side context-bucketed EMA, zero-waste slack fill, and unblocked rows=128 evaluation.",
    ),
    _P + "DSPARK_CONFIDENCE_ADAPTIVE": _graph("0", "1", "vllm_neuron/model/qwen3/dspark_model.py"),
    _P + "DSPARK_CONF_MIN_PROB": Switch(
        "0.15", "host", SETTINGS, read_in="vllm_neuron/vllm/spec_decode/dspark_rows.py",
        evidence="Host-side scheduler survival-probability pruning threshold for confidence-adaptive verification.",
    ),
    _P + "INTERLEAVE_ITL_GUARD": Switch(
        "0", "host", SETTINGS, read_in="vllm_neuron/vllm/core/scheduler.py",
        evidence="Host-side opportunity-yielding, per-request projected-ITL interleave gate; no device graph change.",
    ),
    _P + "INTERLEAVE_ITL_GUARD_OSL": Switch(
        "200", "host", SETTINGS, read_in="vllm_neuron/vllm/core/scheduler.py",
        evidence="Host-side reference output-length horizon for projected-ITL interleave gating.",
    ),
    _P + "INTERLEAVE_MAX_DECODE_STEPS": Switch(
        "24", "host", SETTINGS, read_in="vllm_neuron/vllm/core/scheduler.py",
        evidence="Host-side cap on consecutive decode steps before forcing a prefill turn under ITL-guard.",
    ),
    _P + "INTERLEAVE_SUBCHUNK_TOKENS": Switch(
        "0", "host", SETTINGS, read_in="vllm_neuron/vllm/core/scheduler.py",
        evidence="Host-side risk-gated prefill chunk cap (selects an already-compiled smaller bucket); no graph change.",
    ),
    _P + "INTERLEAVE_MIN_DECODE_CONCURRENCY": Switch(
        "1", "host", SETTINGS, read_in="vllm_neuron/vllm/core/scheduler.py",
        evidence="Host-side minimum running decode count before ITL-guard interleave activates.",
    ),
    _P + "INTERLEAVE_ELASTIC_TIERS": Switch(
        "0", "host", SETTINGS, read_in="vllm_neuron/vllm/core/scheduler.py",
        evidence="Host-side 3-tier elastic ITL-guarded prefill chunking over compiled buckets; no graph change.",
    ),
    _P + "DECODE_ADMISSION_ITL_MARGIN_MS": Switch(
        "0", "host", SETTINGS, read_in="vllm_neuron/vllm/core/scheduler.py",
        evidence="Host-side closed-loop B-Cap decode admission governor ITL margin (ms); no graph change.",
    ),
    _P + "DECODE_ADMISSION_ITL_MIN_SEQS": Switch(
        "8", "host", SETTINGS, read_in="vllm_neuron/vllm/core/scheduler.py",
        evidence="Host-side minimum running decode count before B-Cap admission governor can hold new waiters.",
    ),
    _P + "PREFILL_PASS_DEBT_RATIO": Switch(
        "1.0", "host", SETTINGS, read_in="vllm_neuron/vllm/core/scheduler.py",
        evidence="Host-side debt increment per passing prefill chunk (1.0 = 1:1, 0.5 = 2:1); no graph change.",
    ),
    _P + "PREFILL_PASS_MAX_WAIT_S": Switch(
        "0", "host", SETTINGS, read_in="vllm_neuron/vllm/core/scheduler.py",
        evidence="Host-side starvation bound (seconds) after which a long prefill stops being passed; no graph change.",
    ),
}


def graph_names() -> list[str]:
    """Names of the switches that change a graph, in table order."""
    return [name for name, row in SWITCHES.items() if row.kind == "graph"]
