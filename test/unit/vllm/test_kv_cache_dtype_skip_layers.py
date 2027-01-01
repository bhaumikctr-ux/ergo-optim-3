# SPDX-License-Identifier: Apache-2.0
"""--kv-cache-dtype-skip-layers: FP8 KV on the global layers, BF16 KV on the sliding-window layers.

The runner gives a skipped (BF16) layer a smaller block, so every layer keeps one page size:
on Ergo per rank, global FP8 32 x 256 B and sliding BF16 16 x 512 B are both 8,192 B.

    VLLM_NEURON_CPU_MODE=1 pytest test/unit/vllm/test_kv_cache_dtype_skip_layers.py
"""

import inspect
from types import SimpleNamespace

import pytest
import torch
from vllm.v1 import kv_cache_interface as kci

from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.utils.dtype_utils import kv_cache_dtype_for_layer
from vllm_neuron.vllm import platform as neuron_platform
from vllm_neuron.vllm.platform import NeuronPlatform
from vllm_neuron.vllm.worker import neuron_model_runner as nmr
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
LAYERS, WINDOW, D = 64, 512, 128
BLOCK, DCP, PAGE = 32, 8, 8192
SKIP_SLIDING = ["sliding_window"]


def cache_config(dtype="fp8_e4m3", skip=(), block_size=BLOCK):
    return SimpleNamespace(
        cache_dtype=dtype, kv_cache_dtype_skip_layers=list(skip), block_size=block_size
    )


# -- the dtype rule ------------------------------------------------------------


@pytest.mark.parametrize(
    "skip, index, window, want",
    [
        (SKIP_SLIDING, 0, WINDOW, "auto"),  # sliding_window token, sliding layer
        (SKIP_SLIDING, 3, None, "fp8_e4m3"),  # a global layer stays FP8
        (["3"], 3, None, "auto"),  # layer index
        (["3"], 4, WINDOW, "fp8_e4m3"),
        (["13"], 3, None, "fp8_e4m3"),  # whole indices, not substrings
        ([], 0, WINDOW, "fp8_e4m3"),  # empty list: every layer quantized
        ([], 3, None, "fp8_e4m3"),
    ],
)
def test_dtype_rule_matches_vllm_attention(skip, index, window, want):
    # vLLM's Attention layer: "auto" if ("sliding_window" in skip and the layer has a window)
    # or str(layer index) in skip, else the cache dtype.
    assert kv_cache_dtype_for_layer(cache_config("fp8_e4m3", skip), index, window) == want


def test_dtype_rule_without_the_field():
    assert kv_cache_dtype_for_layer(SimpleNamespace(cache_dtype="fp8"), 0, WINDOW) == "fp8"


@pytest.mark.parametrize("dtype", ["auto", "bfloat16", "float16", "float32"])
@pytest.mark.parametrize("index, window", [(0, WINDOW), (3, None)])
def test_dtype_rule_ignores_the_list_without_an_fp8_cache(dtype, index, window):
    # The platform logs that the flag has no effect here, so no layer may change.
    config = cache_config(dtype, SKIP_SLIDING + [str(index)])
    assert kv_cache_dtype_for_layer(config, index, window) == dtype


# -- runner specs ---------------------------------------------------------------


def ergo_layers(window=WINDOW, sliding_head_size=D):
    """Ergo per rank: 64 layers, every 4th global, window 512, 1 KV head of 128."""
    return [
        LayerSpec(
            name=f"layers.{i}.self_attn",
            num_kv_heads=1,
            head_size=D if i % 4 == 3 else sliding_head_size,
            dtype=BF16,
            sliding_window_size=None if i % 4 == 3 else window,
        )
        for i in range(LAYERS)
    ]


def make_runner(
    dtype="fp8_e4m3",
    skip=(),
    block_size=BLOCK,
    layers=None,
    segment_buckets=(2048,),
    **model_attrs,
):
    runner = NeuronModelRunner.__new__(NeuronModelRunner)
    runner.vllm_config = SimpleNamespace(
        cache_config=cache_config(dtype, skip, block_size),
        model_config=SimpleNamespace(dtype=BF16),
        parallel_config=SimpleNamespace(decode_context_parallel_size=DCP),
    )
    kv_spec = KVSpec(layers=layers if layers is not None else ergo_layers())
    model_attrs.setdefault("supports_kv_cache_dtype_skip_layers", True)
    runner.model = SimpleNamespace(get_kv_spec=lambda: kv_spec, **model_attrs)
    runner.speculative_config = None
    runner.cp_world_size = DCP
    runner.neuron_config = SimpleNamespace(
        kv_segment_size_buckets=list(segment_buckets), fp8_packed_kv=True
    )
    return runner


def split(specs):
    glob = [s for n, s in specs.items() if int(n.split(".")[1]) % 4 == 3]
    sliding = [s for n, s in specs.items() if int(n.split(".")[1]) % 4 != 3]
    assert len(glob) == 16 and len(sliding) == 48
    return glob, sliding


@pytest.mark.parametrize("dtype, want", [("fp8_e4m3", FP8), ("auto", BF16)])
def test_without_skip_every_layer_has_one_dtype_and_the_cache_block(dtype, want):
    glob, sliding = split(make_runner(dtype).get_kv_cache_spec())
    assert all(type(s) is kci.FullAttentionSpec for s in glob)
    assert all(type(s) is kci.SlidingWindowSpec for s in sliding)
    assert {(s.dtype, s.block_size) for s in glob + sliding} == {(want, BLOCK)}


def test_skip_sliding_window_gives_bf16_sliding_layers_block_16(monkeypatch):
    logged = []
    monkeypatch.setattr(nmr.logger, "info", lambda msg, *args: logged.append(msg % args))
    glob, sliding = split(make_runner("fp8_e4m3", SKIP_SLIDING).get_kv_cache_spec())
    for s in glob:
        assert type(s) is kci.FullAttentionSpec
        assert (s.dtype, s.block_size, s.page_size_bytes) == (FP8, BLOCK, PAGE)
        assert s.dcp_sharded
    for s in sliding:
        assert type(s) is kci.SlidingWindowSpec
        assert (s.dtype, s.block_size, s.page_size_bytes) == (BF16, 16, PAGE)
        assert not s.dcp_sharded and s.sliding_window == WINDOW
    assert logged == [
        "KV: 48 layers bfloat16 b16, 16 layers float8_e4m3fn b32, page 8192 B"
    ]


def test_skip_with_bf16_cache_changes_nothing():
    glob, sliding = split(make_runner("auto", SKIP_SLIDING).get_kv_cache_spec())
    assert {(s.dtype, s.block_size) for s in glob + sliding} == {(BF16, BLOCK)}


def test_skipping_a_global_layer_index_is_refused():
    with pytest.raises(ValueError, match="full-attention layer layers.3.self_attn"):
        make_runner("fp8_e4m3", ["3"]).get_kv_cache_spec()


def test_page_ratio_that_is_not_whole_is_refused():
    # Sliding BF16 head 96: 384 B per token against the FP8 page of 32 x 256 B.
    runner = make_runner("fp8_e4m3", SKIP_SLIDING, layers=ergo_layers(sliding_head_size=96))
    with pytest.raises(ValueError, match="not a whole number"):
        runner.get_kv_cache_spec()


def test_segment_bucket_not_divisible_by_the_derived_block_is_refused():
    runner = make_runner("fp8_e4m3", SKIP_SLIDING, segment_buckets=(1032, 2048))
    with pytest.raises(ValueError, match="kv_segment_size bucket"):
        runner.get_kv_cache_spec()


def test_window_not_divisible_by_the_derived_block_is_refused():
    runner = make_runner("fp8_e4m3", SKIP_SLIDING, layers=ergo_layers(window=520))
    with pytest.raises(ValueError, match="sliding window 520"):
        runner.get_kv_cache_spec()


def test_derived_block_below_16_is_refused():
    with pytest.raises(ValueError, match="below 16"):
        make_runner("fp8_e4m3", SKIP_SLIDING, block_size=16).get_kv_cache_spec()


def test_derived_block_that_does_not_divide_p_max_is_refused():
    # --block-size 48: the FP8 page is 48 x 256 B, so the BF16 block is 12,288 / 512 = 24.
    with pytest.raises(ValueError, match="P_MAX"):
        make_runner("fp8_e4m3", SKIP_SLIDING, block_size=48).get_kv_cache_spec()


def test_derived_block_that_does_not_divide_the_cache_block_is_refused():
    # --block-size 48, sliding head 96: 12,288 / 384 = 32, which passes the whole-number,
    # >= 16, P_MAX, window 512 and bucket 2048 checks but does not divide 48.
    runner = make_runner(
        "fp8_e4m3",
        SKIP_SLIDING,
        block_size=48,
        layers=ergo_layers(sliding_head_size=96),
    )
    with pytest.raises(ValueError, match="does not divide --block-size 48"):
        runner.get_kv_cache_spec()


def test_model_without_the_opt_in_is_refused():
    runner = make_runner(
        "fp8_e4m3", SKIP_SLIDING, supports_kv_cache_dtype_skip_layers=False
    )
    with pytest.raises(ValueError, match="supports_kv_cache_dtype_skip_layers"):
        runner.get_kv_cache_spec()


def test_stacked_kv_cache_is_refused():
    # The stacked cache builds every buffer from group 0's dtype and block size.
    runner = make_runner("fp8_e4m3", SKIP_SLIDING, use_stacked_kv_cache=True)
    with pytest.raises(ValueError, match="stacked KV cache"):
        runner.get_kv_cache_spec()


@pytest.mark.parametrize("dtype", ["auto", "float32"])
def test_skip_without_fp8_cache_keeps_the_specs_of_heterogeneous_layers(dtype):
    # Global head 128, sliding head 256 (different bytes per token). Without an FP8 cache
    # the flag must leave the specs exactly as without it, and refuse nothing, even for a
    # model that has not opted in.
    layers = ergo_layers(sliding_head_size=256)
    without = make_runner(dtype, layers=layers).get_kv_cache_spec()
    with_flag = make_runner(
        dtype,
        SKIP_SLIDING + ["3"],
        layers=layers,
        supports_kv_cache_dtype_skip_layers=False,
    ).get_kv_cache_spec()
    assert with_flag == without
    assert {s.block_size for s in with_flag.values()} == {BLOCK}


# -- allocation -------------------------------------------------------------------

G_NAME, S_NAME = "layers.3.self_attn", "layers.0.self_attn"
NUM_BLOCKS = 6


def global_spec(**kwargs):
    return kci.FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=D, dtype=FP8, **kwargs
    )


def sliding_spec(block_size=16, dtype=BF16):
    return kci.SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=D,
        dtype=dtype,
        sliding_window=WINDOW,
        dcp_sharded=False,
    )


def kv_cache_config(g_spec, s_spec):
    """One layer of each group on one layer-outermost buffer, as vLLM 0.32 lays out equal pages."""
    page = g_spec.page_size_bytes
    tensors = [
        kci.KVCacheTensor(
            size=NUM_BLOCKS * page,
            layers=[name],
            layer_stride=NUM_BLOCKS * page,
            block_stride=page,
        )
        for name in (G_NAME, S_NAME)
    ]
    return kci.KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=tensors,
        kv_cache_groups=[
            kci.KVCacheGroupSpec([G_NAME], g_spec),
            kci.KVCacheGroupSpec([S_NAME], s_spec),
        ],
    )


def init_runner(monkeypatch):
    runner = make_runner("fp8_e4m3", SKIP_SLIDING)
    runner.max_num_reqs = 1
    runner.max_model_len = 4096
    runner.max_num_batched_tokens = 2048
    runner.device = torch.device("cpu")
    runner.vocab_size = 8
    runner.is_pooling_model = False
    runner._block_table_groups = {}
    runner._swa_groups = {}
    runner._kv_cache_full_tensors = {}
    runner.bound = {}
    runner.model = SimpleNamespace(bind_kv_cache=runner.bound.update)
    # The block tables are not under test.
    monkeypatch.setattr(nmr, "make_input_batch", lambda *args, **kwargs: None)
    return runner


def test_mixed_dtype_views_of_one_buffer(monkeypatch):
    runner = init_runner(monkeypatch)
    caches = runner.initialize_kv_cache(kv_cache_config(global_spec(), sliding_spec()))
    assert runner.bound is not None and set(runner.bound) == {G_NAME, S_NAME}
    gk, gv = caches[G_NAME]
    sk, sv = caches[S_NAME]
    nb = NUM_BLOCKS
    # The FP8 global layer is bound as uint8 (1 byte, like FP8) over a second storage
    # object of the same bytes: AOTAutograd refuses mutated inputs that share a storage
    # object and bytes across dtypes, so each storage object has one dtype. The model
    # bitcasts uint8 -> FP8 (same width) in the graph (runner.model._kv_cache_views).
    assert (gk.shape, gk.dtype) == ((nb, 1, 16, D, 2), torch.uint8)  # packed K
    assert (gv.shape, gv.dtype) == ((nb, 1, BLOCK, D), torch.uint8)
    assert (sk.shape, sk.dtype) == ((nb, 1, 16, D), BF16)
    assert (sv.shape, sv.dtype) == ((nb, 1, 16, D), BF16)
    assert gk.untyped_storage().data_ptr() == sk.untyped_storage().data_ptr()
    assert gk.untyped_storage()._cdata != sk.untyped_storage()._cdata
    assert gk.untyped_storage()._cdata == gv.untyped_storage()._cdata
    assert runner.model._kv_cache_views == {G_NAME: (FP8, True)}
    assert S_NAME not in runner.model._kv_cache_views

    # Block 2 of the global group. vLLM gives a block id to one group at a time, so the
    # other group's block 2 shares these bytes; every other block must stay untouched.
    gk[2].fill_(0x38)  # 1.0 in e4m3fn
    gv[2].fill_(0x38)
    for j in range(nb):
        if j != 2:
            assert not sk[j].any() and not sv[j].any()
    assert sk[2].any() and sv[2].any()
    # ... and a BF16 write to the sliding layer is seen by the FP8 layer's bytes.
    sk[3].fill_(1.0)
    assert gk[3].any()


def test_bf16_carrier_is_kept_behind_an_env_var(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_FP8_KV_CARRIER", "bf16")
    runner = init_runner(monkeypatch)
    caches = runner.initialize_kv_cache(kv_cache_config(global_spec(), sliding_spec()))
    gk, gv = caches[G_NAME]
    sk, _ = caches[S_NAME]
    assert (gk.shape, gk.dtype) == ((NUM_BLOCKS, 1, 16, D), BF16)
    assert gk.untyped_storage()._cdata == sk.untyped_storage()._cdata
    assert runner.model._kv_cache_views == {G_NAME: (FP8, True)}


def test_unknown_carrier_is_refused(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_FP8_KV_CARRIER", "int4")
    runner = init_runner(monkeypatch)
    with pytest.raises(ValueError, match="VLLM_NEURON_FP8_KV_CARRIER"):
        runner.initialize_kv_cache(kv_cache_config(global_spec(), sliding_spec()))


def test_uint8_carrier_refuses_a_backend_that_cannot_alias_the_storage(monkeypatch):
    runner = init_runner(monkeypatch)
    # DLPack handing back the same storage object: the AOT error would come back.
    monkeypatch.setattr(torch, "from_dlpack", lambda raw: raw)
    with pytest.raises(RuntimeError, match="own storage object"):
        runner.initialize_kv_cache(kv_cache_config(global_spec(), sliding_spec()))

    def no_dlpack(raw):
        raise BufferError("no dlpack for this device")

    monkeypatch.setattr(torch, "from_dlpack", no_dlpack)
    with pytest.raises(RuntimeError, match="DLPack export failed"):
        runner.initialize_kv_cache(kv_cache_config(global_spec(), sliding_spec()))


def test_aot_accepts_the_runner_layout(monkeypatch):
    """The inputs the runner binds are legal under aot_eager (the FP8 and BF16 views on one
    storage object are not: the device error, test_kv_carrier.py). Only the FP8 pair is
    mutated here: aot_eager writes whole tensors back, which cannot model two mutated
    inputs over the same bytes (the next test shows it loses one of the two writes; the
    Neuron post-AOT pass has to scatter in place for the uint8 carrier to be safe, which
    only the device probe case q5_alias_pair_u8_bf16 can show; test_kv_carrier_u8.py
    emulates the in-place scatter)."""
    runner = init_runner(monkeypatch)
    caches = runner.initialize_kv_cache(kv_cache_config(global_spec(), sliding_spec()))
    gk, gv = caches[G_NAME]
    sk, sv = caches[S_NAME]
    idx = torch.tensor([1, 4])

    def step(gk, gv, sk, sv, idx):
        gk.index_put_((idx,), torch.full((2, 1, 16, D, 2), 7, dtype=torch.uint8))
        gv.index_put_((idx,), torch.full((2, 1, BLOCK, D), 9, dtype=torch.uint8))
        return sk.float().sum() + sv.float().sum()

    torch._dynamo.reset()
    torch.compile(step, backend="aot_eager", fullgraph=True)(gk, gv, sk, sv, idx)
    assert gk[1].eq(7).all() and gv[4].eq(9).all()
    assert sk[1].any() and sv[4].any()  # the same bytes seen through the BF16 inputs


def _mutate_both(gk, gv, sk, sv):
    """One compiled step that writes block 1 through the FP8 layer's uint8 inputs and
    block 4 through the BF16 sliding layer's inputs; returns (fp8 kept, bf16 kept)."""
    ia, ib = torch.tensor([1]), torch.tensor([4])

    def step(gk, gv, sk, sv, ia, ib):
        gk.index_put_((ia,), torch.full((1, 1, 16, D, 2), 7, dtype=torch.uint8))
        gv.index_put_((ia,), torch.full((1, 1, BLOCK, D), 9, dtype=torch.uint8))
        sk.index_put_((ib,), torch.full((1, 1, 16, D), 1.0, dtype=BF16))
        sv.index_put_((ib,), torch.full((1, 1, 16, D), 1.0, dtype=BF16))
        return ia.sum()

    torch._dynamo.reset()
    torch.compile(step, backend="aot_eager", fullgraph=True)(gk, gv, sk, sv, ia, ib)
    return bool(gk[1].eq(7).all() and gv[1].eq(9).all()), bool(sk[4].eq(1).all() and sv[4].eq(1).all())


def test_whole_tensor_write_back_loses_a_write_when_two_inputs_overlap(monkeypatch):
    """Characterisation of the uint8 carrier's one open risk. The FP8 layer's uint8 inputs
    and the BF16 layer's inputs are separate storage objects over the same bytes, so
    AOTAutograd cannot merge them into one synthetic base (same-dtype views of one base
    it does merge). aot_eager writes each mutated input back as a whole tensor and the
    input written last restores the stale bytes of the other. Whether the Neuron backend
    scatters in place instead is not decidable on CPU: the device probe case
    q5_alias_pair_u8_bf16 decides it, and VLLM_NEURON_FP8_KV_CARRIER=separate removes the
    overlap if it fails."""
    runner = init_runner(monkeypatch)
    caches = runner.initialize_kv_cache(kv_cache_config(global_spec(), sliding_spec()))
    fp8_kept, bf16_kept = _mutate_both(*caches[G_NAME], *caches[S_NAME])
    assert not (fp8_kept and bf16_kept)


def test_same_dtype_views_of_one_base_keep_both_writes():
    """The baseline layout (pooled layers of one dtype, one base) keeps both writes under
    the same whole-tensor write-back, because AOTAutograd merges them into one base."""
    raw = torch.zeros(8 * 128 * 2, dtype=torch.int8)
    base = raw.view(BF16).view(1, 8, 128)
    a, b = base[0], base[0][:, :]

    def step(a, b):
        a.index_put_((torch.tensor([1]),), torch.full((1, 128), 7, dtype=BF16))
        b.index_put_((torch.tensor([5]),), torch.full((1, 128), 1.0, dtype=BF16))
        return a.sum()

    torch._dynamo.reset()
    torch.compile(step, backend="aot_eager")(a, b)
    assert a[1].eq(7).all() and b[5].eq(1).all()


def test_separate_carrier_has_no_overlap_and_keeps_both_writes(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_FP8_KV_CARRIER", "separate")
    runner = init_runner(monkeypatch)
    caches = runner.initialize_kv_cache(kv_cache_config(global_spec(), sliding_spec()))
    gk, gv = caches[G_NAME]
    sk, sv = caches[S_NAME]
    assert (gk.shape, gk.dtype) == ((NUM_BLOCKS, 1, 16, D, 2), torch.uint8)
    assert (gv.shape, gv.dtype) == ((NUM_BLOCKS, 1, BLOCK, D), torch.uint8)
    assert gk.untyped_storage().data_ptr() != sk.untyped_storage().data_ptr()
    assert gk.untyped_storage()._cdata == gv.untyped_storage()._cdata
    assert runner.model._kv_cache_views == {G_NAME: (FP8, True)}
    assert _mutate_both(gk, gv, sk, sv) == (True, True)
    assert not sk[1].any() and not gk[4].any()  # the bytes are not shared


def test_fp8_buffer_without_a_bf16_neighbour_is_bound_directly(monkeypatch):
    """No other dtype uses the bytes, so there is no AOT conflict: no carrier, no alias."""
    runner = init_runner(monkeypatch)
    g_spec = global_spec()
    page = g_spec.page_size_bytes
    cfg = kci.KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[
            kci.KVCacheTensor(
                size=NUM_BLOCKS * page,
                layers=[G_NAME],
                layer_stride=NUM_BLOCKS * page,
                block_stride=page,
            )
        ],
        kv_cache_groups=[kci.KVCacheGroupSpec([G_NAME], g_spec)],
    )

    def no_alias(raw):
        raise AssertionError("an FP8-only buffer must not be aliased")

    monkeypatch.setattr(nmr, "_byte_alias_with_own_storage", no_alias)
    gk, gv = runner.initialize_kv_cache(cfg)[G_NAME]
    assert gk.dtype == FP8 and gv.dtype == FP8
    assert G_NAME not in getattr(runner.model, "_kv_cache_views", {})


def test_padded_page_is_refused(monkeypatch):
    runner = init_runner(monkeypatch)
    padded = global_spec(page_size_padded=2 * PAGE)
    with pytest.raises(ValueError, match="unpadded page size"):
        runner.initialize_kv_cache(kv_cache_config(padded, sliding_spec(BLOCK)))


def test_mixed_page_sizes_are_refused(monkeypatch):
    runner = init_runner(monkeypatch)
    # BF16 sliding at block 32: 16,384 B against the FP8 page of 8,192 B.
    with pytest.raises(ValueError, match="unpadded page size"):
        runner.initialize_kv_cache(kv_cache_config(global_spec(), sliding_spec(BLOCK)))


# -- platform -----------------------------------------------------------------------

validate_platform = NeuronPlatform._validate_kv_cache_dtype_skip_layers


def platform_config(
    dtype="fp8_e4m3",
    skip=SKIP_SLIDING,
    dcp=DCP,
    backend="mp",
    interleave=1,
    use_v2=False,
    speculative=None,
):
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=dtype, kv_cache_dtype_skip_layers=list(skip)),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp,
            distributed_executor_backend=backend,
            cp_kv_cache_interleave_size=interleave,
        ),
        use_v2_model_runner=use_v2,
        speculative_config=speculative,
    )


def test_platform_refuses_uni_executor_with_dcp():
    with pytest.raises(ValueError, match="'mp' executor"):
        validate_platform(platform_config(backend="uni"))


@pytest.mark.parametrize("backend, dcp", [("mp", DCP), ("uni", 1)])
def test_platform_accepts_mp_or_no_dcp(backend, dcp):
    validate_platform(platform_config(backend=backend, dcp=dcp))


@pytest.mark.parametrize("interleave", [BLOCK, 16])
def test_platform_refuses_explicit_dcp_interleave(interleave):
    # Under mp the engine keeps an explicit interleave; its block size becomes 16.
    with pytest.raises(ValueError, match="omit --cp-kv-cache-interleave-size"):
        validate_platform(platform_config(interleave=interleave))


def test_platform_accepts_explicit_interleave_without_dcp():
    validate_platform(platform_config(dcp=1, interleave=BLOCK))


def test_platform_refuses_model_runner_v2():
    with pytest.raises(ValueError, match="only on Neuron Model Runner V1"):
        validate_platform(platform_config(use_v2=True))


def test_platform_refuses_speculative_decoding():
    with pytest.raises(ValueError, match="speculative decoding"):
        validate_platform(platform_config(speculative=SimpleNamespace(method="eagle")))


@pytest.mark.parametrize("skip", [["full_attention"], ["sliding_window", "-1"]])
def test_platform_refuses_unknown_skip_entries(skip):
    with pytest.raises(ValueError, match="sliding_window"):
        validate_platform(platform_config(skip=skip))


@pytest.mark.parametrize(
    "skip", [SKIP_SLIDING, ["full_attention"], ["sliding_window", "-1"]]
)
def test_platform_logs_and_keeps_config_with_bf16_cache(monkeypatch, skip):
    logged = []
    monkeypatch.setattr(
        neuron_platform.logger, "info", lambda msg, *args: logged.append(msg % args)
    )
    # No FP8: nothing is refused (not uni, V2, speculative decoding or unknown entries).
    config = platform_config(
        dtype="auto",
        skip=skip,
        backend="uni",
        interleave=BLOCK,
        use_v2=True,
        speculative=SimpleNamespace(method="eagle"),
    )
    validate_platform(config)
    assert len(logged) == 1 and "no effect" in logged[0]
    assert config.cache_config.kv_cache_dtype_skip_layers == list(skip)
    assert config.cache_config.cache_dtype == "auto"


def test_check_and_update_config_runs_the_validator_after_the_runner_decision():
    # check_and_update_config needs a full VllmConfig, so check the call in its source:
    # after the cached runner decision (read by the V2 refusal) and next to the DCP checks.
    source = inspect.getsource(NeuronPlatform.check_and_update_config)
    call = "cls._validate_kv_cache_dtype_skip_layers(vllm_config)"
    assert source.count(call) == 1
    decision = source.index("cache_neuron_model_runner_decision(vllm_config)")
    dcp = source.index("cls._validate_dcp_config(vllm_config)")
    assert decision < dcp < source.index(call)


def test_separate_fp8_binds_its_own_fp8_buffer_without_a_carrier(monkeypatch):
    """separate_fp8: the separate carrier's own bytes, viewed as FP8 at bind time and bound as a
    plain FP8 cache. Graph inputs are FP8 (writes are FP8 scatters, reads need no bitcast), no
    carrier entry, and the BF16 layers' bytes are not shared."""
    monkeypatch.setenv("VLLM_NEURON_FP8_KV_CARRIER", "separate_fp8")
    runner = init_runner(monkeypatch)
    caches = runner.initialize_kv_cache(kv_cache_config(global_spec(), sliding_spec()))
    gk, gv = caches[G_NAME]
    sk, sv = caches[S_NAME]
    assert (gk.shape, gk.dtype) == ((NUM_BLOCKS, 1, 16, D, 2), FP8)
    assert (gv.shape, gv.dtype) == ((NUM_BLOCKS, 1, BLOCK, D), FP8)
    assert gk.untyped_storage().data_ptr() != sk.untyped_storage().data_ptr()
    assert gk.untyped_storage()._cdata == gv.untyped_storage()._cdata
    assert not getattr(runner.model, "_kv_cache_views", {})
    assert not gk.view(torch.uint8).any() and not gv.view(torch.uint8).any()

    ia, ib = torch.tensor([1]), torch.tensor([4])

    def step(gk, gv, sk, sv, ia, ib):
        gk.index_put_((ia,), torch.full((1, 1, 16, D, 2), 1.0).to(FP8))
        gv.index_put_((ia,), torch.full((1, 1, BLOCK, D), 2.0).to(FP8))
        sk.index_put_((ib,), torch.full((1, 1, 16, D), 1.0, dtype=BF16))
        sv.index_put_((ib,), torch.full((1, 1, 16, D), 1.0, dtype=BF16))
        return ia.sum()

    torch._dynamo.reset()
    torch.compile(step, backend="aot_eager", fullgraph=True)(gk, gv, sk, sv, ia, ib)
    assert gk[1].float().eq(1).all() and gv[1].float().eq(2).all()
    assert sk[4].eq(1).all() and sv[4].eq(1).all()
    assert not sk[1].any() and not gk[4].view(torch.uint8).any()  # the bytes are not shared
