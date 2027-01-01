# Contrib Model: Amazon Ergo (`ErgoForCausalLM`)

[Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) is a 1.1T-parameter mixture-of-experts decoder: 64 layers, hidden size
8192, 64 query heads and 8 KV heads (head_dim 128), a 262,144-token vocabulary and up to 1M positions. Three of every four
layers use a 512-token sliding window (48 sliding, 16 global). Layer 0 is a dense MLP; the other 63 have 256 routed experts
(top 8, sigmoid router, ungated ReLU² experts, each with its own RMSNorm) plus a shared expert. The routed experts are released
in MXFP4.

This folder serves Ergo with vLLM on one `trn2.48xlarge` (16 Trainium2 chips, 64 logical NeuronCores at LNC=2) through the
`vllm-neuron` plugin, with a 512K context.

> **Note:** Contrib models are community contributions and may have limited testing or performance optimization compared to the
> officially-supported models under `vllm_neuron/model/`. The compatibility matrix below records exactly what was tested.

## How it runs

| Part | On Trn2 |
|---|---|
| Routed experts | MXFP4 converted at load to FP8 (e5m2) with one power-of-two scale per output row: every MXFP4 value is kept (a block more than 28 binades below its row's largest is refused, none is zeroed; the released checkpoint's widest row spans 18). `VLLM_NEURON_ERGO_EXPERT_FP8=e4m3` selects the earlier e4m3 format, which sets 13,571 of 33.8 billion blocks in three experts to zero ([src/mxfp4.py](src/mxfp4.py)). With `VLLM_NEURON_ERGO_EXPERTS_MXFP4=1` (SemiAnalysis SA-2), kept in native 4-bit MXFP4 + per-32-block E8M0 scales in HBM with 0 zeroed blocks ([src/mx4.py](src/mx4.py)). Expert parallel: 4 experts per core. |
| Prefill MoE | NKI block-sparse kernel: each expert runs only on the tokens routed to it ([src/kernels/moe_cte.py](src/kernels/moe_cte.py), or [src/kernels/moe_cte_mx.py](src/kernels/moe_cte_mx.py) with `VLLM_NEURON_ERGO_EXPERTS_MXFP4=1`) |
| Decode MoE | NKI kernel that loops over the busy experts only, so idle experts cost no HBM traffic ([src/kernels/moe_tkg.py](src/kernels/moe_tkg.py), or [src/kernels/moe_tkg_mx.py](src/kernels/moe_tkg_mx.py) with `VLLM_NEURON_ERGO_EXPERTS_MXFP4=1`); it takes up to 32 tokens, so speculative verify steps of 33 to 128 tokens run it on 32-token chunks |
| Attention | TP=64; the 16 global layers shard their KV over 8 ranks with decode context parallel (DCP=8); the sliding layers keep theirs replicated |
| KV cache | BF16 |
| Speculative decoding (optional) | DSpark drafter [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) in BF16; see [Speculative decoding with DSpark](#speculative-decoding-with-dspark-not-yet-run-on-trainium). CPU-tested only |

## Usage

Use a Neuron environment with vLLM 0.32.0 and `vllm-neuron` 0.32.0.1.3.0 (Neuron SDK 2.34; the Neuron DLAMI venv whose
name starts with `/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32`) and install this model. The install adds a `vllm.general_plugins`
entry point that registers Ergo in every vLLM process:

```bash
pip install -e contrib/models/ergo
```

**Tokenizer.** The checkpoint's `tokenizer_config.json` names an `ErgoTokenizer` class that transformers does not have. Make a
tokenizer folder that uses the same `tokenizer.json` with the generic fast tokenizer class:

```bash
CKPT=/path/to/Ergo TOK=/path/to/ergo-tok
mkdir -p $TOK
for f in tokenizer.json chat_template.jinja generation_config.json special_tokens_map.json; do
  [ -e $CKPT/$f ] && ln -sf $CKPT/$f $TOK/
done
python3 -c "import json,sys; c=json.load(open(sys.argv[1])); c['tokenizer_class']='PreTrainedTokenizerFast'; \
json.dump(c, open(sys.argv[2], 'w'), indent=2)" $CKPT/tokenizer_config.json $TOK/tokenizer_config.json
```

### Serve with the OpenAI-compatible server

```bash
export NEURON_SKIP_EFA_AFFINITY=1
export NEURON_LOGICAL_NC_CONFIG=2   # vllm-neuron 0.32 defaults to LNC 1; Ergo needs LNC 2
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
export VLLM_NEURON_ERGO_SHARD_CACHE=/path/to/ergo-shards   # optional: keeps the converted weights for the next start

vllm serve /path/to/Ergo --tokenizer /path/to/ergo-tok --served-model-name ergo \
    --tensor-parallel-size 64 --decode-context-parallel-size 8 \
    --max-model-len 524288 --max-num-batched-tokens 2048 --max-num-seqs 32 \
    --enable-chunked-prefill --enable-prefix-caching \
    --kv-cache-dtype auto --gpu-memory-utilization 0.86 \
    --additional-config '{"neuron_config": {
        "on_device_sampling_config": {},
        "num_batched_tokens_buckets": [2048], "kv_segment_size_buckets": [2048],
        "num_seqs_buckets": [1, 2, 4, 8, 16, 32],
        "decode_context_length_buckets": [65536, 262144],
        "kv_cache_overcommit": true}}' \
    --port 8000
```

- **`--tensor-parallel-size 64 --decode-context-parallel-size 8`**: the FP8 experts take most of the HBM; DCP shards the global
  layers' KV, which leaves room for a 512K context and about 3.2M KV tokens. Other splits are untested, and the factory warns.
- **Prefill** runs in 2,048-token chunks; **decode** batches are padded to 1, 2, 4, 8, 16 or 32 sequences (padding rows route to
  no expert, but a padded slot still costs step time, so a main agent with one to three subagents runs in
  the batch-2 or batch-4 graph instead of batch 8).
- **`kv_cache_overcommit`** lets more sequences run than worst-case KV sizing allows. Use it with the scheduler fix
  in [#9](https://github.com/Covex-Code/covex-neuron/pull/9): without it, a prompt that cannot get KV blocks stalls
  the server.
- **Start-up time** (2026-12-08): 47 min with an empty compile cache, 29 min with a warm one, both with the converted weights
  already cached (`VLLM_NEURON_ERGO_SHARD_CACHE`). Without that cache, a start also converts the experts from MXFP4.

Ergo reasons before it answers. Pass `"chat_template_kwargs": {"enable_thinking": false}` in a request to skip the reasoning.

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "ergo",
    "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
    "max_tokens": 32, "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": false}}'
```

### Speculative decoding with DSpark (not yet run on Trainium)

The code is in place and passes the CPU tests, but it has not been served on a `trn2.48xlarge` yet: there are no
accuracy or speed results for it. The full command (the one above, with the drafter and less device memory for the KV
cache):

```bash
pip install -e contrib/models/ergo
huggingface-cli download Amazon-FMR/Ergo-dspark --local-dir /path/to/Ergo-dspark

export NEURON_SKIP_EFA_AFFINITY=1 NEURON_LOGICAL_NC_CONFIG=2
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
export VLLM_NEURON_ERGO_SHARD_CACHE=/path/to/ergo-shards
# Window: unset serves the checkpoint's shipped 32768. For the earlier reduced window: export VLLM_NEURON_DSPARK_WINDOW=4096

vllm serve /path/to/Ergo --tokenizer /path/to/ergo-tok --served-model-name ergo \
    --tensor-parallel-size 64 --decode-context-parallel-size 8 \
    --max-model-len 524288 --max-num-batched-tokens 2048 --max-num-seqs 32 \
    --enable-chunked-prefill --enable-prefix-caching \
    --kv-cache-dtype auto --gpu-memory-utilization 0.80 \
    --speculative-config '{"method": "dspark", "model": "/path/to/Ergo-dspark"}' \
    --additional-config '{"neuron_config": {
        "on_device_sampling_config": {},
        "num_batched_tokens_buckets": [2048], "kv_segment_size_buckets": [2048],
        "num_seqs_buckets": [1, 2, 4, 8, 16, 32],
        "decode_context_length_buckets": [65536, 262144],
        "kv_cache_overcommit": true}}' \
    --port 8000
```

The start-up log shows `DSpark: K=<drafts> drafts per step, window <w>, <slots> ring slots` and the ring's size per core.

- The drafter is a 5-layer model that reads Ergo's hidden states entering layers 2, 17, 32, 47 and 62 and proposes a block of
  drafts in one pass; Ergo then checks all of them in one decode step. The drafter borrows Ergo's embedding and LM head.
- **Drafts per step:** the checkpoint's `block_size` (8), lowered so that `max-num-seqs × (drafts + 1) ≤ 256`, the most
  tokens the on-device rejection sampler takes in one step. With `--max-num-seqs 32` that is 7; at 28 or fewer it is 8.
  A smaller `num_speculative_tokens` in `--speculative-config` is also accepted.
- **Async scheduling is turned off** for DSpark with DCP (the server logs a warning).
- **Prompt chunks stay 2,048 tokens** with DSpark, as without it. vLLM keeps `K - 1` input slots free for drafting, which cuts
  a chunk to 2,042, and with DCP every chunk after the first must start on a multiple of 256 (DCP size x KV block size): the
  runner raised `DCP prefill requires cached_seq_len to be divisible by ... (8 * 32 = 256); got 2042` at the second chunk of
  a prompt over 2,042 tokens. A step that holds prompt chunks only keeps no slots free; decode steps still do.
- **Drafter attention window:** unset, the drafter serves the window the checkpoint ships (`sliding_window` 32768 in
  Amazon-FMR/Ergo-dspark), with BF16 draft KV; `VLLM_NEURON_DSPARK_WINDOW=4096` selects the earlier reduced window (for A/B;
  the start-up log then warns that the run is below the shipped window). The start-up log has one `DSPARK_WINDOW_RECORD` JSON
  line with the effective window, the shipped window, the draft KV dtype read off the allocated ring and the ring bytes: it is
  the 'effective draft window, draft KV dtype' evidence of the promotion gate.
  The drafter keeps its own KV in device memory (the ring), `window + 8` positions for each of `max-num-seqs + 1` slots,
  outside vLLM's KV cache. Per core at TP 64 (one KV head of 128 per rank, 5 layers, BF16) it is
  `2 x 5 x (max-num-seqs + 1) x (window + 8) x 128 x 2` bytes plus 4 bytes per position: about 347 MB at window 4096 with
  `--max-num-seqs 32`, about 2.77 GB at 32768. The ring and the drafter's fused context K/V weight (about 21 MB per core)
  are counted as drafter buffers, so vLLM sizes its KV cache without them; the server logs the ring's bytes per core.
- **Split ring:** at TP 64 each of the 8 KV heads is replicated on 8 ranks, and so is its whole ring.
  `VLLM_NEURON_DSPARK_GROUP_RING=1` gives slot `s` to replica `s % 8` only. That rank computes the attention of all 8 query
  heads of its KV head for the requests it holds (at most `ceil(max-num-seqs / 8)` rows a step), and the sum over the ranks
  that already follows the output projection gives the rows to everybody, so no collective is added. Ring per core at
  window 32768 and `--max-num-seqs 32`: about 420 MB instead of 2.77 GB, for 147 MB more drafter weights (the query and
  output projections of 7 more heads). Same attention on the same BF16 ring; the partial sums of the output projection are
  grouped differently, so drafts can differ in the last bit and the accepted tokens do not. Not run on a device yet.
- **Ring attention kernel:** `VLLM_NEURON_DSPARK_RING_KERNEL=1` replaces the drafter's torch read of the ring (it gathers
  each request's whole ring, upcasts it to FP32 and builds the full score matrix) with an NKI kernel
  (`vllm_neuron/functional/attention/ring_attention.py`) that reads the ring in place, 512 positions at a time, with an
  online FP32 softmax, and visits only the ring rows a request has filled. Same math on the same BF16 ring (the
  probabilities are rounded to BF16 for the `P V` matmul; scores, softmax statistics and the accumulator are FP32). It runs
  on one physical core per rank (grid 1). Off by default; CPU tests (NKI simulator, and compile plus BIRSim on CPU)
  cover it, it has not run on Trainium. It needs a ring of at least 512 rows, else the torch path runs.
- **Window 32768 at low concurrency:** the ring grows with `--max-num-seqs`, not with the requests in flight. A server for
  c1 / c4 runs can use the trained window with a small `--max-num-seqs` (4 slots + 1 at 32768: about 420 MB per core).
  At `--max-num-seqs 32` the 32768 ring is 2.58 GiB per core, 2.26 GiB more than at 4096, and it comes off the KV pool: check
  the budget with `--dspark-window 32768` in the HBM budget tool before choosing `--gpu-memory-utilization`.
- **Device memory:** on vLLM 0.32, Ergo without DSpark ran out of device memory at `--gpu-memory-utilization 0.86` during an
  AgentX c24 hour and held at 0.82; with the drafter, start from 0.80.
- **Prefix caching:** a prompt prefix served from the cache has no Ergo hidden states, so the drafter sees no context there.
  The output is still exactly greedy; only fewer drafts are accepted until new tokens fill the window.
- **Known cost at long context:** a verify step runs each request's `K + 1` tokens as one-token rows of the DCP decode
  kernel, so the 16 global layers read each request's KV `K + 1` times and the DCP mask is `K + 1` times larger than in a
  plain decode step. At long contexts this can cancel the gain from accepted drafts. The DCP decode kernel (nkilib
  `attention_block_tkg`, Neuron SDK 2.34) takes at most 64 such rows per call (one batch tile per core; its DCP
  softmax-statistics export does not cover batch tiling), so a verify step of 32 sequences x 8 tokens runs 4 calls
  per global layer. `VLLM_NEURON_ERGO_VERIFY_ATTN=block` (default `rows`, not yet run on a device) keeps the block as
  requests of `K + 1` tokens (at most 8, DCP 4 or more): each request's KV is read and merged once per call; the calls per
  layer stay the same, because the per-call batch limit counts query tokens. `VLLM_NEURON_SPEC_MAX_CONTEXT` turns
  speculation off for a batch once its longest sequence reaches that length (it then decodes one token per step, as near
  `--max-model-len`), to compare both on the same server.
- **What checks `block` today (CPU only, nothing on a device):** `test_dspark_verify_block.py` (block vs token-by-token
  decode and vs rows, two and four ranks), `test_dspark_verify_block_combine.py` (the merge across 4, 8 and 16 DCP ranks vs
  dense attention over the unsharded KV), `test_nki_sim_verify_block.py` (the real nkilib kernel with its CP all-to-all
  in the CPU simulator, DCP 4, 8 and 16), `test_nki_birsim_verify_block.py` (opt-in `ERGO_RUN_BIRSIM=1`: compiles and runs
  the kernel in BIRSim at every shape the chunk planner emits, bf16 and FP8 KV). The device gate is
  `tools/k01_verify_gate.py`: `record` against a rows server and a block server, then `compare` (token-exact outputs
  except at near-ties, and a per-token time limit at the shortest and longest context). `rows` stays the default until
  that gate has passed on a device.

- **Why a verify step can cost ten plain steps (from the code, not measured):** a verify step is the decode graph with
  `K + 1` tokens per request, padded to the next `num_seqs_buckets` entry, so its rows are `bucket x (K + 1)` whatever
  the number of live requests. With one bucket of 24 and K = 7, one request runs 192 rows: more than 128 rows leaves the
  busy-expert decode kernel for the prefill MoE kernel on every MoE layer, and the 16 global layers run 3 attention
  calls over a mask of 192 rows. The default bucket list (powers of two) does not have this problem. Two switches keep
  the step small: `VLLM_NEURON_DSPARK_VERIFY_BUCKETS=1` (small buckets of 8, 16, 32 and 64 rows) and
  `VLLM_NEURON_DSPARK_K_TABLE` (a smaller K for a server that runs more requests, so its full step stays at 128 rows or
  fewer). K is fixed for the server: a per-step K would need a verify graph and a drafter graph for each K, and the
  drafter's inputs are shaped by K. `VLLM_NEURON_DSPARK_ROWS` gives each request its own draft count inside a fixed
  K instead (below).
- **Draft length per request under a row budget (`VLLM_NEURON_DSPARK_ROWS`, off by default):** the verify step gets a
  fixed number of rows, one graph for each listed count (for example `32,64,128`, at most 128, the rows the decode MoE
  path serves). Each step the scheduler shares the rows among the running requests: the same number of drafts for each
  while they fit; when they do not, the requests whose last block was accepted whole come first, then the ones that had no
  block yet, then the one drafted longest ago, and a request left without drafts decodes plain in the same step. The
  rows of a step are the live requests' rows, one row for each padding slot of the request bucket, and padding; the step
  takes the smallest listed graph that holds them, and the warm-up compiles every (request bucket, graph) pair a step
  can reach. When no request would get a draft (more requests than rows), the step is the plain decode step, and in such
  a bucket the drafter also runs after the plain step, so speculation continues once requests leave. The drafter keeps
  its fixed K (drafts the scheduler cuts are dropped, there is no drafter graph for each K), and the server keeps K at
  the checkpoint's value whatever `--max-num-seqs`. It replaces `VLLM_NEURON_DSPARK_K_TABLE` (the two are refused
  together) and needs synchronous scheduling, no data parallelism, the V1 model runner and no synthetic acceptance.
  Global layers read each row as a one-token row of its request, as for DCP verify; the sliding-window layers write
  the rows' K (norm, then rotation) and V first and then do the same, so the two layer kinds give the answer of
  token-by-token decode. The row list is part of the compile-cache key while the switch is on.
- **With host KV offloading (CPU offloading connector, DCP, sync copy mode):** DSpark and the offloading connector can run
  together. The explicit `xfer_mode: async` stays refused with speculative decoding, and so do the other speculative
  methods; the split pool (`VLLM_NEURON_KV_SPLIT_POOL`) refuses speculative decoding unless `VLLM_NEURON_DSPARK_STACK=1`
  (DSpark only). The connector copies only
  the paged KV of confirmed full blocks: the draft ring is not in the paged cache, and the rows of rejected drafts sit
  above the confirmed length, where no block has a key. `test/unit/vllm/test_offloading_dcp_spec.py` runs vLLM's scheduler
  and the real host manager with drafts that are rejected, and checks that no stored chunk covers a rejected draft, that a
  speculative run stores what a plain run stores, and that a replay after an eviction hits as it does without drafts.
  Not run on a device. A request that starts from a host hit has no draft context for the cached prefix, so fewer drafts
  are accepted until new tokens fill the window.

### Synthetic acceptance length (throughput runs only)

vLLM's `--speculative-config` options `rejection_sample_method` `"synthetic"` plus exactly one of
`synthetic_acceptance_length` (a float in `[1, K + 1]`) or `synthetic_acceptance_rates` (`K` unconditional rates, each in
`[0, 1]`, non-increasing) pin how many draft tokens each verify step accepts. They are off by default (`"standard"`, real
acceptance) and Ergo applies them in its verify graph. Use them to measure speed at an agreed acceptance length, never to
check output: accepted drafts need not match the target, so the generated text is not valid.

```bash
    --speculative-config '{"method": "dspark", "model": "/path/to/Ergo-dspark", "num_speculative_tokens": 7,
        "rejection_sample_method": "synthetic", "synthetic_acceptance_length": 4.07}'
```

- **Meaning of the length:** `AL = 1 + accepted drafts per verify step`; the 1 is the target's own token. It is vLLM's
  definition, used unchanged. With `synthetic_acceptance_length` each step accepts `floor(AL - 1)` or `floor(AL - 1) + 1`
  drafts (AL 4.07, K 7: 3 drafts 93% of steps, 4 drafts 7%), so the mean is the length and no step is further off.
  Positions beyond that are drafted and verified for nothing. With `synthetic_acceptance_rates` position `i` is accepted
  with probability `rates[i]` (all of the first `i + 1` drafts), so a step's accepted count can vary widely.
- **What counts as accepted:** one coin per request and step decides the accepted count; accepted positions emit the drafts,
  the first rejected position emits the target's token, and a step that accepts all `K` drafts adds the bonus token. Same
  distribution as vLLM's per-position draws, for any rates. Rows that are plain decode steps (no drafts) are unaffected.
- **Choosing the length:** for a benchmark that compares with a published acceptance-length table, take its value for the
  same `K` and thinking mode. The InferenceX Ergo table (temperature 1.0, SPEED-Bench coding), `K = 1..8`:
  thinking on `1.85 2.52 3.06 3.44 3.73 3.96 4.07 4.28`, thinking off `1.85 2.54 3.13 3.49 3.76 4.10 4.20 4.28`.
  The agentic throughput leg uses thinking on unless its harness says otherwise.
- **`num_speculative_tokens`:** the length must be at most `K + 1`. If `--max-num-seqs` forces a smaller `K` (the platform
  lowers it so that `max-num-seqs x (K + 1) <= 256`), the rates are cut to the new `K`; the server refuses to start when
  that would drop an accepted position (for example AL 8.5 on a server limited to `K = 7`).
- **Refused combinations:** `enable_adaptive_verification` (its verify budget follows real acceptance), and a target that does
  not apply the option (the server would run real acceptance and look like a synthetic run).
- **Compile:** the rates are constants of the verify graph, so a synthetic server compiles its own verify graphs for each
  `K` and length, and does not reuse a real-acceptance server's. Start each one with its own compile cache and warm-up.
- **Check a run:** with `VLLM_NEURON_SPEC_STATS_EVERY` the step log shows the histogram of accepted drafts per row; at one
  request its mean over 200 or more steps should be `AL - 1` within 2%. A histogram that shows one count only means the
  per-step coin is not changing on the device (not checked on a device yet: CPU tests only).

### Settings

| Environment variable | Default | Meaning |
|---|---|---|
| `VLLM_NEURON_ERGO_EXPERT_FP8` | `e5m2` | FP8 format the routed experts are stored in: `e5m2` keeps every MXFP4 value; `e4m3` is the earlier format and sets 13,571 blocks to zero. The kernels and the torch path read the format from the stored weights |
| `VLLM_NEURON_ERGO_SHARD_CACHE` | unset | Directory for a per-rank cache of the converted weights, keyed by checkpoint and expert FP8 format; later starts skip the MXFP4 conversion (a cache written before `VLLM_NEURON_ERGO_EXPERT_FP8` existed is not read) |
| `VLLM_NEURON_ERGO_EXPERT_PERM_PATH` | unset | Path to an offline per-layer (or shared flat) hot-expert rank-load-balancing permutation JSON (`src/expert_placement.py`). Permutes `router_weight`/`router_bias` columns and EP expert slices at weight load time (FP8 and MXFP4) to reduce straggler ranks (`max_r busy_experts(r)`) with zero HBM or runtime cost; 100% mathematically bit-exact. Hashed into `VLLM_NEURON_ERGO_SHARD_CACHE` tags |
| `VLLM_NEURON_ERGO_NUM_LAYERS` | unset | `N` builds and loads only the first N decoder layers (same layer pattern: N=4 has three sliding-window layers and one global layer, one dense and three MoE), then the final norm and LM head. For a bring-up server that starts in minutes with the real weights, a small KV pool and the same code path. Later layers are never read. Output is not that of the full model; never use it for results. Must be set in the environment of every vLLM process; the shard cache is keyed by layer count |
| `VLLM_NEURON_ERGO_LAST_LAYER_ATTN_ONLY` | `0` | `1` makes the last built layer stop after its attention block (its MLP is skipped), so with `VLLM_NEURON_ERGO_NUM_LAYERS` the logits read the hidden state at any attention or layer output. For the layer trace below; output is not that of the full model |
| `VLLM_NEURON_ERGO_VERIFY_ATTN` | `rows` | `block`: a DSpark verify block runs on the DCP global layers as requests of `K + 1` query tokens (one KV read and merge per request) instead of `K + 1` one-token rows; needs DCP >= 4 and `K + 1` <= 8, else rows. Changes the decode graph (recompile); `block` is part of the compile-cache fingerprint (`model_switches`), so a package built with `rows` is not restored. Not yet run on a device |
| `VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS` | `0` | `1`: enables grouped-block DCP verify attention for ragged `VLLM_NEURON_DSPARK_ROWS` steps on DCP global layers (`dcp_size >= 4`). Packs each request's anchor + draft tokens into fixed-shape `[num_blocks, block_s]` (`block_s <= 8`) request-aligned blocks with unused lanes masked via `gen_dcp_verify_mask`, reading each request's global KV cache once per block (`4x-8x` fewer KV reads at `K = 7` on `C16/C24/C32`) instead of once per row while keeping sliding-window layers, DSpark scheduling, and `--async-scheduling` unchanged. In the compile-cache fingerprint (`model_switches`) while on. Verified on `trn2.48xlarge` (FP8 D-Stack `C24` 1h: `458/0` reqs, P90 ITL `7.494 tok/s/u`, `911.5 tok/s/chip`, GSM8K `94.62%`, needle `12/12` up to `409K`; same-box first-25 ITL p50 `−26.6%`) |
| `VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA` | `0` | `1`: extends grouped-block verify (`VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=1`) to the 48 sliding-window layers (`dcp_size == 1, sliding_window is not None`), reading each request's sliding-window KV once per block instead of once per row and performing a single-pass post-attention KV write when every request fits in one block (`K < block_s`, eliminating redundant pre-write KV projections and mask writes). Falls back to pre-write `_write_block_kv` when `K >= block_s`. In the compile-cache fingerprint (`model_switches`) while on |
| `VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED` | `0` | `1`: enables length-stratified multi-width global DCP grouped-block verify (`VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=1`). Sorts requests into coarse context-length tiers (`0, 65536, 131072, 262144`) across `attention_block_tkg` chunks, slices each chunk's block table and verify mask to its compiled tier width, and skips all-padding (`width == 0`) chunks entirely (0 attention calls). Warm-up compiles one graph per `(batch_size, rows_graph, ctx_bucket, tier_profile)`. In the compile-cache fingerprint (`model_switches`) while on |
| `VLLM_NEURON_ERGO_VERIFY_TIERED_CHUNK_SIZE` | `8` | Request-block chunk width (`4` or `8`) for `VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED=1`. Setting `4` enables 4-block tiered global verify on `B=12` (`3×4`) and `B=16` (`4×4`) so a few >262K requests no longer drag an 8-request half-batch onto 524K reads. In the compile-cache fingerprint (`model_switches`) when non-default |
| `VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_CTX` | `131072` | Minimum `ctx_bucket` that compiles tiered verify profiles under `VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED=1`. Setting `524288` restricts multi-profile compilation to 524K decode targets only (avoiding NEFF HBM expansion on 65K/262K targets). In the compile-cache fingerprint (`model_switches`) when non-default |
| `VLLM_NEURON_ERGO_VERIFY_TIERED_MIN_BLOCKS` | `0` | Minimum `num_blocks` (`0` = `2 * chunk_size`) that compiles tiered verify profiles under `VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED=1`. Setting `12` with `CHUNK_SIZE=4` enables tiering on `B=12` and `B=16` while keeping `B=8` as a single untiered NEFF. In the compile-cache fingerprint (`model_switches`) when non-default |
| `VLLM_NEURON_ERGO_FP8_PREFILL_BF16` | `1` | With an FP8 global KV cache, prefill converts the cache to a BF16 standard-layout copy and runs the BF16 attention kernel (FP8 to BF16 is exact; the scale divides only when it is not 1). `0` restores the kernel's read of the packed FP8 layout, which gave a wrong first token for prompts past 256 tokens on 2026-12-13. In the compile-cache fingerprint (`model_switches`) while off |
| `VLLM_NEURON_ERGO_FP8_PREFILL_GATHER` | `0` | With FP8 global KV and the BF16 prefill copy, convert only the blocks of the request's block table (`index_select`, table remapped) instead of the whole per-core pool each layer and chunk; same output, no device timing yet |
| `VLLM_NEURON_ERGO_FP8_PREFILL_KV_WRITE_KERNEL` | `0` | `1`: write prefill K rows into a plain packed-FP8 global KV pool in place via two single-lane NKI kernel passes (`kv_write_packed_k_even_kernel`, `kv_write_packed_k_odd_kernel` in `kernels/kv_write.py`) instead of two-pass torch `_write_packed_k`, avoiding pool-sized K layout copies on every prefill chunk. Requires `VLLM_NEURON_ERGO_KV_WRITE_KERNEL != 0`. In the compile-cache fingerprint (`model_switches`) while on. Verified on Trn2 (`16` global layers, `N=37,162` blocks: `dcp8 T=2048` `−28.5%` gross / `−30.4%` net, `1.40×` faster, compile `−43.7%`, `0` byte mismatches; full 64L stacked `trn2.48xlarge` 1h AgentX `C24` `714/0` / `1,330.7 tok/s/chip` & `C32` `614/0` / `1,199.0 tok/s/chip`, GSM8K `94.69%`, needle `12/12` up to `403K`) |
| `VLLM_NEURON_ERGO_FP8_PREFILL_KV_GATHER_KERNEL` | `0` | `1`: fuses indirect FP8 KV block gather, optional-scale FP8->BF16 dequant, and packed-K lane unswizzling (`[half, D, 2] -> [block_size, D]`) into a single runtime-bounded LNC=2 NKI kernel pass (`kernels/kv_gather.py`) over only the segment-aligned active blocks covering `prior_tokens // dcp_size + num_tokens` (replacing full-table 3-pass torch gather/dequant/transpose). In the compile-cache fingerprint (`model_switches`) while on |
| `VLLM_NEURON_ERGO_PREFILL_FUSED_EPILOGUE` | `0` | `1`: extends `VLLM_NEURON_ERGO_FUSED_ROUTER=1` (K1) and `VLLM_NEURON_ERGO_FUSED_POST_FFN=1` (K1b) to SP prefill chunks where each core's local shard satisfies `1 <= T_local <= 128` (`T = 512..4096` at `TP = 64`), gathering the fused `[T_local, 2k]` routing shard across TP before MoE. In the compile-cache fingerprint (`model_switches`) while on |
| `VLLM_NEURON_ERGO_PREFILL_SPLIT_REDUCE` | `0` | `1` sums the routed and the shared expert output of a prefill chunk in two reduce-scatters instead of joining the two tensors for one; same values; saves the copy into the joined tensor. No device timing yet |
| `VLLM_NEURON_ERGO_FUSED_NORM_GATE` | `0` | `1` runs Ergo's FP32 RMSNorm and residual gates (`a * rms_norm(branch) + b * residual`, plus fused post-norm + gate + pre-FFN-norm) in SBUF-resident LNC2 NKI kernels (`kernels/norm_gate.py`) instead of unfused torch ops. No device timing yet |
| `VLLM_NEURON_ERGO_FUSED_POST_FFN` | `0` | `1` fuses MoE `shared_norm` + `routed + shared_norm` + `post_feedforward_layernorm` + `feedforward_residual_gate` + next layer's `input_layernorm` in one LNC2 H-split SBUF NKI kernel (`kernels/post_ffn_epilogue.py`, `sendrecv` cross-core reduction) for decode/verify steps with `T <= 128` across MoE-to-layer boundaries. Composes with `split_overlap` and `VLLM_NEURON_ERGO_FP32_REDUCE`; automatically skipped on layer 0 (dense), the final layer, prefill, and `T > 128`. In the compile-cache fingerprint (`model_switches`) while on |
| `VLLM_NEURON_ERGO_FUSED_ROUTER` | `0` | `1` fuses `post_attention_layernorm` + `attention_residual_gate` + `pre_feedforward_layernorm` + MoE router GEMM + sigmoid in one LNC2 H-split SBUF NKI kernel (`kernels/prologue_router.py`, `sendrecv` cross-core reduction) for decode/verify steps with `T <= 128` across MoE layers, passing packed top-k routing directly into `ErgoMoE.forward_routed` (`local_dense_routing`, compatible with FP8 and MXFP4 experts as well as `VLLM_NEURON_ERGO_FUSED_POST_FFN`). Automatically skipped on layer 0 (dense), `attn_only`, prefill, and `T > 128`. In the compile-cache fingerprint (`model_switches`) while on |
| `VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT` | `0` | `1` fuses the TP-sharded shared expert (`relu2(x @ shared_up) @ shared_down`) in one LNC2 H-split SBUF NKI kernel (`kernels/shared_expert.py`, `sendrecv` cross-core reduction, zero HBM scratch) for decode/verify steps with `1 <= T <= 128` and `n % 128 == 0` (`n <= 512`). Composes with `split_overlap`, K1, K1b, and `FP32_REDUCE=all`. In the compile-cache fingerprint (`model_switches`) while on |
| `VLLM_NEURON_ERGO_PREFILL_QKV_PE_TRANSPOSE` | `0` | `1` transposes the hidden states of the prefill QKV projection on the tensor engine (the library kernel's `load_input_with_DMA_transpose=False`) instead of by DMA. In a 5-layer trn2 compile of a 2,048-token chunk it takes 5,120 of 16,135 static DMA descriptors away. Whether the device memory of the DMA rings falls with them, and the time, are not measured yet |
| `VLLM_NEURON_ERGO_OPROJ_FP32_OUT` | `0` | `1`: the prefill o_proj kernel writes its output as FP32 (the library kernel's `output_dtype`; it rounds the sum to BF16 and widens it in the output DMA) and the FP32 reduce-scatter takes it as it is, without the `x.float()` copy in front of it. Values are the same as the BF16 output upcast (CPU test and BIRSim, bit-equal). Only when the prefill reduce-scatter is FP32 (`VLLM_NEURON_ERGO_FP32_REDUCE` all or prefill) and TP > 1. In a 5-layer trn2 compile of a 2,048-token chunk the compiler's estimate falls by 0.18 ms per layer; the device writes twice the output bytes, so its time is not known yet |
| `VLLM_NEURON_CP_SEG_MAX` | `0` | Largest segment, in tokens, of the context-parallel prefill attention kernel (`0`: the largest that divides the chunk). `1024` at a 2,048-token chunk takes 5,108 of 16,135 static DMA descriptors away in the same 5-layer compile; the kernel then goes over the prior context twice. Memory and time on a device not measured yet |
| `VLLM_NEURON_ERGO_MOE_REFERENCE` | `0` | `1` runs the routed experts in plain torch instead of the NKI kernels, to check the kernels' accuracy (slow) |
| `VLLM_NEURON_ERGO_PREFILL_FP32_ACC` | `0` | `1` sums a token's experts on each core in an FP32 output during prefill (SemiAnalysis SA-3; +5.6–6.0% prefill latency, GSM8K 93.93% → 94.24%). `0` sums in BF16 (bit-identical to stock). Use a separate `VLLM_CACHE_ROOT` when toggling this flag |
| `VLLM_NEURON_ERGO_FP32_COLLECTIVES` | `0` | `1` keeps cross-chip TP/EP collectives (attention, layer-0 dense MLP, MoE `routed`+`shared`) in FP32 across 64 ranks (SemiAnalysis SA-4; batch-1 decode +0.87%, batch-24 decode +2.36%, prefill +6.4–8.0%, GSM8K 94.31% → 93.86%). `0` reduces in BF16 (stock). Use a separate `VLLM_CACHE_ROOT` when toggling this flag |
| `VLLM_NEURON_ERGO_EXPERTS_MXFP4` | `0` | `1` keeps routed experts in native 4-bit MXFP4 + per-32-block E8M0 scales in HBM (SemiAnalysis SA-2: 0 zeroed blocks, separate `_mx4` shard cache, FP32 prefill sum via `moe_cte_mx.py`, weights drop to 9.59 GiB/core; GSM8K 94.09%, AgentX `c24` 8.73M KV / P90 ITL 3.033 / E2E-norm 2.556 / TTFT p90 9.89 s, batch-1 decode +21.6 ms / +70%). On `vllm-neuron` 0.32, raise `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION` (e.g. `0.60`, default `0.30`) to unlock the freed ~7.4 GiB/core for KV cache |
| `VLLM_NEURON_ERGO_MXFP4_POST_SCALE` | `0` | `1` enables 1D block-diagonal Post-Matmul Block Scaling decode kernels ([src/kernels/moe_tkg_mx_opt.py](src/kernels/moe_tkg_mx_opt.py)) when `VLLM_NEURON_ERGO_EXPERTS_MXFP4=1` (drop-in `pm1d` for `T in {1, 2, 4}`, token-selective fused `pmf1d` with `chunk_t=2` for `T=8` and `chunk_t=4` for `T in {16, 32}`; 0 zeroed blocks, exact FP32 accumulation; full-server `c1` ITL 52.21 → 34.33 ms / `1.52×`, `c24` 924.9 → 999.3 tok/s/chip / `+8.0%`, GSM8K 93.78%). In the compile-cache fingerprint (`model_switches`) while on |
| `VLLM_NEURON_ERGO_MXFP4_CTE_OPT` | `0` | `1` enables the adaptive weight-stationary multi-block (`B=128/256/512`) MXFP4 prefill kernel with in-kernel `nonzero_with_count` compaction ([src/kernels/moe_cte_mx_opt.py](src/kernels/moe_cte_mx_opt.py)) when `VLLM_NEURON_ERGO_EXPERTS_MXFP4=1` (0 zeroed blocks, BF16 activations, exact FP32 accumulation; bypasses `build_blockwise_mapping`; same-box `2K–131K` prefill `−15.2%` to `−16.1%` / faster than BF16 FP8 `main 0.32`, same-box `c24` P90 ITL `2.967 → 3.293` / `+11.0%`, E2E-norm `+14.3%`, `954.3 → 1,014.3 tok/s/chip`, `c32` `1,056.2 tok/s/chip`, GSM8K `93.78%`). In the compile-cache fingerprint (`model_switches`) while on |
| `VLLM_NEURON_ERGO_FP8_CTE_OPT` | `0` | `1` enables the adaptive weight-stationary multi-block (`B=128/256/512`) FP8 (`e5m2` and `e4m3`) prefill MoE kernel with in-kernel `nonzero_with_count` compaction ([src/kernels/moe_cte_fp8_opt.py](src/kernels/moe_cte_fp8_opt.py)) when `VLLM_NEURON_ERGO_EXPERTS_MXFP4=0` (bypasses `build_blockwise_mapping`, reads each busy expert's weights once per 512/256/128-token block, supports `TKG_DGE` and SA-3 `PREFILL_FP32_ACC`). In the compile-cache fingerprint (`model_switches`) while on |
| `VLLM_NEURON_ERGO_MXFP4_VERIFY_CHUNK_T` | `0` | `1`, `2`, `4`, or `8` runs 33..128-row speculative verify steps (e.g. DSpark `T=64`, `96`, `128`) in a single `ergo_moe_tkg_mx_pm_fused_kernel` pass with micro-chunk width `T_m` instead of splitting into 32-token chunks (eliminating duplicate per-expert HBM weight reads and `torch.cat` across chunks) when `VLLM_NEURON_ERGO_EXPERTS_MXFP4=1` and `VLLM_NEURON_ERGO_MXFP4_POST_SCALE=1`. `0` (default) keeps the 32-token chunk path. In the compile-cache fingerprint (`model_switches`) while nonzero |
| `VLLM_NEURON_ERGO_MXFP4_MID_T` | `0` | `1` enables the weight-stationary adaptive mid-T MXFP4 MoE kernel ([src/kernels/moe_tkg_mx_mid_t.py](src/kernels/moe_tkg_mx_mid_t.py)) for `16 <= T <= 256` (high-batch decode and DSpark verify steps) when `VLLM_NEURON_ERGO_EXPERTS_MXFP4=1`: compacts routed tokens in-kernel via `nonzero_with_count` and dispatches per expert to 1D post-scale (`1..4` tokens), weight-stationary `B=32` (`5..32` tokens), or weight-stationary `B=64/128` (`>32` tokens) so each busy expert's weights are read once (`<= 1` read for `T <= 128`), with LNC=2 `sendrecv` fused FP32 RMSNorm + accumulation (`0` zeroed blocks). In the compile-cache fingerprint (`model_switches`) while on. Verified on `trn2.48xlarge` (same-box `C24` A/B vs `VERIFY_CHUNK_T=4` with `MXFP4 + POST_SCALE + CTE_OPT + DSpark K=7 32K + BF16 KV 7.76M + ttft_guard_s=10`: `575/0` vs `452/0` reqs, total `852.8 → 1,110.2 tok/s/chip` / `+30.2%`, output `4.522 → 6.143` / `+35.8%`, P90 ITL `2.531 → 3.396` / `+34.2%`, P90 E2E-norm `1.422 → 1.906` / `+34.0%`, GSM8K `94.24%` `0` err, needle `12/12` `403K`) |
| `VLLM_NEURON_KV_SPLIT_POOL` | `0` | `1` splits the KV pool into an FP8 global pool and a BF16 sliding pool (see Split KV pool) |
| `VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS` | `4600` | S, the block ids of the sliding pool, with the split |
| `VLLM_NEURON_KV_SPLIT_CONCURRENT_PREFILLS` | `1` | Prefill chunks in flight, for the sizing rule and its warning |
| `VLLM_NEURON_DSPARK_WINDOW` | unset (the checkpoint's `sliding_window`, 32768) | Attention window of the DSpark drafter in tokens, capped by the checkpoint's `sliding_window`; must be positive when set (4096 = the earlier reduced window); only with `--speculative-config` method `dspark` |
| `VLLM_NEURON_DSPARK_RING_KERNEL` | `0` | `1` reads the drafter's KV ring with the NKI ring attention kernel instead of torch (same math; falls back to torch where the kernel cannot run); only with method `dspark` |
| `VLLM_NEURON_DSPARK_RING_LNC2` | `0` | `1` splits DSpark NKI ring attention tiles even/odd across both LNC=2 cores with symmetric trip counts and SBUF `sendrecv` online-softmax merge (`ring_attention_lnc2_kernel`), ~2x less ring KV HBM read per core with zero extra HBM scratch. In the compile-cache fingerprint (`model_switches`) while on |
| `VLLM_NEURON_DSPARK_RING_PREFIX_CACHE` | `0` | `1` preserves DSpark KV ring slots across multi-turn prefix-cache hits using deterministic SPMD rolling 256-token prompt-prefix hashes (Tier-1 HBM LRU slot affinity with stale-tail truncation; preempted requests are never cached). Host-only when `EXTRA_SLOTS=0` |
| `VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS` | `0` | Extra warm HBM ring slots allocated above `max_num_seqs` for `VLLM_NEURON_DSPARK_RING_PREFIX_CACHE=1` (accounted in `ring_bytes()`). In the compile-cache fingerprint (`model_switches`) when `> 0` |
| `VLLM_NEURON_DSPARK_RING_HOST_SLOTS` | `0` | Tier-2 Host CPU RAM warm ring snapshot pool size for `VLLM_NEURON_DSPARK_RING_PREFIX_CACHE=1` (replica-matched under `GROUP_RING=1`; zero device HBM or graph change) |
| `VLLM_NEURON_DSPARK_GROUP_RING` | `0` | `1` splits the drafter's ring slots over the ranks that hold the same KV head instead of keeping every slot on each of them (see Split ring): ring memory and ring reads per core / 8 at TP 64. No effect when no KV head is replicated; only with method `dspark` |
| `VLLM_NEURON_DSPARK_GROUP_RING_EARLY_SKIP` | `0` | `1` permits single-DP (`dp_size == 1`) early partial-prefill DSpark skip even when `_group_spec_enabled` would otherwise inhibit it, skipping dummy draft dispatch cleanly. Host only |
| `VLLM_NEURON_DSPARK_VERIFY_BUCKETS` | `0` | `1` adds the request buckets whose verify step has at most 64 rows (`bucket x (K + 1)`: 1, 2, 4, 8 at K = 7) to an explicit `num_seqs_buckets` list, so a step with few requests does not pad to the largest bucket. No list in the config: nothing changes (the defaults are powers of two). Each added bucket is more graphs to compile and load. Only with method `dspark` |
| `VLLM_NEURON_DSPARK_ROWS` | unset (off) | Verify rows per step as a fixed list, one graph for each entry, for example `32,64,128` (ascending, each at most 128). The scheduler shares the rows among the running requests each step (equal while they fit, else the requests whose last block was accepted whole first); a request with no drafts decodes plain in the same step, and a step where no request gets a draft is the plain decode step. Replaces `VLLM_NEURON_DSPARK_K_TABLE`; needs synchronous scheduling, no data parallelism, the V1 runner, no synthetic acceptance. The list and K are part of the compile-cache key while it is on. Only with method `dspark` |
| `VLLM_NEURON_DSPARK_ROWS_SHARE_PAD` | `0` | `1` maps all padding slots in a `VLLM_NEURON_DSPARK_ROWS` verify graph to one shared tail padding row (`graph_rows - 1`, static `target` length `graph_rows - 1`), reclaiming up to `padded_reqs - n - 1` draft rows per step while composing cleanly with `VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=1`. In the compile-cache fingerprint (`model_switches`) while on |
| `VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC` | `0` | `1` skips compiling and warming the separate plain 1-token `no_spec` decode NEFF for any request bucket covered by `VLLM_NEURON_DSPARK_ROWS` verify graphs, routing 0-draft decode steps through the smallest warmed verify row graph instead (reclaims ~100-155 MiB HBM per decode target and eliminates `no_spec` graphs from `TORCH_CACHING_PRECOMPILE` packages; plain-only buckets with `bucket >= max(rows)` keep their `no_spec` NEFF). In the compile-cache fingerprint (`model_switches`) while on |
| `VLLM_NEURON_DSPARK_ROWS_MIN_PER_REQ` | `0` | Minimum drafts/request floor (`0` = off; e.g. `3`) that prunes undersized `(bucket, rows)` verify NEFFs (such as `(12, 32)` and `(16, 32)`) from both compile-time `reachable_graphs` and runtime verify selection, reclaiming ~600-900 MiB HBM and preventing high-concurrency K=1 collapse. In the compile-cache fingerprint (`model_switches`) when `> 0` |
| `VLLM_NEURON_DSPARK_ROWS_PLANNER_V2` | `0` | `1` enables context-bucketed `(padded_bucket, graph_rows, ctx_bucket)` graph latency EMAs, zero-waste in-graph slack-row fill, unblocked `rows=128` evaluation, and an O(B)-calibrated cost prior (`1.0 + 0.0011 * g`) in `plan_step_confidence`. Host only |
| `VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE` | `0` | `1` enables DSpark's shipped `confidence_head.proj` inside the drafter and CoRe-Draft confidence-adaptive row/graph allocation (`plan_step_confidence`) with P90-ITL priority weighting in `NeuronScheduler._share_verify_rows`. In the compile-cache fingerprint (`model_switches`) while on |
| `VLLM_NEURON_DSPARK_CONF_MIN_PROB` | `0.15` | Minimum cumulative draft survival probability kept by `VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE=1` before pruning low-yield tail drafts |
| `VLLM_NEURON_DSPARK_K_TABLE` | unset (off) | Drafts per step from the server's `--max-num-seqs`: `default` (up to 8 requests K = 7, up to 32 K = 3, up to 64 K = 1) or your own pairs `max_running:K`, for example `8:7,32:3`. It lowers K, never raises it, and the server logs the change. One server per concurrency point; the verify graphs then have the table's size, and the resulting K is part of the compile-cache fingerprint while the table is on. Only with method `dspark` |
| `VLLM_NEURON_DSPARK_STACK` | `0` | `1`: DSpark starts together with the split KV pool (`VLLM_NEURON_KV_SPLIT_POOL`, which means FP8 global KV with `--kv-cache-dtype-skip-layers sliding_window`) and with packed prefill (`VLLM_NEURON_PREFILL_PACK`); with it off both refuse speculative decoding at start. Every other speculative method keeps the refusal. The verify step, the drafter and the scheduler are the same code with it on and off; what it adds is the way through those two checks and one shape: with packed prefill the drafter's prefill graph takes one request slot per packed request, as the target's does. What the stack does with speculation: (1) rejected drafts are rolled back by the scheduler's `num_computed_tokens` alone, in both pools (their K/V sit above the confirmed length and the next tokens overwrite them), and only confirmed full blocks are stored to the host (`test/unit/vllm/test_offloading_split_pool_spec.py`); (2) a verify step runs as `K + 1` one-token rows per request, so `VLLM_NEURON_ERGO_DECODE_FLAT` serves it: each row reads its request's pages up to its own length; with `VLLM_NEURON_ERGO_VERIFY_ATTN=block` the verify block keeps the full-width mask and the start logs it; (3) in a packed prefill chunk every request's rows go to that request's slot of the drafter's ring (padding rows and empty request slots go to the scratch slot); (4) a prefix that came from the device cache or the host tier was not computed by the target in this run, so the ring holds nothing for it (the slot is cleared when a request takes it): the drafter drafts from the tokens computed after the prefix, so acceptance is lower until its window fills, and the target's verify keeps the output equal to plain decode. In the compile-cache fingerprint (`model_switches`) while on. Run on CPU only (`test_tiny_e2e_dspark_stack.py`: all of the stack at once, greedy output equal to the same engine without DSpark); not yet run on a device |
| `VLLM_NEURON_SPEC_MAX_CONTEXT` | `0` (off) | Context length at which a batch stops speculating: when its longest sequence reaches it, the batch decodes one token per step |
| `VLLM_NEURON_SPEC_STATS_EVERY` | `0` (off) | N > 0: every N speculative steps log the share of decode rows scheduled without drafts and the histogram of accepted drafts per row (0..K). It copies the rejection sampler's output to the host each step: for diagnosis, not for timed runs |
| `VLLM_NEURON_SPEC_STEP_TIMING` | unset (off) | A path prefix: each worker appends one JSON line per model step to `<prefix>.<pid>.jsonl` with the step's time split in milliseconds (`gap`, `verify`, `sample`, `draft`, `ring_clear`, `host`, `total`; field meanings in `vllm_neuron/vllm/spec_decode/step_timing.py`). It waits for the device at the end of each timed part, so a step is a little slower: for diagnosis, not for timed runs |
| `VLLM_NEURON_HOST_TRACE` | unset (off) | A path prefix: the worker appends one JSON line per step to `<prefix>.<pid>.jsonl`: `gap_ms` (worker idle since the last step), `materialize_ms` (waiting for the last step's tokens on the host), `update_ms`, `prepare_ms`, `forward_ms` (launch), `other_ms`, `sample_ms`, `total_ms`, with `kind`, `rows`, `tokens` and, at the end of the line, the step's row and context fields: `graph_rows`, `padded_reqs`, `live_rows` (DSpark row layout; null without one), `n_running`, `ctx_max_tokens`, `local_slots_max`, `flash_rounds` (field meanings in `vllm_neuron/vllm/worker/host_step_trace.py`). It reads clocks only and never waits for the device, so timed runs can keep it on. The engine side of the same step (`schedule()` time, engine gap) is `VLLM_NEURON_STEP_TRACE`; both stamp `t` with `time.monotonic()`. Read by the V1 runner, which is the one Ergo runs on |
| `VLLM_NEURON_INPUT_BATCH_CACHE` | `0` | The runner drops a request from its persistent batch on a step that does not schedule it, and adds it back later: with decode and prefill steps interleaved, that is every request of the other kind at each switch. Stock vLLM rebuilds the request's prompt row and block-table rows from Python lists each time (about 1.8 ms per request at 125,000 tokens). `1` keeps the numpy arrays from the first add and copies them (`vllm_neuron/vllm/worker/neuron_input_batch.py`); the rows written are equal to stock (`test/unit/vllm/test_input_batch_cache.py`). `0` builds the stock batch. Host only: no graph changes, no compile-cache effect |
| `VLLM_NEURON_SPEC_PREP_CACHE` | `0` | A verify step rebuilds, on every step and for each of the four KV groups, a clone of the device block table (4 MB for each sliding-window group at 524,288 tokens), the trimmed decode table and the row-to-request tensor, compares the whole 4 MB host table for each sliding-window group, re-uploads layout-constant `SpecDecodeMetadata` / async-spec / `ring_slots` tensors, and runs eager `stack`/`pad`/`index_select` on device for `sampling_params`. `1` keeps what was built from a block-table upload for as long as that upload is the group's table (a new upload ends it), caches the DSpark row layout, per-group row-to-request/valid-mask/draft-source/spec-metadata/ring-slot device tensors (bounded, distinct tensor objects per graph input), caches replicated `sampling_params` across unchanged batches, reuses target `positions` and async-spec correction tensors in the drafter without duplicate uploads, decides the sliding-window table by upload version (or single-pass window gather on demand, reusing unchanged `swa_kv_pos_offset`), and remaps the null block in two passes instead of three. Every tensor handed to the graph has the value, dtype, shape and stride of `0`, and each graph input keeps its own distinct tensor object (`vllm_neuron/vllm/worker/neuron_model_runner.py`, `vllm_neuron/vllm/worker/dspark_rows_runner.py`, `vllm_neuron/vllm/spec_decode/dspark.py`, `test/unit/vllm/test_spec_prep_cache.py`). Host only: no graph input changes shape, no compile-cache effect. CPU numbers: `benchmarks/agentx/host_prep_verify.py` The upload of a changed table (12.6 MB a step) stays; see `VLLM_NEURON_SWA_TABLE_ON_DEMAND`. |
| `VLLM_NEURON_SWA_TABLE_ON_DEMAND` | `0` | Each time a request gets a block, the whole block tables of the three sliding-window groups (4 MB each at 32 slots and 524,288 tokens) go to every core again, and a decode step reads only their window. `1` uploads a whole sliding-window table only for a prefill step (or when a trimmed async window is narrower than `2 * K`); a decode step (both sync and async spec decode, since `correct_spec_decode_positions_and_slot_mapping` indexes the trimmed `block_table_tensor` with `swa_kv_pos_offset`) uploads only the window (about 0.1 MB for all groups) in a single gather pass and gets a constant in place of the whole table. Graph inputs keep their shapes, so no compile. CPU tests only (`test/unit/vllm/test_spec_prep_cache.py`), no device number yet |
| `VLLM_NEURON_TAIL_TOKEN_IDS` | `0` | The base scheduler copies the whole token list (prompt and output) of every request the previous step did not schedule into the step's cached-request data: with decode and prefill steps interleaved, that is every request of the other kind at each switch (0.2 ms per request at 125,000 prompt tokens). The runner reads only the last `num_output_tokens` entries of that list, and only for a request that is not in its batch. `1` copies just that tail (same list for the runner, still a snapshot); `0` gives the full copy (`NeuronScheduler._make_cached_request_data`, `test/unit/core/test_scheduler_tail_token_ids.py`). Host only: no graph changes, no compile-cache effect |
| `VLLM_NEURON_INTERLEAVE_ITL_GUARD` | `0` | `1` enables opportunity-yielding, per-request projected-ITL interleave gating in `NeuronScheduler` (requires `interleave_target_itl_ms > 0`). Yields early to prefill when all running decodes have comfortable ITL headroom, and defers prefill up to `VLLM_NEURON_INTERLEAVE_MAX_DECODE_STEPS` when any young decode's projected post-prefill ITL exceeds target (using P25 DSpark acceptance length and per-bucket prefill EMA). Hot-toggleable via `VLLM_NEURON_SCHEDULER_CONTROL_FILE`. Host only: no graph changes, no compile-cache effect |
| `VLLM_NEURON_INTERLEAVE_ITL_GUARD_OSL` | `200` | Reference output-length horizon (tokens) used by `VLLM_NEURON_INTERLEAVE_ITL_GUARD=1` when projecting post-prefill per-request ITL. Host only |
| `VLLM_NEURON_INTERLEAVE_MAX_DECODE_STEPS` | `24` | Maximum consecutive decode steps before `VLLM_NEURON_INTERLEAVE_ITL_GUARD=1` forces a prefill turn. Host only |
| `VLLM_NEURON_INTERLEAVE_SUBCHUNK_TOKENS` | `0` | Risk-gated prefill chunk cap (tokens, multiple of DCP stride; `0` = off) used by `VLLM_NEURON_INTERLEAVE_ITL_GUARD=1` when a running decode is at projected-ITL risk and a compiled smaller `num_batched_tokens_buckets` entry exists (e.g. `512` or `1024`). Host only |
| `VLLM_NEURON_INTERLEAVE_MIN_DECODE_CONCURRENCY` | `1` | Minimum running decode request count before `VLLM_NEURON_INTERLEAVE_ITL_GUARD=1` takes over from the static interleave step count. Host only |
| `VLLM_NEURON_INTERLEAVE_ELASTIC_TIERS` | `0` | `1` enables multi-tier elastic prefill chunking (`4096 -> 2048 -> 512`, or any compiled DCP-aligned buckets) inside `VLLM_NEURON_INTERLEAVE_ITL_GUARD=1`: selects the largest compiled prefill bucket that keeps every at-risk decode below target ITL and latches it for the prefill turn. Hot-toggleable via `VLLM_NEURON_SCHEDULER_CONTROL_FILE`. Host only |
| `VLLM_NEURON_DECODE_ADMISSION_ITL_MARGIN_MS` | `0` | Closed-loop B-Cap decode admission ITL governor margin in ms (`0` = off). When `running_decodes >= VLLM_NEURON_DECODE_ADMISSION_ITL_MIN_SEQS` and pure decode ITL or running P90 ITL exceeds `decode_target_ms - margin_ms`, pauses brand-new `waiting` admissions (never blocking running prefills or completed `kv_holding_waiting` promotions) until decode headroom recovers. Host only |
| `VLLM_NEURON_DECODE_ADMISSION_ITL_MIN_SEQS` | `8` | Minimum running decode count before `VLLM_NEURON_DECODE_ADMISSION_ITL_MARGIN_MS` may hold brand-new waiting admissions (ensures concurrency always ramps up to at least `min_seqs`). Host only |
| `VLLM_NEURON_PREFILL_PASS_DEBT_RATIO` | `1.0` | Debt accrued per passing prefill chunk under `VLLM_NEURON_PREFILL_PASS_TOKENS` (`1.0` = 1:1 default; `0.5` = 2:1 pass-to-long cadence so warm short tails drain 2x faster while guaranteeing progress on the long prefill). Host only |
| `VLLM_NEURON_PREFILL_PASS_MAX_WAIT_S` | `0` | Maximum elapsed seconds (`0` = off) that an active long prefill may be passed under `VLLM_NEURON_PREFILL_PASS_TOKENS` before passing pauses so the long prefill finishes with strictly bounded TTFT. Host only |
| `VLLM_NEURON_ERGO_FP32_REDUCE` | `all` | Accumulation dtype of the cross-chip TP/EP reductions (attention o_proj, dense layer, MoE routed + shared). `all`: FP32 in prefill reduce-scatters and decode all-reduces (a BF16 partial is cast up before the collective, the sum is cast back; the routed expert partial is FP32 already and is not rounded to BF16 on the way); `prefill`: FP32 in prefill only; `off`: BF16 collectives as before. FP32 sends twice the bytes ([src/reduce.py](src/reduce.py)) |
| `VLLM_NEURON_ERGO_HIERARCHICAL_AR` | `0` | `1` replaces flat 64-rank decode all-reduces in `src/reduce.py` with a 2-level Trn2-LNC2-legal hierarchical all-reduce (`intra` stride-1 size-4 `reduce_scatter` -> `inter` stride-4 size-16 `all_reduce` -> `intra` stride-1 `all_gather`, `src/comm.py`), cutting cross-chip collective traffic 4x while preserving FP32 accumulation. Process groups are pre-initialized outside meta context via `initialize_runtime_process_groups()`. In the compile-cache fingerprint (`model_switches`) while on |
| `VLLM_NEURON_ERGO_MOE_ROWS_KERNEL` | `0` | `1` runs the routed experts of a 33..256-row decode step in one NKI kernel call that reads each busy expert once (`src/kernels/moe_tkg_rows.py`); not yet run on a device |
| `VLLM_NEURON_ERGO_MOE_COMPACT` | `0` | `1` runs the routed experts of a 33..256-row decode step on compacted rows: each local expert processes only the rows routed to it, 32 rows per kernel item (`src/kernels/moe_compact.py`, `src/kernels/moe_tkg_compact.py`); wins over `..._ROWS_KERNEL`; not yet run on a device |
| `VLLM_NEURON_ERGO_TKG_DGE` | `auto` | Weight DMA descriptor mode for decode MoE NKI kernels (`moe_tkg`, `moe_tkg_rows`, `moe_tkg_compact`, `moe_tkg_mx`): `auto` (compiler software DGE on GpSimd), `hw` (hardware DGE), or `hw2` (hardware DGE alternating Sync and Scalar queues). In the compile-cache fingerprint (`model_switches`) when not `auto` |
| `VLLM_NEURON_ERGO_MXFP4_CTE_DGE` | `auto` | Weight DMA descriptor mode forwarded to `ergo_moe_cte_mx_opt_kernel` (`VLLM_NEURON_ERGO_MXFP4_CTE_OPT=1`): `auto` (default), `hw` (hardware DGE), or `hw2` (dual-queue Sync + Scalar hardware DGE). In the compile-cache fingerprint (`model_switches`) when not `auto` |
| `VLLM_NEURON_ERGO_TKG_NBUF` | `6` | Weight multi-buffer count per projection for FP8 decode MoE NKI kernels (`moe_tkg`, `moe_tkg_rows`, `moe_tkg_compact`; MXFP4 keeps `nbuf=4`). Default `6` is the Trn2 SBUF-safe maximum at `H=8192, I=4096` (`8` OOMs SBUF). In the compile-cache fingerprint (`model_switches`) when not `6` |
| `VLLM_NEURON_ERGO_DENSE4_MIN_T` | `0` | Minimum token count (`1..128`; `0` = off) for K3 static dense-4 mid-T FP8 decode/verify MoE kernel (`ergo_moe_mid_t_kernel` in `src/kernels/moe_tkg.py`, LNC2 SBUF `sendrecv` epilogue, supports `e5m2`/`e4m3`, respects `TKG_DGE`/`TKG_NBUF`). Replaces `nl.fori_loop` + indirect DGE and 32-token chunking for `min_t <= T <= 128` when `MOE_COMPACT`/`MOE_ROWS_KERNEL`/`EXPERTS_MXFP4` are off. In the compile-cache fingerprint (`model_switches`) when non-zero |
| `VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER` | `0` | `1` analytically selects the K3 dense-4 crossover ``T`` where expected straggler ``E[max_r busy_experts(r)] >= E_local - 0.5`` (e.g. ``T=16`` at ``E=256, top_k=8, TP=64``) when `VLLM_NEURON_ERGO_DENSE4_MIN_T` is `0`. In the compile-cache fingerprint (`model_switches`) while on |
| `VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK` | `256` | Prefill FP8 MoE CTE block size: `256` (stock `ergo_moe_cte_kernel`), `128` (LNC2 `ergo_moe_cte_b128_kernel` with `sendrecv` reduction, `e5m2`/`e4m3`, and SA-3 `fp32_acc` support), or `auto` (`128` for `128 < T <= 4096`, `256` above `4096`). Halves block-padding waste for 512–2,048-token prefill chunks. Native MXFP4 (`VLLM_NEURON_ERGO_EXPERTS_MXFP4=1`) keeps block size 256. In the compile-cache fingerprint (`model_switches`) when not `256` |
| `VLLM_NEURON_DECODE_OPT_LEVEL` | unset | `1`, `2` or `3` compiles only the plain decode graphs (every decode batch and context bucket) at that neuronx-cc `-O` level; prefill and every other graph keep the server's base level (`-O2` on the native route). Unset: the compiler arguments are unchanged. No effect when the server is started with `--optimization-level`. Any other value is refused at start. Needs its own empty NEFF cache directory (`TORCH_NEURONX_NEFF_CACHE_DIR`), never shared with a server at another level: the backend's source says the NEFF key covers graph and shapes, not the compiler flags, so an `-O2` NEFF in a shared directory may be served for the `-O3` decode graph or be overwritten by it (not settled from the installed code; the model logs a warning whenever the switch is on). With an empty directory prefill compiles again too. Compile time: 18 of the 19 trace jobs of a full server are decode graphs (6 batch sizes x 3 context buckets) and all of them change, so expect a cold compile (the 19-job parallel trace took about 2,365 to 2,411 s on a cold start of this model and about 746 to 786 s with a warm cache, at the base level); the compiler's own help says `-O3` can cost more compile time and memory, and an `-O3` compile of the largest decode graphs may fail. Not yet run on a device ([src/decode_opt.py](src/decode_opt.py)) |
| `VLLM_NEURON_ERGO_EMBED_DTYPE` | `fp32` | Storage dtype of the vocabulary embedding table: `fp32` (the checkpoint's own dtype) or `bf16`. Both are allowed for the embedding by the precision policy; the LM head is BF16 either way. `bf16` rounds the checkpoint's FP32 values to BF16 once at load and stores the table in half the bytes (128 -> 64 MiB per rank at TP 64). The lookup is cast to FP32 before the embedding collective, so the sum over ranks and the stream into the layers are FP32 in both modes ("BF16 input, FP32 accumulation" holds without argument, and the collective sends the same bytes as before; the cost against a BF16 collective is at most 0.1 % of a prefill chunk by estimate, not measured). Changes the graphs (a new compile) and the output by the one rounding, so run the golden gate before serving with it. The converted-weight cache of the two modes is kept apart, and the switch is part of the compile-cache fingerprint (`model_switches`, present only while set), so a precompile package of the other mode is not restored. The DSpark drafter borrows this table and runs its own lookup in the table dtype, then casts to BF16 (`vllm_neuron/model/qwen3/dspark_model.py`): it gets the same BF16 values in both modes; acceptance not measured |
| `VLLM_NEURON_PREFILL_TAIL_BUCKETS` | unset (off) | Comma separated row counts, e.g. `512,1024`, added to the prefill buckets next to the configured `2048`. The last, short chunk of a prompt (with host offload most requests come back with a short uncached tail) then runs in the smallest bucket that holds it, not padded to 2,048 rows. Each size must be below the largest bucket, a multiple of 128 and a multiple of the DCP stride (DCP size x block size = 256), else the start fails. The scheduler, the runner and the warm-up read one list, so each size gets its own prefill graph at start-up (about 180 MiB per rank each: run `hbm_headroom.py` before serving) and the compile-cache key changes. With `VLLM_NEURON_PREFILL_PACK` a step is filled with the pieces of several requests first, then padded to the smallest bucket that holds them |
| `VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD` | `0` | `1`: the DSpark / DFlash draft takes the target's embedding and LM head before its own weights load, so the load does not allocate the two placeholder vocabulary tables (BF16, 128 MiB per rank at TP 64) that the alias frees later, after the KV pool was sized. The draft ends on the same tensors either way; no graph changes. `python3 contrib/models/ergo/tools/hbm_budget.py --fp32-audit` lists them with the FP32 tensors of the target |
| `VLLM_NEURON_ERGO_HEAD_ROWS` | `0` | `1`: a prefill chunk split over the cores gathers only the rows it samples before the LM head (each core fills the rows of its own shard and zeros elsewhere, then one sum over cores of `[sampled rows, H]`), not an all-gather of the whole FP32 chunk followed by a row select. Used when the sampled rows are at most half the chunk; decode and other chunks keep the old path. The logits are identical: the sum adds one value to exact zeros. A chunk that samples nothing still runs the head on its padded positions (the graph shape is fixed). Changes the graph (a new compile); part of the compile-cache fingerprint (`model_switches`) while on. Not yet run on a device |
| `VLLM_NEURON_ERGO_ROUTE_LOCAL` | `0` | `1`: a prefill MoE layer routes only its own token rows (router matmul, sigmoid, top-k) and all-gathers the weights and ids (`[rows, 2 * top_k]` FP32, one small collective), not every row on every core. Rows are routed independently and the dtypes are unchanged (FP32 logits from the BF16 gate, weights rounded to BF16 as before), so routing and layer output are identical; the router stays FP32 because the precision policy fixes the gate in BF16 and FP32 bias and offers no cheaper router dtype. The per-layer routing table build (`dense_routing`, `shard_select`, block mapping) is unchanged. Decode and the dense layer are untouched. Changes the graph; part of the compile-cache fingerprint while on. Not yet run on a device |
| `VLLM_NEURON_ERGO_DECODE_FLAT` | `0` | `1`: plain decode compiles one graph per batch size for every context length, not one per (batch size, context bucket). The 16 global layers read a table as wide as `--max-model-len`; each row's own filled-slot count and owner flag go to the kernel, which builds the prior mask on the chip (before, it read a mask as wide as the bucket), and its flash loop runs only the tiles the longest row fills, not the whole table. The runner ignores `decode_context_length_buckets` while this is on, so the warm-up compiles one graph per `num_seqs_buckets` entry (6 instead of 18 at the usual config). Applies to one-token rows with DCP (plain decode, and a verify block run as rows); a verify block run as `block` keeps its own mask, and the sliding layers are unchanged. Works for BF16 and for FP8 global KV (plain and packed K). The loop stops at a tile edge, and the batch's longest row sets it: the kernel gives each of the two cores of an LNC 2 pair a half of the table and walks it in 8,192-slot tiles, so one step of the loop covers 16,384 slots, which is 131,072 tokens at DCP 8. A batch whose longest row has 100K tokens reads one such step, not the four of a 512K table; a short batch still reads one step (the 64K bucket read half of that), so short contexts may get no faster. The bound is applied only when the table is a multiple of 16,384 slots (65,536 at `--max-model-len 524288`). With the bound the kernel returns NaN for a call of 16 or more rows at DCP 8 (128 query rows; found in the simulator, pinned by a strict xfail), so a batch of 16 or 32 runs its attention in calls of 8 rows: the same answer, but the QKV and output weights are read once per call, so compare the batch-16 and batch-32 steps against the bucketed graphs on the first device run. Changes the graph (a new compile); part of the compile-cache fingerprint (`model_switches`) while on. Checked on the CPU simulator against a numpy reference and against the old call, and lowered in BIRSim; not yet run on a device |
| `VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT` | `0` | `1`: prefill of the 16 global layers gathers the request's local KV blocks once into one flat buffer on each core and runs plain attention over it, each query row limited to the keys it may see (its own request, not later than the row), then merges the DCP partials; the segmented attention kernel is not used. A chunk may pack several requests (metadata `prefill_query_lens`; the runner sends several with `VLLM_NEURON_PREFILL_PACK`, else one), each with its own prior length, an empty prior, or a prior that ends inside a block. BF16 and FP8 global caches both work; an FP8 cache is read through a BF16 copy of the gathered blocks only (not the whole pool), whatever `VLLM_NEURON_ERGO_FP8_PREFILL_BF16` says. Query, K and V stay BF16 and the DCP merge reduces BF16 partials with FP32 accumulation, as the precision policy asks. Falls back to the segmented kernel when the buffer would exceed the kernel's 131,072 keys. Output matches the segmented path within BF16 rounding. Changes the graph; part of the compile-cache fingerprint (`model_switches`) while on. Not yet run on a device |
| `VLLM_NEURON_PREFILL_PACK` | unset (off) | `2` to `8`: one prefill chunk carries the next pieces of up to that many requests, not one. The scheduler fills the 2,048-row budget with the requests that wait (the `hit_first` order picks them) and then takes the smallest bucket that holds all rows (with `VLLM_NEURON_PREFILL_TAIL_BUCKETS` a short group runs in a small bucket); a piece that the budget cuts ends on the DCP stride (256), so the next piece of that request starts there. The runner lays the rows one after another with the padding after the last request. Every prefill graph then takes that many request slots (empty slots have length 0), so one row bucket is one graph and no graph compiles while serving; the block tables, the per-request prior and length vectors (`prefill_prior_tokens`, `prefill_query_lens`) and the sampled rows (`VLLM_NEURON_ERGO_HEAD_ROWS` works, one row per slot) follow. The global layers read each request's own prior through the flat path; the sliding-window layers gather, for each request, only the blocks of its window and run the same kernel with a per-row key range, so a row never sees another request's keys. Needs `VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT=1` and DCP; the start fails otherwise, with speculative decoding (DSpark runs with it when `VLLM_NEURON_DSPARK_STACK=1`), structured outputs or multimodal inputs, and when the slots times the block-table width exceed the flat key buffer (131,072 keys per core: with 2 slots, a context of 524,288 tokens at DCP 8). Decode, the old path with the switch off and the offload connector (store and load per request) are unchanged. Changes the graphs; part of the compile-cache fingerprint (`model_switches`) while on. Not yet run on a device |
| `VLLM_NEURON_ERGO_KV_WRITE_KERNEL` | `1` | The K write of a decode or DSpark verify step into a packed FP8 global pool is a kernel (`src/kernels/kv_write.py`) that changes the bound pool in place. Written as torch ops (`0`), the device compiler laid the whole K pool out again around the write and the graph held pool-sized copies. A verify step writes positions `2j` and `2j + 1` of one request together, which share a slot, so it makes two calls: even positions, then odd. Prefill keeps the torch write (its graphs hold no such copy). BF16 pools and unpacked FP8 pools are not affected. In the compile-cache fingerprint (`model_switches`) while off. Checked in the CPU simulator against the torch write, byte for byte, and compiled off-device for trn2; not yet run on a device |
| `VLLM_NEURON_FP8_KV_CARRIER` | `uint8` | How the runner binds an FP8 global layer that shares a buffer with BF16 layers (see "FP8 KV cache"): `uint8` (a uint8 tensor over a second storage object of the same bytes; the model bitcasts it with a same-width view), `bf16` (the earlier BF16 carrier), `separate` (the FP8 layers' own uint8 allocation) or `separate_fp8` (the same allocation bound as FP8, no carrier). Another carrier is another dtype of the graph's cache inputs, so the value is in the compile-cache fingerprint (`model_switches`) while it is not `uint8`. Ignored with `VLLM_NEURON_KV_SPLIT_POOL=1` |
| `VLLM_NEURON_CPU_COMPILE` | `0` | `1` compiles the graphs on a CPU instance for trn2 without a Neuron device (`docs/design/compilation/cpu_compilation.md`). Ergo reads it only to load the KV cache scales on the meta device in that mode; the graphs are the same, so it is not in the compile-cache fingerprint |

`neuron_config` option `decode_grid_buckets` (default unset): the `[batch, context]` decode graphs to build, e.g.
`[[1, 65536], [1, 262144], [1, 524288], ..., [32, 524288]]`. Unset, the server builds every `num_seqs_buckets` entry with
every `decode_context_length_buckets` entry and `max_model_len`. With it, only the named pairs are compiled and loaded
(each unneeded pair saves one decode graph in HBM). A step whose own pair is left out runs the next larger named context of
the same batch bucket, so no step needs a graph that was not built. Needs `decode_context_length_buckets`; every batch
bucket must name its `max_model_len` pair; the start fails on a pair that is not in the two bucket lists. The V1 runner
only (a config with the option stays off the V2 runner). The pairs are part of the compile-cache key.

### Host time between steps

Where host time goes with decode and prefill steps interleaved at 64 requests of 125,000 tokens (block 16, chunk 2,048,
DCP 8: 977 block ids per request and KV group), measured on a CPU, not on a device. Median of the steps of each kind, in
milliseconds, with the switch off and on:

| Part | Off | On | Switch |
|---|---|---|---|
| `schedule()`, prefill step | 3.15 | 0.20 | `VLLM_NEURON_TAIL_TOKEN_IDS` |
| `schedule()`, decode step | 7.68 | 0.20 | `VLLM_NEURON_TAIL_TOKEN_IDS` |
| `schedule()`, decode step, p90 | 14.72 | 0.29 | `VLLM_NEURON_TAIL_TOKEN_IDS` |
| Runner: re-add of 64 evicted requests (one prefill/decode switch) | 111.2 | 2.3 | `VLLM_NEURON_INPUT_BATCH_CACHE` |

Reproduce with `benchmarks/agentx/host_gap_scheduler.py` and `benchmarks/agentx/host_gap_batch.py`. Not changed and still
there: building the request (prompt block hashing, SHA-256) costs about 13 ms per 125,000-token prompt in the engine
process, before any step; and the runner waits for the last step's tokens on the host when the batch changes (a prefill/decode switch), unless the
in-graph input reorder is usable; `VLLM_NEURON_HOST_TRACE` shows that wait as `materialize_ms`. Both need a device run to
judge.

### Layer trace: where two runs first differ

To find the first layer and stage where two device runs of the same prompt disagree (for example FP8 against BF16
global-layer KV), compare the logits of truncated models. The model forward is compiled and the runner returns only the
sampled logits, so the trace reads those: `VLLM_NEURON_ERGO_NUM_LAYERS=N` keeps the first N layers, and
`VLLM_NEURON_ERGO_LAST_LAYER_ATTN_ONLY=1` also skips the MLP of layer N-1. Final norm and LM head then read the hidden state
after the attention of layer N-1 (`attn`) or after the whole layer (`mlp`). Nothing changes with both variables unset.

With decode context parallelism the model needs a global layer, so N must be at least 4 on the real model (layer 3 is the
first global layer). Sliding-window layers keep BF16 KV in both FP8 and BF16 runs, so an FP8-against-BF16 sweep can first
differ at layer 3.

Start one server per (run, N, stage) with the usual command plus `--max-logprobs 20`, and query it:

```bash
python3 contrib/models/ergo/tools/layer_trace.py collect --url http://localhost:8000 --model ergo-l4 \
    --label fp8 --layers 4 --stage attn --out traces/fp8     # writes traces/fp8/L4_attn.json
```

`--stage attn` is for a server started with `VLLM_NEURON_ERGO_LAST_LAYER_ATTN_ONLY=1`, `--stage mlp` for one without it.
The default prompts are fixed token-id lists of 300, 1200 and 3000 tokens (inside the window, past it, and over a
second 2048-token prefill chunk), each asked for 4 greedy tokens: step 0 is the prefill's last position, steps 1 to 3 are decode
steps. Run the same command on the other configuration (`--out traces/bf16`), then:

```bash
python3 contrib/models/ergo/tools/layer_trace.py compare --a traces/bf16 --b traces/fp8 --threshold 0.02
```

The report has one line per (N, stage) point, in pipeline order, with the relative logit error of the prefill and decode
steps (`||a-b|| / ||a-mean(a)||` over the token ids both runs list), whether the top-1 token agrees, and the first point
above the threshold, with the case, the position and the prefill chunk it came from. Before reading a difference, run one
configuration twice at the same point (`--out traces/bf16b`) and compare the two: that is the noise floor of the device.
Steps after the first token mismatch are not compared, since their contexts differ. The tool sees only the last position
of each prompt per step, so the position resolution is the set of prompt lengths.

### HBM budget before a start, headroom check after it

`gpu_memory_utilization` fixes the KV pool but not the memory the compiled graphs, scratchpad and rings need, so a
configuration can pass the start-up probe and still fail while loading graphs (several `num_seqs` buckets x three
context buckets x the DSpark graphs) or on the first large decode. Two tools in `tools/` check this without guessing:

```bash
# On any machine, no device: per-core bytes by category and a fits / does-not-fit verdict with the margin.
python3 contrib/models/ergo/tools/hbm_budget.py --mem 0.78 --spec dspark \
    --additional-config '{"neuron_config": {"num_seqs_buckets": [32], "decode_context_length_buckets": [65536, 262144]}}'
python3 contrib/models/ergo/tools/hbm_budget.py --calibrate    # reproduce the logged starts it was built from

# On the box, after the server is ready: send the largest shapes and read the device memory.
python3 contrib/models/ergo/tools/hbm_headroom.py --url http://localhost:8000 --batch 32 --log /path/server.log
```

`hbm_budget.py` takes weights, the DSpark ring and the KV block count and "KV cache size" tokens from the serving
settings with the same rules the worker and vLLM use (they match the logged values of six past starts exactly), and
takes the compiled-graph cost from `tools/hbm_calibration.json`: the memory tables the runtime printed at three
allocation failures, averaged per graph (within about 3 % on those runs). A graph of a shape not seen in those
tables can cost more; treat a margin under 0.5 GiB as tight. `hbm_headroom.py` reads the driver's per-core counters
(or a neuron-monitor report) before and after a long prompt, a full batch, and a full batch with one long context,
and exits 1 when the fullest logical core has under 0.5 GiB free, a request fails, or the log shows an allocation error.
Update the calibration file when a new start prints a memory table.

The calibration file keeps one profile per build. `--profile NAME` selects one; without it the tool uses `bf16` (the
build of 2026-12-12) or `dspark`, as before. `--profile bf16-ec27f42` is fitted on one start of the build at ec27f42
(BF16 KV, 32 slots, MEM 0.82, 19 graphs): its model code is 685 MiB smaller, everything else the same, and it adds the
growth measured from "ready" to the largest shapes (0.317 GiB). One start fixes the total at 19 graphs and at
MEM 0.82 only: other graph counts are priced on the safe side (the output says so), and MEM moves the KV pool, which
the tool computes exactly, while every other term stays at its measured size, which no second start has tested.
The 0.5 GiB margin gate is unchanged.

### FP8 KV cache

FP8 KV has not been run on Trainium with Ergo; the tested configuration is BF16 (`--kv-cache-dtype auto`). The factory
accepts FP8 only on the global layers, with the sliding-window layers kept in BF16:
`--kv-cache-dtype fp8_e4m3 --kv-cache-dtype-skip-layers sliding_window` together with `"fp8_packed_kv": true` in
`neuron_config`. It refuses FP8 on all layers (no `--kv-cache-dtype-skip-layers sliding_window`) and FP8 without
`fp8_packed_kv`. With DCP the platform also refuses this flag with `--distributed-executor-backend uni`, with an explicit
`--cp-kv-cache-interleave-size`, with Model Runner V2 and with speculative decoding (DSpark runs with it when
`VLLM_NEURON_DSPARK_STACK=1`).

The FP8 global layers and the BF16 sliding layers use the same bytes of one buffer, and a compiled graph may not take
two mutated inputs of different dtypes over one storage object. The runner therefore binds each FP8 layer as a `uint8`
tensor over a second storage object of the same bytes (a DLPack alias), and the model bitcasts it to FP8 with a
same-width view; no graph bitcasts a cache between widths. `VLLM_NEURON_FP8_KV_CARRIER=bf16` selects the earlier BF16
carrier, which needs a width-changing bitcast of the cache and did not compile at 2,048 or more blocks on trn2. The
uint8 layout is checked on CPU only. Two things need a device: whether a neuron tensor can be aliased this way (the
runner stops with an error if not), and whether the compiled graph writes both inputs over the same bytes in place.
The second is a real risk: AOTAutograd merges same-dtype views of one base into a single input but cannot merge the
uint8 alias with the BF16 views, and a backend that writes each mutated input back as a whole tensor would lose one of
the two writes (CPU `aot_eager` does; see `test_whole_tensor_write_back_loses_a_write_when_two_inputs_overlap`). Run the
probe case `q5_alias_pair_u8_bf16` before serving. If it fails, `VLLM_NEURON_FP8_KV_CARRIER=separate` binds the FP8
layers to their own uint8 allocation so no two inputs overlap; it costs one extra buffer per FP8 layer that vLLM's block
budget does not count. An FP8 layer whose buffer no BF16 layer uses is bound directly, with no carrier.

### FP8 decode write switches

The decode step of an FP8 global layer writes the new K and V rows into the cache outside the attention kernel. These
variables select how. Each is read once at import (a compiled graph keeps the path of its trace), and each new switch is
off by default, so the default graph is the one that was already served.

| Environment variable | Default | Meaning |
|---|---|---|
| `VLLM_NEURON_ERGO_FP8_DECODE_ONE_PASS` | `1` | One gather and one scatter for the packed K write of a decode step, instead of two parity passes |
| `VLLM_NEURON_ERGO_FP8_DECODE_CLAMP` | `1` | Clamp the prescaled decode rows to the largest finite FP8 value before the cast |
| `VLLM_NEURON_ERGO_FP8_DECODE_CLAMP_NARROW` | `0` | `1` does that clamp without the float32 round trip: in the row dtype (BF16 / FP16 / FP32), or on the bytes of an FP8 row. Other dtypes or limits keep the float32 path. The written bytes are the same for every input except the sign bit of a NaN (see below). Only acts with `..._DECODE_CLAMP=1` |
| `VLLM_NEURON_ERGO_FP8_DECODE_HOIST_INDEX` | `0` | `1` builds the write indices of a decode step (blocks, heads, positions, live, odd, take) once per KV cache group and shares them across its FP8 global layers, instead of recomputing them in each layer. The first layer stores them in the group's metadata dict under `_ergo_decode_write_index`. Written bytes are unchanged. On CPU the write section is 44 graph ops per layer without it and 18 per layer with it (the first layer of a group still has 44) |
| `VLLM_NEURON_ERGO_FP8_DECODE_LANE_SCATTER` | `0` | `1` writes the decode K of a packed cache as one scatter of the new bytes into their lane (`k[block, head, pos // 2, :, pos % 2] = row`), replacing the gather of the stored slot, the select and the full-slot scatter. Needs `..._DECODE_ONE_PASS=1`; uint8-carrier and plain-FP8 caches only (the BF16 carrier keeps its word write). **Do not enable before the device microbench** (`tools/fp8_write_bench.py`): it writes single bytes at a stride of 2, which may lower to more and smaller DMA descriptors than the contiguous slot scatter it replaces |
| `VLLM_NEURON_ERGO_DIAG_SKIP_KV_WRITE` | `0` | **Timing experiments only; the output is wrong.** `1` skips the K and V cache writes of every global layer in decode, to measure what the write costs. The server refuses to start unless `VLLM_NEURON_ERGO_DIAG_ALLOW_WRONG_OUTPUT=1` is also set, and then logs a warning block at start. Never use a result of such a server for accuracy, quality or a benchmark claim |
| `VLLM_NEURON_ERGO_DIAG_ALLOW_WRONG_OUTPUT` | `0` | The permission `..._DIAG_SKIP_KV_WRITE` needs; alone it changes nothing |

Microbench of the write: `contrib/models/ergo/tools/fp8_write_bench.py` compiles and times only the decode write
of 16 global layers (BF16 two `index_put_`, the current FP8 one-pass write with clamp, each switch above, all three
together, and a no-write floor) at N = 1,024 and 7,200 blocks and batch 1, 8, 32 (200 timed iterations after the
warm-up), and prints a table and JSON. `--cpu` is a dry run on CPU (eager timings, not device numbers).
`NEURON_RT_VISIBLE_CORES=0 python contrib/models/ergo/tools/fp8_write_bench.py --json out.json` runs it on one
NeuronCore; that path has not been run yet, so there are no device numbers: **to be measured**.

| Option | Meaning |
|---|---|
| `--preset default` / `served` | Shapes. `default` is block 32 for FP8 and BF16 (what the bench always ran). `served` is the per-rank served shape: one KV head per rank, block 32 for FP8 and 16 for BF16, 10,295 and 17,492 blocks per core (the block-id counts of the shared-pool FP8 build and of the split pool at MEM 0.82), batch 1, 8, 32. The preset is printed in the output header and stored in the JSON (`meta.preset`, and `block_size` in every row). `--blocks` and `--batch` override the preset's lists |
| `--parts both k v` | Default `both`. `k` times the K write alone (`name@k`: the V cache is a stand-in whose `index_put_` does nothing), `v` the V write alone (`name@v`: the K write functions are no-ops). Needs `--cache plain_fp8` |
| `--no-check` | Skips the check every variant gets by default: two steps on fresh caches with a poisoned block 0 and dead rows (slot 0) among the live ones, compared with a plain-torch CPU reference. A row records `cpu_reference` (`ok`, mismatching K and V bytes in blocks above 0) and `block0` (`unchanged`, `slot0_only` = only the null slot moved, or `VIOLATION`; `null_slot_finite`). On a device the check costs one more compile per variant |
| `--cores N` | After the single-core measurement, starts N worker processes, worker i pinned to logical core i (`NEURON_RT_VISIBLE_CORES=i`, `NEURON_LOGICAL_NC_CONFIG=2`), all running the same variant at the same shape at the same time behind a start barrier, so the chip's HBM bandwidth is shared as in the full model. A second table gives every core's median and the max over cores beside the single-core median; the JSON rows get a `concurrent` block (`per_core_median_ms`, `max_median_ms`, `max_p90_ms`, `bytes_equal_all`). Default 1: one process, as before. The parent process never opens the device; a failing worker aborts the barrier and stops the run. With `--cpu` the workers are CPU processes, so the barrier and the aggregation run in the dry run too |
| `--compare-to old.json` | Reads an earlier JSON of this bench and prints, per variant and shape, the change in the median, the change net of the no-op row and the change in the max over cores; a warning says when the two runs used a different preset, layer count, cache or device. Stored in the JSON as `compare_to` |
| `--g2-delta-ms X` | The full-model G2 step-time difference (`--g2-variant` minus `--g2-baseline`, default `fp8_current` minus `bf16`). The bench prints its own difference for the same pair (the max over cores when `--cores` ran, else the single core) and the ratio bench/G2, with a note when it is off by more than 30%: the bench then misses something (overlap, contention, a different lowering) and is looked into before L0 is trusted to drop candidates. Stored in the JSON as `g2` |

Example for the day record: `python contrib/models/ergo/tools/fp8_write_bench.py --preset served --cores 8 --compare-to
yesterday.json --g2-delta-ms 1.8 --json today.json`. None of the device path (workers on real cores, the barrier on a
chip) has been run; the CPU dry run and its tests cover the barrier, the aggregation, the JSON fields, the comparison
and the ratio note.

Lane scatter and block 0: every byte of every block above 0 equals the one-pass write (also for two rows of one slot,
which the one-pass write does not support). The one-pass write leaves block 0 unchanged for padding and non-owned rows.
The lane scatter writes zero bytes from those rows to lane 0 of slot 0 of block 0, so that lane reads zero afterwards.
Block 0 is the null block that padding and non-owned rows point at, and zero is finite; a block 0 that was zero stays
zero. Whether a device kernel ever reads block 0 unmasked has not been checked. The CPU tests check the byte equality
above and this block-0 behaviour.

NaN with `..._CLAMP_NARROW=1`: a NaN row value stays NaN, but torch's BF16 clamp on CPU flips the sign of some NaN
patterns, so the cache byte can be `0xFF` where the float32 path writes `0x7F`. Both are the e4m3fn NaN, which every
reader treats alike. The CPU test compares the two as equal and asserts that every non-NaN input has identical bytes.
What the Neuron clamp does with the sign of a NaN has not been checked on a device.

#### Split KV pool (`VLLM_NEURON_KV_SPLIT_POOL=1`)

The carriers above exist because the four KV groups (three sliding-window, one global) share one pool of block ids, so
the FP8 and BF16 layers overlay the same bytes. With `VLLM_NEURON_KV_SPLIT_POOL=1` (off by default; with it off the
code path is the one described above) the pool is split instead, and no two layers of different dtypes share bytes:

- **Global pool, G ids:** the 16 FP8 global layers, `layer_stride = G` pages, bound directly as FP8 (no carrier, no
  second allocation, no extra bytes outside vLLM's budget).
- **Sliding pool, S ids:** the 48 BF16 sliding layers (three groups of 16, which still share bytes with each other and
  have one dtype), after the global range. G + S is the stock id count N, so the bytes are the stock bytes.
- A second block pool serves the sliding groups. A request that cannot get sliding blocks is not scheduled and the
  scheduler preempts, as it does for global blocks. The attention math is unchanged; only where the blocks live changes.
- **Capacity:** the global layers get N - S ids, the whole stock id count except the sliding share. The start-up log line `KV split pool:`
  prints G, S, the global token count (G x 32 x DCP 8), the maximum concurrency at the model length, and the sizing rule.
- **Sizing S:** `VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS` (default 4600). The rule is
  `S >= max_num_seqs x 102 + concurrent_prefills x 867`: 102 ids per decoding sequence (three groups, window 512 plus
  two) and 867 ids per prefill chunk in flight (three groups, chunk 4096 plus window). With 32 sequences and one prefill
  at a time that is 4,131; the default leaves 469 spare. If the scheduler runs more prompts' prefills at once, set
  `VLLM_NEURON_KV_SPLIT_CONCURRENT_PREFILLS` to that number and raise S by 867 each, taking the ids from G.
  The log warns when S is below the rule, and the server refuses to start if one maximum-length sequence does not fit
  either pool.
- **With host KV offloading:** the CPU offloading connector works with the split pool (no new switch: set
  `VLLM_NEURON_KV_SPLIT_POOL=1` and the offloading connector as usual). Both pools number their blocks from 0, so
  the connector names a sliding block `id + G` and a global block by its id; each rank turns the ids back before it
  copies, and a sliding group handed an id below G is refused. A host chunk is one block of one group, 128 KiB per
  rank in either pool, and the host regions of the two pools share memory, so the host tier is no larger than
  without the split. `evict_blocks` and the quarantine of blocks of a failed load take the same ids and act on the
  right pool. Covered: sync copy mode (with or without `batched_copy`), DCP above 1, one block per chunk.
  Refused at start-up: async copy mode, DCP 1, `blocks_per_chunk` above 1, `canonical_layout`, and any other connector.
  Leave `--cp-kv-cache-interleave-size` unset (the FP8 skip layers require it): with the split pool the runner accepts
  the default next to the connector, and the worker sets it to the block size.
- **Refused:** a connector other than the CPU offloading one (and the offloading cases above), Model Runner V2,
  speculative decoding (except DSpark with `VLLM_NEURON_DSPARK_STACK=1`), the stacked GK KV layout, non-FP8 KV, and FP8 without
  `--kv-cache-dtype-skip-layers sliding_window`. The prefix cache works across both pools. `take_events` reports the
  global pool only.
- **Compile cache:** the sliding id count is part of the compile-cache key when the flag is on, so a new S compiles
  again; with the flag off the keys are unchanged.

What CPU tests show with offloading (`test/unit/vllm/test_offloading_split_pool.py`, and `test_tiny_e2e_split_offload.py`
with `ERGO_E2E_SPLIT_OFFLOAD=1`): a store and a load of both pools are byte exact, equal ids in the two pools never
mix, reset and eviction act on the right pool, a failed load is computed again, and a prompt served from the host tier
gives the tokens of the cold run. Not shown: a run on the device.

Packed prefill in the real engine (`test/unit/test_tiny_e2e_prefill_pack.py`, run with `ERGO_E2E_PREFILL_PACK=1` and
`-m slow`): the tiny checkpoint, split FP8 pool, sync offload with batched copies, tail buckets, head rows, local routing,
flat and exact decode, `hit_first` and the two host-time switches, all on. Prompts of different lengths go in several at
once (one shorter than the tail bucket, one longer than a chunk, one sharing a prefix in HBM, some served from the host
after eviction) and the tokens are compared with the same prompts sent one at a time without packing. It also checks that
a chunk held pieces of more than one request, that the tail bucket and the full chunk were both used, and that every
model-call shape served was already seen in the warm-up. `ERGO_E2E_PREFILL_PACK_ASYNC=0` or `1` picks one scheduling
arm (default both; the async arm compares tokens only). The experts of this checkpoint are copies of one, so a router
tie that flips under rounding does not change the output; the rest of the compare allows a token flip only where the
top two logits of the unpacked run are within the measured logit noise. Not shown: a run on the device.

What CPU tests show (`test/unit/vllm/test_split_kv_pool.py`): the config layout and bytes, admission numbers on the real
KV cache manager, exhaustion and preemption, prefix hits, the runner binding (16 FP8 plus 16 BF16 buffers, one dtype per
storage, disjoint ranges), and that a compiled graph with 16 FP8 plus 16 BF16 mutable inputs is accepted. What they do
not show: the neuronx-cc compile of the new shapes, the HBM left at the chosen memory fraction, and speed.

### Admission that keeps prefixes alive (`waiting_order=hit_first`)

Off by default (`waiting_order=fcfs`). It is a scheduler option only: no compiled graph changes, so no compile-cache
key. Set it in `neuron_config`, with `VLLM_NEURON_WAITING_ORDER=hit_first`, or live in the scheduler control file
(`VLLM_NEURON_SCHEDULER_CONTROL_FILE`, line `waiting_order=hit_first`).

When a new prefill may start, the waiting requests that have not started are put in this order:

- Deepest cached prefix first. Both tiers count: the HBM prefix hit plus the host-tier hit past it (`peek_host_hit`).
  Equal depth: arrival order.
- `waiting_order_age_s` > 0 (existing option): a request that has waited that long goes before the others, and the aged
  requests keep the hit order among themselves. One that has waited twice as long goes first of all, oldest first, so a
  stream of later hits cannot hold a cold request back for ever.
- `waiting_skip_s` (new, default 600; `VLLM_NEURON_WAITING_SKIP_S`): if the KV cache has too few free blocks for the
  first request in the order, the next steps try the others, and the refused one is passed. After it has waited
  `waiting_skip_s` seconds nothing passes it: the prefill waits for blocks, as before. 0 means it is never passed.

The cached blocks of the request that starts next, and of the refused ones that others may pass, are moved to the
most-recently-used end of the free queue when the queue or the cache changes (for the same requests at most once a
second), so LRU eviction takes other blocks first. Their host-tier chunks are marked recently used in the same way. Nothing is held and the free count does not
change. Host chunks that a load has begun are already held by the host manager until the load ends.

A request's prefix lookup is kept until the cache contents change (a block is cached or evicted, the prefix cache is
reset, or a host chunk is stored or evicted), and then for 5 s at most: a loaded server changes its cache on nearly
every step, and one lookup walks all block hashes of the prompt. A request that has just arrived is looked up at once.

CPU tests: `test/unit/core/test_scheduler_hit_first.py` (real scheduler and KV cache manager) and the host-tier tests
at the end of `test/unit/vllm/test_offloading_dcp_scheduler.py`. Not shown by them: the effect on TTFT on a device.

### Nearly cached requests between the chunks of a long prompt (`prefill_pass_tokens`)

Off by default (0). Set it in `neuron_config`, with `VLLM_NEURON_PREFILL_PASS_TOKENS`, or live in the scheduler control
file. A scheduler option only: no compiled graph changes.

One prompt is prefilled at a time, so a prompt with hundreds of thousands of uncached tokens holds every prefill chunk for
minutes, and a request that has one chunk left to compute waits behind it. With `prefill_pass_tokens=N` a waiting request
with at most N uncached prompt tokens (prefix hits in HBM and in the host tier both count as cached) starts while the long
prompt is in progress. A batch still holds one prefill. The long prompt then gets as many chunks as it gave up before the
next request may pass, so it keeps at least half of the chunks. A request with a host-tier hit passes in two parts: its load
starts between two chunks, with nothing to compute, and its last chunk runs once the load is done. Decode turns are unchanged. Nothing passes when no seat is
free, or when the free KV blocks would not hold both the request and the rest of the long prompt.

CPU tests: `test/unit/core/test_scheduler_prefill_pass.py` (real scheduler and KV cache manager) and, through the engine,
`test/unit/test_tiny_e2e_prefill_pass.py`. Not shown by them: the effect on TTFT on a device.

## Compatibility Matrix

| Instance | Neuron SDK | vLLM / vllm-neuron | Python | Parallelism | Max context | KV cache | Status |
|---|---|---|---|---|---|---|---|
| `trn2.48xlarge` | 2.33 | 0.29.0 / 0.29.0.1.2.0 | 3.14 | TP=64, DCP=8, LNC=2 | 524,288 | BF16 | tested (accuracy and AgentX c1–c32) |
| `trn2.48xlarge` | 2.33 | 0.29.0 / 0.29.0.1.2.0 | 3.14 | other TP/DCP | – | – | untested |
| any | – | – | – | – | – | FP8 on all layers, or without `fp8_packed_kv` | refused by the factory |

All results below used the same image, `ami-0a26df1b2cb2612ec` (us-east-2, Neuron DLAMI with vLLM 0.29.0.1.2.0 and SDK
2.33.1): `neuronx-cc` 2.28.7631.0, `nki` 0.7.0, `torch` 2.13.0, `transformers` 5.17.0, Neuron driver 2.31.8.0,
Python 3.14.4.

## Accuracy

On 2026-12-09, greedy decoding, the configuration above, this folder's code.

| Check | Result |
|---|---|
| GSM8K, all 1,319 test questions, reasoning off / on | **93.9 %** / **97.0 %** |
| Passkey in a haystack of 32K, 129K and 403K tokens, at 10 / 50 / 90 % depth | 12 / 12 |
| Copy a 219-word passage out of 30K and 128K contexts | exact |
| Tokenizer and chat template vs the checkpoint's files | 0 / 307 mismatches |

GSM8K sends many requests at once, so which requests share a decode step, and with it the float rounding, changes from
run to run. An earlier run (2026-12-08, the code before it moved here) scored 94.0 % / 97.2 %; 99 % / 97 % of its answers
were the same text, and the scores differ by 2 questions each. Single requests (passkey, copy, short prompts) gave the same
text in both runs.

The model card publishes no GSM8K score, so these are not compared with a reference deployment.

## Performance

AgentX (`semianalysis_cc_traces_weka_062126`, 512K context, one hour per point), P90 interactivity in tokens per second per user
([c1–c16](../../../benchmarks/results/2026-12-05-ergo-agentx-baseline.md),
c24–c32 with the scheduler fix in [#9](https://github.com/Covex-Code/covex-neuron/pull/9)):

| Concurrency | c1 | c4 | c8 | c16 | c24 | c32 |
|---|---:|---:|---:|---:|---:|---:|
| P90 `tok/s/user`, decode buckets `[1, 8, 16, 32]` | 13.97 | 11.48 | 4.34 | 0.97 | 0.57 | 0.46 |
| P90 `tok/s/user`, decode buckets `[1, 2, 4, 8, 16, 32]` (this recipe) | **19.87** | **12.76** | not rerun | not rerun | not rerun | not rerun |

The first row ran on the code before it moved into this folder; the results files name the commits. The second row
ran on this folder at `96f0d9e` ([results](../../../benchmarks/results/2026-12-10-ergo-decode-buckets.md)): with one
to three subagents beside the main agent, decode steps run in a batch-2 or batch-4 graph instead of batch 8. GSM8K is
unchanged; the cost is ~20 more minutes of compile on a cold start.

Above 8 users the KV cache holds far fewer tokens than the traces reuse, so evicted prefixes are computed again; that, not the
kernels, limits c16–c32.

## Example Checkpoints

- [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo), revision `746d7568105afa62f08e88f7632cef007897e1be` (tested).

## Testing

CPU tests (no Neuron devices, no weights), from the repository root. `scripts/cpu-tests.sh` is the one entry point: it sets the
environment, runs the named groups (`ergo`, `fp8`, `sched`, `dspark`, `diag`, `offload`; `all` is the default) and prints one summary line per
group. `scripts/cpu-tests.sh --help` lists the groups and options.

```bash
scripts/cpu-tests.sh ergo fp8        # selected groups
scripts/cpu-tests.sh                 # all groups
scripts/cpu-tests.sh e2e             # the tiny end-to-end FP8 test (marker slow, minutes)
scripts/cpu-tests.sh lint            # ruff on the python files changed against origin/main
VLLM_NEURON_CPU_MODE=1 pytest contrib/models/ergo/test/unit -v   # plain pytest, same selection as the ergo group
```

The DSpark drafter's CPU tests (a plain-torch reference of vLLM's DSpark math, and speculative greedy decoding equal to plain
greedy decoding on a small model) are with the drafter, outside this folder:

```bash
VLLM_NEURON_CPU_MODE=1 pytest test/unit/model/test_dspark_drafter.py -v
```

Tests marked `slow` (the tiny end-to-end test `test_tiny_e2e_fp8.py`; its chunk 512 cases are xfail for now) and `device` (the
integration test below) are left out of the default pytest run; select them with `-m slow` or `-m device`.

`test_nki_sim_kernels.py` runs the real sliding-window and KV-parallel prefill kernels in the NKI CPU simulator against an
exact numpy reference (needs the `nki` package; skipped without it). Its served-size cases (DCP group of 8, several chunks)
take minutes and are marked `slow`; they are skipped unless `ERGO_RUN_SLOW=1` is set or `-m slow` is given. Two strict
`xfail` tests pin known kernel findings; their reasons are in the test file.

The integration test serves the real checkpoint with the configuration above on a `trn2.48xlarge` and checks answers, a passkey
and greedy determinism:

```bash
pip install -e contrib/models/ergo
ERGO_MODEL_PATH=/path/to/Ergo ERGO_TOKENIZER_PATH=/path/to/ergo-tok NEURON_SKIP_EFA_AFFINITY=1 \
    pytest contrib/models/ergo/test/integration/test_model.py -v -s --timeout=10800
```

### Golden records and the accuracy gate

[`tools/golden_record.py`](tools/golden_record.py) and [`tools/golden_gate.py`](tools/golden_gate.py) compare a candidate
server (FP8 KV, speculative decoding, a scheduler change) with the reference configuration (BF16 KV, official stack)
through the served OpenAI API only. They need no model code and no extra packages. Their stub-server tests are in
`test/unit/test_golden_gate.py` and run with the CPU tests above.

1. On the reference server, record a fixed prompt set (short, mid and long needle prompts up to the served maximum, a
   multi-turn conversation, three questions after one shared prefix). Each record holds the greedy continuation, the top-k
   logprobs and the margin (top-1 minus top-2 logprob) at every position, plus model, server settings, commit and date:

   ```bash
   python contrib/models/ergo/tools/golden_record.py --url http://localhost:8000 --model ergo \
       --out golden_bf16.jsonl --commit "$(git rev-parse HEAD)" --meta kv=bf16 --meta spec=off
   ```

2. On the candidate server, replay it:

   ```bash
   python contrib/models/ergo/tools/golden_gate.py --golden golden_bf16.jsonl --url http://localhost:8000 \
       --label fp8kv --out gate_fp8kv.json
   ```

   Teacher-forced: the candidate is sent prompt + golden continuation with `prompt_logprobs`, so its top-1 at every golden
   position is read with the golden prefix as context. A position is a flip when the candidate's top-1 differs from the
   golden token. Flips are counted by the golden margin: tier A (`--tier-a-margin`, default 1.5) must have none, tier B
   (`--tier-b-margin`, default 0.5) stays within `--tier-b-max-rate` / `--tier-b-max-flips`, tier C is reported only.
   Prompts above `--stepwise-above` tokens are checked at a few positions with `max_tokens=1` requests instead, because
   `prompt_logprobs` computes a vocabulary-wide row for every prompt token. A free-running greedy comparison reports the
   first divergence per prompt; one in tier A fails. Exit code 0 pass, 1 flips over budget, 2 error (unreachable server,
   malformed or short response, no tier-A position checked).

3. Calibrate the thresholds before trusting them. Whatever a correct BF16 engine flips is the noise floor. Gate a second
   BF16 run, and a BF16 run at another batch size (`--concurrency 4`), against the same golden file with `--report-only`,
   then `golden_gate.py --suggest-from run2.json run3.json` prints a tier-A margin 25 % above the largest flipped margin.
   Use that as `--tier-a-margin`, and set the tier-B budget from the highest tier-B flip rate seen there.
