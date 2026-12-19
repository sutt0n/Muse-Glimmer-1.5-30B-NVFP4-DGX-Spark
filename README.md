# Muse Glimmer 1.5 30B NVFP4 on one DGX Spark: vLLM, DFlash-2, 1M context, 9.6M-token KV pool

**Status: working day-0 recipe (2026-12-18).** Meta's Muse Glimmer 1.5 30B in NVFP4 with its DFlash-2 drafter on a
single NVIDIA DGX Spark (GB10, 121.6 GiB unified memory) in vLLM: the full 1,048,576-token context per request, a
**9.6M-token FP8 KV pool (9.17 full-length requests at once)**, up to 32 concurrent requests, image input, tool
calling and reasoning-effort control. Measured: **96 tok/s on code and 48 on prose for a single request, 805 tok/s total on code with 32 requests at
once, 0.29 s to the first token**, and a needle found in a 515K-token prompt.

Unofficial community recipe. Not affiliated with Meta, NVIDIA or the vLLM project. This repo has no weights: it pins
the exact image, PR file and checkpoint revisions, and gives the run, bench and prompting notes we used.

![Throughput from 1 to 32 concurrent requests](charts/concurrency.png)

![Throughput and first-token time by prompt type](charts/categories.png)

![KV cache pool and unified-memory budget](charts/kv_pool.png)

| | Running config (`./scripts/start.sh` defaults) |
|---|---|
| Hardware | One DGX Spark: GB10, 121.6 GiB unified memory, nothing else running |
| Weights | NVFP4 target 17.4 GB + DFlash-2 drafter 1.9 GB (Meta's checkpoints, unchanged) |
| Engine | vLLM nightly `bbeefbde` (arm64 image) + the PR #75696 model file mounted over it |
| Context per request | 1,048,576 tokens |
| KV pool | **9,616,180 tokens, FP8** (64.3 GiB, 9.17x a full 1M context; 9.49M-9.62M across boots) |
| Draft length | 15 tokens (Meta's value; beat 7 by 10% pooled, section 6) |
| Throughput, 1 stream | **tool calls 139 / SQL 104 / code 96 / math 91 / prose 48 tok/s** (suite medians, `low`); long `high` reasoning 78 |
| Throughput, 32 streams | **805 tok/s total on code** (32 per stream), 268 on prose (9.5 per stream); no errors from 1 to 32 |
| Time to first token | 0.29 s text, 0.42 s with tools, 0.82 s with a new image |
| Cold prefill | ~2,100 tok/s at 8K-33K, 1,749 at 103K, 910 at 515K |
| Long context | Needle found at 8K, 33K, 103K and 515K; a follow-up on the cached 103K prefix started in 0.54 s |
| Checks | 23 of 24 suite checks pass (the miss: `response_format` is not enforced) |
| Boot | ~9.5 min the first time, ~4 min after that |

For the other platform, see [Muse-Glimmer-1.5-30B-2x-RTX3090](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-2x-RTX3090)
(llama.cpp, INT4 GGUF, with a full measured prompting guide).

## 1. The model

- **Muse Glimmer 1.5 30B** by Meta (released 2026-12-18, Apache 2.0, with Meta's usage policy). Dense 30B, text +
  image + video in, text out. Tool calling. Reasoning is always on; `reasoning_effort` = `low`, `medium`, `high`,
  `xhigh` (default `xhigh`). Native context 1,048,576 tokens.
- From `config.json`: 52 layers, hidden 6656, FFN 19968, 32 query heads, **2 KV heads**, head dim 128,
  vocab 202,048, final logit soft-cap 20. **13 global attention layers** (every 4th) and **39 sliding-window
  layers (window 2,048)**. That is why the KV cache is so small per token.
- Checkpoint: [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
  (ModelOpt `MIXED_PRECISION`: NVFP4 W4A4 MLPs, W4A16 NVFP4 attention / embeddings / `lm_head`, MXFP8 vision
  tower; 17.4 GB) and the DFlash-2 drafter
  [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
  (`DFlash2DraftModel`, 5 layers, W4A16 NVFP4, 1.9 GB). Tested revisions: `10be8b0a` and `29586efd`.

## 2. Hardware and software (as tested)

| Item | Value |
|---|---|
| System | One NVIDIA DGX Spark: GB10 (sm_121), 121.6 GiB unified memory, arm64 |
| OS / driver | Ubuntu 24.04.5 LTS, kernel 7.0.0-1025-nvidia, driver 580.178.04 (CUDA 13.0) |
| Engine image | `vllm/vllm-openai:nightly-bbeefbde4d0914d96e92674cce4458e0bcce4b22` (arm64, digest `sha256:2abda28d50bf84be954eb207cbe0f0bae70579b7c457761cdf0b4131b86e0c1e`): vLLM 0.36.0rc1.dev355+gbbeefbde4, Python 3.14, torch 2.14.0+cu132, CUDA 13.2.1, FlashInfer 0.7.7 with `flashinfer-cubin` and the sm121a JIT cache |
| Model code | `overlay/vllm/muse_glimmer.py` = the single file changed by vLLM [PR #75696](https://github.com/vllm-project/vllm/pull/75696) at head `9a768a06` (open draft when we tested), bind-mounted over the image's copy |
| Other services | None. The model had the Spark to itself for every number here |

Why the overlay is enough: the nightly is built from vLLM main `bbeefbde`, 96 commits after the PR's merge base
`0baddc70`; none of them touch `muse_glimmer.py`, and the image's copy of that file is byte-identical to the PR base.
Mounting the PR-head file therefore reproduces the PR exactly. The PR is pure Python (1.5 `ij` image position
encoding, ModelOpt-quantized vision encoder and 4-bit embeddings, 1.5 video), nothing to compile. Everything else the
model needs is already in the nightly: `MuseGlimmerForConditionalGeneration`, `DFlash2DraftModel`, ModelOpt
`MIXED_PRECISION` / `NVFP4` / `W4A16_NVFP4` / `MXFP8`, and the `muse_glimmer` tool and reasoning parsers.
sha256 of the overlay file: `011a7fa301754b0cea34303bbaa6b7f8db51ff57fb0347f6845646f2f650d963`.

## 3. Download

```bash
git clone https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark.git
cd Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark
docker pull vllm/vllm-openai:nightly-bbeefbde4d0914d96e92674cce4458e0bcce4b22     # ~28 GB
MODELS=$HOME/models/muse-glimmer-1.5 ./tools/download.sh   # both repos at the tested revisions + sha256 check
```

`tools/download.sh` runs `hf download` with `HF_HUB_DISABLE_XET=1 --max-workers 2`, which keeps the downloader's
memory small (useful if the Spark is already serving something), then `tools/verify_download.sh` checks every file's
size and every LFS file's sha256 against `tools/expect_*.txt`.

## 4. Run

```bash
MODELS=$HOME/models/muse-glimmer-1.5 ./scripts/start.sh   # vLLM, waits until ready (~9-10 min on a cold cache)
./scripts/smoke.sh                                         # model list, one reasoning answer with tok/s, one tool call
./scripts/stop.sh
```

The API is OpenAI-compatible on port 8806, model id `muse-glimmer-1.5-30b`. Nothing else should be using the GPU:
`start.sh` refuses to start unless `MEM_FRAC` of the total plus 6 GB is free.

Knobs (environment variables, defaults = what we benchmarked):

| Variable | Default | What it does |
|---|---|---|
| `MODELS` | `$HOME/models/muse-glimmer-1.5` | Folder with `NVFP4/` and `NVFP4-assistant/` |
| `MEM_FRAC` | `0.80` | `--gpu-memory-utilization`: share of the 121.6 GiB unified memory vLLM may take. The KV pool is whatever is left after weights, activations and graphs. Do not go above 0.80 on a Spark: the OS and page cache live in the same memory |
| `KV` | `fp8` | `--kv-cache-dtype`. `fp8` gives the ~9.6M-token pool; `auto` (BF16) gives roughly half |
| `SPEC_K` | `15` | DFlash-2 `num_speculative_tokens` (Meta's value is 15; section 6 compares 15 and 7) |
| `SPEC` | `1` | `0` turns the drafter off |
| `MAX_LEN` | `1048576` | `--max-model-len`, the per-request limit (native context) |
| `MAX_SEQS` | `32` | `--max-num-seqs`, concurrent requests |
| `MAX_BATCHED` | `8192` | `--max-num-batched-tokens`, the prefill chunk |
| `HOST` / `PORT` | `0.0.0.0` / `8806` | Bind address. Put it behind your own network controls; there is no API key |
| `CACHE_DIR` | `./cache` | Mounted as `/root/.cache`: torch.compile, Triton and FlashInfer JIT caches survive restarts |

The exact container `start.sh` runs (default settings):

```bash
docker run -d --name muse-glimmer --gpus all --ipc=host --network host \
  --ulimit memlock=-1 --ulimit stack=67108864 --restart no \
  -v $HOME/models/muse-glimmer-1.5/NVFP4:/models/NVFP4:ro \
  -v $HOME/models/muse-glimmer-1.5/NVFP4-assistant:/models/NVFP4-assistant:ro \
  -v $PWD/cache:/root/.cache \
  -v $PWD/overlay/vllm/muse_glimmer.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/models/muse_glimmer.py:ro \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_CACHE_ROOT=/root/.cache/vllm-k15 \
  --entrypoint vllm vllm/vllm-openai:nightly-bbeefbde4d0914d96e92674cce4458e0bcce4b22 \
  serve /models/NVFP4 \
    --served-model-name muse-glimmer-1.5-30b --host 0.0.0.0 --port 8806 \
    --kv-cache-dtype fp8 --gpu-memory-utilization 0.80 \
    --max-model-len 1048576 --max-num-seqs 32 --max-num-batched-tokens 8192 \
    --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
    --generation-config auto \
    --speculative-config '{"method": "dflash", "model": "/models/NVFP4-assistant", "num_speculative_tokens": 15}'
```

| Flag | Why |
|---|---|
| `VLLM_CACHE_ROOT=.../vllm-k15` | One torch.compile cache per draft length (section 6 explains why) |
| overlay mount | Replaces the image's `muse_glimmer.py` with the PR #75696 version (1.5 image position encoding, quantized vision encoder and embeddings, 1.5 video). The image's own copy predates these 1.5 changes; we did not try serving without the overlay |
| `--kv-cache-dtype fp8` | FP8 (e4m3) KV with scale 1.0 (the checkpoint ships no KV scales; vLLM warns about this). Doubles the pool versus BF16 |
| `--gpu-memory-utilization 0.80` | Leaves ~24 GiB of the unified memory to the OS; `MemAvailable` stayed at 20.2 GB or more through every test |
| `--max-model-len 1048576` | Full native context per request |
| `--max-num-seqs 32` | Up to 32 requests decode together (the C32 point in section 8) |
| `--max-num-batched-tokens 8192` | Prefill in 8K chunks, so a long prompt does not stall the other streams for long |
| `--tool-call-parser muse_glimmer --enable-auto-tool-choice` | OpenAI-style `tool_calls` |
| `--reasoning-parser muse_glimmer` | Splits the model's reasoning into `message.reasoning`, the answer into `message.content` |
| `--generation-config auto` | Uses the checkpoint's sampling defaults: temperature 1.0, top_p 0.95, top_k 64 (Meta's recommendation) |
| `--speculative-config ... dflash ...` | DFlash-2 block drafter, 15 draft tokens per step |

Boot time: **~9.5 minutes the first time** (FlashInfer autotune 146 s and CUDA graph capture 148 s, which JIT-builds
the spec-decode attention kernels; torch.compile 26 s; profiling), **~4 minutes after that** (228 s on our last boot:
autotune 4 s, graphs 14 s, compile from cache), because `cache/` keeps the FlashInfer, Triton and torch.compile
artifacts.

Weights: `Model loading took 18.48 GiB`. On the running boot vLLM reports 24.7 GiB for weights plus runtime
and 8.3 GiB peak activations; the CUDA graphs fit in memory it had already reserved (it logs -2.35 GiB for them).

## 5. Memory and the KV pool

| Item | Value (running config) |
|---|---|
| Unified memory | 121.6 GiB, shared by the GPU, the OS and everything else on the box |
| vLLM cap (`MEM_FRAC=0.80`) | 97.3 GiB |
| Weights + runtime | 24.7 GiB (`Model loading took 18.48 GiB` for target + drafter; the rest is CUDA context and non-torch memory) |
| Peak activations | 8.3 GiB (prefill chunk 8,192 tokens) |
| KV cache | **64.3 GiB = 9,616,180 tokens** (FP8), "maximum concurrency for 1,048,576 tokens per request: 9.17x" |
| Left for the OS | ~24 GiB; `MemAvailable` never went below 20.2 GB during the benchmarks below (sampled every 2 s) |

- **Why the pool is so big for a 30B model:** 2 KV heads and only 13 of the 52 layers keep the whole context. FP8 KV
  for a global layer is 2 heads x 128 dims x (K + V) = 512 bytes per token, so the 13 global layers cost 6.5 KiB per
  token. The 39 sliding-window layers only ever hold the last 2,048 tokens of each request.
- **The pool moves a little between boots:** 9,488,224 tokens on the first boot, 9,577,959 at `SPEC_K=7`, 9,616,180 on
  the running boot. vLLM sizes it from the memory it measures after warmup and graph capture.
- **FP8 KV is uncalibrated:** the checkpoint ships no KV scales, so vLLM uses scale 1.0 and says so in the log. All the
  pass/fail checks below ran on FP8 KV, including the long-context needles. `KV=auto` (BF16) halves the bytes per
  token and so roughly halves the pool; we did not benchmark it.
- **More is possible, on purpose not taken:** vLLM's log suggests `--kv-cache-memory` of ~81 GiB to "fully utilize"
  memory. On a Spark that memory is also the OS's, so we stop at `MEM_FRAC=0.80`.
- Meta's 4-bit KV option (`--kv-cache-dtype nvfp4_swa_fp8`, needs `flashinfer-cubin`) was not tested on GB10.

## 6. DFlash-2 draft length: 15 vs 7

![DFlash-2 draft length](charts/drafter.png)

Meta ships the drafter with `num_speculative_tokens` 15. Per-token acceptance at 15 looks low (about 24% on code and
prose), so we tested a shorter draft. Same prompts, 3 runs each with fixed seeds, Meta's sampling, one request at a
time, a quiet server (`bench/drafter.py`):

| Draft tokens (`SPEC_K`) | Code tok/s | Prose tok/s | Reasoning (`high`) tok/s | All requests pooled | Acceptance per drafted token (code / prose / reasoning) | Tokens per target pass (code / prose / reasoning) |
|---|---|---|---|---|---|---|
| **15** (default) | 61.2 | 53.5 | 78.0 | 57.6 | 24% / 24% / 37% | 4.63 / 4.54 / 6.56 |
| **7** | 59.1 | 49.8 | 58.5 | 52.3 | 51% / 42% / 57% | 4.56 / 3.90 / 5.01 |

Throughput columns are medians over 6 code requests (an LRU cache with tests at `low`, an n-th prime function at `high`), 6 prose requests (the 350-word TCP explanation, a 300-word story, both `low`) and 3 reasoning requests (an inclusion-exclusion math problem at `high`). Raw runs: `results/drafter_k15.json`, `results/drafter_k7.json`.

- **15 is faster.** At 7, per-token acceptance roughly doubles, but each target pass emits fewer tokens (4.35 vs 4.92
  on average) while a pass is barely cheaper on GB10 (83 ms vs 85 ms), so throughput drops: pooled over every
  request, **57.6 tok/s at 15 vs 52.3 at 7**. Long reasoning loses the most (78 vs 58.5 tok/s); code is a tie.
- **Acceptance rate is the wrong thing to tune for.** What sets throughput is tokens per target pass (accepted + 1)
  times passes per second. At 15 the drafter still lands 4.5 to 6.6 tokens per pass.
- **4 was not run.** A 4-token draft emits at most 5 tokens per pass (15 averages 4.9), and cutting the draft from 15
  to 7 only made a pass 2.5% cheaper, so 4 has no room to win here. Drafter off (`SPEC=0`) was not measured either.
- Run-to-run spread is large at temperature 1.0 (the same prose prompt ran at 33 and 72 tok/s), which is why the table
  uses medians and the pooled figure.
- Across all traffic on the running server (suite, quirks, long context, sweep), acceptance by draft position was 74% for the 1st drafted token, 55% for the 2nd, 41% for the 3rd and 33% for the 4th, then a slow tail: 21% at the
8th and 13% at the 15th (32,578 target passes, `vllm:spec_decode_num_accepted_tokens_per_pos_total`). Positions 8 to
15 together added 1.34 tokens per pass on this traffic, out of 5.12 per pass in total. That tail is what a 7-token
draft gives up.
- **Changing `SPEC_K` needs its own compile cache.** vLLM's torch.compile cache key does not include the draft length:
  booting `SPEC_K=7` on a cache built at 15 failed in the DFlash-2 candidate selector with
  `AssertionError: ... expected size 7==15` (`results/k7_stale_compile_cache_failure.txt`). `start.sh` now sets
  `VLLM_CACHE_ROOT` per draft length, so each one compiles once and reuses its own cache.

## 7. Prompt suite

`bench/suite.py`, one request at a time, Meta's sampling, streaming. Throughput = all completion tokens (reasoning
included) divided by first-to-last token time. Every answer is checked: code runs against unit tests, SQL runs on an
in-memory SQLite database and must match a reference query, JSON must parse with the right values, tool calls must
name the right tool with the right arguments, vision answers must contain the right counts and totals.

| Category | Checks passed | Throughput (tok/s, median) | Time to first token (median) | Completion tokens (median) | Draft acceptance (median) |
|---|---|---|---|---|---|
| Code | 3/3 | 95.8 | 0.29 s | 214 | 46% |
| Prose | 3/3 | 47.5 | 0.29 s | 1,014 | 20% |
| Math | 3/3 | 91.2 | 0.29 s | 219 | 43% |
| JSON | 2/3 | 90.4 | 0.29 s | 155 | 43% |
| Narrative | 3/3 | 46.0 | 0.29 s | 728 | 19% |
| SQL | 3/3 | 104.0 | 0.31 s | 190 | 50% |
| Tool call | 3/3 | 138.6 | 0.42 s | 96 | 64% |
| Vision | 3/3 | 118.2 | 0.82 s | 294 | 57% |
| **All** | **23/24** | | | | |

<details><summary>Every prompt</summary>

| Category | Prompt | Effort | Result | Check | TTFT | Throughput (tok/s) | Completion tokens |
|---|---|---|---|---|---|---|---|
| Code | merge_intervals | low | pass | unit tests pass | 0.28 s | 95.8 | 239 |
| Code | lru_cache | low | pass | unit tests pass | 0.29 s | 92.6 | 214 |
| Code | roman_to_int | low | pass | unit tests pass | 0.29 s | 143.1 | 148 |
| Prose | tcp_350w | low | pass | 325 words | 0.29 s | 47.5 | 1,014 |
| Prose | product_150w | low | pass | 164 words | 0.29 s | 64.7 | 1,117 |
| Prose | three_bullets | low | pass | 3 bullets only | 0.29 s | 35.4 | 158 |
| Math | count_3_or_5 | low | pass | ANSWER 401 | 0.29 s | 91.2 | 219 |
| Math | train_arrival | low | pass | ANSWER 13:25 | 0.28 s | 102.6 | 150 |
| Math | count_6_15_35 (medium) | medium | pass | ANSWER 881 | 0.29 s | 78.6 | 866 |
| JSON | json_schema order | low | **fail** | not JSON: came back as a Markdown list | 1.11 s | 90.4 | 271 |
| JSON | json_object person | low | pass | parses, values right | 0.29 s | 136.9 | 71 |
| JSON | prompt-only JSON array | low | pass | parses: ['Jupiter', 'Saturn', 'Uranus'] | 0.29 s | 58.3 | 155 |
| Narrative | story_300w | low | pass | 309 words | 0.29 s | 52.6 | 1,862 |
| Narrative | continue_200w | low | pass | 236 words | 0.28 s | 39.8 | 728 |
| Narrative | poem_4_lines | low | pass | 4 lines | 0.29 s | 46.0 | 150 |
| SQL | revenue_by_city | low | pass | valid SQL, result matches | 0.30 s | 85.3 | 190 |
| SQL | repeat_buyers_2026 | low | pass | valid SQL, result matches | 0.31 s | 104.0 | 205 |
| SQL | top_product_units | low | pass | valid SQL, result matches | 0.31 s | 120.3 | 114 |
| Tool call | single get_weather | low | pass | [["get_weather", {"city": "Atlanta", "unit": "f"}]] | 0.42 s | 138.6 | 96 |
| Tool call | pick calculator of 5 | low | pass | [["calculator", {"expression": "48213 * 977"}]] | 0.42 s | 134.7 | 82 |
| Tool call | parallel 3 cities | low | pass | [["get_weather", {"city": "Atlanta", "unit": "f"}], ["get_weather", {"city": "Ch | 0.29 s | 157.2 | 216 |
| Vision | count shapes | low | pass | red circles=7, blue squares=4, green triangles=2 | 0.94 s | 78.5 | 189 |
| Vision | receipt to JSON | low | pass | total 203.09, 4 items | 0.82 s | 122.3 | 357 |
| Vision | receipt math check | low | pass | subtotal + tax numbers present | 0.29 s | 118.2 | 294 |

</details>

- **23 of 24 checks pass.** The one miss is the request that relied on `response_format: json_schema` alone (the
  prompt never asked for JSON): it came back as a Markdown list, because structured outputs are not enforced on this
  build (section 10). Every request that asked for JSON in the prompt passed.
- **Throughput follows how predictable the output is.** Tool calls (135-157 tok/s), SQL (85-120), code (93-143),
  vision answers (79-122) and math (79-103) run fast because the drafter lands 43-64% of its tokens (category medians). Prose and
  narrative run at 35-65 tok/s with ~20% acceptance: the drafter guesses free text far less often.
- **Time to first token** is 0.28-0.31 s for text, 0.42 s with tool schemas in the prompt (0.29 s once that prefix is cached), 0.8-0.9 s for a new image.
  The receipt follow-up question reused the cached image prefix (768 tokens) and started in 0.29 s.
- Completion tokens include the reasoning (the model always reasons first); at `low` that is a few dozen to a few
  hundred tokens for these prompts, more for open-ended writing.

## 8. Concurrency: 1 to 32 streams

`bench/sweep.py`: for each level N, N workers send requests back to back for 30 s (unique tag at the start of every
prompt, so nothing reuses another request's cache; at C1 at least 3 requests, at C2-C4 at least 2). Code = an LRU
cache class plus 5 pytest tests, prose = a 350-word explanation of TCP congestion control; both `reasoning_effort`
`low`, `max_tokens` 2,048. "Total (steady)" counts server generation tokens while all N streams are busy; "whole run"
also includes the tail where the last requests finish alone.

| Workload | Concurrent | Requests | Total tok/s (steady) | Total tok/s (whole run) | Per stream tok/s (median / slowest) | TTFT median / p90 | Draft acceptance | Errors |
|---|---|---|---|---|---|---|---|---|
| Code | 1 | 6 | **100.2** | 103.9 | 114.0 / 92.8 | 0.29 / 0.29 s | 55% | 0 |
| Code | 2 | 10 | **160.1** | 166.6 | 97.0 / 71.1 | 0.39 / 0.39 s | 47% | 0 |
| Code | 4 | 22 | **348.0** | 302.1 | 89.2 / 70.7 | 0.42 / 0.54 s | 49% | 0 |
| Code | 8 | 33 | **531.8** | 467.6 | 78.6 / 48.7 | 0.57 / 0.81 s | 51% | 0 |
| Code | 16 | 47 | **722.4** | 643.7 | 52.0 / 37.6 | 0.84 / 1.47 s | 51% | 0 |
| Code | 32 | 61 | **804.9** | 751.5 | 32.2 / 20.9 | 3.72 / 3.73 s | 52% | 0 |
| Prose | 1 | 3 | **33.8** | 32.7 | 32.3 / 32.3 | 0.29 / 0.29 s | 12% | 0 |
| Prose | 2 | 4 | **63.1** | 62.1 | 31.2 / 31.1 | 0.39 / 0.41 s | 12% | 0 |
| Prose | 4 | 8 | **133.6** | 115.7 | 29.4 / 27.6 | 0.43 / 0.53 s | 14% | 0 |
| Prose | 8 | 11 | **202.9** | 171.8 | 24.4 / 22.1 | 0.79 / 0.80 s | 15% | 0 |
| Prose | 16 | 16 | **238.9** | 223.5 | 15.9 / 15.1 | 1.40 / 1.40 s | 12% | 0 |
| Prose | 32 | 32 | **267.7** | 271.9 | 9.5 / 8.0 | 3.14 / 3.15 s | 12% | 0 |

- **No errors and no preemptions at any level**, and no other traffic on the server during the sweep.
- **Code scales 8x from 1 to 32 requests** (100 to 805 tok/s total) and prose 7.9x (34 to 268). Most of the gain comes
  by 16: going from 16 to 32 adds 11% on code and 12% on prose while per-stream speed drops by about 40%.
- **Time to first token stays under 1.5 s up to 16 requests**, then jumps to 3-4 s at 32. For interactive agents,
  16 at once is the comfortable ceiling; 32 is for batch work.
- **Draft acceptance does not drop under load** (code 47-55%, prose 11-15% at every level), so the drafter keeps
  paying off at high concurrency on this box.
- The sweep's prose prompt (a 350-word TCP explanation) is one of the hardest for the drafter: 32-37 tok/s single
  stream with 12-14% acceptance, here and in the drafter test. The suite's prose median (48 tok/s) covers easier
  prompts too.

## 9. Long context

![Long prompts: prefill and first-token time](charts/long_context.png)

A unique filler document with a 6-digit "vault code" hidden a third of the way in and a room name two thirds in; a
random tag at the start makes every prompt cold. Then the same document again with a different question, to show the
prefix cache. One request at a time.

| Prompt | Prompt tokens | Reused from cache | Time to first token | Prefill (tok/s) | Needle | Throughput after (tok/s) |
|---|---|---|---|---|---|---|
| 8K fresh | 8,446 | 0 | 4.0 s | 2,126 | found | 54.8 |
| 32K fresh | 33,127 | 0 | 16.1 s | 2,063 | found | 52.1 |
| 100K fresh | 103,060 | 0 | 58.9 s | 1,749 | found | 38.1 |
| 100K follow-up (cached prefix) | 103,060 | 102,912 | 0.5 s | cache replay, not a prefill rate | found | 58.8 |
| 500K fresh | 514,610 | 0 | 565.8 s | 910 | found | 27.1 |

- **The needle was found at every length**, up to a 514,610-token prompt, on FP8 KV.
- **Cold prefill:** about 2,100 tok/s up to 33K tokens, 1,749 at 103K and 910 at 515K. The 13 global-attention
  layers cost more per token the deeper the context, so a 515K prompt takes 9.4 minutes to the first token. We did
  not run a full 1,048,576-token prompt; at the 515K rate it would take at least 19 minutes.
- **Prefix cache works across requests:** the follow-up question on the same 103K document reused 102,912 cached
  tokens and started in 0.54 s instead of 58.9 s. This is the agent pattern (long system prompt + history, new turn
  at the end), and it is where this setup shines.
- Decoding slows with depth: 55 tok/s after the 8K prompt, 38 after 103K, 27 after 515K (short answers, about 35-40
  tokens each, so treat these as rough).

## 10. Using it: Muse quirks and prompting notes

OpenAI-compatible: `http://<host>:8806/v1`, model id `muse-glimmer-1.5-30b`. The answer is in `message.content`, the
model's reasoning in `message.reasoning`.

```bash
curl http://localhost:8806/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "muse-glimmer-1.5-30b",
  "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
  "reasoning_effort": "low", "max_tokens": 4096}'
```

Measured on this server with `bench/quirks.py` (one request each, raw output in `results/quirks.json`):

| Request option | What happened |
|---|---|
| `reasoning_effort: "low"` | 91 tokens, 1.8 s for "What is 17 * 23?" |
| no `reasoning_effort` | Default is the longest setting: 628 tokens, 12.7 s for the same question |
| `"none"` or `"minimal"` | HTTP 400 `Unsupported reasoning_effort ... Expected one of: low, medium, high, xhigh` |
| `"LOW"` (wrong case) | HTTP 400 (validation error) |
| `chat_template_kwargs: {"enable_thinking": false}` | Ignored: it still reasons. There is no off switch, use `low` |
| `max_tokens: 128`, effort unset | `content` empty, `finish_reason: "length"`: the reasoning used every token |
| `max_tokens: 512`, effort `low` | Fine (345 tokens) |
| `tool_choice: "none"` with `tools` | HTTP 200, but the model still writes a tool call and its raw markup lands in `content` (`<|start|>assistant to=get_weather...`). Remove `tools` instead |
| `tool_choice` naming a function | Not enforced: asked for `get_time`, got `get_weather` |
| `tool_choice: "required"` | Not enforced: "Say hi." answered `Hi!` with no tool call |
| `response_format: json_object` | Not enforced: valid JSON, but wrapped in a ```` ```json ```` fence |
| `response_format: json_schema` (strict) | Not enforced: the answer ignored the schema's types and required keys; in the suite the same request came back as a Markdown list |
| vLLM `structured_outputs: {"json": ...}` | Not enforced either (fenced JSON, schema ignored) |

Practical rules:

1. **Always set `reasoning_effort`** (`low` for chat, tools and extraction; `high` or `xhigh` for hard code and agent
   work, as Meta recommends) and **budget `max_tokens` for the reasoning**: at least 2,048 at `low`, 4,096 at
   `medium`, 8,192 or more at `high` / `xhigh`.
2. **For JSON, ask in the prompt** ("Reply with ONLY a JSON object ...") and parse defensively (strip a code fence).
   Every suite request that asked for JSON in the prompt passed its check; the one that relied on `response_format`
   alone came back as a Markdown list.
3. **For tools, send only the tools you want available** and leave `tool_choice` at `auto`. Auto tool calling was
   reliable: the right tool with the right arguments every time, and parallel calls for "Atlanta, Chicago and Miami".
4. **Sampling:** the server applies Meta's defaults (temperature 1.0, top_p 0.95, top_k 64) through
   `--generation-config auto`; you do not need to send them.
5. Images: send them as `image_url` data URLs in the user message. A 900 x 620 receipt and a 900 x 600 diagram took
   0.8-0.9 s to first token.

The model's behavior does not depend on the engine, so the measured prompting guide from our llama.cpp recipe applies
here too: [PROMPTING.md](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-2x-RTX3090/blob/main/PROMPTING.md)
(reasoning effort matrix, system prompts, tool calling, vision, temperature, stop strings).

## 11. Known issues

- **Both engine PRs were open drafts when we tested.** vLLM [PR #75696](https://github.com/vllm-project/vllm/pull/75696) is
  pinned here at head `9a768a06` via the overlay file; the merged version may differ. Same for SGLang PR #59492.
- **Structured outputs are not enforced** on this build with the `muse_glimmer` reasoning parser and DFlash-2 on:
  `response_format` (`json_object` and strict `json_schema`) and vLLM's `structured_outputs` all returned output that
  breaks the constraint (code fences, wrong types, missing keys, or a Markdown list). Ask for JSON in the prompt.
- **`tool_choice` other than `auto` is not enforced.** A named function and `"required"` are ignored; `"none"` returns
  HTTP 200 with the model's raw tool-call markup in `content`. Remove `tools` instead of using `"none"`.
- **`usage.completion_tokens_details.reasoning_tokens` is always 0**, even when the model reasoned for hundreds of
  tokens. `completion_tokens` does include the reasoning; if you need the split, count `message.reasoning` yourself.
- **FP8 KV runs with scale 1.0** (the checkpoint has no KV scales). Every check in this README passed on it, but we did
  not compare quality against BF16 KV.
- **A warm compile cache from another draft length breaks the boot** (`AssertionError ... expected size 7==15`).
  `start.sh` keeps one cache per `SPEC_K`; if you write your own `docker run`, do the same or clear
  `cache/vllm*` when you change `num_speculative_tokens`.
- **Boot is slow:** ~9.5 min the first time, ~4 min after that. `/v1/models` refuses connections until it is ready.
- **Not tested here:** video input, Meta's 4-bit KV (`nvfp4_swa_fp8`), BF16 KV (`KV=auto`), drafter off (`SPEC=0`),
  `SPEC_K=4`, serving with the SGLang image (only its config was checked), and any second model or service sharing
  the Spark.
- **Single box, temperature 1.0:** every number is from one DGX Spark. Sampling at 1.0 makes throughput vary a lot
  between runs of the same prompt (one prose prompt ran at 33 and at 72 tok/s), because the drafter's luck changes
  with the text. Use the medians and pooled numbers, not single runs.
- **No authentication.** `start.sh` binds to `0.0.0.0:8806` with no API key; keep it on a private network or set
  `HOST`.

## 12. SGLang fallback (config-checked, not benchmarked)

`./scripts/start.sh sglang` runs Meta's SGLang command in `lmsysorg/sglang:dev-cu13-muse-glimmer-15` (arm64, digest
`sha256:b3bf08e765265b5e5e49a33d1f04e3d335a04dc5b46076f66043c7ab0383e587`), the image SGLang's CI built from
[PR #59492](https://github.com/sgl-project/sglang/pull/59492) head `871b8b40` (open draft when we pulled it; all 11
PR files in the image match that head):

```
python3 -m sglang.launch_server --model-path /models/NVFP4 --served-model-name muse-glimmer-1.5-30b \
  --kv-cache-dtype bf16 --mem-fraction-static 0.80 --context-length 1048576 --max-running-requests 32 \
  --tool-call-parser muse --reasoning-parser muse \
  --speculative-algorithm DFLASH --speculative-draft-model-path /models/NVFP4-assistant \
  --speculative-draft-model-quantization modelopt_fp4 --speculative-draft-kv-cache-dtype bf16 \
  --speculative-num-draft-tokens 16
```

On this Spark we only checked that the image's code equals the PR head, that the flags parse and that both model
configs load (`modelopt_mixed` target, `modelopt_fp4` drafter, 1,048,576 context). We did not serve with it. Two
reasons it is the fallback: the image ships CUDA 13.4 userspace, which on the Spark's 580 driver (CUDA 13.0) relies on
minor-version compatibility, and the PR's 4-bit KV work targets SM100 (B200 / GB200), not GB10 (SM121).
`SPEC_K` maps to `--speculative-num-draft-tokens SPEC_K+1`.

## 13. Repo layout

| Path | What |
|---|---|
| `scripts/start.sh`, `scripts/stop.sh`, `scripts/smoke.sh` | Run / stop the server, quick functional check |
| `overlay/vllm/muse_glimmer.py` | vLLM PR #75696 model file (Apache-2.0, vLLM project), mounted into the image |
| `tools/download.sh`, `tools/verify_download.sh`, `tools/expect_*.txt` | Fetch both checkpoints at the tested revisions and check sizes + sha256 |
| `tools/check_vllm.py` | CPU-only pre-flight inside the image: overlay imports, flags parse, engine config builds |
| `bench/drafter.py` | Drafter bench: single-stream throughput and acceptance per draft length |
| `bench/suite.py` | Prompt suite (code, prose, math, JSON, narrative, SQL, tool call, vision, long context) with pass/fail checks |
| `bench/sweep.py` | Concurrency sweep C1-C32 |
| `bench/quirks.py` | Request-option probes behind section 10 |
| `charts/make_charts.py`, `charts/*.png` | The charts above, built from `results/` |
| `results/` | Raw JSON and logs from every run in this README |
| `assets/` | Test images (generated for these tests, no third-party content) |

## 14. Credits and license

- **Model:** Muse Glimmer 1.5 by Meta, released under the Apache 2.0 license with Meta's usage policy.
  Checkpoints: [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
  and [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
  (DFlash-2 drafter); the [Muse Glimmer 1.5 collection](https://huggingface.co/collections/meta-models/muse-glimmer-15)
  has the model card and terms.
- **Engine:** [vLLM](https://github.com/vllm-project/vllm) by the vLLM project and contributors (Apache-2.0), nightly
  image `bbeefbde`.
- **Glimmer 1.5 support in vLLM:** [PR #75696](https://github.com/vllm-project/vllm/pull/75696) by
  [ruanslv](https://github.com/ruanslv) (commits by Ruan Silva). `overlay/vllm/muse_glimmer.py` is that PR's file,
  unmodified, with its SPDX header (see `NOTICE`).
- **SGLang fallback:** [SGLang](https://github.com/sgl-project/sglang) and
  [PR #59492](https://github.com/sgl-project/sglang/pull/59492) by [ruanslv](https://github.com/ruanslv); image built
  by SGLang's CI.
- **Bench prompts and test images:** the drafter and sweep prompts (LRU cache + tests, the 350-word TCP explanation,
  the inclusion-exclusion math problem) and the two test images are the same as in our 2x RTX 3090 recipe, so the numbers line up:
  [Muse-Glimmer-1.5-30B-2x-RTX3090](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-2x-RTX3090).
- This repo (scripts, bench, charts, docs): Apache-2.0, see `LICENSE` and `NOTICE`. No weights. Unofficial community
  recipe, not affiliated with or endorsed by Meta, NVIDIA, the vLLM project or the SGLang project.
