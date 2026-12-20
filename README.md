# Muse Glimmer 1.5 30B NVFP4 on one DGX Spark: vLLM, DFlash-2, 1M context, 10.2M-token KV pool (17.5M optional)

**Status: tuned recipe (updated 2026-12-20).** The live production profile on this Spark is **deterministic E3**
(`flashinfer_cutedsl` + `b12x`, 10/10 exact parity); Opt5a remains the fast nondeterministic reference recipe
documented below. Meta's Muse Glimmer 1.5 30B in NVFP4 with its DFlash-2 drafter on a
single NVIDIA DGX Spark (GB10, 121.6 GiB unified memory) in vLLM: full 1,048,576-token context per request,
**10.23M-token FP8 KV pool (9.76x full 1M requests)** by default (**17.52M tokens / 16.71x** via optional split-KV
INT4 toggle), up to **64 concurrent requests** with zero errors, **1,128 tok/s total code at C32 (+40%)**,
**515 tok/s total prose at C32 (+92%)**, **763 tok/s total prose at C64 (2.85x baseline C32)**, **76.7 tok/s code
on `drafter.py` (+25% vs baseline median)**, and **347 s warm boot (-38%)**.

Unofficial community recipe. Not affiliated with Meta, NVIDIA or the vLLM project. This repo has no weights: it pins
the exact image, overlay files/diffs and checkpoint revisions, and gives the run, bench and prompting notes we used.

| Metric | Day-0 baseline (`MEM_FRAC=0.80, MAX_SEQS=32`) | **Default recipe (`Opt5a`, `./scripts/start.sh`)** | Delta |
|---|---|---|---|
| NVFP4 linear kernels | Marlin W4A16 + FlashInfer CUTLASS W4A4 | **Humming W4A16 + W4A4** (`311` target + `22` draft) | `-3.0` to `-5.5 ms/step` |
| Attention + verify | `FLASHINFER`, fixed `k=15` | `TRITON_ATTN`, `adaptive_verification` (C1/C2 kept at full `k=15`) | C4–C64 adaptive |
| KV pool (`fp8`) | 9,616,180 tokens (`9.17x` @ 1M, 64.3 GiB) | **10,233,645 tokens (`9.76x` @ 1M, 68.4 GiB)** | **+617K (+6.4%)** |
| Optional max-KV toggle (`Opt5b`) | — | **`17,522,471` tokens (`16.71x` @ 1M)** (`KV=int4_per_token_head DRAFT_KV=fp8`) | **+82.2%** (4/4 needles) |
| C1 `ms/step` (72-prompt median) | 82.55 ms | **79.58 ms** (faster in **8/8 categories**) | **-2.97 ms** |
| C1 `drafter.py` (code / prose / reasoning) | 61.2 / 53.5 / 78.0 tok/s | **76.7 / 54.5 / 80.4 tok/s** | **+25% / +2% / +3%** |
| C32 sweep total (code / prose) | 804.9 / 267.7 tok/s | **1,128.1 / 515.3 tok/s** (0 errors) | **+40% / +92%** |
| C64 sweep total (code / prose) | — (capped at 32) | **1,273.4 / 762.9 tok/s** (0 errors) | **2.85x base C32 prose** |
| C32 TTFT median (code / prose) | 3.72 / 3.14 s | **1.26 / 2.58 s** | **-66% / -18%** |
| Warm boot (`torch.compile` cached) | 558 s (first) / ~228–400 s | **347 s** (`torch.compile 0.3 s`, CUDA graphs `62.9 s`) | **-38% vs first boot** |
| `MemAvailable` under load | ~20.2 GiB min | **17 GiB steady** through C64 & 500K (`mem_guard` 0 triggers) | Safe headroom |

*Note on the charts below:* `charts/concurrency.png`, `categories.png`, `long_context.png`, `kv_pool.png`, and
`drafter.png` are generated from the Opt5a final results (`results/sweep_final.json`,
`results/suite_opt5a_r{1,2,3}.json`, `results/suite_long_final.json`, `results/kv_pool_final.json`,
`results/drafter_k*.json`). `charts/deterministic.png` compares Opt5a, the deterministic E3 base, and the
ordered-Humming Stream-K screen candidate (see the table below).

![Throughput from 1 to 64 concurrent requests (Opt5a final recipe)](charts/concurrency.png)

![Throughput and first-token time by prompt type (Opt5a 3-run median)](charts/categories.png)

![KV cache pool and unified-memory budget](charts/kv_pool.png)

![Long prompts: prefill and first-token time](charts/long_context.png)

![DFlash-2 draft length: throughput and accepted tokens](charts/drafter.png)

### Deterministic stack on this Spark (2026-12-20)

Measured on the same single DGX Spark; **deterministic E3 is the live production profile**. The
ordered-Humming screen candidate is **not promoted**: its full capacity confirmation missed one subgate in
each of two runs, despite passing recaptured reference parity/determinism and prefill/needles/long checks.

| Profile | C1 tok/s / ms/step | C32 code / prose | C64 code / prose | Cold 32K / 100K | Parity / repeatability | Status |
|---|---:|---:|---:|---:|---|---|
| Opt5a (`Humming` W4A16+W4A4) | 92.7 / 73.82 | 1,137.7 / 567.7 | 1,276.1 / 790.0 | 16.15 s / 71.57 s | 3/10 repeats | Fast reference; nondeterministic |
| E3 deterministic (`flashinfer_cutedsl` + `b12x`) | **104.5 / 80.08** (restored) | 1,023.6 / 475.7 | 1,092.2 / 626.2 | 23.02 s / 92.14 s | 10/10 exact; 30/30 repeats; 0.0 logprob Δ | **Production** (deterministic) |
| Humming ordered Stream-K (screen / confirm) | 109.2 / 77.55 (screen); confirm 84.6 / 79.74 | screen 1,204.9/572.7; full confirm 1,130.1/566.4 (run1), 1,117.9/574.6 (run2) | screen 1,281.7/789.6; full confirm 1,290.2/764.4, 1,276.5/767.8 | confirm 16.40 s / 71.56 s; needles 5/5, long 4/4 | recaptured ref 10/10; probe 100/100 exact, 0.0 Δ; vs E3 2/10 | **Not promoted**: full capacity missed one subgate in each run (C4 code run1; C32 code run2) |

![Deterministic stack: C1, concurrent throughput, and prefill](charts/deterministic.png)

**Probe A (nsys, ordered-Humming epilogue):** C32/M512 `qkv` 314.9 µs, `output_gate` 285.3 µs;
`extra_us` 4.72 µs, `T_serial_est` **2.36 µs**, predicted tail **1.35 ms/step** (0.75% of the 180.5 ms GPU
step) — small/intermediate, below the material threshold; no promotion. The C24/M384 pair gave a negative
delta (−18.5 µs) due to wave quantization. Source: `control-plane/results/probe-a-humming-ordered-epilogue.json`.

For the other platform, see [Muse-Glimmer-1.5-30B-2x-RTX3090](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-2x-RTX3090)
(llama.cpp, INT4 GGUF, with a full measured prompting guide).

## 1. The model

- **Muse Glimmer 1.5 30B** by Meta (released 2026-12-18, Apache 2.0, with Meta's usage policy). Dense 30B, text +
  image + video in, text out. Tool calling. Reasoning is always on; `reasoning_effort` = `low`, `medium`, `high`,
  `xhigh` (default `xhigh`). Native context 1,048,576 tokens.
- From `config.json`: 52 layers, hidden 6656, FFN 19968, 32 query heads, **2 KV heads**, head dim 128,
  vocab 202,048, final logit soft-cap 20. **13 global attention layers** (every 4th) and **39 sliding-window
  layers (window 2,048)**.
- Active weights per decode step (excl. vision tower & `embed_tokens`): **15.052 GB** target + **1.870 GB** drafter =
  **16.922 GB**. At GB10's measured cold-DRAM peak (230.3 GB/s on `lm_head`), the physical bandwidth floor is
  **73.58 ms/step**; this recipe's 77–80 ms/step sits at ~92–95% of measured DRAM bandwidth.
- Checkpoint: [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
  (ModelOpt `MIXED_PRECISION`: NVFP4 W4A4 MLPs, W4A16 NVFP4 attention / embeddings / `lm_head`, MXFP8 vision
  tower; 17.4 GB) and the DFlash-2 drafter
  [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
  (`DFlash2DraftModel`, 5 layers, W4A16 NVFP4, 1.9 GB). Tested revisions: `10be8b0a` and `29586efd`.

## 2. Hardware, software and overlays (as tested)

| Item | Value |
|---|---|
| System | One NVIDIA DGX Spark: GB10 (sm_121, 48 SMs, 24 MiB L2), 121.6 GiB unified memory, arm64 |
| OS / driver | Ubuntu 24.04.5 LTS, kernel 7.0.0-1025-nvidia, driver 580.178.04 (CUDA 13.0) |
| Engine image | `vllm/vllm-openai:nightly-bbeefbde4d0914d96e92674cce4458e0bcce4b22` (arm64, digest `sha256:2abda28d50bf84be954eb207cbe0f0bae70579b7c457761cdf0b4131b86e0c1e`): vLLM 0.36.0rc1.dev355+gbbeefbde4, Python 3.14, torch 2.14.0+cu132, CUDA 13.2.1, FlashInfer 0.7.7 |
| Overlays (`overlay/vllm/`) | Mounted read-only when `USE_OVERLAYS=1` (all retain Apache-2.0 SPDX headers; diffs included) |

Overlays mounted by `./scripts/start.sh`:

| File | Diff | What it fixes |
|---|---|---|
| `overlay/vllm/muse_glimmer.py` | PR #75696 (`9a768a06`) | Muse Glimmer 1.5 image position encoding, ModelOpt-quantized vision encoder/embeddings, 1.5 video |
| `overlay/vllm/prompt_logprob.py` | `prompt_logprob.diff` | `CHUNK_SIZE = 1024 -> 128` to avoid transient FP32 logits peak |
| `overlay/vllm/kv_cache_planning.py` | `kv_cache_planning.diff` | Scales `block_size` by floor `ratio = max_page_size // unpadded_page_size` (>= 2) in non-MLA hybrid KV padding |
| `overlay/vllm/adaptive_verification.py` | `adaptive_verification.diff` | Keeps full `k=15` draft verification when `num_reqs <= 2` and total tokens `<= 32` (GB10 is memory-bandwidth bound at M=1..32, so trimming C1 hurts acceptance without saving latency), while keeping adaptive trimming active at C4–C64 |

## 3. Download

```bash
git clone https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark.git
cd Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark
docker pull vllm/vllm-openai:nightly-bbeefbde4d0914d96e92674cce4458e0bcce4b22
MODELS=$HOME/models/muse-glimmer-1.5 ./tools/download.sh
```

`tools/download.sh` uses `HF_HUB_DISABLE_XET=1 --max-workers 2` to keep downloader RSS low, then verifies every file
size and LFS sha256 against `tools/expect_*.txt`.

## 4. Run (and verified presets)

```bash
# Default (Opt5a: balanced C1 speed + 10.23M KV + C64 concurrency; fast nondeterministic reference)
MODELS=$HOME/models/muse-glimmer-1.5 ./scripts/start.sh
./scripts/smoke.sh
./scripts/stop.sh

# Production deterministic E3 (live profile; 10/10 exact parity)
MODELS=$HOME/models/muse-glimmer-1.5 MEM_FRAC=0.84 CACHE_TAG=det-cutedsl-b12x \
  KERNEL_CONFIG='{"linear_backend_per_quant":{"nvfp4_w4a16":"flashinfer_cutedsl","nvfp4_w4a4":"b12x"}}' \
  VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=bf16_fp4_cute_dsl_gemm \
  ATTN_BACKEND=TRITON_ATTN ADAPTIVE_VERIFY=1 SPEC_K=15 KV=fp8 ./scripts/start-glimmer-spark.sh

# Optional max-KV toggle (Opt5b: 17.52M tokens = 16.71x @ 1M, 4/4 needles, slower prefill/tool TTFT)
KV=int4_per_token_head DRAFT_KV=fp8 ATTN_BACKEND=TRITON_ATTN CACHE_TAG=int4 ./scripts/start.sh

# Optional fastest long-context prefill toggle (Opt1: 100K in 51.0 s, 9.06-9.71M KV, lower C32 concurrency)
ADAPTIVE_VERIFY=0 ATTN_BACKEND=FLASHINFER CACHE_TAG=fi ./scripts/start.sh

# Roll back to day-0 baseline
MEM_FRAC=0.80 KV=fp8 MAX_SEQS=32 MAX_BATCHED=8192 ADAPTIVE_VERIFY=0 USE_OVERLAYS=0 \
  KERNEL_CONFIG="" COMPILATION_CONFIG="" CACHE_TAG=base ./scripts/start.sh
```

Default environment knobs in `scripts/start.sh`:

| Variable | Default | What it does |
|---|---|---|
| `MODELS` | `$HOME/models/muse-glimmer-1.5` | Folder with `NVFP4/` and `NVFP4-assistant/` |
| `MEM_FRAC` | `0.84` | `--gpu-memory-utilization` (refuses to start unless `MEM_FRAC * total + 6 GB` is free) |
| `KV` | `fp8` | Target `--kv-cache-dtype` (`fp8`, `int4_per_token_head`, `auto` for BF16) |
| `DRAFT_KV` | *(empty)* | Optional drafter `kv_cache_dtype` inside `--speculative-config` (e.g. `fp8`, `bfloat16`) |
| `SPEC_K` | `15` | DFlash-2 `num_speculative_tokens` |
| `MAX_LEN` | `1048576` | Full native per-request context |
| `MAX_SEQS` | `64` | `--max-num-seqs` (verified C1–C64 with 0 errors) |
| `MAX_BATCHED` | `8192` | Prefill chunk size (frees ~374K KV tokens vs 16384 with identical `TRITON_ATTN` TTFT) |
| `ADAPTIVE_VERIFY` | `1` | Adaptive verification on (with C1/C2 full-`k=15` fast-path overlay) |
| `USE_OVERLAYS` | `1` | Mount `prompt_logprob.py`, `kv_cache_planning.py`, `adaptive_verification.py` |
| `KERNEL_CONFIG` | Humming W4A16+W4A4 | `{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"humming"}}` |
| `COMPILATION_CONFIG` | 14 sizes + `fuse_norm_quant` | `{"cudagraph_capture_sizes":[1,2,4,8,16,32,48,64,96,128,192,256,384,512],"pass_config":{"fuse_norm_quant":true}}` |
| `CACHE_TAG` | `opt5a` | Suffix on `VLLM_CACHE_ROOT` to prevent stale AOT cache collisions |

## 5. Single-user C1 speed: 3x `suite.py` before/after + deterministic probe

Because `--generation-config auto` uses `temperature=1.0`, single-run `suite.py` throughput fluctuates ±15–20% with
draft acceptance luck. We measured **3 full runs** of `bench/suite.py` (`results/suite_opt5a_r{1,2,3}.json`) AND
computed the RNG-free hardware step time (`ms/step = (1 + 15 * acc/100) / tok_s * 1000`).

### Per-category C1 (Day-0 baseline 1x vs `Opt5a` 3x median)

| Category | Base tok/s (acc%) | `Opt5a` 3x med tok/s (acc%) | Base -> `Opt5a` `ms/step` | Base -> `Opt5a` TTFT |
|---|---|---|---|---|
| Code | 95.8 (46.2%) | 84.4 (38.2%) | **82.07 -> 78.91 ms** | **0.287 -> 0.241 s** |
| Prose | 47.5 (20.3%) | 47.0 (19.1%) | **85.01 -> 82.23 ms** | **0.288 -> 0.262 s** |
| Math | 91.2 (43.4%) | 88.4 (39.4%) | **82.35 -> 79.49 ms** | **0.290 -> 0.265 s** |
| JSON | 90.4 (43.3%) | 71.7 (31.1%) | **82.91 -> 79.01 ms** | **0.291 -> 0.277 s** |
| Narrative | 46.0 (19.0%) | **47.1** (18.5%) | **85.05 -> 82.05 ms** | **0.286 -> 0.264 s** |
| SQL | 104.0 (50.0%) | 99.9 (44.9%) | **81.73 -> 77.43 ms** | **0.309 -> 0.277 s** |
| Tool call | 138.6 (63.7%) | **148.6** (62.2%) | **76.15 -> 73.11 ms** | **0.420 -> 0.269 s** |
| Vision | 118.2 (56.6%) | 99.7 (47.4%) | **82.68 -> 81.27 ms** | **0.820 -> 0.265 s** *(cached)* |
| **All 72 prompts** | `82.55 ms` med | **`79.58 ms` med** | **8/8 categories faster** | **8/8 categories faster** |

<details><summary>Per-prompt C1 breakdown (Day-0 baseline vs `Opt5a` 3x median and min–max range)</summary>

| Category | Prompt | Base tok/s (acc%) | `Opt5a` 3x med [min–max] (acc%) | Base -> `Opt5a` `ms/step` |
|---|---|---|---|---|
| Code | merge_intervals | 95.8 (46.2%) | 83.2 [52.6–84.4] (37.1%) | 82.78 -> 79.74 ms |
| Code | lru_cache | 92.6 (44.0%) | 132.7 [100.5–173.1] (57.9%) | 82.07 -> 72.98 ms |
| Code | roman_to_int | 143.1 (68.7%) | 76.5 [73.0–134.6] (33.8%) | 79.00 -> 79.35 ms |
| Prose | tcp_350w | 47.5 (20.3%) | 47.0 [32.4–69.9] (19.1%) | 85.16 -> 82.25 ms |
| Prose | product_150w | 64.7 (30.0%) | 61.4 [48.0–62.5] (27.0%) | 85.01 -> 82.25 ms |
| Prose | three_bullets | 35.4 (13.2%) | 39.1 [34.2–42.5] (14.4%) | 84.18 -> 80.82 ms |
| Math | count_3_or_5 | 91.2 (43.4%) | 92.4 [86.8–121.4] (42.3%) | 82.35 -> 79.49 ms |
| Math | train_arrival | 102.6 (48.5%) | 94.3 [88.4–103.5] (43.3%) | 80.65 -> 77.34 ms |
| Math | count_6_15_35 (medium) | 78.6 (37.7%) | 77.5 [74.5–82.8] (35.9%) | 84.67 -> 82.37 ms |
| JSON | json_schema order | 90.4 (43.3%) | 71.7 [53.4–93.4] (31.1%) | 82.91 -> 79.01 ms |
| JSON | json_object person | 136.9 (61.0%) | 104.0 [101.4–111.5] (44.4%) | 74.14 -> 74.48 ms |
| JSON | prompt-only JSON array | 58.3 (25.6%) | 66.9 [55.3–67.4] (29.0%) | 83.02 -> 79.97 ms |
| Narrative | story_300w | 52.6 (23.2%) | 65.3 [64.6–69.4] (29.4%) | 85.17 -> 82.82 ms |
| Narrative | continue_200w | 39.8 (15.9%) | 43.6 [41.4–55.7] (17.3%) | 85.05 -> 82.05 ms |
| Narrative | poem_4_lines | 46.0 (19.0%) | 40.4 [34.6–47.1] (15.0%) | 83.70 -> 80.45 ms |
| SQL | revenue_by_city | 85.3 (40.2%) | 99.9 [92.6–103.6] (44.9%) | 82.42 -> 77.43 ms |
| SQL | repeat_buyers_2026 | 104.0 (50.0%) | 74.6 [70.8–81.1] (32.9%) | 81.73 -> 79.56 ms |
| SQL | top_product_units | 120.3 (56.7%) | 116.2 [103.5–117.1] (52.3%) | 79.01 -> 76.17 ms |
| Tool call | single get_weather | 138.6 (63.7%) | 102.6 [95.1–147.5] (44.8%) | 76.15 -> 75.24 ms |
| Tool call | pick calculator of 5 | 134.7 (54.1%) | 148.6 [115.6–159.6] (58.5%) | 67.67 -> 65.78 ms |
| Tool call | parallel 3 cities | 157.2 (74.4%) | 161.4 [154.8–172.8] (72.0%) | 77.35 -> 73.11 ms |
| Vision | count shapes | 78.5 (36.6%) | 82.1 [63.7–88.9] (38.1%) | 82.68 -> 81.79 ms |
| Vision | receipt to JSON | 122.3 (61.3%) | 99.7 [88.2–123.8] (47.4%) | 83.36 -> 81.34 ms |
| Vision | receipt math check | 118.2 (56.6%) | 121.8 [112.0–122.2] (56.1%) | 80.29 -> 77.30 ms |

</details>

### Deterministic `temp=0.0` C1 ablation (8 fixed prompts, zero RNG noise)

| Candidate | Change | `median_tps` | `mean_tps` | `median ms/step` | `mean ms/step` | `accept_len` | `TTFT` |
|---|---|---|---|---|---|---|---|
| **`Opt5a`** *(default)* | Stock Humming + adaptive C1/C2 fast-path + `fp8` KV | **76.0** | **72.5** | **80.41 ms** | **80.38 ms** | 6.11 | 0.264 s |
| `Opt5b` *(max-KV)* | `KV=int4_per_token_head` + `DRAFT_KV=fp8` (17.52M KV) | 74.7 | 70.4 | 82.33 ms | 81.86 ms | **6.18** | 0.274 s |
| `Opt5c` *(hybrid)* | Humming W4A16 + FlashInfer CUTLASS W4A4 MLP | 69.0 | 70.7 | 80.42 ms | 80.72 ms | 5.52 | **0.257 s** |

### DFlash-2 drafter (`bench/drafter.py`, temp 1.0)

| Config | Code tok/s (`accept_len`) | Prose tok/s (`accept_len`) | Reasoning tok/s (`accept_len`) |
|---|---|---|---|
| Baseline `k=7` | 59.1 (4.56) | 49.8 (3.90) | 58.5 (5.01) |
| Baseline `k=15` (median) | 61.2 (4.63) | 53.5 (4.54) | 78.0 (6.56) |
| **`Opt5a` `k=15` (median)** | **76.7 (4.92)** | **54.5 (4.48)** | **80.4 (6.71)** |
| SGLang `k=15` (`marlin`) | 75.5 | 48.9 | 83.2 |

## 6. Concurrency sweep: C1 to C64 (`bench/sweep.py`)

`0` errors and `0` preemptions across all levels (`MemAvailable` steady at `17 GiB`).

| Workload | Conc | Base total / stream / TTFT | **`Opt5a` total / stream / TTFT** | Gain |
|---|---|---|---|---|
| Code | C1 | 100.2 / 114.0 / 0.29 s | 90.4 / 96.5 / 0.29 s | — |
| Code | C2 | 160.1 / 97.0 / 0.39 s | **180.6 / 108.1 / 0.38 s** | **+12.8%** |
| Code | C4 | 348.0 / 89.2 / 0.42 s | 334.9 / 97.7 / 0.40 s | +9.5% stream |
| Code | C8 | 531.8 / 78.6 / 0.57 s | **589.9 / 87.6 / 0.48 s** | **+10.9%** |
| Code | C16 | 722.4 / 52.0 / 0.84 s | **852.9 / 60.0 / 0.70 s** | **+18.1%** |
| Code | C32 | 804.9 / 32.2 / 3.72 s | **1,128.1 / 41.9 / 1.26 s** | **+40.2% (-66% TTFT)** |
| Code | C64 | *(cap 32)* | **1,273.4 / 27.3 / 5.06 s** | **1.58x base C32** |
| Prose | C1 | 33.8 / 32.3 / 0.29 s | 31.5 / 32.3 / 0.27 s | -7% TTFT |
| Prose | C2 | 63.1 / 31.2 / 0.39 s | **68.1 / 33.7 / 0.32 s** | **+7.9% (-18% TTFT)** |
| Prose | C4 | 133.6 / 29.4 / 0.43 s | 113.6 / 29.8 / 0.41 s | -5% TTFT |
| Prose | C8 | 202.9 / 24.4 / 0.79 s | **226.4 / 28.8 / 0.54 s** | **+11.6% (-32% TTFT)** |
| Prose | C16 | 238.9 / 15.9 / 1.40 s | **368.9 / 23.2 / 1.27 s** | **+54.4%** |
| Prose | C32 | 267.7 / 9.5 / 3.14 s | **515.3 / 16.2 / 2.58 s** | **+92.5%** |
| Prose | C64 | *(cap 32)* | **762.9 / 12.2 / 4.77 s** | **2.85x base C32** |

## 7. Long context & attention backend trade-off

| Prompt | Baseline (`FLASHINFER`) | `Opt1` (`Humming` + `FLASHINFER`) | **`Opt5a` (`TRITON_ATTN` default)** | `Opt5b` (`int4` KV + `fp8` draft) |
|---|---|---|---|---|
| 8K fresh | 4.0 s (PASS) | **3.45 s** (PASS) | 3.58 s (PASS) | 4.67 s (PASS) |
| 32K fresh | 16.1 s (PASS) | **13.76 s** (PASS) | 16.20 s (PASS) | 22.28 s (PASS) |
| 100K fresh | 58.9 s (PASS) | **51.03 s** (PASS) | 72.36 s (PASS) | 106.56 s (PASS) |
| 100K cached repeat | 0.54 s (PASS) | 0.57 s (PASS) | 0.65 s (PASS) | **0.51 s** (PASS) |
| 500K fresh | **565.8 s** (PASS) | — | 1,014.5 s (PASS) | — |

Trade-off: `adaptive_verification` requires `TRITON_ATTN` (since `FLASHINFER` rejects device-CPU query-length
mismatches). `TRITON_ATTN` + adaptive verification wins decisively on concurrency (+40% C32 code, +92% C32 prose,
2.85x C64 prose), KV pool (10.23M), and short TTFT (0.24–0.28 s). For heavy single-user 100K–500K cold prefills,
switch to `ADAPTIVE_VERIFY=0 ATTN_BACKEND=FLASHINFER CACHE_TAG=fi ./scripts/start.sh` (100K in 51.0 s).

## 8. SGLang head-to-head bake-off (`lmsysorg/sglang:dev-cu13-muse-glimmer-15`)

Measured at `MEM_FRAC=0.60, SGL_KV=fp8_e4m3` (at `0.80`, SGLang allocated 32.3 GB BF16 draft KV because its draft
KV ring is disabled on FlashInfer, leaving only 6.5 GiB RAM free):

- **Boot:** 155 s. **KV pool:** 1,141,709 tokens (8.9x smaller than vLLM `Opt5a`).
- **FP4 backend:** auto-selected `marlin` (W4A16). **C1 step time:** 85.09 ms median across 181 decode batches
  (vs vLLM `Opt5a` 79.58 ms).
- **Suite:** **24/24 PASS** (structured `json_schema` passes on SGLang).
- **Long-ctx:** 8K `7.56 s`, 32K `29.44 s`, 100K `100.58 s`, 100K cached `5.83 s` (~2x slower prefill, ~11x slower
  cached prefix than vLLM).
- **Sweep (0 errors):** Code C16 `563.1` / C32 `472.8` tok/s; Prose C16 `215.8` / C32 `197.7` tok/s (2.4–2.6x slower
  than vLLM `Opt5a` at C32).

Verdict: vLLM stays the primary engine on DGX Spark; SGLang remains a fallback (`./scripts/start.sh sglang`).

## 9. Using it: Muse quirks and prompting notes

OpenAI-compatible: `http://<host>:8806/v1`, model id `muse-glimmer-1.5-30b`. Answer is in `message.content`,
reasoning in `message.reasoning`. Measured with `bench/quirks.py` (`results/quirks_final.json`):

| Request option | What happened |
|---|---|
| `reasoning_effort: "low"` | Fast, short reasoning (~64 tokens, 1.4 s for "What is 17 * 23?") |
| no `reasoning_effort` | Default is longest setting (~421 tokens, 10.3 s) |
| `"none"` or `"minimal"` | HTTP 400 (`Expected one of: low, medium, high, xhigh`) |
| `"LOW"` (wrong case) | HTTP 400 validation error |
| `chat_template_kwargs: {"enable_thinking": false}` | Ignored (still reasons); use `low` |
| `tool_choice: "none"` with `tools` | Still writes a tool call; remove `tools` instead |
| `tool_choice` named / `"required"` | Not enforced on vLLM |
| `response_format: json_object` / `json_schema` | Not enforced on vLLM (ask for JSON in the prompt and strip fences) |
| `usage.completion_tokens_details.reasoning_tokens` | Always 0 (`completion_tokens` still includes reasoning) |

## 10. Known issues & notes

- Both upstream engine PRs (vLLM PR #75696, SGLang PR #59492) were open drafts when tested.
- `FP8` and `int4_per_token_head` target KV run without checkpoint KV scales; all needle checks passed (5/5 on `fp8`
  up to 500K; 4/4 on `int4_per_token_head` up to 100K).
- Always isolate `CACHE_TAG` / `VLLM_CACHE_ROOT` when changing `SPEC_K`, kernel backends, or overlays; vLLM's compile
  cache key omits some of these and can fail on stale AOT entries.
- No authentication: `start.sh` binds `0.0.0.0:8806`. Keep it on a private network or override `HOST`.

## 11. Credits and license

- **Model:** Muse Glimmer 1.5 by Meta (Apache-2.0 with Meta's usage policy).
  [`Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) and
  [`Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant).
- **Engine:** [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0), nightly `bbeefbde`. Overlays under
  `overlay/vllm/` retain their upstream Apache-2.0 SPDX headers (see `NOTICE`).
- **Glimmer 1.5 PRs:** vLLM [PR #75696](https://github.com/vllm-project/vllm/pull/75696) and SGLang
  [PR #59492](https://github.com/sgl-project/sglang/pull/59492) by [ruanslv](https://github.com/ruanslv).
- This repo (scripts, bench, charts, docs): Apache-2.0. No weights. Unofficial community recipe.
