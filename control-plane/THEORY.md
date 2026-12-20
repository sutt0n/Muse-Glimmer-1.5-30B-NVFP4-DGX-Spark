# THEORY — Muse Glimmer 1.5 30B NVFP4 + DFlash-2 on one DGX Spark (GB10)

Layer-3 control-plane ceilings for the production deployment of Muse Glimmer 1.5 30B on
`gn100-407a` (GB10, 121.6 GiB unified memory), using
`tonyd2wild/Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark` (commit `8716dad`) as the Layer-1 base.

Sources of numbers, in order of authority:

1. **Local recipe ground truth (read-only):** `/Users/jojo/code/glimmer-ultimate-spark/README.md`,
   `scripts/start.sh`, `bench/*.py`, `results/*.json`, `results/server_final_k15.txt`.
2. **Assignment targets:** active bytes `15.052 + 1.870 = 16.922 GB/step`, cold-DRAM
   `230.3 GB/s`, `73.58 ms/step` floor, C1 target `>=80 tok/s` or `<=78 ms/step`, KV pool
   `10.23M FP8 / 17.52M optional`, memory ledger (OS ~24 GiB, weights ~24.7 GiB, act graph
   ~8.31 GiB, KV 68.4 GiB at `MEM_FRAC=0.84`).
3. **Hardware cross-check (external, not re-measured on this Spark):** GB10 hardware limits
   note (`ds4-dfm-rs/docs/gb10-hardware.md`) for NVMe 6.3 GB/s, LPDDR5X streaming
   231-246 GB/s, and dense `mma.sync` peaks at ~2.5 GHz (BF16 128.4, FP8 255.0, NVFP4 509.5
   TFLOPS); model shape from Meta `config.json` on Hugging Face.

> **Status (2026-12-20):** baseline and optimization loop have been run on this Spark.
> Opt5a reference numbers below pass the original gates but are **greedy-nondeterministic**
> (3/10 repeat matches). The canonical deterministic E3 base is
> `KERNEL_CONFIG={"linear_backend_per_quant":{"nvfp4_w4a16":"flashinfer_cutedsl","nvfp4_w4a4":"b12x"}}`,
> `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=bf16_fp4_cute_dsl_gemm`, `ATTN_BACKEND=TRITON_ATTN`,
> `ADAPTIVE_VERIFY=1`, `SPEC_K=15`, `KV=fp8`, `USE_OVERLAYS=1`, no `VLLM_BATCH_INVARIANT`.
> Measured E3: C1 104.7–106.4 tok/s / 79.4–81.2 ms/step / accept 8.23–8.56; C4 364.4/105.3,
> C32 1023.6/475.7, C64 1092.2/626.2 tok/s (full gates, screen C32 1020.4/501.2, C64
> 1099.3/639.8); cold prefill 4K 2.043 s, 8K 5.265 s, 32K 23.019 s, 64K 52.899 s, 100K
> 92.140 s; cached 64K .235 s / 100K .402 s; needles 5/5, long 4/4; peak ~105.35 GiB used /
> 16.28 GiB available; KV ~69 GiB / 10.33M tokens. Text-only screen helper
> (`--skip-mm-profiling`, `MEM_FRAC=0.74`) boots in ~227 s vs normal ~488 s (~261 s saved)
> and is output-identical to E3 on control; production vision must use the normal boot.
> The deterministic E3 base misses the Opt5a concurrency/prefill targets and C1 <=78 ms by
> ~1.4–2 ms; all tested levers and kernel alternates failed parity or performance gates
> (see PLAN.md plateau and ledger.jsonl). Recipe Opt5a numbers below are the lossy,
> nondeterministic reference, not the current production deterministic profile.
> **Ordered Stream-K candidate (2026-12-20):** patching Humming's epilogue to strict
> serialized slice barriers restored determinism (6/6 prompts, 60/60 repeats exact, 0.0
> logprob delta) with C1 **109.2 tok/s / 77.55 ms**, C32 **1204.9/572.7**, C64
> **1281.7/789.6** tok/s on the text-only screen profile; parity vs E3 was only **2/10**
> with 6 non-tie margins (0.1875–0.625), so it is **not promoted**; production E3 was
> restored healthy. Confirmation (2026-12-20): recaptured q512 reference passed 10/10
> capture/compare and 100/100 probe runs (0.0 delta); prefill 32K 16.403s / 100K 71.563s,
> needles 5/5, long 4/4, quirks pass; however full capacity confirmation failed one
> subgate on each of two runs (run1 C4 code 302.7<334.9; run2 C32 code 1117.9<1128.1;
> C64 targets passed both), so ordered-Humming remains unpromoted and E3 is the live
> production fallback.

---

## 1. Hardware and model inventory

| Item | Value | Source |
|---|---|---|
| System | 1× NVIDIA DGX Spark, GB10 (`sm_121`), 48 SMs, 24 MiB L2, arm64 | README / log |
| Unified memory | 121.63 GiB LPDDR5X (Linux-visible) | `results/server_final_k15.txt` |
| Measured cold-DRAM peak | **230.3 GB/s** on `lm_head` | README §1 |
| Native context | 1,048,576 tokens per request | README / config |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (ModelOpt MIXED_PRECISION: MLPs NVFP4 W4A4, attention/embeddings/head W4A16, MXFP8 vision; 17.4 GB) | README §1 |
| Drafter | `Muse-Glimmer-1.5-30B-NVFP4-assistant` (`DFlash2DraftModel`, 5 layers, W4A16 NVFP4, 1.9 GB) | README §1 |
| Text shape | 52 layers, hidden 6656, FFN 19968, 32 query heads, 2 KV heads, head dim 128, vocab 202,048, final logit soft-cap 20 | README / HF config |
| Attention pattern | 13 global attention layers (every 4th) + 39 sliding-window layers (window 2048) | README / HF config |
| Active decoder linear params | 23.746B (MLP 20.733B + attention projections 3.013B); 26.436B including untied embed + LM head | derived from config (`ceiling_muse.py`) |
| Engine | vLLM nightly `bbeefbde...` (image digest `sha256:2abda28d...`), Python 3.14, torch 2.14.0+cu132, CUDA 13.2.1 | README §2 |
| Default recipe (`Opt5a`) | `MEM_FRAC=0.84`, `KV=fp8`, `MAX_SEQS=64`, `MAX_BATCHED=8192`, `SPEC_K=15`, adaptive verification, Humming W4A16+W4A4, `TRITON_ATTN`, 14 CUDA graph sizes + `fuse_norm_quant` | `scripts/start.sh` |
| Optional presets | `Opt5b`: `KV=int4_per_token_head DRAFT_KV=fp8` (17.52M KV, slower prefill/tool TTFT); `Opt1`: `ADAPTIVE_VERIFY=0 ATTN_BACKEND=FLASHINFER CACHE_TAG=fi` (faster 100K cold prefill, lower C32 concurrency) | README §4/§7 |

---

## 2. Decode ceiling (C1)

### 2.1 Physical bandwidth floor

```
active target bytes/step  = 15.052 GB
DFlash-2 drafter bytes    =  1.870 GB  (one block-draft forward per target step, k=15)
total bytes/step          = 16.922 GB
measured cold-DRAM BW     = 230.3 GB/s
physical floor            = 16.922 GB / 230.3 GB/s = 73.478 ms/step
recipe design floor       = 73.58 ms/step (16.922 / 0.07358 = 229.98 GB/s effective)
```

The recipe quotes `73.58 ms/step`; strict division at `230.3 GB/s` gives `73.478 ms/step`.
The ~0.1 ms difference is rounding/effective-rate convention. We use **73.58 ms/step** as the
design floor below and show both where it changes a break-even by <0.2%.

No-spec target-only floor: `15.052 / 230.3 = 65.36 ms/step` (the drafter adds 8.12 ms/step).

### 2.2 Tokens per step and C1 ceiling

With `k = 15` drafts per target forward and accepted length `a = 1 + accept_len` tokens per
step:

```
C1 ceiling (tok/s) = a * (1 / 0.07358 s) = a * 13.590 tok/s
                   (strict 230.3 arithmetic: a * 13.610 tok/s)
```

| `accept_len` (tokens/step) | C1 ceiling at 73.58 ms/step | Note |
|---:|---:|---|
| 1.000 | 13.59 tok/s | no draft accepted |
| 4.480 | 60.89 | recipe Opt5a prose `accept_len` (drafter bench) |
| 4.920 | 66.87 | recipe Opt5a code `accept_len` |
| 5.878-5.886 | **~80.0** | break-even for 80 tok/s at floor |
| 6.110 | **83.04** | Opt5a greedy deterministic median (`accept_len=6.11`) |
| 6.180 | 83.99 | Opt5b int4 median |
| 6.710 | 91.19 | Opt5a reasoning `accept_len` |
| 7.350 | 99.89 | high-acceptance example |

The recipe's measured `ms/step` is computed RNG-free from server counters:
`ms/step = (1 + 15 * accepted/drafted) / tok_s * 1000`.

### 2.3 C1 target and current recipe baseline

**Target:** deterministic C1 baseline **median >= 80 tok/s OR <= 78 ms/step** on the realistic
prompt suite (`prompts/muse_prompts.json:short_prompts`, greedy `temperature=0.0`,
`reasoning_effort=low`).

- To hit 80 tok/s at the 73.58 ms/step floor: `accept_len >= 80 * 0.07358 = 5.886`
  (5.878 using strict 230.3 arithmetic).
- To hit 80 tok/s at 78 ms/step: `accept_len >= 80 * 0.078 = 6.240`.
- At 78 ms/step with the recipe's `accept_len=6.11`: `6.11 / 0.078 = 78.3 tok/s`, so the OR
  criterion lets a step-time win pass even if acceptance/content keeps tok/s just under 80.

Recipe Opt5a reference measured on the upstream Spark:

| Measurement | tok/s | ms/step | accept_len | TTFT | % of 73.58 ms floor |
|---|---:|---:|---:|---:|---:|
| Deterministic C1, 8 fixed prompts (`c1_det_opt5a.json`) | **76.0** | **80.41** | 6.11 | 0.264 s | 91.5% |
| 72-prompt suite median, 3× runs (Meta sampling) | ~84 (content-dependent) | **79.58** | ~6.1-6.7 | 0.24-0.28 s | 92.5% |
| Drafter bench: code (temp 1.0) | 76.7 | — | 4.92 | — | — |
| Drafter bench: prose (temp 1.0) | 54.5 | — | 4.48 | — | — |
| Drafter bench: reasoning (temp 1.0) | 80.4 | — | 6.71 | — | — |

The recipe's 77-80 ms/step is **92-95% of measured DRAM bandwidth**. The C1 target of
`<=78 ms/step` is ~94% of the 73.58 ms floor (only ~2-3 ms of overhead above the best recipe
runs); `>=80 tok/s` additionally needs content acceptance around `accept_len >= 5.9-6.2`.
Our prompt suite includes code, prose, tool, and multi-turn prompts, so median acceptance may
differ from the upstream 8-prompt deterministic set; the gate reports both median tok/s and
median ms/step and passes on the OR criterion.

---

## 3. C32/C64 capacity targets

These are **recipe-measured capacity targets**, not bandwidth-only ceilings. With batched
speculative verification, 64 streams × 16 verify rows plus attention and draft compute dominate;
the memory-bandwidth-only aggregate bound is much higher and misleading (`64 * a / 0.07358`
= ~3,914 tok/s at `a=4.5`, ~5,300 tok/s at `a=6.1`).

Recipe Opt5a (K=15, adaptive verification, Meta sampling `temperature=1.0, top_p=0.95,
top_k=64`, closed-loop `bench/sweep.py`; 0 errors and 0 preemptions at every level):

| Workload | Conc | Aggregate tok/s | Per-stream median | TTFT median | Target gate |
|---|---:|---:|---:|---:|---|
| Code | C4 | 334.9 | 97.7 | 0.40 s | `>=334.9` |
| Prose | C4 | 113.6 | 29.8 | 0.41 s | `>=113.6` |
| Code | C32 | **1,128.1** | 41.9 | 1.26 s | `>=1,128.1` |
| Prose | C32 | **515.3** | 16.2 | 2.58 s | `>=515.3` |
| Code | C64 | **1,273.4** | 27.3 | 5.06 s | `>=1,273.4` |
| Prose | C64 | **762.9** | 12.2 | 4.77 s | `>=762.9` |

Capacity constraints for every level: `errors=0`, `preemptions=0`, no looping output,
`MAX_SEQS=64`, `MemAvailable` steady ~17 GiB under C64 and 500K (recipe `mem_guard 0`
triggers). Our gate config adds tool and multi-turn workloads at C4/C32/C64 for qualitative
coverage; only code/prose have upstream numeric targets. The capacity gate uses `max_tokens=512`
and shorter closed-loop windows than the upstream 30 s/2048-token sweep to keep the gate
runtime practical; rerun longer if a borderline result appears.

---

## 4. Prefill and TTFT ceilings

### 4.1 Work arithmetic

`ceiling_muse.py` computes prefill FLOPs/token as:

```
linear            = 2 × 23.746B = 47.48 GFLOPs/token
global attention  = 4 × 13 layers × 32 heads × 128 dim × (L/2)
SWA attention     = 4 × 39 layers × 32 heads × 128 dim × min(L, 2048)/2   (window-capped)
total FLOPs/token = linear + global attention + SWA attention
```

Stock `scripts/ceiling.py` with `configs/ceiling-muse-gb10.json` uses all-NVFP4 practical
peak (`0.5 × 509.5 = 254.75 TFLOPS`) and counts only the 13 global layers:

```
Prefill ceiling (tok/s, practical, stock ceiling.py):
  8K 5267   32K 4997   64K 4677   97K 4382   1024K 1601
```

`ceiling_muse.py` adds the SWA term and a mixed-precision practical model (MFU 0.50):
MLP NVFP4 W4A4 at 254.75 TFLOPS, attention projections BF16 at 64.2 TFLOPS, attention core FP8
at 127.5 TFLOPS. This is a **model assumption**, not a measured peak on this Spark (Qwen4 was
running and no GPU compute microbenchmark was run):

| Prompt L | GFLOPs/tok | all-NVFP4 ceiling | mixed practical ceiling | TTFT lower bound (mixed + 73.58 ms) | Measured Opt5a tok/s | % of mixed ceiling |
|---:|---:|---:|---:|---:|---:|---:|
| 4K | 48.58 | 5,244 | 3,771 | 1.16 s | n/a | n/a |
| 8K | 49.02 | 5,197 | 3,723 | 2.27 s | **2,351.8** | 63.2% |
| 32K | 51.64 | 4,934 | 3,459 | 9.55 s | **2,041.0** | 59.0% |
| 64K | 55.13 | 4,621 | 3,159 | 20.82 s | n/a | n/a |
| 100K | 58.80 | 4,333 | 2,896 | 34.60 s | **1,425.4** | 49.2% |
| 500K | 101.39 | 2,512 | 1,472 | 339.77 s | **507.2** | 34.5% |
| 1M | 159.82 | 1,594 | 879 | 1,192.94 s | n/a | n/a |

Measured Opt5a long-context reference (`results/suite_long_final.json`):

| Prompt | Cold TTFT | Prompt tokens | Prefill tok/s | Notes |
|---|---:|---:|---:|---|
| 8K fresh | 3.584 s | 8,430 | 2,351.8 | PASS |
| 32K fresh | 16.204 s | 33,071 | 2,041.0 | PASS |
| 100K fresh | 72.357 s | 103,140 | 1,425.4 | PASS (Opt1 FLASHINFER: 51.03 s) |
| 100K cached repeat | **0.648 s** | 103,140 | 159,076 (cache-hit) | 102,912 cached tokens, PASS |
| 500K fresh | 1,014.486 s | 514,548 | 507.2 | PASS (baseline FLASHINFER: 565.8 s) |

Gate targets for `configs/prefill-needles.json` (cold TTFT): 4K <=3.0 s (unmeasured recipe
extrapolation), 8K <=4.5 s, 32K <=20 s, 64K <=40 s (extrapolated, not measured upstream),
100K <=90 s (default Opt5a; Opt1 reaches 51 s), cached 64K/100K <=1.5 s with
`prefix_cache_hits > 0`. Adjust 64K/4K after the first baseline run.

Stock `ceiling.py` linear KV output "1.74 GB per 256K-token stream" is global-layer only
(13 × 2 × 2 × 128 × 1 = 6,656 B/token); the SWA and draft overheads are documented in §6.

### 4.2 Short-prompt TTFT

- **Floor:** one decode step (`73.58 ms`) + tokenizer/chat-template + scheduling (~few ms)
  + short prefill. Practical floor ~75-100 ms.
- **Measured recipe Opt5a:** short-prompt TTFT median **0.24-0.28 s** across suite categories
  (deterministic C1 median 0.264 s); that is ~3-4× the bare decode-step floor. Remaining gap
  is scheduler/tokenizer + prefill attention + kernel launch.
- **Cached prefix:** 100K follow-up 0.648 s vs 72.36 s cold; the cached floor is ~one decode
  step plus cache lookup (~0.1 s); measured 0.648 s.

---

## 5. Startup ceilings

| Component | Floor / measured | Arithmetic / source |
|---|---|---|
| Weight load from cold NVMe | **3.15 s** | 18.48 GiB model load ÷ 6.3 GB/s NVMe O_DIRECT (`gb10-hardware.md`) |
| Weight load from page cache | **0.09 s** | 18.48 GiB ÷ 230.3 GB/s |
| JIT/compile/graph caches persisted | observed load 4.9 s, compile 1.0 s, JIT warmup 8.6 s, FlashInfer autotune 3.7 s, CUDA graphs 13.7 s; worker startup **227.7 s**, engine init 219.5 s | `results/server_final_k15.txt` |
| Warm boot (`Opt5a`, torch.compile cached) | **347 s** (torch.compile 0.3 s, CUDA graphs 62.9 s in README run) | README §4/table |
| First boot / cold compile | **558 s** | README |

**Ceiling interpretation:** pure weight-read + persisted cache floor is ~20-80 s (load + graph
capture + JIT). Measured warm boot is 347 s; the ~270 s gap is engine profile/warmup and
container startup, not weight I/O. `start.sh` health wait is 15 minutes (900 s); our gates use
existing-server health checks and do not start the server. Keep `CACHE_TAG` / `VLLM_CACHE_ROOT`
isolated per `SPEC_K`/kernel/overlay change (stale AOT compile cache caused a failed boot:
`results/k7_stale_compile_cache_failure.txt`).

---

## 6. KV pool and unified-memory headroom

### 6.1 KV pool

| Pool | Tokens | GiB | Full 1M contexts | Effective B/token | Source |
|---|---:|---:|---:|---:|---|
| Default Opt5a FP8 | **10,233,645** | **68.4** | **9.76×** | 7,177 B/token | README / assignment |
| Optional Opt5b (`KV=int4_per_token_head`, `DRAFT_KV=fp8`) | **17,522,471** | ~68.4 (same pool budget) | **16.71×** | ~4,191 B/token | README / assignment |
| Day-0 baseline (`MEM_FRAC=0.80`) | 9,616,180 | 64.28 | 9.17× | 7,185 B/token | `results/server_final_k15.txt` |

Theoretical FP8 target KV: 13 global layers × 2 (K/V) × 2 KV heads × 128 dim × 1 byte =
**6,656 B/token**; 39 SWA layers × window 2048 add a fixed ~39 MiB per stream. A theoretical
1M-token stream is `6.50 GiB global + 39.0 MiB SWA = 6.54 GiB`; the effective 7,177 B/token
includes hybrid padding/block grouping and draft overhead. 10,233,645 / 1,048,576 = 9.760
full-length streams; do **not** assume 64 × 1M fits (needs 64M tokens). The 10.23M pool supports
64 concurrent shorter requests or up to ~9 concurrent full-1M requests.

Full-KV soak configs: `configs/soak-full-kv.json` (8 concurrent ~1M requests, ~8.4M+ actual
prompt tokens = ~82-86% of pool) and optional `configs/soak-c64-kv.json` (64 × 131K, same
~8.4M token fill, exercises `MAX_SEQS=64`). Each request carries a unique vault code and must
return it exactly; gate requires no errors, no preemptions, fill 75-100% of pool, and no
memory-watchdog trip.

### 6.2 Unified memory ledger (MEM_FRAC=0.84)

| Item | GiB | Arithmetic / note |
|---|---:|---|
| Total unified memory | 121.63 | vLLM logging total |
| vLLM budget (`MEM_FRAC 0.84`) | 102.17 | 121.63 × 0.84 |
| Weights + runtime / non-torch | **24.7** | startup log |
| Peak activation + CUDA graphs | **8.31** | startup log (`8.31 GiB kept for transient activations`) |
| KV cache pool FP8 (10.23M tokens) | **68.4** | Opt5a README / assignment |
| Sum inside vLLM budget | 101.41 | 24.7 + 8.31 + 68.4 |
| Slack inside vLLM budget | **0.76** | 102.17 − 101.41 (block rounding/non-torch) |
| OS/headroom outside vLLM budget at `MEM_FRAC 0.84` | **19.46** | 121.63 − 102.17 |
| OS/headroom at `MEM_FRAC 0.80` (recipe `kv_pool.json`) | **24.33** | 121.63 − 97.30; source of the ~24 GiB OS figure |
| Recipe measured `MemAvailable` under C64/500K | **~17** | steady, 0 `mem_guard` triggers |

> Note on the requested ledger: the assignment lists "OS ~24 GiB, weights ~24.7 GiB, act graph
> ~8.31 GiB, KV 68.4 GiB at MEM_FRAC 0.84". The 24.3 GiB OS/headroom entry is exactly the
> `kv_pool.json` value from the older `MEM_FRAC=0.80` boot (`121.63 − 97.30 = 24.33 GiB`).
> At `MEM_FRAC=0.84` the budget rises by 4.87 GiB, so strict headroom outside vLLM is
> **19.46 GiB** (with 0.76 GiB slack inside the budget) and measured `MemAvailable` is ~17 GiB
> under load. All numbers are documented; the watchdog cap is set below.

**Memory watchdog:** configs run `scripts/mem_spark.sh host` every 2 s; it prints unified
memory used = `MemTotal − MemAvailable` from `/proc/meminfo`. Cap **110 GiB** used means
`MemAvailable >= ~11.6 GiB` (below the recipe's ~17 GiB steady state, so it trips before the
6 GiB startup guard / OOM danger). Limit `MemAvailable` should be sampled on the Spark; the
probe runs on the Spark host (not the local Mac). Container mode is diagnostic only: on GB10
unified memory, cgroup counters do not see all GPU allocations (`scripts/mem_spark.sh container
muse-glimmer`).

---

## 7. Measured recipe reference summary

| Metric | Baseline day-0 (`MEM_FRAC .80, MAX_SEQS 32`) | Opt5a default recipe |
|---|---:|---:|
| C1 suite median ms/step (72 prompts) | 82.55 ms | **79.58 ms** |
| C1 deterministic median tok/s / ms/step (`accept_len`) | — | **76.0 / 80.41 ms (6.11)** |
| C32 code total tok/s | 804.9 | **1,128.1** |
| C32 prose total tok/s | 267.7 | **515.3** |
| C64 code total tok/s | — (cap 32) | **1,273.4** |
| C64 prose total tok/s | — | **762.9** |
| 8K / 32K / 100K cold TTFT | 4.0 / 16.1 / 58.9 s (FLASHINFER) | **3.58 / 16.20 / 72.36 s** (Opt1 51.0 s at 100K) |
| 100K cached TTFT | 0.54 s | **0.65 s** |
| 500K fresh TTFT | **565.8 s** (FLASHINFER) | 1,014.5 s |
| KV pool | 9.616M tokens | **10.234M** (17.522M Opt5b) |
| Warm boot / first boot | 558 s first / ~228-400 s | **347 s** / warm cache |
| `MemAvailable` min under load | ~20.2 GiB | **~17 GiB steady** |

All values are from the existing recipe JSON/logs (`results/suite_opt5a_r*.json`,
`results/c1_det_opt5a.json`, `results/sweep_final.json`, `results/suite_long_final.json`,
`results/server_final_k15.txt`). They are **not** newly measured by this control plane.

---

## 8. Assumptions and unverified items

- **GPU runs performed:** the Muse server was started/stopped and benchmarked on this Spark;
  `control-plane/ledger.jsonl` contains baseline, deterministic-ablation, and lever results.
  Qwen4 on `:8014` was never touched.
- **Compute peak unmeasured on this host:** prefill ceilings use GB10 data-sheet/independent
  `mma.sync` peaks (~2.5 GHz) and MFU 0.50, plus a mixed-precision assumption. Measure real
  GEMM/copy peaks once the GPU is idle (skill §0) and update `THEORY.md`.
- **DFlash block draft model:** the drafter is charged once per target step (1.870 GB), not
  15 × per draft token. Stock `ceiling.py` assumes autoregressive draft passes; see
  `PLAN.md` gaps.
- **4K/64K prefill and 64K needle targets** are extrapolated or derived from the same linear
  model; no upstream 64K measurement exists in `results/`. Adjust after baseline.
- **C32/C64 gate windows** differ from upstream sweep (shorter seconds / 512 vs 2048
  `max_tokens`) to keep the gate practical; steady-state aggregate should be similar but
  acceptance can vary with content/temperature. Rerun with 30 s/2048 tokens if borderline.
- **Exact greedy parity** enforces final text/tool-call equality. If a kernel change produces
  tie-level logit divergence, compare logits at the first divergent token per skill
  methodology; a parity mismatch is not automatically a bug.
