# Muse Glimmer 1.5 30B NVFP4 — DGX Spark Optimization Report

**Date:** 2026-12-19/20  
**Hardware:** 1× NVIDIA DGX Spark (GB10, sm_121, 48 SMs, 121.6 GiB unified memory, ~230.3 GB/s)  
**Model:** Meta Muse Glimmer 1.5 30B NVFP4 + DFlash-2 (52 layers, 13 global + 39 SWA-2048, 1,048,576 context)  
**Engine:** vLLM nightly `bbeefbde...` (0.36.0rc1.dev355, torch 2.14.0+cu132, CUDA 13.2.1, FlashInfer 0.7.7)  
**Repo:** `control-plane/` in this repository; branch `opt/capture1024`, commits through `93b0dd3`.

## Final production state — deterministic E3

Production server restored healthy on `127.0.0.1:8806` (HTTP 200), normal vision boot:

```bash
KERNEL_CONFIG='{"linear_backend_per_quant":{"nvfp4_w4a16":"flashinfer_cutedsl","nvfp4_w4a4":"b12x"}}'
VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=bf16_fp4_cute_dsl_gemm
USE_OVERLAYS=1 ATTN_BACKEND=TRITON_ATTN ADAPTIVE_VERIFY=1 SPEC=1 SPEC_K=15 KV=fp8
MEM_FRAC=0.84 CACHE_TAG=det-cutedsl-b12x
```

- **Greedy parity:** 10/10 exact on both 5-repeat runs; determinism probe 6/6 prompts × 5 repeats = 30/30 exact, 0.0 top-1/top-20 logprob deltas. Reference: `results/greedy_ref_deterministic_cutedsl-b12x.json`.
- **C1:** ~104.8 tok/s / ~79.8–80.1 ms/step / accept_len 8.227 (target ≤78 ms missed by ~1.8–2.1 ms; harness OR gate passes via ≥80 tok/s).
- **Capacity (full E3):** C4 code/prose **364.4 / 105.3**; C32 **1023.6 / 475.7**; C64 **1092.2 / 626.2** tok/s; 0 errors, 0 preemptions.
- **Prefill:** 4K 2.043 s, 8K 5.265 s, 32K 23.019 s, 64K 52.899 s, 100K 92.140 s; cached 64K 0.235 s / 100K 0.402 s; needles 5/5; long realistic 4/4.
- **Memory:** peak ~105.35 GiB used / ~16.3 GiB available; KV ~69 GiB / 10.34M tokens; 110 GiB watchdog never tripped; `expandable_segments` never enabled.

## Determinism findings

- Original Opt5a (Humming W4A16 + W4A4) was greedy-nondeterministic: 3/10 exact repeated parity; `temperature=0`, fixed seed varied even with unique `cache_salt` and `top_k=1`; teacher-forced logits varied pre-decode.
- `SPEC=0` still varied → target AR path nondeterministic, not DFlash-2 alone.
- **Both** Humming linear backends introduce nondeterminism (Stream-K cross-CTA reductions): replacing only one still failed. Batch-invariant mode (`VLLM_BATCH_INVARIANT=1`) was deterministic (10/10) but cost 105.83 ms/step.
- E3 replaces both: `flashinfer_cutedsl` W4A16 + `b12x` W4A4. It is deterministic and fastest of the deterministic non-batch-invariant configs tested (E1/E2/E4/D slower or equal), though it trails Opt5a throughput.
- Fresh AOT/Inductor compile and UTC chat-template `current_date` can shift numerics; parity config pins `current_date=2026-12-19` and warm E3 AOT reuse is required for exact parity across tags.

## Optimization loop — every candidate rejected

| Lever | Measured result | Verdict |
|---|---|---|
| T1 Triton prefill query-tile overlay (`BLOCK_M=64/128`) | `BLOCK_M=64`: 32K 22.20 s (−3.6%), 100K 80.27 s (−12.9%), needles 5/5, long 4/4, parity 3/10 (6/7 non-tie >0.125 margins); `BLOCK_M=128`: 32K 21.58 s, 100K 74.54 s but long_realistic 3/4 | Rejected |
| `SPEC_K=7/9/11` | k7: C32 1147.9/600.7, C64 1262.1/792.6 but C1 70.8 tok/s, C4 code 245.7, parity 3/10; k9/k11 capacity fail | Rejected |
| Block + probabilistic rejection (`REJECTION_METHOD=block`, `DRAFT_SAMPLE_METHOD=probabilistic`, temp scales 1/2/5.099) | Best prob1 C32 prose 541.2 (only target met); C4 code 332.1, C4 prose 110.0, C32 code 1084.8, C64 1111.5/653.3; scales 2/5.099 degrade; fresh-tag parity 1/10 until warm AOT | Rejected |
| DFlash-2 `selector_top_k=32/64` + calibration | top_k 32/64 no C1 accept change (8.227) or capacity gain; multiplier/softcap collapsed C1 to 58.4 tok/s / accept 4.787; fresh config hash parity 1/10 until warm AOT | Rejected |
| StairCut-style adaptive width overlay (`MUSE_STAIRCUT=1`) | A1 no C1 guard: parity 8/10, repeats 6/10; A2 keep C1 full: parity 10/10, C32 1020.5/498.6, C64 1105.8/625.4 (vs E3 screen 1020.4/501.2, 1099.3/639.8); B worse | Rejected |
| Kernel screen E1/E2/E4/D/cuDNN | All self-deterministic (30/30, 0.0 deltas) but parity vs E3 1–3/10 with non-tie margins 0.1875–0.875; cuDNN best capacity (C32 code 1125.2, C64 code 1189.9, prose 665.6) but parity 1/10 | Rejected |
| Capture1024 (graph sizes through 1024) | Unlocked C64 draft FULL graph 13/13 + target FULL 32/32; parity 10/10 exact; C64 mean 1084.9/599.2 vs E3 1099.3/639.8; C32 code −4.3% | Rejected |
| **Humming ordered Stream-K epilogue (Patch A)** — strict `barrier_acquire`/`barrier_release` for all slice counts (`overlay/humming/pipeline.cuh`, `MUSE_HUMMING_ORDERED_STREAMK=1`) | Screen: C1 **109.2 tok/s / 77.55 ms / accept 8.334**; C32 **1204.9 / 572.7**, C64 **1281.7 / 789.6** tok/s; 0 errors/preemptions; det **6/6 prompts, 60/60 repeats exact, 0.0 logprob Δ**; parity vs E3 **2/10**, repeats 10/10, 6 non-tie margins 0.1875–0.625; screen mem peak **101.01 GiB** / avail 20.62; KV 9,735,115 tokens. Confirmation: recaptured q512 ref **10/10 capture+compare**, probe **10 prompts/100 runs exact, 0.0 Δ**; prefill 32K **16.403 s** / 100K **71.563 s**, cached .248/.432 s, needles **5/5**, long **4/4**; full capacity run1 C4 code 302.7 fail (C32 1130.1/566.4, C64 1290.2/764.4), run2 C4 352.7/122.7 but C32 code 1117.9 fail (C64 1276.5/767.8); 0 errors/preemptions. | **NOT PROMOTED.** Full capacity gate failed one subgate in each of two runs (borderline C4/C32 code variance); recaptured deterministic reference and prefill/needles/long passed. Production E3 restored; no production-vision ordered confirmation boot run. |

**Hard blocker (updated):** exact greedy parity vs E3 still rejects every faster kernel alternate because reduction order differs. The ordered-Humming screen fixes repeatability and recovers Opt5a-class C1/C32/C64 performance, but it is not greedy-equivalent to E3 (2/10 exact; 6 non-tie margins >0.125). Its recaptured q512 reference and determinism probe passed (10/10 capture+compare, 100/100 probe runs, 0.0 delta), and prefill/needles/long/quirks passed, but full capacity confirmation failed one subgate in each of two runs (run1 C4 code 302.7<334.9; run2 C32 code 1117.9<1128.1; C64 passed both), so it is **not promoted**. Production E3 remains the live deterministic fallback; ordered-Humming requires a clean full-capacity pass or an explicit quality-policy decision before promotion.

## Fast screening workflow (accepted)

`scripts/start-screen.sh` (text-only):

```bash
MEM_FRAC=0.74 ./scripts/start-screen.sh   # E3 env + vllm --skip-mm-profiling
```

- Skips ~253 s vision-encoder profiling: **227 s ready** vs normal E3 **488 s ready** (~261 s / 54% saved).
- Screen control parity 10/10 exact; memory peak ~101.05 GiB / min avail ~20.5 GiB; KV ~9.78M tokens.
- Screen is for text-only gates only. `--skip-mm-profiling` at `MEM_FRAC=0.84` is unsafe (KV grew to 11.57M tokens; first request tripped 110 GiB cap). Any promoted candidate requires a normal production-vision confirmation boot.

## Comparison with other DGX Spark recipes

| Recipe | Model / engine | Key setup | Reported performance | Notes |
|---|---|---|---|---|
| **This recipe — Opt5a** | Muse Glimmer 1.5 30B NVFP4 + DFlash-2; vLLM nightly + overlays | `MEM_FRAC=0.84`, `MAX_SEQS=64`, 1M context, ~10.2M FP8 KV | Upstream: C1 drafter code/prose ~76.7/54.5 tok/s; 72-prompt median 79.58 ms/step; C32 1128.1/515.3; C64 1273.4/762.9; 100K 72.4 s (Opt1 51.0 s); warm boot ~347 s upstream | Fastest verified high-concurrency 1.5 recipe; greedy parity nondeterministic. Deterministic E3 is 10/10 repeatable but slower (above) |
| [Official vLLM recipe PR #75897](https://github.com/vllm-project/vllm/pull/75897) | Muse Glimmer 1.5 NVFP4; `vllm/vllm-openai:muse-glimmer-15` | TP1, DFlash2 15 tokens, max-num-seqs64, Spark `--gpu-memory-utilization 0.7 --max-model-len auto` | Validation only: DGX Spark NVFP4 GSM8K 98.0% (97.3% + DFlash2, accept 4.61); 42/42 probes, 12/12 parser cases | No throughput table; simpler than Opt5a; image-only until vLLM release |
| [DevelopersIO first-touch](https://dev.classmethod.jp/articles/dgx-spark-muse-glimmer-1-5-first-touch/) | Muse Glimmer 1.5 NVFP4 + DFlash-2; vLLM nightly + PR #75696 file | `MEM_FRAC=0.4`, 65K max context, max-num-seqs8, text-only; 1M test uses `nvfp4_swa_fp8` | Boot 130 s; KV 1.33M; temp0 single 32.57 tok/s, 8-conc 187.79; temp1 single 33.76, 8-conc 154.37; 1M TTFT ~1938 s | Much lower memory/concurrency budget; vLLM vision exhausted memory; llama.cpp used for vision/video |
| [DevelopersIO llama.cpp GGUF](https://dev.classmethod.jp/articles/dgx-spark-muse-glimmer-1-5-first-touch/) | Muse Glimmer 1.5 GGUF Q4_K + mmproj + DFlash-2 | 65K, parallel8, llama.cpp master + PR #35154 | Boot 5 s; temp0 single 31.33 tok/s, 8-conc 117.35; temp1 26.62 / 98.08; vision+video work | Great fast boot and multimodal; weaker concurrency scaling |
| [SGLang bake-off — this repo §8](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark#8-sglang-head-to-head-bake-off) | Muse Glimmer 1.5 NVFP4 + DFlash; SGLang dev image | MEM_FRAC=0.60, FP8 KV | Boot 155 s; KV 1.14M; 100K prefill 100.6 s; C32 code 472.8 / prose 197.7 | Fallback only; 2.4–2.6× slower C32 vs Opt5a |
| [Preyazz Muse-Glimmer-30B NVFP4](https://huggingface.co/Preyazz/Muse-Glimmer-30B-NVFP4) | Muse Glimmer 1.0 30B NVFP4 (weight-only compressed-tensors) | Single DGX Spark, vLLM, greedy B1 | 13.0 tok/s no drafter (11.5 eager); ~3× with DFlash claim; 128K context | Older 1.0 model; uncalibrated weight-only quant (~9.5% weight round-trip error) |
| [msuiche/weightless stock NVIDIA lane](https://github.com/msuiche/weightless/blob/0589ec2cdce6e950ff8ddba9266393db766645d2/lanes/museglimmer/README.md) | Muse Glimmer 1.0 NVFP4 `nvidia/...`; stock vLLM 0.28 | TP1, 128K, max-num-seqs8, MEM_FRAC=0.92, DFlash16 | H100 validation: 288.8 vs 92.5 tok/s (3.1× DFlash) | No patches/overlays; DGX Spark boot pending; older 1.0 |
| [TandemEngine](https://github.com/0xbakeer/tandemllm) | Mostly Qwen3.8-27B NVFP4/EXL3 + DFlash2 + StairCut; plus MoE models | Custom engine on one DGX Spark | Qwen3.8-27B NVFP4 StairCut ~50 tok/s single (block8 47.1, block16 44.8, plain 13.7); MoE models much higher (Inkling-2-Mini prefill 6,028–6,561 tok/s, decode 74–200; Qwen4-35B-A3B ~5.2k prefill, 60–178.5 tok/s) | Different models/engine; custom tree verification; accepts near-tie ULP divergence (17/30 exact, 13 near-tie) |

### Reading the comparison

- Among public **Muse Glimmer 1.5** single-Spark recipes, our Opt5a is the most aggressively tuned for **1M context and high concurrency**. The official vLLM recipe is simpler and has no published throughput; DevelopersIO deliberately ran at `MEM_FRAC=0.4` and 8 sequences, so its numbers are not apples-to-apples with our 0.84 / 64-sequence Opt5a.
- TandemEngine’s higher single-stream/prefill numbers are largely on **different models** (27B Qwen/EXL3 or MoE models with fewer active parameters) and a custom engine with tree verification. They are not a like-for-like dense 30B Muse comparison.
- Older Muse Glimmer 1.0 recipes use different checkpoints/quantization and 128K context; they are not direct 1.5 baselines.
- Public recipes do not claim deterministic greedy output; our E3 base is 10/10 repeatable but currently trades Opt5a concurrency/prefill performance for determinism. No public recipe found closes that gap without changing kernel reduction order.

## Reproduction / artifacts

- Experiment log: `control-plane/PLAN.md`; ceilings/theory: `control-plane/THEORY.md`; ledger: `control-plane/ledger.jsonl`; results: `control-plane/results/`.
- Blueprint/patch guide: `control-plane/OPTIMIZATION_BLUEPRINT.md`.
- Determinism probe: `control-plane/scripts/determinism_probe.py`; margin helper: `control-plane/scripts/parity_margin_detail.py`.
- Fast screen boot: `scripts/start-screen.sh`.
- Production E3 start: `scripts/start-glimmer-spark.sh` with `CACHE_TAG=det-cutedsl-b12x`, `KERNEL_CONFIG` above, `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=bf16_fp4_cute_dsl_gemm`.

**Next actions:** deterministic Humming/Stream-K fix or upstream batch-invariant support for Humming W4A4; if quality policy allows recapturing a deterministic reference per kernel backend with KL/margin validation, revisit E1/cuDNN capacity + T1 prefill under full production-vision gates.
