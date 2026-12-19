# Muse Glimmer 1.5 30B NVFP4 + DFlash-2 — DGX Spark Optimization Blueprint

**Generated:** 2026-12-19 from 4 parallel read-only research tracks (Determinism & Verification, Long-Context Prefill/Hybrid Attention, sm_121 Memory-Wall/Speculation, Literature Scout).  
**Repo/host:** `/Users/jojo/code/glimmer-ultimate-spark` (commit `0213ff6`) / `gn100-407a.local`.  
**Runtime:** Opt5a, `MEM_FRAC=0.84`, `KV=fp8`, `MAX_SEQS=64`, `MAX_BATCHED=8192`, `SPEC_K=15`, adaptive verification on, `TRITON_ATTN`, Humming NVFP4 W4A16+W4A4, vLLM `0.36.0rc1.dev355+gbbeefbde4`, ModelOpt mixed-precision Muse Glimmer 1.5 30B + 5-layer DFlash-2.

**Hard constraints:** never set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (caused runaway memory exhaustion during the 76,800-token vision encoder profiling pass on GB10). Single GPU job at a time; stop the server before every profile change; use unique `CACHE_TAG`; keep host-used under the 110 GiB watchdog (`MemAvailable` floor ~11.6 GiB; current steady ~17.5 GiB). No lossless claim is valid until the baseline greedy nondeterminism is controlled.

**Current measured baseline (this Spark):**
- C1: 92.7–97.2 tok/s, **73.82 ms/step**, accept_len 6.76–7.31; physical floor 73.58 ms/step (16.922 GB/step at 230.3 GB/s) — essentially bandwidth-pinned.
- Cold prefill: 4K 1.791 s / 2,440 tok/s; 8K 3.571 s / 2,404; 32K 16.147 s / 2,098; 64K 39.451 s / 1,714; 100K 71.568 s / 1,440. Cached: 64K 0.254 s; 100K 0.418 s.
- Capacity: C32 code 1,137.7 / prose 567.7 tok/s; C64 code 1,276.1 / prose 790.0 tok/s; 0 errors / 0 preemptions. KV pool 67.97 GiB / 10,166,937 tokens.
- Blocker: repeated greedy parity checks matched 3/10; direct repeats at `temperature=0`, fixed seed, unique `cache_salt`, `top_k=1` still varied reasoning length and content.

---

## 1. Root-Cause & Parity Plan

### 1.1 Root-cause assessment

The pinned image's startup log confirms mixed precision: target **261 W4A16_NVFP4 layers** (attention projections, `lm_head`, embeddings) and **156 W4A4_NVFP4 MLP layers**; all text-path linears and drafter linears use `HummingNvFp4LinearKernel`; language/draft attention use `TRITON_ATTN [kv_cache=fp8]`.

Highest-probability cause, confirmed in pinned source:
1. **Humming Stream-K cross-CTA reductions** are enabled by default on sm_121 (`humming/tune/base.py:336-357`, `sm120.py` heuristics). Partials are combined via TMA reduce-add / atomic add / lock reductions (`humming/include/humming/epilogue/gmem_writer.cuh:138-232`), so floating-point reduction order is not fixed across repeated forwards. `VLLM_BATCH_INVARIANT=1` passes `use_batch_invariant=true` into Humming, forcing `use_stream_k=False`, `block_k == warp_k`, and disabling warp specialization/weight reuse (`humming/tune/base.py`, `kernel/humming.py:603-608`).
2. **TRITON_ATTN split-KV / batch-shape reductions** can vary with query length, padding, sliding-window segmentation, and speculative verify shapes. Under `VLLM_BATCH_INVARIANT=1`, Triton attention forces the 2D path/no split-KV (`triton_unified_attention.py:1496`). `FLASHINFER` does **not** support batch invariance in this image (`supports_batch_invariance` false) and is rejected under the env flag; FlashInfer + adaptive verification is also rejected on sm_121 because `supports_device_cpu_query_lens_mismatch()` requires capability family 100.
3. **Muse's logit path amplifies low-bit numerical noise.** Target `output_multiplier=0.19611613513818404` (`1/sqrt(26)`) and `20*tanh(x/20)` soft-cap run in bf16; near saturation, bf16 ULP is 0.0625–0.125, collapsing small raw logit differences to ties. Greedy argmax tie-breaking is deterministic (first index); the nondeterminism is *which rounded logit wins* after non-associative upstream reductions.
4. **FP8 KV is an amplifier, not the root.** Checkpoint has no calibrated KV scales; startup warns uncalibrated q/kv scale 1.0 with `fp8_e4m3`. E4M3 code-boundary flips can amplify small perturbations over 52 layers. A `KV=auto` (bf16 KV) diagnostic separates amplification from reduction-order root cause (diagnostic only; halves KV pool).
5. **DFlash-2 temp=0 greedy verification is exact iff target logits are invariant to verifier row shape.** It accepts iff draft == target argmax, otherwise emits target argmax; but target verification runs with M=16-ish packed rows (k=15 + anchor) while AR runs M=1. `VLLM_BATCH_INVARIANT=1` does not preserve all-Humming: it forces W4A16 NVFP4 to Humming but **W4A4 NVFP4 to CUTLASS (or Emulation fallback if CUTLASS unsupported)**. Expect this to change numerics relative to current Humming W4A4 and potentially impact throughput; re-capture the reference under the deterministic config.

### 1.2 Prerequisite patch: `scripts/start.sh` env forwarding / mounts

Apply the merged `scripts/start.sh` diff in §3.1 before running batch-invariant or new overlay ablations. It forwards `VLLM_BATCH_INVARIANT`, strict-quant env, and the new overlay knobs into the container, adds the DFlash-2 config overlay mount, and exposes speculative config fields (`DRAFT_SAMPLE_METHOD`, `REJECTION_METHOD`, `DRAFT_TEMP_SCALE`).

### 1.3 Step-by-step parity isolation and fix

Run from `~/glimmer-ultimate-spark`. Never restart without `./scripts/stop.sh`; never run two configs concurrently; use a fresh `CACHE_TAG` for every change (`VLLM_BATCH_INVARIANT` disables AOT reuse internally and recompiles; expect longer boot). Keep `PYTORCH_CUDA_ALLOC_CONF` unset.

**Step 0 — no restart: capture first-divergence evidence with raw token IDs + top-20 logprobs.**
Use non-streaming `/v1/chat/completions` with `temperature:0`, `seed:20261219`, `reasoning_effort:"low"`, `return_token_ids:true`, `return_tokens_as_token_ids:true`, `logprobs:true`, `top_logprobs:20`, unique `cache_salt` per repeat; the harness script `determinism_probe.py` in §1.5 wraps this. Run 10 repeats on `gold_prompts,long_prompts`; for any divergence, record first divergent token index, both token IDs, and top-1/top-2 logprob margin (`margin = logprob_top1 - logprob_top2`). Then score the exact prefix via `/v1/completions` teacher forcing (`prompt_logprobs:20`, `add_special_tokens:false`) to compare prefill-path vs decode/spec-path distributions at the divergence prefix.

**Interpretation:** top-1 flip at margin within one bf16 ULP (~0–0.125 nats at saturated logits) with both tokens top-2 = tie-level numerical divergence; any flip at large margin or token outside top-2 = non-tie kernel/spec bug (do not label lossless).

**Step 1 — isolate speculative path with `SPEC=0` (one boot).**
```bash
cd ~/glimmer-ultimate-spark && ./scripts/stop.sh
SPEC=0 ADAPTIVE_VERIFY=0 ATTN_BACKEND=TRITON_ATTN KV=fp8 \
  KERNEL_CONFIG='{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"humming"}}' \
  CACHE_TAG=nospec-humming ./scripts/start-glimmer-spark.sh
cd control-plane
python3 scripts/determinism_probe.py repeat --runs 10 --out results/det_spec0.json
```
- If deterministic: nondeterminism involves DFlash-2 packed verification / adaptive shapes / draft path; proceed to Step 2 and also test fixed-shape/flat-k controls.
- If still varies: target kernels (Humming/TRITON) are nondeterministic even for M=1 AR; proceed to Step 2/3.

**Step 2 — highest-probability fix: batch-invariant mode with full Opt5a spec (one boot).**
```bash
cd ~/glimmer-ultimate-spark && ./scripts/stop.sh
VLLM_BATCH_INVARIANT=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
  SPEC=1 SPEC_K=15 ADAPTIVE_VERIFY=1 ATTN_BACKEND=TRITON_ATTN KV=fp8 \
  KERNEL_CONFIG='{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"humming"}}' \
  CACHE_TAG=bi-humming ./scripts/start-glimmer-spark.sh
grep -nE "VLLM_BATCH_INVARIANT|Applied linear backend override|HummingNvFp4|CutlassNvFp4|EmulationNvFp4|Backends selected|batch-invariant" logs/latest.log
```
Expected log: W4A16 -> Humming (compute config `use_batch_invariant: true`); W4A4 -> CUTLASS, or Emulation fallback if `cutlass_fp4_supported()` is false on sm_121 (emulation is catastrophically slow; record and treat as unsupported). `FLASHINFER` is rejected under batch invariant; `TRITON_ATTN` is valid. If the server starts, run:
```bash
cd control-plane
python3 scripts/determinism_probe.py repeat --runs 10 --out results/det_batch_invariant.json
```
If deterministic, **re-capture the reference on this deterministic config** (never use old nondeterministic `greedy_ref_opt5a.json`):
```bash
python3 scripts/bench_muse.py run configs/parity-determinism.json --capture-ref results/greedy_ref_deterministic.json
```
Then measure batch-invariant cost: `baseline-c1.json`, `capacity-sweep.json`, `prefill-needles.json`. If throughput penalty is unacceptable, retain batch-invariant only as canonical parity mode and evaluate the kernel-isolation path for a faster deterministic configuration.

**Step 3 — if batch-invariant is unsupported or still nondeterministic, isolate kernels one variable per boot.** All commands below assume the §3.1 env-forwarding patch; use unique `CACHE_TAG`; stop server before each; record startup backend table and repeat probe each time.

- **A2 adaptive-verification off (control):**
```bash
SPEC=1 SPEC_K=15 ADAPTIVE_VERIFY=0 ATTN_BACKEND=TRITON_ATTN KV=fp8 CACHE_TAG=k15-noadapt ./scripts/start-glimmer-spark.sh
```
- **A6 W4A4 CUTLASS + W4A16 Humming (tests MLP Stream-K):**
```bash
KERNEL_CONFIG='{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"cutlass"}}' CACHE_TAG=w4a4-cutlass ./scripts/start-glimmer-spark.sh
# if unsupported/rejected: try flashinfer_cutlass, flashinfer_b12x, b12x
KERNEL_CONFIG='{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"flashinfer_cutlass"}}' CACHE_TAG=w4a4-ficutlass ./scripts/start-glimmer-spark.sh
```
- **A4/A5 W4A16 Marlin or FlashInfer CuTe-DSL + W4A4 Humming (tests attention/lm_head/drafter W4A16):**
```bash
KERNEL_CONFIG='{"linear_backend_per_quant":{"nvfp4_w4a16":"marlin","nvfp4_w4a4":"humming"}}' CACHE_TAG=w4a16-marlin ./scripts/start-glimmer-spark.sh
KERNEL_CONFIG='{"linear_backend_per_quant":{"nvfp4_w4a16":"flashinfer_cutedsl","nvfp4_w4a4":"humming"}}' CACHE_TAG=w4a16-ficutedsl ./scripts/start-glimmer-spark.sh
```
- **A8 attention split-K isolation (two boots, `ADAPTIVE_VERIFY=0` required for FlashInfer on sm121):**
```bash
ATTN_BACKEND=TRITON_ATTN ADAPTIVE_VERIFY=0 SPEC=1 SPEC_K=15 CACHE_TAG=triton-noadapt ./scripts/start-glimmer-spark.sh
ATTN_BACKEND=FLASHINFER ADAPTIVE_VERIFY=0 SPEC=1 SPEC_K=15 CACHE_TAG=fi-noadapt ./scripts/start-glimmer-spark.sh
```
- **A9 KV precision amplifier control (diagnostic; halves KV pool):**
```bash
KV=auto CACHE_TAG=kv-bf16 ./scripts/start-glimmer-spark.sh
```
- **A10 compile/fusion control (diagnostic only):**
```bash
COMPILATION_CONFIG='{"cudagraph_capture_sizes":[1,2,4,8,16,32,48,64,96,128,192,256,384,512],"pass_config":{"fuse_norm_quant":false,"fuse_act_quant":false}}' CACHE_TAG=nofusion ./scripts/start-glimmer-spark.sh
# or EXTRA_ARGS="--enforce-eager" CACHE_TAG=eager ./scripts/start-glimmer-spark.sh
```
- **A11 expected rejection check:** `VLLM_BATCH_INVARIANT=1 ATTN_BACKEND=FLASHINFER ...` should fail with batch-invariance/query-lens validation; do not spend a full benchmark on it.

**Step 4 — only after deterministic baseline passes, run `parity-determinism` on candidates** using the protocol in §1.4. Do not claim lossless on baseline variance.

### 1.4 Statistically sound parity / quality protocol

Fix `bench_muse.py` parity gate before using it as a certificate:
- Stream/non-stream responses must capture raw `token_ids` and `prompt_token_ids` (request `return_token_ids:true`), plus `reasoning_sha256`; `_compare_parity` must compare token IDs, reasoning hash, content, tool_calls, finish, completion_tokens — not only text/content hashes.
- Add `repeats` (default 5–10), `salt_requests:true` (unique `cache_salt` per request), and `capture_token_ids:true`; require all repeated runs within a prompt to be identical before comparing to reference.
- Config `control-plane/configs/parity-determinism.json`:
```json
{
  "name": "parity-determinism",
  "base_url": "http://127.0.0.1:8806",
  "model": "muse-glimmer-1.5-30b",
  "reasoning_effort": "low",
  "extra_body": {"reasoning_effort": "low"},
  "temperature": 0.0,
  "seed": 20261219,
  "spec_k": 15,
  "prompt_suite": "prompts/muse_prompts.json",
  "ledger": "ledger.jsonl",
  "results_dir": "results",
  "request_timeout_s": 1800,
  "health_timeout_s": 30,
  "require_ac": true,
  "memory": {"cap_gib": 110.0, "probe": ["bash", "scripts/mem_spark.sh", "host"], "interval_s": 2.0, "total_gib": 121.63},
  "parity": {
    "prompt_sets": ["gold_prompts", "long_prompts"],
    "temperature": 0.0,
    "seed": 20261219,
    "repeats": 5,
    "salt_requests": true,
    "capture_token_ids": true,
    "reference": "results/greedy_ref_deterministic.json"
  }
}
```
- **Determinism gate:** all 10 prompts × 5–10 repeats exact raw token sequences, finish, tool calls, completion tokens, reasoning; plus A/A restart check and solo-vs-8-concurrent batch-invariance check. For zero failures in n=30/50/100 trials, report exact one-sided 95% upper bound `1 - 0.05^(1/n)` (9.5% / 5.8% / 3.0%); do not call 10/10 proof.
- **Distribution gate (secondary to exact token equality):** for every generated position compare top-20 logprobs. Record top-1 agreement, `margin = top1_logprob - top2_logprob`, symmetric KL over union top-20 renormalized, top-20 mass coverage. Pre-registered starting thresholds: mean per-position symmetric KL ≤1e-3 nats; bootstrap 95% CI upper ≤3e-3; p99 ≤1e-2; max ≤5e-2; max |Δlogp| on matched top-20 tokens ≤0.125 nats; no top-1 flip at reference margin >0.125 nats. Resample sequences/prompts for CI, not tokens.
- **Tie-divergence policy:** only if exact token equality fails solely at a position where reference margin ≤0.125 nats (or ≤1 bf16 ULP derived from raw logits), both tokens are top-2, and candidate top-1 equals reference top-2, label “tie-level numerical divergence” with a per-event record; it is not “exact lossless.” Any larger-margin divergence or out-of-top-2 token rejects the candidate.
- **Reference hygiene:** old `results/greedy_ref_opt5a.json` is historical evidence only; recapture `greedy_ref_deterministic.json` on the chosen deterministic baseline. Always run after parity/distribution: needles 5/5, long_realistic 4/4, C1, C4/C32/C64 capacity, watchdog and KV-pool checks.

### 1.5 Determinism probe script

Use the full `control-plane/scripts/determinism_probe.py` implementation from the Determinism Auditor findings (provided in `findings.md` excerpt/full transcript `agent://DeterminismAuditor`): modes `repeat --runs 10 --prompt-set gold_prompts,long_prompts --out results/determinism_*.json` and `score --prefix-file prefix.json --reps 5`. Core behavior: non-streaming chat with `return_token_ids`, `return_tokens_as_token_ids`, `logprobs`, `top_logprobs:20`, unique `cache_salt`; compute first divergence and margins; teacher-force exact prefix via `/v1/completions` with `prompt_logprobs:20`, `add_special_tokens:false`. (No changes applied here.)

---

## 2. Ranked Optimization Experiments (Top 5)

All throughput predictions are `[INFERENCE]` from source/arithmetic until benchmarked on this Spark. Run one profile change per boot; use `bench_muse.py`; include memory watchdog and quality/needles/parity gates. A required prerequisite for any “lossless” claim is §1 parity control.

| Rank | Lever / one change | Expected 32K / 100K cold prefill | Expected C32 / C64 decode | Memory delta vs Opt5a (observed peak 104.17 GiB / cap 110 GiB) | Quality risk / gate | Primary evidence |
|---:|---|---|---|---|---|---|
| **1** | **T1: Triton prefill query-tile overlay** — prefill-only `BLOCK_M=64` (then 128) for `head_size=128`, `num_queries_per_kv=16`, `max_seqlen_q>32` | **32K 10.8–13.5 s**; **100K 41–48 s**; cached unchanged (0.25–0.55 s) | ~unchanged (decode/verify max query len ≤16; adaptive stays on) | ~0 GiB; no KV pool change expected | **Needs parity + needles gate** (Triton FP8 Q/P path unchanged but tile reduction order changes; current baseline parity blocked) | Root cause is Triton GQA 16:1 `BLOCK_M=16 → BLOCK_Q=1`; FlashInfer FA2 packs query rows and gets 51.03 s at 100K; FP8-Q path theoretical mixed bound ~36 s at 100K |
| **2** | **Static `SPEC_K=7` capacity profile** (test 9/11/15 too) | unchanged (prefill independent) | **+8–25%**, especially prose; **unlocks C64 draft FULL CUDA graph** (`q=8`, max req 64 captured vs current cap 32) | ~0 resident; if paired with probabilistic drafting draft-logits cache 0.723→0.337 GiB | **Zero/Lossless speculation**; C1 `ms/step` ~73.8 ms unchanged but deterministic accept_len likely −5–25% on prose/reasoning; verify greedy parity per k | Draft FLOPs 115→56 GFLOP/request-step; k7 measured code accept_len 4.56 vs 4.63–4.92, prose 3.90 vs 4.48–4.54, reasoning 5.01 vs 6.56–6.71; C64 draft currently eager for req>32 at k15 |
| **3** | **Block verification + probabilistic drafting + draft temperature sweep** — first `REJECTION_METHOD=block` alone (0 memory), then add `DRAFT_SAMPLE_METHOD=probabilistic`, `DRAFT_TEMP_SCALE∈{1.0,2.0,5.0990195135927845}` | unchanged | **+15–40% prose, +5–15% code** expected at temp1 capacity (block-only +5–20%); C1 temp0 unchanged | **+0.723 GiB** dense fp32 draft logits cache (`64×15×202048×fp32`) → KV pool −~108K tokens (~1.1%); block-only 0 GiB | **Lossless by construction** (standard/block rejection); mandatory sampling tests + parity/repeat; validate block verification with adaptive compaction | Greedy draft capped by `p_target(argmax)`; prose low acceptance 15–27%; block verification Sun et al. arXiv:2403.10444; probabilistic rejection Leviathan et al. arXiv:2211.17192 |
| **4** | **DFlash-2 candidate width + draft logit calibration overlay** — `selector_top_k=32` then `64`; optionally `output_multiplier=0.19611613513818404`, `final_logit_softcapping=20` | unchanged | **C1 prose accept_len +5–20%**, C32/C64 **+3–10%** (proposal-only; target verification exact) | **<0.05 GiB** transient (top_k=64 edge score tensor 15.7 MB); no KV change | **Lossless proposal-only**; target output unchanged; parity/distribution gate; test scale 1.0 vs target-scale because draft selector may have been trained in either space | Draft `selector_top_k=16` truncates support vs target top-k=64; draft lacks target `output_multiplier=0.1961` and softcap20; current top-16 confidence signal ignores tail mass |
| **5** | **sm_121 NVFP4 kernel backend screen** — W4A4: `flashinfer_b12x`/`b12x`/`cutlass`/`flashinfer_cutlass`; W4A16: `flashinfer_cutedsl` (also `marlin` control) | C1 ±0–2%; prefill modest/unmeasured | **±5–20%** at C32/C64 (compute-bound; W4A4 MLP 41.5 GFLOP/token; W4A16 attention+lm_head+draft 8.9+2.7+115 GFLOP/req-step) | ~0–0.5 GiB (load/repack/padding; monitor KV pool) | **Zero/Lossless same quant scheme**, but different reduction order → parity gate; test after deterministic baseline; `VLLM_BATCH_INVARIANT` overrides W4A4 to CUTLASS/emulation | Humming sm121 uses MXMMA W4A4; W4A16 native-dequant; B12x/FlashInfer CuTe-DSL available on sm121; Opt5c earlier showed same C1 ms/step for W4A4 CUTLASS vs Humming |

### Secondary / fallback levers (outside top 5)
- **Capture CUDA graph sizes to 1024** for k=15 (`COMPILATION_CONFIG` extend to 640/768/1024): C64 +3–10%, ~+10 graphs, startup +10–15 s, graph-pool/KV trade unmeasured; prefer `SPEC_K=7` first because it also cuts draft compute and unlocks C64 graph with existing capture list.
- **`MAX_BATCHED=16384/32768` with Opt1/FlashInfer**: reduces 100K chunks 13→7/4, predicted 32K 12.5–13.5 s, 100K 47.8–51 s; does **not** reliably hit <12/<45 s, loses KV pool (~0.37–2.7M tokens depending), and `FLASHINFER` requires `ADAPTIVE_VERIFY=0` on sm121 (C32 drops ~24% code / ~44% prose upstream). Treat as long-context prefill preset, not default.
- **Opt1 preset fallback** (`ADAPTIVE_VERIFY=0 ATTN_BACKEND=FLASHINFER`): upstream 32K 13.755 s, 100K 51.031 s, cached 100K 0.571 s; C32 858.7/319.6; KV ~9.06–9.71M; C64 unmeasured and likely below target; BF16 Q/P × FP8 KV path is higher precision than Opt5a Triton FP8 Q/P. Also check `SPEC_K=7` with Opt1.
- **Adaptive-verification overlay knobs:** `ADAPTIVE_FULL_K_MAX_REQS/TOKENS`, `ADAPTIVE_MIN_DRAFT_SURVIVAL`; diagnostic/tuning only, lossless, expected ±few %.
- **`DRAFT_KV=fp8` is a no-op on Opt5a** because draft inherits target `KV=fp8`; it matters for Opt5b (`KV=int4_per_token_head DRAFT_KV=fp8`). `DRAFT_KV=bfloat16` is lossless-output acceptance test, costs ~21 MiB/request (~1.34 GiB at C64), pool −~190K tokens.
- **Lossy/optional only (Needle gate):** `KV=int4_per_token_head` (Opt5b, 17.52M pool, slower prefill/tool TTFT, 4/4 needles), forced FP4 dynamic-group activations via `VLLM_HUMMING_INPUT_QUANT_CONFIG` (high risk), sparse/compressed prefill/attention (MInference/FlexPrefill/XAttention/SnapKV/RazorAttention/etc. — not lossless; needle risk; not in this image), `VLLM_HUMMING_USE_F16_ACCUM=1` fails on block-scaled Humming layers and is precision-lossy.
- **Do not change `overlay/vllm/kv_cache_planning.py` for default FP8 prefill.** Current target/draft page sizes are already divisible (256/64-token blocks, 128 KiB pages; startup log `kv cache groups (256,256,256,256,64)`). The existing `ratio>=2` branch only matters for non-divisible cases such as Opt5b int4/mismatched draft KV; it cannot close the prefill gap and changing it risks layout/parity.

### Exact commands for top-5 benchmarks (run on Spark; after applying §3.1 patch)

```bash
cd ~/glimmer-ultimate-spark/control-plane
# helper configs for k7 / nospec (create when needed)
python3 - <<'PY'
import json
for src,dst,k in [("configs/baseline-c1.json","configs/baseline-c1-k7.json",7),
                  ("configs/capacity-sweep.json","configs/capacity-sweep-k7.json",7),
                  ("configs/parity-gold.json","configs/parity-gold-k7.json",7),
                  ("configs/parity-gold.json","configs/parity-gold-nospec.json",0)]:
    d=json.load(open(src)); d["spec_k"]=k; d["name"]=d.get("name","")+f"-k{k}"
    json.dump(d,open(dst,"w"),indent=2)
PY

# Lever 1 — T1 Triton prefill tile overlay (after creating/mounting overlay per §3.4)
cd ~/glimmer-ultimate-spark && ./scripts/stop.sh
USE_OVERLAYS=1 ATTN_BACKEND=TRITON_ATTN ADAPTIVE_VERIFY=1 CACHE_TAG=opt5a-tileq4 ./scripts/start-glimmer-spark.sh
cd control-plane
python3 scripts/bench_muse.py run configs/prefill-target.json --only prefill,needles,long_realistic --out results/opt5a-tileq4-prefill.json
python3 scripts/bench_muse.py run configs/capacity-sweep.json --only c1,capacity --out results/opt5a-tileq4-capacity.json
python3 scripts/bench_muse.py run configs/parity-determinism.json --ref results/greedy_ref_deterministic.json --out results/opt5a-tileq4-parity.json

# Lever 2 — SPEC_K=7 capacity profile
cd ~/glimmer-ultimate-spark && ./scripts/stop.sh
SPEC_K=7 CACHE_TAG=k7 ./scripts/start-glimmer-spark.sh
cd control-plane
python3 scripts/bench_muse.py run configs/baseline-c1-k7.json --out results/baseline-c1-k7.json
python3 scripts/bench_muse.py run configs/capacity-sweep-k7.json --out results/capacity-sweep-k7.json
python3 scripts/bench_muse.py run configs/parity-gold-k7.json --capture-ref results/ref-k7-run1.json
python3 scripts/bench_muse.py run configs/parity-gold-k7.json --ref results/ref-k7-run1.json

# Lever 3 — block verification alone first (0 GiB), then probabilistic+block
cd ~/glimmer-ultimate-spark && ./scripts/stop.sh
REJECTION_METHOD=block CACHE_TAG=block ./scripts/start-glimmer-spark.sh
# run baseline-c1/capacity-sweep/parity
cd ~/glimmer-ultimate-spark && ./scripts/stop.sh
DRAFT_SAMPLE_METHOD=probabilistic REJECTION_METHOD=block DRAFT_TEMP_SCALE=1.0 CACHE_TAG=problock1 ./scripts/start-glimmer-spark.sh
# repeat with DRAFT_TEMP_SCALE=2.0 and 5.0990195135927845; new CACHE_TAG each

# Lever 4 — selector width / calibration overlay
cd ~/glimmer-ultimate-spark && ./scripts/stop.sh
MUSE_DFLASH_SELECTOR_TOP_K=32 CACHE_TAG=topk32 ./scripts/start-glimmer-spark.sh
# then 64; then 64 + MUSE_DFLASH_OUTPUT_MULTIPLIER=0.19611613513818404 MUSE_DFLASH_FINAL_LOGIT_SOFTCAP=20

# Lever 5 — kernel backend screen (unique cache tag per boot)
KERNEL_CONFIG='{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"flashinfer_b12x"}}' CACHE_TAG=w4a4-fib12x ./scripts/start-glimmer-spark.sh
# then w4a4=b12x/cutlass/flashinfer_cutlass; W4A16=flashinfer_cutedsl/marlin; verify startup backend table
```

---

## 3. Exact Patch & Flag Diffs

### 3.1 `scripts/start.sh` merged patch (env forwarding, speculative flags, overlay mounts)

```diff
--- a/scripts/start.sh
+++ b/scripts/start.sh
@@
 SPEC=${SPEC:-1}
 SPEC_K=${SPEC_K:-15}
 ADAPTIVE_VERIFY=${ADAPTIVE_VERIFY:-1}
+DRAFT_SAMPLE_METHOD=${DRAFT_SAMPLE_METHOD:-}
+REJECTION_METHOD=${REJECTION_METHOD:-}
+DRAFT_TEMP_SCALE=${DRAFT_TEMP_SCALE:-}
 USE_OVERLAYS=${USE_OVERLAYS:-1}
@@
 [ -n "${PYTORCH_CUDA_ALLOC_CONF:-}" ] && COMMON+=(-e "PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF")
+for e in VLLM_BATCH_INVARIANT VLLM_STRICT_QUANT_SCHEME VLLM_USE_BREAKABLE_CUDAGRAPH \
+         VLLM_HUMMING_INPUT_QUANT_CONFIG VLLM_HUMMING_ONLINE_QUANT_CONFIG \
+         VLLM_HUMMING_USE_F16_ACCUM VLLM_DISABLED_KERNELS \
+         VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS \
+         ADAPTIVE_FULL_K_MAX_REQS ADAPTIVE_FULL_K_MAX_TOKENS \
+         ADAPTIVE_MIN_DRAFT_SURVIVAL \
+         MUSE_DFLASH_SELECTOR_TOP_K MUSE_DFLASH_OUTPUT_MULTIPLIER \
+         MUSE_DFLASH_FINAL_LOGIT_SOFTCAP; do
+  val=$(printenv "$e" || true)
+  [ -n "$val" ] && COMMON+=(-e "$e=$val")
+done
@@
     [ -f "$HERE/overlay/vllm/adaptive_verification.py" ] && OVERLAY_MOUNTS+=(-v "$HERE/overlay/vllm/adaptive_verification.py:$VLLM_PY/v1/worker/gpu/spec_decode/adaptive_verification.py:ro")
+    [ -f "$HERE/overlay/vllm/triton_unified_attention.py" ] && OVERLAY_MOUNTS+=(-v "$HERE/overlay/vllm/triton_unified_attention.py:$VLLM_PY/v1/attention/ops/triton_unified_attention.py:ro")
+    [ -f "$HERE/overlay/vllm/dflash2_config.py" ] && OVERLAY_MOUNTS+=(-v "$HERE/overlay/vllm/dflash2_config.py:$VLLM_PY/v1/worker/gpu/spec_decode/dflash2/config.py:ro")
@@
     [ "$ADAPTIVE_VERIFY" = "1" ] && SPEC_JSON+=", \"enable_adaptive_verification\": true"
     [ -n "$DRAFT_KV" ] && SPEC_JSON+=", \"kv_cache_dtype\": \"$DRAFT_KV\""
+    [ -n "$DRAFT_SAMPLE_METHOD" ] && SPEC_JSON+=", \"draft_sample_method\": \"$DRAFT_SAMPLE_METHOD\""
+    [ -n "$REJECTION_METHOD" ] && SPEC_JSON+=", \"rejection_sample_method\": \"$REJECTION_METHOD\""
+    [ -n "$DRAFT_TEMP_SCALE" ] && SPEC_JSON+=", \"draft_temperature_scale\": $DRAFT_TEMP_SCALE"
     SPEC_ARGS=(--speculative-config "{$SPEC_JSON}")
```

**Note:** `scripts/start.sh` uses `${KERNEL_CONFIG:-...}`; `KERNEL_CONFIG=""` falls back to Opt5a default. To select auto, pass `KERNEL_CONFIG='{"linear_backend":"auto"}'`. Always specify both `nvfp4_w4a16` and `nvfp4_w4a4` keys; an omitted key falls back to `KERNEL_CONFIG.linear_backend` (default auto), not Humming.

### 3.2 `overlay/vllm/adaptive_verification.py` patch (optional lossless knobs)

```diff
--- a/overlay/vllm/adaptive_verification.py
+++ b/overlay/vllm/adaptive_verification.py
@@
 from collections import defaultdict
 from collections.abc import Iterable, Iterator
+import os
 from typing import TYPE_CHECKING
@@
 logger = init_logger(__name__)
 _PROFILE_REPLAYS = 5
+_FULL_K_MAX_REQS = int(os.environ.get("ADAPTIVE_FULL_K_MAX_REQS", "2"))
+_FULL_K_MAX_TOKENS = int(os.environ.get("ADAPTIVE_FULL_K_MAX_TOKENS", "32"))
+_MIN_DRAFT_SURVIVAL = float(os.environ.get("ADAPTIVE_MIN_DRAFT_SURVIVAL", "0"))
@@
         survival_probability = np.cumprod(stale_confidences.astype(np.float64), axis=1)
+        if _MIN_DRAFT_SURVIVAL > 0.0:
+            survival_probability = np.where(
+                survival_probability >= _MIN_DRAFT_SURVIVAL,
+                survival_probability,
+                0.0,
+            )
         steps = np.arange(self.num_speculative_steps)
@@
-        if num_reqs <= 2 and num_non_draft_tokens_total + max_draft_budget <= 32:
+        if (
+            num_reqs <= _FULL_K_MAX_REQS
+            and num_non_draft_tokens_total + max_draft_budget <= _FULL_K_MAX_TOKENS
+        ):
```

Defaults preserve current Opt5a. This is a tuning/diagnostic knob, not a top-5 throughput lever.

### 3.3 `overlay/vllm/dflash2_config.py` (new overlay for selector width/calibration)

Create the file and mount via §3.1:

```python
import os

from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig


class DFlash2SpeculatorConfig(DFlashSpeculatorConfig):
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2Speculator"
    )
    supports_watermarking = True

    @classmethod
    def adapt_draft_model_config(cls, spec) -> None:
        super().adapt_draft_model_config(spec)
        hf = spec.draft_model_config.hf_config
        old = getattr(hf, "dflash_config", None) or {}
        cfg = dict(old)
        changed = False
        for env_name, key, cast in (
            ("MUSE_DFLASH_SELECTOR_TOP_K", "selector_top_k", int),
            ("MUSE_DFLASH_OUTPUT_MULTIPLIER", "output_multiplier", float),
            ("MUSE_DFLASH_FINAL_LOGIT_SOFTCAP", "final_logit_softcapping", float),
        ):
            raw = os.environ.get(env_name)
            if raw:
                cfg[key] = cast(raw)
                changed = True
        if changed:
            hf.dflash_config = cfg
            inner = getattr(hf, "model", None)
            if inner is not None and hasattr(inner, "dflash_config"):
                inner.dflash_config = cfg
```

### 3.4 `overlay/vllm/triton_unified_attention.py` (new overlay for T1 prefill tile)

Copy the pinned image file into `overlay/vllm/triton_unified_attention.py`, then patch `unified_attention()` near its `BLOCK_M` computation:

```diff
--- a/vllm/v1/attention/ops/triton_unified_attention.py
+++ b/vllm/v1/attention/ops/triton_unified_attention.py
@@
     BLOCK_M = (
         16 if num_queries_per_kv <= 16 else triton.next_power_of_2(num_queries_per_kv)
     )
+    # Muse Glimmer GB10 prefill: GQA 16:1 otherwise forces BLOCK_Q=1.
+    # Keep decode/verify untouched (their max query length is <= 16).
+    if (
+        current_platform.is_cuda()
+        and not is_batch_invariant
+        and head_size == 128
+        and num_queries_per_kv == 16
+        and max_seqlen_q > 32
+    ):
+        BLOCK_M = 64   # BLOCK_Q=4; try 128 (Q=8) as a second variant
     BLOCK_Q = BLOCK_M // num_queries_per_kv
```

- Ensure `current_platform` is imported in the copied file (it is used elsewhere in vLLM attention code; verify before mounting). If not present, import `from vllm.platforms import current_platform`.
- First benchmark with `BLOCK_M=64` and existing `TILE_SIZE_PREFILL=32`; then optionally test `TILE_SIZE_PREFILL=64` under the same condition; watch Triton compile time/register spills and mixed prefill+decode batches.
- Mount path is added in §3.1. Do not combine with `VLLM_BATCH_INVARIANT=1` for the first test (the condition disables the override under batch invariance; baseline parity gate still applies).

### 3.5 `overlay/vllm/kv_cache_planning.py` — no patch recommended

The current overlay's `ratio=max_page_size//unpadded_page_size; if ratio>=2: block_size*=ratio` fixes only non-divisible hybrid page-size cases. Default Opt5a FP8 startup logs `kv cache group sizes (256,256,256,256,64)`: target and draft page sizes are already 128 KiB/divisible (target 256 tokens, draft 64 tokens; ratio 4), so this overlay is not in the prefill critical path. Do **not** modify it for the 32K/100K prefill target. If testing Opt5b int4/mismatched draft KV, keep the existing overlay and verify page/block math; `--block-size 16` is only a cached-prefix-granularity diagnostic (cold prefill changes ~±1–2%, cached TTFT already 0.42–0.65 s).

### 3.6 Flag/config snippets

**Batch-invariant diagnostic:**
```bash
VLLM_BATCH_INVARIANT=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
ATTN_BACKEND=TRITON_ATTN SPEC=1 SPEC_K=15 ADAPTIVE_VERIFY=1 KV=fp8 \
CACHE_TAG=bi-humming ./scripts/start-glimmer-spark.sh
```

**Kernel backend sweep (both keys always explicit):**
```bash
KERNEL_CONFIG='{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"flashinfer_b12x"}}' CACHE_TAG=w4a4-fib12x ./scripts/start-glimmer-spark.sh
KERNEL_CONFIG='{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"b12x"}}' CACHE_TAG=w4a4-b12x ./scripts/start-glimmer-spark.sh
KERNEL_CONFIG='{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"cutlass"}}' CACHE_TAG=w4a4-cutlass ./scripts/start-glimmer-spark.sh
KERNEL_CONFIG='{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"flashinfer_cutlass"}}' CACHE_TAG=w4a4-ficutlass ./scripts/start-glimmer-spark.sh
KERNEL_CONFIG='{"linear_backend_per_quant":{"nvfp4_w4a16":"flashinfer_cutedsl","nvfp4_w4a4":"humming"}}' CACHE_TAG=w4a16-cutedsl ./scripts/start-glimmer-spark.sh
```

**Capture extension to 1024 (k=15 secondary lever):**
```bash
COMPILATION_CONFIG='{"cudagraph_capture_sizes":[1,2,4,8,16,32,48,64,96,128,192,256,384,512,640,768,1024],"pass_config":{"fuse_norm_quant":true}}' \
CACHE_TAG=cap1024 ./scripts/start-glimmer-spark.sh
```

**Opt1 fallback preset (prefill-oriented):**
```bash
ADAPTIVE_VERIFY=0 ATTN_BACKEND=FLASHINFER MAX_BATCHED=8192 CACHE_TAG=fi8k ./scripts/start-glimmer-spark.sh
```

---

## 4. Verified External References (research scout)

- DFlash (ICML 2026): `https://icml.cc/virtual/2026/poster/64301`; arXiv `https://arxiv.org/abs/2602.06036`; DFlash2 vLLM PR `https://github.com/vllm-project/vllm/pull/52816`.
- BASTION tree-structured block diffusion drafting (NeurIPS 2026): `https://neurips.cc/virtual/2026/loc/sydney/poster/151263`; arXiv `https://arxiv.org/abs/2605.29727`.
- Windowed-MTP (draft-only SWA; DFlash2 already has SWA-2048; use draft-KV cost/break-even model): `https://arxiv.org/abs/2607.21535`.
- VERGE: Verifier Execution Regimes Break Greedy Equivalence in Speculative LLM Serving (NeurIPS 2026 workshop): `https://neurips.cc/virtual/2026/loc/sydney/178991`; OpenReview `https://openreview.net/forum?id=VlaOSoLEV1`.
- LLM-42: Enabling Determinism in LLM Inference with Verified Speculation (SOSP 2026): `https://dl.acm.org/doi/10.1145/3830418.3843901`; arXiv `https://arxiv.org/abs/2601.17768`.
- vLLM batch invariance docs: `https://docs.vllm.ai/en/stable/features/batch_invariance/` (updated 2026-12-17); FlashInfer issue #7937 `https://github.com/flashinfer-ai/flashinfer/issues/7937` (prefill batch dependence; decode fixed-split invariance).
- SGLang unified memory arena blog (2026-11-11): `https://www.lmsys.org/blog/2026-11-11-unified-memory/`; GB10 memory-path measurements: arXiv `https://arxiv.org/abs/2612.15161` (Expert Tiering on Unified Memory), `https://arxiv.org/abs/2610.13125` (CPU-GPU memory sharing).
- Sparse/approximate prefill candidates filtered as not lossless: MInference `https://arxiv.org/abs/2407.02490`, FlexPrefill `https://arxiv.org/abs/2502.20766`, SpargeAttn `https://arxiv.org/abs/2502.18137`, XAttention `https://arxiv.org/abs/2503.16428`, SnapKV `https://arxiv.org/abs/2404.14469`, RazorAttention `https://arxiv.org/abs/2407.15891`; SageAttention3 `https://arxiv.org/abs/2505.11594`.
- GB10 UMA negative results: DirectKV/SuperInfer/Strata/ECHO assume separate HBM+DRAM or sparse attention and are not a fit for GB10 unified memory; CPU+GPU bandwidth is non-additive (223–229 GB/s combined vs ~233 GB/s GPU-only).

---

## 5. Execution order (recommended)

1. Apply §3.1 `scripts/start.sh` patch; run no-restart Step 0 probe; store evidence.
2. Run Step 1 (`SPEC=0`) → Step 2 (`VLLM_BATCH_INVARIANT=1`) to identify/fix root cause; if fix works, recapture deterministic reference and measure throughput cost.
3. If batch-invariant is slow/unsupported, run Step 3 kernel/attention isolation in order: W4A4 swaps, W4A16 swaps, attention backend, KV-bf16 control, fusion/eager control; choose the fastest deterministic configuration and recapture reference.
4. Run top-5 levers in order 2 → 3 (block-only first) → 4 → 1 → 5; after each candidate, check parity/distribution, needles/long_realistic, C1/capacity, memory watchdog, startup log backend/pool lines; update `control-plane/PLAN.md` and `ledger.jsonl`.
5. Only after a lossless winner is established, consider capture-1024 / Opt1 fallback / Opt5b lossy trade and long-KV soaks (detached).

---

## Appendix A — Proposed `control-plane/scripts/determinism_probe.py` (not applied)

```python
#!/usr/bin/env python3
"""Repeat-determinism and first-divergence logprob probe for Muse Glimmer."""
import argparse, json, os, sys, uuid, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_muse as bm

BASE = os.environ.get("MUSE_BASE_URL", "http://127.0.0.1:8806")
MODEL = os.environ.get("MUSE_MODEL", "muse-glimmer-1.5-30b")
SEED = 20261219


def post(path, body, timeout=1800):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def _tid(entry):
    tok = entry.get("token") or ""
    if tok.startswith("token_id:"):
        return int(tok.split(":", 1)[1])
    return entry.get("token_id")


def margin_from_entry(entry):
    if not entry:
        return None
    vals = []
    if _tid(entry) is not None:
        vals.append((_tid(entry), float(entry["logprob"])))
    for alt in entry.get("top_logprobs") or []:
        tid = _tid(alt)
        if tid is not None:
            vals.append((tid, float(alt["logprob"])))
    d = {}
    for tid, lp in vals:
        d[tid] = max(lp, d.get(tid, -1e30))
    ordered = sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(ordered) < 2:
        return {"top1_id": ordered[0][0], "top1_lp": ordered[0][1],
                "top2_id": None, "top2_lp": None, "margin": None}
    return {"top1_id": ordered[0][0], "top1_lp": ordered[0][1],
            "top2_id": ordered[1][0], "top2_lp": ordered[1][1],
            "margin": ordered[0][1] - ordered[1][1]}


def chat_once(messages, tools, max_tokens):
    body = {
        "model": MODEL, "messages": messages, "max_tokens": int(max_tokens),
        "temperature": 0.0, "seed": SEED, "stream": False,
        "reasoning_effort": "low", "include_reasoning": True,
        "logprobs": True, "top_logprobs": 20,
        "return_token_ids": True, "return_tokens_as_token_ids": True,
        "cache_salt": uuid.uuid4().hex,
    }
    if tools:
        body["tools"] = tools
    data = post("/v1/chat/completions", body)
    ch = data["choices"][0]
    msg = ch.get("message") or {}
    lp = ch.get("logprobs") or {}
    return {
        "prompt_token_ids": data.get("prompt_token_ids") or [],
        "token_ids": ch.get("token_ids") or [],
        "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
        "content": msg.get("content") or "",
        "finish": ch.get("finish_reason"),
        "usage": data.get("usage") or {},
        "logprobs": lp.get("content") or [],
    }


def score_prefix(prompt_ids, reps=3):
    rows = []
    for _ in range(reps):
        body = {
            "model": MODEL, "prompt": prompt_ids, "max_tokens": 1,
            "temperature": 0.0, "seed": SEED, "stream": False,
            "prompt_logprobs": 20, "add_special_tokens": False,
            "cache_salt": uuid.uuid4().hex,
        }
        data = post("/v1/completions", body)
        plp = data.get("prompt_logprobs") or []
        last = plp[-1] if plp else None
        vals = sorted(((int(k), float(v["logprob"])) for k, v in (last or {}).items()),
                      key=lambda kv: (-kv[1], kv[0]))
        rows.append({
            "n": len(vals),
            "top1_id": vals[0][0] if len(vals) > 0 else None,
            "top1_lp": vals[0][1] if len(vals) > 0 else None,
            "top2_id": vals[1][0] if len(vals) > 1 else None,
            "top2_lp": vals[1][1] if len(vals) > 1 else None,
            "margin": (vals[0][1] - vals[1][1]) if len(vals) > 1 else None,
            "top20": vals[:20],
        })
    return rows


def run_repeat(args):
    suite = json.load(open(os.path.join(bm.ROOT, "prompts/muse_prompts.json")))
    prompts = []
    for ps in args.prompt_set.split(","):
        prompts.extend(bm.select_prompts(suite, ps))
    out = []
    for entry in prompts:
        messages = bm.build_prompt_messages(entry, suite)
        tools = bm.resolve_tools(entry, suite)
        max_tokens = int(args.max_tokens or entry.get("max_tokens", 256))
        runs = []
        for _ in range(args.runs):
            try:
                runs.append(chat_once(messages, tools, max_tokens))
            except Exception as e:
                runs.append({"error": repr(e)})
        seqs = [tuple(r.get("token_ids") or []) for r in runs]
        unique = sorted(set(seqs))
        div = None
        if len(unique) > 1:
            base = runs[0].get("token_ids") or []
            other = next(r for r in runs if (r.get("token_ids") or []) != base)
            b = other.get("token_ids") or []
            j = next((i for i, (x, y) in enumerate(zip(base, b)) if x != y), min(len(base), len(b)))
            div = {
                "index": j,
                "tokens": [r.get("token_ids")[j] if j < len(r.get("token_ids") or []) else None for r in runs],
                "margins": [margin_from_entry(r["logprobs"][j]) if len(r.get("logprobs") or []) > j else None for r in runs],
                "prefix_token_ids": (runs[0].get("prompt_token_ids") or []) + base[:j],
            }
        out.append({
            "id": entry.get("id"), "runs": args.runs,
            "exact_runs": len(unique) == 1, "unique_sequences": len(unique),
            "completion_tokens": [r.get("usage", {}).get("completion_tokens") for r in runs],
            "token_counts": [len(r.get("token_ids") or []) for r in runs],
            "token_sha256": [bm.sha256_text(json.dumps(r.get("token_ids") or [])) for r in runs],
            "first_divergence": div,
            "errors": [r.get("error") for r in runs if r.get("error")],
        })
        print(json.dumps(out[-1], ensure_ascii=False), flush=True)
    if args.out:
        json.dump({"base_url": BASE, "model": MODEL, "seed": SEED,
                   "prompt_set": args.prompt_set, "rows": out},
                  open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("repeat")
    r.add_argument("--prompt-set", default="gold_prompts,long_prompts")
    r.add_argument("--runs", type=int, default=10)
    r.add_argument("--max-tokens", type=int, default=None)
    r.add_argument("--out", default="results/determinism_repeat.json")
    r.set_defaults(fn=run_repeat)
    s = sub.add_parser("score")
    s.add_argument("--prefix-file", required=True)
    s.add_argument("--reps", type=int, default=3)
    s.set_defaults(fn=lambda a: print(json.dumps(score_prefix(json.load(open(a.prefix_file)), a.reps), indent=1)))
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
```
