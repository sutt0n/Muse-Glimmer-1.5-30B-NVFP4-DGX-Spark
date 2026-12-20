# PLAN — Layer 3 control plane for Muse Glimmer 1.5 30B on DGX Spark (GB10)

**Date:** 2026-12-19
**Local workspace:** `/Users/jojo/code/glimmer-ultimate-spark/control-plane`
**Spark target:** `gn100-407a.local:~/glimmer-ultimate-spark/control-plane`
**Base recipe:** `tonyd2wild/Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark` @ `8716dad`, managed by
BaseSetup in the recipe tree (we do not edit `scripts/`, `bench/`, `overlay/`, `tools/`,
`results/`, `README.md`, or root recipe files).
**Server contract:** existing OpenAI-compatible server at **`http://127.0.0.1:8806`**, model
**`muse-glimmer-1.5-30b`**, **no authentication**, `reasoning_effort: low`.
**Non-disruptive constraint:** **do not start or stop the Muse server here, and do not touch
Qwen4 on `:8014`.** Run these gates only after the operator has swapped Qwen4 for the Muse
server. The harness only talks HTTP to the already-healthy server; it never launches/stops a
container.

---

## 1. Targets, constraints, quality policy

| Priority | Metric | Target / gate | Evidence in control plane |
|---|---|---|---|
| 1 | C1 deterministic decode on realistic prompt suite | median **>= 80 tok/s OR <= 78 ms/step** (`temperature=0`, `reasoning_effort=low`, 8 short coding/prose/tool/multi-turn prompts) | `configs/baseline-c1.json`, `configs/capacity-sweep.json` (`c1` section) |
| 2 | C4 capacity | code >=334.9 tok/s, prose >=113.6 tok/s aggregate; 0 errors, 0 preemptions | `configs/capacity-sweep.json` |
| 2 | C32 capacity | code **>=1,128.1** tok/s, prose **>=515.3** tok/s aggregate; 0 errors, 0 preemptions | `configs/capacity-sweep.json` |
| 2 | C64 capacity | code **>=1,273.4** tok/s, prose **>=762.9** tok/s aggregate; 0 errors, 0 preemptions | `configs/capacity-sweep.json`, optional soak |
| 3 | Cold prefill + TTFT | 4K <=3.0 s, 8K <=4.5 s, 32K <=20 s, 64K <=40 s (extrapolated), 100K <=90 s; cached 64K/100K <=1.5 s with prefix hits | `configs/prefill-needles.json` |
| 3 | Long realistic prompts | coding/prose/tool/multi-turn 3K-4K-token docs answer correctly | `configs/prefill-needles.json` (`long_realistic`) |
| 3 | Needles | exact retrieval at **8K / 32K / 64K / 100K**, 3 vault codes + cached-prefix room follow-up | `configs/prefill-needles.json` (`needles`) |
| 4 | Concurrent full-KV soak | 8 × ~1M concurrent requests (~82-86% of 10.23M pool), exact vault code in each, 0 errors, 0 preemptions, no preemptions/watchdog trip | `configs/soak-full-kv.json`; optional `configs/soak-c64-kv.json` (64 × 131K) |
| 4 | Memory headroom | watchdog cap 110 GiB host-used => `MemAvailable` floor ~11.6 GiB; recipe steady ~17 GiB; startup guard 6 GiB | `scripts/mem_spark.sh`, memory blocks in every config |
| 5 | Greedy parity | exact equality (content, tool_calls, finish, completion_tokens) on **gold prompts + longer 4K/8K prompts** vs captured reference | `configs/parity-gold.json` |
| 5 | Startup | existing-server health check; reference warm boot 347 s, first boot 558 s; cold weight I/O floor 3.15 s | `THEORY.md` §5 |

**Quality policy:** lossless relative to the default recipe for gates; changes claiming
losslessness must pass exact greedy parity. Optional `KV=int4_per_token_head` (17.52M KV) is a
labelled lossy trade (upstream 4/4 needles up to 100K, slower prefill/tool TTFT) and is not
the default gate config. Reasoning is always on and included in completion tokens.

**Hard constraints:** no auth; native 1,048,576 context per request; 121.63 GiB unified memory;
`MEM_FRAC=0.84` default (102.17 GiB vLLM budget); one GPU job at a time (`scripts/queue.sh`);
do not force-kill a server mid-batch; detach long queues/soaks so they survive agent restarts.

---

## 2. What exists in `control-plane/`

```
control-plane/
  PLAN.md                         this runbook + experiment log
  THEORY.md                       ceilings, arithmetic, memory/KV ledger
  ledger.jsonl                    empty until runs; one JSON line per bench run
  inference-optimisation-skill/   cloned sybil-solutions repo @ fda968e
  configs/
    ceiling-muse-gb10.json        config for stock scripts/ceiling.py + scripts/ceiling_muse.py
    config-existing-server.json   adapted skill example (Muse host/model/effort/0-auth/watchdog)
    baseline-c1.json              deterministic C1 baseline
    capacity-sweep.json           C1 + C4/C32/C64 closed-loop capacity sweep
    prefill-needles.json          long realistic prompts + cold/cached prefill + needles
    parity-gold.json              exact greedy parity gold + longer prompts
    soak-full-kv.json             8 x ~1M concurrent full-KV soak
    soak-c64-kv.json              optional 64 x 131K full-KV/max-seqs soak
    gate-all.json                 gate runner stage plan
  prompts/
    muse_prompts.json             short prompts, workloads, long prompts, gold prompts, tool defs
  results/                        output JSONs (created; empty until runs)
  scripts/
    bench_muse.py                 adapted skill bench: all sections + ledger + watchdog
    ceiling.py                    stock skill ceiling calculator (source copy)
    ceiling_muse.py               Muse-specific ceiling calculator (DFlash block draft, mixed prefill, KV/memory)
    gate_runner.py                thin stage orchestrator (never starts/stops server)
    mem_spark.sh                  unified-memory probe for watchdog (host / container)
    queue.sh                      serialized portable queue (flock or mkdir lock)
```

**No server launch/stop code exists in `control-plane/scripts/`.** Server startup remains the
operator/BaseSetup recipe (`scripts/start.sh` / `scripts/start-glimmer-spark.sh`), run only when
Qwen4 is swapped out.

---

## 3. Prompt suite and gate design

### 3.1 Short realistic prompt suite (`prompts/muse_prompts.json:short_prompts`)

Eight fixed prompts, two per category, all `reasoning_effort=low`:

- **code:** LRU cache with pytest tests; bug-fix Python retry helper (swallows KeyboardInterrupt,
  off-by-one final attempt).
- **prose:** TCP congestion control ~350 words; B-tree vs LSM-tree comparison with table.
- **tool:** get_weather Atlanta in Fahrenheit; calculator `48213 * 977`. Tools are passed as
  `tools`; no `tool_choice` (vLLM does not enforce it on Muse).
- **multi-turn:** code-review conversation (user → assistant → user rewrite with set); retry
  policy conversation with changed constraints (exactly 4 bullets).

C1 deterministic baseline runs all 8 with `temperature=0.0`, `seed=0`, `max_tokens` per prompt
(512/256), computes median tok/s and median ms/step from vLLM spec-decode counters, and passes if
`median_tps >= 80` **or** `median_ms_step <= 78` with no request/loop failures.

### 3.2 Long realistic prompts (`prompts/muse_prompts.json:long_prompts`)

Generated deterministically (`doc_tokens` 3072-4096) in four flavors: coding file review,
technical prose report, tool operations log, multi-turn meeting notes. Each has an inserted
marker/expected answer or tool call; `long_realistic` gate checks it, reports TTFT/prefill
tok/s and decode tok/s. For multi-turn, the long notes are followed by an assistant ack and a
final user question.

### 3.3 Capacity sweep (`capacity-sweep.json`)

Closed-loop workers per level (unique `[req <nonce>]` prefix defeats prefix cache), workloads
`code`, `prose`, `tool`, `multi_turn` at **C4, C32, C64** with Meta sampling (`temperature=1.0,
top_p=0.95, top_k=64`) matching the upstream sweep. Records aggregate tok/s from
`vllm:generation_tokens_total` over a steady window, per-stream decode, TTFT median/p90,
draft acceptance, errors, preemptions, looping, tool calls. Stop conditions: no errors, no
preemptions, targets met. The same config also runs the deterministic C1 baseline first.

### 3.4 Prefill, needles, and long prompts (`prefill-needles.json`)

- **Cold prefill:** unique nonce prompt at 4K/8K/32K/64K/100K, `max_tokens=1`, temperature 0;
  measures `prompt_tokens / TTFT` and enforces per-length TTFT targets.
- **Cached prefill:** repeats the same 64K/100K doc with a different question; requires
  `vllm:prefix_cache_hits_total > 0` and TTFT <=1.5 s. Never reports cached time as cold.
- **Needles:** 8K/32K/64K/100K unique docs with 3 random 7-character vault codes spread at
  ~33/66/91% depth plus a meeting room at ~82%; asks for all codes (exact substring checks)
  and at 100K reuses the prefix to ask the meeting room (cached-prefix retrieval).
  Actual `prompt_tokens` come from server usage; nominal sizes are approximate.

### 3.5 Concurrent full-KV soak (`soak-full-kv.json`)

8 concurrent requests, each generated ~1,048,576 tokens with a unique vault code near the end,
`max_tokens=256` (reasoning is always on, so 256 lets the answer surface), `request_timeout_s`
18000 (5 h). Sum of actual `prompt_tokens` is compared against the 10.23M FP8 pool; gate requires
75-100% fill, exact retrieval in every request, 0 errors, 0 preemptions, and no memory-watchdog
trip. Optional `soak-c64-kv.json`: 64 concurrent × 131K tokens (~same 8.4M token fill) to
exercise `MAX_SEQS=64` and the KV pool concurrently. Long-running; detach with `setsid nohup`.

### 3.6 Exact greedy parity (`parity-gold.json`)

Greedy (`temperature=0.0`, `seed=20261219`, `reasoning_effort=low`) on 4 short gold prompts
(gold code merge_intervals, prose RAM/VRAM 3 bullets, tool calculator, multi-turn retry) plus
longer gold prompts (4K code with `PARITY_TOKEN`, 8K prose with codename) plus the four
`long_prompts` (4K code, 4K prose, 3K tool log, 4K multi-turn notes). Exact comparison on
`content`, `tool_calls`, `finish_reason`, `completion_tokens`; hashes recorded for both content
and reasoning. Capture a baseline reference **once** before testing kernels/config candidates:

```bash
python3 scripts/bench_muse.py run configs/parity-gold.json \
  --capture-ref results/greedy_ref_opt5a.json
```

Then compare any candidate:

```bash
python3 scripts/bench_muse.py run configs/parity-gold.json \
  --ref results/greedy_ref_opt5a.json
```

If a parity mismatch occurs after a kernel/spec change, compare logits/top-2 at the first
divergence before declaring a bug (skill methodology); tie-level numerical divergence is
expected occasionally across different M-row kernels.

### 3.7 Memory watchdog (`scripts/mem_spark.sh`)

Every config runs `bash scripts/mem_spark.sh host` every 2 s; it prints
`MemTotal - MemAvailable` from `/proc/meminfo`. `cap_gib=110` means `MemAvailable` below
~11.6 GiB trips the watchdog, sets `MEM_CAP`, aborts in-flight streams, and fails the run.
Recipe steady `MemAvailable` under C64/500K is ~17 GiB; startup guard in `start.sh` requires
`MEM_FRAC*121.6 + 6 GiB` free. Run the harness **on the Spark host**; if run from the local
Mac against a remote URL, the host probe would read the wrong machine. `container` mode
(`mem_spark.sh container muse-glimmer`) is diagnostic only on GB10 unified memory because
cgroups do not see all GPU allocations.

---

## 4. Muse quirk handling (vLLM)

Measured in the recipe's `bench/quirks.py` (`results/quirks_final.json`); the adapted harness
encodes these rules:

| Request option | Observed behavior | Harness handling |
|---|---|---|
| `reasoning_effort: "low"` | Fast, short reasoning (~64 tokens; 1.4 s for 17×23) | All configs default `reasoning_effort: "low"` (in `extra_body` too) |
| Omitting `reasoning_effort` | Defaults to longest setting (`xhigh`; ~421 tokens, 10.3 s) | Never omit; `Server` injects low if absent |
| `"none"`, `"minimal"` | HTTP 400 (`Expected one of: low, medium, high, xhigh`) | Never send; quirks probe verifies 400 |
| `"LOW"` wrong case | HTTP 400 validation error (schema literal error) | Use lowercase only |
| `chat_template_kwargs: {"enable_thinking": false}` | Ignored; model still reasons | Do not use; use `reasoning_effort: low` |
| `tool_choice: "none"` with `tools` | Still writes a tool call | Remove `tools` instead; harness never sends `tool_choice` |
| named `tool_choice` / `"required"` | Not enforced by vLLM on Muse | Harness passes `tools` only; checks returned `tool_calls` |
| `response_format` json_object / json_schema | Not enforced on vLLM (SGLang enforces json_schema) | Ask for JSON in the prompt; strip fences in checks; harness never relies on `response_format` |
| `usage.completion_tokens_details.reasoning_tokens` | Always 0 | Measure reasoning via `reasoning_chars` from stream deltas; `completion_tokens` includes reasoning |
| Answer/reasoning fields | Answer in `message.content`, reasoning in `message.reasoning` | Stream parser reads both `reasoning` and `reasoning_content` |
| `stop` sequences | Can truncate answers mid-number (probe `stop ['5']`) | Harness sends no `stop` |
| Auth | None; `start.sh` binds `0.0.0.0:8806` | Default `127.0.0.1:8806`, no auth headers; keep on private network |
| Streaming/spec tokens | Multiple tokens per SSE chunk | Token counts always from `usage`; acceptance/step from `/metrics` deltas |

Quirks probe section (`"quirks": {...}` in a config or `bench_muse.py run ... --only quirks`)
verifies the hard contract (low works, invalid efforts 400) and records the known
non-enforced options informationally.

---

## 5. Exact commands (once Muse server is healthy on `127.0.0.1:8806`)

Run from the control-plane directory on the Spark (sync/copy `control-plane/` to
`~/glimmer-ultimate-spark/control-plane` first; local path is
`/Users/jojo/code/glimmer-ultimate-spark/control-plane`). **Do not run until the operator has
swapped Qwen4 and the server is up.** The harness never starts/stops anything.

```bash
cd ~/glimmer-ultimate-spark/control-plane   # Spark target
# local workspace equivalent: cd /Users/jojo/code/glimmer-ultimate-spark/control-plane

# 0. Offline sanity (safe locally, no server contact)
python3 scripts/ceiling.py configs/ceiling-muse-gb10.json
python3 scripts/ceiling_muse.py configs/ceiling-muse-gb10.json
python3 scripts/bench_muse.py validate configs/baseline-c1.json
python3 scripts/gate_runner.py --plan configs/gate-all.json --dry-run

# 1. Health / model presence (read-only; no server start)
python3 - <<'PY'
import json, urllib.request
d = json.load(urllib.request.urlopen("http://127.0.0.1:8806/v1/models", timeout=15))
print([m["id"] for m in d["data"]])
PY

# 2. Capture the greedy parity reference ONCE on the baseline/default recipe
python3 scripts/bench_muse.py run configs/parity-gold.json \
  --capture-ref results/greedy_ref_opt5a.json

# 3. Deterministic C1 baseline (target >=80 tok/s OR <=78 ms/step)
python3 scripts/bench_muse.py run configs/baseline-c1.json \
  --out results/baseline-c1.json

# 4. C1/C4/C32/C64 capacity sweep (errors=0, preemptions=0)
python3 scripts/bench_muse.py run configs/capacity-sweep.json \
  --out results/capacity-sweep.json

# 5. Long realistic prompts + cold/cached prefill + 8K/32K/64K/100K needles
python3 scripts/bench_muse.py run configs/prefill-needles.json \
  --out results/prefill-needles.json

# 6. Full fast-gate plan (baseline + capacity + prefill/needles + parity compare)
python3 scripts/gate_runner.py --plan configs/gate-all.json
#    On the very first baseline pass, gate_runner can also capture parity:
# python3 scripts/gate_runner.py --plan configs/gate-all.json \
#   --capture-parity results/greedy_ref_opt5a.json

# 7. Full-KV soak — long (hours); run detached, do not force-kill server
setsid nohup python3 scripts/bench_muse.py run configs/soak-full-kv.json \
  --out results/soak-full-kv.json > results/soak-full-kv.log 2>&1 < /dev/null &
disown
# Optional C64 64x131K soak:
setsid nohup python3 scripts/bench_muse.py run configs/soak-c64-kv.json \
  --out results/soak-c64-kv.json > results/soak-c64-kv.log 2>&1 < /dev/null &
disown
# Or run all stages including soaks via gate_runner (foreground or detached):
# setsid nohup python3 scripts/gate_runner.py --plan configs/gate-all.json --include-soak \
#   > results/gate-all.log 2>&1 < /dev/null & disown

# 8. Inspect ledger/results
python3 scripts/bench_muse.py show
cat results/baseline-c1.json | python3 -m json.tool | head -80
```

For A/B hill-climbing once baseline gates pass (one change per config, interleaved controls
`ctl cand ctl`):

```bash
# create configs/cand-*.json from the current best; queue serializes GPU runs
scripts/queue.sh baseline-c1 cand-opt5b baseline-c1
# long-context or soak flags:
BENCH_FLAGS="--only prefill,needles" scripts/queue.sh prefill-needles prefill-needles-cand prefill-needles
```

What to run first after a candidate wins: repeat C1/control comparison, then the full
`gate_runner.py --plan configs/gate-all.json` (includes parity compare), then soak if KV or
concurrency changed. Run `parity-gold` with `--ref results/greedy_ref_opt5a.json` for every
change claiming losslessness.

---

## 6. Experiment log (to be filled by runs)

The skill requires every experiment, including failures, to be logged here. All runs below
were on the healthy default Opt5a Muse server (`127.0.0.1:8806`, `MEM_FRAC=0.84`,
`MAX_SEQS=64`, `MAX_BATCHED=8192`, `SPEC_K=15`, adaptive verification, `TRITON_ATTN`, Humming
NVFP4, 67.97 GiB / 10,166,937-token FP8 KV pool).

| # | Date | Config / one change | C1 tok/s (ms/step, accept) | C32/C64 tok/s | Prefill/needles | Parity | Mem peak/avail | Verdict + reason |
|---|---|---|---|---|---|---|---|---|
| 0 | 2026-12-19 | Baseline Opt5a verification + deterministic C1 (`results/baseline-c1.json`) | **97.24 / 75.235 ms / 7.306** | — | — | — | 103.97 / 17.66 GiB | **PASS** C1 (target >=80 tok/s OR <=78 ms/step); flags match Opt5a exactly (key `vllm:` metrics present); `MemAvailable` 17 GiB headroom |
| 1 | 2026-12-19 | Original short capacity gate (`configs/capacity-sweep.json`, C64 15 s / 512 tok) — `results/capacity-sweep.json` (first run) | 97.195 / 74.785 ms / 7.125 | C4 code 348.1, prose 114.6; C32 code 1199.3, prose 575.2; C64 code 1075.9, prose 697.7 | — | — | 103.99 / 17.64 GiB | **FAIL C64 targets only** (1273.4 / 762.9); C4/C32 pass, errors=0, preemptions=0. Short 512-token/15 s window over-weights prefill turnover at C64 |
| 2 | 2026-12-19 | C64 upstream protocol diagnostic (`configs/capacity-c64-upstream.json`, 30 s / 2048 tok) — `results/capacity-c64-upstream.json` | — | C64 code **1277.9**, prose **776.9** | — | — | 104.13 / 17.50 GiB | **PASS** both C64 targets; confirms C64 failure was gate protocol, not recipe |
| 3 | 2026-12-19 | Capacity gate with C64 updated to upstream protocol (30 s / 2048 tok) — `results/capacity-sweep.json` | **92.715 / 73.82 ms / 6.758** | C4 code 389.2, prose 117.7; C32 code 1137.7, prose 567.7; C64 code **1276.1**, prose **790.0** | — | — | 104.17 / 17.46 GiB | **PASS** all C4/C32/C64 targets; 0 errors, 0 preemptions; C1 ms/step 73.82 is 0.24 ms above the 73.58 ms floor |
| 4 | 2026-12-19 | Long realistic + prefill + needles (`configs/prefill-needles.json`) — `results/prefill-needles.json` | — | — | 4K 1.791 s / 2440 tok/s; 8K 3.571 s / 2404; 32K 16.147 s / 2098; 64K 39.451 s / 1714; 100K 71.568 s / 1440; cached 64K 0.254 s, 100K 0.418 s; needles 5/5; long_realistic 4/4 | — | 104.11 / 17.52 GiB | **PASS** all gates; cold and cached timings separated; 100K cached retrieval room=True |
| 5 | 2026-12-19 | Greedy parity reference capture (`configs/parity-gold.json --capture-ref results/greedy_ref_opt5a.json`) | — | — | — | 10/10 captured | 104.03 / 17.60 GiB | Captured reference before baseline runs; `results/parity-greedy-gold-long.json`; baseline reference exists |
| 6 | 2026-12-19 | Greedy parity compare repeated 3x against same reference (`results/parity-check*.json`) | — | — | — | **3/10** on all 3 repeats | 104.12 / 17.51 GiB | **FAIL / baseline nondeterminism**: same config, same prompt, temp=0 produces different outputs across repeats (`gold_multi_turn_retry` content differs; reasoning/completion token counts differ). See determinism probe row 7 |
| 7 | 2026-12-19 | Direct repeat probe of `gold_multi_turn_retry`: temp=0, fixed seed, unique `cache_salt`, and `top_k=1` | — | — | — | same request varied: ct 73/101/175/165 without salt; 77/224/173/82 with `top_k=1` | — | **Root evidence:** not prefix-cache-only and not sampling-parameter-only; baseline greedy output is numerically nondeterministic on this server (likely FP4/Humming or spec-decode path near ties). Parity gate is blocked pending determinism investigation; no candidate kernel claim can rely on exact parity yet |

| 8 | 2026-12-19 | Phase 0 no-restart raw-token/top-20 probe on Opt5a (`results/det_baseline.json`, `determinism_probe.py`) | — | — | — | **2/6 prompts exact**, 15/30 runs matched, 20 unique; teacher-forced `/v1/completions` at 689-token prefix varied ~0.15–0.19 nat across 3 reps | — | Confirms target logits vary pre-decode; nondeterminism is not a text/hash-only artifact. |
| 9 | 2026-12-19 | Phase 0 `SPEC=0` isolation (`CACHE_TAG=nospec-humming`, `results/det_spec0.json`) | — | — | — | **2/6 exact**, 31/60 matched, 31 unique; 4 prompts had 6–10 unique sequences | — | **Target AR forward itself is nondeterministic**; DFlash-2 speculation is not the sole cause. |
| 10 | 2026-12-19 | Phase 0 `VLLM_BATCH_INVARIANT=1` full Opt5a spec (`CACHE_TAG=bi-humming`, `results/det_batch_invariant.json`, `parity-determinism-*`) | **85.19 tok/s / 105.83 ms / 9.072** (`results/baseline-c1-bi-humming.json`) | — | — | **6/6 exact, 60/60 runs**; top-1/top-20 max delta 0.0; reference capture 10/10, independent compare 10/10; concurrent 16/16 exact | 104.41 / 17.5 GiB | **Deterministic**, CUTLASS W4A4 succeeded (no emulation); C1 cost +43% ms/step (target <=78 missed). Batch-invariant is canonical parity proof but too slow for production base. |
| 11 | 2026-12-19 | Phase 0 non-batch-invariant deterministic backend screen A–E (`results/det_*.json`, `baseline-c1-*`) | **E3 cutedsl+b12x: 106.99–107.27 tok/s / 79.355–79.555 ms / 8.562** (run2 79.355 ms); E4 marlin+b12x 103.07 / 80.92 | baseline C4 364.4/105.3; C32 1023.6/475.7; C64 1092.2/626.2 | baseline E3: 4K 2.043s, 8K 5.265s, 32K 23.019s, 64K 52.899s, 100K 92.140s; cached .235/.402s; needles 5/5; long 4/4 | **6/6 exact, 30/30**, 0.0 logprob deltas; E3 reference `results/greedy_ref_deterministic_cutedsl-b12x.json` capture 10/10 + compare 10/10 | 105.14 / 16.49 GiB; KV 69.16 GiB/10,345,934 | **Selected deterministic base E3** (W4A16 flashinfer_cutedsl + W4A4 b12x, `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=bf16_fp4_cute_dsl_gemm`, no BI); misses C1 ≤78 ms by ~1.4–1.6 ms and C32/C64/prefill targets remain below Opt5a. Both Humming backends must be replaced for determinism (A/B/C are nondeterministic). |
| 12 | 2026-12-19 | Phase 1 Lever 1 Triton prefill tile overlay on E3 (`BLOCK_M=64` tileq4; `BLOCK_M=128` tileq8); overlay reverted (`dc6ed8f`) | tileq4 C1 103.245 tok/s / 80.265 ms / 8.364 (baseline E3 80.015 ms) | tileq4 C4 335.0/110.5; C32 1109.8/497.5; C64 1131.0/627.2 (0 err/preempt) | tileq4 32K 22.196s (−3.6%), 100K 80.270s (−12.9%), 64K 48.265s; needles 5/5; long 4/4. tileq8 32K 21.582s, 100K 74.539s but long 3/4 FAIL | tileq4 parity **3/10** vs E3 ref; candidate repeatable 10/10; 6/7 mismatches have reference margin >0.125 or out-of-top-2 → **not tie-eligible/lossless** | peak ≤105.34 / min avail ≥16.29 GiB | **REJECTED**: no prefill target (<12s/<45s) reached, parity/quality gate fails (tileq8 fails long_realistic), C4 code regresses; E3 baseline restored healthy. |
| 13 | 2026-12-19 | Phase 1 Lever 2 SPEC_K=7 on E3 (`CACHE_TAG=det-cutedsl-b12x-k7`; `configs/*-k7.json`; `results/e3-k7-*.json`) | C1 70.775–70.84 tok/s / 80.41–80.485 ms / 5.638 (baseline 106.39 / 80.015 / 8.562) | k7 C4 245.7/112.8; C32 1147.9/600.7; C64 1262.1/792.6 (0 err/preempt) | 4K 2.043s, 8K 5.756s, 32K 24.954s, 64K 56.802s, 100K 97.753s (cached .268/.439s); needles 5/5; long 4/4 | determinism 6/6, 30/30 exact, 0.0 deltas; parity repeats 10/10 exact; parity **3/10** vs E3 ref; 2/7 mismatches tie-level (ref margin 0.0–0.125), 5/7 reject | peak 104.99 / min avail 16.64 GiB; KV 68.61 GiB / 10,264,032 tokens; dflash2 FULL 11 graphs (vs 10 at k15) | **REJECTED/reverted**: C1 speed gate fails (70.8 tok/s), C4 code −32.6%, C4 prose and C64 code miss targets; C32/C64 prose +12–27% and C64 code +15.6% show q=8 draft-graph benefit; E3 baseline restored. |
| 14 | 2026-12-19 | Phase 1 Lever 2 screen SPEC_K=9 and SPEC_K=11 on E3 (C1 + capacity only; `results/e3-k9-*.json`, `e3-k11-*.json`) | k9 80.365 tok/s / 80.045 ms / 6.433; k11 95.33 tok/s / 78.64 ms / 7.532 | k9 C4 295.5/105.2, C32 992.9/517.7, C64 1205.4/742.3; k11 C4 302.4/109.3, C32 1087.6/538.7, C64 1190.8/713.7 | — (screen only) | not run (screen only) | peak 105.25 / 105.09; min avail 16.38 / 16.54 GiB; KV 68.93 / 68.58 GiB; dflash2 FULL 10/10 graphs | **NOT SELECTED**: k11 passes C1 gate (95.3 tok/s) but misses C4 code/prose, C32 code, C64 code/prose targets; k9 barely passes config C1 gate (80.4 tok/s) but misses all capacity targets except C32 prose; neither is better than k7 capacity or E3 baseline C1/parity. |
| 15 | 2026-12-19 | Phase 1 Lever 3 Config A `REJECTION_METHOD=block` on E3 (`CACHE_TAG=det-cutedsl-b12x-block`; `results/e3-block-*.json`) | fresh-tag C1 107.915 tok/s / 80.215 ms / 8.72; warm-cache block 104.56 / 80.30 / 8.227 == E3final 104.685 / 79.97 / 8.227 (baseline E3 Dec19 106.39 / 80.015 / 8.562) | C4 319.4/104.8; C32 1071.7/501.8; C64 1113.6/635.0; 0 err/preempt (E3 C4 364.4/105.3; C32 1023.6/475.7; C64 1092.2/626.2) | 4K 2.032s, 8K 5.480s, 32K 24.043s, 64K 55.032s, 100K 94.886s; cached .265/.410s; needles 5/5; long 4/4 | fresh parity **1/10** vs E3 ref; repeats 10/10 exact; det 30/30 exact, 0.0 deltas; candidate margins tie-side 3/9, reference-side tie-side 2/9, non-tie ref margins 0.1875–0.875 → fresh-tag parity reject. Warm-cache same-date block **10/10 exact == E3final** | peak 105.26 / min avail 16.37 GiB; KV 68.76 GiB/10,286,110 tokens (no draft logits cache; zero memory delta vs E3 variance) | **REJECTED**: C4 code −12.4% and no capacity target improvement vs E3; fails C4 code/prose, C32 code, C64 both; fresh-tag parity non-tie. Block itself is greedy-lossless when AOT cache/date match. |
| 16 | 2026-12-19 | Phase 1 Lever 3 Config B1 `DRAFT_SAMPLE_METHOD=probabilistic REJECTION_METHOD=block DRAFT_TEMP_SCALE=1.0` (`CACHE_TAG=det-cutedsl-b12x-problock1`; `results/e3-problock1-*.json`) | fresh-tag C1 100.695 tok/s / 80.53 ms / 8.23; warm-cache prob1 104.59 / 79.985 / 8.227 == E3final | C4 332.1/110.0; C32 1084.8/**541.2**; C64 1111.5/653.3; 0 err/preempt; draft_accept C32 code 51.54% vs E3 48.98%, prose 12.74% vs 10.88%, multi-turn 33.3% vs 27.13% (only C32 prose target 515.3 met) | 4K 2.034s, 8K 5.703s, 32K 24.700s, 64K 56.248s, 100K 96.790s; cached .270/.439s; needles 5/5; long 4/4 | fresh parity **1/10** vs E3 ref; repeats 10/10; det 30/30 exact, 0.0 deltas; candidate tie-side 3/9, ref tie-side 2/9, non-tie ref margins 0.1875–0.875. Warm-cache same-date prob1 **10/10 exact == E3final** | peak 105.18 / min avail 16.35–16.45 GiB; KV 68.1 GiB/10,187,353 tokens (−147,423 tokens / −0.99 GiB vs E3; draft logits cache ~0.723 GiB allocated) | **REJECTED**: C1 fresh −5.4%, C4 code −8.8%, prefill +3–5% slower; fails C4 code/prose, C32 code, C64 both targets; improves C32/C64 prose and acceptance. |
| 17 | 2026-12-19 | Phase 1 Lever 3 screen `DRAFT_TEMP_SCALE=2.0` and `5.0990195135927845` with probabilistic+block (`results/e3-problock2-*`, `e3-problock5-*`) | scale2 C1 110.625 / 80.325 / 9.136; scale5.099 C1 110.855 / 80.155 / 9.136 | scale2 C4 294.0/98.4; C32 1038.7/444.6; C64 1050.0/593.3. scale5.099 C4 77.0/69.6; C32 387.6/323.0; C64 483.3/393.2; 0 err/preempt | — (screen only, rejected) | det 30/30 exact, 0.0 deltas both; parity runs after UTC midnight prompt-date drift (4/10 vs Dec19 ref invalid; 1/10 vs same-date E3 current) | scale2 peak 105.19/16.44, KV 10,197,799 tokens; scale5.099 peak 104.97/16.66, KV 10,161,002 tokens | **REJECTED**: scale>1 hurts temp-1 acceptance (scale2 C32 prose accept 8.88% vs 12.74% at scale1; scale5.099 collapses C32 code 387.6 / prose 323.0). Scale 1.0 best; all scales deterministic at temp0. |
| 18 | 2026-12-19 | Lever 3 methodology controls: warm E3-AOT cache with block/prob1, and pinned-date parity (`results/e3-blockwarm-*`, `e3-problock1warm-*`, `e3-block-origtag-*`, `e3-final-pinned-parity.json`) | blockwarm/prob1warm/block-origtag/e3-restored C1 8.227 accept / ~104.6 tok/s / ~80.0 ms == E3final | — | — | (1) With same prompt date, blockwarm, prob1warm, block-origtag, e3-restored all **10/10 exact** vs e3-final current (equal prompt_token_ids_sha256); shows block + probabilistic temp0 are greedy-lossless vs E3 when AOT cache matches. (2) Muse chat template injects `current_date=strftime_now('%Y-%m-%d')`; UTC midnight flipped prompt token IDs (same count) for runs after ~18:00 CST, invalidating comparisons to Dec-19 reference. Pinning `chat_template_kwargs.current_date="2026-12-19"` in `configs/parity-determinism.json` restores prompt hash and **E3 final pinned parity 10/10 exact, repeats 10/10, ok**. (3) Fresh `CACHE_TAG` AOT compile artifacts also shift numerics non-tie (ref margins up to 0.875) even with identical config semantics — parity must compare same compiled artifact or recapture reference per tag. | peak 105.2–105.38 / min avail 16.25–16.43 GiB | E3 baseline restored healthy on `CACHE_TAG=det-cutedsl-b12x`; KV 69.05 GiB/10,329,316 tokens; final parity 10/10 pinned; no Lever 3 candidate beats E3/gates. |

| 19 | 2026-12-19 | Phase 1 Lever 4 DFlash2 selector overlay + top_k=32 (`overlay/vllm/dflash2_config.py`, `CACHE_TAG=det-cutedsl-b12x-topk32v2`; `results/e3-topk32v2warm-*`, `e3-topk32v2-parity.json`, `e3-topk32v2-parity-detail.json`, `e3-topk32v2-reference-margins.json`) | **104.01 tok/s / 80.545 ms / 8.227** (E3 screen baseline 105.325 / 79.575 / 8.227) | C32 code 973.7, prose 507.6; C64 code 1080.3, prose 670.3 (baseline 1020.4/501.2, 1099.3/639.8); 0 err/preempt | — (screen only; rejected) | Fresh config hash forces target AOT recompile -> parity **1/10** vs E3 ref; margin detail 6/9 non-tie >0.125 or out-of-top-2 (ref margins up to 0.8125). Transplanting E3 backbone+dflash_head AOT artifacts into new config-hash keys restores **10/10 exact**, repeats 10/10, det 6/6 30/30 0.0 deltas | screen mem peak 101.48 / min avail 20.15 GiB, KV 9,780,695 tokens (skip-mm/MEM_FRAC=0.74) | **REJECTED**: parity-exact warm state shows no C1 acceptance gain and no consistent C32/C64 gain; blueprint overlay needed base-adapter patch to apply under method=dflash |
| 20 | 2026-12-19 | Phase 1 Lever 4 D2 selector_top_k=64 (`CACHE_TAG=det-cutedsl-b12x-topk64v2`; `results/e3-topk64v2warm-*`) | **105.47 tok/s / 79.27 ms / 8.227** | C32 code 967.7, prose 505.7; C64 code 1088.4, prose 624.4; 0 err/preempt | — (screen only; rejected) | Warm E3 AOT transplant: **10/10 exact**, repeats 10/10; det 6/6 30/30 0.0 deltas | screen mem 101.33 / 20.30 GiB, KV 9,776,896 tokens | **REJECTED**: C1 accept identical (8.227); C32/C64 no improvement vs E3 baseline (code −5.2% / −1.0%, prose +0.9% / −2.4%) |
| 21 | 2026-12-19 | Phase 1 Lever 4 D3 topk64 + target-scale calibration (`OUTPUT_MULTIPLIER=0.19611613513818404`, `FINAL_LOGIT_SOFTCAP=20`; `CACHE_TAG=det-cutedsl-b12x-topk64cal`; `results/e3-topk64cal-c1.json`) | **58.395 tok/s / 81.335 ms / 4.787** | — (not run, rejected) | — | — | screen mem 101.28 / 20.35 GiB | **REJECTED on C1 screen**: acceptance collapses 42% (4.787 vs 8.227); target-scale logit calibration distorts draft ranking |
| 22 | 2026-12-19 | Lever 4 controls + restore (`results/e3-screen-baseline-*`, `control-e3skipmm-parity.json`, `e3-restored-final-*`, `det_e3-restored-final.json`) | restored E3 **102.745 tok/s / 81.165 ms / 8.227** | screen baseline C32 1020.4/501.2, C64 1099.3/639.8 | — | skip-mm/MEM_FRAC control 10/10 exact; restored E3 **10/10 exact**, repeats 10/10, det 6/6 30/30 0.0 deltas | restored mem peak 104.59 / min avail 17.04 GiB; KV 69.03 GiB / 10,326,467 tokens / 9.85x | **E3 restored healthy**: normal production profile, no MUSE_DFLASH flags, overlay mounted no-op; fast screen profile proven output-identical via skip-mm control |
| 23 | 2026-12-20 | Fast-boot screen helper (`scripts/start-screen.sh`: E3 env + `MEM_FRAC=0.74` + `--skip-mm-profiling`, warm `CACHE_TAG=det-cutedsl-b12x`) control (`results/boot-screen-control.txt`, `staircut-screen-control-*`) | screen control C1 **104.915 / 79.76 ms / 8.227** (baseline screen 105.325 / 79.575 / 8.227) | — | — | screen control parity **10/10 exact**, repeats 10/10 vs E3 ref | screen boot **227 s ready** (init 195.06 s) vs normal E3 restore **488 s ready** (init 456.50 s) => **261 s ready / 262 s init saved (53.5–55%)**; screen KV 9,784,493 tokens / 65.41 GiB ext / 9.33x; mem peak 101.05 / min avail 20.58 GiB | **ACCEPTED for text-only screening only**: skips ~4.4 min vision-encoder profiling; do NOT use for vision serving; final promotion still requires normal production-vision boot (MEM_FRAC=0.84, no skip-mm); same CACHE_TAG reuses warm E3 AOT (no cold-compile drift) |
| 24 | 2026-12-20 | StairCut A (env-gated overlay, **no C1 guard**: `MUSE_STAIRCUT=1`, widths 1,3,7,11,15, EWMA blend 0.2, ctx scales 0.35/0.10, min_gain 1.01; `results/boot-staircutA.txt`, `staircutA-*`) | 104.975 / 79.845 ms / 8.227 | — (not run, rejected) | — | parity **8/10 exact**, repeats **6/10** (gold_code ct 256 vs 218; prose repeat mismatch; multi_turn ct 179; long_multi_turn mismatch) | mem peak 101.14 / min avail 20.49 GiB | **REJECTED**: StairCut chose width 7 vs 15 at C1 (`staircut-decisions.log`), changing verify graph shape -> non-tie numerical drift and non-repeatable greedy output; C1 full-width fast path must be preserved |
| 25 | 2026-12-20 | StairCut A2 (`MUSE_STAIRCUT=1` + `MUSE_STAIRCUT_KEEP_C1_FULL=1`; `results/boot-staircutA2.txt`, `staircutA2-*`) | **104.765 / 79.87 ms / 8.227** (parity gate C1 104.75 / 79.95 / 8.227) | C32 code **1020.5**, prose **498.6**; C64 code **1105.8**, prose **625.4**; 0 errors/preemptions (E3 screen 1020.4/501.2, 1099.3/639.8) | — (screen only; rejected) | parity **10/10 exact**, repeats 10/10; C1 full path identical | mem peak 100.91–100.98 / min avail 20.65–20.72 GiB; KV 9,784,493 tokens | **REJECTED**: no meaningful gain (+0.1% C32 code, −0.5% C32 prose, +0.6% C64 code, −2.3% C64 prose); quantized staircase widths mostly picked width 3 at C32/C64 (decisions logged), matching upstream adaptive within noise |
| 26 | 2026-12-20 | StairCut B (`MUSE_STAIRCUT=1` + capture-aligned widths 1,2,3,5,7,11,15, ctx scales 0.5/0.15, `CTX_BELOW=1`, accept_blend 0.15, keep C1 full; `results/boot-staircutB.txt`, `staircutB-capacity-screen.json`) | 104.91 / 79.755 ms / 8.227 | C32 code **926.7**, prose **490.7**; C64 code **1097.3**, prose **629.4**; 0 errors/preemptions (vs E3 screen 1020.4/501.2, 1099.3/639.8) | — (screen only; rejected) | C1 path identical (parity not rerun; class already proven 10/10 with keep_c1_full) | mem peak 101.32 / min avail 20.31 GiB; KV 9,792,090 tokens | **REJECTED**: C32 code −9.2%, C32 prose −2.1%, C64 code −0.2%, C64 prose −1.6%; no full/production gates run |
| 27 | 2026-12-20 | StairCut full-gate decision + production E3 restore (`results/boot-restore-e3.txt`, `staircut-final-restored-*`) | restored E3 **104.83 / 79.895 ms / 8.227** | not rerun full capacity; screen capacity remains E3 baseline 1020.4/501.2, 1099.3/639.8 | — | restored E3 parity **10/10 exact**, repeats 10/10 vs E3 ref | restored boot **488 s ready** (init 456.50 s), health 200; KV 10,345,934 tokens / 69.03 GiB / 9.87x; mem peak 104.58 / min avail 17.05 GiB | **E3 production profile restored healthy**: normal MEM_FRAC=0.84, no `--skip-mm-profiling`, `MUSE_STAIRCUT` unset (overlay default-off byte-for-byte E3 path), no MUSE_DFLASH flags. No StairCut contender improved, so full gates (capacity-sweep/prefill-needles/5-repeat/determinism) and produc…
| 28 | 2026-12-20 | Phase 1 Lever 5 kernel screen **E1** (`KERNEL_CONFIG` W4A16 `flashinfer_cutedsl` + W4A4 `flashinfer_cutlass`; `CACHE_TAG=det-cutedsl-ficutlass` warm Phase-0 AOT; `results/boot-kernel-e1.txt`, `kernel-e1-*`, `det_kernel-e1.json`, `e3-kernel-e1-reference-margins.json`) | C1 **103.03 tok/s / 79.935 ms / 8.235** (capacity-screen C1 102.745 / 80.155 / 8.235; baseline E3 screen 105.325 / 79.575 / 8.227) | C32 code **1052.5** (+3.1%), prose **480.7** (−4.1%); C64 code **1192.0** (+8.4%), prose **650.2** (+1.6%); 0 errors/preemptions (E3 screen 1020.4/501.2, 1099.3/639.8) | — (screen only; rejected) | det **6/6, 30/30**, 0.0 logprob deltas; parity **3/10** vs E3 ref, repeats **10/10**; 7 mismatches: candidate tie-side 2/7, ref tie-side 1/7, non-tie candidate 0.1875–0.875 / ref 0.1875–0.875 → **reject** | screen boot 207 s (warm compile 0.57 s), KV 9,769,300 tokens; mem peak 101.18 / min avail 20.45 GiB | **REJECTED**: mixed capacity (+C64 code, −C32 prose) still far from targets; non-tie parity regression; no full/production gates. |
| 29 | 2026-12-20 | Phase 1 Lever 5 kernel screen **E2** (W4A16 `flashinfer_cutedsl` + W4A4 `flashinfer_b12x`; `CACHE_TAG=det-cutedsl-fib12x` warm Phase-0 AOT; `results/boot-kernel-e2.txt`, `kernel-e2-*`, `det_kernel-e2.json`, `e3-kernel-e2-reference-margins.json`) | C1 **95.24 tok/s / 82.795 ms / 7.958** (capacity-screen C1 94.77 / 83.28 / 7.958; E3 screen 105.325 / 79.575 / 8.227) | C32 code **949.4** (−7.0%), prose **480.3** (−4.2%); C64 code **1107.5** (+0.7%), prose **628.4** (−1.8%); 0 errors/preemptions | — (screen only; rejected) | det **6/6, 30/30**, 0.0 deltas; parity **3/10** vs E3 ref, repeats **10/10**; 7 mismatches: candidate tie-side 4/7, ref tie-side 1/7, non-tie candidate/ref 0.1875–0.875 → **reject** | screen boot 226 s (warm compile 0.65 s), KV 9,742,712 tokens; mem peak 100.78 / min avail 20.85 GiB | **REJECTED**: C1 slower (accept 7.958) and capacity worse across C32/C64 prose/code except C64 code +0.7%; non-tie parity regression; no full/production gates. |
| 30 | 2026-12-20 | Phase 1 Lever 5 kernel screen **E4** (W4A16 `marlin` + W4A4 `b12x`; `CACHE_TAG=det-marlin-b12x` warm Phase-0 AOT; `results/boot-kernel-e4.txt`, `kernel-e4-*`, `det_kernel-e4.json`, `e3-kernel-e4-reference-margins.json`) | C1 **93.84 tok/s / 80.5 ms / 7.595** (capacity-screen C1 92.78 / 81.415 / 7.595; accept drop 8.227→7.595) | C32 code **1010.3** (−1.0%), prose **428.1** (−14.6%); C64 code **1015.3** (−7.6%), prose **532.1** (−16.8%); 0 errors/preemptions | — (screen only; rejected) | det **6/6, 30/30**, 0.0 deltas; parity **2/10** vs E3 ref, repeats **10/10**; 8 mismatches: candidate tie-side 2/8, ref tie-side 2/8, non-tie margins 0.1875–0.75 → **reject** | screen boot 217 s (warm compile 0.61 s), KV 9,822,476 tokens; mem peak 100.99 / min avail 20.64 GiB | **REJECTED**: Marlin W4A16 lowers greedy acceptance and regresses all capacity (prose −15/−17%); non-tie parity regression; no full/production gates. Marlin W4A4 variants not pursued (W4A16 component already worse). |
| 31 | 2026-12-20 | Phase 1 Lever 5 kernel screen **D** (W4A16 `flashinfer_cutedsl` + W4A4 `cutlass`; `CACHE_TAG=det-cutedsl-cutlass` warm Phase-0 AOT; `results/boot-kernel-d.txt`, `kernel-d-*`, `det_kernel-d.json`, `e3-kernel-d-reference-margins.json`) | C1 **103.685 tok/s / 85.67 ms / 9.136** (capacity-screen C1 102.845 / 86.35 / 9.136; worst C1 ms/step, misses ≤78) | C32 code **1038.8** (+1.8%), prose **494.6** (−1.3%); C64 code **1096.3** (−0.3%), prose **666.4** (+4.2%); 0 errors/preemptions | — (screen only; rejected) | det **6/6, 30/30**, 0.0 deltas; parity **1/10** vs E3 ref, repeats **10/10**; 9 mismatches: candidate tie-side 3/9, ref tie-side 2/9, non-tie margins 0.1875–0.8125 → **reject** | screen boot 217 s (warm compile 0.58 s), KV 9,776,896 tokens; mem peak 101.16 / min avail 20.47 GiB | **REJECTED**: C1 85.67 ms/step (+6.1 ms vs E3), capacity near-neutral/mixed; non-tie parity regression; no full/production gates. |
| 32 | 2026-12-20 | Phase 1 Lever 5 kernel screen **variant cuDNN** (W4A16 `flashinfer_cutedsl` + W4A4 `flashinfer_cudnn`; fresh `CACHE_TAG=det-cutedsl-ficudnn`; `results/boot-kernel-cudnn.txt`, `kernel-cudnn-*`, `det_kernel-cudnn.json`, `e3-kernel-cudnn-reference-margins.json`) | C1 **105.0 tok/s / 79.52 ms / 8.384** (capacity-screen C1 104.65 / 80.03 / 8.157; E3 screen 105.325 / 79.575 / 8.227) | C32 code **1125.2** (+10.3%; target 1128.1), prose **491.4** (−2.0%); C64 code **1189.9** (+8.2%), prose **665.6** (+4.0%); 0 errors/preemptions; TTFT C32 2.34 s, C64 4.91/4.73 s | — (screen only; rejected at parity gate) | det **6/6, 30/30**, 0.0 deltas; parity **1/10** vs E3 ref, repeats **10/10**; 9 mismatches: candidate tie-side 4/9, ref tie-side 2/9, non-tie candidate 0.25–0.625+out-of-top2 / ref 0.1875–0.6875 → **reject** | screen boot 276 s (fresh compile 31.17 s), KV 9,704,728 tokens; mem peak 101.38 / min avail 20.25 GiB | **REJECTED (strongest capacity screen, parity gate fail)**: C1 matches E3 within noise and C32/C64 code improve +10.3%/+8.2% toward targets, but greedy parity vs E3 ref is 1/10 with 7/9 reference-side non-tie divergences (0.1875–0.6875); quality policy requires exact/tie-only parity → no full gates or production-vision promotion. |
| 33 | 2026-12-20 | Phase 1 Lever 5 production restore + reference-side margin control (`results/boot-restore-e3-kernel-screen.txt`, `kernel-restored-e3-*`, `det_kernel-restored-e3.json`, `e3-kernel-*-reference-margins.json`, `kernel-e3-restore.log`) | restored E3 **104.76 tok/s / 80.13 ms / 8.227** (E3 screen 105.325 / 79.575 / 8.227) | not rerun full capacity; screen capacity remains E3 baseline 1020.4/501.2, 1099.3/639.8 | — | restored E3 parity **10/10 exact**, repeats 10/10 vs E3 ref; det **6/6, 30/30**, 0.0 deltas; reference-side margins replayed for all 5 candidates (all reject non-tie) | restored boot **473 s ready** (init 444.21 s), health 200; KV 10,339,524 tokens / 9.86x; mem peak 104.96 / min avail 16.63 GiB | **E3 production profile restored healthy**: normal MEM_FRAC=0.84 vision boot, no `--skip-mm-profiling`, E3 `KERNEL_CONFIG` cutedsl+b12x, `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=bf16_fp4_cute_dsl_gemm`, no MUSE_* / MUSE_DFLASH flags, no `PYTORCH_CUDA_ALLOC_CONF`. All Lever 5 kernel candidates rejected; no winner, no full gates run. |
| 34 | 2026-12-20 | Phase 2 Capture1024 screen (`COMPILATION_CONFIG` cudagraph_capture_sizes +640/768/1024; fresh `CACHE_TAG=det-cutedsl-b12x-cap1024`; `results/boot-cap1024-screen.txt`, `cap1024-*`, `det_cap1024.json`) | C1 **104.96 tok/s / 80.06 ms / 8.227** (capacity runs C1 104.73/79.93 and 105.25/79.42; E3 screen baseline 105.325/79.575/8.227) | C32 code 1008.2 / 944.7 (mean 976.5, −4.3%), prose 491.0 / 506.3 (mean 498.7, −0.5%); C64 code 1037.5 / 1132.2 (mean 1084.9, −1.3%), prose 605.7 / 592.7 (mean 599.2, **−6.3%**); 0 errors/preemptions (E3 screen baseline 1020.4/501.2, 1099.3/639.8) | — (screen only; rejected) | det **6/6, 30/30**, 0.0 logprob deltas; parity **10/10 exact**, repeats 10/10 vs E3 ref (pinned `current_date`); fresh compile numerically unchanged | boot **297 s ready** (init 259.66 s, fresh compile 30.86 s, graphs 88 s); graphs PIECEWISE **17/17** (was 14/14), target FULL **32/32** (was 28/28), dflash2 FULL **13/13** incl req64 (was 10/10); KV 9,640,157 tokens / 64.44 GiB / 9.19x (−1.5% vs screen baseline 9,784,493); mem peak 102.38 / min avail 19.25 GiB | **REJECTED**: unlocked C64 draft FULL req64 and target verify >512 but two capacity-screen runs showed no C64 improvement (code mean −1.3%, prose −6.3% vs screen; prose below full E3 626.2), C32 code −4.3%, C1 unchanged; KV −1.5%, capture +9 s. No full/prefill/production-vision gates run. |
| 35 | 2026-12-20 | Phase 2 Capture1024 decision + production E3 restore (`COMPILATION_CONFIG` back to default 14 sizes; `results/boot-cap1024-restore-e3.txt`, `cap1024-restored-e3-*`, `det_cap1024-restored-e3.json`, `cap1024-restore-e3.log`) | restored E3 **104.85 tok/s / 79.775 ms / 8.227** (E3 screen 105.325 / 79.575 / 8.227) | not rerun full capacity; screen capacity remains E3 baseline 1020.4/501.2, 1099.3/639.8; cap1024 two-run means 976.5/498.7, 1084.9/599.2 | — | restored E3 parity **10/10 exact**, repeats 10/10 vs E3 ref; det **6/6, 30/30**, 0.0 deltas | restored boot **493 s ready** (init 466.95 s, warm AOT 0.33 s), health 200; graphs PIECEWISE 14/14, FULL 28/28, dflash2 10/10; KV 10,344,747 tokens / 69.16 GiB / 9.87x; mem peak 105.23 / min avail 16.4 GiB | **E3 production profile restored healthy**: MEM_FRAC=0.84 normal vision boot (no `--skip-mm-profiling`), default 14 capture sizes, `KERNEL_CONFIG` cutedsl+b12x, `CACHE_TAG=det-cutedsl-b12x`, `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=bf16_fp4_cute_dsl_gemm`, no `PYTORCH_CUDA_ALLOC_CONF`. Candidate rejected at screen; full gates not run. |

**STATUS — Phase 0 / execution loop (2026-12-19):**
- **Deterministic base selected:** E3 non-batch-invariant `KERNEL_CONFIG` W4A16 `flashinfer_cutedsl` + W4A4 `b12x`, `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=bf16_fp4_cute_dsl_gemm`, `USE_OVERLAYS=1`, `ATTN_BACKEND=TRITON_ATTN`, `ADAPTIVE_VERIFY=1`, `SPEC=1`, `SPEC_K=15`, `KV=fp8`, no `VLLM_BATCH_INVARIANT`; reference `results/greedy_ref_deterministic_cutedsl-b12x.json`. Both Humming W4A16 and W4A4 introduce nondeterminism; batch-invariant is deterministic but 105.83 ms/step. E3 C1 79.36–79.55 ms / ~107 tok/s (just above ≤78 target), capacity/prefill below Opt5a baseline, so Phase 1 levers must recover concurrency/prefill under E3 or a better deterministic backend must be found.
- **Lever 1 T1 Triton prefill tile** rejected: BLOCK_M=64 improved prefill 3.6–12.9% but parity 3/10 (6 non-tie >0.125 margins) and targets not met; BLOCK_M=128 failed long_realistic 4/4 → 3/4. Overlay `.diff` retained in `overlay/vllm/triton_unified_attention.diff`; active `.py` removed; E3 server restored healthy.
- **Lever 2 SPEC_K=7** rejected: unlocked C64 draft FULL graphs (11 vs 10) and lifted C32/C64 aggregate throughput (+12–27% prose, +15.6% C64 code), but C1 dropped to 70.8 tok/s (accept 5.638) and C4 code fell 32.6%; candidate deterministic (30/30, 10/10 repeats) yet parity vs E3 ref 3/10 (2/7 tie-level, 5/7 reject). SPEC_K=9/11 screens didn't pass gates either. E3 baseline (`SPEC_K=15`, `CACHE_TAG=det-cutedsl-b12x`) restored healthy on 127.0.0.1:8806.
- **Lever 3 block / probabilistic drafting** rejected: block alone lifted C32/C64 modestly but C4 code fell 12.4%; probabilistic+block scale 1.0 raised temp-1 acceptance (C32 prose 541.2 tok/s, only target met) but C4 code 332.1 (<334.9), C4 prose 110.0 (<113.6), C32 code 1084.8 (<1128.1), C64 1111.5/653.3 miss targets and C1/prefill regress; scales 2.0/5.099 degrade acceptance (scale 5.099 collapses capacity). All configs deterministic (30/30) and block/probabilistic at temp0 match E3 exactly 10/10 when AOT cache + prompt date match. **Methodology fixes:** (a) Muse chat template injects UTC `current_date`; pin `chat_template_kwargs.current_date="2026-12-19"` in parity config to match reference across UTC midnight; (b) fresh `CACHE_TAG` forces new AOT/Inductor compile with numerical drift up to 0.875-nat non-tie margins; parity must compare same compiled artifact or recapture the reference per cache tag. E3 baseline (`CACHE_TAG=det-cutedsl-b12x`) restored healthy; final pinned parity 10/10 exact.
- **Lever 4 DFlash2 selector width / calibration** rejected: blueprint adapter did not run under explicit `method="dflash"`; fixed overlay patches base `DFlashSpeculatorConfig.adapt_draft_model_config` too and logs applied overrides. `selector_top_k` 32/64 barely changes greedy drafts (C1 accept_len 8.227 unchanged) and does not improve C32/C64 capacity screen; target-scale multiplier/softcap collapses C1 to 58.4 tok/s / accept 4.787. Any dflash_config override changes speculative config hash and recompiles target backbone/draft AOT, causing parity 1/10 with non-tie margins until E3 backbone/dflash_head AOT artifacts are transplanted into the new hash keys (then 10/10 exact). E3 production profile restored healthy (parity 10/10, det 30/30).
- **Lever 5 kernel backend screen (2026-12-20)** rejected: all five candidates (E1 cutedsl+flashinfer_cutlass, E2 cutedsl+flashinfer_b12x, E4 marlin+b12x, D cutedsl+cutlass, variant cutedsl+flashinfer_cudnn) were **deterministic/repeatable** (det 6/6 30/30, 0.0 logprob deltas; parity repeats 10/10) and clean (0 errors/preemptions), but all failed greedy parity vs the E3 reference (**1–3/10 exact**) with many non-tie divergences (candidate- and E3-reference-side margins 0.1875–0.875; tie-only policy fails). E1 improved C64 code +8.4% but regressed C32 prose −4.1%; E2/E4/D were neutral-to-worse (E4 Marlin acceptance 7.595 and prose −15/−17%; D C1 85.67 ms/step). The cuDNN variant was the strongest capacity screen (C1 105.0 / 79.52 ms / 8.384; C32 code **1125.2**, +10.3% vs E3 screen and 0.3% under the 1128.1 target; C64 code **1189.9**, +8.2%; C64 prose 665.6, +4.0%; C32 prose 491.4, −2.0%) but was rejected at the parity gate (1/10 exact, 7/9 reference-side non-tie margins 0.1875–0.6875), so no full gates or production-vision confirmation were run. Warm Phase-0 AOT tags reused (207–226 s screen boots, 0.57–0.65 s compile); fresh cuDNN tag booted 276 s (31.17 s compile). All screen memory ≤101.38 GiB peak / ≥20.25 GiB avail; KV 9.70–9.82M tokens. Production E3 restored healthy (473 s ready, init 444.21 s, health 200, KV 10,339,524 tokens / 9.86x, C1 104.76/80.13/8.227, parity 10/10 repeats 10/10, det 6/6 30/30, peak 105.0 / min avail 16.63 GiB).
- **Next:** Phase 2 ceiling-driven extra levers; for all future parity gates use pinned `current_date` and warm/reused compiled cache (or recapture per-tag reference); target-compile-hash-changing options need warm E3 AOT reuse to avoid numeric drift. Kernel backend swaps are deterministic but not greedy-equivalent to E3 (non-tie parity); cuDNN W4A4 is the only capacity-relevant kernel candidate if parity policy were relaxed (needs full capacity/prefill/needles/long/determinism + production-vision gates before any promotion).
- **Fast-boot screen path (2026-12-20):** added `scripts/start-screen.sh` (E3 deterministic env defaults, `MEM_FRAC=0.74`, `--skip-mm-profiling`, same warm `CACHE_TAG=det-cutedsl-b12x`) without changing `scripts/start.sh`/`scripts/start-glimmer-spark.sh` production defaults. Measured launch-to-ready: screen control **227 s** (init 195.06 s), StairCut screen boots **222 s** (init 194.62 / 193.75 s) vs normal production E3 restore **488 s** (init 456.50 s): **261–266 s (~4.4 min, 53–55%) ready savings**; init savings ~262 s. Screen KV pool 9,784,493 tokens / 65.41 GiB ext / 9.33x; memory peak ~101.05 GiB / min avail ~20.5 GiB (safe vs 110 GiB watchdog). Control parity 10/10 exact (repeats 10/10), C1 104.915/79.76/8.227 == E3 screen baseline within noise. Risks: text-only (no vision encoder cache/profiling), smaller KV pool; must NOT be used for vision serving; promotion requires normal production-vision confirmation. Warm E3 AOT reuse via unchanged `CACHE_TAG` avoids cold-compile parity drift; if a new tag/config hash is required, transplant E3 backbone/dflash_head AOT artifacts first.
- **StairCut-style adaptive width (2026-12-20):** `overlay/vllm/adaptive_verification.py` now has an env-gated (`MUSE_STAIRCUT=1`, default OFF) StairCut-style selector: quantized staircase widths (`MUSE_STAIRCUT_WIDTHS`, default 1,3,7,11,15), measured profiled verify-cost staircase from `cost_tables`, context-length-scaled draft/verify costs (`MUSE_STAIRCUT_CTX_REF/CTX_SCALE/DRAFT_CTX_SCALE/CTX_BELOW`), recent calibrated-acceptance EWMA blend (`MUSE_STAIRCUT_ACCEPT_EWMA/BLEND`), min-gain fallback to full E3 width (`MUSE_STAIRCUT_MIN_GAIN`), and startup/step audit logs (`staircut-decisions.log`). Default-off path is unchanged E3. Findings: width trimming at C1 breaks exact parity/repeatability (8/10 exact, 6/10 repeats) due to verify graph-shape numerical drift, so `MUSE_STAIRCUT_KEEP_C1_FULL=1` is default and preserves E3 C1 10/10 parity; at C32/C64 the quantized selector was neutral-to-worse (A2: 1020.5/498.6, 1105.8/625.4; B with capture-aligned widths 1,2,3,5,7,11,15 + signed context scaling: 926.7/490.7, 1097.3/629.4 vs E3 screen 1020.4/501.2, 1099.3/639.8). Both variants rejected on screen; no full/production StairCut gates run. E3 production profile restored healthy (C1 104.83/79.895/8.227; parity 10/10 exact, repeats 10/10; boot 488 s ready; health 200).
- **Phase 2 Capture1024 (2026-12-20)** rejected: extending `COMPILATION_CONFIG` `cudagraph_capture_sizes` to `[1,2,4,8,16,32,48,64,96,128,192,256,384,512,640,768,1024]` on E3 with a fresh `CACHE_TAG=det-cutedsl-b12x-cap1024` screen boot (MEM_FRAC=0.74, `--skip-mm-profiling`) unlocked the C64 draft FULL graph — graphs **PIECEWISE 17/17** (was 14/14), target **FULL 32/32** (was 28/28), **dflash2 FULL 13/13 incl req64** (was 10/10) — with boot 297 s ready (init 259.66 s, fresh compile 30.86 s, graph capture 88 s vs 79 s), KV 9,640,157 tokens / 64.44 GiB / 9.19x (−1.5% vs screen baseline 9,784,493). Fresh compile was numerically exact: det **6/6, 30/30**, 0.0 logprob deltas; pinned-date parity **10/10 exact**, repeats 10/10 vs E3 ref; C1 104.96 / 80.06 ms / 8.227 == E3. However two capacity-screen runs showed **no C64 improvement**: C64 code 1037.5 / 1132.2 (mean 1084.9 vs screen baseline 1099.3, full E3 1092.2), C64 prose 605.7 / 592.7 (mean 599.2 vs 639.8, full E3 626.2, **−6.3%**), C32 code mean 976.5 (−4.3%), C32 prose 498.7 (−0.5%), 0 errors/preemptions; mem peak 102.38 / min avail 19.25 GiB. REJECTED at cheap screen; full capacity/prefill/needles/5-repeat/production-vision gates not run. Production E3 restored healthy: boot 493 s ready (init 466.95 s, warm AOT 0.33 s), default 14 capture sizes, MEM_FRAC=0.84 normal vision boot (no `--skip-mm-profiling`), graphs PIECEWISE 14/14 / FULL 28/28 / dflash2 10/10, KV 10,344,747 tokens / 69.16 GiB / 9.87x, restored C1 104.85 / 79.775 ms / 8.227, parity 10/10 repeats 10/10, det 30/30 0.0 deltas, mem peak 105.23 / min avail 16.4 GiB.

| 36 | 2026-12-20 | **Humming ordered Stream-K epilogue (Patch A)** — `overlay/humming/pipeline.cuh` strict `barrier_acquire`/`barrier_release` for all slice counts; mount via `MUSE_HUMMING_ORDERED_STREAMK=1`, `HUMMING_CACHE_DIR=/root/.cache/humming-ordered`, `KERNEL_CONFIG` all-Humming W4A16+W4A4, `CACHE_TAG=det-humming-ordered-k15`, screen profile `MEM_FRAC=0.74 --skip-mm-profiling`; results `det_humming_ordered.json`, `humming-ordered-c1.json`, `humming-ordered-capacity-screen.json`, `parity-humming-ordered-vs-e3.json`, `humming-ordered-vs-e3-margins.json` | **109.185 tok/s / 77.55 ms/step / accept 8.334** (capacity run 109.97 / 77.4 ms / 8.584) — meets ≤78 ms and improves E3 ~104.8/79.8 | C32 code **1204.9** / prose **572.7**; C64 code **1281.7** / prose **789.6** tok/s; 0 errors / 0 preemptions; all near/above Opt5a targets and above E3 screen 1020.4/501.2, 1099.3/639.8 | screen only (prefill/needles/long not run; production-vision confirmation not run); screen boot ready ~260 s (fresh Humming JIT compile) | Det probe **6/6 prompts, 60/60 runs exact, 0.0 top1/top20 deltas**; parity vs E3 ref **2/10 exact, repeats 10/10 exact**; 8 mismatches: 2 tie-side (margins 0.125/0.12499994), **6 non-tie >0.125** (0.1875–0.625) | peak **101.01 GiB** / min avail **20.62 GiB** (screen MEM_FRAC0.74); KV 9,735,115 tokens / 65.08 GiB; no memory regression | **DETERMINISTIC + FAST; not promoted**: exact match to E3 fails with 6 non-tie divergences (different kernel reduction order), so requires explicit quality-policy decision/recapture of a Humming reference before promotion. Production E3 restored after screen. |

| 37 | 2026-12-20 | **Ordered-Humming confirmation reference recapture** (`configs/parity-determinism-humming-ordered.json`, pinned date 2026-12-19, seed 20261219, top_k=1, `max_tokens_override=512`, 5 repeats; `results/greedy_ref_humming_ordered.json`, `parity-humming-ordered-recapture-capture.json`, `parity-humming-ordered-recapture-compare.json`, `det_humming_ordered_recapture.json`) | — | — | — | Capture **10/10 exact**, repeats 10/10; independent compare **10/10 exact**, repeats 10/10; probe **10 prompts/100 runs exact, 0.0 top1/top20 deltas**; all 10 reference prompts finish `stop` or `tool_calls` (no truncation; gold_code ct322 stop) | screen peak100.75–100.84 / min avail20.79–20.88 GiB | **Reference valid / determinism PASS** (no longer truncating gold_code at 256). |
| 38 | 2026-12-20 | Confirmation C1 + quirks (`baseline-c1-confirm.json`, `quirks-humming-ordered.json`; `results/confirm-screen-c1.json`, `confirm-screen-quirks.json`) | 84.625 tok/s / 79.735 ms / accept 6.919 (OR gate pass via ≥80 tok/s; ≤78 ms not met in this run; earlier 77.55) | — | — | quirks ok=true | peak100.75–100.84 / avail20.79–20.88 | **PASS harness OR gate**, but ms/step borderline >78; no truncation. |
| 39 | 2026-12-20 | Full capacity confirmation twice (`capacity-confirm-full.json`: C4 8 s, C32/C64 30 s/2048; `results/confirm-screen-capacity-full.json`, `confirm-screen-capacity-full-run2.json`) | C1 90.34/79.745 and 91.08/79.125 | Run1: C4 302.7/**fail** / 117.5; C32 1130.1/566.4; C64 1290.2/764.4. Run2: C4 352.7/122.7; C32 **1117.9 fail** / 574.6; C64 1276.5/767.8 | — | 0 errors/preemptions both runs | peak100.9–101.28 / avail20.35–20.73 GiB | **FAIL capacity gate** (each run missed one subgate: run1 C4 code 302.7<334.9; run2 C32 code 1117.9<1128.1). Borderline variance; no run passed all targets. |
| 40 | 2026-12-20 | Confirmation prefill/needles/long (`prefill-needles-confirm.json`; `results/confirm-screen-prefill-needles.json`) | — | — | 4K 1.806 s / 2419.7 tok/s; 8K 3.554 s / 2415.2; 32K 16.403 s / 2065.2; 64K 39.557 s / 1709.3; 100K 71.563 s / 1439.6; cached 64K 0.248 s, 100K 0.432 s; needles **5/5**; long_realistic **4/4** | — | peak101.30 / min avail20.33 GiB | **PASS fully** (matches Opt5a-class prefill; no regression). |
| 41 | 2026-12-20 | Confirmation decision + production E3 restore (`results/humming-ordered-restored-e3-*`; production log `vllm_20261220_080905.log`) | restored E3 C1 parity/C1 rechecked | — | — | — | — | **NOT PROMOTED**: recaptured reference + det + prefill/needles/long/quirks pass, but full capacity confirmation failed targets on both runs (C4 code run1; C32 code run2). Production E3 restored as live fallback; no production-vision ordered confirmation boot run. |

**STATUS — deterministic-E3 plateau / hard blocker (2026-12-20):**
- **Production server state:** E3 deterministic base restored healthy on `127.0.0.1:8806`
  (`MEM_FRAC=0.84`, normal vision boot; W4A16 `flashinfer_cutedsl` + W4A4 `b12x`,
  `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=bf16_fp4_cute_dsl_gemm`, `ATTN_BACKEND=TRITON_ATTN`,
  `ADAPTIVE_VERIFY=1`, `SPEC_K=15`, `KV=fp8`, `CACHE_TAG=det-cutedsl-b12x`, no
  `VLLM_BATCH_INVARIANT`, no `MUSE_*`/DFlash flags, no `PYTORCH_CUDA_ALLOC_CONF`).
  Reference: `results/greedy_ref_deterministic_cutedsl-b12x.json`; parity 10/10 exact,
  repeats 10/10; det 6/6, 30/30, 0.0 deltas; C1 ~104.8 tok/s / ~79.8–80.1 ms / accept 8.227;
  KV ~10.34M tokens/69.0 GiB; peak ~105.2 GiB / min avail ~16.4 GiB.
- **Why the loop stopped:** Opt5a targets were met only on the nondeterministic Humming
  Opt5a server. Under the required deterministic greedy base, replacing both Humming
  backends is mandatory (Humming W4A16 and W4A4 each introduce nondeterminism);
  batch-invariant mode is deterministic but 105.83 ms/step. Every tested lever either
  failed parity/KL (non-tie >0.125 margins or repeat mismatch), failed capacity/prefill,
  or regressed C1/C4: T1 Triton prefill tile (parity 3/10; tileq8 long_realistic 3/4);
  SPEC_K=7/9/11 (k7 C1 70.8 tok/s/C4 code −32.6%, parity 3/10; k9/k11 capacity fail);
  block/probabilistic drafting (best prob1 C32 prose 541.2 only, other targets miss;
  C1/prefill regress); selector_top_k/calibration (no capacity gain; calibration collapses
  C1 to 58.4 tok/s); StairCut adaptive width (no meaningful gain; A1 parity 8/10/repeats
  6/10); kernel screen E1/E2/E4/D/cuDNN (deterministic 30/30 but parity 1–3/10 vs E3 with
  non-tie 0.1875–0.875 margins; cuDNN best capacity C32 code 1125.2/C64 1189.9 but
  parity 1/10); capture1024 (unlocked C64 draft FULL 13/13 and target FULL 32/32, parity
  10/10 exact, but C64 mean 1084.9/599.2 vs E3 1099.3/639.8 → rejected).
- **Hard blocker:** no deterministic non-Humming backend combination found that is both
  greedy-equivalent to E3 (or within tie/KL policy) and meets Opt5a concurrent/prefill
  targets; all candidate wins required changing kernel reduction order and failed parity.
  E3 C1 is only ~1.4–2.0 ms above ≤78 ms and passes the harness OR gate (`>=80 tok/s`), but
  C32/C64 and 32K/100K prefill remain below the old Opt5a absolute targets. Do not promote
  any branch experiment without a new deterministic-parity policy or a deterministic kernel
  matching E3 numerics.
- **Next-action recommendations:** (1) if quality policy permits a recaptured deterministic
  reference per kernel backend with KL/margin validation, revisit E1/cuDNN capacity + T1
  prefill under pinned date and full production-vision gates; (2) investigate a kernel-level
  deterministic Humming/stream-K fix or upstream batch-invariant support for Humming W4A4
  to recover Opt5a throughput without changing numerics; (3) for long-term architectural
  gains, consider a true deterministic tree-verification implementation (not just width
  trimming) and test with recaptured reference; (4) keep text-only `scripts/start-screen.sh`
  for screening and always confirm on production vision boot before promotion.

**STATUS — baseline qualification (2026-12-19):**
- **Passing:** C1 deterministic gate, C4/C32/C64 capacity targets under upstream protocol,
  long realistic prompts, cold/cached prefill, needles 5/5, memory headroom (~17.5 GiB
  available, peak ~104.2 GiB under load, watchdog cap 110 GiB never tripped).
- **Blocked:** exact greedy parity gate — the same baseline server does not reproduce greedy
  outputs across repeats (`3/10` exact matches, repeated 3x). This is not a candidate
  regression; it predates any candidate. Do not treat a later parity mismatch as a bug until
  determinism is controlled, and do not claim losslessness for kernel changes yet.
- **Next diagnostic before candidate levers:** isolate the nondeterminism source (spec decode
  vs kernel backend vs batch-invariant mode; `VLLM_BATCH_INVARIANT=1` exists in the pinned
  vLLM image but was not enabled on the baseline). The capacity protocol change is recorded
  in `configs/capacity-sweep.json` (C64 now 30 s / 2048 tokens matching upstream).

Log every run from `ledger.jsonl` plus `results/*.json`; record failures and rejected levers
with the reason (skill ground rule 9). When three consecutive levers land inside ±5-10% noise,
write a **STATUS / plateau** section here: best numbers vs baseline vs ceiling, limiting
evidence, ranked remaining levers with estimated cost.

### Candidate levers (after baseline, ordered by expected value; one change per config)

1. **Verify default recipe is active:** check `/metrics`, startup log `non-default args`,
   `CACHE_TAG=opt5a`, `SPEC_K=15`, `MAX_SEQS=64`, `MAX_BATCHED=8192`, `MEM_FRAC=0.84`,
   `TRITON_ATTN`, adaptive verification, Humming kernels. A missing overlay/flags is a
   regression vs README.
2. **C1 step-time overhead:** 80.41 ms deterministic vs 73.58 ms floor (~6.83 ms gap):
   inspect `ms/step` vs accept_len; check CUDA graph sizes include batch 1/2; kernel backend
   (`Humming` W4A16/W4A4 vs `FlashInfer CUTLASS` W4A4 / Marlin); keep C1/C2 full k=15
   adaptive fast-path. Any kernel change must pass greedy parity.
3. **Draft length / adaptive verification sweep:** `SPEC_K=15` is default; `k=7` was slower
   upstream, adaptive trims at C4+. Sweep only with isolated `CACHE_TAG` per `SPEC_K` (stale
   compile cache failure observed).
4. **Concurrency / KV:** `Opt5b` (`KV=int4_per_token_head DRAFT_KV=fp8`) gives 17.52M pool but
   slower prefill/tool TTFT and is a labelled lossy trade; needs needles + parity? (KV dtype
   trade is lossy; flag it). `MAX_BATCHED=8192` chosen to free ~374K KV tokens vs 16384 with
   identical TRITON_ATTN TTFT; test 16384 only if concurrency wins and memory allows.
5. **Long-context prefill:** `Opt1` (`ADAPTIVE_VERIFY=0 ATTN_BACKEND=FLASHINFER CACHE_TAG=fi`)
   cuts 100K cold TTFT 72.36 s → 51.03 s but reduces C32 concurrency and KV to 9.06-9.71M;
   keep default TRITON_ATTN unless long-context workload dominates. Never mix backends without
   isolated cache tags.
6. **SGLang fallback:** 155 s boot, 24/24 suite pass (structured json_schema works there),
   but ~2× slower prefill, 11× slower cached prefix, ~2× slower C32; only a fallback.

---

## 7. Gaps / limitations in the skill harness adaptation

1. **Stock `ceiling.py` models iterative drafters, not DFlash-2 block drafting.**
   It charges `drafts × draft_bytes` per target step; DFlash-2 reads the 1.870 GB drafter once
   per step regardless of `k=15`. Our `configs/ceiling-muse-gb10.json` encodes one block draft
   as `"drafts": 1` in stock `ceiling.py`; `scripts/ceiling_muse.py` computes the direct
   formula explicitly. Stock `ceiling.py`'s concurrency formula (`draft_bytes × n`) is not
   valid for batched block draft, so we do not use it for C32/C64; those are recipe capacity
   targets.
2. **Stock prefill ceiling uses a single uniform peak and no sliding-window attention.**
   Muse has 13 global + 39 SWA layers and mixed NVFP4/BF16/FP8 work. `ceiling_muse.py` adds
   SWA and a mixed-precision practical model; compute peak was not measured on this Spark
   (Qwen4 active), so prefill ceilings are explicitly model assumptions. Run a real
   bandwidth/GEMM probe when the GPU is idle and refine `THEORY.md`.
3. **Stock `kv_bytes_per_token` is linear-only.** Hybrid SWA fixed window, block padding and
   draft KV are not expressible. Stock print `1.74 GB per 256K stream` is global-layer-only;
   actual pool effective 7,177 B/token; theoretical 1M stream 6.50 GiB + 39 MiB SWA. Use the
   recipe pool counts for capacity.
4. **Stock `bench.py` is not Muse-aware.** It defaults to port 8000/model `my-model`/no
   reasoning_effort, does not expose ms/step from spec-decode counters, has one concurrency
   level, no cached-prefill/needle-list/soak/parity/quirks, and does not parse `reasoning`
   fields. `scripts/bench_muse.py` adapts all of these for the Muse server defaults.
5. **Unified-memory watchdog adaptation.** Stock `mem.sh` handles discrete NVIDIA and Intel/AMD
   DRM unified memory; GB10 NVIDIA unified memory needs host `/proc/meminfo` pressure or
   NVIDIA accounting. `scripts/mem_spark.sh host` uses `MemTotal - MemAvailable` (cap 110 GiB);
   container mode is approximate. The probe must run on the Spark host. Verify on first boot
   that `MemAvailable` steady is ~17 GiB and that the cap trips as intended.
6. **No server launch/stop in the harness.** Skill examples include optional `launch`/`stop`
   commands for self-managed servers; we intentionally do not implement or call them to honor
   the non-disruptive constraint and avoid touching Qwen4. Server lifecycle stays with the
   operator/BaseSetup start script. Configs assume `127.0.0.1:8806` and no auth.
7. **Baseline and gates have been run on this Spark (2026-12-19).** Default Opt5a server
   started without `expandable_segments`; C1, capacity (with C64 upstream protocol), prefill,
   needles and long-realistic gates pass. Results and ledger are in `control-plane/results/`
   and `control-plane/ledger.jsonl`; exact parity is blocked by baseline nondeterminism (see
   gap 13 and §6). Recipe numbers in `THEORY.md` remain upstream references; actual this-Spark
   numbers may differ due to clocks/thermal state, model revision or base script changes.
8. **64K and 4K targets are extrapolated.** Upstream measured 8K/32K/100K/500K needles and
   prefill; 64K prefill/needle TTFT target 40 s is derived from the linear model and should be
   recalibrated after the first baseline. 4K prefill target 3.0 s is also extrapolated. This
   Spark measured 4K 1.791 s / 64K 39.451 s, both under target.
9. **C32/C64 gate protocol differs from upstream sweep.** Upstream used
   `max_tokens=2048`, 30 s windows, 14 levels. After the baseline short-protocol C64 failure
   (`1075.9 / 697.7` vs targets `1273.4 / 762.9`), C64 was changed to
   `seconds=30, max_tokens=2048`; rerun passed (`1276.1 / 790.0`), confirming the short
   512-token/15 s window over-weighted prefill turnover. C4/C32 remain the shorter 8/15 s,
   512-token protocol from `capacity-sweep.json`.
10. **Spec metrics dependency.** Acceptance/step time requires vLLM metrics names
    `vllm:spec_decode_num_draft_tokens_total`, `vllm:spec_decode_num_accepted_tokens_total`,
    `vllm:generation_tokens_total`, `vllm:prefix_cache_hits_total`,
    `vllm:num_preemptions_total`. If the pinned nightly changes names, harness sets
    `NO_SPEC_METRICS` and fails C1 step gate; inspect `/metrics` once server is up.
11. **Memory arithmetic reconciliation.** Requested ledger lists OS ~24 GiB at
    `MEM_FRAC=0.84`, but strict arithmetic gives 19.46 GiB outside vLLM budget at 0.84; the
    24.33 GiB OS/headroom figure is from the `MEM_FRAC=0.80` boot (`kv_pool.json`). Both are
    documented in `THEORY.md`; confirm actual `MemAvailable` on the next Spark boot.
12. **Vision gate not included.** The skill's publishing checklist says to check vision when
    the model supports it; Muse has image/video input and the recipe has image tests in
    `bench/suite.py`. The assignment's gate list does not require vision, so the control-plane
    prompt suite is text/tool/multi-turn only. If publishing, add a vision gate using
    `assets/shapes.png` and `assets/receipt.png` (or copy them into control-plane/assets).
13. **Exact parity scope and baseline nondeterminism.** Parity compares final
    content/tool calls/finish/completion tokens, not per-token logits. On this baseline server
    the same greedy request (`temperature=0`, fixed seed) produced different outputs across
    repeats (`results/parity-check*.json`; direct probe varied reasoning length/content even
    with unique `cache_salt` and `top_k=1`), so the parity gate matched only 3/10 across three
    repeats. Exact parity is therefore blocked until determinism is controlled (candidate:
    vLLM `VLLM_BATCH_INVARIANT=1`, not enabled on baseline, may change performance and needs
    its own A/B). Do not judge a candidate kernel parity mismatch as a bug before resolving
    this; use logprobs/top-2 at first divergence once deterministic baseline exists. Harness
    records reasoning/content hashes but not logits.
14. **Network/auth/security.** No auth is assumed; `start.sh` binds `0.0.0.0:8806` upstream.
    The control-plane should be run on a private network; no credentials are handled or stored.
    `bench_muse.py` does not print secrets or write outside control-plane except configured
    result/ledger paths.
15. **Prompt-suite token sizing.** Generated needle/prefill/long docs use word-count
    approximation (similar to upstream `suite.py`); actual `prompt_tokens` from server usage is
    authoritative and reported. 64K nominal may land ~67K actual; targets are on actual TTFT.
16. **Control-plane is synced and baseline-qualified on Spark.** `control-plane/` was synced
    to `gn100-407a.local:~/glimmer-ultimate-spark/control-plane`; the default Opt5a server
    was verified from its startup log and `/metrics`, and the gates in §6 were run against it.
    The launch profile remains manual (`scripts/start-glimmer-spark.sh`, no autostart) and
    must still be verified on any future server restart or recipe change.
