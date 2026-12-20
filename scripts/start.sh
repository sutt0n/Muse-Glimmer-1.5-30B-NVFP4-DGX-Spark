#!/usr/bin/env bash
# Start Muse Glimmer 1.5 30B NVFP4 + the DFlash-2 drafter on ONE DGX Spark (GB10), OpenAI-compatible API.
#
# Usage:  ./scripts/start.sh             vLLM nightly + overlays (the verified default recipe)
#         ./scripts/start.sh sglang      SGLang image built from PR #59492 (fallback, benchmarked)
#         ./scripts/start.sh vllm --some-extra-flag ...   (extra args go straight to the server)
#
# Verified presets:
#   Default (balanced speed + 10.23M KV + C64 concurrency):
#     ./scripts/start.sh
#   Max-KV toggle (17.52M tokens = 16.71x @ 1M, 4/4 needles, slower prefill/tool TTFT):
#     KV=int4_per_token_head DRAFT_KV=fp8 ATTN_BACKEND=TRITON_ATTN CACHE_TAG=int4 ./scripts/start.sh
#   Fastest long-context prefill toggle (100K in 51.0 s, 9.06-9.71M KV, lower C32 concurrency):
#     ADAPTIVE_VERIFY=0 ATTN_BACKEND=FLASHINFER CACHE_TAG=fi ./scripts/start.sh
#   Day-0 baseline rollback:
#     MEM_FRAC=0.80 KV=fp8 MAX_SEQS=32 MAX_BATCHED=8192 ADAPTIVE_VERIFY=0 USE_OVERLAYS=0 \
#       KERNEL_CONFIG="" COMPILATION_CONFIG="" CACHE_TAG=base ./scripts/start.sh
#
# Env (defaults = the verified Opt5a config):
#   MODELS=$HOME/models/muse-glimmer-1.5   holds NVFP4/ and NVFP4-assistant/ (see README section 3)
#   HOST=0.0.0.0  PORT=8806  NAME=muse-glimmer  SERVED=muse-glimmer-1.5-30b
#   MEM_FRAC=0.84          share of the 121.6 GiB unified memory vLLM may use (6 GB guard enforced)
#   KV=fp8                 target KV cache dtype (fp8, int4_per_token_head, auto/BF16)
#   DRAFT_KV=              optional drafter KV cache dtype override inside --speculative-config (e.g. fp8, bfloat16)
#   MAX_LEN=1048576        max tokens per request (native context)
#   MAX_SEQS=64            max concurrent requests
#   MAX_BATCHED=8192       prefill chunk size (vLLM --max-num-batched-tokens)
#   SPEC=1                 DFlash-2 drafter on (0 = off)
#   SPEC_K=15              drafted tokens per step (num_speculative_tokens)
#   ADAPTIVE_VERIFY=1      enable adaptive verification (C1/C2 kept at full k=15 via overlay; C4+ trimmed)
#   ATTN_BACKEND=          optional --attention-backend override (e.g. FLASHINFER, TRITON_ATTN)
#   USE_OVERLAYS=1         mount optional prompt_logprob / kv_cache_planning / adaptive_verification overlays
#   KERNEL_CONFIG=         JSON passed to --kernel-config (default: Humming NVFP4 W4A16 + W4A4)
#   COMPILATION_CONFIG=    JSON passed to --compilation-config (default: 14 CUDA graph sizes + fuse_norm_quant)
#   CACHE_TAG=opt5a        optional suffix for VLLM_CACHE_ROOT to isolate incompatible compile caches
#   PYTORCH_CUDA_ALLOC_CONF= optional value passed into the container (e.g. expandable_segments:True)
#   CACHE_DIR=<repo>/cache mounted as /root/.cache (torch.compile, Triton, FlashInfer JIT)
#   WAIT=1                 wait until /v1/models answers
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
MODELS=${MODELS:-$HOME/models/muse-glimmer-1.5}
NAME=${NAME:-muse-glimmer}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8806}
SERVED=${SERVED:-muse-glimmer-1.5-30b}
VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:nightly-bbeefbde4d0914d96e92674cce4458e0bcce4b22}
SGLANG_IMAGE=${SGLANG_IMAGE:-lmsysorg/sglang:dev-cu13-muse-glimmer-15}
VLLM_PY=/usr/local/lib/python3.14/dist-packages/vllm   # the nightly image is Python 3.14
HUMMING_PY=/usr/local/lib/python3.14/dist-packages/humming
CACHE_DIR=${CACHE_DIR:-$HERE/cache}

ENGINE=vllm
if [ "${1:-}" = "vllm" ] || [ "${1:-}" = "sglang" ]; then ENGINE=$1; shift; fi
MEM_FRAC=${MEM_FRAC:-0.84}
KV=${KV:-fp8}
DRAFT_KV=${DRAFT_KV:-}
MAX_LEN=${MAX_LEN:-1048576}
MAX_SEQS=${MAX_SEQS:-64}
MAX_BATCHED=${MAX_BATCHED:-8192}
SPEC=${SPEC:-1}
SPEC_K=${SPEC_K:-15}
ADAPTIVE_VERIFY=${ADAPTIVE_VERIFY:-1}
DRAFT_SAMPLE_METHOD=${DRAFT_SAMPLE_METHOD:-}
REJECTION_METHOD=${REJECTION_METHOD:-}
DRAFT_TEMP_SCALE=${DRAFT_TEMP_SCALE:-}
USE_OVERLAYS=${USE_OVERLAYS:-1}
CACHE_TAG=${CACHE_TAG:-opt5a}
KERNEL_CONFIG=${KERNEL_CONFIG:-'{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"humming"}}'}
COMPILATION_CONFIG=${COMPILATION_CONFIG:-'{"cudagraph_capture_sizes":[1,2,4,8,16,32,48,64,96,128,192,256,384,512],"pass_config":{"fuse_norm_quant":true}}'}

# ---- safety checks -------------------------------------------------------
if docker inspect "$NAME" >/dev/null 2>&1; then
  echo "container $NAME already exists (./scripts/stop.sh first)"; exit 1
fi
for d in "$MODELS/NVFP4" "$MODELS/NVFP4-assistant"; do
  [ -f "$d/config.json" ] || { echo "missing $d (set MODELS=...)"; exit 1; }
done
# Unified memory: the engine claims MEM_FRAC of the total. Refuse unless that plus 6 GB headroom is free now.
total_kb=$(awk '/^MemTotal:/{print $2}' /proc/meminfo)
avail_kb=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
need_kb=$(awk -v t="$total_kb" -v f="$MEM_FRAC" 'BEGIN{printf "%d", t*f + 6*1024*1024}')
if [ "$avail_kb" -lt "$need_kb" ]; then
  echo "not enough free memory: need ~$((need_kb/1024/1024)) GB (MEM_FRAC=$MEM_FRAC of $((total_kb/1024/1024)) GB + 6 GB headroom), available $((avail_kb/1024/1024)) GB"
  echo "stop other GPU services first, or lower MEM_FRAC (smaller KV pool)"
  exit 1
fi

CACHE_DIR_NAME="vllm-$( [ "$SPEC" = "1" ] && echo "k$SPEC_K" || echo nospec )${CACHE_TAG:+-$CACHE_TAG}"
mkdir -p "$CACHE_DIR/$CACHE_DIR_NAME" "$HERE/logs"
COMMON=(--name "$NAME" --gpus all --ipc=host --network host
        --ulimit memlock=-1 --ulimit stack=67108864 --restart no
        -v "$MODELS/NVFP4:/models/NVFP4:ro"
        -v "$MODELS/NVFP4-assistant:/models/NVFP4-assistant:ro"
        -v "$CACHE_DIR:/root/.cache"
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
        -e VLLM_CACHE_ROOT="/root/.cache/$CACHE_DIR_NAME")
[ -n "${PYTORCH_CUDA_ALLOC_CONF:-}" ] && COMMON+=(-e "PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF")
for e in VLLM_BATCH_INVARIANT VLLM_STRICT_QUANT_SCHEME VLLM_USE_BREAKABLE_CUDAGRAPH \
         VLLM_HUMMING_INPUT_QUANT_CONFIG VLLM_HUMMING_ONLINE_QUANT_CONFIG \
         VLLM_HUMMING_USE_F16_ACCUM VLLM_DISABLED_KERNELS \
         VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS \
         ADAPTIVE_FULL_K_MAX_REQS ADAPTIVE_FULL_K_MAX_TOKENS \
         ADAPTIVE_MIN_DRAFT_SURVIVAL \
         MUSE_STAIRCUT MUSE_STAIRCUT_WIDTHS MUSE_STAIRCUT_CTX_REF \
         MUSE_STAIRCUT_CTX_SCALE MUSE_STAIRCUT_DRAFT_CTX_SCALE \
         MUSE_STAIRCUT_ACCEPT_EWMA MUSE_STAIRCUT_ACCEPT_BLEND \
         MUSE_STAIRCUT_MIN_GAIN MUSE_STAIRCUT_LOG_EVERY \
         MUSE_STAIRCUT_KEEP_C1_FULL MUSE_STAIRCUT_CTX_BELOW \
         MUSE_DFLASH_SELECTOR_TOP_K MUSE_DFLASH_OUTPUT_MULTIPLIER \
         MUSE_DFLASH_FINAL_LOGIT_SOFTCAP \
         HUMMING_CACHE_DIR MUSE_HUMMING_ORDERED_STREAMK \
         MUSE_HUMMING_DISABLE_STREAM_K; do
  val=$(printenv "$e" || true)
  [ -n "$val" ] && COMMON+=(-e "$e=$val")
done
# ^ One vLLM torch.compile cache per draft length + optional CACHE_TAG. vLLM's compile cache key does not
#   include num_speculative_tokens or every kernel/overlay change: isolating prevents stale AOT failures.

if [ "$ENGINE" = "vllm" ]; then
  OVERLAY_MOUNTS=(-v "$HERE/overlay/vllm/muse_glimmer.py:$VLLM_PY/model_executor/models/muse_glimmer.py:ro")
  if [ "$USE_OVERLAYS" = "1" ]; then
    [ -f "$HERE/overlay/vllm/prompt_logprob.py" ] && OVERLAY_MOUNTS+=(-v "$HERE/overlay/vllm/prompt_logprob.py:$VLLM_PY/v1/worker/gpu/sample/prompt_logprob.py:ro")
    [ -f "$HERE/overlay/vllm/kv_cache_planning.py" ] && OVERLAY_MOUNTS+=(-v "$HERE/overlay/vllm/kv_cache_planning.py:$VLLM_PY/v1/core/kv_cache_planning.py:ro")
    [ -f "$HERE/overlay/vllm/adaptive_verification.py" ] && OVERLAY_MOUNTS+=(-v "$HERE/overlay/vllm/adaptive_verification.py:$VLLM_PY/v1/worker/gpu/spec_decode/adaptive_verification.py:ro")
    [ -f "$HERE/overlay/vllm/triton_unified_attention.py" ] && OVERLAY_MOUNTS+=(-v "$HERE/overlay/vllm/triton_unified_attention.py:$VLLM_PY/v1/attention/ops/triton_unified_attention.py:ro")
    [ -f "$HERE/overlay/vllm/dflash2_config.py" ] && OVERLAY_MOUNTS+=(-v "$HERE/overlay/vllm/dflash2_config.py:$VLLM_PY/v1/worker/gpu/spec_decode/dflash2/config.py:ro")
  fi
  if [ "${MUSE_HUMMING_ORDERED_STREAMK:-0}" = "1" ]; then
    [ -f "$HERE/overlay/humming/pipeline.cuh" ] || { echo "missing $HERE/overlay/humming/pipeline.cuh" >&2; exit 1; }
    OVERLAY_MOUNTS+=(-v "$HERE/overlay/humming/pipeline.cuh:$HUMMING_PY/include/humming/epilogue/pipeline.cuh:ro")
  fi
  SPEC_ARGS=()
  if [ "$SPEC" = "1" ]; then
    SPEC_JSON="\"method\": \"dflash\", \"model\": \"/models/NVFP4-assistant\", \"num_speculative_tokens\": $SPEC_K"
    [ "$ADAPTIVE_VERIFY" = "1" ] && SPEC_JSON+=", \"enable_adaptive_verification\": true"
    [ -n "$DRAFT_KV" ] && SPEC_JSON+=", \"kv_cache_dtype\": \"$DRAFT_KV\""
    [ -n "$DRAFT_SAMPLE_METHOD" ] && SPEC_JSON+=", \"draft_sample_method\": \"$DRAFT_SAMPLE_METHOD\""
    [ -n "$REJECTION_METHOD" ] && SPEC_JSON+=", \"rejection_sample_method\": \"$REJECTION_METHOD\""
    [ -n "$DRAFT_TEMP_SCALE" ] && SPEC_JSON+=", \"draft_temperature_scale\": $DRAFT_TEMP_SCALE"
    SPEC_ARGS=(--speculative-config "{$SPEC_JSON}")
  fi
  OPT_ARGS=()
  [ -n "${ATTN_BACKEND:-}" ] && OPT_ARGS+=(--attention-backend "$ATTN_BACKEND")
  [ -n "$KERNEL_CONFIG" ] && OPT_ARGS+=(--kernel-config "$KERNEL_CONFIG")
  [ -n "$COMPILATION_CONFIG" ] && OPT_ARGS+=(--compilation-config "$COMPILATION_CONFIG")
  [ -n "${EXTRA_ARGS:-}" ] && read -r -a _extra <<< "$EXTRA_ARGS" && OPT_ARGS+=("${_extra[@]}")

  docker run -d "${COMMON[@]}" \
    "${OVERLAY_MOUNTS[@]}" \
    --entrypoint vllm "$VLLM_IMAGE" \
    serve /models/NVFP4 \
      --served-model-name "$SERVED" \
      --host "$HOST" --port "$PORT" \
      --kv-cache-dtype "$KV" \
      --gpu-memory-utilization "$MEM_FRAC" \
      --max-model-len "$MAX_LEN" \
      --max-num-seqs "$MAX_SEQS" \
      --max-num-batched-tokens "$MAX_BATCHED" \
      --enable-auto-tool-choice --tool-call-parser muse_glimmer \
      --reasoning-parser muse_glimmer \
      --generation-config auto \
      "${SPEC_ARGS[@]}" \
      "${OPT_ARGS[@]}" \
      "$@" >/dev/null
else
  SPEC_ARGS=()
  [ "$SPEC" = "1" ] && SPEC_ARGS=(--speculative-algorithm DFLASH
      --speculative-draft-model-path /models/NVFP4-assistant
      --speculative-draft-model-quantization modelopt_fp4
      --speculative-draft-kv-cache-dtype bf16
      --speculative-num-draft-tokens $((SPEC_K + 1)))
  docker run -d "${COMMON[@]}" \
    "$SGLANG_IMAGE" \
    python3 -m sglang.launch_server \
      --model-path /models/NVFP4 \
      --served-model-name "$SERVED" \
      --host "$HOST" --port "$PORT" \
      --kv-cache-dtype "${SGL_KV:-bf16}" \
      --mem-fraction-static "$MEM_FRAC" \
      --context-length "$MAX_LEN" \
      --max-running-requests "$MAX_SEQS" \
      --tool-call-parser muse --reasoning-parser muse \
      "${SPEC_ARGS[@]}" \
      "$@" >/dev/null
fi

LOG="$HERE/logs/${ENGINE}_$(date +%Y%m%d_%H%M%S).log"
( docker logs -f "$NAME" >"$LOG" 2>&1 & )
ln -sfn "$(basename "$LOG")" "$HERE/logs/latest.log"
echo "started $NAME ($ENGINE) cache=$CACHE_DIR_NAME, log: $LOG"

if [ "${WAIT:-1}" = "1" ]; then
  CHECK_HOST=$HOST; [ "$HOST" = "0.0.0.0" ] && CHECK_HOST=127.0.0.1
  for i in $(seq 1 180); do
    if curl -sf -m 2 "http://$CHECK_HOST:$PORT/v1/models" >/dev/null; then echo "ready on $CHECK_HOST:$PORT"; exit 0; fi
    if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != "true" ]; then
      echo "container exited, last log lines:"; tail -40 "$LOG"; exit 1
    fi
    sleep 5
  done
  echo "not ready after 15 min, see $LOG"; exit 1
fi
