#!/usr/bin/env bash
# Start Muse Glimmer 1.5 30B NVFP4 + the DFlash-2 drafter on ONE DGX Spark (GB10), OpenAI-compatible API.
#
# Usage:  ./scripts/start.sh             vLLM nightly + PR #75696 overlay (the tested path)
#         ./scripts/start.sh sglang      SGLang image built from PR #59492 (fallback, config-checked only)
#         ./scripts/start.sh vllm --some-extra-flag ...   (extra args go straight to the server)
#
# Env (defaults = the config we benchmarked):
#   MODELS=$HOME/models/muse-glimmer-1.5   holds NVFP4/ and NVFP4-assistant/ (see README section 3)
#   HOST=0.0.0.0  PORT=8806  NAME=muse-glimmer  SERVED=muse-glimmer-1.5-30b
#   MEM_FRAC=0.80      share of the 121.6 GiB unified memory vLLM may use (do not go above 0.80 on a Spark)
#   KV=fp8             KV cache dtype: fp8 (9.49M-token pool) or auto (BF16, about half the pool)
#   MAX_LEN=1048576    max tokens per request (native context)
#   MAX_SEQS=32        max concurrent requests
#   MAX_BATCHED=8192   prefill chunk size (vLLM --max-num-batched-tokens)
#   SPEC=1             DFlash-2 drafter on (0 = off)
#   SPEC_K=15          drafted tokens per step (num_speculative_tokens); README section 6 has the 15 / 7 / 4 numbers
#   CACHE_DIR=<repo>/cache   mounted as /root/.cache (torch.compile, Triton, FlashInfer JIT), makes restarts faster
#   WAIT=1             wait until /v1/models answers (first boot ~9-10 min)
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
CACHE_DIR=${CACHE_DIR:-$HERE/cache}

ENGINE=vllm
if [ "${1:-}" = "vllm" ] || [ "${1:-}" = "sglang" ]; then ENGINE=$1; shift; fi
MEM_FRAC=${MEM_FRAC:-0.80}
KV=${KV:-fp8}
MAX_LEN=${MAX_LEN:-1048576}
MAX_SEQS=${MAX_SEQS:-32}
MAX_BATCHED=${MAX_BATCHED:-8192}
SPEC=${SPEC:-1}
SPEC_K=${SPEC_K:-15}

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

mkdir -p "$CACHE_DIR" "$HERE/logs"
COMMON=(--name "$NAME" --gpus all --ipc=host --network host
        --ulimit memlock=-1 --ulimit stack=67108864 --restart no
        -v "$MODELS/NVFP4:/models/NVFP4:ro"
        -v "$MODELS/NVFP4-assistant:/models/NVFP4-assistant:ro"
        -v "$CACHE_DIR:/root/.cache"
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
        -e VLLM_CACHE_ROOT=/root/.cache/vllm-$( [ "$SPEC" = "1" ] && echo "k$SPEC_K" || echo nospec ))
# ^ One vLLM torch.compile cache per draft length. vLLM's compile cache key does not include
#   num_speculative_tokens: a cache built at one SPEC_K makes the next boot at another SPEC_K fail in the
#   DFlash-2 candidate selector ("AssertionError: expected size 7==15").

if [ "$ENGINE" = "vllm" ]; then
  SPEC_ARGS=()
  [ "$SPEC" = "1" ] && SPEC_ARGS=(--speculative-config "{\"method\": \"dflash\", \"model\": \"/models/NVFP4-assistant\", \"num_speculative_tokens\": $SPEC_K}")
  docker run -d "${COMMON[@]}" \
    -v "$HERE/overlay/vllm/muse_glimmer.py:$VLLM_PY/model_executor/models/muse_glimmer.py:ro" \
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
      --kv-cache-dtype bf16 \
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
echo "started $NAME ($ENGINE), log: $LOG"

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
