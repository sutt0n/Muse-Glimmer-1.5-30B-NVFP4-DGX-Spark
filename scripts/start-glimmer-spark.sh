#!/usr/bin/env bash
# Safe Opt5a profile for Muse Glimmer 1.5 30B NVFP4 on one DGX Spark (GB10).
#
# Matches the recipe's verified Opt5a defaults, with local-safety changes:
#   - PYTORCH_CUDA_ALLOC_CONF is NOT set by default (expandable_segments caused
#     runaway unified-memory allocation during vision encoder cache profiling on GB10)
#   - isolated VLLM_CACHE_ROOT via CACHE_TAG=ultimate-opt5a (vllm-k15-ultimate-opt5a)
#   - HOST defaults to 127.0.0.1; override HOST=<gateway ip> only if a gateway is configured
#   - refuses to start while Qwen4 (port 8014 or aldrise_v81_* containers) is active
#
# Manual invocation only: this profile installs no systemd unit or autostart.
# Do not run while Qwen4 is serving; stop/snapshot Qwen4 first.
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)

# ---- Qwen4 safety guard (fail closed) ------------------------------------
qwen_active=0
if command -v ss >/dev/null 2>&1 && ss -Hltn "sport = :8014" 2>/dev/null | grep -q .; then
  qwen_active=1
fi
if curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:8014/health >/dev/null 2>&1; then
  qwen_active=1
fi
if docker ps --format '{{.Names}}' 2>/dev/null | grep -qxE 'aldrise_v81_(engine|http)'; then
  qwen_active=1
fi
if [ "$qwen_active" = 1 ]; then
  echo "refusing to start: Qwen4 is active on :8014 (or aldrise_v81_* containers are running)." >&2
  echo "Stop Qwen4 first; this profile will not auto-start over it." >&2
  exit 1
fi

export MODELS=${MODELS:-$HOME/models/muse-glimmer-1.5}
export NAME=${NAME:-muse-glimmer}
export HOST=${HOST:-127.0.0.1}
export PORT=${PORT:-8806}
export SERVED=${SERVED:-muse-glimmer-1.5-30b}
export VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:nightly-bbeefbde4d0914d96e92674cce4458e0bcce4b22}

# Opt5a recipe defaults (keep explicit so the profile stays pinned to the tested recipe).
export MEM_FRAC=${MEM_FRAC:-0.84}
export KV=${KV:-fp8}
export MAX_LEN=${MAX_LEN:-1048576}
export MAX_SEQS=${MAX_SEQS:-64}
export MAX_BATCHED=${MAX_BATCHED:-8192}
export SPEC=${SPEC:-1}
export SPEC_K=${SPEC_K:-15}
export ADAPTIVE_VERIFY=${ADAPTIVE_VERIFY:-1}
export USE_OVERLAYS=${USE_OVERLAYS:-1}
export ATTN_BACKEND=${ATTN_BACKEND:-TRITON_ATTN}

# Local-safety overrides.
export CACHE_TAG=${CACHE_TAG:-ultimate-opt5a}
export CACHE_DIR=${CACHE_DIR:-$HERE/cache}
# Leave PYTORCH_CUDA_ALLOC_CONF unset unless explicitly tested; the recipe does not set it.
export WAIT=${WAIT:-1}

# ---- preflight checks -----------------------------------------------------
if docker inspect "$NAME" >/dev/null 2>&1; then
  echo "refusing to start: container $NAME already exists (./scripts/stop.sh first)" >&2
  exit 1
fi
if command -v ss >/dev/null 2>&1 && ss -Hltn "sport = :$PORT" 2>/dev/null | grep -q .; then
  echo "refusing to start: port $PORT is already in use" >&2
  exit 1
fi
if ! docker image inspect "$VLLM_IMAGE" >/dev/null 2>&1; then
  echo "missing local image $VLLM_IMAGE; pull it first (docker pull $VLLM_IMAGE)" >&2
  exit 1
fi
for d in "$MODELS/NVFP4" "$MODELS/NVFP4-assistant"; do
  [ -f "$d/config.json" ] || { echo "missing $d/config.json (set MODELS=... or run tools/download.sh)" >&2; exit 1; }
done

exec "$HERE/scripts/start.sh" "$@"
