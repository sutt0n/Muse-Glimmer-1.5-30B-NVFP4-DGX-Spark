#!/usr/bin/env bash
# Fast text-only screening profile for Muse Glimmer 1.5 30B NVFP4 (E3 deterministic).
#
# Boots the SAME deterministic E3 recipe as production, but with:
#   - MEM_FRAC=0.74 (text-only KV pool ~9.8M tokens; safe for unified memory)
#   - --skip-mm-profiling (skips the ~4.5 min vision-encoder profiling)
# This is ONLY for candidate screening. It is not a vision-serving profile:
# final promotion requires a normal production-vision E3 boot (MEM_FRAC=0.84,
# no --skip-mm-profiling). Start/stop production with scripts/start-glimmer-spark.sh
# and scripts/stop.sh; this helper wraps the same scripts/start.sh path.
#
# Usage: ./scripts/start-screen.sh [vllm] [extra vllm serve args...]
# Env: everything accepted by scripts/start.sh (e.g. MUSE_STAIRCUT=1 to enable
#      the env-gated StairCut adaptive-width overlay). Defaults below pin E3.
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)

# E3 deterministic production defaults (must match the baseline recipe).
export MEM_FRAC=${MEM_FRAC:-0.74}
export KV=${KV:-fp8}
export MAX_LEN=${MAX_LEN:-1048576}
export MAX_SEQS=${MAX_SEQS:-64}
export MAX_BATCHED=${MAX_BATCHED:-8192}
export SPEC=${SPEC:-1}
export SPEC_K=${SPEC_K:-15}
export ADAPTIVE_VERIFY=${ADAPTIVE_VERIFY:-1}
export USE_OVERLAYS=${USE_OVERLAYS:-1}
export ATTN_BACKEND=${ATTN_BACKEND:-TRITON_ATTN}
export KERNEL_CONFIG=${KERNEL_CONFIG:-'{"linear_backend_per_quant":{"nvfp4_w4a16":"flashinfer_cutedsl","nvfp4_w4a4":"b12x"}}'}
export VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=${VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS:-bf16_fp4_cute_dsl_gemm}
# Keep the exact production E3 compile-cache key so the warm AOT artifacts from
# the E3 production boot are reused (avoids cold-compile numeric drift).
export CACHE_TAG=${CACHE_TAG:-det-cutedsl-b12x}
export CACHE_DIR=${CACHE_DIR:-$HERE/cache}
export HOST=${HOST:-127.0.0.1}
export PORT=${PORT:-8806}
export NAME=${NAME:-muse-glimmer}
export SERVED=${SERVED:-muse-glimmer-1.5-30b}
export WAIT=${WAIT:-1}

# Unified-memory safety: never inherit the known-unsafe allocator setting.
if [ -n "${PYTORCH_CUDA_ALLOC_CONF:-}" ]; then
  case "$PYTORCH_CUDA_ALLOC_CONF" in
    *expandable_segments*)
      echo "refusing to start: PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF} sets expandable_segments (unsafe on GB10)" >&2
      exit 1
      ;;
  esac
fi

if [ "${1:-}" = "vllm" ]; then shift; fi

# This helper is text-only screening: reject a vision profile request.
for arg in "$@"; do
  if [ "$arg" = "--skip-mm-profiling=false" ]; then
    echo "start-screen.sh is for text-only screening; use scripts/start-glimmer-spark.sh for vision serving" >&2
    exit 1
  fi
done

echo "screen profile: E3 deterministic env, MEM_FRAC=$MEM_FRAC, --skip-mm-profiling, CACHE_TAG=$CACHE_TAG" >&2
exec "$HERE/scripts/start-glimmer-spark.sh" vllm --skip-mm-profiling "$@"
