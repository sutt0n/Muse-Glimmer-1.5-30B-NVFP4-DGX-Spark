#!/usr/bin/env bash
# Serialized GPU queue: run bench_muse.py on each config in order, one GPU job at a
# time across all callers.  Run from control-plane/ (the directory holding configs/
# and ledger.jsonl) or set CONTROL_ROOT.
#   scripts/queue.sh baseline-c1 baseline-c1 baseline
#   BENCH_FLAGS="--out results/ctl.json" scripts/queue.sh baseline-c1
# Detach long queues so they survive agent/terminal restarts:
#   setsid nohup bash scripts/queue.sh baseline-c1 baseline-c1 > queue.log 2>&1 < /dev/null & disown
#
# This queue never starts or stops the server; it only runs benchmarks against the
# existing server on the config's base_url.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${CONTROL_ROOT:-$(cd "$HERE/.." && pwd)}
BENCH=${BENCH:-$HERE/bench_muse.py}
LOCK=${QUEUE_LOCK:-/tmp/muse-glimmer-hillclimb.lock}
cd "$ROOT"

# Prefer flock when available (Linux/Spark); macOS lacks it, so fall back to an
# atomic mkdir lock.
if command -v flock >/dev/null 2>&1; then
  exec 9>"$LOCK"
  flock 9
else
  LOCKDIR="${LOCK}.d"
  while ! mkdir "$LOCKDIR" 2>/dev/null; do sleep 1; done
  trap 'rmdir "$LOCKDIR" 2>/dev/null || true' EXIT
fi

for n in "$@"; do
  cfg="configs/$n.json"
  [ -f "$cfg" ] || cfg="$n"
  out="runs-$(basename "$cfg" .json).log"
  python3 "$BENCH" run "$cfg" ${BENCH_FLAGS:-} > "$out" 2>&1 || true
  echo "done $n: $(tail -c 300 "$out" | tr '\n' ' ' | cut -c1-200)"
done
echo QUEUE_DONE "$@"
