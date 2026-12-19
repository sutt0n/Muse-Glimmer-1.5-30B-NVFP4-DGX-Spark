#!/usr/bin/env bash
# Print memory usage in bytes for bench_muse.py's memory watchdog.
#
#   mem_spark.sh host                 # default: unified memory used = MemTotal - MemAvailable
#   mem_spark.sh container NAME       # approximate container footprint: max(cgroup current, anon RSS + nvidia-smi GPU used)
#
# On DGX Spark GB10 unified memory, GPU allocations and host allocations share the
# same 121.6 GiB LPDDR5X.  Neither cgroup anon nor MemAvailable alone sees the whole
# picture, so:
#   - mode `host` (authoritative pressure signal) prints used = MemTotal - MemAvailable
#     from /proc/meminfo.  A cap of 110 GiB here means MemAvailable >= 11.6 GiB.
#   - mode `container` is diagnostic; it cannot attribute every unified-memory page
#     to the container.  nvidia-smi is queried for the container's PIDs and added to
#     anonymous RSS, then compared with cgroup memory.current.
# Run this on the Spark host (the machine running the server).
set -uo pipefail

mode=${1:-host}
case "$mode" in
  host)
    awk '/^MemTotal:/{t=$2} /^MemAvailable:/{a=$2} END{printf "%d\n", (t-a)*1024}' /proc/meminfo
    exit 0
    ;;
  container)
    c=${2:?container name}
    pids=$(docker top "$c" -eo pid 2>/dev/null | tail -n +2 | tr '\n' ' ')
    [ -z "$pids" ] && { echo 0; exit 0; }
    cid=$(docker inspect -f '{{.Id}}' "$c" 2>/dev/null || true)
    cg=$(ls -d /sys/fs/cgroup/system.slice/docker-"$cid".scope /sys/fs/cgroup/docker/"$cid" 2>/dev/null | head -1 || true)
    cg_bytes=0
    if [ -n "$cg" ] && [ -r "$cg/memory.current" ]; then
      cg_bytes=$(cat "$cg/memory.current" 2>/dev/null || echo 0)
    fi
    rss_kb=0
    for p in $pids; do
      r=$(awk '/^VmRSS:/{print $2}' "/proc/$p/status" 2>/dev/null || echo 0)
      rss_kb=$((rss_kb + ${r:-0}))
    done
    gpu_bytes=0
    if command -v nvidia-smi >/dev/null 2>&1; then
      while IFS=',' read -r gpid used _; do
        gpid=$(echo "$gpid" | tr -d ' ')
        used=$(echo "$used" | tr -d ' ')
        [ -z "$gpid" ] && continue
        for p in $pids; do
          if [ "$p" = "$gpid" ] && [ -n "$used" ]; then
            gpu_bytes=$((gpu_bytes + used * 1048576))
          fi
        done
      done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true)
    fi
    alt=$((rss_kb * 1024 + gpu_bytes))
    if [ "$alt" -gt "$cg_bytes" ]; then
      echo "$alt"
    else
      echo "$cg_bytes"
    fi
    exit 0
    ;;
  *)
    echo "usage: $0 [host | container NAME]" >&2
    exit 2
    ;;
esac
