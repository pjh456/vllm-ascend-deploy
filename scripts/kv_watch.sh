#!/usr/bin/env bash
# Watch vLLM-Ascend PD logs for KV pool / preempt / offload / swap problems.
#
# Run on 1.2 (where docker lives):
#   bash scripts/kv_watch.sh vllm-1-2 5m | tee /tmp/kv_watch.log
#
# Args:
#   $1  compose project prefix (default: vllm-1-2)
#   $2  docker logs --since window (default: 5m)
#
# The filter is intentionally broad but scoped to KV/offload/swap:
#   AscendStore get/load failures, -3007, pool receive failed, evicted keys,
#   PreemptOffload / preempt / offload / swap / H2D / D2H, OOM, timeouts, 500.
set -euo pipefail

PROJECT="${1:-vllm-1-2}"
SINCE="${2:-5m}"

PATTERN='KV pool receive failed|Failed to get|error_codes=\[-3007\]|PreemptOffload|preempt|offload|swap|H2D|D2H|KV pool|evict|out of memory|OOM|timed out|Timeout|500 Internal|receive failed'

pids=()
for role in prefill decode router; do
  name="${PROJECT}-${role}-1"
  if docker inspect "$name" >/dev/null 2>&1; then
    echo "[watch] following $name" >&2
    (
      docker logs -f --since "$SINCE" "$name" 2>&1 \
        | sed -u "s/^/[$role] /" \
        | grep -Ei --line-buffered "$PATTERN"
    ) &
    pids+=("$!")
  else
    echo "[watch] skip missing $name" >&2
  fi
done

cleanup() {
  for pid in "${pids[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup INT TERM

wait
