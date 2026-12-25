#!/usr/bin/env bash
# Status of DeepSeek-V4-Flash-0731 on both boxes.
# Usage: status.sh        one snapshot
#        status.sh -w [N] refresh every N seconds (default 5) until Ctrl-C
#        status.sh -l     follow the head container log
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/dsv4.conf"

if [[ ${1:-} == -l ]]; then exec docker logs -f --tail 50 "$CONTAINER"; fi

KEY=$(cat "$API_KEY_FILE" 2>/dev/null || true)
BOX_CMD="s=\$(docker ps -a --filter name=^${CONTAINER}\$ --format '{{.Status}}' | head -1); echo \"\${s:-none}\";
 free -g | awk '/Mem:/{print \$2, \$3, \$6, \$7}';
 nvidia-smi --query-gpu=utilization.gpu,power.draw,temperature.gpu --format=csv,noheader 2>/dev/null"

box() {  # name, output of BOX_CMD
  local name=$1; mapfile -t L <<<"$2"
  read -r tot used cache avail <<<"${L[1]:-}"
  printf '%-7s container: %-28s mem: %s GB used, %s GB avail (of %s)  GPU: %s\n' \
    "$name" "${L[0]:-none}" "${used:-?}" "${avail:-?}" "${tot:-?}" "${L[2]:-?}"
  [[ -n ${avail:-} && $avail -lt 10 ]] && echo "      ! $name has less than 10 GB available (reserve D3)"
}

snapshot() {
  echo "=== $(date '+%F %T')  ($PARALLEL default, model $SERVED_NAME)"
  box spark1 "$(bash -c "$BOX_CMD")"
  box spark2 "$(ssh -o ConnectTimeout=5 "$WORKER_SSH" "$BOX_CMD" 2>/dev/null)"
  if curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo "API   healthy on :$PORT  models: $(curl -s -m 3 -H "Authorization: Bearer $KEY" \
      "http://127.0.0.1:$PORT/v1/models" | grep -o '"id":"[^"]*"' | head -1)"
    curl -s -m 3 "http://127.0.0.1:$PORT/metrics" | awk '
      /^vllm:num_requests_running/ {run=$2} /^vllm:num_requests_waiting/ {wait=$2}
      /^vllm:(gpu_|kv_)cache_usage_perc/ {kv=$2*100}
      /^vllm:prompt_tokens_total/ {pt=$2} /^vllm:generation_tokens_total/ {gt=$2}
      /^vllm:prefix_cache_hits_total/ {ph=$2} /^vllm:prefix_cache_queries_total/ {pq=$2}
      END {printf "load  running %d  waiting %d  KV cache %.1f%%  prompt tok %d  gen tok %d  prefix hit %.0f%%\n",
           run, wait, kv, pt, gt, (pq>0? 100*ph/pq : 0)}'
  else
    echo "API   not answering on :$PORT (loading or stopped). Last head log line:"
    docker logs --tail 1 "$CONTAINER" 2>&1 | cut -c1-200 | sed 's/^/      /'
  fi
}

if [[ ${1:-} == -w ]]; then
  N=${2:-5}; prev=""; prevt=0
  while true; do
    out=$(snapshot); clear; echo "$out"
    gt=$(curl -s -m 3 "http://127.0.0.1:$PORT/metrics" 2>/dev/null | awk '/^vllm:generation_tokens_total/{print int($2)}')
    now=$(date +%s)
    [[ -n $gt && -n $prev ]] && echo "speed $(( (gt-prev)/(now-prevt) )) generated tok/s (all requests, last ${N}s)"
    prev=$gt; prevt=$now; sleep "$N"
  done
else
  snapshot
fi
exit 0
