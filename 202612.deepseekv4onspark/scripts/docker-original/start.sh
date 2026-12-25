#!/usr/bin/env bash
# Start DeepSeek-V4-Flash-0731 on 2 boxes: worker container on spark2 (node rank 1, headless),
# then head container on spark1 (node rank 0, serves the OpenAI API on :$PORT).
# Usage: start.sh [pp|tp]      (default: PARALLEL from dsv4.conf)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/dsv4.conf"
PARALLEL=${1:-$PARALLEL}

case $PARALLEL in
  pp) SPLIT="--tensor-parallel-size 1 --pipeline-parallel-size 2" ;;
  tp) SPLIT="--tensor-parallel-size 2 --pipeline-parallel-size 1" ;;
  *) echo "PARALLEL must be pp or tp" >&2; exit 1 ;;
esac

# API key (D14): created once, kept private.
if [[ ! -s $API_KEY_FILE ]]; then
  mkdir -p "$(dirname "$API_KEY_FILE")"
  (umask 077; openssl rand -hex 24 > "$API_KEY_FILE")
  echo "Created API key in $API_KEY_FILE"
fi
ENV_FILE=$(dirname "$API_KEY_FILE")/dsv4-api.env
(umask 077; echo "VLLM_API_KEY=$(cat "$API_KEY_FILE")" > "$ENV_FILE")

if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER" ||
   ssh "$WORKER_SSH" "docker ps -a --format '{{.Names}}' | grep -qx $CONTAINER"; then
  echo "A '$CONTAINER' container already exists on one of the boxes. Run stop.sh first." >&2
  exit 1
fi

# Same engine arguments on both nodes.
ARGS="/model --served-model-name $SERVED_NAME --tokenizer-mode deepseek_v4
 $SPLIT --distributed-executor-backend mp
 --nnodes 2 --master-addr $HEAD_CX_IP --master-port $MASTER_PORT
 --max-model-len $MAX_MODEL_LEN --max-num-seqs $MAX_NUM_SEQS --max-num-batched-tokens $MAX_BATCHED_TOKENS
 --gpu-memory-utilization $GPU_MEM_UTIL --kv-cache-dtype $KV_CACHE_DTYPE
 --enable-prefix-caching"
if [ "${SPEC_METHOD:-off}" != off ]; then
  ARGS="$ARGS --speculative-config.method $SPEC_METHOD --speculative-config.model /model"
  [ -n "$SPEC_TOKENS" ] && ARGS="$ARGS --speculative-config.num_speculative_tokens $SPEC_TOKENS"
fi

DOCKER="docker run -d --name $CONTAINER --gpus all --network host --ipc host
 --ulimit memlock=-1 --ulimit stack=67108864 --cap-add IPC_LOCK --device /dev/infiniband
 -v $MODEL_DIR:/model:ro
 -e HF_HUB_OFFLINE=1 -e NCCL_IB_HCA=$NCCL_IB_HCA -e NCCL_IB_GID_INDEX=$NCCL_IB_GID_INDEX
 -e NCCL_SOCKET_IFNAME=$SOCKET_IFNAME -e GLOO_SOCKET_IFNAME=$SOCKET_IFNAME
 -e VLLM_HOST_IP=__HOSTIP__"
ARGS=$(echo $ARGS); DOCKER=$(echo $DOCKER)   # one line each (needed for the ssh command)

# Free page cache so vLLM sees the memory as available (unified memory on GB10).
echo "Dropping page cache on both boxes..."
sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
ssh "$WORKER_SSH" 'sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null'

WORKER_CX_IP=${HEAD_CX_IP%.*}.2
echo "Starting worker on spark2 ($PARALLEL)..."
ssh "$WORKER_SSH" "${DOCKER//__HOSTIP__/$WORKER_CX_IP} --entrypoint vllm $IMAGE serve $ARGS --node-rank 1 --headless" >/dev/null

echo "Starting head on spark1 ($PARALLEL), API on 0.0.0.0:$PORT..."
${DOCKER//__HOSTIP__/$HEAD_CX_IP} --env-file "$ENV_FILE" --entrypoint vllm "$IMAGE" serve $ARGS --node-rank 0 \
  --host 0.0.0.0 --port "$PORT" \
  --enable-auto-tool-choice --tool-call-parser deepseek_v4 --reasoning-parser deepseek_v4 >/dev/null

echo "Started. Loading takes several minutes. Watch with: $HERE/status.sh -w   (logs: docker logs -f $CONTAINER)"
