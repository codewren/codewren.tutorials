#!/usr/bin/env bash
# Stop DeepSeek-V4-Flash-0731 on both boxes (head first, then worker) and remove the containers.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/dsv4.conf"

echo "spark1: $(docker rm -f "$CONTAINER" 2>&1 | tail -1)"
echo "spark2: $(ssh "$WORKER_SSH" "docker rm -f $CONTAINER" 2>&1 | tail -1)"
