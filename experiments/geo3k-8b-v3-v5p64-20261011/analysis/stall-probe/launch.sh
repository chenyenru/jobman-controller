#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/home/rebecca/geo3k-8b-v3-v5p64-20261011
worker=$1; coordinator=$2
exec 9>"$ROOT/training.lock"; flock -n 9 || exit 75
export JAX_PLATFORMS=tpu JAX_COORDINATOR_ADDRESS="$coordinator:8476" JAX_NUM_PROCESSES=8 JAX_PROCESS_ID="$worker" JAX_ENABLE_COMPILATION_CACHE=false PYTHONUNBUFFERED=1
exec "$ROOT/venv/bin/python" -u "$ROOT/analysis/stall-probe/probe.py" > "$ROOT/logs/stall-probe-$worker.log" 2>&1
