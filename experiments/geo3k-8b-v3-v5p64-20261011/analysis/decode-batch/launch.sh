#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/home/rebecca/geo3k-8b-v3-v5p64-20261011
worker=$1; coordinator=$2; shift 2
exec 9>"$ROOT/training.lock"; flock -n 9 || exit 75
export PATH="$ROOT/venv/bin:$PATH" PYTHONPATH="$ROOT:$ROOT/dev-opt3/source"
export HF_HOME="$ROOT/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY
export QWEN3VL_VISION_WINDOW_MAX=1024 QWEN3VL_SORT_MICRO_BY_LENGTH=1 QWEN3VL_KV_WRITE=shared_cond QWEN3VL_CAUSAL_MASK=index
export JAX_PLATFORMS=tpu TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1 TUNIX_JAX_DISTRIBUTED_INIT_TIMEOUT_SECONDS=600 JAX_COORDINATOR_ADDRESS="$coordinator:8476" JAX_PROCESS_COUNT=8 JAX_PROCESS_ID="$worker" JAX_ENABLE_COMPILATION_CACHE=false
mkdir -p "$ROOT/logs"
cd "$ROOT/dev-opt3/source"
exec "$ROOT/venv/bin/python" -u "$ROOT/analysis/decode-batch/bench_decode_batch.py" "$@" > "$ROOT/logs/bench-decode-batch-$worker.log" 2>&1
