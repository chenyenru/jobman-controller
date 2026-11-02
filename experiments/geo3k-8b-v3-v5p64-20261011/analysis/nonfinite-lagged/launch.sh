#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/home/rebecca/geo3k-8b-v3-v5p64-20261011
worker=$1; coordinator=$2
exec 9>"$ROOT/training.lock"; flock -n 9 || exit 75
export PATH="$ROOT/venv/bin:$PATH" PYTHONPATH="$ROOT:$ROOT/dev-opt3/source" QWEN_PARITY_ROOT="$ROOT" QWEN_PARITY_PROTOCOL="$ROOT/protocol-train.json"
export HF_HOME="$ROOT/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY
export QWEN_ATTEMPT_ID=profile-train-20261012
export QWEN3VL_VISION_WINDOW_MAX=1024 QWEN3VL_SORT_MICRO_BY_LENGTH=1 QWEN3VL_KV_WRITE=shared_cond QWEN3VL_CAUSAL_MASK=index QWEN3VL_DEBUG_NONFINITE=lagged QWEN3VL_MICRO_TIMING=1 QWEN3VL_GC=update QWEN3VL_MICRO_TIMING_DIR="$ROOT/logs/nonfinite-lagged"
export JAX_PLATFORMS=tpu TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1 TUNIX_JAX_DISTRIBUTED_INIT_TIMEOUT_SECONDS=600 JAX_COORDINATOR_ADDRESS="$coordinator:8476" JAX_PROCESS_COUNT=8 JAX_PROCESS_ID="$worker" JAX_ENABLE_COMPILATION_CACHE=false
source "$ROOT/analysis/nonfinite-lagged/extra.env"  # QWEN3VL_* flags and EXTRA_SETS for this run
mkdir -p "$ROOT/logs" "$ROOT/analysis/nonfinite-lagged"
cd "$ROOT/dev-opt3/source"
exec "$ROOT/venv/bin/python" -u "$ROOT/analysis/nonfinite-lagged/integ_timing_entry.py" --config "$ROOT/config-train.yaml" \
  --set logging.wandb_enabled=false --set checkpoint.disabled=true --set runtime.run_id=qwen3vl-v3-nonfinite-lagged-20261012 $EXTRA_SETS \
  > "$ROOT/logs/nonfinite-lagged-run-$worker.log" 2>&1
