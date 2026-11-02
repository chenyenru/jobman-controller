#!/bin/bash
# TPU-host path/env setup for tpu-vero-eval. Source before ad-hoc lmms_eval
# invocations:
#   source set_paths_tpu.sh
#   python3 -m lmms_eval --model vllm_tpu ...
#
# The launcher at examples/eval_qwen3vl_tpu_chartqa.sh already sources its
# own venv, so this file is a convenience for interactive sessions.

source "$HOME/.local/bin/env" 2>/dev/null || true
source "$HOME/.venvs/qwen3vl-grpo-vllm/bin/activate"

export REPO_ROOT="/home/rebecca/repo"
export ROOT_PATH="/home/rebecca/bucket"

export HF_HOME="$ROOT_PATH/hf_cache"
export VLLM_CACHE_ROOT="$ROOT_PATH/vllm_cache"
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT"

# Offline HF after Option-A bucket staging (lmms-lab/ChartQA from Della).
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

# Persistent JAX compile cache shared across runs.
export JAX_COMPILATION_CACHE_DIR="gs://rebecca_central1/jax_caches/qwen3vl_eval"

# vLLM-on-TPU env vars (also set inside lmms_eval/models/simple/vllm_tpu.py).
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export TPU_BACKEND_TYPE=jax
export TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS=1
