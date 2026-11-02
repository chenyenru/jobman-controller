#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
readonly root=/home/rebecca/grpo-gsm8k-20260912
readonly runtime=/home/rebecca/grpo-gsm8k-runtime
readonly source_root=$root/maxtext-cc79eb8b0172849875f9dd767946113dc9c40d28
test "${TPU_NAME:?}" = rebecca-jobman-europe-west4-v6e16-20260914-1
test "${TPU_ZONE:?}" = europe-west4-a
test "${TPU_WORKER_COUNT:?}" = 4
devices=(/dev/vfio/[0-9]*)
test "${#devices[@]}" = 4
if sudo -n fuser "${devices[@]}" >/dev/null 2>&1; then exit 75; else test "$?" = 1; fi
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false JAX_PLATFORMS=tpu
export JAX_COMPILATION_CACHE_DIR="$runtime/jax-cache-$JOB_ID"
export VLLM_XLA_CACHE_PATH="$JAX_COMPILATION_CACHE_DIR"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 NEW_MODEL_DESIGN=1 MAXTEXT_VLLM_GLOBAL_MESH=1 NUM_PRECOMPILE_WORKERS=1
export WANDB_ENTITY=yec01764 WANDB_PROJECT=gsm8k-grpo-maxtext-tunix WANDB_MODE=online WANDB_SILENT=true
export RLZERO_COMPLETIONS_LOG="$root/$JOB_ID.completions.jsonl"
unset LIBTPU_INIT_ARGS
install -m 600 "$root/rlzero_gemma_west4_smoke.yml" "$source_root/src/maxtext/configs/post_train/rlzero_gemma_west4_smoke.yml"
cd "$source_root"
exec "$runtime/venv/bin/python" -u "$root/rlzero_train_entry.py" src/maxtext/configs/post_train/rlzero_gemma_west4_smoke.yml
