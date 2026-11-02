#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
readonly root=/home/rebecca/grpo-gsm8k-20260912
readonly runtime=/home/rebecca/grpo-gsm8k-runtime
readonly source_root=$root/maxtext-cc79eb8b0172849875f9dd767946113dc9c40d28
config_name=rlzero_gemma_central_smoke.yml
if [[ "${JOB_ID:?}" == gemma4-rlzero-central-grpo-smoke-r3 ]]; then
  export RLZERO_FIXED_KV_BLOCKS=256
  config_name=rlzero_gemma_central_smoke_r3.yml
else
  test "$JOB_ID" = gemma4-rlzero-central-grpo-smoke-r1
  test -z "${RLZERO_FIXED_KV_BLOCKS:-}"
fi
test "${TPU_NAME:?}" = rebecca-jobman-us-central1-b-v6e32-two--r650b513a6feed7e371b8
test "${TPU_ZONE:?}" = us-central1-b
test "${TPU_WORKER_COUNT:?}" = 8
test "${TPU_ACCELERATOR:?}" = v6e-32
devices=(/dev/vfio/[0-9]*)
test "${#devices[@]}" = 4
if sudo -n fuser "${devices[@]}" >/dev/null 2>&1; then exit 75; else test "$?" = 1; fi
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export RLZERO_PROFILE=central-smoke
export TOKENIZERS_PARALLELISM=false JAX_PLATFORMS=tpu
export JAX_COMPILATION_CACHE_DIR="$runtime/jax-cache-$JOB_ID"
export VLLM_XLA_CACHE_PATH="$JAX_COMPILATION_CACHE_DIR"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 NEW_MODEL_DESIGN=1 MAXTEXT_VLLM_GLOBAL_MESH=1 NUM_PRECOMPILE_WORKERS=1
export WANDB_ENTITY=yec01764 WANDB_PROJECT=gsm8k-grpo-maxtext-tunix WANDB_MODE=online WANDB_SILENT=true
export RLZERO_COMPLETIONS_LOG="$root/$JOB_ID.completions.jsonl"
unset LIBTPU_INIT_ARGS
install -m 600 "$root/$config_name" "$source_root/src/maxtext/configs/post_train/$config_name"
cd "$source_root"
exec "$runtime/venv/bin/python" -u "$root/rlzero_train_entry_repaired.py" "src/maxtext/configs/post_train/$config_name"
