#!/usr/bin/env bash
# One bounded optimizer step to validate eight-chip vanilla-JAX rollout.
set -euo pipefail
ROOT=/home/rebecca/four-experiments-20260905/geo3k
exec 9>"$ROOT/batched-validation.lock"
flock -n 9 || exit 0
grep -q '^GEO3K_STANDBY_PREFLIGHT_COMPLETE$' "$ROOT/bootstrap.log"
if sudo -n fuser /dev/accel* /dev/vfio/[0-9]* >/dev/null 2>&1; then
  echo 'TPU occupied; no process stopped'; exit 3
fi
export PATH="$ROOT/venv/bin:$PATH" PYTHONPATH="$ROOT/code-production"
export HF_HOME="$ROOT/hf-cache" HF_DATASETS_CACHE="$ROOT/hf-cache/datasets"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN TPU_PROCESS_BOUNDS TPU_CHIPS_PER_PROCESS_BOUNDS TPU_VISIBLE_CHIPS TPU_PROCESS_ADDRESSES CLOUD_TPU_TASK_ID JAX_COORDINATOR_ADDRESS JAX_PROCESS_COUNT JAX_PROCESS_INDEX
cd "$ROOT/code-production"
python -m qwen3vl.grpo --config config/grpo/geo3k-2b-train.yaml \
  --set "model.path=$ROOT/model" --set "data.id=$ROOT/dataset" \
  --set rollout.prompts_per_process=8 --set rollout.batch_size=8 --set rollout.fsdp=true \
  --set vision.forced_length=8192 --set vision.forced_windows=9 --set vision.forced_hw=8192 \
  --set training.prompt_micro_batch_size=8 --set training.max_steps=1 \
  --set checkpoint.disabled=true --set "checkpoint.directory=$ROOT/batched-validation-checkpoints" \
  --set runtime.run_id=geo3k-eight-chip-batched-validation
echo GEO3K_EIGHT_CHIP_BATCHED_VALIDATION_COMPLETE
