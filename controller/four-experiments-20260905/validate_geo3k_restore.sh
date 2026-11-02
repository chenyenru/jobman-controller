#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/rebecca/four-experiments-20260905/geo3k
exec 9>"$ROOT/bootstrap.lock"
flock -n 9 || { echo 'Original validation still active'; exit 3; }
grep -q '^GEO3K_TWO_STEP_VALIDATION_COMPLETE$' "$ROOT/bootstrap.log"
if sudo -n fuser /dev/accel* /dev/vfio/[0-9]* >/dev/null 2>&1; then
  echo 'TPU is still owned; restore check deferred'; exit 3
fi
export PATH="$ROOT/venv/bin:$PATH"
export HF_HOME="$ROOT/hf-cache" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_DATASETS_CACHE="$ROOT/hf-cache/datasets"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN TPU_PROCESS_BOUNDS TPU_CHIPS_PER_PROCESS_BOUNDS TPU_VISIBLE_CHIPS TPU_PROCESS_ADDRESSES CLOUD_TPU_TASK_ID JAX_COORDINATOR_ADDRESS JAX_PROCESS_COUNT JAX_PROCESS_INDEX
cd "$ROOT/code"
# Same exact config and code as the smoke. Restoring max_steps=2 with a
# checkpoint at update 2 validates the full state, then exits without training.
python -m qwen3vl.grpo --config config/grpo/geo3k-2b.yaml \
  --set "model.path=$ROOT/model" --set "data.id=$ROOT/dataset" \
  --set "checkpoint.directory=$ROOT/restore-validation-checkpoints" \
  --set "checkpoint.resume_from=$ROOT/validation-checkpoints" \
  --set "checkpoint.resume_step=2"
echo GEO3K_FULL_STATE_RESTORE_VALIDATED
