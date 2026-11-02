#!/usr/bin/env bash
# Bounded full production batch using the validated eight-chip rollout recipe.
# Local checkpoints only: external optimizer-state publication needs approval.
set -euo pipefail
ROOT=/home/rebecca/four-experiments-20260905/geo3k
exec 9>"$ROOT/production.lock"
flock -n 9 || exit 0
grep -q '^GEO3K_FULL_STATE_RESTORE_VALIDATED$' "$ROOT/restore-validation.log"
if sudo -n fuser /dev/accel* /dev/vfio/[0-9]* >/dev/null 2>&1; then
  echo 'TPU occupied; no workload stopped'; exit 3
fi
export PATH="$ROOT/venv/bin:$PATH" PYTHONPATH="$ROOT/code-production"
export HF_HOME="$ROOT/hf-cache" HF_DATASETS_CACHE="$ROOT/hf-cache/datasets"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN TPU_PROCESS_BOUNDS TPU_CHIPS_PER_PROCESS_BOUNDS TPU_VISIBLE_CHIPS TPU_PROCESS_ADDRESSES CLOUD_TPU_TASK_ID JAX_COORDINATOR_ADDRESS JAX_PROCESS_COUNT JAX_PROCESS_INDEX
cd "$ROOT/code-production"
python - <<'PY'
from pathlib import Path
import shutil
import qwen3vl
root=Path('/home/rebecca/four-experiments-20260905/geo3k')
assert Path(qwen3vl.__file__).resolve().parent.parent==root/'code-production'
assert shutil.disk_usage(root).free>28*1024**3
assert not (root/'production-batched-checkpoints'/'4').exists(), 'Resume existing checkpoint; do not overwrite'
PY
python -m qwen3vl.grpo --config config/grpo/geo3k-2b-train.yaml \
  --set "model.path=$ROOT/model" --set "data.id=$ROOT/dataset" \
  --set rollout.batch_size=8 --set rollout.fsdp=true \
  --set vision.forced_length=8192 --set vision.forced_windows=9 --set vision.forced_hw=8192 \
  --set "checkpoint.directory=$ROOT/production-batched-checkpoints" \
  --set checkpoint.every_n_steps=4 --set checkpoint.max_to_keep=1 \
  --set training.max_steps=4 --set runtime.run_id=geo3k-full-batch-eight-chip-validation
echo GEO3K_FULL_PRODUCTION_BATCH_VALIDATED
