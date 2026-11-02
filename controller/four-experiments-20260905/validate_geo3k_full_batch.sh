#!/usr/bin/env bash
# The first real production-sized rollout. Local-only until upload approval.
set -euo pipefail
ROOT=/home/rebecca/four-experiments-20260905/geo3k
exec 9>"$ROOT/production.lock"
flock -n 9 || exit 0
grep -q '^GEO3K_FULL_STATE_RESTORE_VALIDATED$' "$ROOT/restore-validation.log"
if sudo -n fuser /dev/accel* /dev/vfio/[0-9]* >/dev/null 2>&1; then
  echo 'TPU occupied; no workload stopped'; exit 3
fi
export PATH="$ROOT/venv/bin:$PATH"
export PYTHONPATH="$ROOT/code-production"
export HF_HOME="$ROOT/hf-cache" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_DATASETS_CACHE="$ROOT/hf-cache/datasets"
export PYTHONUNBUFFERED=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN TPU_PROCESS_BOUNDS TPU_CHIPS_PER_PROCESS_BOUNDS TPU_VISIBLE_CHIPS TPU_PROCESS_ADDRESSES CLOUD_TPU_TASK_ID JAX_COORDINATOR_ADDRESS JAX_PROCESS_COUNT JAX_PROCESS_INDEX
cd "$ROOT/code-production"
python - <<'PY'
from pathlib import Path
import shutil
import qwen3vl
root=Path('/home/rebecca/four-experiments-20260905/geo3k')
assert Path(qwen3vl.__file__).resolve().parent.parent==root/'code-production'
assert shutil.disk_usage(root).free>28*1024**3
assert not (root/'production-checkpoints'/'4').exists(), 'Existing first production checkpoint must be resumed, not overwritten'
PY
python -m qwen3vl.grpo --config config/grpo/geo3k-2b-train.yaml \
  --set "model.path=$ROOT/model" --set "data.id=$ROOT/dataset" \
  --set "checkpoint.directory=$ROOT/production-checkpoints" \
  --set checkpoint.every_n_steps=4 --set checkpoint.max_to_keep=1 \
  --set training.max_steps=4
echo GEO3K_FULL_PRODUCTION_BATCH_VALIDATED
