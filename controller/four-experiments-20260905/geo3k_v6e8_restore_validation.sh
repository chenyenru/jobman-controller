#!/usr/bin/env bash
# Isolated full-state durability/restore test; never publishes production progress.
set -Eeuo pipefail
# JAX compilation opens many files; systemd's default soft limit is too low.
ulimit -n 65536
root=/home/rebecca/four-experiments-20260905/geo3k
work="$root/restore-validation-20260907"
mkdir -p "$work"
exec 9>"$root/production.lock"
flock -n 9 || exit 75
shopt -s nullglob
devices=(/dev/vfio/[0-9]*)
test "${#devices[@]}" = 8
if sudo -n fuser "${devices[@]}" >/dev/null 2>&1; then exit 75; else test "$?" = 1; fi
export PATH="$root/venv/bin:$PATH" PYTHONPATH="$root/code"
export HF_HOME="$root/hf-cache" HF_DATASETS_CACHE="$root/hf-cache/datasets"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN TPU_PROCESS_BOUNDS TPU_CHIPS_PER_PROCESS_BOUNDS TPU_VISIBLE_CHIPS
unset JAX_COORDINATOR_ADDRESS JAX_PROCESS_COUNT JAX_PROCESS_INDEX JAX_PROCESS_ID
export CHECKPOINT_BUCKET=rebecca_east5
export CHECKPOINT_PREFIX=qwen3vl-geo3k/validation-v6e8-20260907
cd "$root/code"
common=(--config config/grpo/geo3k-2b.yaml --set "model.path=$root/model" --set "data.id=$root/dataset")
trap 'echo FAILED > "$work/status"' ERR
echo SAVING > "$work/status"
python -u "$root/geo3k_entry.py" "${common[@]}" --set "checkpoint.directory=$work/source" --set training.max_steps=2
echo RESTORING > "$work/status"
python "$root/checkpoint_archive.py" restore --directory "$work/restored" --step 2 --bucket "$CHECKPOINT_BUCKET" --prefix "$CHECKPOINT_PREFIX"
python "$root/geo3k_validation_cleanup.py"
# Local restored checkpoint must actually be consumed by the optimizer, not
# merely unpacked. Validation uses a distinct destination/prefix from production.
export CHECKPOINT_PREFIX=qwen3vl-geo3k/validation-v6e8-20260907-restored
python -u "$root/geo3k_entry.py" "${common[@]}" --set "checkpoint.directory=$work/continued" \
  --set "checkpoint.resume_from=$work/restored" --set checkpoint.resume_step=2 --set training.max_steps=4 --set checkpoint.max_to_keep=1
echo SUCCEEDED > "$work/status"
