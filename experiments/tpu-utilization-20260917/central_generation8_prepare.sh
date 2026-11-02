#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
readonly root=/home/rebecca/grpo-gsm8k-20260912
readonly runtime=/home/rebecca/grpo-gsm8k-runtime
test "${TPU_NAME:?}" = rebecca-jobman-us-central1-b-v6e32-two--r650b513a6feed7e371b8
test "${TPU_ZONE:?}" = us-central1-b
test "${TPU_WORKER_COUNT:?}" = 8
test "${TPU_ACCELERATOR:?}" = v6e-32
export WANDB_ENTITY=yec01764 WANDB_PROJECT=gsm8k-grpo-maxtext-tunix WANDB_MODE=online
GRPO_PREPARE_ONLY=1 bash "$root/external_entry.sh" "$TPU_NAME" rl_gsm8k_gemma4_26b_a4b_base_start.yml "$JOB_ID" "gs://rebecca_central1/afterpretraining/grpo-gsm8k/rlzero/$JOB_ID" 8 "$JOBMAN_QUEUE_NAME" 4
"$runtime/venv/bin/python" -c 'import wandb; assert wandb.Api(timeout=30).viewer'
if [[ "${GRPO_WORKER:?}" == 0 ]]; then
  "$runtime/venv/bin/python" "$root/wandb_command.py" --project "$WANDB_PROJECT" --run-name "$JOB_ID" --job-type checkpoint-validation -- "$runtime/venv/bin/python" -c 'import json; from google.cloud import storage; b=storage.Client().bucket("rebecca_central1"); b.reload(); assert b.location.upper()=="US-CENTRAL1"; m=json.loads(b.blob("afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-central-v1/0/_CHECKPOINT_METADATA").download_as_bytes()); assert m.get("item_handlers") and m.get("commit_timestamp_nsecs"); print("EXISTING_CENTRAL_CHECKPOINT_COMMITTED")'
fi
echo "RLZERO_WORKER_PREPARATION_COMPLETE worker=$GRPO_WORKER"
# No reconversion, no checkpoint overwrite, and no training fallthrough.
