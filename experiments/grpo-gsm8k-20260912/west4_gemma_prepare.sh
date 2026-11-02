#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
readonly root=/home/rebecca/grpo-gsm8k-20260912
readonly runtime=/home/rebecca/grpo-gsm8k-runtime
test "${TPU_NAME:?}" = rebecca-jobman-europe-west4-v6e16-20260914-1
test "${TPU_ZONE:?}" = europe-west4-a
test "${TPU_WORKER_COUNT:?}" = 4
export WANDB_ENTITY=yec01764 WANDB_PROJECT=gsm8k-grpo-maxtext-tunix WANDB_MODE=online
export GRPO_PREPARE_ONLY=1
bash "$root/external_entry.sh" "$TPU_NAME" rl_gsm8k_gemma4_26b_a4b_base_start.yml "$JOB_ID" \
  "gs://rebecca_europe_west4/afterpretraining/grpo-gsm8k/rlzero/$JOB_ID" 4 "$JOBMAN_QUEUE_NAME" 4
"$runtime/venv/bin/python" -c 'import wandb; assert wandb.Api(timeout=30).viewer'
if [[ "${GRPO_WORKER:?}" == 0 ]]; then
  "$runtime/venv/bin/python" "$root/wandb_command.py" --project "$WANDB_PROJECT" \
    --run-name "$JOB_ID-conversion" --job-type checkpoint-conversion -- bash "$root/west4_gemma_convert.sh"
fi
echo RLZERO_PREPARATION_COMPLETE_NO_INFERENCE_LAUNCHED
