#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
readonly root=/home/rebecca/grpo-gsm8k-20260912
test "${TPU_NAME:?}" = rebecca-jobman-us-east5-v6e32-five-20260914-4
test "${TPU_ZONE:?}" = us-east5-b
test "${TPU_WORKER_COUNT:?}" = 8
export WANDB_ENTITY=yec01764 WANDB_PROJECT=gsm8k-grpo-maxtext-tunix WANDB_MODE=online
export GRPO_SMOKE_ONLY=1
args=("$TPU_NAME" rl_gsm8k_gemma4_26b_a4b_base_start.yml "$JOB_ID" "gs://rebecca_east5/afterpretraining/grpo-gsm8k/smoke/$JOB_ID" 8 "$JOBMAN_QUEUE_NAME" 4)
GRPO_PREPARE_ONLY=1 bash "$root/external_entry.sh" "${args[@]}"
/home/rebecca/grpo-gsm8k-runtime/venv/bin/python -c 'import wandb; assert wandb.Api(timeout=30).viewer'
touch "$root/$JOB_ID.worker-$GRPO_WORKER.runtime-ready"
echo RUNTIME_READY_WAITING_FOR_ALL_WORKERS
for ((i=0; i<240; i++)); do
  if test -f "$root/$JOB_ID.release"; then
    exec bash "$root/external_entry.sh" "${args[@]}"
  fi
  sleep 5
done
echo 'Runtime release deadline exceeded' >&2
exit 75
