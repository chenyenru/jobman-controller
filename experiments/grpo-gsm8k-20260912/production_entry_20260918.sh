#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
root=/home/rebecca/grpo-gsm8k-20260912
test "$TPU_ZONE" = us-east5-b
test "$(gcloud storage buckets describe gs://rebecca_east5 --format='value(location)')" = US-EAST5
export WANDB_ENTITY=yec01764 WANDB_PROJECT=gsm8k-grpo-maxtext-tunix WANDB_MODE=online
unset GRPO_SMOKE_ONLY
exec bash "$root/external_production_20260918.sh" "$TPU_NAME" rl_gsm8k_gemma4_26b_a4b_base_start.yml "$JOB_ID" "gs://rebecca_east5/afterpretraining/grpo-gsm8k/$JOB_ID" 8 "$JOBMAN_QUEUE_NAME" 4 "$JOB_ID" "gs://rebecca_east5/afterpretraining/grpo-gsm8k/$JOB_ID"
