#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
readonly root=/home/rebecca/grpo-gsm8k-20260912
readonly runtime=/home/rebecca/grpo-gsm8k-runtime
readonly checkpoint=gs://rebecca_central1/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-central-v1
test "${TPU_NAME:?}" = rebecca-jobman-us-central1-b-v6e32-two-20260914-2
test "${TPU_ZONE:?}" = us-central1-b
test "${TPU_WORKER_COUNT:?}" = 8
test "${TPU_ACCELERATOR:?}" = v6e-32
export WANDB_ENTITY=yec01764 WANDB_PROJECT=gsm8k-grpo-maxtext-tunix WANDB_MODE=online
export GRPO_SMOKE_ONLY=1
args=("$TPU_NAME" rl_gsm8k_gemma4_26b_a4b_base_start.yml "$JOB_ID" "gs://rebecca_central1/afterpretraining/grpo-gsm8k/smoke/$JOB_ID" 8 "$JOBMAN_QUEUE_NAME" 4)
GRPO_PREPARE_ONLY=1 bash "$root/external_entry.sh" "${args[@]}"
"$runtime/venv/bin/python" -c 'import wandb; assert wandb.Api(timeout=30).viewer'
if [[ "${GRPO_WORKER:?}" == 0 ]]; then
  "$runtime/venv/bin/python" "$root/wandb_command.py" --project "$WANDB_PROJECT" --run-name "$JOB_ID-regional-conversion" --job-type checkpoint-conversion -- bash "$root/central_gemma_convert.sh"
fi
# Exact object metadata reads only; no prefix listings or cross-region reads.
"$runtime/venv/bin/python" -u -c 'import json,time; from google.cloud import storage; from google.api_core.exceptions import NotFound; b=storage.Client().bucket("rebecca_central1"); b.reload(); assert b.location.upper()=="US-CENTRAL1"; obj=b.blob("afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-central-v1/0/_CHECKPOINT_METADATA"); end=time.monotonic()+2400
while True:
 try:
  m=json.loads(obj.download_as_bytes()); assert m.get("item_handlers") and m.get("commit_timestamp_nsecs"); print("REGIONAL_CHECKPOINT_READY",flush=True); break
 except NotFound:
  if time.monotonic()>end: raise RuntimeError("Regional conversion did not commit within 40 minutes")
  print("Waiting for regional checkpoint conversion",flush=True); time.sleep(30)'
exec bash "$root/external_entry.sh" "${args[@]}"
