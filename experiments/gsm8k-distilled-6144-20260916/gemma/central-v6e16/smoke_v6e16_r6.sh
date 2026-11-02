#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

readonly root=/home/rebecca/gsm8k-distilled-6144-20260916/gemma/central-v6e16
readonly source=/home/rebecca/gsm8k-distilled-20260912/source/records.json
readonly work=/home/rebecca/gemma4-cot6144-central-v6e16-runtime
readonly maxtext_revision=cc79eb8b0172849875f9dd767946113dc9c40d28
readonly conversion=gs://rebecca_central1/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-central-v1
case "${COT_EXPECTED_RESTORE_STEP:-0}" in
  0)
    readonly output=gs://rebecca_central1/afterpretraining/sft-gsm8k/gemma4-cot6144-central-v6e16/$COT_RUN_ID
    readonly smoke_wandb_id=gemma4-cot6144-central-v6e16-smoke-r6
    ;;
  1)
    test -s "${COT_RESTORE_RECEIPT:?Step-one restore requires a staged durable receipt}"
    readonly output=gs://rebecca_central1/afterpretraining/sft-gsm8k/gemma4-cot6144-central-v6e16/$COT_RUN_ID/restore-step1
    readonly smoke_wandb_id=gemma4-cot6144-central-v6e16-restore-r1
    ;;
  *) echo 'Unsupported smoke restore step' >&2; exit 64 ;;
esac
readonly gcloud=/snap/bin/gcloud

test "${TPU_ZONE:?}" = us-central1-b
test "${TPU_WORKER_COUNT:?}" = 4
test "$("$gcloud" storage buckets describe gs://rebecca_central1 --format='value(location)')" = US-CENTRAL1
devices=(/dev/vfio/[0-9]*)
test "${#devices[@]}" = 4
python3 "$root/device_guard.py"

# Setup is a separate, hash-verified stage. Never improvise dependency installation at launch.
test -x "$work/venv/bin/python"
test -d "$work/maxtext/.git"
test "$(git -C "$work/maxtext" rev-parse HEAD)" = "$maxtext_revision"
test -s "$root/launch-prerequisites.json"
"$work/venv/bin/python" "$root/check_prerequisites.py"
"$gcloud" storage objects describe "$conversion/0/_CHECKPOINT_METADATA" >/dev/null
python3 "$root/device_guard.py"

cd "$work/maxtext"
export MAXTEXT_ROOT="$work/maxtext" WANDB_ENTITY=yec01764 WANDB_PROJECT=gemma4-gsm8k-distilled-sft WANDB_RUN_ID="$smoke_wandb_id" WANDB_MODE=online TOKENIZERS_PARALLELISM=false JAX_PLATFORMS=tpu
exec "$work/venv/bin/python" -u "$root/run_train.py" src/maxtext/configs/post_train/sft.yml \
  model_name=gemma4-26b use_multimodal=false scan_layers=false tokenizer_path="$root/data/tokenizer" chat_template_path="$root/chat_template.jinja" \
  load_parameters_path="$conversion/0/items" run_name="$WANDB_RUN_ID" base_output_directory="$output" \
  ici_fsdp_parallelism=16 ici_tensor_parallelism=1 dtype=bfloat16 weight_dtype=bfloat16 mu_dtype=bfloat16 attention=flash remat_policy=full num_vocab_tiling=16 \
  enable_dropout=false dropout_rate=0.0 per_device_batch_size=2 gradient_accumulation_steps=1 steps=233 learning_rate_schedule_steps=233 \
  learning_rate=1e-5 lr_schedule_type=cosine learning_rate_final_fraction=0.1 warmup_steps_fraction=0.05 opt_type=adamw adam_b1=0.9 adam_b2=0.95 adam_eps=1e-8 adam_weight_decay=0.1 \
  max_target_length=6144 gradient_clipping_threshold=0.0 hf_path=json hf_train_files="$root/data/train.jsonl" train_split=train train_data_columns='[question,answer]' \
  sft_train_on_completion_only=true packing=false num_epoch=1 enable_data_shuffling=true data_shuffle_seed=42 eval_interval=-1 checkpoint_period=1 async_checkpointing=false grain_worker_count=0
