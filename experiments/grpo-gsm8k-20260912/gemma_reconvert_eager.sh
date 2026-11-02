#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

readonly root=/home/rebecca/grpo-gsm8k-20260912
readonly revision=24548b62aa021d562695c04aaf7758a1ea47990b
readonly maxtext_revision=cc79eb8b0172849875f9dd767946113dc9c40d28
readonly source_root="$root/maxtext-$maxtext_revision"
readonly runtime=/home/rebecca/grpo-gsm8k-runtime
readonly hf_root=/dev/shm/gemma4-26b-a4b-base-$revision
readonly output=gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-validated-v1
readonly marker="$output/0/_CHECKPOINT_METADATA"

test "${TPU_NAME:?}" = rebecca-jobman-suspended-refresh-east5a-v5p128-x2-20260905-r1-2
test "${TPU_ZONE:?}" = us-east5-a
test "${TPU_WORKER_COUNT:?}" = 16
test "${JOBMAN_QUEUE_NAME:?}" = suspended-refresh-east5a-v5p128-x2-20260905-r1
test "${HOSTNAME##*-w-}" = 0
test -x "$runtime/venv/bin/python"
test "$(<"$source_root/.grpo-source-revision")" = "$maxtext_revision"
test -s "$root/.hf-token"
devices=(/dev/vfio/[0-9]*)
test "${#devices[@]}" = 4
if sudo -n fuser "${devices[@]}" >/dev/null 2>&1; then
  echo "TPU devices unexpectedly owned" >&2
  exit 75
else
  test "$?" = 1
fi
test "$(gcloud storage buckets describe gs://rebecca_east5 --format='value(location)')" = US-EAST5
if gcloud storage objects describe "$marker" >/dev/null 2>&1; then
  echo "Refusing to overwrite existing checkpoint: $marker" >&2
  exit 73
fi

export HF_TOKEN
HF_TOKEN=$(tr -d '\r\n' < "$root/.hf-token")
export HF_HOME=/dev/shm/hf-cache-gemma4-base-eager-v1
mkdir -p "$hf_root" "$HF_HOME"
"$runtime/venv/bin/python" -u -c \
  'from huggingface_hub import snapshot_download; snapshot_download("google/gemma-4-26B-A4B", revision="24548b62aa021d562695c04aaf7758a1ea47990b", local_dir="/dev/shm/gemma4-26b-a4b-base-24548b62aa021d562695c04aaf7758a1ea47990b", allow_patterns=["*.json", "*.safetensors", "*.model", "*.jinja", "*.txt"])'
test -s "$hf_root/model.safetensors.index.json"

cd "$source_root"
JAX_PLATFORMS=cpu "$runtime/venv/bin/python" -u -m maxtext.checkpoint_conversion.to_maxtext \
  src/maxtext/configs/base.yml \
  model_name=gemma4-26b \
  use_multimodal=false \
  scan_layers=false \
  skip_jax_distributed_system=true \
  checkpoint_storage_use_ocdbt=false \
  checkpoint_storage_use_zarr3=false \
  base_output_directory="$output" \
  --hf_model_path="$hf_root" \
  --lazy_load_tensors=false \
  --eager_load_method=safetensors \
  --save_dtype=bfloat16 \
  --simulated_cpu_devices_count=32
gcloud storage objects describe "$marker" --format='value(generation,size,updateTime)'
echo "EAGER_CONVERSION_COMPLETE checkpoint=$output/0/items"
