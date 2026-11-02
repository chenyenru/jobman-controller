#!/usr/bin/env bash
# One-time HF -> MaxText conversion of google/gemma-4-26B-A4B @ 24548b62 into the asia-northeast1 bucket, on one asia TPU host
# (CPU only). Same recipe as grpo-gsm8k-20260912/central_gemma_convert.sh (eager-central-v1); the repo is public, no token.
set -Eeuo pipefail
umask 077
readonly runtime=/home/rebecca/gemma4-cot6144-eval-runtime
readonly revision=24548b62aa021d562695c04aaf7758a1ea47990b
readonly hf_root=/home/rebecca/hf-gemma4-26b-a4b-base-$revision  # local disk: logind RemoveIPC wipes user-owned /dev/shm files when the SSH session ends
readonly prefix=afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-asia-v1
readonly output=gs://rebecca_asia_northeast1/$prefix
test "${TPU_ZONE:?}" = asia-northeast1-b
"$runtime/venv/bin/python" -c "from google.cloud import storage; b=storage.Client().bucket('rebecca_asia_northeast1'); b.reload(); assert b.location.upper()=='ASIA-NORTHEAST1'; assert not b.blob('$prefix/0/_CHECKPOINT_METADATA').exists(), 'Committed checkpoint already exists; inspect before retry'"
export HF_HOME=/home/rebecca/hf-cache-gemma4-asia-v1 HF_HUB_DISABLE_TELEMETRY=1
"$runtime/venv/bin/python" -u -c "from huggingface_hub import snapshot_download; snapshot_download('google/gemma-4-26B-A4B',revision='$revision',local_dir='$hf_root',allow_patterns=['*.json','*.safetensors','*.model','*.jinja','*.txt'],token=False,max_workers=8)"
cd "$runtime/maxtext"
JAX_PLATFORMS=cpu PYTHONPATH="$runtime/maxtext/src" "$runtime/venv/bin/python" -u -m maxtext.checkpoint_conversion.to_maxtext src/maxtext/configs/base.yml model_name=gemma4-26b use_multimodal=false scan_layers=false skip_jax_distributed_system=true checkpoint_storage_use_ocdbt=false checkpoint_storage_use_zarr3=false base_output_directory="$output" --hf_model_path="$hf_root" --lazy_load_tensors=false --eager_load_method=safetensors
rm -rf "$hf_root" /home/rebecca/hf-cache-gemma4-asia-v1
echo "REGIONAL_CONVERSION_COMPLETE checkpoint=$output/0/items"
