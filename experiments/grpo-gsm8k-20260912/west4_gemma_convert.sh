#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
readonly root=/home/rebecca/grpo-gsm8k-20260912
readonly runtime=/home/rebecca/grpo-gsm8k-runtime
readonly hf_root=/dev/shm/gemma4-26b-a4b-base-24548b62aa021d562695c04aaf7758a1ea47990b
readonly output=gs://rebecca_europe_west4/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-west4-v1
test "${TPU_ZONE:?}" = europe-west4-a
test "${GRPO_WORKER:?}" = 0
"$runtime/venv/bin/python" -c 'from google.cloud import storage; b=storage.Client().bucket("rebecca_europe_west4"); b.reload(); assert b.location.upper()=="EUROPE-WEST4"; assert not b.blob("afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-west4-v1/0/_CHECKPOINT_METADATA").exists(), "Committed checkpoint already exists; inspect before retry"'
export HF_TOKEN
HF_TOKEN=$(tr -d '\r\n' < "$root/.hf-token")
export HF_HOME=/dev/shm/hf-cache-gemma4-west4-v1
"$runtime/venv/bin/python" -u -c 'from huggingface_hub import snapshot_download; snapshot_download("google/gemma-4-26B-A4B",revision="24548b62aa021d562695c04aaf7758a1ea47990b",local_dir="/dev/shm/gemma4-26b-a4b-base-24548b62aa021d562695c04aaf7758a1ea47990b",allow_patterns=["*.json","*.safetensors","*.model","*.jinja","*.txt"])'
cd "$root/maxtext-cc79eb8b0172849875f9dd767946113dc9c40d28"
JAX_PLATFORMS=cpu "$runtime/venv/bin/python" -u -m maxtext.checkpoint_conversion.to_maxtext src/maxtext/configs/base.yml model_name=gemma4-26b use_multimodal=false scan_layers=false skip_jax_distributed_system=true checkpoint_storage_use_ocdbt=false checkpoint_storage_use_zarr3=false base_output_directory="$output" --hf_model_path="$hf_root" --lazy_load_tensors=false --eager_load_method=safetensors --save_dtype=bfloat16 --simulated_cpu_devices_count=16
echo "REGIONAL_CONVERSION_COMPLETE checkpoint=$output/0/items"
