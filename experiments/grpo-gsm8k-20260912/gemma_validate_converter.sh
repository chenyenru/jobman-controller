#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

readonly root=/home/rebecca/grpo-gsm8k-20260912
readonly maxtext_revision=cc79eb8b0172849875f9dd767946113dc9c40d28
readonly source_root="$root/maxtext-$maxtext_revision"
readonly runtime=/home/rebecca/grpo-gsm8k-runtime
readonly checkpoint_kind=${1:?original or eager checkpoint}
case "$checkpoint_kind" in
  original)
    readonly checkpoint=gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/items
    ;;
  eager)
    readonly checkpoint=gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-validated-v1/0/items
    ;;
  *) exit 64 ;;
esac

test "${TPU_NAME:?}" = rebecca-jobman-suspended-refresh-east5a-v5p128-x2-20260905-r1-2
test "${TPU_ZONE:?}" = us-east5-a
test "${TPU_WORKER_COUNT:?}" = 16
test "${JOBMAN_QUEUE_NAME:?}" = suspended-refresh-east5a-v5p128-x2-20260905-r1
wid=${HOSTNAME##*-w-}
[[ "$wid" =~ ^([0-9]|1[0-5])$ ]]
export CLOUD_TPU_TASK_ID="$wid"
test -x "$runtime/venv/bin/python"
test "$(<"$source_root/.grpo-source-revision")" = "$maxtext_revision"
test -s /home/rebecca/gemma4-26b-gsm8k-20260911/model-assets/tokenizer.json
devices=(/dev/vfio/[0-9]*)
test "${#devices[@]}" = 4
if sudo -n fuser "${devices[@]}" >/dev/null 2>&1; then
  echo "TPU devices unexpectedly owned on worker $wid" >&2
  exit 75
else
  test "$?" = 1
fi

export TOKENIZERS_PARALLELISM=false
export JAX_PLATFORMS=tpu
export LIBTPU_INIT_ARGS=--xla_tpu_scoped_vmem_limit_kib=65472
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export NEW_MODEL_DESIGN=1
export MAXTEXT_VLLM_GLOBAL_MESH=1
export NUM_PRECOMPILE_WORKERS=1
export JAX_COMPILATION_CACHE_DIR="$runtime/jax-cache-gemma4-converter-$checkpoint_kind-v1"
export VLLM_XLA_CACHE_PATH="$JAX_COMPILATION_CACHE_DIR"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"

cd "$source_root"
exec "$runtime/venv/bin/python" -u "$root/preinit_validate_converter.py" \
  src/maxtext/configs/post_train/rl.yml \
  model_name=gemma4-26b \
  tokenizer_type=huggingface \
  tokenizer_path=/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets \
  load_parameters_path="$checkpoint" \
  run_name="gemma4-converter-validation-$checkpoint_kind-v1" \
  use_multimodal=false \
  scan_layers=false \
  skip_jax_distributed_system=false \
  use_pathways=false \
  enable_single_controller=false \
  enable_multi_tier_checkpointing=false \
  enable_emergency_checkpoint=false \
  inference_benchmark_test=false \
  compile_topology_num_slices=-1 \
  hardware=tpu \
  jax_distributed_initialization_timeout=300 \
  enable_checkpointing=true \
  per_device_batch_size=1 \
  max_prefill_predict_length=32 \
  max_target_length=64 \
  steps=1 \
  dtype=bfloat16 \
  weight_dtype=bfloat16 \
  attention=flash \
  megablox=true \
  sparse_matmul=true \
  allow_split_physical_axes=true \
  enable_dp_attention=true \
  ici_fsdp_parallelism=32 \
  ici_tensor_parallelism=2 \
  ici_expert_parallelism=1 \
  rollout_data_parallelism=1 \
  rollout_tensor_parallelism=2 \
  rollout_expert_parallelism=32 \
  enable_expert_parallel=true \
  async_scheduling=false \
  hbm_utilization_vllm=0.50 \
  use_weight_converter=true \
  vllm_hf_overrides='{"architectures":["MaxTextForCausalLM"]}' \
  vllm_additional_config='{"use_weight_converter":true,"maxtext_config":{"model_name":"gemma4-26b","model_call_mode":"inference","enable_dp_attention":true,"allow_split_physical_axes":true,"log_config":false,"weight_dtype":"bfloat16","prefuse_moe_weights":true}}' \
  prompt='The answer to 2 + 2 is' \
  use_chat_template=false
