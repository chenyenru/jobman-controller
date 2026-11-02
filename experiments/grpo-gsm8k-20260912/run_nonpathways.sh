#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

readonly root=/home/rebecca/grpo-gsm8k-20260912
readonly source_dir=$PWD
readonly config_name=${1:?config filename}
readonly smoke_run=${2:?smoke run name}
readonly smoke_output=${3:?smoke output URI}
readonly expected_zone=${4:?expected TPU zone}
readonly expected_workers=${5:?expected worker count}
readonly expected_local_devices=${6:?expected local TPU device count}
readonly production_run_name=${7:-}
readonly production_output=${8:-}

test "${TPU_ZONE:?}" = "$expected_zone" || test "$expected_zone" = auto
test "${TPU_WORKER_COUNT:?}" = "$expected_workers" || test "$expected_workers" = auto
case "${TPU_ZONE%-?}" in
  europe-west4)
    if [[ "${GEMMA_V6E8_SMOKE:-0}" == 1 ]]; then
      case "${TPU_NAME:?}" in
        rebecca-europe-west4-a-v6e8-machine-2-r-r04bc0fce69f065d52562|rebecca-europe-west4-a-v6e8-machine-2-r-r68e8d69e0f0ffb029857|rebecca-europe-west4-a-v6e8-machine-2-r-rd32c2b5efacb25e57e94|rebecca-jobman-europe-west4-v6e8-extra--r455fab86e8e0bf6782ab) ;;
        *) exit 64 ;;
      esac
      test "$expected_workers" = 1
      test "${TPU_ACCELERATOR:-}" = v6e-8
      test "${GEMMA_GRPO_HOST_OPTIMIZER:-0}" = 1
      test "${GRPO_SMOKE_ONLY:-0}" = 1
    else
      test "${TPU_NAME:?}" = rebecca-jobman-europe-west4-v6e16-20260914-1
      test "$expected_workers" = 4
      test "${GRPO_PREPARE_ONLY:-0}" = 1
    fi
    ;;
  us-east5) ;;
  us-central1)
    case "${TPU_NAME:?}" in
      rebecca-jobman-us-central1-b-v6e32-two-20260914-2) ;;
      rebecca-jobman-us-central1-b-v6e32-two--r650b513a6feed7e371b8)
        test "${GRPO_PREPARE_ONLY:-0}" = 1
        ;;
      rebecca-jobman-us-central1-b-v6e32-two-20260914-1)
        # Replacement placement is preparation-only through this legacy path.
        test "${GRPO_PREPARE_ONLY:-0}" = 1
        ;;
      *)
        test "${GEMMA_V6E32_SMOKE:-0}" = 1
        test "${GRPO_SMOKE_ONLY:-0}" = 1
        test "${TPU_ZONE%-?}" = us-central1
        ;;
    esac
    test "$config_name" = rl_gsm8k_gemma4_26b_a4b_base_start.yml
    ;;
  *) exit 64 ;;
esac
test -n "${JOBMAN_QUEUE_NAME:?}"
test "${BUCKET_MOUNT:?}" = /home/rebecca/bucket

devices=(/dev/vfio/[0-9]*)
test "${#devices[@]}" = "$expected_local_devices" || test "$expected_local_devices" = auto
readonly local_device_count=${#devices[@]}
readonly total_device_count=$((TPU_WORKER_COUNT * local_device_count))
case "$config_name:$total_device_count" in
  rl_gsm8k_gemma4_26b_a4b_*:8) export GEMMA_GRPO_MEMORY_FIXES=1 ;;
  *) unset GEMMA_GRPO_MEMORY_FIXES ;;
esac
if [[ "${GEMMA_V5P32_SMOKE:-0}" == 1 ]]; then
  test "${TPU_ACCELERATOR:-}" = v5p-32
  test "$total_device_count" = 16
  test "${GRPO_SMOKE_ONLY:-0}" = 1
  test "$config_name" = rl_gsm8k_gemma4_26b_a4b_base_start.yml
  export GEMMA_GRPO_MEMORY_FIXES=1
fi
if [[ "${GEMMA_V6E32_SMOKE:-0}" == 1 ]]; then
  test "${TPU_ACCELERATOR:-}" = v6e-32
  test "$TPU_WORKER_COUNT" = 8
  test "$total_device_count" = 32
  test "${GRPO_SMOKE_ONLY:-0}" = 1
  test "$config_name" = rl_gsm8k_gemma4_26b_a4b_base_start.yml
  test "${GEMMA_GRPO_HOST_OPTIMIZER:-0}" = 0
  export GEMMA_GRPO_MEMORY_FIXES=1
fi
if [[ "${GEMMA_GRPO_HOST_OPTIMIZER:-0}" == 1 ]]; then
  test "${TPU_ACCELERATOR:-}" = v6e-8
  test "$TPU_WORKER_COUNT" = 1
  test "$total_device_count" = 8
  test "$config_name" = rl_gsm8k_gemma4_26b_a4b_base_start.yml
  test "${GRPO_SMOKE_ONLY:-0}" = 1
  test -s "$root/host_offload.py"
  export GEMMA_V6E8_SMOKE=1
fi
case "$total_device_count" in 8|16|32|64) ;; *) echo "unsupported JAX device count: $total_device_count" >&2; exit 64;; esac
if sudo -n fuser "${devices[@]}" >/dev/null 2>&1; then
  echo "TPU devices are already owned on $HOSTNAME" >&2
  exit 75
else
  test "$?" = 1
fi

# The controller holds the exclusive coordination lock while it performs a
# fresh Jobman all-worker idle probe immediately before this exact attempt.
# Recheck each worker locally after a short race window; gcsfuse is not a
# reliable distributed synchronization primitive across TPU VMs.
sleep 2
if sudo -n fuser "${devices[@]}" >/dev/null 2>&1; then
  echo "TPU devices became owned on $HOSTNAME" >&2
  exit 75
else
  test "$?" = 1
fi

readonly work=/home/rebecca/grpo-gsm8k-runtime
mkdir -p "$work"
if ! test -x "$work/venv/bin/python"; then
  test -x /home/rebecca/.local/bin/uv || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/home/rebecca/.local/bin sh
  /home/rebecca/.local/bin/uv venv --python 3.12 "$work/venv"
fi
# A created venv can survive an interrupted dependency install.
if ! test -f "$work/base-dependencies-installed"; then
  UV_TORCH_BACKEND=cpu /home/rebecca/.local/bin/uv pip install --python "$work/venv/bin/python" -e '.[tpu-post-train]' --resolution=lowest
  touch "$work/base-dependencies-installed"
fi
if ! "$work/venv/bin/python" -c 'import tpu_inference, tunix, vllm' >/dev/null 2>&1; then
  VLLM_TARGET_DEVICE=tpu UV_TORCH_BACKEND=cpu /home/rebecca/.local/bin/uv pip install \
    --python "$work/venv/bin/python" \
    -r "$source_dir/src/dependencies/extra_deps/post_train_github_deps.txt" \
    --no-deps --no-build-isolation
  VLLM_TARGET_DEVICE=tpu UV_TORCH_BACKEND=cpu /home/rebecca/.local/bin/uv pip install \
    --python "$work/venv/bin/python" \
    "$source_dir/src/maxtext/integration/vllm" --no-deps
fi
if ! "$work/venv/bin/python" -c 'import wandb' >/dev/null 2>&1; then
  UV_TORCH_BACKEND=cpu /home/rebecca/.local/bin/uv pip install \
    --python "$work/venv/bin/python" 'wandb==0.28.0'
fi
if ! grep -q 'Global-mesh HBM telemetry' \
    "$work/venv/lib/python3.12/site-packages/tpu_inference/utils.py"; then
  VLLM_TARGET_DEVICE=tpu UV_TORCH_BACKEND=cpu /home/rebecca/.local/bin/uv pip install \
    --python "$work/venv/bin/python" "$root/tpu_inference-0.0.0.post2.tar.gz" \
    --no-deps --reinstall
fi
"$work/venv/bin/python" -c 'import tpu_inference, tunix, vllm'
"$work/venv/bin/python" "$root/runtime_patch.py" \
  --source-root "$source_dir" --venv "$work/venv"
"$work/venv/bin/python" -c 'import wandb; from tunix.sft import metrics_logger; assert metrics_logger.WandbBackend'
grep -Eq '^machine[[:space:]]+api\.wandb\.ai([[:space:]]|$)' "$HOME/.netrc"
if [[ "${GRPO_PREPARE_ONLY:-0}" == 1 ]]; then
  echo GRPO_RUNTIME_PREPARED
  exit 0
fi

# These existing queues already stage the matching tokenizer and credential.
# Materialize the small, immutable GRPO config payload from this task script so
# the old queue definitions do not need to be mutated or restarted.
readonly config_dir=src/maxtext/configs/post_train
readonly template_dir=src/maxtext/examples/chat_templates
mkdir -p "$config_dir" "$template_dir"
cat > "$template_dir/gsm8k_rl_messages.json" <<'JSON'
{
  "SYSTEM_PROMPT": "You are given a math problem. Solve it carefully. Put your reasoning between {reasoning_start_token} and {reasoning_end_token}. Then put only the final numerical answer between {solution_start_token} and {solution_end_token}.",
  "TEMPLATE": "{system_prompt}\n\n{question}"
}
JSON
cat > "$template_dir/gemma4_26b_gsm8k_sft_chat_template.json" <<'JSON'
{
  "chat_template": "{{- bos_token -}}\n{%- for message in messages -%}\n{%- if message['role'] == 'user' -%}\n{{- '<|turn>user\\n' + message['content'] + '<turn|>\\n' -}}\n{%- elif message['role'] == 'assistant' -%}\n{{- '<|turn>model\\n' + message['content'] + '<turn|>\\n' -}}\n{%- else -%}\n{{- raise_exception('GSM8K accepts only user and assistant turns') -}}\n{%- endif -%}\n{%- endfor -%}\n{%- if add_generation_prompt -%}\n{{- '<|turn>model\\n' -}}\n{%- endif -%}"
}
JSON

case "$config_name" in
  rl_gsm8k_gemma4_26b_a4b_base_start.yml|rl_gsm8k_gemma4_26b_a4b_sft_start.yml|rl_gsm8k_gemma4_26b_a4b_sft_start_v5p16.yml)
    readonly hf_token_file=""
    cat > "$config_dir/rl_gsm8k_gemma4_26b_a4b_common.yml" <<'YAML'
base_config: "rl.yml"
model_name: "gemma4-26b"
tokenizer_type: "huggingface"
tokenizer_path: "/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets"
use_multimodal: false
scan_layers: false
chat_template_path: "maxtext/examples/chat_templates/gemma4_26b_gsm8k_sft_chat_template.json"
data_template_path: "maxtext/examples/chat_templates/gsm8k_rl_messages.json"
dataset_type: "hf"
dataset_name: "openai/gsm8k"
eval_dataset_name: "openai/gsm8k"
hf_subset: "main"
train_split: "train"
eval_split: "test"
data_shuffle_seed: 42
batch_size: 32
num_batches: 233
train_micro_batch_size: 4
rollout_micro_batch_size: 16
num_test_batches: 8
eval_batch_size: 32
eval_interval: 50
rl:
  loss_algo: "grpo"
  loss_agg_mode: "sequence-mean-token-mean"
  num_generations: 8
  num_iterations: 1
  grpo_beta: 0.05
  grpo_epsilon: 0.2
  use_agentic_rollout: false
  reshard_chunk_size: 420
reasoning_start_token: "<reasoning>"
reasoning_end_token: "</reasoning>"
reasoning_start_token_in_prompt: false
solution_start_token: "<answer>"
solution_end_token: "</answer>"
reward_exact_answer: 1.0
reward_white_space_format_match: 1.0
reward_exact_format_match: 0.1
reward_partial_format_match: 0.0
penalty_incorrect_format: 0.0
penalty_incorrect_answer: 0.0
learning_rate: 5.0e-7
adam_b1: 0.9
adam_b2: 0.99
adam_weight_decay: 0.0
gradient_clipping_threshold: 1.0
lr_schedule_type: "cosine"
learning_rate_final_fraction: 0.1
warmup_steps_fraction: 0.03
max_prefill_predict_length: 256
max_target_length: 1024
kv_cache_buffer: 256
decode_sampling_temperature: 0.9
decode_sampling_top_k: 50
decode_sampling_nucleus_p: 0.95
eval_sampling_strategy: "greedy"
num_eval_passes: 1
eval_mode: "pass_at_1"
chips_per_vm: 4
trainer_devices_fraction: 1.0
sampler_devices_fraction: 1.0
use_pathways: false
skip_jax_distributed_system: false
enable_single_controller: false
enable_multi_tier_checkpointing: false
enable_emergency_checkpoint: false
inference_benchmark_test: false
compile_topology: ""
compile_topology_num_slices: -1
hardware: "tpu"
jax_distributed_initialization_timeout: 300
ici_fsdp_parallelism: 4
ici_tensor_parallelism: 2
ici_expert_parallelism: 1
rollout_data_parallelism: 16
rollout_tensor_parallelism: 2
rollout_expert_parallelism: 1
attention: "flash"
remat_policy: "full"
decoder_layer_input: "offload"
weight_dtype: "bfloat16"
dtype: "bfloat16"
mu_dtype: "bfloat16"
grad_dtype: "bfloat16"
megablox: true
sparse_matmul: true
use_custom_sort_vjp: true
use_iota_embed: true
allow_split_physical_axes: true
enable_dp_attention: true
async_scheduling: true
hbm_utilization_vllm: 0.50
max_num_seqs: 16
max_num_batched_tokens: 2048
vllm_hf_overrides:
  architectures: ["MaxTextForCausalLM"]
# Gemma's rollout target pre-fuses MoE gate/up weights. The explicit direct
# converter performs the required per-TP-shard interleave; the legacy Tunix
# transfer_state_directly path is not a safe structural no-op for this target.
use_weight_converter: true
vllm_additional_config:
  maxtext_config:
    model_name: "gemma4-26b"
    model_call_mode: "inference"
    enable_dp_attention: true
    allow_split_physical_axes: true
    log_config: false
    weight_dtype: "bfloat16"
    prefuse_moe_weights: true
# This pinned MaxText config path does not apply the documented None-to-global
# inheritance for local sliding attention before constructing AttentionOp.
local_sa_block_q: 512
local_sa_block_kv: 512
local_sa_block_kv_compute: 512
local_sa_block_q_dkv: 512
local_sa_block_kv_dkv: 512
local_sa_block_kv_dkv_compute: 512
local_sa_block_q_dq: 512
local_sa_block_kv_dq: 512
local_sa_use_fused_bwd_kernel: false
local_sa_q_layout: "HEAD_DIM_MINOR"
local_sa_k_layout: "HEAD_DIM_MINOR"
local_sa_v_layout: "HEAD_DIM_MINOR"
local_use_splash_scheduler: false
local_sa_fuse_reciprocal: true
local_sa_use_base2_exp: true
enable_dropout: false
dropout_rate: 0.0
enable_tunix_perf_metrics: true
log_period: 1
enable_wandb: true
wandb_project_name: "gsm8k-grpo-maxtext-tunix"
enable_checkpointing: true
async_checkpointing: false
checkpoint_period: 25
max_num_checkpoints_to_keep: 10
checkpoint_storage_use_ocdbt: false
checkpoint_storage_use_zarr3: false
YAML
    ;;
  rl_gsm8k_qwen3_5_35b_a3b_base_start.yml|rl_gsm8k_qwen3_5_35b_a3b_sft_start.yml)
    readonly hf_token_file="$root/.hf-token"
    cat > "$config_dir/rl_gsm8k_qwen3_5_35b_a3b_common.yml" <<'YAML'
base_config: "rl.yml"
model_name: "qwen3.5-35b-a3b"
tokenizer_type: "huggingface"
tokenizer_path: "/home/rebecca/grpo-gsm8k-20260912/assets/qwen35"
use_multimodal: false
scan_layers: true
data_template_path: "maxtext/examples/chat_templates/gsm8k_rl_messages.json"
dataset_type: "hf"
dataset_name: "openai/gsm8k"
eval_dataset_name: "openai/gsm8k"
hf_subset: "main"
train_split: "train"
eval_split: "test"
data_shuffle_seed: 42
batch_size: 32
num_batches: 233
train_micro_batch_size: 8
rollout_micro_batch_size: 32
num_test_batches: 8
eval_batch_size: 32
eval_interval: 50
rl:
  loss_algo: "grpo"
  loss_agg_mode: "sequence-mean-token-mean"
  num_generations: 8
  num_iterations: 1
  grpo_beta: 0.05
  grpo_epsilon: 0.2
  use_agentic_rollout: false
  reshard_chunk_size: 420
reasoning_start_token: "<think>"
reasoning_end_token: "</think>"
reasoning_start_token_in_prompt: true
solution_start_token: "<answer>"
solution_end_token: "</answer>"
reward_exact_answer: 1.0
reward_white_space_format_match: 1.0
reward_exact_format_match: 0.1
reward_partial_format_match: 0.0
penalty_incorrect_format: 0.0
penalty_incorrect_answer: 0.0
learning_rate: 5.0e-7
adam_b1: 0.9
adam_b2: 0.99
adam_weight_decay: 0.0
gradient_clipping_threshold: 1.0
lr_schedule_type: "cosine"
learning_rate_final_fraction: 0.1
warmup_steps_fraction: 0.03
max_prefill_predict_length: 256
max_target_length: 1024
kv_cache_buffer: 256
decode_sampling_temperature: 0.9
decode_sampling_top_k: 50
decode_sampling_nucleus_p: 0.95
eval_sampling_strategy: "greedy"
num_eval_passes: 1
eval_mode: "pass_at_1"
chips_per_vm: 4
trainer_devices_fraction: 1.0
sampler_devices_fraction: 1.0
use_pathways: false
skip_jax_distributed_system: false
enable_single_controller: false
enable_multi_tier_checkpointing: false
enable_emergency_checkpoint: false
inference_benchmark_test: false
compile_topology: ""
compile_topology_num_slices: -1
hardware: "tpu"
jax_distributed_initialization_timeout: 300
# EP>1 forces the sparse MoE shard_map to shard tiny GRPO microbatches over
# the expert axis. Use EP=1 so MaxText can replicate incompatible batch axes;
# retain the same 64-device footprint through FSDP x tensor parallelism. Qwen
# has two KV heads, so tensor parallelism must not exceed 2.
ici_fsdp_parallelism: 32
ici_tensor_parallelism: 2
ici_expert_parallelism: 1
rollout_data_parallelism: 32
rollout_tensor_parallelism: 2
rollout_expert_parallelism: 1
attention: "flash"
remat_policy: "full"
decoder_layer_input: "offload"
weight_dtype: "bfloat16"
dtype: "bfloat16"
mu_dtype: "bfloat16"
grad_dtype: "bfloat16"
megablox: true
sparse_matmul: true
allow_split_physical_axes: true
enable_dp_attention: true
async_scheduling: true
hbm_utilization_vllm: 0.72
max_num_seqs: 256
max_num_batched_tokens: 4096
vllm_hf_overrides:
  architectures: ["MaxTextForCausalLM"]
vllm_additional_config:
  maxtext_config:
    model_name: "qwen3.5-35b-a3b"
    model_call_mode: "inference"
    enable_dp_attention: false
    allow_split_physical_axes: true
    log_config: false
    weight_dtype: "bfloat16"
    prefuse_moe_weights: true
enable_dropout: false
dropout_rate: 0.0
enable_tunix_perf_metrics: true
log_period: 1
enable_wandb: true
wandb_project_name: "gsm8k-grpo-maxtext-tunix"
enable_checkpointing: true
async_checkpointing: false
checkpoint_period: 25
max_num_checkpoints_to_keep: 10
checkpoint_storage_use_ocdbt: false
checkpoint_storage_use_zarr3: false
YAML
    ;;
esac

case "$config_name" in
  rl_gsm8k_gemma4_26b_a4b_base_start.yml)
    cat > "$config_dir/$config_name" <<'YAML'
base_config: "rl_gsm8k_gemma4_26b_a4b_common.yml"
load_parameters_path: "gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/items"
base_output_directory: "gs://rebecca_east5/afterpretraining/grpo-gsm8k/gemma4-26b-a4b/base-start-selected-v6e32-r1"
run_name: "gemma4-26b-a4b-base-start-gsm8k-grpo-seed42-selected-v6e32-r1"
wandb_run_name: "gemma4-26b-a4b-base-start-gsm8k-grpo-seed42-selected-v6e32-r1"
YAML
    ;;
  rl_gsm8k_gemma4_26b_a4b_sft_start.yml)
    cat > "$config_dir/$config_name" <<'YAML'
base_config: "rl_gsm8k_gemma4_26b_a4b_common.yml"
load_parameters_path: "gs://rebecca_east5/afterpretraining/gemma4-26b-a4b-gsm8k-sft-step233-hfbridge-186f7e33/0/items"
base_output_directory: "gs://rebecca_east5/afterpretraining/grpo-gsm8k/gemma4-26b-a4b/sft-start-selected-v6e32-r1"
run_name: "gemma4-26b-a4b-sft-start-gsm8k-grpo-seed42-selected-v6e32-r1"
wandb_run_name: "gemma4-26b-a4b-sft-start-gsm8k-grpo-seed42-selected-v6e32-r1"
YAML
    ;;
  rl_gsm8k_gemma4_26b_a4b_sft_start_v5p16.yml)
    cat > "$config_dir/$config_name" <<'YAML'
base_config: "rl_gsm8k_gemma4_26b_a4b_common.yml"
load_parameters_path: "gs://rebecca_east5/afterpretraining/gemma4-26b-a4b-gsm8k-sft-step233-hfbridge-186f7e33/0/items"
base_output_directory: "gs://rebecca_east5/afterpretraining/grpo-gsm8k/gemma4-26b-a4b/sft-start-v5p16-r1"
run_name: "gemma4-26b-a4b-sft-start-gsm8k-grpo-seed42-v5p16-r1"
wandb_run_name: "gemma4-26b-a4b-sft-start-gsm8k-grpo-seed42-v5p16-r1"
YAML
    ;;
  rl_gsm8k_qwen3_5_35b_a3b_base_start.yml)
    cat > "$config_dir/$config_name" <<'YAML'
base_config: "rl_gsm8k_qwen3_5_35b_a3b_common.yml"
load_parameters_path: "gs://rebecca_east5/afterpretraining/qwen35-gsm8k-20260911/qwen35-35b-a3b-base-gsm8k-sft-20260912-v5p16/conversion-attempt-2/0/items"
base_output_directory: "gs://rebecca_east5/afterpretraining/grpo-gsm8k/qwen3.5-35b-a3b/base-start-selected-v5p128-r1"
run_name: "qwen3.5-35b-a3b-base-start-gsm8k-grpo-seed42-selected-v5p128-r1"
wandb_run_name: "qwen3.5-35b-a3b-base-start-gsm8k-grpo-seed42-selected-v5p128-r1"
YAML
    ;;
  rl_gsm8k_qwen3_5_35b_a3b_sft_start.yml)
    cat > "$config_dir/$config_name" <<'YAML'
base_config: "rl_gsm8k_qwen3_5_35b_a3b_common.yml"
load_parameters_path: "gs://rebecca_east5/afterpretraining/qwen35-gsm8k-20260911/qwen35-35b-a3b-base-gsm8k-sft-20260912-v5p16/training/qwen3.5-35b-a3b-base-gsm8k-sft-seed42-20260911/checkpoints/934/model_params"
base_output_directory: "gs://rebecca_east5/afterpretraining/grpo-gsm8k/qwen3.5-35b-a3b/sft-start-selected-v5p128-r1"
run_name: "qwen3.5-35b-a3b-sft-start-gsm8k-grpo-seed42-selected-v5p128-r1"
wandb_run_name: "qwen3.5-35b-a3b-sft-start-gsm8k-grpo-seed42-selected-v5p128-r1"
YAML
    ;;
  *) echo "unexpected config: $config_name" >&2; exit 64 ;;
esac

readonly config="$config_dir/$config_name"
if [[ "${TPU_ZONE%-?}" == us-central1 ]]; then
  # All checkpoint reads and output writes stay within the selected region.
  "$work/venv/bin/python" -c 'import pathlib,sys,yaml; p=pathlib.Path(sys.argv[1]); c=yaml.safe_load(p.read_text()); c.update(load_parameters_path="gs://rebecca_central1/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-central-v1/0/items",base_output_directory=sys.argv[2],run_name=sys.argv[3],wandb_run_name=sys.argv[3]); p.write_text(yaml.safe_dump(c,sort_keys=False))' "$config" "$smoke_output" "$smoke_run"
fi
if [[ "${TPU_ZONE%-?}" == europe-west4 && "${GEMMA_V6E8_SMOKE:-0}" == 1 ]]; then
  "$work/venv/bin/python" -c 'import pathlib,sys,yaml; p=pathlib.Path(sys.argv[1]); c=yaml.safe_load(p.read_text()); c.update(load_parameters_path="gs://rebecca_europe_west4/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-west4-v1/0/items",base_output_directory=sys.argv[2],run_name=sys.argv[3],wandb_run_name=sys.argv[3]); p.write_text(yaml.safe_dump(c,sort_keys=False))' "$config" "$smoke_output" "$smoke_run"
fi
test -s "$config"
test -s "$config_dir/rl.yml"
if test -n "$hf_token_file"; then
  test -s "$hf_token_file"
fi

# The candidate pool includes v5p-16/32/64/128 and v6e-32/64. Keep trainer
# EP=1 and scale FSDP. Qwen rollout uses one shared DP scheduler and spends the
# remaining device budget on expert parallelism. Replicated rollout DP causes
# independently sampled scheduler states on ordinary multihost JAX, which can
# enqueue different jit_run_model programs on different controllers.
topology_args=()
case "$config_name:$total_device_count" in
  rl_gsm8k_qwen3_5_35b_a3b_*:16)
    topology_args+=(ici_fsdp_parallelism=8 ici_tensor_parallelism=2 ici_expert_parallelism=1 rollout_data_parallelism=1 rollout_tensor_parallelism=2 rollout_expert_parallelism=8 enable_expert_parallel=true enable_dp_attention=true max_num_seqs=8) ;;
  rl_gsm8k_qwen3_5_35b_a3b_*:32)
    topology_args+=(ici_fsdp_parallelism=16 ici_tensor_parallelism=2 ici_expert_parallelism=1 rollout_data_parallelism=1 rollout_tensor_parallelism=2 rollout_expert_parallelism=16 enable_expert_parallel=true enable_dp_attention=true max_num_seqs=8) ;;
  rl_gsm8k_qwen3_5_35b_a3b_*:64)
    topology_args+=(ici_fsdp_parallelism=32 ici_tensor_parallelism=2 ici_expert_parallelism=1 rollout_data_parallelism=1 rollout_tensor_parallelism=2 rollout_expert_parallelism=32 enable_expert_parallel=true enable_dp_attention=true max_num_seqs=8) ;;
  rl_gsm8k_gemma4_26b_a4b_*:16)
    topology_args+=(ici_fsdp_parallelism=8 ici_tensor_parallelism=2 ici_expert_parallelism=1 rollout_data_parallelism=8 rollout_tensor_parallelism=2) ;;
  rl_gsm8k_gemma4_26b_a4b_*:8)
    # Single-host v6e-8 isolation: keep one deterministic rollout scheduler
    # and use the remaining inference mesh for expert parallelism. Limiting
    # active sequences to four bounds scheduler concurrency, not the KV pool.
    topology_args+=(ici_fsdp_parallelism=4 ici_tensor_parallelism=2 ici_expert_parallelism=1 rollout_data_parallelism=1 rollout_tensor_parallelism=2 rollout_expert_parallelism=4 enable_expert_parallel=true enable_dp_attention=true max_num_seqs=4 max_prefill_predict_length=256 max_target_length=1280 hbm_utilization_vllm=0.75)
    # Diagnostic: 64 blocks x the verified 128-token cache page = 8192 tokens.
    # Keep the cache fixed when model offloading increases available HBM.
    topology_args+=(rl_offload_to_cpu=true vllm_num_gpu_blocks_override=64)
    if [[ "${GEMMA_V6E8_SMOKE:-0}" == 1 ]]; then
      topology_args+=(use_weight_converter=false)
    fi
    export GEMMA_GRPO_MEMORY_FIXES=1
    # Both attention types need tiles that divide the 1280-token sequence.
    topology_args+=(
      sa_block_q=256 sa_block_kv=256 sa_block_kv_compute=256
      sa_block_q_dkv=256 sa_block_kv_dkv=256 sa_block_kv_dkv_compute=256
      sa_block_q_dq=256 sa_block_kv_dq=256
      local_sa_block_q=256 local_sa_block_kv=256 local_sa_block_kv_compute=256
      local_sa_block_q_dkv=256 local_sa_block_kv_dkv=256 local_sa_block_kv_dkv_compute=256
      local_sa_block_q_dq=256 local_sa_block_kv_dq=256
    ) ;;
  # Ordinary multi-controller JAX requires one deterministic rollout
  # scheduler. Gemma has 128 experts, so spend the remaining inference mesh
  # on EP instead of independently sampled DP schedulers.
  rl_gsm8k_gemma4_26b_a4b_*:32)
    topology_args+=(ici_fsdp_parallelism=16 ici_tensor_parallelism=2 ici_expert_parallelism=1 rollout_data_parallelism=1 rollout_tensor_parallelism=2 rollout_expert_parallelism=16 enable_expert_parallel=true enable_dp_attention=true max_num_seqs=8) ;;
  rl_gsm8k_gemma4_26b_a4b_*:64)
    topology_args+=(ici_fsdp_parallelism=32 ici_tensor_parallelism=2 ici_expert_parallelism=1 rollout_data_parallelism=1 rollout_tensor_parallelism=2 rollout_expert_parallelism=32 enable_expert_parallel=true enable_dp_attention=true max_num_seqs=8) ;;
  *) echo "no topology mapping for $config_name on $total_device_count devices" >&2; exit 64 ;;
esac

# Gemma 4 26B needs a smaller actor microbatch on v5p-16. The r10 driver
# report showed 19.53 GiB free while the microbatch-4 train program requested
# a 50.55 GiB reservation. Preserve global batch 32 with more accumulation.
train_micro_batch_size=4
case "$config_name:$total_device_count" in
  rl_gsm8k_gemma4_26b_a4b_*:8) train_micro_batch_size=1 ;;
  rl_gsm8k_gemma4_26b_a4b_*:32) train_micro_batch_size=1 ;;
esac
if [[ "${GEMMA_V5P32_SMOKE:-0}" == 1 ]]; then
  # v5p-32 exposes 16 JAX devices: eight expanded sequences divide FSDP8.
  train_micro_batch_size=1
  topology_args=(
    ici_fsdp_parallelism=8 ici_tensor_parallelism=2 ici_expert_parallelism=1
    rollout_data_parallelism=1 rollout_tensor_parallelism=2 rollout_expert_parallelism=8
    enable_expert_parallel=true enable_dp_attention=true max_num_seqs=4
    max_prefill_predict_length=256 max_target_length=1280 hbm_utilization_vllm=0.75
    rl_offload_to_cpu=true vllm_num_gpu_blocks_override=64
    sa_block_q=256 sa_block_kv=256 sa_block_kv_compute=256
    sa_block_q_dkv=256 sa_block_kv_dkv=256 sa_block_kv_dkv_compute=256
    sa_block_q_dq=256 sa_block_kv_dq=256
    local_sa_block_q=256 local_sa_block_kv=256 local_sa_block_kv_compute=256
    local_sa_block_q_dkv=256 local_sa_block_kv_dkv=256 local_sa_block_kv_dkv_compute=256
    local_sa_block_q_dq=256 local_sa_block_kv_dq=256
  )
fi
if [[ "${GEMMA_V6E32_SMOKE:-0}" == 1 ]]; then
  # v6e-32: two prompts x eight generations divide FSDP16.
  train_micro_batch_size=2
  topology_args=(
    ici_fsdp_parallelism=16 ici_tensor_parallelism=2 ici_expert_parallelism=1
    rollout_data_parallelism=1 rollout_tensor_parallelism=2 rollout_expert_parallelism=16
    enable_expert_parallel=true enable_dp_attention=true max_num_seqs=4
    max_prefill_predict_length=256 max_target_length=1280 hbm_utilization_vllm=0.75
    use_weight_converter=false
    rl_offload_to_cpu=true vllm_num_gpu_blocks_override=64
    sa_block_q=256 sa_block_kv=256 sa_block_kv_compute=256
    sa_block_q_dkv=256 sa_block_kv_dkv=256 sa_block_kv_dkv_compute=256
    sa_block_q_dq=256 sa_block_kv_dq=256
    local_sa_block_q=256 local_sa_block_kv=256 local_sa_block_kv_compute=256
    local_sa_block_q_dkv=256 local_sa_block_kv_dkv=256 local_sa_block_kv_dkv_compute=256
    local_sa_block_q_dq=256 local_sa_block_kv_dq=256
  )
fi

if test -n "$hf_token_file"; then
  export HF_TOKEN
  HF_TOKEN=$(tr -d '\r\n' < "$hf_token_file")
else
  unset HF_TOKEN || true
fi
export TOKENIZERS_PARALLELISM=false
export JAX_PLATFORMS=tpu
if [[ "${GEMMA_GRPO_HOST_OPTIMIZER:-0}" == 1 ]]; then
  export JAX_PLATFORMS=tpu,cpu
fi
# Compilation caches are worker-local. A shared path across attempts lets one
# host take a cache-hit path while another compiles, which changes the order of
# global-mesh TPU dispatches. Isolate the cache by the immutable attempt ID;
# smoke and production in that same attempt can still reuse it.
if [[ "${GEMMA_STAGED_SMOKE:-0}" == 1 && "${GEMMA_V6E8_SMOKE:-0}" == 1 ]]; then
  test "${GEMMA_V6E8_SMOKE:-0}" = 1
  test "$TPU_WORKER_COUNT" = 1
  readonly attempt_cache="$work/jax-cache-gemma-v6e8-staged-v1"
else
  readonly attempt_cache="$work/jax-cache-$JOB_ID"
fi
mkdir -p "$attempt_cache"
export JAX_COMPILATION_CACHE_DIR="$attempt_cache"
export VLLM_XLA_CACHE_PATH="$attempt_cache"
export NUM_PRECOMPILE_WORKERS=1
# v5p's runtime rejects 65536 KiB: the driver-reported hard maximum is
# 67043328 bytes, i.e. 65472 KiB. Do not impose the v5p-specific cap on v6e.
if [[ "${TPU_ACCELERATOR:-}" == v5p-* ]]; then
  export LIBTPU_INIT_ARGS="--xla_tpu_scoped_vmem_limit_kib=65472"
else
  unset LIBTPU_INIT_ARGS || true
fi
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export NEW_MODEL_DESIGN=1
export MAXTEXT_VLLM_GLOBAL_MESH=1
export WANDB_SILENT=true
export WANDB_PROJECT=gsm8k-grpo-maxtext-tunix

# A non-Pathways global TPU mesh requires every JAX controller to enqueue the
# same executable in the same order. vLLM async scheduling lets otherwise
# identical controllers advance independently and the TPU runtime rejects the
# resulting launch group with mismatched launch IDs. Keep rollout scheduling
# synchronous for this multihost execution mode.
rollout_scheduling_args=(async_scheduling=false)

# Phase 1: a bounded one-step run on the exact model, checkpoint, topology,
# converter, prompt path, and reward stack. No checkpoint is emitted.
smoke_entry=(-m maxtext.trainers.post_train.rl.train_rl)
if [[ "${GEMMA_V6E32_SMOKE:-0}" == 1 ]]; then
  smoke_entry=("$root/gemma_v6e32_train_entry.py")
elif [[ "${GEMMA_V6E8_SMOKE:-0}" == 1 ]]; then
  smoke_entry=("$root/gemma_v6e8_train_entry.py")
fi
"$work/venv/bin/python" -u "${smoke_entry[@]}" "$config" \
  run_name="$smoke_run" \
  base_output_directory="$smoke_output" \
  num_batches=1 \
  batch_size=32 \
  train_micro_batch_size="$train_micro_batch_size" \
  rollout_micro_batch_size=16 \
  num_test_batches=0 \
  rl.num_generations=8 \
  learning_rate_schedule_steps=1 \
  checkpoint_period=100 \
  max_num_checkpoints_to_keep=1 \
  enable_tunix_perf_metrics=false \
  wandb_project_name="$WANDB_PROJECT" \
  wandb_run_name="$smoke_run" \
  log_period=1 \
  "${rollout_scheduling_args[@]}" \
  "${topology_args[@]}"

# Semantic checkpoint/converter probes use the exact GRPO path above, but must
# never fall through into a long production run until their samples have been
# inspected. The tracked wrapper still records the smoke exit and final step.
if [[ "${GRPO_SMOKE_ONLY:-0}" == 1 ]]; then
  echo "GRPO_SMOKE_ONLY_COMPLETE run_name=$smoke_run"
  exit 0
fi

# Phase 2: only reached when the colocated non-Pathways smoke exits cleanly on
# every JAX worker. The run config carries the distinct durable output path.
production_args=()
if test -n "$production_run_name"; then
  production_args+=(run_name="$production_run_name" wandb_run_name="$production_run_name")
fi
if test -n "$production_output"; then
  production_args+=(base_output_directory="$production_output")
fi
production_args+=(train_micro_batch_size="$train_micro_batch_size")
exec "$work/venv/bin/python" -u -m maxtext.trainers.post_train.rl.train_rl "$config" \
  "${production_args[@]}" "${rollout_scheduling_args[@]}" "${topology_args[@]}"
