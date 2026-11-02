#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$ROOT/verl-reference"
# Install/run with this revision's locked GPU dependency set.
export WANDB_ENTITY=yec01764
export WANDB_RUN_ID=qwen3vl-2b-geo3k-verl-parity-20260919-verl-seed0
uv run --frozen --all-packages --extra vllm --extra fsdp python "$ROOT/prepare_verl_data.py"
exec uv run --frozen --all-packages --extra vllm --extra fsdp python -m verl.trainer.main_ppo \
 ray_kwargs.ray_init.runtime_env.py_executable="uv run --frozen --all-packages --extra vllm --extra fsdp" \
 model_engine=dp actor_rollout_ref.actor.strategy=fsdp2 \
 algorithm.adv_estimator=grpo algorithm.norm_adv_by_std_in_grpo=True algorithm.use_kl_in_reward=False \
 data.train_files="$ROOT/verl-data/train.parquet" data.val_files="$ROOT/verl-data/test.parquet" \
 data.train_batch_size=512 data.shuffle=False data.validation_shuffle=False data.max_prompt_length=1024 data.max_response_length=2048 \
 data.filter_overlong_prompts=False data.truncation=error data.image_key=images \
 +data.mm_processor_kwargs.max_pixels=262144 \
 actor_rollout_ref.model.path="$ROOT/model" actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True \
 actor_rollout_ref.actor.ppo_mini_batch_size=128 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
 actor_rollout_ref.actor.ppo_epochs=1 actor_rollout_ref.actor.shuffle=False \
 actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.weight_decay=0.01 actor_rollout_ref.actor.optim.clip_grad=1.0 \
 actor_rollout_ref.actor.optim.lr_warmup_steps=0 actor_rollout_ref.actor.optim.lr_scheduler_type=constant \
 actor_rollout_ref.actor.clip_ratio=0.2 actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high=0.2 actor_rollout_ref.actor.clip_ratio_c=3.0 \
 actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.01 actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.entropy_coeff=0 \
 actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.n=5 \
 actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.top_k=-1 \
 actor_rollout_ref.rollout.prompt_length=1024 actor_rollout_ref.rollout.response_length=2048 \
 actor_rollout_ref.rollout.val_kwargs.temperature=0.0 actor_rollout_ref.rollout.val_kwargs.do_sample=False actor_rollout_ref.rollout.val_kwargs.n=1 \
 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
 reward.custom_reward_function.path="$ROOT/verl_reward.py" reward.custom_reward_function.name=compute_score \
 trainer.balance_batch=False trainer.total_epochs=1 trainer.total_training_steps=20 trainer.test_freq=5 trainer.val_before_train=True trainer.save_freq=5 \
 trainer.project_name=qwen3vl-verl-parity trainer.experiment_name=qwen3vl-2b-geo3k-verl-seed0-20batches \
 trainer.logger='["console","wandb"]' trainer.n_gpus_per_node="${NGPUS_PER_NODE:-8}" trainer.nnodes=1 \
 trainer.validation_data_dir="$ROOT/verl-validation" trainer.default_local_dir="$ROOT/verl-checkpoints" "$@"
