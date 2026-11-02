"""Write plan.json and the run files of the PostTraining9.8k RLVR runs (controller; rerunnable, deterministic).

  python3 make_plans.py

Run A (start SFT update 309) is the template directory; run B (SFT update 103) and run C (RL-Zero from the base,
2026-10-22) get byte-identical code and their own plan, data and unit. Shared pieces (reward, processor, runtime guards,
grader, data) are copied from this directory.
"""
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
G = HERE.parent
SFT_CKPT = 'gs://rebecca_east5/gemma4-posttraining98k-sft/gemma4-26b-a4b-pt98k-sft-r1-regen309/checkpoints'
BASE_CKPT = 'gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0'   # the SFT's start (recipe base_checkpoint)
OUT = 'gs://rebecca_east5/gemma4-posttraining98k-rlvr'
WANDB_PROJECT = 'gemma4-posttraining98k-sft'   # same W&B project as the SFT and its eval
# Shared us-east5 pool (user 2026-10-22, "a tpu doesn't have to be strictly assigned to a task. i want maximize throughput on
# the task for one region"): every run may place on every pool slot type, in this preference order (pool.json, priority A > B > C).
POOL_ORDER = ['v5p-64', 'v6e-64', 'v6e-32', 'v5p-32']
# Per-run checkpoint cadence (user 2026-10-22, relayed by the coordinating session, choice "Per-run to meet 15 min
# (Recommended)": A every step (~12 min/step), B every 2 steps (~7 min/step), C every step (~48 min/step on the base
# model's long rollouts: as good as it gets). AGENTS.md targets <= 15 min of lost progress from the durable tier; the
# retention rule (latest 3 + every 50th + final + restore-verified + pinned) was live before this took effect.
CHECKPOINT_PERIOD = {'A': 1, 'B': 2, 'C': 1}
RUNS = {
    'A': dict(dir='pt98k-sft309-rlvr-beta0-20261020', sft_update=309, trainer_step=618, steps=309, accelerators=POOL_ORDER,
              experiment='gemma4-26b-a4b-pt98k-sft309-rlvr-beta0-20261020', job='gemma4-pt98k-sft309-rlvr-beta0-v5p64-r1',
              unit='gemma4-pt98k-sft309-rlvr.service', shard='pt98k-sft309-rlvr-beta0-v5p64', resource_id='east5-v5p64-extra-20260915:0'),
    'B': dict(dir='pt98k-sft103-rlvr-beta0-20261020', sft_update=103, trainer_step=206, steps=515, accelerators=POOL_ORDER,
              experiment='gemma4-26b-a4b-pt98k-sft103-rlvr-beta0-20261020', job='gemma4-pt98k-sft103-rlvr-beta0-v5p64-r1',
              unit='gemma4-pt98k-sft103-rlvr.service', shard='pt98k-sft103-rlvr-beta0-v5p64', resource_id='us-east5-b-v6e32-three-20261020:0'),
    # User 2026-10-22: the RL-Zero arm (0 + 618) of the equal-prompts design, from the base model the SFT started from.
    'C': dict(dir='pt98k-base-rlvr-beta0-20261022', sft_update=0, trainer_step=0, steps=618, accelerators=POOL_ORDER,
              experiment='gemma4-26b-a4b-pt98k-base-rlvr-beta0-20261022', job='gemma4-pt98k-base-rlvr-beta0-v6e32-r1',
              unit='gemma4-pt98k-base-rlvr.service', shard='pt98k-base-rlvr-beta0-v6e32', resource_id='us-east5-v6e32-five-20260914:4'),
}


def init_checkpoint(run):
  if run['sft_update'] == 0:
    return dict(kind='base', model_params=f'{BASE_CKPT}/items', commit_metadata=f'{BASE_CKPT}/_CHECKPOINT_METADATA', sft_update=0,
                sft_trainer_step=0, note=('Gemma 4 26B-A4B base (google/gemma-4-26B-A4B @24548b62), the MaxText checkpoint the PostTraining9.8k '
                                          'SFT started from and the GSM8K RL-Zero runs loaded (same path). Fresh RL optimizer.'))
  return dict(kind='sft', sft_experiment='gemma4-26b-a4b-posttraining98k-sft-20261020', sft_variant='regen309',
              sft_update=run['sft_update'], sft_trainer_step=run['trainer_step'],
              model_params=f"{SFT_CKPT}/{run['trainer_step']}/model_params", commit_metadata=f"{SFT_CKPT}/{run['trainer_step']}/_CHECKPOINT_METADATA",
              note=('Regenerated identical-training copy of the production run\'s deleted update-%d save (losses within ~1e-4); '
                    'MaxText/tunix SFT layout, item model_params with the same 879-leaf tree as the GSM8K SFT checkpoint the '
                    'GSM8K RLVR loaded via .../checkpoints/80/model_params. Params only: fresh RL optimizer (as GSM8K).') % run['sft_update'])
TEMPLATE = G / RUNS['A']['dir']
SHARED_CODE = ['gemma_bounded_init.py', 'gemma_direct_sync_guard.py', 'gemma_intermediate_cache.py', 'gemma_production_entry_20260919.py',
               'gemma_production_kernel_contract.py', 'gemma_production_safe_transfer.py', 'gemma_rollout_audit.py',
               'gemma_rollout_ownership.py', 'gemma_serial_residency.py', 'gemma_shard_input_fix.py', 'gemma_split_train_step.py',
               'memory_diagnostic.py', 'memory_kind_transfer.py', 'budget_metrics.py', 'gemma_grpo_budget.py', 'tracked_entry.py',
               'exec_plan.py', 'materialize.py', 'publish_checkpoint.py', 'source.tar.gz', 'conftest.py', 'recipe-files.json',
               'layouts.py', 'controller.py', 'test_preflight.py', 'test_runtime.py', 'test_controller_recovery.py',
               'compile_cache.py', 'test_compile_cache.py']   # 2026-10-22 cold-start cut
OPTIMIZER = dict(learning_rate=5e-7, adam_b1=0.9, adam_b2=0.99, adam_weight_decay=0.0, gradient_clipping_threshold=1.0,
                 warmup_steps_fraction=0.03, learning_rate_final_fraction=0.1, lr_schedule_type='cosine')
REWARD = dict(
    functions=['pt98k_correctness', 'pt98k_format'],
    description=('1.0 if the answer after the last </think> matches reference_answer or canonical_final_answer under the '
                 'SFT eval primary grader answers.py fe6cb885 (extract_final_answer + answers_equivalent, problem=question); '
                 '+0.1 for the eval format_ok (<think>...</think> then exactly one closed \\boxed{}): the GSM8K RLVR '
                 'correctness 1.0 + exact-format 0.1 design on the 9.8k target format'),
    answers_sha256='fe6cb885ce4857bd5c5b91dd404319bba1f33b9c8e7aa585f03143dd39555909',
    sft_target_check='9,888/9,888 SFT targets score 1.1 (9,885 against reference_answer alone): data/sft-target-reward-check.json')


def sha256(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def command(run, root, name):
  gs = f"{OUT}/{run['job']}"
  args = [
      f"run_name={run['job']}", f'base_output_directory={gs}', f"num_batches={run['steps']}", 'batch_size=32',
      'train_micro_batch_size=4', 'rollout_micro_batch_size=16', 'num_test_batches=0', 'num_epoch=1',
      'rl.num_generations=8', 'rl.num_iterations=1', 'rl.grpo_beta=0.0',
      f'hf_train_files={root}/data/train.parquet', f'dataset_processor_path={root}/pt98k_process_data.py',
      f'reward_functions_path={root}/pt98k_reward.py', 'reward_functions=' + ','.join(REWARD['functions']),
      f"learning_rate_schedule_steps={run['steps']}", f'checkpoint_period={CHECKPOINT_PERIOD[name]}', 'max_num_checkpoints_to_keep=100000',
      'enable_tunix_perf_metrics=false', f'wandb_project_name={WANDB_PROJECT}', f"wandb_run_name={run['job']}",
      'log_period=1', 'async_scheduling=false', 'ici_fsdp_parallelism=16', 'ici_tensor_parallelism=2',
      'ici_expert_parallelism=1', 'rollout_data_parallelism=1', 'rollout_tensor_parallelism=2',
      'rollout_expert_parallelism=16', 'enable_expert_parallel=true', 'enable_dp_attention=true', 'max_num_seqs=16',
      'max_prefill_predict_length=2048', 'max_target_length=8192', 'kv_cache_buffer=256', 'hbm_utilization_vllm=0.6',
      'rl_offload_to_cpu=true', 'vllm_num_gpu_blocks_override=36864', 'use_weight_converter=false',
      'enable_prefix_caching=false']
  for prefix in ('sa_', 'local_sa_'):
    for suffix in ('block_q', 'block_kv', 'block_kv_compute', 'block_q_dkv', 'block_kv_dkv', 'block_kv_dkv_compute',
                   'block_q_dq', 'block_kv_dq'):
      args.append(f'{prefix}{suffix}=256')
  args += ['save_checkpoint_on_completion=true', f"load_parameters_path={init_checkpoint(run)['model_params']}",
           'weight_dtype=float32', 'mu_dtype=float32', 'grad_dtype=float32', 'dtype=bfloat16', 'skip_jax_distributed_system=true']
  return ['/home/rebecca/grpo-gsm8k-runtime/venv/bin/python', '-u', f'{root}/gemma_production_entry_20260919.py',
          'src/maxtext/configs/post_train/rl_pt98k_gemma4_26b_a4b_sft_start.yml'] + args


def main():
  sft_order = json.loads((HERE / 'data/order-verification.json').read_text())
  assert sft_order['verified'], 'data order not verified'
  for name, run in RUNS.items():
    root = G / run['dir']
    root.mkdir(exist_ok=True)
    if root != TEMPLATE:
      for f in SHARED_CODE:
        shutil.copy2(TEMPLATE / f, root / f)
      text = (TEMPLATE / 'prepare_and_run.sh').read_text().replace(RUNS['A']['dir'], run['dir'])
      (root / 'prepare_and_run.sh').write_text(text)
      (root / 'prepare_and_run.sh').chmod(0o755)
    for f in ('pt98k_reward.py', 'pt98k_process_data.py', 'pt98k_runtime.py', 'answers.py'):
      shutil.copy2(HERE / 'reward' / f, root / f)
    (root / 'data').mkdir(exist_ok=True)
    for f in ('train.parquet', 'step-blocks.json', 'manifest.json'):
      shutil.copy2(HERE / 'data' / name / f, root / 'data' / f)
    manifest = json.loads((root / 'data/manifest.json').read_text())
    entry = root / 'gemma_production_entry_20260919.py'
    plan = {
        'job_id': run['job'],
        'experiment_id': run['experiment'],
        'run': name,
        'command': command(run, root, name),
        'env': {
            'TPU_ZONE': 'us-east5-a', 'TPU_ACCELERATOR': 'v5p-64', 'TPU_WORKER_COUNT': '8', 'GEMMA_GRPO_MEMORY_FIXES': '1',
            'GEMMA_GRPO_HOST_OPTIMIZER': '0', 'GEMMA_GRPO_PRODUCTION': '1', 'JAX_PLATFORMS': 'tpu,cpu',
            'JAX_COMPILATION_CACHE_DIR': '/home/rebecca/grpo-gsm8k-runtime/jax-cache-gemma-v6e16-production',
            'WANDB_SILENT': 'true', 'WANDB_PROJECT': WANDB_PROJECT, 'WANDB_MODE': 'online', 'WANDB_ENTITY': 'yec01764',
            'JOB_ID': run['job'], 'WANDB_RUN_ID': run['job'], 'WANDB_RESUME': 'allow', 'PYTHONUNBUFFERED': '1',
            'MAXTEXT_VLLM_GLOBAL_MESH': '1', 'VLLM_ENABLE_V1_MULTIPROCESSING': '0', 'NEW_MODEL_DESIGN': '1',
            'NUM_PRECOMPILE_WORKERS': '1', 'TOKENIZERS_PARALLELISM': 'false', 'GRPO_TOTAL_STEPS': str(run['steps']),
            'GRPO_TRAIN_FILE': f'{root}/data/train.parquet'},
        'cwd': '/home/rebecca/grpo-gsm8k-20260912/maxtext-cc79eb8b0172849875f9dd767946113dc9c40d28',
        'output_uri': f"{OUT}/{run['job']}",
        'checkpoint_root': f"{OUT}/{run['job']}/{run['job']}/checkpoints/actor",
        'resource_id': run['resource_id'],
        'total_steps': run['steps'],
        'fresh_start': True,
        'entry_sha256': sha256(entry),
        'checkpoint_period': CHECKPOINT_PERIOD[name],
        'final_checkpoint': True,
        'controller_unit': run['unit'],
        'shard_id': run['shard'],
        'placement_policy': 'one-active-placement-per-topology',
        'wandb': dict(entity='yec01764', project=WANDB_PROJECT, run_id=run['job'],
                      url=f"https://wandb.ai/yec01764/{WANDB_PROJECT}/runs/{run['job']}", verified=False),
        'init_checkpoint': init_checkpoint(run),
        'data': dict(
            dataset='dureduck/PostTraining9.8k', revision='e714a7fec65d4548650cffe42fc5177fd266684f',
            file=f'{root}/data/train.parquet', sha256=manifest['parquet_sha256'],
            processor=f'{root}/pt98k_process_data.py', step_blocks_sha256=manifest['step_blocks_sha256'],
            rows=manifest['prompts'], unique_rows=manifest['unique_rows'], sft_updates=manifest['sft_updates'],
            order=('RL step k = the 32 rows the SFT trained on at update %d+k (MaxText d1e1677e streaming json, per-epoch '
                   'IterableDataset.shuffle seeds 42/43 with buffer 9,888, concatenate_datasets; datasets 5.0.1), parquet in '
                   'step order, grain shuffle disabled in the entry, per-step guard in the reward hook') % run['sft_update'],
            verification=dict(file=str(HERE / 'data/order-verification.json'), sft_order_sha256=manifest['sft_order_sha256'],
                              result='SFT total_weights minus predicted completion tokens = 131072 (16 x 8192 filler) on all '
                                     '1,236 production and 618 regen309 microbatches; alternative orders do not match')),
        'prompt': dict(template='<bos><|turn>user\\n{question}<turn|>\\n<|turn>model\\n', system_prompt=None,
                       chat_template='gemma4_26b_gsm8k_sft_chat_template.json (identical to the SFT worker/chat-template.jinja)',
                       max_prompt_tokens=1836, prompt_slot=2048),
        'generation': dict(total_tokens=8192, prompt_slot=2048, max_new_tokens=6144, kv_cache_buffer=256,
                           stop_token_ids=[1, 105, 106], temperature=0.9, top_k=50, top_p=0.95, num_generations=8,
                           note='8192 total = 2048 prompt slot + 6144 generated, as GSM8K\'s 4096 = 256 + 3840. The 9.8k '
                                'SFT targets: completion median 489, p99 2,237, max 8,140 tokens (1 of 9,888 over 6,144).'),
        'reward': dict(REWARD, file=f'{root}/pt98k_reward.py'),
        'optimizer': OPTIMIZER,
        'grpo': dict(beta=0.0, epsilon=0.2, num_iterations=1, loss_algo='grpo', loss_agg_mode='sequence-mean-token-mean',
                     old_policy='rollout raw log-probs (num_iterations 1)', reference_model='none (beta 0)'),
        'precision': dict(weight_dtype='float32', mu_dtype='float32', grad_dtype='float32', dtype='bfloat16', rollout='bfloat16'),
        'checkpoint_publication': dict(enabled=False, reason='Never publish to Hugging Face (AGENTS.md); checkpoints stay in rebecca_east5.'),
        'durability': dict(
            recovery_tier='same-region bucket (multi-host TPU: no shared writable durable disk)', bucket='rebecca_east5',
            save_interval_optimizer_steps=CHECKPOINT_PERIOD[name], bucket_upload_interval_optimizer_steps=CHECKPOINT_PERIOD[name],
            checkpoint_size_estimate_gib=256,
            save_interval=dict(steps=CHECKPOINT_PERIOD[name], destination=OUT + '/' + run['job'] + '/' + run['job'] + '/checkpoints/actor',
                               tier='direct to the same-region bucket (durable across TPU replacement; no separate local tier or upload interval)',
                               target='<= 15 min of lost progress (AGENTS.md)', measured_step_minutes={'A': 12.2, 'B': 7.1, 'C': 48}[name],
                               measured_save_seconds={'A': dict(layout='v6e-32', step=61, attempt='0e0e080e9d40', at='2026-10-23T01:02:48Z',
                                                                blocking_s=6.4, background_commit_s=29.8, total_s=33.8),
                                                      'B': None, 'C': None}[name],   # measured from worker-0 logs; None = not yet measured
                               approval=dict(date='2026-10-22', relayed_by='coordinating session',
                                             choice='Per-run to meet 15 min (Recommended): A every step, B every 2 steps, C every step'),
                               previous='every 5 steps (2026-10-20 recipe)'),
            cadence_tradeoff=('Per run since 2026-10-22 (user: "Per-run to meet 15 min"): A every step (~12 min/step), B every 2 '
                              'steps (~14 min), C every step (~48 min/step on the base model: as good as it gets). Each save is '
                              '~268 GB / 673 objects to the same-region bucket (~$0.003 of Class A writes); retention (latest 3 + '
                              'every 50th + final + two newest restore-verified + pinned) bounds storage. Previously every 5 steps '
                              '(the GSM8K recipe).'),
            retention=dict(policy='LATEST2_EVERY50_VERIFIED_PINNED', orbax_max_to_keep=100000, keep_latest=2, keep_every=50, pinned=[],
                           latest2_decision=dict(date='2026-10-25', words='RLVR keep latest 2', previous='keep_latest=3 (user 2026-10-20)',
                                                 note='also applied while a run has no attempt (pending/held)'),
                           milestone_weights_only=True,
                           milestone_weights_only_decision=dict(date='2026-10-23', words='3d. From now on, save the every-50th checkpoints as weights only'
                                                                ' / 3c. Both runs: delete the optimizer state from the step-50 checkpoint and keep its weights',
                                                                mechanics='controller.strip_plan/strip_optimizer_state: once a milestone leaves the full-state keep set, delete its optimizer_state/, keep model_params/ + metadata; never a restore point after'),
                           rule='latest 2 (user 2026-10-25; was 3) + every 50th step + final + the two newest restore-verified (user 2026-10-22) + pinned + the live attempt restore point; delete only checkpoints older than the newest committed one; log every deletion',
                           user_decision=dict(date='2026-10-20', choice='Latest 3 + every 50th (Recommended)', relayed_by='SFT session',
                                              note='User-approved exception to AGENTS.md keep-all-unverified, for these RLVR runs only'),
                           deletes_approved=dict(date='2026-10-21', words='i allow deletes under gs://rebecca_east5/gemma4-posttraining98k-rlvr/',
                                                 given_in='the RLVR session (also earlier in the coordinating session: "i allow deletes")'),
                           mechanics=('controller.apply_retention after each newly committed checkpoint, at most 3 deletions per tick; '
                                      'scope guard: only this run\'s <job>/checkpoints/actor/<step>/ under gs://rebecca_east5/gemma4-posttraining98k-rlvr/; '
                                      'metadata first, then the folder objects (one prefix listing per folder), then a one-object check; '
                                      'log: <run dir>/checkpoint-deletions.jsonl'),
                           expected_peak=dict(per_run_checkpoints=9, tib=2.3, usd_per_day=1.6))),
        'capacity_policy': dict(
            accelerators=run['accelerators'], unvalidated_layouts=['v6e-32', 'v5p-32', 'v6e-64'], name_contains='rebecca', user_authorized=True,
            zones={'v5p-64': 'us-east5-a', 'v6e-32': 'us-east5-b', 'v5p-32': 'us-east5-a', 'v6e-64': 'us-east5-b'},
            resource_ids='pool.json members (shared us-east5 pool; board assignments are nominal owners)', pool=str(HERE / 'pool.json'),
            explicit_nodes=[], explicit_nodes_approved=False,
            note=('User 2026-10-20: the us-east5-a v5p-64 goes to these RLVR runs. User 2026-10-22 ("Both runs, in parallel"): run A '
                  'prefers the v5p-64 and falls back to an idle us-east5-b v6e-32, resuming from its latest committed checkpoint on '
                  'either; run B starts now on a v6e-32 instead of queueing behind A. v6e-32 at 8192 tokens is guarded (a failure '
                  'before an attempt\'s first new step disables it). One active placement per run; slots beyond one are preemption '
                  'fallbacks. No provisioning, no preemption of other experiments. A and B may train on different hardware: '
                  'hardware_log in controller-state.json and hardware_by_attempt in W&B record which TPU trained which steps. '
                  'User 2026-10-22 (shared pool): any run may place on any READY, verified-idle, unclaimed pool slot in us-east5 (pool.json: '
                  'the 13 v6e-32s, the v5p-64, the eval\'s v5p-32, r2\'s v6e-64); priority A > B > C under pool.lock with intent records; '
                  'at most one placement per run; a running run is never stopped to free a slice. v5p-32 and v6e-64 are guarded like v6e-32.')),
        'queue': None,
        'siblings': [str(G / r['dir']) for k, r in RUNS.items() if k != name],   # share a validated layout (controller.layout_validated)
        'protocol_change': dict(
            source='GSM8K SFT->RLVR beta-0 continuation (sft80-rlvr-beta0-v5p64-20261004) and its controller lineage (rlzero-beta0-fp32-r2-20261019)',
            changes=[('init: PostTraining9.8k SFT regen309 update %d model_params; fresh optimizer' % run['sft_update']) if run['sft_update']
                     else 'init: the Gemma 4 26B-A4B base the SFT started from (RL-Zero arm, user 2026-10-22); fresh optimizer',
                     'data: PostTraining9.8k rows in the SFT order for updates %d-618 (%d RL steps x 32), no shuffle' % (run['sft_update'] + 1, run['steps']),
                     'prompt: question verbatim in the SFT chat template, no system prompt (GSM8K used a <reasoning>/<answer> system prompt)',
                     'reward: answers.py correctness 1.0 + target-format 0.1 (GSM8K: check_numbers 1.0 + exact format 0.1)',
                     'tokens: 2048 + 6144 = 8192 (GSM8K 256 + 3840 = 4096); v5p-64: KV 36,864 x 16-token blocks (vLLM picks 16-token blocks at max_model_len 8448), train micro 4 (accumulation 8); v6e-32 (2026-10-22, guarded): FSDP8xCP2xTP2, micro 1 (accumulation 32), KV 1,152 x 128-token blocks; '
                     'v5p-32 (pool, guarded): FSDP8xTP2, micro 2 (accumulation 16), KV 18,432 x 16; v6e-64 (pool, guarded): FSDP16xCP2xTP2, '
                     'micro 2 (accumulation 16), 3 sequences per attention group, KV 1,664 x 128',
                     'LR schedule over %d steps (cosine, 3%% warmup, final 0.1, peak 5e-7 as GSM8K)' % run['steps'],
                     'W&B project %s; retention latest 3 + every 50th (user 2026-10-20/21)' % WANDB_PROJECT],
            unchanged='beta 0, 32 prompts x 8 generations, num_iterations 1 (rollout logps), fp32 master weights/bf16 compute, '
                      'AdamW b1 0.9 b2 0.99 wd 0 clip 1.0, temperature 0.9/top-k 50/top-p 0.95, stop ids [1,105,106], '
                      'checkpoint every 5 steps, rollout EP (chips / 2) x TP2 with offload on every layout',
            authorized_by=('user 2026-10-20 (relayed by the SFT session): RLVR continuations from SFT updates 309 then 103, KL 0, '
                           'prompts equal to the SFT-only run, 8192 total tokens, GSM8K recipe otherwise' if run['sft_update'] else
                           'user 2026-10-22 (relayed by the coordinating session, choice "New 9.8k RL-Zero run C"): GRPO beta 0 from the '
                           'base over the SFT\'s exact 618 x 32 prompt order, same reward and recipe as A/B, v6e-32 only')),
    }
    (root / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    print(name, root, plan['entry_sha256'][:12], manifest['parquet_sha256'][:12])


if __name__ == '__main__':
  main()
