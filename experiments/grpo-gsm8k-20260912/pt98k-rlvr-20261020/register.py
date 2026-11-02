"""Register the two PostTraining9.8k SFT -> RLVR (beta 0) experiments on the control board and in Jobman (2026-10-20).

No capacity moves here (take_v5p64.py does that). Board backup: control-board.before-register-<stamp>.yaml.
"""
import hashlib, json, time, yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database

HERE = Path(__file__).resolve().parent
G = HERE.parent
RUNS = [G / 'pt98k-sft309-rlvr-beta0-20261020', G / 'pt98k-sft103-rlvr-beta0-20261020']
db = Database()
stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())


def summary(plan, root):
  a = dict(x.split('=', 1) for x in plan['command'][4:] if '=' in x)
  q = plan.get('queue')
  return (
      f"Registered {stamp}. User 2026-10-20 (relayed by the SFT session): GRPO RLVR continuation of the Gemma 4 26B-A4B "
      f"PostTraining9.8k SFT from update {plan['init_checkpoint']['sft_update']} so SFT + RL prompts = the SFT-only run's 618 x 32; "
      f"KL beta 0. Resolved config: {root / 'plan.json'} (sha256 {hashlib.sha256((root / 'plan.json').read_bytes()).hexdigest()[:16]}), "
      f"entry {plan['entry_sha256'][:16]}. Start {a['load_parameters_path']} (regen309, committed). Data: {plan['data']['rows']} prompts = "
      f"SFT updates {plan['data']['sft_updates'][0]}-{plan['data']['sft_updates'][1]} in the SFT's exact order, {plan['total_steps']} RL steps x 32, "
      f"parquet {plan['data']['sha256'][:16]}, verified against the SFT logs (total_weights residual 131072 on all 1,236 microbatches). "
      f"Prompt: question verbatim in the SFT chat template. 8 generations, T 0.9 top-k 50 top-p 0.95, 2048 prompt slot + 6144 new = 8192, "
      f"stop ids [1,105,106]. Reward: answers.py (eval primary grader fe6cb885) correctness 1.0 vs reference/canonical answer + 0.1 format "
      f"(<think>..</think> + one \\boxed{{}}). GRPO num_iterations 1 (rollout logps), lr 5e-7 cosine over {plan['total_steps']} steps, 3% warmup, "
      f"AdamW b2 0.99 wd 0 clip 1, fp32 master weights/bf16 compute. v5p-64 us-east5-a FSDP16xTP2 train micro 4 (acc 8), rollout EP16xTP2, "
      f"KV 2304x256, offload. Checkpoints every 5 steps full state (~256 GiB each) to {plan['checkpoint_root']} (regional bucket tier: "
      f"multi-host TPU has no shared writable disk); retention pending the user, nothing deleted. Tracking: unit {plan['controller_unit']}, "
      f"status {root / 'controller-state.json'}, worker logs/status {root}/{plan['job_id']}.worker-<w>.log/.status.json; "
      f"W&B {plan['wandb']['url']} (verified after first step). No HF publishing. "
      + (f"QUEUED: launches after {q['after_experiment']} completes, on the same v5p-64." if q else 'Runs first on the v5p-64.'))


with request_lock(db.root):
  p = default_registry_path(db)
  text = p.read_text()
  (HERE / f'control-board.before-register-{stamp}.yaml').write_text(text)
  data = yaml.safe_load(text)
  for root in RUNS:
    plan = json.loads((root / 'plan.json').read_text())
    entry = dict(id=plan['experiment_id'],
                 title=(f"Gemma 4 26B-A4B PostTraining9.8k · SFT update {plan['init_checkpoint']['sft_update']} → RLVR GRPO beta 0 "
                        f"· {plan['total_steps']} steps (SFT updates {plan['data']['sft_updates'][0]}-618 prompts) · us-east5-a v5p-64"),
                 task_kind='training', portable_task=str(root / 'controller.py'), compatible_accelerators=['v5p-64'],
                 allowed_regions=['us-east5'], artifact_buckets={'us-east5': ['rebecca_east5']}, assigned_resource_ids=[],
                 priority='high', checkpoint_id=plan['init_checkpoint']['model_params'])
    if not any(e['id'] == entry['id'] for e in data['experiments']):
      data['experiments'].append(entry)
  BoardRegistry.model_validate(data)
  t = p.with_suffix('.tmp'); t.write_text(yaml.safe_dump(data, sort_keys=False)); t.replace(p)
for root in RUNS:
  plan = json.loads((root / 'plan.json').read_text())
  db.register_experiment_shards(plan['experiment_id'], [plan['shard_id']])
  db.set_experiment_lifecycle(plan['experiment_id'], 'ACTIVE', note=summary(plan, root))
  print('registered', plan['experiment_id'])
