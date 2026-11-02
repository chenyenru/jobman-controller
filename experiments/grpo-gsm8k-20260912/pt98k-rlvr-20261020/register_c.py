"""Register run C (PostTraining9.8k RL-Zero from the base, 618 steps) on the control board and in Jobman (2026-10-22).

No capacity moves here (capacity_handoff.py does that). Board backup: control-board.before-register-c-<stamp>.yaml.
"""
import hashlib, json, time, yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'pt98k-base-rlvr-beta0-20261022'
plan = json.loads((ROOT / 'plan.json').read_text())
db = Database()
stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
with request_lock(db.root):
  p = default_registry_path(db)
  text = p.read_text()
  (HERE / f'control-board.before-register-c-{stamp}.yaml').write_text(text)
  data = yaml.safe_load(text)
  if not any(e['id'] == plan['experiment_id'] for e in data['experiments']):
    data['experiments'].append(dict(
        id=plan['experiment_id'],
        title=('Gemma 4 26B-A4B PostTraining9.8k \\u00b7 RL-Zero (base) \\u2192 RLVR GRPO beta 0 \\u00b7 618 steps (SFT updates 1-618 prompts) '
               '\\u00b7 us-east5-b v6e-32').encode().decode('unicode_escape'),
        task_kind='training', portable_task=str(ROOT / 'controller.py'), compatible_accelerators=['v6e-32'],
        allowed_regions=['us-east5'], artifact_buckets={'us-east5': ['rebecca_east5']}, assigned_resource_ids=[],
        priority='high', checkpoint_id=plan['init_checkpoint']['model_params']))
  BoardRegistry.model_validate(data)
  t = p.with_suffix('.tmp'); t.write_text(yaml.safe_dump(data, sort_keys=False)); t.replace(p)
db.register_experiment_shards(plan['experiment_id'], [plan['shard_id']])
db.set_experiment_lifecycle(plan['experiment_id'], 'ACTIVE', note=(
    f"Registered {stamp}. User 2026-10-22 (relayed by the coordinating session, choice 'New 9.8k RL-Zero run C'): the 0+618 arm of the "
    "equal-prompts design (SFT-only / 103+515 / 309+309 / 0+618). GRPO beta 0 from the Gemma 4 26B-A4B base the SFT started from "
    f"({plan['init_checkpoint']['model_params']}, committed), fresh optimizer. RL step k = the 32 rows of SFT update k, k=1..618 (both "
    "epochs, the SFT's exact order; DATA_ORDER_GUARD exact 32x8 multiset). Same recipe as runs A/B: 8 generations, T 0.9/top-k 50/top-p "
    "0.95, stops [1,105,106], 2048+6144=8192 tokens, num_iterations 1, lr 5e-7 cosine over 618 steps (3% warmup, final 0.1), AdamW b2 0.99, "
    "fp32 master/bf16 compute; reward pt98k_reward.py (answers.py correctness 1.0 + format 0.1; the base has no <think> format, so early "
    "rewards are correctness only; GRPO_REWARD_STATS logs format_ok/has_think_close/ended_at_turn_open from step 1). Placement: us-east5-b "
    "v6e-32 only, guarded 8192-token layout (FSDP8xCP2xTP2, micro 1 / accumulation 32, KV 1,152x128). Checkpoints every 5 steps to "
    f"{plan['checkpoint_root']}, retention latest 3 + every 50th (user-approved deletes). Hardware per attempt recorded "
    "(hardware_log, W&B hardware_by_attempt); A/B/C may train on different hardware. Tracking: unit gemma4-pt98k-base-rlvr.service, "
    f"{ROOT}/controller-state.json, worker logs/status {ROOT}/{plan['job_id']}.worker-<w>.log/.status.json; W&B {plan['wandb']['url']} "
    f"(verified after first step). Plan {ROOT / 'plan.json'} (sha256 {hashlib.sha256((ROOT / 'plan.json').read_bytes()).hexdigest()[:16]}). No HF publishing."))
print('registered', plan['experiment_id'])
