"""Register qwen35-4b-base-gsm8k-grpo-20261012 in the Jobman control board with the us-east5-a v5p-64 assigned
(user 2026-10-12: this run takes priority on that slice). Backup of the registry is written first."""
import json, time, yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
E = 'qwen35-4b-base-gsm8k-grpo-20261012'; R = 'east5-v5p64-extra-20260915:0'
entry = dict(id=E, title='Qwen3.5-4B-Base · GSM8K GRPO · Gemma 4 base-start recipe mirror (32x8, 256+3840, beta 0.05) · budget-instrumented',
             task_kind='training', portable_task='/home/rebecca/repo/sft-rl-code-qwen35-gsm8k/experiments/qwen3.5-4b/gsm8k-grpo/launch.py',
             compatible_accelerators=['v5p-64', 'v6e-32'], allowed_regions=['us-east5'], artifact_buckets={'us-east5': ['rebecca_east5']},
             assigned_resource_ids=[R], priority='high', checkpoint_id='Qwen/Qwen3.5-4B-Base@1001bb4d826a52d1f399e183466143f4da7b741b')
db = Database()
with request_lock(db.root):
    p = default_registry_path(db); text = p.read_text(); data = yaml.safe_load(text)
    owners = [e['id'] for e in data['experiments'] if R in e.get('assigned_resource_ids', [])]
    assert owners in ([], [E]), owners
    if any(e['id'] == E for e in data['experiments']):
        print('already registered', E)
    else:
        Path('/home/rebecca/qwen35-4b-gsm8k-grpo-20261012/control-board.before-register.yaml').write_text(text)
        data['experiments'].append(entry); BoardRegistry.model_validate(data)
        t = p.with_suffix('.tmp'); t.write_text(yaml.safe_dump(data, sort_keys=False)); t.replace(p); print('registered', E, 'with', R)
    db.register_experiment_shards(E, ['production'])
    db.set_experiment_lifecycle(E, 'ACTIVE', note='Registered 2026-10-12 (user: exact mirror of the Gemma base-start GSM8K GRPO recipe, priority on '
                                'the us-east5-a v5p-64 over the paused Qwen3.5 DeepScaleR run). Supervisor qwen35-gsm8k-supervisor.service; '
                                'repo ~/repo/sft-rl-code-qwen35-gsm8k branch qwen35-gsm8k-grpo; budget instrumented (BUDGET_METRICS, W&B budget/*).')
