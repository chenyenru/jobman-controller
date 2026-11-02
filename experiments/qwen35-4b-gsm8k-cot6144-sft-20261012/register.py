"""Register qwen35-4b-base-gsm8k-cot6144-sft-20261012 (runs on the us-east5-a v5p-64 after the Qwen3.5 GSM8K GRPO run)."""
import yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
E = 'qwen35-4b-base-gsm8k-cot6144-sft-20261012'
entry = dict(id=E, title='Qwen3.5-4B-Base · GSM8K synthetic-CoT SFT 6144 · Gemma 4 cot6144 recipe mirror · budget-instrumented',
             task_kind='training', portable_task='/home/rebecca/repo/sft-rl-code-qwen35-gsm8k/experiments/qwen3.5-4b/gsm8k-cot6144-sft/launch.py',
             compatible_accelerators=['v5p-64'], allowed_regions=['us-east5'], artifact_buckets={'us-east5': ['rebecca_east5']},
             assigned_resource_ids=[], priority='high', checkpoint_id='Qwen/Qwen3.5-4B-Base@1001bb4d826a52d1f399e183466143f4da7b741b')
db = Database()
with request_lock(db.root):
    p = default_registry_path(db); text = p.read_text(); data = yaml.safe_load(text)
    if any(e['id'] == E for e in data['experiments']):
        print('already registered', E)
    else:
        Path('/home/rebecca/qwen35-4b-gsm8k-cot6144-sft-20261012/control-board.before-register.yaml').write_text(text)
        data['experiments'].append(entry); BoardRegistry.model_validate(data)
        t = p.with_suffix('.tmp'); t.write_text(yaml.safe_dump(data, sort_keys=False)); t.replace(p); print('registered', E)
    db.register_experiment_shards(E, ['production'])
    db.set_experiment_lifecycle(E, 'ACTIVE', note=('Registered 2026-10-12 (user: mirror the Gemma cot6144 SFT on Qwen3.5-4B; run on the us-east5-a v5p-64 '
        'after qwen35-4b-base-gsm8k-grpo-20261012 completes). Supervisor qwen35-gsm8k-sft-supervisor.service waits for that run, then claims '
        'east5-v5p64-extra-20260915:0 when READY + idle + unclaimed. No board assignment while the GRPO run holds the slice.'))
