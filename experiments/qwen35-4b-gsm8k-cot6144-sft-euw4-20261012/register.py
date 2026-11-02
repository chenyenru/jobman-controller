"""Register qwen35-4b-base-gsm8k-cot6144-sft-euw4-20261012 and move europe-west4-v6e16-extra-20260915:0 to it from the
paused Gemma GSM8K GRPO base-start run (user 2026-10-12). The capacity request itself is kept; only its assignment moves."""
import yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
E = 'qwen35-4b-base-gsm8k-cot6144-sft-euw4-20261012'
SLOT = 'europe-west4-v6e16-extra-20260915:0'
GEMMA = 'gemma4-26b-a4b-gsm8k-grpo-base-start-20260912-r1'
entry = dict(id=E, title='Qwen3.5-4B-Base · GSM8K synthetic-CoT SFT 6144 · Gemma 4 cot6144 recipe mirror · budget-instrumented · europe-west4 v6e-16 (separate run)',
             task_kind='training', portable_task='/home/rebecca/repo/sft-rl-code-qwen35-gsm8k/experiments/qwen3.5-4b/gsm8k-cot6144-sft/launch.py',
             compatible_accelerators=['v6e-16'], allowed_regions=['europe-west4'], artifact_buckets={'europe-west4': ['rebecca_europe_west4']},
             assigned_resource_ids=[SLOT], priority='high', checkpoint_id='Qwen/Qwen3.5-4B-Base@1001bb4d826a52d1f399e183466143f4da7b741b')
db = Database()
with request_lock(db.root):
    p = default_registry_path(db); text = p.read_text(); data = yaml.safe_load(text)
    Path('/home/rebecca/qwen35-4b-gsm8k-cot6144-sft-euw4-20261012/control-board.before-register.yaml').write_text(text)
    for e in data['experiments']:
        if e['id'] == GEMMA and SLOT in e.get('assigned_resource_ids', []):
            e['assigned_resource_ids'] = [r for r in e['assigned_resource_ids'] if r != SLOT]
    if not any(e['id'] == E for e in data['experiments']):
        data['experiments'].append(entry)
    BoardRegistry.model_validate(data)
    t = p.with_suffix('.tmp'); t.write_text(yaml.safe_dump(data, sort_keys=False)); t.replace(p)
    print('registered', E, 'and assigned', SLOT)
db.register_experiment_shards(E, ['production'])
db.set_experiment_lifecycle(E, 'ACTIVE', note=(
    'Registered 2026-10-12 (user: separate Qwen3.5-4B GSM8K CoT SFT training run in europe-west4 on the v6e-16 taken from the paused Gemma '
    'base-start run). Same recipe as qwen35-4b-base-gsm8k-cot6144-sft-20261012 (SFT_SITE=europe-west4 overrides placement only): v6e-16 fsdp16, '
    '16-row microbatches x2 = 32/update, 233 updates, bf16; checkpoints at updates 80/160/233 (trainer 160/320/466) to '
    'gs://rebecca_europe_west4/qwen35-gsm8k-cot6144-sft/qwen35-4b-gsm8k-cot6144-sft-euw4-r1/checkpoints (bucket tier only, as the us-east5 run); '
    'base checkpoint converted in-region; budget metrics + per-update token distribution; W&B yec01764/qwen35-gsm8k-cot6144-sft '
    'run qwen35-4b-gsm8k-cot6144-sft-euw4-r1. Supervisor qwen35-gsm8k-sft-euw4-supervisor.service.'))
