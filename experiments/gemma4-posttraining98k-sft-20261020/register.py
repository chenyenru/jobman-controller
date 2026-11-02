"""Register gemma4-26b-a4b-posttraining98k-sft-20261020 on the control board and in Jobman (2026-10-20).
No capacity is reassigned: the supervisor uses only us-east5 slots that no other experiment holds."""
import hashlib, json, yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
EXP = Path('/home/rebecca/repo/sft-rl-code-gemma4-pt98k/experiments/gemma4-26b-a4b/posttraining98k-sft')
R = json.loads((EXP / 'recipe.json').read_text())
E = R['experiment']
entry = dict(id=E, title=R['title'], task_kind='training', portable_task=str(EXP / 'launch.py'),
             compatible_accelerators=list(R['layouts']), allowed_regions=['us-east5'], artifact_buckets={'us-east5': ['rebecca_east5']},
             assigned_resource_ids=[], priority='normal', checkpoint_id=f"{R['model']}@{R['model_revision']}")
db = Database()
with request_lock(db.root):
    p = default_registry_path(db); text = p.read_text(); data = yaml.safe_load(text)
    Path('/home/rebecca/gemma4-posttraining98k-sft-20261020/control-board.before-register.yaml').write_text(text)
    if not any(e['id'] == E for e in data['experiments']):
        data['experiments'].append(entry)
    BoardRegistry.model_validate(data)
    t = p.with_suffix('.tmp'); t.write_text(yaml.safe_dump(data, sort_keys=False)); t.replace(p)
    print('board: registered', E)
db.register_experiment_shards(E, ['production'])
recipe_sha = hashlib.sha256((EXP / 'recipe.json').read_bytes()).hexdigest()
db.set_experiment_lifecycle(E, 'ACTIVE', note=(
    'Registered 2026-10-20. User choices: google/gemma-4-26B-A4B base (PT) @24548b62; batch 32 / lr 1e-5 / 2 epochs = 618 updates; '
    'eval 445 held-out greedy 8192 + AIME 2024+2025 16384. Resolved config: ' + str(EXP / 'recipe.json') + f' (sha256 {recipe_sha[:16]}), '
    'code branch gemma4-posttraining98k-sft of sft-rl-code. Data dureduck/PostTraining9.8k@e714a7fe (parquet 944e5d13), train.jsonl '
    'f033156e, 9,888 rows, max 8,191 Gemma 4 tokens, seq 8192 no packing, completion-only loss. 32 rows/update = 2x16 microbatches '
    '(MultiSteps mean), ~21.5K real / 262K padded tokens per update, 309 updates/epoch. AdamW b2 0.95 wd 0.1, clip 1.0, cosine 5% '
    'warmup final 0.1, bf16. Checkpoints every 103 updates (trainer 206) full state ~200 GB to gs://rebecca_east5/gemma4-posttraining98k-sft/'
    'gemma4-26b-a4b-pt98k-sft-r1/checkpoints (bucket tier; multi-host TPU has no shared writable disk); at most 103 updates of recompute. '
    'Layouts us-east5 v5p-64/v6e-32 fsdp16xtp2 pdbs 0.5, v5p-32 fsdp16 pdbs 1; idle unreserved unclaimed slots only. '
    'Tracking: supervisor gemma4-pt98k-sft-supervisor.service, status /home/rebecca/gemma4-posttraining98k-sft-20261020/supervisor-status.json, '
    'host status /home/rebecca/gemma4-pt98k-sft/run/sft-worker-status.json + sft-worker.log; W&B yec01764/gemma4-posttraining98k-sft run '
    'gemma4-26b-a4b-pt98k-sft-r1 (offline on hosts, synced by the supervisor). Eval protocol eval/manifest-v1.json. No HF publishing.'))
print('jobman: ACTIVE', E)
