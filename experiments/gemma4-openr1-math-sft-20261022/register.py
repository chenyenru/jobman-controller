"""Register gemma4-26b-a4b-openr1-math-sft-20261022 on the control board and in Jobman (2026-10-22).

Lifecycle PAUSED: the user confirms the launch first (task brief: "Launch only after the user confirms"). No capacity
is reassigned; the supervisor (not started here) claims only idle, unreserved us-east5 slots once the lifecycle is ACTIVE.
"""
import hashlib, json, yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
EXP = Path('/home/rebecca/repo/sft-rl-code-openr1-math-sft/experiments/gemma4-26b-a4b/openr1-math-sft')
RUN = Path('/home/rebecca/gemma4-openr1-math-sft-20261022')
R = json.loads((EXP / 'recipe.json').read_text())
E = R['experiment']
entry = dict(id=E, title=R['title'], task_kind='training', portable_task=str(EXP / 'launch.py'),
             compatible_accelerators=list(R['layouts']), allowed_regions=['us-east5'], artifact_buckets={'us-east5': ['rebecca_east5']},
             assigned_resource_ids=[], priority='normal', checkpoint_id=f"{R['model']}@{R['model_revision']}")
db = Database()
with request_lock(db.root):
    p = default_registry_path(db); text = p.read_text(); data = yaml.safe_load(text)
    backup = RUN / 'control-board.before-register.yaml'
    if not backup.exists():
        backup.write_text(text)
    if not any(e['id'] == E for e in data['experiments']):
        data['experiments'].append(entry)
    BoardRegistry.model_validate(data)
    t = p.with_suffix('.tmp'); t.write_text(yaml.safe_dump(data, sort_keys=False)); t.replace(p)
    print('board: registered', E)
db.register_experiment_shards(E, ['production'])
recipe_sha = hashlib.sha256((EXP / 'recipe.json').read_bytes()).hexdigest()
eval_sha = hashlib.sha256((EXP / 'eval/manifest-v1.json').read_bytes()).hexdigest()
ck = R['checkpoints']
db.set_experiment_lifecycle(E, 'PAUSED', note=(
    'Registered 2026-10-22, PAUSED until the user confirms the launch. User choices 2026-10-22: Gemma 4 26B-A4B base first; seq 16384; '
    'linear warmup 3% then linear decay to 0 at the PostTraining9.8k recipe (batch 32, LR 1e-5, AdamW b2 0.95 wd 0.1, clip 1.0, bf16); '
    '1 epoch, single-pass grid arms; grid SFT sizes 2,496/4,992/9,984; retention pinned + final + latest 2. '
    f"Resolved config {EXP / 'recipe.json'} (sha256 {recipe_sha[:16]}), branch openr1-math-full-sft of sft-rl-code. "
    f"Data {R['dataset']} default @{R['dataset_revision'][:8]}: {R['training_rows']:,} rows (one Math-Verify-verified R1 trace per "
    f"problem, decontaminated, 500 held out), train.jsonl {R['train_jsonl_sha256'][:16]} at {R['train_jsonl_bucket']}; grid pool first "
    f"(10,000, source-stratified) then a seeded shuffle; {R['optimizer_updates']} updates. Checkpoints every {ck['every_updates']} updates "
    f"to {R['output']['base_output_directory']}/{R['output']['run_name']}/checkpoints (bucket tier), pinned updates {ck['pinned_updates']} "
    f"+ final {ck['final_update']}; deletes only under that prefix per the user's rule, logged in {RUN}/checkpoint-deletions.jsonl. "
    'Layouts us-east5 v5p-64/v6e-32 fsdp16xtp2 pdbs 0.5, v5p-32 fsdp16 pdbs 1 (v6e-32 unmeasured at 16384). Tracking: supervisor '
    f"gemma4-openr1-math-sft-supervisor.service (not started), status {RUN}/supervisor-status.json, host status "
    '/home/rebecca/gemma4-or1-sft/run/sft-worker-status.json + sft-worker.log; W&B yec01764/gemma4-openr1-math-sft run '
    f"{R['tracking']['wandb_run_name']} (offline on hosts, synced by the supervisor). Eval protocol eval/manifest-v1.json "
    f'(sha256 {eval_sha[:16]}). No HF publishing; no cross-region copies.'))
print('jobman: PAUSED', E)
