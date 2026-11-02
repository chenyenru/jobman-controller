"""Register gemma4-26b-a4b-posttraining98k-sft-eval-20261020 on the control board and in Jobman (2026-10-20).
No capacity is reassigned: the supervisor uses only us-east5 slots that no other experiment holds."""
import hashlib, json, yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
EV = Path('/home/rebecca/repo/sft-rl-code-gemma4-pt98k-eval/experiments/gemma4-26b-a4b/posttraining98k-sft/eval')
M = json.loads((EV / 'manifest-v2.json').read_text())
MSHA = hashlib.sha256((EV / 'manifest-v2.json').read_bytes()).hexdigest()
E = M['jobman_experiment']
entry = dict(id=E, title='Gemma 4 26B-A4B PostTraining9.8k SFT · eval: 445 held-out (8192) + AIME 2024/2025 (16384), greedy · base step 0 + SFT updates 103/309/618 · us-east5',
             task_kind='inference', portable_task=str(EV / 'supervisor.py'), compatible_accelerators=list(M['engine']['layouts']),
             allowed_regions=['us-east5'], artifact_buckets={'us-east5': ['rebecca_east5']}, assigned_resource_ids=[], priority='normal',
             checkpoint_id='gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/items (step 0); SFT r1 checkpoints 206/618/1236')
db = Database()
with request_lock(db.root):
    p = default_registry_path(db); text = p.read_text(); data = yaml.safe_load(text)
    Path('/home/rebecca/gemma4-posttraining98k-sft-20261020/eval/control-board.before-register.yaml').write_text(text)
    if not any(e['id'] == E for e in data['experiments']):
        data['experiments'].append(entry)
    BoardRegistry.model_validate(data)
    t = p.with_suffix('.tmp'); t.write_text(yaml.safe_dump(data, sort_keys=False)); t.replace(p)
    print('board: registered', E)
db.set_experiment_lifecycle(E, 'ACTIVE', note=(
    f'Registered 2026-10-20. Eval of gemma4-26b-a4b-posttraining98k-sft-20261020 under manifest v2 {MSHA} '
    f'({EV / "manifest-v2.json"}; evaluator {M["evaluator"]["code_revision"][:12]}, MaxText fork {M["evaluator"]["maxtext_commit"][:12]}). '
    'User choice: 445 held-out greedy 8192 + AIME 2024/2025 greedy 16384, zero-shot training chat template, stops [106,1], answers.py primary + '
    'strict Math-Verify secondary, paired McNemar vs step 0; checkpoints base step 0 then SFT updates 103/309/618 as they appear. '
    'Capacity: us-east5 v6e-8/v6e-16(held-out)/v5p-16/32/64 that are READY, unreserved, unclaimed and idle; v5p-32/64 left to the SFT while it waits; '
    'no v6e-32. Supervisor gemma4-pt98k-eval-supervisor.service; status /home/rebecca/gemma4-posttraining98k-sft-20261020/eval/supervisor-status.json; '
    'host tracking <run>/eval.log, tracked-status.json, progress-<w>.json under /home/rebecca/gemma4-pt98k-eval/run/<session>; '
    'W&B yec01764/gemma4-posttraining98k-sft (one run per checkpoint). Inspection gate: base step 0 needs results/base-step0/inspection-approved.json. '
    'No HF publishing; outputs only in us-east5.'))
print('jobman: ACTIVE', E)
