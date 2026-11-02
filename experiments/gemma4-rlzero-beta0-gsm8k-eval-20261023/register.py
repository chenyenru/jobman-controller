"""Register gemma4-rlzero-beta0-gsm8k-eval-20261023 on the control board and in Jobman (2026-10-23).
User: "do we have gsm8k held out results of rl-zero (KL penalty off) run" -> "yes. i want you to put that evaluation
finishing as the top priotity". No capacity is moved here (capacity_handoff.py does that)."""
import hashlib, json, yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
EV = Path('/home/rebecca/repo/sft-rl-code-rlzero-beta0-gsm8k-eval/experiments/gemma4-26b-a4b/rlzero-beta0-gsm8k-eval/eval')
RUN = Path('/home/rebecca/gemma4-rlzero-beta0-gsm8k-eval-20261023')
M = json.loads((EV / 'manifest-v1.json').read_text())
MSHA = hashlib.sha256((EV / 'manifest-v1.json').read_bytes()).hexdigest()
E = M['jobman_experiment']
entry = dict(id=E, title='Gemma 4 26B-A4B KL-off (beta=0) RL-Zero r1 step 233 · GSM8K held-out eval (1,319; RL prompt + standard; greedy 6144) · us-east5 · top pool priority',
             task_kind='inference', portable_task=str(EV / 'supervisor.py'), compatible_accelerators=list(M['engine']['layouts']),
             allowed_regions=['us-east5'], artifact_buckets={'us-east5': ['rebecca_east5']}, assigned_resource_ids=[], priority='high',
             checkpoint_id=M['checkpoints'][0]['uri'])
db = Database()
with request_lock(db.root):
    p = default_registry_path(db); text = p.read_text(); data = yaml.safe_load(text)
    (RUN / 'control-board.before-register.yaml').write_text(text)
    if not any(e['id'] == E for e in data['experiments']):
        data['experiments'].append(entry)
    BoardRegistry.model_validate(data)
    t = p.with_suffix('.tmp'); t.write_text(yaml.safe_dump(data, sort_keys=False)); t.replace(p)
    print('board: registered', E)
db.set_experiment_lifecycle(E, 'ACTIVE', note=(
    f'Registered 2026-10-23. GSM8K held-out eval of {M["experiment"]} r1 actor/233 under manifest v1 {MSHA} ({EV / "manifest-v1.json"}; '
    f'MaxText fork {M["evaluator"]["maxtext_commit"][:12]}). User: "put that evaluation finishing as the top priotity". Protocol of the KL-on '
    'RL-Zero step-233 evals: GSM8K test 1,319, zero-shot SFT chat template, greedy, 6144 new tokens, 2048 prefill, stops [106,1], bf16, '
    'numeric exact match; variants gsm8k-rlprompt (RL system prompt, first) and gsm8k-standard. Capacity: top of the us-east5 pool '
    '(pt98k-rlvr-20261020/pool.json run EVAL; next free slot, nothing running is stopped) plus us-east5 v6e-8s assigned to it. '
    f'Supervisor gemma4-rlzero-beta0-gsm8k-eval.service; status {RUN}/supervisor-status.json; host tracking <run>/eval.log, '
    'tracked-status.json, progress-<w>.json under /home/rebecca/gemma4-rlzero-gsm8k-eval/run/<session>; W&B yec01764/gsm8k-grpo-maxtext-tunix. '
    'No HF publishing; outputs only in us-east5.'))
print('jobman: ACTIVE', E)
