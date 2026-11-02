"""Register gemma4-rlzero-behavior-sampling-20261023 (2026-10-23). User choices: "Fork, re-run KL-on too"; "Greedy first, then
sampling, then KL". No capacity is moved here; the run joins the us-east5 pool as SAMP after EVAL."""
import hashlib, json, yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
EV = Path('/home/rebecca/repo/sft-rl-code-rlzero-behavior-sampling/experiments/gemma4-26b-a4b/rlzero-behavior-sampling/eval')
RUN = Path('/home/rebecca/gemma4-rlzero-behavior-sampling-20261023')
M = json.loads((EV / 'manifest-v1.json').read_text()); MSHA = hashlib.sha256((EV / 'manifest-v1.json').read_bytes()).hexdigest()
E = M['jobman_experiment']
entry = dict(id=E, title='Gemma 4 26B-A4B RL-Zero s233 behavior sampling (KL-off r1 + KL-on, protocol v6 on the repo fork: 8 samples T=1, 200 GSM8K + 200 MATH-500, std + RL prompts, per-token stats) · us-east5 pool after the greedy eval',
             task_kind='inference', portable_task=str(EV / 'supervisor.py'), compatible_accelerators=list(M['engine']['layouts']),
             allowed_regions=['us-east5'], artifact_buckets={'us-east5': ['rebecca_east5']}, assigned_resource_ids=[], priority='high',
             checkpoint_id=' ; '.join(c['load_parameters_path'] for c in M['checkpoints']))
db = Database()
with request_lock(db.root):
    p = default_registry_path(db); text = p.read_text(); data = yaml.safe_load(text)
    (RUN / 'control-board.before-register.yaml').write_text(text)
    if not any(e['id'] == E for e in data['experiments']):
        data['experiments'].append(entry)
    BoardRegistry.model_validate(data)
    t = p.with_suffix('.tmp'); t.write_text(yaml.safe_dump(data, sort_keys=False)); t.replace(p)
db.set_experiment_lifecycle(E, 'ACTIVE', note=(
    f'Registered 2026-10-23 under manifest v1 {MSHA} ({EV / "manifest-v1.json"}; MaxText fork {M["evaluator"]["maxtext_commit"][:12]}). '
    'Protocol v6 of gemma4-behavior-sampling-east5-20261009 (8 samples/question T=1 full softmax, seeds 0-7, fold_in key, v6 200+200 subset, keys '
    'gsm8k_rl/math500_rl/gsm8k/math500, 6144 new tokens, stops [1,106], per-token logprob/entropy/stop prob) for KL-off RL-Zero r1 s233 then KL-on s233 '
    '(us-east5 copy), both on the fork (user: "Fork, re-run KL-on too"). Pool run SAMP after EVAL (user: "Greedy first, then sampling, then KL"). '
    f'Supervisor gemma4-rlzero-behavior-sampling.service; status {RUN}/supervisor-status.json; W&B yec01764/gemma4-behavior-sampling. No HF; us-east5 only.'))
print('registered + ACTIVE', E)
