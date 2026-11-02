"""Register gemma4-rlzero-behavior-scoring-20261023 (2026-10-23). User choices: "Fork, re-run KL-on too"; "Greedy first, then
sampling, then KL". No capacity is moved here; the run joins the us-east5 pool as SAMP after EVAL."""
import hashlib, json, yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
EV = Path('/home/rebecca/repo/sft-rl-code-rlzero-behavior-sampling/experiments/gemma4-26b-a4b/rlzero-behavior-scoring/eval')
RUN = Path('/home/rebecca/gemma4-rlzero-behavior-scoring-20261023')
M = json.loads((EV / 'manifest-v1.json').read_text()); MSHA = hashlib.sha256((EV / 'manifest-v1.json').read_bytes()).hexdigest()
E = M['jobman_experiment']
entry = dict(id=E, title='Gemma 4 26B-A4B RL-Zero s233 base-scorer KL (tier-2 method on the repo fork: base teacher-forced log-probs of the KL-off r1 + KL-on fork samples; base self-check + floor on v6 base samples) · us-east5 pool after EVAL and SAMP',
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
    f'Registered 2026-10-23 under manifest v1 {MSHA} ({EV / "manifest-v1.json"}). Tier-2 method of gemma4-behavior-scoring-east5-20261016 on the fork: '
    'base teacher-forced log-probs (prefill return_prompt_logp) of the RL-Zero s233 fork samples (KL-off r1, KL-on; 4 keys x 200 x 8) -> KL(gen||base); '
    'self-check gate + numerical floor on the base v6 samples (cross-code). User: "Greedy first, then sampling, then KL" -> pool run KL after EVAL, SAMP. '
    f'Supervisor gemma4-rlzero-behavior-scoring.service; status {RUN}/supervisor-status.json; W&B yec01764/gemma4-behavior-scoring. No HF; us-east5 only.'))
print('registered + ACTIVE', E)
