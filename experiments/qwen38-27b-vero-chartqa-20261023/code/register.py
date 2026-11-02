"""Register qwen38-27b-vero-chartqa-20261023 on the Jobman board (2026-10-23) and set it ACTIVE.

User: "can you try running Qwen3.8-27B vllm on v6e-8 for chartqa"; protocol "Vero600k's ChartQA"; capacity "Join the east5
pool too"; "i want you to prioritize this as top 1"; "go ahead, build the supervisor and launch it". No capacity is moved
here (capacity_handoff.py moves the completed EVAL's v6e-8 slots separately).
"""
import hashlib
import json
from pathlib import Path

import yaml
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database

CODE = Path(__file__).resolve().parent
RUN = CODE.parent
M = json.loads((CODE / 'manifest.json').read_text())
MSHA = hashlib.sha256((CODE / 'manifest.json').read_bytes()).hexdigest()
E = M['jobman_experiment']
entry = dict(id=E, title='Qwen3.8-27B ChartQA test 2500 (Vero chartqa_reasoning protocol, vLLM-TPU 0.31.0, per-host engines) · us-east5 pool TOP priority + v6e-8',
             task_kind='inference', portable_task=str(CODE / 'supervisor.py'), compatible_accelerators=list(M['engine']['layouts']),
             allowed_regions=['us-east5'], artifact_buckets={'us-east5': ['rebecca_east5']}, assigned_resource_ids=[], priority='high',
             checkpoint_id=f'{M["model"]["repo"]}@{M["model"]["revision"]}')
db = Database()
with request_lock(db.root):
  p = default_registry_path(db)
  text = p.read_text()
  data = yaml.safe_load(text)
  (RUN / 'control-board.before-register.yaml').write_text(text)
  if not any(e['id'] == E for e in data['experiments']):
    data['experiments'].append(entry)
  BoardRegistry.model_validate(data)
  t = p.with_suffix('.tmp')
  t.write_text(yaml.safe_dump(data, sort_keys=False))
  t.replace(p)
db.set_experiment_lifecycle(E, 'ACTIVE', note=(
    f'Registered 2026-10-23 under manifest v1 {MSHA} ({CODE / "manifest.json"}). Qwen/Qwen3.8-27B@{M["model"]["revision"][:12]} on ChartQA test '
    f'(lmms-lab/ChartQA = {M["dataset"]["repo"]}@{M["dataset"]["revision"][:12]}, 2500) with the Vero chartqa_reasoning protocol (0-shot, bare question, '
    'image first, no system prompt, model chat template defaults, T=0.6 top_p 0.95, 16384 max new tokens within max_model_len 16384, relaxed accuracy). '
    'User: "Vero600k\'s ChartQA", "Join the east5 pool too", "i want you to prioritize this as top 1" (pool.json CHARTQA first). '
    f'Supervisor qwen38-27b-vero-chartqa.service; status {RUN}/supervisor-status.json; W&B yec01764/qwen38-vero-chartqa. No HF publication; us-east5 only.'))
print('registered + ACTIVE', E, MSHA)
