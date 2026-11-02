"""Move the us-east5-a v5p-64 (east5-v5p64-extra-20260915:0) to RLVR run A: board assignment and central reservation.

User 2026-10-20: the v5p-64 goes to the PostTraining9.8k RLVR; the central note says "stop the eval for the 9.8k RLVR
continuation once it is prepared". The eval keeps its other assignments (v6e-8/v6e-32). The capacity request itself is
untouched. Backups: control-board.before-take-v5p64-<stamp>.yaml, central-config.before-take-v5p64-<stamp>.json.
"""
import json, os, time, yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database

HERE = Path(__file__).resolve().parent
RID = 'east5-v5p64-extra-20260915:0'
A = json.loads((HERE.parent / 'pt98k-sft309-rlvr-beta0-20261020/plan.json').read_text())
EVAL = 'gemma4-26b-a4b-posttraining98k-sft-eval-20261020'
stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
db = Database()
cp = Path('/home/rebecca/controller/central-recovery-20260920/config.json')
with request_lock(db.root):   # board and central config change together under the board lock (review 2026-10-21)
  p = default_registry_path(db); text = p.read_text(); data = yaml.safe_load(text)
  holders = [e['id'] for e in data['experiments'] if RID in e.get('assigned_resource_ids', [])]
  ctext = cp.read_text(); c = json.loads(ctext)
  entry = next(r for r in c['capacity_reservations'] if r['resource_id'] == RID)
  before = dict(entry)
  # Only from the expected owner, checked in both registries before either is written.
  assert set(holders) <= {EVAL, A['experiment_id']} and before['experiment_id'] in (EVAL, A['experiment_id']), (holders, before['experiment_id'])
  (HERE / f'control-board.before-take-v5p64-{stamp}.yaml').write_text(text)
  (HERE / f'central-config.before-take-v5p64-{stamp}.json').write_text(ctext)
  for e in data['experiments']:
    if e['id'] != A['experiment_id'] and RID in e.get('assigned_resource_ids', []):
      e['assigned_resource_ids'] = [r for r in e['assigned_resource_ids'] if r != RID]
      print('board: removed from', e['id'])
  me = next(e for e in data['experiments'] if e['id'] == A['experiment_id'])
  me['assigned_resource_ids'] = [RID] + [r for r in me.get('assigned_resource_ids', []) if r != RID]
  BoardRegistry.model_validate(data)
  t = p.with_suffix('.tmp'); t.write_text(yaml.safe_dump(data, sort_keys=False)); t.replace(p)
  entry.update(experiment_id=A['experiment_id'], unit=A['controller_unit'],
               note=("User 2026-10-20: the us-east5-a v5p-64 runs the Gemma 4 PostTraining9.8k SFT -> RLVR continuations, run A "
                     "(SFT update 309, 309 steps) then run B (update 103, 515 steps, queued; its supervisor moves this entry when A "
                     "completes). Taken from the SFT eval once the RLVR was prepared, as that entry's note asked. Before: "
                     + before.get('note', '')))
  ct = cp.with_name(cp.name + f'.{os.getpid()}.tmp'); ct.write_text(json.dumps(c, indent=1) + '\n'); ct.replace(cp)
  print('central:', before['experiment_id'], '->', entry['experiment_id'], 'unit', entry['unit'])
