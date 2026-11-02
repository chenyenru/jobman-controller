"""User 2026-10-20: stop this eval so the Gemma 4 PostTraining9.8k regen309 run uses the us-east5-a v5p-64 first.
Controller stopped and disabled; worker gemma-minishard-4d35d655465f40b5 stopped on all 8 hosts (19:30 UTC). Committed
minishards are kept; the in-progress shard (step 73, math500 from batch 320) is redone when the eval resumes."""
import json, time
from pathlib import Path
from jobman.database import Database
from jobman.external import ExternalRuns
E = 'gemma4-sft80-rlvr-step153-eval-20261004'
P = Path(__file__).resolve().parent
SID = '4d35d655465f40b5'
REASON = ("User 2026-10-20: 'Stop the eval, regen first' - paused so gemma4-26b-a4b-posttraining98k-sft-20261020 regen309 runs on "
          "east5-v5p64-extra-20260915:0; committed shards preserved; resume by re-enabling gemma4-sft80-rlvr-step153-eval-20261004.service")
DB = Database(); STORE = ExternalRuns(DB)
state = json.loads((P / 'state.json').read_text())
w = state['workers'][SID]
for i in range(25):
  row = next(r for r in STORE.rows() if r['run_id'] == w['claim']['run_id'])
  if row['state'] == 'LOST':
    break
  STORE.observe(w['claim']['claim_token'], 'ABSENT', detail=json.dumps(dict(phase='PAUSED_BY_USER', reason=REASON, observation=i + 1)))
  time.sleep(35)
row = next(r for r in STORE.rows() if r['run_id'] == w['claim']['run_id'])
print('claim', row['run_id'][:8], row['state'])
assert row['state'] == 'LOST'
w.update(retired=True, assignment=None, preempted=True, preemption_reason=REASON, paused_at=time.time())
t = P / 'state.tmp'; t.write_text(json.dumps(state, indent=1)); t.replace(P / 'state.json')
DB.set_experiment_lifecycle(E, 'PAUSED', note=REASON)
print('PAUSED', E)
