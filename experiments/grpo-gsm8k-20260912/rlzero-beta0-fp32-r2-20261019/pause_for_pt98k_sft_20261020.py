"""User 2026-10-20: "stop RL-Zero r2 now and give the v5p-64 to the SFT".

Run after every r2 worker unit is confirmed inactive and the v5p-64 chips are idle. Closes r2's Jobman claim with ABSENT
observations (the controller's observe_absence path), records the attempt in controller-state history with the resume point,
and sets the experiment PAUSED. The controller unit is already stopped and disabled; the TPU and its capacity request are kept.
"""
import json
import time
from pathlib import Path

from jobman.database import Database
from jobman.external import ExternalRuns

E = 'gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-r2-20261019'
P = Path(__file__).resolve().parent
RESUME_STEP = 40
CHECKPOINT = ('gs://rebecca_east5/afterpretraining/grpo-gsm8k/gemma4-grpo-rlzero-beta0-fp32-r2-20261019/'
              'gemma4-grpo-rlzero-beta0-fp32-r2-20261019/checkpoints/actor/40')
REASON = ("User 2026-10-20: 'stop RL-Zero r2 now and give the v5p-64 to the SFT'. Stopped during step 41; resumes from the committed "
          f'step-{RESUME_STEP} checkpoint {CHECKPOINT} (metadata commit 10:42 UTC, model_params + optimizer_state). '
          'east5-v5p64-extra-20260915:0 moved to gemma4-26b-a4b-posttraining98k-sft-20261020 (board + central reservation).')

DB = Database()
STORE = ExternalRuns(DB)
state_path = P / 'controller-state.json'
STATE = json.loads(state_path.read_text())
attempt = STATE.get('attempt')
token = attempt['claim']['claim_token']
run_id = attempt['claim']['run_id']
for i in range(25):
  row = next((r for r in STORE.rows() if r['run_id'] == run_id), None)
  if row is None or row['state'] == 'LOST':
    break
  STORE.observe(token, 'ABSENT', detail=json.dumps(dict(phase='PAUSED_BY_USER', reason=REASON, optimizer_step=RESUME_STEP,
                                                        observation=i + 1)))
  time.sleep(35)
row = next((r for r in STORE.rows() if r['run_id'] == run_id), None)
print('claim', run_id, row and row['state'])
assert row is None or row['state'] == 'LOST', 'Jobman did not close the claim'
(P / 'controller-state.before-pause-20261020.json').write_text(state_path.read_text())
STATE.setdefault('history', []).append(attempt)
STATE.pop('attempt')
STATE.pop('wants', None)
STATE.update(phase='PAUSED', reason=REASON, resume_step=RESUME_STEP, resume_checkpoint=CHECKPOINT, paused_at=time.time(),
             last_optimizer_step=max(STATE.get('last_optimizer_step', 0), RESUME_STEP))
tmp = state_path.with_suffix('.tmp')
tmp.write_text(json.dumps(STATE, indent=2))
tmp.replace(state_path)
DB.set_experiment_lifecycle(E, 'PAUSED', note=REASON + ' Controller gemma-grpo-rlzero-beta0-fp32-r2.service stopped and disabled.')
print('PAUSED', E, 'resume step', RESUME_STEP)
