"""One-shot handoff (user 2026-10-15): when the Qwen3.5 GSM8K GRPO run has completed (step 233 durable), resume the
paused Qwen3.5 DeepScaleR GRPO run on the us-east5-a v5p-64 it was paused for on 2026-10-12.

Steps (each idempotent; backups written first):
  1. GSM8K: final W&B sync; Jobman lifecycle -> COMPLETED.
  2. Central recovery config: the v5p-64 capacity reservation goes back to DeepScaleR (as before 2026-10-12).
  3. Control board: east5-v5p64-extra-20260915:0 moves from the GSM8K run to the front of DeepScaleR's assignment
     (capacity holds are never stopped; only the experiment association changes).
  4. DeepScaleR launch-state: resource_id -> the v5p-64 (restage there), `paused` key removed; its supervisor
     (qwen35-grpo-supervisor.service, kept active throughout) resumes from durable step 42.
  5. Jobman lifecycle DeepScaleR PAUSED -> ACTIVE.
Runs as a transient user unit; exits after writing resume-after-gsm8k.result.json.
"""
import json, shutil, subprocess, sys, time
from pathlib import Path

GSM8K_DIR = Path('/home/rebecca/qwen35-4b-gsm8k-grpo-20261012')
GSM8K_CODE = Path('/home/rebecca/repo/sft-rl-code-qwen35-gsm8k/experiments/qwen3.5-4b/gsm8k-grpo')
GSM8K = 'qwen35-4b-base-gsm8k-grpo-20261012'
DS_DIR = Path('/home/rebecca/qwen35-4b-deepscaler-grpo-20261009')
DS = 'qwen35-4b-base-deepscaler-grpo-20261009'
V5P = 'east5-v5p64-extra-20260915:0'
CENTRAL = Path('/home/rebecca/controller/central-recovery-20260920')
BORROWED = GSM8K_DIR / 'v6e32-fallback-borrowed.json'
FINAL_STEP = 233
POLL = 300
STAMP = time.strftime('%Y%m%d-%H%M%S', time.gmtime())


def log(*a):
  print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), *a, flush=True)


def write_json(p, v):
  t = p.with_suffix(p.suffix + '.tmp')
  t.write_text(json.dumps(v, indent=2, default=str))
  t.replace(p)


def gsm8k_done():
  s = json.loads((GSM8K_DIR / 'launch-state.json').read_text())
  return bool(s.get('completed')) and s.get('latest_durable_step') == FINAL_STEP, s


def main():
  while True:
    done, s = gsm8k_done()
    if done:
      break
    log('waiting: GSM8K optimizer_step', s.get('optimizer_step'), 'durable', s.get('latest_durable_step'))
    time.sleep(POLL)
  log('GSM8K completed at', s['completed'], 'durable step', s['latest_durable_step'])
  from jobman.database import Database
  from jobman.board import BoardRegistry, default_registry_path
  from jobman.board_assignments import request_lock
  import yaml
  db = Database()
  result = dict(started_at=time.time(), gsm8k_completed_at=s['completed'], gsm8k_latest_durable=s.get('latest_durable'))

  # 1. GSM8K final W&B sync (best effort) and lifecycle.
  p = subprocess.run(['/usr/bin/python3', 'launch.py', 'sync-wandb'], cwd=GSM8K_CODE,
                     capture_output=True, text=True, timeout=1800)
  result['gsm8k_wandb_sync'] = dict(rc=p.returncode, tail=(p.stdout + p.stderr)[-1500:])
  log('GSM8K wandb sync rc', p.returncode)
  with db.transaction() as c:
    row = c.execute('SELECT lifecycle, note FROM experiment_states WHERE experiment_id=?', (GSM8K,)).fetchone()
  if row and row[0] != 'COMPLETED':
    db.set_experiment_lifecycle(GSM8K, 'COMPLETED', note=(row[1] or '') + f' | Completed: step {FINAL_STEP} durable at '
                                f'{s.get("latest_durable")} (verified by resume-after-gsm8k handoff).')
  log('GSM8K lifecycle COMPLETED')

  # 2. Central reservation back to DeepScaleR.
  cfg_path = CENTRAL / 'config.json'
  cfg = json.loads(cfg_path.read_text())
  res = cfg.get('capacity_reservations', [])
  mine = [r for r in res if r.get('resource_id') == V5P]
  if not (len(mine) == 1 and mine[0]['experiment_id'] == DS):
    shutil.copy2(cfg_path, CENTRAL / f'config.before-deepscaler-resume-{STAMP}.json')
    entry = dict(experiment_id=DS, unit='qwen35-grpo-supervisor.service', resource_id=V5P,
                 note=('User 2026-10-15: Qwen3.5 DeepScaleR GRPO resumes on the us-east5-a v5p-64 after the Qwen3.5 GSM8K '
                       'GRPO run completed (that run had it 2026-10-12..16). Originally (2026-10-09): Qwen3.5 DeepScaleR GRPO.'))
    cfg['capacity_reservations'] = [r for r in res if r.get('resource_id') != V5P] + [entry]
    write_json(cfg_path, cfg)
  result['central_reservation'] = [r for r in cfg['capacity_reservations'] if r.get('resource_id') == V5P]
  log('central reservation ->', DS)

  # 3. Board assignment: move the v5p-64 from GSM8K to the front of DeepScaleR.
  with request_lock(db.root):
    path = default_registry_path(db)
    text = path.read_text()
    data = yaml.safe_load(text)
    exps = {e['id']: e for e in data['experiments']}
    ds_ids = exps[DS].setdefault('assigned_resource_ids', [])
    g_ids = exps[GSM8K].setdefault('assigned_resource_ids', [])
    owners = [e['id'] for e in data['experiments'] if V5P in e.get('assigned_resource_ids', [])]
    assert set(owners) <= {DS, GSM8K}, owners
    # 2026-10-16: DeepScaleR's v6e-32 slots were lent to GSM8K as a fallback; they go back with the v5p-64.
    borrowed = BORROWED.exists() and json.loads(BORROWED.read_text())['deepscaler_assigned_before'] or []
    returning = [r for r in g_ids if r in borrowed]
    if V5P in g_ids or returning or ds_ids[:1] != [V5P]:
      (DS_DIR / f'control-board.before-deepscaler-resume-{STAMP}.yaml').write_text(text)
      exps[GSM8K]['assigned_resource_ids'] = [r for r in g_ids if r != V5P and r not in borrowed]
      exps[DS]['assigned_resource_ids'] = [V5P] + [r for r in borrowed + ds_ids if r != V5P]
      exps[DS]['assigned_resource_ids'] = list(dict.fromkeys(exps[DS]['assigned_resource_ids']))
      BoardRegistry.model_validate(data)
      t = path.with_suffix('.tmp')
      t.write_text(yaml.safe_dump(data, sort_keys=False))
      t.replace(path)
    result['board'] = {DS: exps[DS]['assigned_resource_ids'], GSM8K: exps[GSM8K]['assigned_resource_ids']}
  log('board: v5p-64 assigned to', DS)

  # 4. DeepScaleR launch-state: bind to the v5p-64 (as launch.select_resource does) and unpause.
  ls_path = DS_DIR / 'launch-state.json'
  st = json.loads(ls_path.read_text())
  if st.get('paused') or st.get('resource_id') != V5P:
    shutil.copy2(ls_path, DS_DIR / f'launch-state.before-resume-{STAMP}.json')
    if st.get('resource_id') != V5P:
      st.update(resource_id=V5P, staged_node=None, staged_node_id=None, setup_unit=None)
    st.pop('paused', None)
    st.setdefault('resumes', []).append(dict(at=time.time(), reason='user 2026-10-15: resume after GSM8K GRPO completed',
                                             resource_id=V5P))
    write_json(ls_path, st)
  result['deepscaler_state'] = {k: st.get(k) for k in ('resource_id', 'paused', 'latest_durable_step', 'latest_durable')}
  log('DeepScaleR unpaused on', V5P, 'from durable step', st.get('latest_durable_step'))

  # 5. Lifecycle.
  with db.transaction() as c:
    row = c.execute('SELECT lifecycle, note FROM experiment_states WHERE experiment_id=?', (DS,)).fetchone()
  if not row or row[0] != 'ACTIVE':
    db.set_experiment_lifecycle(DS, 'ACTIVE', note=((row[1] if row else '') or '') + ' | 2026-10-15 user: resumed after the '
                                'Qwen3.5 GSM8K GRPO run completed; us-east5-a v5p-64 reservation and board assignment restored; '
                                f'resumes from durable step {st.get("latest_durable_step")}.')
  log('DeepScaleR lifecycle ACTIVE')
  result['finished_at'] = time.time()
  write_json(DS_DIR / 'resume-after-gsm8k.result.json', result)
  log('handoff done')


if __name__ == '__main__':
  main()
