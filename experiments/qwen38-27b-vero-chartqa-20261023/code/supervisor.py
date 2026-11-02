"""Controller supervisor of qwen38-27b-vero-chartqa-20261023 (user unit qwen38-27b-vero-chartqa.service).

Qwen3.8-27B on ChartQA test (2,500) under the Vero chartqa_reasoning protocol (code/manifest.json), on vLLM-TPU.
User 2026-10-23: "can you try running Qwen3.8-27B vllm on v6e-8 for chartqa"; protocol "Vero600k's ChartQA"; capacity
"Join the east5 pool too"; priority "i want you to prioritize this as top 1" (pool.json: CHARTQA first).

Capacity: at most one us-east5 pool placement (pool protocol of the PostTraining9.8k RLVR controllers, POOL_RUN CHARTQA)
and at most one v6e-8 placement on slots the board reserves for this experiment. A slot is claimed only when READY,
healthy, unclaimed and every host's TPU device files are idle; a failed SSH never counts as idle.

Per placement each host runs an independent engine on its own chips (Vero SHARDED=1 mode; the split env of the RL-Zero
sampling run on multi-host slices). The first placement runs only host 0 on the inspection job (docs 0-7, rendered
prompt kept) until the automatic checks pass; then all hosts take 20-doc jobs. Every collected job is checked (lease,
sha256, indexes), scored with the Vero scorer and kept under results/jobs/. Failures return the job's docs to the queue
and count per TPU instance (node id); retries never stop on a count unless JOBMAN_RETRY_LIMIT is set.
Status: <run-dir>/supervisor-status.json (atomic).
"""
import concurrent.futures
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score  # noqa: E402  pylint: disable=wrong-import-position

MANIFEST_BYTES = (HERE / 'manifest.json').read_bytes()
MANIFEST = json.loads(MANIFEST_BYTES)
MANIFEST_SHA = hashlib.sha256(MANIFEST_BYTES).hexdigest()
EXPERIMENT_ID = MANIFEST['jobman_experiment']
RUN_DIR = Path(MANIFEST['outputs']['run_dir'])
CODE_SHA = hashlib.sha256(b''.join((HERE / n).read_bytes() for n in ('supervisor.py', 'jobman_ops.py', 'score.py', 'runner.py', 'tracked.py',
                                                                     'host_setup.sh')) + MANIFEST_BYTES).hexdigest()[:16]
HOST_BASE = '/home/rebecca/qwen38-chartqa'
PROJECT, REGION, BUCKET = 'vision-mix', 'us-east5', 'rebecca_east5'
SSH_KEY = '/home/rebecca/.ssh/google_compute_engine'
JOBMAN_PY = '/home/rebecca/.venvs/jobman-v4/bin/python'
BOARD = 'http://127.0.0.1:8787/api/snapshot'
UNIT = 'q38cqa'
TICK = 60
# User 2026-10-24: "is it possible to run it on europe v6e-8 instead" -> chose "Add Europe as fallback": europe-west4 slots that no
# other experiment owns, one non-pool placement at a time (us-east5 v6e-8 preferred). Model/dataset come from Hugging Face to
# the host; the compile cache stays in that region's bucket; only SSH control and the collected text cross regions.
REGIONS = {'us-east5': dict(bucket='rebecca_east5', zones=MANIFEST['capacity']['zones'], non_pool=MANIFEST['capacity']['non_pool_accelerators'],
                            unowned_ok=False),
           'europe-west4': dict(bucket='rebecca_europe_west4', zones=['europe-west4-a'], non_pool=['v6e-8', 'v6e-16', 'v6e-32'], unowned_ok=True)}
# v6e-16 (4 hosts x 4 chips) runs the same per-host TP4 engines as the other multi-host slices (topology change, same semantics)
LAYOUTS = dict(MANIFEST['engine']['layouts'], **{'v6e-16': dict(parts=4, chips_per_part=4, tp=4, split=True)})
POOL_ACCS = MANIFEST['capacity']['pool_accelerators']
NONPOOL_ACCS = MANIFEST['capacity']['non_pool_accelerators']
PREFERENCE = ['v5p-64', 'v6e-64', 'v6e-32', 'v5p-32', 'v6e-16', 'v6e-8']


# max_num_seqs per accelerator (user 2026-10-24: "yes, try max_num_seqs 32"): v5p chips have ~95 GB HBM, so 32 concurrent
# sequences; a RESOURCE_EXHAUSTED at a setting disables it for that accelerator and the next listed one is used. Engine
# concurrency only: decoding, budgets and prompts are unchanged.
SEQS = {'v5p-64': [32, 16], 'v5p-32': [32, 16]}


def region_of(zone):
  return zone.rsplit('-', 1)[0]
SPLIT_ENV = dict(TPU_PROCESS_BOUNDS='1,1,1', TPU_CHIPS_PER_PROCESS_BOUNDS='2,2,1', TPU_PROCESS_PORT='8476', TPU_VISIBLE_CHIPS='0,1,2,3',
                 TPU_PROCESS_ADDRESSES='127.0.0.1:8476', CLOUD_TPU_TASK_ID='0')
TOTAL = MANIFEST['dataset']['rows']
INSPECTION = list(range(8))
JOB_DOCS = 20
OUTSTANDING = 2           # jobs queued per host
SETUP_DEADLINE = 3 * 3600
LOAD_DEADLINE = 2 * 3600  # engine load + first compile
JOB_DEADLINE = 4 * 3600
STALE_BEAT = 10 * 60
POOL_SKIP = 600
SLOT_RETRY = 600          # after a failed placement, its slot waits this long

# ------------------------------------------------------------------------------- shared us-east5 pool (2026-10-23)
POOL_DIR = Path('/home/rebecca/grpo-gsm8k-20260912/pt98k-rlvr-20261020')
POOL_FILE = POOL_DIR / 'pool.json'
POOL_RUN = 'CHARTQA'
POOL_FRESH = 1800


def pool():
  return json.loads(POOL_FILE.read_text())


def pool_member():
  try:
    p = pool()
  except (OSError, ValueError):
    return False
  r = (p.get('runs') or {}).get(POOL_RUN) or {}
  return r.get('experiment') == EXPERIMENT_ID and POOL_RUN in (p.get('priority') or [])


class pool_lock:

  def __enter__(self):
    self.f = (POOL_DIR / 'pool.lock').open('a')
    fcntl.flock(self.f, fcntl.LOCK_EX)
    return self

  def __exit__(self, *exc):
    fcntl.flock(self.f, fcntl.LOCK_UN)
    self.f.close()


def write_intent(**kw):
  d = POOL_DIR / 'pool-state'
  d.mkdir(exist_ok=True)
  rec = dict(run=POOL_RUN, experiment=EXPERIMENT_ID, at=time.time(), waiting=False, placed=False, target=None, usable=[], skip=[])
  rec.update(kw)
  t = d / (POOL_RUN + '.json.tmp')
  t.write_text(json.dumps(rec, indent=1))
  t.replace(d / (POOL_RUN + '.json'))
  return rec


def read_intents():
  out = {}
  for p in (POOL_DIR / 'pool-state').glob('*.json'):
    try:
      out[p.stem] = json.loads(p.read_text())
    except (OSError, ValueError):
      pass
  return out


def units_alive():
  out = set()
  for r, x in pool()['runs'].items():
    try:
      state = subprocess.run(['systemctl', '--user', 'show', '-p', 'ActiveState', '--value', x['unit']], capture_output=True, text=True,
                             timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
      state = ''
    if state not in ('inactive', 'failed'):
      out.add(r)
  return out


# --- verbatim from /home/rebecca/grpo-gsm8k-20260912/pt98k-sft309-rlvr-beta0-20261020/controller.py (compressed style kept)
def pool_choice(run,priority,intents,ready,now,alive,fresh=POOL_FRESH):
 live={r:x for r,x in intents.items() if r!=run and r in alive and now-float(x.get('at',0))<fresh}
 taken={x.get('target') for x in live.values() if x.get('target')}
 avail=[(rid,acc) for rid,acc in ready if rid not in taken]
 for h in priority[:priority.index(run)]:
  x=live.get(h)
  if not x or not x.get('waiting'):continue
  if x.get('target'):return None
  usable,skip=set(x.get('usable') or []),set(x.get('skip') or [])
  if any(acc in usable and rid not in skip for rid,acc in avail):return None
 me=intents.get(run) or {}
 usable,skip=set(me.get('usable') or []),set(me.get('skip') or [])
 return next((rid for rid,acc in avail if acc in usable and rid not in skip),None)
# --- end verbatim


# ------------------------------------------------------------------------------------------------------ utilities
def atomic(path, value):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(f'.{path.name}.tmp')
  tmp.write_text(json.dumps(value, indent=1, default=str, ensure_ascii=False))
  tmp.replace(path)


def log(msg):
  print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + ' ' + msg, flush=True)


def jobman(op, **q):
  p = subprocess.run([JOBMAN_PY, str(HERE / 'jobman_ops.py')], input=json.dumps(dict(q, op=op)), capture_output=True, text=True, timeout=180)
  if p.returncode:
    raise RuntimeError(f'jobman {op} failed: {p.stderr[-1200:]}')
  return json.loads(p.stdout.strip().splitlines()[-1])


def gcloud_json(args, timeout=90):
  p = subprocess.run(['gcloud', *args, f'--project={PROJECT}', '--format=json'], capture_output=True, text=True, timeout=timeout)
  return p.returncode, (json.loads(p.stdout) if p.returncode == 0 and p.stdout.strip() else p.stderr)


def describe(tpu_name, zone):
  rc, out = gcloud_json(['compute', 'tpus', 'tpu-vm', 'describe', tpu_name, f'--zone={zone}'])
  if rc == 0:
    return out
  if 'NOT_FOUND' in out:
    return None
  raise RuntimeError(f'describe {tpu_name}: {out[-400:]}')


def ssh(p, command, worker, timeout=300, stdin=None, check=True):
  cmd = ['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', p['tpu_name'], f'--project={PROJECT}', f'--zone={p["zone"]}', f'--worker={worker}',
         f'--ssh-key-file={SSH_KEY}', '--quiet', f'--command={command}']
  r = subprocess.run(cmd, capture_output=True, text=stdin is None or isinstance(stdin, str), timeout=timeout, input=stdin)
  if check and r.returncode:
    raise RuntimeError(f'ssh {p["tpu_name"]} worker {worker} rc={r.returncode}: {str(r.stderr)[-800:]}')
  return r


def per_host(p, fn, hosts=None):
  hs = list(range(p['hosts'])) if hosts is None else list(hosts)
  if not hs:
    return []
  with concurrent.futures.ThreadPoolExecutor(len(hs)) as ex:
    return list(ex.map(fn, hs))


def put(p, path, data, worker):
  command = f'mkdir -p {shlex.quote(str(Path(path).parent))} && cat > {shlex.quote(path)}.tmp && mv {shlex.quote(path)}.tmp {shlex.quote(path)}'
  ssh(p, command, worker, timeout=120, stdin=data)


def devices_idle(p):
  code = ('d=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); '
          'if sudo -n fuser $d >/dev/null 2>&1; then echo BUSY; else echo IDLE; fi')
  return per_host(p, lambda w: ssh(p, code, w, timeout=120).stdout.strip().splitlines()[-1])


def systemd_run(unit, command, env, log_path, workdir):
  setenv = ' '.join('--setenv=' + shlex.quote(f'{k}={v}') for k, v in env.items())
  return (f'sudo -n systemctl reset-failed {unit} 2>/dev/null; '
          f'sudo -n systemd-run --uid=rebecca --collect --unit={unit} --property=WorkingDirectory={workdir} '
          f'--property=LimitMEMLOCK=infinity --property=LimitNOFILE=1048576 '
          f'--property=StandardOutput=append:{log_path} --property=StandardError=append:{log_path} {setenv} '
          + ' '.join(shlex.quote(c) for c in command) + f' && echo {unit}')


def bundle():
  """The staged code: runner, tracked wrapper, host setup and the manifest. Keyed by their bytes."""
  names = ('runner.py', 'tracked.py', 'host_setup.sh', 'manifest.json')
  key = hashlib.sha256(b''.join((HERE / n).read_bytes() for n in names)).hexdigest()[:16]
  path = RUN_DIR / 'tmp' / f'bundle-{key}.tar'
  if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as tar:
      for n in names:
        tar.add(HERE / n, arcname=n)
    path.write_bytes(buf.getvalue())
  return dict(key=key, tar=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


# ------------------------------------------------------------------------------------------------------ supervisor
class Supervisor:

  def __init__(self):
    self.state_path = RUN_DIR / 'supervisor-state.json'
    self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
    for k, v in dict(placements={}, node_failures={}, done_jobs={}, pool_skip={}, slot_wait={}, inspection={}, validated={}, wandb={}).items():
      self.state.setdefault(k, v)
    self.key = {json.loads(x)['index']: json.loads(x) for x in (HERE / 'answer_key.jsonl').read_text().splitlines()}
    assert len(self.key) == TOTAL
    self.bundle = bundle()
    self.board_cache = (0, None)
    self.lifecycle = None
    self.pool_note = None
    self.verdicts = {}
    self.rows = {}
    for f in sorted((RUN_DIR / 'results' / 'jobs').glob('*.jsonl')):
      for line in f.read_text().splitlines():
        r = json.loads(line)
        r['score'] = score.score_row(r)  # rescored on load: the scorer may gain metrics (lenient, 2026-10-24); generations never change
        self.rows[r['index']] = r
    self.wb = None

  def save(self):
    atomic(self.state_path, self.state)

  # ------------------------------------------------------------------------------------------------- work model
  def placements(self):
    return [p for p in self.state['placements'].values() if p['phase'] != 'CLOSED']

  def live(self):
    """Placements that hold or may take work (a CLOSING one only waits for Jobman to close its claim)."""
    return [p for p in self.placements() if p['phase'] != 'CLOSING']

  def outstanding(self):
    out = set()
    for p in self.placements():
      for part in p['parts'].values():
        for j in part['jobs'].values():
          out.update(j['indexes'])
    return out

  def pending(self):
    busy = self.outstanding()
    return [i for i in range(TOTAL) if i not in self.rows and i not in busy]

  def inspection_passed(self):
    return bool(self.state['inspection'].get('passed'))

  def next_job(self):
    todo = self.pending()
    if not self.inspection_passed():
      todo = [i for i in todo if i in INSPECTION]
      if not todo or any(i in self.outstanding() for i in INSPECTION):
        return None
      return dict(job_id='inspect-d0000-0007', indexes=todo, lease=uuid.uuid4().hex[:12], keep_prompt=True)
    if not todo:
      return None
    idx = todo[:JOB_DOCS]
    return dict(job_id=f'd{idx[0]:04d}-n{len(idx)}', indexes=idx, lease=uuid.uuid4().hex[:12], keep_prompt=False)

  # ------------------------------------------------------------------------------------------------- capacity
  def board(self):
    if time.time() - self.board_cache[0] > 100:
      with urllib.request.urlopen(BOARD, timeout=25) as r:
        self.board_cache = (time.time(), json.load(r)['resources'])
    return self.board_cache[1]

  def live_nodes(self, rows):
    nodes = {}
    for z in [z for r in REGIONS.values() for z in r['zones']]:
      rc, out = gcloud_json(['compute', 'tpus', 'tpu-vm', 'list', f'--zone={z}'], timeout=120)
      if rc:
        self.state['list_error'] = dict(at=time.time(), zone=z, error=str(out)[-300:])
        continue
      for n in out:
        nodes[n['name'].split('/')[-1]] = n
    idents = jobman('identities', resource_ids=[r['resource_id'] for r in rows]) if rows else {}
    live = {}
    for r in rows:
      ident = idents.get(r['resource_id']) or {}
      n = nodes.get(ident.get('tpu_name') or '')
      acc = r['accelerator']
      hosts = LAYOUTS[acc]['parts'] if not LAYOUTS[acc]['split'] else LAYOUTS[acc]['parts']
      if (n and 'rebecca' in n['name'].split('/')[-1] and n.get('state') == 'READY' and n.get('health') in (None, 'HEALTHY')
          and n.get('acceleratorType') == acc and len(n.get('networkEndpoints', [])) == hosts):
        live[r['resource_id']] = n
    return live

  def probe_slot(self, rid, acc, central, allowed):
    """(ident, node_id) when the slot may be used now; else the reason."""
    try:
      ident = jobman('identity', resource_id=rid)
      if not ident or region_of(ident.get('zone', '')) not in REGIONS or ident.get('accelerator') != acc:
        return f'identity {ident}'
      held = central.get(ident['tpu_name'])
      if held and held not in allowed:
        return f'central reservation for {held}'
      d = describe(ident['tpu_name'], ident['zone'])
      hosts = LAYOUTS[acc]['parts']
      if not d or d.get('state') != 'READY' or d.get('health') not in (None, 'HEALTHY') or len(d.get('networkEndpoints', [])) != hosts:
        return f'{(d or {}).get("state")} {(d or {}).get("health")} hosts={len((d or {}).get("networkEndpoints", []))}'
      node_id = str(d['id'])
      limit = os.environ.get('JOBMAN_RETRY_LIMIT')
      if limit and self.state['node_failures'].get(node_id, {}).get('count', 0) >= int(limit):
        return f'JOBMAN_RETRY_LIMIT reached on instance {node_id}'
      idle = devices_idle(dict(tpu_name=ident['tpu_name'], zone=ident['zone'], hosts=hosts))
      if idle != ['IDLE'] * hosts:
        return f'chips not idle: {idle}'
    except Exception as e:  # pylint: disable=broad-except
      return f'probe failed: {str(e)[-200:]}'
    return ident, node_id

  def capacity(self):
    if self.lifecycle != 'ACTIVE' or not self.pending():
      self.publish_idle_intent('no pending docs' if self.lifecycle == 'ACTIVE' else f'lifecycle {self.lifecycle}')
      return
    if not self.inspection_passed() and self.live():
      self.publish_idle_intent('inspection job running on the first placement')
      return
    claims = {r['resource_id']: r['experiment_id'] for r in jobman('active_claims')}
    central = jobman('central_reservations')
    members = pool()['members'] if pool_member() else []
    pool_exps = {r['experiment'] for r in pool()['runs'].values()} if pool_member() else set()
    def eligible(r):
      reg = REGIONS.get(r.get('region'))
      if not reg or r.get('accelerator') not in LAYOUTS or 'rebecca' not in (r.get('tpu_name') or ''):
        return False
      if r['resource_id'] in members:
        return True
      if r['accelerator'] not in reg['non_pool']:
        return False
      owner, assigned = (r.get('reservation') or {}).get('experiment_id'), r.get('assigned_experiment_id')
      if owner == EXPERIMENT_ID:
        return True
      return reg['unowned_ok'] and owner is None and assigned in (None, EXPERIMENT_ID)  # never another experiment's slot
    rows = [r for r in self.board() if eligible(r)]
    rows.sort(key=lambda r: (r.get('region') != REGION, PREFERENCE.index(r['accelerator']), r['resource_id']))
    live = self.live_nodes(rows)
    now = time.time()
    self.state['slot_wait'] = {k: v for k, v in self.state['slot_wait'].items() if v > now}
    if self.pool_step(rows, live, claims, central, members, pool_exps):
      return
    # non-pool: one v6e-8 placement at a time
    if any(not p['pool'] for p in self.live()):
      return
    for r in rows:
      rid, acc = r['resource_id'], r['accelerator']
      if rid in members:
        continue
      if rid not in live:
        self.verdicts[rid] = 'no READY healthy node for its Jobman identity'
        continue
      if rid in claims:
        self.verdicts[rid] = f'claimed by {claims[rid]}'
        continue
      if rid in self.state['slot_wait']:
        self.verdicts[rid] = 'waiting after a failed placement'
        continue
      got = self.probe_slot(rid, acc, central, {EXPERIMENT_ID})
      if isinstance(got, str):
        self.verdicts[rid] = got
        continue
      self.claim(rid, *got, acc, pool_slot=False, pool_exps=[])
      self.verdicts[rid] = 'CLAIMED'
      return

  def publish_idle_intent(self, why):
    if pool_member():
      held = next((p for p in self.live() if p['pool']), None)
      with pool_lock():
        if held:
          write_intent(placed=True, target=held['resource_id'], run_id=held['claim']['run_id'], skip=sorted(self.state['pool_skip']))
        else:
          write_intent(waiting=False, skip=sorted(self.state['pool_skip']))
    self.pool_note = ('placed; ' if any(p['pool'] for p in self.live()) else 'not waiting: ') + why

  def pool_step(self, rows, live, claims, central, members, pool_exps):
    if not pool_member():
      self.pool_note = 'not listed in pool.json: non-pool slots only'
      return False
    now = time.time()
    self.state['pool_skip'] = {k: v for k, v in self.state['pool_skip'].items() if v > now}
    skip = set(self.state['pool_skip']) | set(self.state['slot_wait'])
    held = next((p for p in self.live() if p['pool']), None)
    if held:
      with pool_lock():
        write_intent(placed=True, target=held['resource_id'], run_id=held['claim']['run_id'], skip=sorted(skip))
      self.pool_note = f'placed on {held["resource_id"]}'
      return False
    usable = list(POOL_ACCS)
    ready = [(r['resource_id'], r['accelerator']) for r in rows if r['resource_id'] in members and r['resource_id'] in live
             and r['resource_id'] not in claims]
    with pool_lock():
      write_intent(waiting=True, usable=usable, skip=sorted(skip))
      choice = pool_choice(POOL_RUN, pool()['priority'], read_intents(), ready, now, units_alive())
      if choice:
        write_intent(waiting=True, usable=usable, skip=sorted(skip), target=choice)
    if not choice:
      self.pool_note = f'waiting for a free pool slot ({len(ready)} READY unclaimed)'
      return False
    acc = next(a for r_, a in ready if r_ == choice)
    got = self.probe_slot(choice, acc, central, pool_exps | {EXPERIMENT_ID})
    if isinstance(got, str):
      self.verdicts[choice] = f'pool slot not launchable: {got}'
      self.state['pool_skip'][choice] = time.time() + POOL_SKIP
      with pool_lock():
        write_intent(waiting=True, usable=usable, skip=sorted(set(self.state['pool_skip']) | set(self.state['slot_wait'])))
      self.pool_note = f'pool slot {choice} skipped: {got[:160]}'
      return False
    try:
      self.claim(choice, *got, acc, pool_slot=True, pool_exps=sorted(pool_exps))
    except Exception as e:  # pylint: disable=broad-except
      self.verdicts[choice] = f'pool claim failed: {str(e)[-200:]}'
      self.state['pool_skip'][choice] = time.time() + POOL_SKIP
      with pool_lock():
        write_intent(waiting=True, usable=usable, skip=sorted(self.state['pool_skip']))
      return False
    p = next(p for p in self.live() if p['pool'])
    with pool_lock():
      write_intent(placed=True, target=choice, run_id=p['claim']['run_id'], skip=sorted(self.state['pool_skip']))
    self.verdicts[choice] = 'CLAIMED (pool)'
    self.pool_note = f'claimed pool slot {choice}'
    return True

  def claim(self, rid, ident, node_id, acc, pool_slot, pool_exps):
    session = uuid.uuid4().hex[:12]
    c = jobman('claim', experiment=EXPERIMENT_ID, shard=f'placement-{session}', resource_id=rid, tpu_name=ident['tpu_name'], pool_experiments=pool_exps)
    lay = LAYOUTS[acc]
    p = dict(session=session, resource_id=rid, tpu_name=ident['tpu_name'], zone=ident['zone'], node_id=node_id, accelerator=acc,
             hosts=lay['parts'], tp=lay['tp'], split=lay['split'], pool=pool_slot, claim=c, claimed_at=time.time(), phase='STAGING',
             run=f'{HOST_BASE}/run/{session}', progress_at=None,
             parts={str(k): dict(k=k, phase='WAITING', jobs={}, next_seq=0, started_at=None, restarts=0) for k in range(lay['parts'])})
    self.state['placements'][session] = p
    self.state['node_failures'].setdefault(node_id, dict(count=0, history=[], tpu_name=ident['tpu_name']))
    self.save()
    log(f'claimed {ident["tpu_name"]} ({acc}, node {node_id}{", pool" if pool_slot else ""}): session {session} run {c["run_id"][:12]}')
    self.observe(p, 'RUNNING', phase='STAGING')

  # ------------------------------------------------------------------------------------------ placement steps
  def observe(self, p, state_name, uri=None, checksum=None, **detail):
    d = dict(detail, session=p['session'], accelerator=p['accelerator'], tpu=p['tpu_name'], node_id=p['node_id'], manifest_sha256=MANIFEST_SHA,
             tracking=dict(host_log=f'{p["run"]}/p<k>/eval.log', host_status=f'{p["run"]}/p<k>/tracked-status.json',
                           supervisor_status=str(RUN_DIR / 'supervisor-status.json'), wandb=self.state['wandb'].get('url')))
    return jobman('observe', token=p['claim']['claim_token'], state=state_name, detail=d, uri=uri, checksum=checksum)

  def stage(self, p):
    b = self.bundle
    src = f'{HOST_BASE}/src/{b["key"]}'
    have = per_host(p, lambda w: ssh(p, f'test -f {src}/.staged && echo STAGED || echo NONE', w, timeout=120).stdout.strip().splitlines()[-1])
    if any(h == 'NONE' for h in have):
      remote = f'/tmp/{UNIT}-bundle-{b["key"]}.tar'
      subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', b['tar'], f'{p["tpu_name"]}:{remote}', f'--project={PROJECT}', f'--zone={p["zone"]}',
                      '--worker=all', f'--ssh-key-file={SSH_KEY}', '--quiet'], check=True, capture_output=True, timeout=1800)
      unpack = (f'set -e; test "$(sha256sum {remote} | cut -c1-64)" = {b["sha256"]}; mkdir -p {src} {HOST_BASE}/run; '
                f'tar -xf {remote} -C {src}; rm -f {remote}; touch {src}/.staged; echo STAGED')
      per_host(p, lambda w: ssh(p, unpack, w, timeout=600))
    unit = f'{UNIT}-setup-{b["key"][:8]}'
    log_path = f'{HOST_BASE}/runtime/setup-{b["key"]}.log'
    start = (f'mkdir -p {HOST_BASE}/runtime; test -f {HOST_BASE}/runtime/setup-{b["key"]}.json && echo READY && exit 0; '
             f'systemctl is-active --quiet {unit} && echo RUNNING && exit 0; '
             + systemd_run(unit, ['bash', f'{src}/host_setup.sh'], dict(SRC=src, HOST_BASE=HOST_BASE, SETUP_KEY=b['key'], HOME='/home/rebecca'),
                           log_path, src))
    per_host(p, lambda w: ssh(p, start, w, timeout=180))
    p.update(src=src, setup_unit=unit, bundle_key=b['key'], setup_started=time.time(), phase='SETUP')

  def setup_status(self, p):
    key = p['bundle_key']
    probe = (f'if test -f {HOST_BASE}/runtime/setup-{key}.json; then echo READY; elif systemctl is-active --quiet {p["setup_unit"]}; then '
             f'echo "RUNNING $(grep -o "SETUP_PHASE=[a-z_]*" {HOST_BASE}/runtime/setup-{key}.log | tail -1)"; else echo STOPPED; '
             f'tail -n 15 {HOST_BASE}/runtime/setup-{key}.log; fi')
    return per_host(p, lambda w: ssh(p, probe, w, timeout=120, check=False).stdout.strip())

  def task(self, p, k):
    m = MANIFEST
    return dict(root=f'{p["run"]}/p{k}', worker=k, session=p['session'], model_dir=f'{HOST_BASE}/models/{m["model"]["local_name"]}',
                dataset_parquet=f'{HOST_BASE}/data/{m["dataset"]["revision"]}/{m["dataset"]["file"]}', dataset_sha256=m['dataset']['sha256'],
                dataset_rows=TOTAL, pre_prompt=m['protocol']['pre_prompt'], post_prompt=m['protocol']['post_prompt'], tensor_parallel_size=p['tp'],
                engine=dict(max_model_len=m['engine']['max_model_len'], max_num_batched_tokens=m['engine']['max_num_batched_tokens'],
                            max_num_seqs=p['parts'][str(k)].get('max_num_seqs', m['engine']['max_num_seqs']), hbm_utilization=m['engine']['hbm_utilization'], seed=m['engine']['seed']),
                sampling=dict(max_new_tokens=m['decoding']['max_new_tokens'], temperature=m['decoding']['temperature'], top_p=m['decoding']['top_p'],
                              top_k=m['decoding']['top_k'], presence_penalty=m['decoding']['presence_penalty']), manifest_sha256=MANIFEST_SHA)

  def seqs_for(self, acc):
    bad = set(self.state.setdefault('seqs_disabled', {}).get(acc, []))
    return next((x for x in SEQS.get(acc, [MANIFEST['engine']['max_num_seqs']]) if x not in bad), MANIFEST['engine']['max_num_seqs'])

  def cache_tag(self, p, k):
    seqs = p['parts'][str(k)].get('max_num_seqs', MANIFEST['engine']['max_num_seqs'])
    return f'{p["bundle_key"]}-{p["accelerator"]}' + ('' if seqs == MANIFEST['engine']['max_num_seqs'] else f'-s{seqs}')

  def cache_uri(self, p, k):
    """One create-once object per (staged code, accelerator layout) in the us-east5 bucket: the engine's XLA compile cache, so a
    replacement slice skips the ~30 min precompile (JAX keys entries by HLO/options/topology: a mismatch is only a miss)."""
    bucket = REGIONS[region_of(p['zone'])]['bucket']  # the slice's own region: never a cross-region object
    return f'gs://{bucket}/evals/{EXPERIMENT_ID}/{MANIFEST_SHA[:12]}/xla-cache/{self.cache_tag(p, k)}.tar'

  def cache_dir(self, p, k):
    return f'{HOST_BASE}/xla-cache/{self.cache_tag(p, k)}'

  def publish_cache(self, p, k):
    """After host k's engine is READY: tar its compile cache and create the bucket object once (same region; no overwrite)."""
    tag = self.cache_tag(p, k)
    if self.state.setdefault('cache_published', {}).get(tag):
      return
    d, uri, tar = self.cache_dir(p, k), self.cache_uri(p, k), f'/tmp/{UNIT}-xla-cache.tar'
    cmd = (f'set -e; test -n "$(ls -A {d})"; tar -cf {tar} -C {d} .; '
           f'gcloud storage cp --if-generation-match=0 {tar} {uri} >/dev/null 2>&1 || gcloud storage objects describe {uri} >/dev/null; '
           f'du -sh {tar} | cut -f1; rm -f {tar}')
    r = ssh(p, cmd, k, timeout=900, check=False)
    if r.returncode == 0:
      self.state['cache_published'][tag] = dict(at=time.time(), uri=uri, size=r.stdout.strip()[-20:])
      log(f'{p["session"]} host {k}: compile cache published to {uri} ({r.stdout.strip()[-20:]})')
    else:
      p['cache_publish_error'] = str(r.stderr)[-300:]

  def unit_name(self, p, k):
    return f'{UNIT}-{p["session"]}-p{k}'

  def start_part(self, p, k):
    part = p['parts'][str(k)]
    root = f'{p["run"]}/p{k}'
    idle = ssh(p, 'd=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); if sudo -n fuser $d >/dev/null 2>&1; then echo BUSY; else echo IDLE; fi',
               k, timeout=120).stdout.strip().splitlines()[-1]
    if idle != 'IDLE':
      raise RuntimeError(f'host {k} chips not idle at start')
    py = f'{HOST_BASE}/runtime/venv-{p["bundle_key"]}/bin/python'
    part['max_num_seqs'] = self.seqs_for(p['accelerator'])
    put(p, f'{root}/task.json', json.dumps(self.task(p, k)), k)
    prep = (f'd=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); '
            f'if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $d >/dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi; '
            f'mkdir -p {root}/jobs {root}/out {self.cache_dir(p, k)}; rm -f {root}/jobs/STOP; '
            f'if test -z "$(ls -A {self.cache_dir(p, k)})"; then (gcloud storage cp {self.cache_uri(p, k)} /tmp/{UNIT}-xc.tar >/dev/null 2>&1 && '
            f'tar -xf /tmp/{UNIT}-xc.tar -C {self.cache_dir(p, k)} && echo CACHE_RESTORED) || echo CACHE_COLD; rm -f /tmp/{UNIT}-xc.tar; fi; ')
    cmd = [py, f'{p["src"]}/tracked.py', '--log', f'{root}/eval.log', '--status', f'{root}/tracked-status.json', '--progress', f'{root}/progress.json',
           '--run-id', p['claim']['run_id'], '--experiment', EXPERIMENT_ID, '--worker', str(k), '--', py, '-u', f'{p["src"]}/runner.py']
    env = dict(HOME='/home/rebecca', PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               VLLM_ENABLE_V1_MULTIPROCESSING='0', VLLM_XLA_CACHE_PATH=self.cache_dir(p, k), EVAL_TASK=f'{root}/task.json', **(SPLIT_ENV if p['split'] else {}))
    ssh(p, prep + systemd_run(self.unit_name(p, k), cmd, env, f'{root}/unit.log', p['run']), k, timeout=180)
    part.update(phase='STARTING', started_at=time.time(), jobs={}, beat_at=time.time())
    log(f'{p["session"]} host {k}: runner started (max_num_seqs {part["max_num_seqs"]})')

  def poll_part(self, p, k):
    root = f'{p["run"]}/p{k}'
    code = ('import json,pathlib,subprocess,sys;r=pathlib.Path(sys.argv[1]);u=sys.argv[2];out={}\n'
            'for k,n in (("tracked","tracked-status.json"),("progress","progress.json")):\n'
            ' f=r/n\n'
            ' try:out[k]=json.loads(f.read_text()) if f.exists() else None\n'
            ' except ValueError:out[k]=None\n'
            'out["summaries"]={x.stem:json.loads(x.read_text()) for x in sorted((r/"out").glob("*.json"))} if (r/"out").exists() else {}\n'
            'out["active"]=subprocess.run(["systemctl","is-active","--quiet",u]).returncode==0\n'
            'e=r/"eval.log"\n'
            'out["tail"]=e.read_bytes()[-6000:].decode("utf-8","replace") if e.exists() else ""\n'
            'print(json.dumps(out))')
    try:
      r = ssh(p, f'python3 -c {shlex.quote(code)} {root} {self.unit_name(p, k)}', k, timeout=120, check=False)
    except subprocess.TimeoutExpired:
      return dict(ssh_error='poll timed out after 120 s (never evidence about the runner)')
    try:
      return json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
      return dict(ssh_error=(str(r.stderr) or str(r.stdout))[-300:])

  def dispatch(self, p, k):
    part = p['parts'][str(k)]
    while len(part['jobs']) < (1 if not self.inspection_passed() else OUTSTANDING):
      job = self.next_job()
      if job is None:
        return
      seq = f'{part["next_seq"]:04d}'
      put(p, f'{p["run"]}/p{k}/jobs/{seq}.json', json.dumps(job), k)
      part['jobs'][seq] = dict(job, dispatched_at=time.time())
      part['next_seq'] += 1
      self.save()

  def collect(self, p, k, seq, summary):
    part = p['parts'][str(k)]
    job = part['jobs'][seq]
    if summary['lease'] != job['lease']:
      raise RuntimeError(f'lease mismatch on {job["job_id"]}')
    r = ssh(p, f'cat {p["run"]}/p{k}/out/{seq}.jsonl', k, timeout=300, stdin=b'', check=False)
    if r.returncode:
      return False
    body = r.stdout
    if hashlib.sha256(body).hexdigest() != summary['sha256']:
      raise RuntimeError(f'collected bytes of {job["job_id"]} differ from the host summary')
    rows = [json.loads(x) for x in body.decode().splitlines()]
    assert [x['index'] for x in rows] == job['indexes'], 'indexes differ from the job'
    for x in rows:
      want = self.key[x['index']]
      assert (x['question'], x['answer'], x['type']) == (want['question'], want['answer'], want['type']), f'doc {x["index"]} differs from the answer key'
      x['score'] = score.score_row(x)
      x.update(session=p['session'], accelerator=p['accelerator'], host=k, job_id=job['job_id'], manifest_sha256=MANIFEST_SHA)
    out = RUN_DIR / 'results' / 'jobs' / f'{job["job_id"]}-{job["lease"]}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name('.' + out.name + '.tmp')
    tmp.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows))
    tmp.replace(out)
    for x in rows:
      self.rows[x['index']] = x
    del part['jobs'][seq]
    self.state['done_jobs'][job['job_id'] + '-' + job['lease']] = dict(at=time.time(), session=p['session'], host=k, rows=len(rows),
                                                                         seconds=summary.get('seconds'), tokens=summary.get('generated_tokens'))
    p['progress_at'] = time.time()
    self.state['node_failures'][p['node_id']]['count'] = 0  # measured progress resets the per-instance count
    self.state['validated'][p['accelerator']] = True
    self.save()
    log(f'{p["session"]} host {k}: collected {job["job_id"]} ({len(rows)} docs, {summary.get("seconds", 0):.0f}s, '
        f'{summary.get("generated_tokens")} tokens); {len(self.rows)}/{TOTAL} done')
    if job.get('keep_prompt'):
      self.inspect(rows)
    self.wandb_log()
    return True

  def inspect(self, rows):
    """Automatic checks on the inspection job; the record (rendered prompt, responses, extraction, scores) is for review."""
    agg = score.aggregate(rows)
    checks = dict(all_nonempty=all((x['response'] or '').strip() for x in rows), truncated_at_most_2=agg['truncated'] <= 2,
                  think_closed_6_of_8=len(rows) - agg['think_unclosed'] >= 6, extraction_6_of_8=len(rows) - agg['empty_extraction'] >= 6,
                  completion_only=all(not (x['response'] or '').lstrip().startswith('<|im_start|>') for x in rows))
    rec = dict(at=time.time(), passed=all(checks.values()), checks=checks, aggregate=agg, rendered_prompt_0=rows[0].get('rendered_prompt'),
               rows=[dict(index=x['index'], question=x['question'], answer=x['answer'], pred=x['score']['pred'], correct=x['score']['correct'],
                          finish_reason=x['finish_reason'], completion_tokens=x['completion_tokens'], prompt_tokens=x['prompt_tokens'],
                          response_head=(x['response'] or '')[:1500], response_tail=(x['response'] or '')[-1500:]) for x in rows])
    atomic(RUN_DIR / 'results' / 'inspection.json', rec)
    self.state['inspection'] = dict(passed=rec['passed'], at=rec['at'], checks=checks)
    if not rec['passed']:
      # the 8 docs are kept, but production waits; a new manifest/code fix is needed before more jobs
      self.state['inspection']['blocker'] = f'inspection checks failed: {checks}'
    self.save()
    log(f'inspection {"PASSED" if rec["passed"] else "FAILED"}: {checks} {agg}')

  def fail_part(self, p, k, reason):
    part = p['parts'][str(k)]
    dest = RUN_DIR / 'failures' / f'{p["session"]}-p{k}-{int(time.time())}'
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'reason.txt').write_text(reason)
    try:
      r = ssh(p, f'tail -c 200000 {p["run"]}/p{k}/eval.log; echo; tail -c 20000 {p["run"]}/p{k}/unit.log', k, timeout=120, check=False)
      (dest / 'log.txt').write_text(str(r.stdout))
      tail = str(r.stdout)[-1500:]
    except Exception as e:  # pylint: disable=broad-except
      tail = f'log collection failed: {e}'
    ssh(p, f'sudo -n systemctl stop {self.unit_name(p, k)} 2>/dev/null; true', k, timeout=120, check=False)
    returned = sorted(i for j in part['jobs'].values() for i in j['indexes'])
    # drop the host's queued job files so a restarted runner does not run stale leases
    ssh(p, f'rm -f {p["run"]}/p{k}/jobs/*.json', k, timeout=60, check=False)
    seqs = part.get('max_num_seqs', MANIFEST['engine']['max_num_seqs'])
    if 'RESOURCE_EXHAUSTED' in tail and seqs != MANIFEST['engine']['max_num_seqs']:
      self.state.setdefault('seqs_disabled', {}).setdefault(p['accelerator'], []).append(seqs)
      log(f'{p["accelerator"]}: max_num_seqs {seqs} ran out of memory; next start uses {self.seqs_for(p["accelerator"])}')
    part.update(jobs={}, phase='FAILED', failed_at=time.time(), failure=reason[:500], logs=str(dest))
    f = self.state['node_failures'][p['node_id']]
    f['count'] += 1
    f['history'] = (f['history'] + [dict(at=time.time(), session=p['session'], host=k, reason=reason[:400], logs=str(dest))])[-30:]
    self.save()
    log(f'{p["session"]} host {k} failed ({f["count"]} without progress on node {p["node_id"]}): {reason[:300]}; '
        f'{len(returned)} docs back to the queue; log tail: {tail[-600:]!r}')

  def close(self, p, reason, uri=None, checksum=None):
    for k in range(p['hosts']):
      try:
        ssh(p, f'touch {p["run"]}/p{k}/jobs/STOP 2>/dev/null; sudo -n systemctl stop {self.unit_name(p, k)} 2>/dev/null; '
               f'sudo -n systemctl stop {p.get("setup_unit", "none")} 2>/dev/null; true', k, timeout=120, check=False)
      except Exception:  # pylint: disable=broad-except
        pass
    p.update(phase='CLOSING', close_reason=reason, closing_since=time.time())
    for part in p['parts'].values():
      part['jobs'] = {}
    if uri:
      p.update(close_uri=uri, close_checksum=checksum)
    self.save()
    self.close_step(p)

  def close_step(self, p):
    try:
      if p.get('close_uri'):
        r = self.observe(p, 'SUCCEEDED', uri=p['close_uri'], checksum=p['close_checksum'], phase='DRAINED')
      else:
        r = self.observe(p, 'ABSENT', phase='CLOSING', reason=p.get('close_reason'))
    except Exception as e:  # pylint: disable=broad-except
      p['close_error'] = str(e)[-300:]
      return
    if r.get('state') in ('LOST', 'SUCCEEDED', 'CLOSED', 'ABSENT'):
      p.update(phase='CLOSED', closed_at=time.time())
      log(f'placement {p["session"]} closed ({r.get("state")}): {p.get("close_reason")}')
      if p['pool'] and pool_member():
        with pool_lock():
          write_intent(waiting=False, skip=sorted(self.state['pool_skip']))
    self.save()

  def fail_placement(self, p, reason):
    f = self.state['node_failures'][p['node_id']]
    if not reason.startswith('slice gone'):
      f['count'] += 1
    f['history'] = (f['history'] + [dict(at=time.time(), session=p['session'], reason=reason[:400])])[-30:]
    if p['pool']:
      self.state['pool_skip'][p['resource_id']] = time.time() + POOL_SKIP
    self.state['slot_wait'][p['resource_id']] = time.time() + SLOT_RETRY
    log(f'placement {p["session"]} on {p["tpu_name"]} failed ({f["count"]} without progress on node {p["node_id"]}): {reason[:400]}')
    self.close(p, 'FAILED: ' + reason[:300])

  def slice_ok(self, p):
    """None when the slice is still this instance and READY; else the reason it went away. Errors never prove absence."""
    if time.time() - p.get('described_at', 0) < 300:
      return None
    try:
      d = describe(p['tpu_name'], p['zone'])
    except Exception:  # pylint: disable=broad-except
      return None
    p['described_at'] = time.time()
    if d is None:
      return 'slice gone (NOT_FOUND)'
    if str(d.get('id')) != p['node_id'] or d.get('state') != 'READY':
      return f'slice gone or replaced ({d.get("state")}, id {d.get("id")})'
    return None

  def drive(self, p):
    if p['phase'] == 'CLOSING':
      self.close_step(p)
      return
    gone = self.slice_ok(p)
    if gone:
      self.fail_placement(p, gone)
      return
    if self.lifecycle and self.lifecycle not in ('ACTIVE', 'COMPLETED'):
      self.close(p, f'stopped: experiment {self.lifecycle} in Jobman (deliberate pause)')
      return
    if p['phase'] == 'STAGING':
      try:
        self.stage(p)
        self.save()
      except Exception as e:  # pylint: disable=broad-except
        self.fail_placement(p, f'staging failed: {str(e)[-400:]}')
      return
    if p['phase'] == 'SETUP':
      st = self.setup_status(p)
      p['setup'] = [s.splitlines()[0][:80] if s else 'NO_ANSWER' for s in st]
      if all(s.startswith('READY') for s in st):
        p['phase'] = 'RUNNING'
        log(f'{p["session"]}: runtime + model ready on {p["hosts"]} host(s) ({(time.time() - p["setup_started"]) / 60:.0f} min)')
        self.save()
      elif any(s.startswith('STOPPED') for s in st):
        bad = next(s for s in st if s.startswith('STOPPED'))
        self.fail_placement(p, f'host setup stopped: {bad[-800:]}')
        return
      elif time.time() - p['setup_started'] > SETUP_DEADLINE:
        self.fail_placement(p, f'host setup over {SETUP_DEADLINE // 3600} h: {p["setup"]}')
        return
      else:
        return
    # RUNNING: start parts (only host 0 until the accelerator has measured progress and inspection passed)
    validated = self.inspection_passed()  # protocol checked on the inspection job; hosts are independent engines
    for k in range(p['hosts']):
      part = p['parts'][str(k)]
      if part['phase'] in ('WAITING', 'FAILED') and (k == 0 or validated) and self.pending():
        if part['phase'] == 'FAILED' and time.time() - part.get('failed_at', 0) < 300:
          continue
        if part['phase'] == 'FAILED' and not p.get('progress_at'):
          continue  # a placement without progress is failed as a whole below
        was_failed = part['phase'] == 'FAILED'
        try:
          self.start_part(p, k)
          part['restarts'] += int(was_failed)
        except Exception as e:  # pylint: disable=broad-except
          part.update(phase='FAILED', failed_at=time.time(), failure=f'start failed: {str(e)[-300:]}')
    started = [k for k in range(p['hosts']) if p['parts'][str(k)]['phase'] in ('STARTING', 'READY', 'RUNNING')]
    polls = dict(zip(started, per_host(p, lambda k: self.poll_part(p, k), started)))
    for k, h in polls.items():
      part = p['parts'][str(k)]
      if 'ssh_error' in h:
        part['ssh_error'] = h['ssh_error']
        continue
      part.pop('ssh_error', None)
      if h.get('tail'):  # mirrored on the controller: survives a preempted slice
        mirror = RUN_DIR / 'hostlogs' / f'{p["session"]}-p{k}.tail.log'
        mirror.parent.mkdir(parents=True, exist_ok=True)
        mirror.write_text(h['tail'])
      tr, pr = h.get('tracked') or {}, h.get('progress') or {}
      part['beat_at'] = tr.get('heartbeat') or part.get('beat_at')
      part['host_phase'] = pr.get('phase') or tr.get('phase')
      for seq, summ in sorted((h.get('summaries') or {}).items()):
        if seq in part['jobs']:
          try:
            self.collect(p, k, seq, summ)
          except Exception as e:  # pylint: disable=broad-except
            self.fail_part(p, k, f'collection failed: {e}')
            break
      if part['phase'] == 'FAILED':
        continue
      if pr.get('phase') in ('READY', 'IDLE', 'GENERATING'):
        if part['phase'] == 'STARTING':
          log(f'{p["session"]} host {k}: engine ready ({pr.get("engine_load_seconds", 0) / 60:.0f} min load)')
          self.publish_cache(p, k)
        part['phase'] = 'RUNNING'
      reason = None
      if not h.get('active') and tr.get('phase') != 'EXITED':
        reason = f'runner exited (code {tr.get("exit_code")}, phase {part["host_phase"]}): {str(pr.get("error"))[-600:]}'
      elif part.get('beat_at') and time.time() - part['beat_at'] > STALE_BEAT:
        reason = f'heartbeat stale {(time.time() - part["beat_at"]) / 60:.0f} min'
      elif part['phase'] == 'STARTING' and time.time() - part['started_at'] > LOAD_DEADLINE:
        reason = f'engine not ready after {LOAD_DEADLINE // 60} min (phase {part["host_phase"]})'
      elif pr.get('phase') == 'GENERATING' and time.time() - pr.get('job_started', time.time()) > JOB_DEADLINE:
        reason = f'job {pr.get("job")} running over {JOB_DEADLINE // 3600} h'
      if reason:
        self.fail_part(p, k, reason)
        continue
      if part['phase'] == 'RUNNING' and not self.state['inspection'].get('blocker'):
        self.dispatch(p, k)
    # a placement whose hosts all failed before any measured progress is given up (slot waits, instance count recorded)
    if not p.get('progress_at') and any(x['phase'] == 'FAILED' for x in p['parts'].values()) and not any(
        x['phase'] in ('STARTING', 'RUNNING') for x in p['parts'].values()):
      self.fail_placement(p, 'runner failed before measured progress: ' + next(x.get('failure', '') for x in p['parts'].values() if x['phase'] == 'FAILED'))
      return
    # drained: nothing pending and no outstanding work here
    if self.state.get('final') and not any(x['jobs'] for x in p['parts'].values()):
      self.close(p, 'all docs collected', uri=self.state.get('final_uri'), checksum=self.state.get('final_sha256'))
      return
    if time.time() - p.get('observed_at', 0) > 300:
      try:
        self.observe(p, 'RUNNING', phase=p['phase'], hosts={k: x['phase'] for k, x in p['parts'].items()}, done=len(self.rows))
        p['observed_at'] = time.time()
      except Exception as e:  # pylint: disable=broad-except
        p['observe_error'] = str(e)[-300:]

  # ---------------------------------------------------------------------------------------------- results
  def wandb_log(self, final=None):
    try:
      import wandb  # pylint: disable=import-outside-toplevel
      if self.wb is None:
        w = MANIFEST['wandb']
        rid = self.state['wandb'].get('id') or uuid.uuid4().hex[:8]
        self.wb = wandb.init(entity=w['entity'], project=w['project'], id=rid, resume='allow', name=f'qwen38-27b-vero-chartqa-{MANIFEST_SHA[:12]}',
                             config=dict(manifest_sha256=MANIFEST_SHA, manifest=MANIFEST), dir=str(RUN_DIR / 'wandb'))
        self.state['wandb'] = dict(id=rid, url=self.wb.url, verified_at=time.time())
        log(f'W&B run {self.wb.url}')
      rows = list(self.rows.values())
      agg = score.aggregate(rows) if rows else {}
      self.wb.log(dict(docs_done=len(rows), **{f'partial/{k}': v for k, v in agg.items() if isinstance(v, (int, float)) and v is not None}))
      if final:
        self.wb.summary.update(dict(final, manifest_sha256=MANIFEST_SHA))
        self.wb.finish()
        self.wb = None
    except Exception as e:  # pylint: disable=broad-except
      self.state['wandb_error'] = str(e)[-300:]

  def finalize(self):
    if self.state.get('final') or len(self.rows) < TOTAL:
      return
    rows = [self.rows[i] for i in range(TOTAL)]
    agg = score.aggregate(rows)
    gen = RUN_DIR / 'results' / 'generations.jsonl'
    gen.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows))
    digest = hashlib.sha256(gen.read_bytes()).hexdigest()
    uri = f'{MANIFEST["outputs"]["bucket_prefix"]}/{MANIFEST_SHA[:12]}/generations.jsonl'
    loc = subprocess.run(['gcloud', 'storage', 'buckets', 'describe', f'gs://{BUCKET}', '--format=value(location)'], capture_output=True, text=True,
                         timeout=60).stdout.strip().lower()
    if loc == REGION and subprocess.run(['gcloud', 'storage', 'objects', 'describe', uri], capture_output=True, timeout=60).returncode != 0:
      subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0', str(gen), uri], check=True, capture_output=True, timeout=600)
    final = dict(agg, manifest_sha256=MANIFEST_SHA, scoring_addendum=str(HERE / 'scoring-addendum-v1.json'),
                 scoring_addendum_sha256=hashlib.sha256((HERE / 'scoring-addendum-v1.json').read_bytes()).hexdigest(), manifest=str(HERE / 'manifest.json'), generations=str(gen), generations_sha256=digest,
                 generations_uri=uri, model=f'{MANIFEST["model"]["repo"]}@{MANIFEST["model"]["revision"]}', shots=0,
                 max_new_tokens=MANIFEST['decoding']['max_new_tokens'], metric='relaxed accuracy (Vero chartqa_reasoning)',
                 wandb=self.state['wandb'].get('url'), completed_at=time.time())
    atomic(RUN_DIR / 'results' / 'summary.json', final)
    self.state.update(final=final, final_uri=uri, final_sha256=digest)
    self.save()
    self.wandb_log(final=final)
    log(f'COMPLETE: {agg["correct"]}/{TOTAL} relaxed_overall {agg["relaxed_overall"]:.4f} human {agg["relaxed_human_split"]:.4f} '
        f'augmented {agg["relaxed_augmented_split"]:.4f}; truncated {agg["truncated"]}, empty extraction {agg["empty_extraction"]}')
    try:
      jobman('lifecycle', experiment=EXPERIMENT_ID, state='COMPLETED',
             note=f'ChartQA (Vero chartqa_reasoning) {agg["correct"]}/{TOTAL} relaxed_overall {agg["relaxed_overall"]:.4f}; manifest {MANIFEST_SHA}; '
                  f'summary {RUN_DIR}/results/summary.json; W&B {self.state["wandb"].get("url")}')
    except Exception as e:  # pylint: disable=broad-except
      self.state['lifecycle_error'] = str(e)[-300:]
    # user 2026-10-24: "stop SAMP. do chartqa first" -> SAMP was PAUSED for this eval; resume it now that ChartQA is done
    if self.state.get('samp_paused_for_chartqa') and not self.state.get('samp_resumed'):
      try:
        jobman('lifecycle', experiment='gemma4-rlzero-behavior-sampling-20261023', state='ACTIVE',
               note='Resumed by qwen38-27b-vero-chartqa-20261023 on completion (user 2026-10-24: "stop SAMP. do chartqa first").')
        self.state['samp_resumed'] = time.time()
        log('SAMP (gemma4-rlzero-behavior-sampling-20261023) set back to ACTIVE')
      except Exception as e:  # pylint: disable=broad-except
        self.state['samp_resume_error'] = str(e)[-300:]
    # done: leave the pool (user rule for finished pool evals)
    if pool_member():
      with pool_lock():
        d = pool()
        d['priority'] = [r for r in d['priority'] if r != POOL_RUN]
        d['decided'].setdefault('chartqa_joins', {})['left_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        t = POOL_FILE.with_suffix('.json.tmp')
        t.write_text(json.dumps(d, indent=2))
        t.replace(POOL_FILE)
        write_intent(waiting=False)
      log('left the us-east5 pool (CHARTQA removed from priority)')

  # ------------------------------------------------------------------------------------------------ main loop
  def tick(self):
    self.verdicts = {}
    try:
      self.lifecycle = jobman('lifecycles', experiments=[EXPERIMENT_ID])[EXPERIMENT_ID]
    except Exception as e:  # pylint: disable=broad-except
      self.state['lifecycle_error'] = str(e)[-300:]
    for p in list(self.placements()):
      try:
        self.drive(p)
      except Exception:  # pylint: disable=broad-except
        log(f'drive {p["session"]} error: {traceback.format_exc()[-1500:]}')
    if len(self.rows) >= TOTAL:
      self.finalize()
    elif self.state['inspection'].get('blocker'):
      for p in self.placements():  # never hold a slot idle behind a blocker
        if p['phase'] != 'CLOSING' and not any(x['jobs'] for x in p['parts'].values()):
          self.close(p, 'inspection blocker: ' + self.state['inspection']['blocker'][:200])
      self.publish_idle_intent('BLOCKER: ' + self.state['inspection']['blocker'][:200])
    else:
      try:
        self.capacity()
      except Exception:  # pylint: disable=broad-except
        log(f'capacity error: {traceback.format_exc()[-1500:]}')
    self.save()
    self.write_status()

  def write_status(self):
    rows = list(self.rows.values())
    agg = score.aggregate(rows) if rows else {}
    now = time.time()
    phase = ('COMPLETED' if self.state.get('final') else 'BLOCKED' if self.state['inspection'].get('blocker') else
             'RUNNING' if any(p['phase'] == 'RUNNING' for p in self.placements()) else
             'STAGING' if self.placements() else 'PENDING_CAPACITY')
    st = dict(at=now, experiment=EXPERIMENT_ID, phase=phase, lifecycle=self.lifecycle, manifest_sha256=MANIFEST_SHA,
              controller=dict(code_sha=CODE_SHA, pid=os.getpid()), progress=dict(completed=len(rows), total=TOTAL, unit='scored ChartQA docs', scored=agg),
              last_collect_age_s=(now - max((d['at'] for d in self.state['done_jobs'].values()), default=now)) if self.state['done_jobs'] else None,
              inspection=self.state['inspection'], pool=self.pool_note, verdicts=self.verdicts, wandb=self.state['wandb'].get('url'),
              node_failures={k: dict(count=v['count'], tpu=v.get('tpu_name'), last=(v['history'][-1] if v['history'] else None))
                             for k, v in self.state['node_failures'].items()},
              placements=[dict(session=p['session'], tpu=p['tpu_name'], accelerator=p['accelerator'], pool=p['pool'], phase=p['phase'], setup=p.get('setup'),
                               progress_age_s=(now - p['progress_at']) if p.get('progress_at') else None,
                               hosts={k: dict(phase=x['phase'], host_phase=x.get('host_phase'), jobs=[j['job_id'] for j in x['jobs'].values()],
                                              beat_age_s=(now - x['beat_at']) if x.get('beat_at') else None, error=x.get('ssh_error') or x.get('failure'))
                                      for k, x in p['parts'].items()}) for p in self.placements()],
              final=self.state.get('final'))
    atomic(RUN_DIR / 'supervisor-status.json', st)

  def run(self):
    log(f'supervisor start: code {CODE_SHA} manifest {MANIFEST_SHA[:12]} bundle {self.bundle["key"]}; {len(self.rows)}/{TOTAL} docs already collected')
    while True:
      t0 = time.time()
      try:
        self.tick()
      except Exception:  # pylint: disable=broad-except
        log(f'tick error: {traceback.format_exc()[-2000:]}')
      if self.state.get('final') and not self.placements():
        log('complete and drained; idling')
        self.write_status()
        while True:
          time.sleep(3600)
      time.sleep(max(5, TICK - (time.time() - t0)))


if __name__ == '__main__':
  Supervisor().run()
