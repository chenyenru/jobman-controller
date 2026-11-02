"""Controller supervisor of gemma4-e4b-aime26-minerva4-20261026 (user unit gemma4-e4b-aime26-minerva4.service).

User 2026-10-26: "do Minerva 4 MATH examples on pt and it". Gemma-4-E4B-IT and the pre-trained Gemma-4-E4B on AIME 2026 with
the lm-evaluation-harness minerva_math 4-shot prompt (plain text, identical tokens for both models), the earlier AIME runs'
sampling / 16 samples / 32k budget / scorer. Adapted from gemma4-e4b-base-aime26-20261026/code/supervisor.py.

Capacity: the us-east5 v5p-32 (pool run AIMEM, held from the distillation). Each host runs one TP1 engine for one model (hosts
0-1 it, hosts 2-3 pt; both models staged on every host). Jobs: per model an inspection job (problems 1-2; gates only the
pipeline) then <=4 problems x 16 samples. On completion: results/summary.json per model, W&B, COMPLETED, leave the pool, and
remove the Gemma AIME files from the slice's hosts. Status: <run-dir>/supervisor-status.json (atomic).
"""
import concurrent.futures
import fcntl
import gzip
import re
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
import aime_score  # noqa: E402  pylint: disable=wrong-import-position

MANIFEST_BYTES = (HERE / 'manifest.json').read_bytes()
MANIFEST = json.loads(MANIFEST_BYTES)
MANIFEST_SHA = hashlib.sha256(MANIFEST_BYTES).hexdigest()
EXPERIMENT_ID = MANIFEST['jobman_experiment']
RUN_DIR = Path(MANIFEST['outputs']['run_dir'])
CODE_SHA = hashlib.sha256(b''.join((HERE / n).read_bytes() for n in ('supervisor.py', 'jobman_ops.py', 'aime_score.py', 'runner.py', 'tracked.py',
                                                                     'host_setup.sh', 'problems.jsonl', 'minerva4_examples.json')) + MANIFEST_BYTES).hexdigest()[:16]
HOST_BASE = '/home/rebecca/gemma4-aime26'
MODEL_BASE = '/home/rebecca/gemma4-aime26/models'
PROJECT, REGION, BUCKET = 'vision-mix', 'us-east5', 'rebecca_east5'
SSH_KEY = '/home/rebecca/.ssh/google_compute_engine'
JOBMAN_PY = '/home/rebecca/.venvs/jobman-v4/bin/python'
BOARD = 'http://127.0.0.1:8787/api/snapshot'
UNIT = 'g4aimem'
TICK = 60
REGIONS = {'us-east5': dict(bucket='rebecca_east5', zones=MANIFEST['capacity']['zones'], non_pool=MANIFEST['capacity']['non_pool_accelerators'],
                            unowned_ok=False)}  # us-east5 only (no cross-region staging)
LAYOUTS = dict(MANIFEST['engine']['layouts'])
UNOWNED_OK_EAST5 = set(MANIFEST['capacity'].get('us_east5_unowned_ok', []))
POOL_ACCS = MANIFEST['capacity']['pool_accelerators']
NONPOOL_ACCS = MANIFEST['capacity']['non_pool_accelerators']
PREFERENCE = ['v5p-32', 'v5p-64']


# max_num_seqs per accelerator: one job (<=8 problems x 16 samples) fills a 128-sequence engine; RESOURCE_EXHAUSTED falls back to 64
SEQS = {'v5p-64': [128, 64], 'v5p-32': [128, 64]}
SEQS_TORCHTPU = SEQS


def region_of(zone):
  return zone.rsplit('-', 1)[0]
SPLIT_ENV = dict(TPU_PROCESS_BOUNDS='1,1,1', TPU_CHIPS_PER_PROCESS_BOUNDS='2,2,1', TPU_PROCESS_PORT='8476', TPU_VISIBLE_CHIPS='0,1,2,3',
                 TPU_PROCESS_ADDRESSES='127.0.0.1:8476', CLOUD_TPU_TASK_ID='0')


def split_env(tp):
  """Per-host process env on a multi-host slice; a TP1 engine sees one chip (the other three stay idle)."""
  return dict(SPLIT_ENV, TPU_CHIPS_PER_PROCESS_BOUNDS='1,1,1', TPU_VISIBLE_CHIPS='0') if tp == 1 else dict(SPLIT_ENV)
ENGINE_ENV = dict(MANIFEST['engine_env'])
ENV_VERSION = 1
PARTIAL_CACHE_EVERY = 600
RUNNING_CACHE_EVERY = 1800
JOB_PROBLEMS = 4          # problems per production job (x 16 samples = 64 sequences; small jobs spread over the 4 hosts)
VARIANTS = ('it', 'pt')  # report keys: one per model (the prompt variant is minerva4 for both)
INSPECT = {'inspect-it': ('it', [1, 2]), 'inspect-pt': ('pt', [1, 2])}  # model, problem_idx


def harness_answer(text):
  """Primary extraction (2026-10-26, after inspect-it: the it model writes the Minerva final line and never \\boxed{}): verbatim
  get_unnormalized_answer of lm-evaluation-harness @ d6de816 minerva_math/utils.py, then the AIME integer rule (aime_score)."""
  INVALID_ANSWER = "[invalidanswer]"
  end_seq = "I hope it is correct."
  text += end_seq
  match = re.search(r"Final Answer: The final answer is(.*?). I hope it is correct.", text)
  raw = match.group(1).strip() if match else INVALID_ANSWER
  return None if raw == INVALID_ANSWER else aime_score.normalize_boxed_integer(raw)


def part_model(p, k):
  """Hosts 0..h/2-1 serve it, the rest pt."""
  return 'it' if k < p['hosts'] // 2 else 'pt'
OUTSTANDING = 1           # one job fills an engine
PIPELINE_CHECKS = ('no_errors', 'n_samples', 'prompt_format', 'single_bos', 'completion_only')
SETUP_DEADLINE = 3 * 3600
LOAD_DEADLINE = 2 * 3600  # engine load + first compile
JOB_DEADLINE = 8 * 3600
STALE_BEAT = 10 * 60
POOL_SKIP = 600
SLOT_RETRY = 600          # after a failed placement, its slot waits this long

# ------------------------------------------------------------------------------- shared us-east5 pool (2026-10-23)
POOL_DIR = Path('/home/rebecca/grpo-gsm8k-20260912/pt98k-rlvr-20261020')
POOL_FILE = POOL_DIR / 'pool.json'
POOL_RUN = 'AIMEM'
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


def bundle_files():
  return ['runner.py', 'tracked.py', 'host_setup.sh', 'manifest.json', 'aime_score.py', 'minerva4_examples.json']


RUNTIME_KEY = hashlib.sha256(json.dumps(MANIFEST['runtime'], sort_keys=True).encode() + MANIFEST['model']['revision'].encode()).hexdigest()[:16]
RUNTIME_KEYS = {'tpu_inference': RUNTIME_KEY,
                'torchtpu': hashlib.sha256(json.dumps(MANIFEST['runtime_torchtpu'], sort_keys=True).encode() + MANIFEST['model']['revision'].encode()).hexdigest()[:16]}


def backend_of(acc):
  return MANIFEST['backend_by_accelerator'].get(acc, 'tpu_inference')


CACHE_KEY = hashlib.sha256((RUNTIME_KEY + json.dumps({k: v for k, v in MANIFEST['engine'].items() if k in ('max_model_len', 'max_num_batched_tokens',
                                                                                                   'hbm_utilization', 'prefix_caching')},
                                                    sort_keys=True)).encode()).hexdigest()[:16]


def bundle():
  """The staged code (runner, wrapper, setup, scorer, Vero reward, manifest). Keyed by its bytes; the runtime venv is keyed
  separately by RUNTIME_KEY so a code change never rebuilds it."""
  names = bundle_files()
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


def problems():
  rows = [json.loads(x) for x in (HERE / 'problems.jsonl').read_text().splitlines() if x.strip()]
  assert [r['problem_idx'] for r in rows] == list(range(1, 31))
  return rows


def build_jobs():
  """Per model: its inspection job (problems 1-2), then groups of JOB_PROBLEMS problems; n samples per problem; prompt minerva4."""
  rows = {r['problem_idx']: r for r in problems()}
  n = MANIFEST['decoding']['n']
  jobs = []
  for mdl in VARIANTS:
    used = [idx for jid, (vv, idx) in INSPECT.items() if vv == mdl]
    jobs += [dict(job_id=jid, model=mdl, variant='minerva4', problems=[rows[i] for i in idx], ids=list(idx), n=n, file=None, config=f'aime26-{mdl}',
                  category='aime26', keep_prompt=True) for jid, (vv, idx) in INSPECT.items() if vv == mdl]
    rest = [i for i in rows if not any(i in idx for idx in used)]
    for a in range(0, len(rest), JOB_PROBLEMS):
      idx = rest[a:a + JOB_PROBLEMS]
      jobs.append(dict(job_id=f'{mdl}-p{idx[0]:02d}-p{idx[-1]:02d}', model=mdl, variant='minerva4', problems=[rows[i] for i in idx], ids=idx, n=n,
                       file=None, config=f'aime26-{mdl}', category='aime26', keep_prompt=False))
    assert sorted(i for j in jobs if j['model'] == mdl for i in j['ids']) == list(range(1, 31))
  return jobs


# ------------------------------------------------------------------------------------------------------ supervisor
class Supervisor:

  def __init__(self):
    self.state_path = RUN_DIR / 'supervisor-state.json'
    self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
    for k, v in dict(placements={}, node_failures={}, done_jobs={}, pool_skip={}, slot_wait={}, inspection={}, validated={}, wandb={},
                     agg={}).items():
      self.state.setdefault(k, v)
    self.jobs = {j['job_id']: j for j in build_jobs()}
    self.bundle = bundle()
    self.board_cache = (0, None)
    self.lifecycle = None
    self.pool_note = None
    self.verdicts = {}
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
    return {j['job_id'] for p in self.placements() for part in p['parts'].values() for j in part['jobs'].values()}

  def done(self):
    return {d['job_id'] for d in self.state['done_jobs'].values()}

  def pending(self):
    busy, done = self.outstanding(), self.done()
    todo = [j for jid, j in self.jobs.items() if jid not in done and jid not in busy]
    return todo

  def inspection_passed(self, model=None):
    return all((self.state['inspection'].get(jid) or {}).get('passed') for jid, (m, _) in INSPECT.items() if model in (None, m))

  def next_job(self, last_file=None, model=None):
    todo = [j for j in self.pending() if model in (None, j['model'])]
    if not self.inspection_passed(model):
      todo = [j for j in todo if j['job_id'] in INSPECT]
    if not todo:
      return None
    j = todo[0]
    return dict(j, lease=uuid.uuid4().hex[:12])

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
      self.publish_idle_intent('no pending jobs' if self.lifecycle == 'ACTIVE' else f'lifecycle {self.lifecycle}')
      return
    # user 2026-10-25: "yes, claim the v5p-64 now": more placements may start compiling before the inspection jobs pass (their
    # hosts only load engines until then; production jobs still wait for the inspection checks)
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
      unowned_ok = reg['unowned_ok'] or (r.get('region') == REGION and r['accelerator'] in UNOWNED_OK_EAST5)
      return unowned_ok and owner is None and assigned in (None, EXPERIMENT_ID)  # never another experiment's slot
    rows = [r for r in self.board() if eligible(r)]
    rows.sort(key=lambda r: (r.get('region') != REGION, PREFERENCE.index(r['accelerator']), r['resource_id']))
    live = self.live_nodes(rows)
    now = time.time()
    self.state['slot_wait'] = {k: v for k, v in self.state['slot_wait'].items() if v > now}
    if self.pool_step(rows, live, claims, central, members, pool_exps):
      return
    held = {p['resource_id'] for p in self.live()}
    for r in rows:
      rid, acc = r['resource_id'], r['accelerator']
      if rid in members:
        continue
      if rid not in live:
        self.verdicts[rid] = 'no READY healthy node for its Jobman identity'
        continue
      if rid in claims or rid in held:
        self.verdicts[rid] = f'claimed by {claims.get(rid, EXPERIMENT_ID)}'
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
    held = [p for p in self.live() if p['pool']]
    if pool_member():
      with pool_lock():
        write_intent(placed=bool(held), target=None, held=[p['resource_id'] for p in held], waiting=False, skip=sorted(self.state['pool_skip']))
    self.pool_note = (f'placed on {len(held)} pool slot(s); not asking for more: ' if held else 'not waiting: ') + why

  def pool_step(self, rows, live, claims, central, members, pool_exps):
    """Several pool placements (user: "use all of my v6e-32"): while jobs remain the intent stays waiting with no target, so
    as the top-priority run it holds back lower runs from every free slot it can use, and it claims one free slot per tick."""
    if not pool_member():
      self.pool_note = 'not listed in pool.json: non-pool slots only'
      return False
    now = time.time()
    self.state['pool_skip'] = {k: v for k, v in self.state['pool_skip'].items() if v > now}
    skip = set(self.state['pool_skip']) | set(self.state['slot_wait'])
    held = [p['resource_id'] for p in self.live() if p['pool']]
    usable = list(POOL_ACCS)
    ready = [(r['resource_id'], r['accelerator']) for r in rows if r['resource_id'] in members and r['resource_id'] in live
             and r['resource_id'] not in claims and r['resource_id'] not in held]
    with pool_lock():
      write_intent(waiting=True, placed=bool(held), held=held, usable=usable, skip=sorted(skip))
      choice = pool_choice(POOL_RUN, pool()['priority'], read_intents(), ready, now, units_alive())
      if choice:
        write_intent(waiting=True, placed=bool(held), held=held, usable=usable, skip=sorted(skip), target=choice)
    if not choice:
      self.pool_note = f'holding {len(held)} pool slot(s); waiting for more ({len(ready)} READY unclaimed)'
      return False
    acc = next(a for r_, a in ready if r_ == choice)
    got = self.probe_slot(choice, acc, central, pool_exps | {EXPERIMENT_ID})
    if isinstance(got, str):
      self.verdicts[choice] = f'pool slot not launchable: {got}'
      self.state['pool_skip'][choice] = time.time() + POOL_SKIP
      with pool_lock():
        write_intent(waiting=True, placed=bool(held), held=held, usable=usable, skip=sorted(set(self.state['pool_skip']) | set(self.state['slot_wait'])))
      self.pool_note = f'pool slot {choice} skipped: {got[:160]}'
      return False
    try:
      self.claim(choice, *got, acc, pool_slot=True, pool_exps=sorted(pool_exps))
    except Exception as e:  # pylint: disable=broad-except
      self.verdicts[choice] = f'pool claim failed: {str(e)[-200:]}'
      self.state['pool_skip'][choice] = time.time() + POOL_SKIP
      with pool_lock():
        write_intent(waiting=True, placed=bool(held), held=held, usable=usable, skip=sorted(self.state['pool_skip']))
      return False
    held.append(choice)
    with pool_lock():
      write_intent(waiting=True, placed=True, held=held, usable=usable, skip=sorted(self.state['pool_skip']))
    self.verdicts[choice] = 'CLAIMED (pool)'
    self.pool_note = f'claimed pool slot {choice}; holding {len(held)}'
    return True

  def claim(self, rid, ident, node_id, acc, pool_slot, pool_exps):
    session = uuid.uuid4().hex[:12]
    c = jobman('claim', experiment=EXPERIMENT_ID, shard=f'placement-{session}', resource_id=rid, tpu_name=ident['tpu_name'], pool_experiments=pool_exps)
    lay = LAYOUTS[acc]
    p = dict(session=session, resource_id=rid, tpu_name=ident['tpu_name'], zone=ident['zone'], node_id=node_id, accelerator=acc,
             hosts=lay['parts'], tp=lay['tp'], split=lay['split'], pool=pool_slot, claim=c, claimed_at=time.time(), phase='STAGING', backend=backend_of(acc),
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
    backend = p.setdefault('backend', backend_of(p['accelerator']))
    rkey = RUNTIME_KEYS[backend]
    unit = f'{UNIT}-setup-{rkey[:8]}'
    log_path = f'{HOST_BASE}/runtime/setup-{rkey}.log'
    start = (f'mkdir -p {HOST_BASE}/runtime; test -f {HOST_BASE}/runtime/setup-{rkey}.json && echo READY && exit 0; '
             f'systemctl is-active --quiet {unit} && echo RUNNING && exit 0; '
             + systemd_run(unit, ['bash', f'{src}/host_setup.sh'], dict(SRC=src, HOST_BASE=HOST_BASE, RUNTIME_KEY=rkey, MODEL_BASE=MODEL_BASE,
                                                                        BACKEND=backend, HOME='/home/rebecca'), log_path, src))
    per_host(p, lambda w: ssh(p, start, w, timeout=180))
    p.update(src=src, setup_unit=unit, bundle_key=b['key'], runtime_key=rkey, setup_started=time.time(), phase='SETUP')

  def setup_status(self, p):
    key = p['runtime_key']
    probe = (f'if test -f {HOST_BASE}/runtime/setup-{key}.json; then echo READY; elif systemctl is-active --quiet {p["setup_unit"]}; then '
             f'echo "RUNNING $(grep -o "SETUP_PHASE=[a-z_]*" {HOST_BASE}/runtime/setup-{key}.log | tail -1)"; else echo STOPPED; '
             f'tail -n 15 {HOST_BASE}/runtime/setup-{key}.log; fi')
    return per_host(p, lambda w: ssh(p, probe, w, timeout=120, check=False).stdout.strip())

  def task(self, p, k):
    m = MANIFEST
    return dict(root=f'{p["run"]}/p{k}', worker=k, session=p['session'], src=p['src'], backend=p.get('backend', 'torchtpu'),
                model=part_model(p, k), model_dir=f'{MODEL_BASE}/{m["models"][part_model(p, k)]["local_name"]}', instruction=None,
                variants=m['protocol']['variants'], bos_token_id=m['protocol']['bos_token_id'], tensor_parallel_size=p['tp'],
                engine=dict(max_model_len=m['engine']['max_model_len'], max_num_batched_tokens=m['engine']['max_num_batched_tokens'],
                            max_num_seqs=p['parts'][str(k)].get('max_num_seqs', m['engine']['max_num_seqs']), hbm_utilization=m['engine']['hbm_utilization'],
                            seed=m['engine']['seed']),
                sampling={x: m['decoding'][x] for x in ('n', 'max_new_tokens', 'temperature', 'top_p', 'top_k', 'min_p')}, manifest_sha256=MANIFEST_SHA)

  def seqs_for(self, acc):
    backend = backend_of(acc)
    bad = set(self.state.setdefault('seqs_disabled', {}).get(f'{acc}:{backend}', []))
    table = SEQS_TORCHTPU if backend == 'torchtpu' else SEQS
    return next((x for x in table.get(acc, [MANIFEST['engine']['max_num_seqs']]) if x not in bad), MANIFEST['engine']['max_num_seqs'])

  def cache_tag(self, p, k):
    seqs = p['parts'][str(k)].get('max_num_seqs', MANIFEST['engine']['max_num_seqs'])
    # keyed by what the compiled programs depend on (runtime pins + engine settings + accelerator + concurrency), not the staged code
    return f'{CACHE_KEY}-{p["accelerator"]}' + ('' if seqs == MANIFEST['engine']['max_num_seqs'] else f'-s{seqs}')

  def cache_uri(self, p, k, partial=False):
    """One create-once object per (staged code, accelerator layout) in the us-east5 bucket: the engine's XLA compile cache, so a
    replacement slice skips the ~30 min precompile (JAX keys entries by HLO/options/topology: a mismatch is only a miss)."""
    bucket = REGIONS[region_of(p['zone'])]['bucket']  # the slice's own region: never a cross-region object
    # not under the manifest hash: compiled programs depend on CACHE_KEY (runtime + engine settings), not on decoding/protocol text
    return f'gs://{bucket}/evals/{EXPERIMENT_ID}/xla-cache/{self.cache_tag(p, k)}{".partial" if partial else ""}.tar'

  def cache_dir(self, p, k):
    return f'{HOST_BASE}/xla-cache/{self.cache_tag(p, k)}'

  def publish_cache(self, p, k):
    """After host k's engine is READY: tar its compile cache and create the bucket object once (same region; no overwrite)."""
    if p.get('backend', 'tpu_inference') != 'tpu_inference':
      return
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

  def publish_partial_cache(self, p, k):
    if p.get('backend', 'tpu_inference') != 'tpu_inference':
      return
    """While host k's engine is still compiling: overwrite one partial cache object with what it has compiled so far, so a slice
    lost mid-load still saves the next one those programs (JAX cache entries are independent, keyed by HLO/options/topology)."""
    p['parts'][str(k)]['partial_cache_at'] = time.time()
    d, uri, tar = self.cache_dir(p, k), self.cache_uri(p, k, partial=True), f'/tmp/{UNIT}-xla-partial.tar'
    cmd = (f'set -e; test -n "$(ls -A {d})"; tar -cf {tar} -C {d} .; gcloud storage cp {tar} {uri} >/dev/null 2>&1; '
           f'echo "$(ls {d} | wc -l) entries $(du -sh {tar} | cut -f1)"; rm -f {tar}')
    r = ssh(p, cmd, k, timeout=600, check=False)
    if r.returncode == 0:
      log(f'{p["session"]} host {k}: partial compile cache saved ({r.stdout.strip()[-40:]})')

  def unit_name(self, p, k):
    return f'{UNIT}-{p["session"]}-p{k}'

  def start_part(self, p, k):
    part = p['parts'][str(k)]
    root = f'{p["run"]}/p{k}'
    idle = ssh(p, 'd=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); if sudo -n fuser $d >/dev/null 2>&1; then echo BUSY; else echo IDLE; fi',
               k, timeout=120).stdout.strip().splitlines()[-1]
    if idle != 'IDLE':
      raise RuntimeError(f'host {k} chips not idle at start')
    py = f'{HOST_BASE}/runtime/venv-{p["runtime_key"]}/bin/python'
    part['max_num_seqs'] = self.seqs_for(p['accelerator'])
    put(p, f'{root}/task.json', json.dumps(self.task(p, k)), k)
    prep = (f'd=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); '
            f'if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $d >/dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi; '
            f'mkdir -p {root}/jobs {root}/out {self.cache_dir(p, k)}; rm -f {root}/jobs/STOP; '
            f'if test -z "$(ls -A {self.cache_dir(p, k)})"; then for u in {self.cache_uri(p, k)} {self.cache_uri(p, k, partial=True)}; do '
            f'gcloud storage cp $u /tmp/{UNIT}-xc.tar >/dev/null 2>&1 && tar -xf /tmp/{UNIT}-xc.tar -C {self.cache_dir(p, k)} && echo CACHE_RESTORED $u; '
            f'rm -f /tmp/{UNIT}-xc.tar; done; fi; ')
    cmd = [py, f'{p["src"]}/tracked.py', '--log', f'{root}/eval.log', '--status', f'{root}/tracked-status.json', '--progress', f'{root}/progress.json',
           '--run-id', p['claim']['run_id'], '--experiment', EXPERIMENT_ID, '--worker', str(k), '--', py, '-u', f'{p["src"]}/runner.py']
    env = dict(HOME='/home/rebecca', PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false', HF_HUB_ENABLE_HF_TRANSFER='1', HF_HUB_OFFLINE='0',
               EVAL_TASK=f'{root}/task.json', **(split_env(p['tp']) if p['split'] else {}))
    if p.get('backend', 'tpu_inference') == 'tpu_inference':
      env.update(VLLM_ENABLE_V1_MULTIPROCESSING='0', VLLM_XLA_CACHE_PATH=self.cache_dir(p, k), **ENGINE_ENV)
    else:  # torchtpu: multiprocess TP workers; its compile caches live in ~/.cache/vllm and /dev/shm/torch_tpu_cache
      prep += 'mkdir -p /dev/shm/torch_tpu_cache/default; '
    ssh(p, prep + systemd_run(self.unit_name(p, k), cmd, env, f'{root}/unit.log', p['run']), k, timeout=180)
    part.update(phase='STARTING', started_at=time.time(), jobs={}, beat_at=time.time(), env_version=ENV_VERSION)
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
    mdl = part_model(p, k)
    while len(part['jobs']) < (1 if not self.inspection_passed(mdl) else OUTSTANDING):
      job = self.next_job(model=mdl)
      if job is None:
        return
      seq = f'{part["next_seq"]:04d}'
      put(p, f'{p["run"]}/p{k}/jobs/{seq}.json', json.dumps(job), k)
      part['jobs'][seq] = dict(job, dispatched_at=time.time())
      part['next_seq'] += 1
      self.save()

  def add_agg(self, recs):
    for r in recs:
      for key in ('all', r['model']):
        a = self.state['agg'].setdefault(key, dict(problems=0, samples=0, tokens=0, correct=0, correct_anywhere=0, truncated=0, parse_failures=0,
                                                   think_closed=0, think_opened=0, minerva_correct=0, harness_correct=0, harness_parse_failures=0,
                                                   boxed_correct=0))
        a['problems'] += 1
        for x in r['samples']:
          a['samples'] += 1
          a['tokens'] += x['completion_tokens']
          a['correct'] += x['correct']
          a['correct_anywhere'] += x['correct_anywhere']
          a['truncated'] += x['finish_reason'] == 'length'
          a['parse_failures'] += x['prediction'] is None
          a['think_closed'] += x['think_closed']
          a['think_opened'] += x['think_opened']
          h = harness_answer(x['text'])
          for m_, v_ in (('minerva_correct', x['minerva_correct']), ('harness_correct', h == r['answer']), ('harness_parse_failures', h is None),
                         ('boxed_correct', x['correct'])):
            a[m_] = a.get(m_, 0) + v_  # .get: totals saved before a counter existed

  def collect(self, p, k, seq, summary):
    part = p['parts'][str(k)]
    job = part['jobs'][seq]
    if summary['lease'] != job['lease']:
      raise RuntimeError(f'lease mismatch on {job["job_id"]}')
    r = ssh(p, f'cat {p["run"]}/p{k}/out/{seq}.jsonl.gz', k, timeout=600, stdin=b'', check=False)
    if r.returncode:
      return False
    body = r.stdout
    if hashlib.sha256(body).hexdigest() != summary['sha256']:
      raise RuntimeError(f'collected bytes of {job["job_id"]} differ from the host summary')
    recs = [json.loads(x) for x in gzip.decompress(body).decode().splitlines()]
    assert [x['problem_idx'] for x in recs] == job['ids'], 'problems differ from the job'
    assert all(len(x['samples']) == job['n'] for x in recs), 'sample count differs'
    assert all(x['variant'] == job['variant'] and x['model'] == job['model'] for x in recs), 'variant/model differs'
    assert all(x['model_dir'].endswith(MANIFEST['models'][job['model']]['local_name']) for x in recs), 'served by the wrong model'
    name = f'{job["job_id"]}.jsonl.gz'
    out = RUN_DIR / 'results' / 'jobs' / name
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name('.' + name + '.tmp')
    tmp.write_bytes(body)
    tmp.replace(out)
    uri = f'{MANIFEST["outputs"]["bucket_prefix"]}/{MANIFEST_SHA[:12]}/jobs/{name}'  # controller (us-east5) -> us-east5 bucket
    up = subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0', str(out), uri], capture_output=True, text=True, timeout=600)
    if up.returncode and 'PreconditionFailed' not in up.stderr and 'precondition' not in up.stderr.lower():
      self.state.setdefault('upload_pending', {})[name] = uri  # retried each tick; the local copy is kept
    del part['jobs'][seq]
    self.state['done_jobs'][job['job_id']] = dict(job_id=job['job_id'], at=time.time(), session=p['session'], accelerator=p['accelerator'], host=k,
                                                  prompts=len(recs), samples=summary.get('samples'), seconds=summary.get('seconds'),
                                                  tokens=summary.get('generated_tokens'), correct=summary.get('correct'), sha256=summary['sha256'],
                                                  file=str(out), uri=uri, max_num_seqs=part.get('max_num_seqs'))
    self.add_agg(recs)
    p['progress_at'] = time.time()
    self.state['node_failures'][p['node_id']]['count'] = 0  # measured progress resets the per-instance count
    self.state['validated'][p['accelerator']] = True
    self.save()
    a = self.state['agg']['all']
    log(f'{p["session"]} host {k}: collected {job["job_id"]} ({len(recs)} problems, {summary.get("seconds", 0):.0f}s, {summary.get("generated_tokens")} tokens, '
        f'{summary.get("correct")}/{summary.get("samples")} correct); {len(self.done())}/{len(self.jobs)} jobs, running avg {a["correct"] / max(1, a["samples"]):.3f}')
    if job['job_id'] in INSPECT:
      self.inspect(job, recs)
    self.wandb_log()
    return True

  def inspect(self, job, recs):
    """Automatic checks on the inspection job; the record (rendered prompt, sample heads/tails, extraction) is for review."""
    sm = [x for r in recs for x in r['samples']]
    n = max(1, len(sm))
    rendered = [r.get('rendered_prompt') or '' for r in recs]
    ex = json.loads((HERE / 'minerva4_examples.json').read_text())
    shots = ex['fewshot_delimiter'].join(f'Problem:\n{e["problem"]}\n\nSolution:{ex["target_delimiter"]}{e["solution"]}' for e in ex['examples'])
    fmt = all(x.removeprefix('<bos>') == shots + ex['fewshot_delimiter'] + f"Problem:\n{q['problem']}\n\nSolution:" for x, q in zip(rendered, job['problems']))
    checks = dict(no_errors=True, n_samples=len(sm) == job['n'] * len(recs), prompt_format=fmt,
                  single_bos=all(r['prompt_head_ids'][:1] == [2] and r['prompt_head_ids'][1:2] != [2] for r in recs),
                  completion_only=all('<|turn>user' not in x['text'] for x in sm),
                  think_closed_75=sum(x['think_closed'] for x in sm) / n >= 0.75, parsed_50=sum(x['prediction'] is not None for x in sm) / n >= 0.5,
                  truncated_under_50=sum(x['finish_reason'] == 'length' for x in sm) / n < 0.5)
    gate = PIPELINE_CHECKS  # quality checks are recorded, not gating: a pre-trained model's format is part of the result
    rec = dict(at=time.time(), job=job['job_id'], passed=all(checks[c] for c in gate), gate=list(gate), checks=checks, rendered_prompt_0=rendered[0],
               records=[dict(problem_idx=r['problem_idx'], answer=r['answer'],
                             samples=[dict(prediction=x['prediction'], correct=x['correct'], think_closed=x['think_closed'], finish_reason=x['finish_reason'],
                                           tokens=x['completion_tokens'], head=x['text'][:800], tail=x['text'][-1200:]) for x in r['samples']])
                        for r in recs])
    atomic(RUN_DIR / 'results' / f'{job["job_id"]}.json', rec)
    self.state['inspection'][job['job_id']] = dict(passed=rec['passed'], at=rec['at'], checks=checks, gate=list(gate))
    if not rec['passed']:
      self.state['inspection']['blocker'] = f'{job["job_id"]} checks failed: {checks}'
    self.save()
    log(f'inspection {job["job_id"]} {"PASSED" if rec["passed"] else "FAILED"}: {checks}')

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
    returned = sorted(j['job_id'] for j in part['jobs'].values())
    # drop the host's queued job files so a restarted runner does not run stale leases
    ssh(p, f'rm -f {p["run"]}/p{k}/jobs/*.json', k, timeout=60, check=False)
    seqs = part.get('max_num_seqs', MANIFEST['engine']['max_num_seqs'])
    if 'RESOURCE_EXHAUSTED' in tail and seqs != MANIFEST['engine']['max_num_seqs']:
      self.state.setdefault('seqs_disabled', {}).setdefault(f'{p["accelerator"]}:{p.get("backend", "torchtpu")}', []).append(seqs)
      log(f'{p["accelerator"]}: max_num_seqs {seqs} ran out of memory; next start uses {self.seqs_for(p["accelerator"])}')
    part.update(jobs={}, phase='FAILED', failed_at=time.time(), failure=reason[:500], logs=str(dest))
    f = self.state['node_failures'][p['node_id']]
    f['count'] += 1
    f['history'] = (f['history'] + [dict(at=time.time(), session=p['session'], host=k, reason=reason[:400], logs=str(dest))])[-30:]
    self.save()
    log(f'{p["session"]} host {k} failed ({f["count"]} without progress on node {p["node_id"]}): {reason[:300]}; '
        f'jobs back to the queue: {returned}; log tail: {tail[-600:]!r}')

  def close(self, p, reason, uri=None, checksum=None):
    final = bool(self.state.get('final'))
    for k in range(p['hosts']):
      try:
        if final:  # the distillation needs this disk (its setup failed at 64 GB free with the Gemma AIME files present)
          ssh(p, f'sudo -n systemctl stop {self.unit_name(p, k)} 2>/dev/null; rm -rf {HOST_BASE} /home/rebecca/.cache/vllm/torch_compile_cache; '
                 f'df -BG --output=avail / | tail -1', k, timeout=300, check=False)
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
    if p['phase'] == 'TEST_BENCH':
      # user 2026-10-25 "try vllm-torchtpu first": the claim is kept and observed; no runner, no jobs; slice loss still closes it
      gone = self.slice_ok(p)
      if gone:
        self.fail_placement(p, gone)
      elif time.time() - p.get('observed_at', 0) > 300:
        try:
          self.observe(p, 'RUNNING', phase='TEST_BENCH', note='vllm-torchtpu benchmark (manual)')
          p['observed_at'] = time.time()
        except Exception as e:  # pylint: disable=broad-except
          p['observe_error'] = str(e)[-300:]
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
      if part.get('held'):
        continue  # held out of production (e.g. a runtime benchmark): never started, polled or failed
      if part['phase'] in ('WAITING', 'FAILED') and any(j['model'] == part_model(p, k) for j in self.pending()):
        if part['phase'] == 'FAILED' and time.time() - part.get('failed_at', 0) < 300:
          continue
        was_failed = part['phase'] == 'FAILED'
        try:
          self.start_part(p, k)
          part['restarts'] += int(was_failed)
        except Exception as e:  # pylint: disable=broad-except
          part.update(phase='FAILED', failed_at=time.time(), failure=f'start failed: {str(e)[-300:]}')
    started = [k for k in range(p['hosts']) if p['parts'][str(k)]['phase'] in ('STARTING', 'READY', 'RUNNING') and not p['parts'][str(k)].get('held')]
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
      if part['phase'] == 'STARTING' and part.get('env_version', 1) < ENV_VERSION:
        ssh(p, f'sudo -n systemctl stop {self.unit_name(p, k)} 2>/dev/null; true', k, timeout=120, check=False)
        log(f'{p["session"]} host {k}: restarting under engine env v{ENV_VERSION} (still loading; not a failure)')
        self.start_part(p, k)
        continue
      if part['phase'] == 'STARTING' and time.time() - part.get('partial_cache_at', part['started_at']) > PARTIAL_CACHE_EVERY:
        self.publish_partial_cache(p, k)
      elif part['phase'] == 'RUNNING' and k == 0 and time.time() - part.get('partial_cache_at', part['started_at']) > RUNNING_CACHE_EVERY:
        self.publish_partial_cache(p, k)  # host 0 only: one writer per placement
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
    # A runner failure on a healthy slice keeps the claim: the host restarts after a 5 min backoff (failures count per TPU
    # instance; retries never stop on a count unless JOBMAN_RETRY_LIMIT is set). Only a slice that is gone is given up
    # (slice_ok above): releasing a healthy slot after a code failure handed it to a lower-priority run (2026-10-24 23:40).
    limit = os.environ.get('JOBMAN_RETRY_LIMIT')
    if limit and self.state['node_failures'][p['node_id']]['count'] >= int(limit) and not any(
        x['phase'] in ('STARTING', 'RUNNING') for x in p['parts'].values()):
      self.fail_placement(p, f'JOBMAN_RETRY_LIMIT {limit} reached on instance {p["node_id"]}')
      return
    # drained: nothing pending and no outstanding work here
    if self.state.get('final') and not any(x['jobs'] for x in p['parts'].values()):
      self.close(p, 'all docs collected', uri=self.state.get('final_uri'), checksum=self.state.get('final_sha256'))
      return
    if time.time() - p.get('observed_at', 0) > 300:
      try:
        self.observe(p, 'RUNNING', phase=p['phase'], hosts={k: x['phase'] for k, x in p['parts'].items()}, done_jobs=len(self.done()))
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
        self.wb = wandb.init(entity=w['entity'], project=w['project'], id=rid, resume='allow', name=f'gemma4-e4b-aime26-minerva4-{MANIFEST_SHA[:12]}',
                             config=dict(manifest_sha256=MANIFEST_SHA, manifest=MANIFEST), dir=str(RUN_DIR / 'wandb'))
        self.state['wandb'] = dict(id=rid, url=self.wb.url, verified_at=time.time())
        log(f'W&B run {self.wb.url}')
      flat = {}
      for key in ('all',) + VARIANTS:
        a = self.state['agg'].get(key) or {}
        flat.update({f'{key}/{m}': v for m, v in a.items()})
        if a.get('samples'):
          flat.update({f'{key}/avg_accuracy': a['correct'] / a['samples'], f'{key}/truncation_rate': a['truncated'] / a['samples'],
                       f'{key}/tokens_per_sample': a['tokens'] / a['samples']})
      self.wb.log(dict(flat, jobs_done=len(self.done())))
      if final:
        self.wb.summary.update(dict(final, manifest_sha256=MANIFEST_SHA))
        self.wb.finish()
        self.wb = None
    except Exception as e:  # pylint: disable=broad-except
      self.state['wandb_error'] = str(e)[-300:]

  def retry_uploads(self):
    for name, uri in list(self.state.get('upload_pending', {}).items()):
      r = subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0', str(RUN_DIR / 'results' / 'jobs' / name), uri], capture_output=True,
                         text=True, timeout=600)
      if r.returncode == 0 or 'precondition' in r.stderr.lower():
        del self.state['upload_pending'][name]

  def pause_at_launch(self):
    """No experiment is paused for this run (it takes only free pool capacity)."""

  def resume_paused(self):
    """Nothing to resume."""

  def score_all(self):
    """Every collected record -> per-variant scores (problem x sample matrix; strict last-boxed extraction on the final answer)."""
    allrecs = []
    for d in self.state['done_jobs'].values():
      allrecs += [json.loads(x) for x in gzip.decompress(Path(d['file']).read_bytes()).decode().splitlines()]
    n = MANIFEST['decoding']['n']
    out = {}
    for v in VARIANTS:
      recs = sorted((r for r in allrecs if r['model'] == v), key=lambda r: r['problem_idx'])
      for r in recs:  # primary = harness extraction; the runner's boxed fields stay as boxed_*
        for x in r['samples']:
          x['boxed_prediction'], x['boxed_correct'] = x['prediction'], x['correct']
          x['prediction'] = harness_answer(x['text'])
          x['correct'] = x['prediction'] == r['answer']
      assert [r['problem_idx'] for r in recs] == list(range(1, 31)), f'{v}: problems missing or duplicated'
      def avg_at(k, key='correct'):
        return sum(x[key] for r in recs for x in r['samples'][:k]) / (30 * k)
      per = []
      for r in recs:
        preds = [x['prediction'] for x in r['samples']]
        maj = aime_score._majority(preds)  # pylint: disable=protected-access
        per.append(dict(problem_idx=r['problem_idx'], answer=r['answer'], correct=sum(x['correct'] for x in r['samples']), n=len(preds),
                        majority=maj, majority_correct=maj == r['answer'], truncated=sum(x['finish_reason'] == 'length' for x in r['samples']),
                        mean_tokens=sum(x['completion_tokens'] for x in r['samples']) / len(preds), predictions=preds))
      sm = [x for r in recs for x in r['samples']]
      toks = sorted(x['completion_tokens'] for x in sm)
      out[v] = dict(problems=30, samples_per_problem=n, total_samples=len(sm), correct_samples=sum(x['correct'] for x in sm),
                    avg_at_n=avg_at(n), avg_at_8=avg_at(8), avg_at_4=avg_at(4), avg_at_n_anywhere=avg_at(n, 'correct_anywhere'),
                    avg_at_n_boxed=avg_at(n, 'boxed_correct'), avg_at_n_strict_minerva_line=avg_at(n, 'minerva_correct'),
                    primary_extraction='lm-eval minerva_math get_unnormalized_answer (Final Answer line) -> integer 0..999',
                    maj_at_n=sum(q['majority_correct'] for q in per) / 30, pass_at_n=sum(q['correct'] > 0 for q in per) / 30,
                    truncated=sum(x['finish_reason'] == 'length' for x in sm), parse_failures=sum(x['prediction'] is None for x in sm),
                    think_opened=sum(x['think_opened'] for x in sm), think_closed=sum(x['think_closed'] for x in sm),
                    tokens_mean=sum(toks) / len(toks), tokens_median=toks[len(toks) // 2], tokens_p95=toks[int(0.95 * (len(toks) - 1))], per_problem=per)
    return dict(variants=out, baselines=MANIFEST['decided']['baselines'])

  def finalize(self):
    if self.state.get('final') or len(self.done()) < len(self.jobs):
      return
    index = [dict(job_id=d['job_id'], file=d['file'], uri=d['uri'], sha256=d['sha256'], problems=d['prompts'], samples=d['samples'])
             for d in sorted(self.state['done_jobs'].values(), key=lambda d: d['job_id'])]
    sc = self.score_all()
    final = dict(manifest_sha256=MANIFEST_SHA, manifest=str(HERE / 'manifest.json'), jobs=len(index), index=str(RUN_DIR / 'results' / 'index.json'),
                 **sc, upload_pending=len(self.state.get('upload_pending', {})), bucket_prefix=f'{MANIFEST["outputs"]["bucket_prefix"]}/{MANIFEST_SHA[:12]}/jobs/',
                 wandb=self.state['wandb'].get('url'), completed_at=time.time())
    atomic(RUN_DIR / 'results' / 'index.json', index)
    atomic(RUN_DIR / 'results' / 'summary.json', final)
    self.state['final'] = {k: v for k, v in final.items() if k != 'variants'}
    self.save()
    flat = {f'{v}/{m}': x for v, d in sc['variants'].items() for m, x in d.items() if not isinstance(x, (dict, list))}
    self.wandb_log(final=flat)
    msg = '; '.join(f'{v}: avg@16 {d["avg_at_n"]:.3f} ({d["correct_samples"]}/{d["total_samples"]}), maj@16 {d["maj_at_n"]:.3f}, pass@16 {d["pass_at_n"]:.3f}, '
                    f'truncated {d["truncated"]}, parse failures {d["parse_failures"]}' for v, d in sc['variants'].items())
    log('COMPLETE: ' + msg + ' (zero-shot: it 0.485, pt 0.002)')
    try:
      jobman('lifecycle', experiment=EXPERIMENT_ID, state='COMPLETED',
             note=f'{msg}; manifest {MANIFEST_SHA}; summary {RUN_DIR}/results/summary.json; W&B {final["wandb"]}')
    except Exception as e:  # pylint: disable=broad-except
      self.state['lifecycle_error'] = str(e)[-300:]
    if pool_member():
      with pool_lock():
        d = pool()
        d['priority'] = [r for r in d['priority'] if r != POOL_RUN]
        d['decided'].setdefault('aimem_joins', {})['left_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        t = POOL_FILE.with_suffix('.json.tmp')
        t.write_text(json.dumps(d, indent=2))
        t.replace(POOL_FILE)
        write_intent(waiting=False)
      log('left the us-east5 pool (AIMEM removed from priority)')

  # ------------------------------------------------------------------------------------------------ main loop
  def tick(self):
    self.verdicts = {}
    try:
      self.lifecycle = jobman('lifecycles', experiments=[EXPERIMENT_ID])[EXPERIMENT_ID]
    except Exception as e:  # pylint: disable=broad-except
      self.state['lifecycle_error'] = str(e)[-300:]
    try:
      self.pause_at_launch()
    except Exception:  # pylint: disable=broad-except
      log(f'pause_at_launch error: {traceback.format_exc()[-1500:]}')
    for p in list(self.placements()):
      try:
        self.drive(p)
      except Exception:  # pylint: disable=broad-except
        log(f'drive {p["session"]} error: {traceback.format_exc()[-1500:]}')
    self.retry_uploads()
    if len(self.done()) >= len(self.jobs):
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
    now = time.time()
    a = self.state['agg'].get('all') or {}
    phase = ('COMPLETED' if self.state.get('final') else 'BLOCKED' if self.state['inspection'].get('blocker') else
             'RUNNING' if any(p['phase'] == 'RUNNING' for p in self.placements()) else
             'STAGING' if self.placements() else 'PENDING_CAPACITY')
    st = dict(at=now, experiment=EXPERIMENT_ID, phase=phase, lifecycle=self.lifecycle, manifest_sha256=MANIFEST_SHA,
              controller=dict(code_sha=CODE_SHA, pid=os.getpid()), progress=dict(jobs_done=len(self.done()), jobs_total=len(self.jobs), problems_done=a.get('problems', 0), problems_total=30,
                                                                                 samples=a.get('samples', 0), unit='scored AIME samples',
                                                                                 avg_accuracy=(a['correct'] / a['samples']) if a.get('samples') else None,
                                                                                 truncation_rate=(a['truncated'] / a['samples']) if a.get('samples') else None,
                                                                                 tokens_per_sample=(a['tokens'] / a['samples']) if a.get('samples') else None,
                                                                                 agg=a),
              paused_for_this_run=self.state.get('paused_for_this_run'), upload_pending=len(self.state.get('upload_pending', {})),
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
    log(f'supervisor start: code {CODE_SHA} manifest {MANIFEST_SHA[:12]} bundle {self.bundle["key"]} runtime {RUNTIME_KEY}; '
        f'{len(self.done())}/{len(self.jobs)} jobs already collected')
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
