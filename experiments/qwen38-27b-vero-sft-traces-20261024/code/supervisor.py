"""Controller supervisor of qwen38-27b-vero-sft-traces-20261024 (user unit qwen38-27b-vero-sft-traces.service).

Qwen3.8-27B teacher traces for SFT on Vero-600k (code/manifest.json). User 2026-10-24: "10k per category. 3 samples each.
need to do SFT on all" -> "actually no, we want 60k per domain" (= 60k traces per domain: 20k prompts x 3 samples, Chart
and OCR + Spatial reasoning and action); "use qwen3.8-27b's official one" -> "No system + boxed suffix"; reasoning effort
"xhigh"; v5p max_num_seqs "128, fall back 64/32"; pool "Top (before SAMP)"; Europe "Yes, same as ChartQA"; "use all of my
v6e-32 available right now" + "Stop A and B now" -> "At trace-run launch" (pause_at_launch below).

Capacity: every free, READY, idle us-east5 pool slot (POOL_RUN VEROSFT, top of pool.json), the us-east5 v6e-8 slots the
board reserves for this experiment, and europe-west4 slots no other experiment owns; several placements at once (user:
"use all of my v6e-32"). Until the two inspection jobs pass, only one placement runs. A slot is claimed only when READY,
healthy, unclaimed and every host's TPU device files are idle; a failed SSH never counts as idle.

Per placement each host runs an independent engine (per-host split env on multi-host slices). Jobs are <=64 selected rows
of one Vero-600k shard; the host downloads the shard from Hugging Face (pinned revision), generates 3 samples per prompt,
scores them with Vero's matchers (trace_score.py) and uploads <seq>.jsonl.gz create-once to its own region's bucket; the
controller collects only the summary (lease + ids checked) and never downloads job files; a summary with no upload location fails the
part. Older results/jobs/ files are from jobs collected before 2026-10-28. Failures return the job to the queue and
count per TPU instance; retries never stop on a count unless JOBMAN_RETRY_LIMIT is set. On completion: summary, W&B,
COMPLETED, leave the pool, set the experiments paused for this run back to ACTIVE.
Status: <run-dir>/supervisor-status.json (atomic).
"""
import concurrent.futures
import fcntl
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

MANIFEST_BYTES = (HERE / 'manifest.json').read_bytes()
MANIFEST = json.loads(MANIFEST_BYTES)
MANIFEST_SHA = hashlib.sha256(MANIFEST_BYTES).hexdigest()
EXPERIMENT_ID = MANIFEST['jobman_experiment']
RUN_DIR = Path(MANIFEST['outputs']['run_dir'])
CODE_SHA = hashlib.sha256(b''.join((HERE / n).read_bytes() for n in ('supervisor.py', 'jobman_ops.py', 'trace_score.py', 'partial_score.py', 'runner.py', 'tracked.py',
                                                                     'host_setup.sh')) + MANIFEST_BYTES).hexdigest()[:16]
TPU_USER = 'rebecca'  # login and home on the TPUs, whichever controller account runs this (vis-della's is rc1254)
TPU_HOME = f'/home/{TPU_USER}'
HOST_BASE = f'{TPU_HOME}/qwen38-vero-sft'
MODEL_BASE = f'{TPU_HOME}/qwen38-chartqa/models'  # shared with the ChartQA eval: a host that ran it reuses the 52 GB download
PROJECT, REGION, BUCKET = 'vision-mix', 'us-east5', 'rebecca_east5'
SSH_KEY = '/home/rebecca/.ssh/google_compute_engine'
JOBMAN_PY = '/home/rebecca/.venvs/jobman-v4/bin/python'
BOARD = 'http://127.0.0.1:8787/api/snapshot'
UNIT = 'q38sft'
TICK = 60
# User 2026-10-24: "is it possible to run it on europe v6e-8 instead" -> chose "Add Europe as fallback": europe-west4 slots that no
# other experiment owns, one non-pool placement at a time (us-east5 v6e-8 preferred). Model/dataset come from Hugging Face to
# the host; the compile cache stays in that region's bucket; only SSH control and the collected text cross regions.
REGIONS = {'us-east5': dict(bucket='rebecca_east5', zones=MANIFEST['capacity']['zones'], non_pool=MANIFEST['capacity']['non_pool_accelerators'],
                            unowned_ok=False),
           'europe-west4': dict(bucket='rebecca_europe_west4', zones=['europe-west4-a'], non_pool=['v6e-8', 'v6e-16', 'v6e-32'], unowned_ok=True)}
# v6e-16 (4 hosts x 4 chips) runs the same per-host TP4 engines as the other multi-host slices (topology change, same semantics)
LAYOUTS = dict(MANIFEST['engine']['layouts'], **{'v6e-16': dict(parts=4, chips_per_part=4, tp=4, split=True)})
UNOWNED_OK_EAST5 = set(MANIFEST['capacity'].get('us_east5_unowned_ok', []))
POOL_ACCS = MANIFEST['capacity']['pool_accelerators']
NONPOOL_ACCS = MANIFEST['capacity']['non_pool_accelerators']
PREFERENCE = ['v5p-64', 'v6e-64', 'v6e-32', 'v5p-32', 'v6e-16', 'v5p-16', 'v6e-8']


# max_num_seqs per accelerator (user 2026-10-24: v5p "128, fall back 64/32"; v6e stays at the 32/16 ChartQA proved, Vero saw
# VMEM exhaustion at >=64 on v6e). A RESOURCE_EXHAUSTED disables that setting for the accelerator; the next one is used.
SEQS = {'v5p-64': [128, 64, 32], 'v5p-32': [128, 64, 32], 'v5p-16': [128, 64, 32], 'v6e-64': [32, 16], 'v6e-32': [32, 16], 'v6e-16': [32, 16], 'v6e-8': [32, 16]}
SEQS_TORCHTPU = {'v5p-64': [64, 32], 'v5p-32': [64, 32], 'v5p-16': [64, 32], 'v6e-64': [32, 16], 'v6e-32': [32, 16], 'v6e-16': [32, 16], 'v6e-8': [32, 16]}


def region_of_uri(uri):
  return next((r for r, x in REGIONS.items() if uri.startswith(f'gs://{x["bucket"]}/')), None)


def region_of(zone):
  return zone.rsplit('-', 1)[0]
SPLIT_ENV = dict(TPU_PROCESS_BOUNDS='1,1,1', TPU_CHIPS_PER_PROCESS_BOUNDS='2,2,1', TPU_PROCESS_PORT='8476', TPU_VISIBLE_CHIPS='0,1,2,3',
                 TPU_PROCESS_ADDRESSES='127.0.0.1:8476', CLOUD_TPU_TASK_ID='0')
# Engine env generation: parts started under an older one are restarted (not counted as failures) while still loading.
# v2 (2026-10-24): parallel precompile (tpu-inference compiles serially by default; ~55 min cold on v6e-32, and spot v6e-32s
# were lost at 56 min) + partial compile-cache publication during the load.
ENGINE_ENV = dict(MANIFEST['engine_env'])  # v3: also cache every compile (sub-second per-op vision compiles were never saved)
ENV_VERSION = 3
PARTIAL_CACHE_EVERY = 600
RUNNING_CACHE_EVERY = 1800  # vision-encoder programs compile per new image size during generation: keep saving them
# user 2026-10-25 "do jigsaw 2D, jigsaw 3D and spatial_ssrl the last. also, try to score them"
LAST_CONFIGS = ('spatial_action-visual_jigsaw_2d', 'spatial_action-visual_jigsaw_3d', 'spatial_action-spatial_ssrl')
JOB_PROMPTS = 64          # selected rows of one shard per job (x 3 samples)
INSPECT = {'inspect-chart': 'chart_ocr-chartqa_difficulty', 'inspect-spatial': 'spatial_action-visual_jigsaw_2d'}  # 4 rows each
OUTSTANDING = 2           # jobs queued per host
# Manifest v8 judge jobs (user 2026-10-30, "Now, lower priority"): a host takes one judge job after every JUDGE_EVERY generation
# jobs (or whenever no generation job is left), only for sources in its own region and only on a judge-capable bundle.
JUDGE_EVERY = 3
INSPECT_JUDGE_SKIP = {'judge-inspect-chart', 'judge-inspect-spatial'}  # 4-row jobs: too small to inspect the judge on
SETUP_DEADLINE = 3 * 3600
LOAD_DEADLINE = 2 * 3600  # engine load + first compile
JOB_DEADLINE = 8 * 3600
STALE_BEAT = 10 * 60
POOL_SKIP = 600
SLOT_RETRY = 600          # after a failed placement, its slot waits this long

# ------------------------------------------------------------------------------- shared us-east5 pool (2026-10-23)
POOL_DIR = Path('/home/rebecca/grpo-gsm8k-20260912/pt98k-rlvr-20261020')
POOL_FILE = POOL_DIR / 'pool.json'
POOL_RUN = 'VEROSFT'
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
  cmd = ['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', f'{TPU_USER}@{p["tpu_name"]}', f'--project={PROJECT}', f'--zone={p["zone"]}', f'--worker={worker}',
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
          f'sudo -n systemd-run --uid={TPU_USER} --collect --unit={unit} --property=WorkingDirectory={workdir} '
          f'--property=LimitMEMLOCK=infinity --property=LimitNOFILE=1048576 '
          f'--property=StandardOutput=append:{log_path} --property=StandardError=append:{log_path} {setenv} '
          + ' '.join(shlex.quote(c) for c in command) + f' && echo {unit}')


def bundle_files():
  return ['runner.py', 'tracked.py', 'host_setup.sh', 'manifest.json', 'trace_score.py', 'partial_score.py', 'web_action_lenient.py', 'judge.py'] + sorted(
      str(f.relative_to(HERE)) for f in (HERE / 'vero_reward').glob('*.py'))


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


def build_jobs():
  """Jobs from selection.jsonl: two 4-row inspection jobs, then <=JOB_PROMPTS rows of one shard each (file order)."""
  sel = [json.loads(x) for x in (HERE / 'selection.jsonl').read_text().splitlines()]
  assert hashlib.sha256((HERE / 'selection.jsonl').read_bytes()).hexdigest() == MANIFEST['selection']['sha256']
  by_file = {}
  for r in sel:
    by_file.setdefault(r['file'], []).append(r)
  jobs, used = [], set()
  for jid, config in INSPECT.items():
    f = min(x for x in by_file if x.startswith(config + '/'))
    rows = by_file[f][:4]
    used.update(r['id'] for r in rows)
    jobs.append(dict(job_id=jid, file=f, rows=[r['row'] for r in rows], ids=[r['id'] for r in rows], category=rows[0]['category'],
                     config=config, keep_prompt=True))
  for f, rows in sorted(by_file.items()):
    rows = [r for r in rows if r['id'] not in used]
    for i in range(0, len(rows), JOB_PROMPTS):
      part = rows[i:i + JOB_PROMPTS]
      jobs.append(dict(job_id=f'{f.replace("/", "_").removesuffix(".parquet")}-r{part[0]["row"]:05d}', file=f, rows=[r['row'] for r in part],
                       ids=[r['id'] for r in part], category=part[0]['category'], config=part[0]['config'], keep_prompt=False))
  assert sum(len(j['ids']) for j in jobs) == len(sel) and len({i for j in jobs for i in j['ids']}) == len(sel)
  topup = HERE / 'topup.json'  # manifest v5: extra-sample jobs for unsolved prompts (user: "i want those sources well represented")
  if topup.exists():
    assert hashlib.sha256(topup.read_bytes()).hexdigest() == MANIFEST['topup']['sha256']
    jobs += json.loads(topup.read_text())['jobs']
  extend = HERE / 'extend.json'  # manifest v6: every remaining row of both domains (user 2026-10-26: distill more, filter to 60k)
  if extend.exists():
    assert hashlib.sha256(extend.read_bytes()).hexdigest() == MANIFEST['extend']['sha256']
    jobs += json.loads(extend.read_text())['jobs']
  resample = HERE / 'resample.json'  # manifest v7: 8 more samples for still-unsolved spatial prompts (user 2026-10-29 "do 1 and 2")
  if resample.exists():
    assert hashlib.sha256(resample.read_bytes()).hexdigest() == MANIFEST['resample']['sha256']
    jobs += json.loads(resample.read_text())['jobs']
  resample2 = HERE / 'resample2.json'  # manifest v9: 8 more samples on game_QA + jigsaw_2d rows with no surviving trace (user 2026-11-01)
  if resample2.exists():
    assert hashlib.sha256(resample2.read_bytes()).hexdigest() == MANIFEST['resample2']['sha256']
    jobs += json.loads(resample2.read_text())['jobs']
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
    self.refresh_judge_jobs()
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
    held = set(self.state.get('hold_phases') or [])  # user 2026-10-26 "pause the top up runs for now": those phases are not dispatched
    probe = set(self.state.get('judge_probe') or [])  # named judge jobs that run during the judge hold, to diagnose its parse failures
    held_regions = set(self.state.get('judge_hold_regions') or [])  # judge jobs of these regions stay held; europe-west4 2026-11-01, parse failures there only
    todo = [j for jid, j in self.jobs.items() if jid not in done and jid not in busy and
            (jid in probe or (j.get('phase', 'main') not in held and j.get('region') not in held_regions))]
    return sorted(todo, key=lambda j: j['config'] in LAST_CONFIGS)  # stable: file order within each group

  def refresh_judge_jobs(self):
    """Manifest v8: one judge job per collected generation job (audit tags for its correct traces, judge.py), read from the
    source's own region bucket. Created as sources are collected, so traces distilled later are judged too."""
    if 'judge' not in MANIFEST:
      return
    for d in list(self.state['done_jobs'].values()):
      jid, src = d['job_id'], self.jobs.get(d['job_id'])
      if d.get('kind') == 'judge' or not src or src.get('kind') == 'judge' or not d.get('uri') or f'judge-{jid}' in self.jobs:
        continue
      self.jobs[f'judge-{jid}'] = dict(job_id=f'judge-{jid}', kind='judge', phase='judge', source_job_id=jid, uri=d['uri'], source_sha256=d['sha256'],
                                       region=region_of_uri(d['uri']), file=src['file'], rows=src['rows'], ids=src['ids'], category=src['category'],
                                       config=src['config'])

  def part_bundle(self, p, k):
    return p['parts'][str(k)].get('bundle_key') or p.get('bundle_key')

  def judge_candidates(self, judges, p, k):
    """Judge jobs host k of p may take: its runner has the current (judge-capable) bundle, the source is in its region, and the
    first judge job is inspected by hand before any other is sent (judge_inspection.passed; that first one is a us-east5 source so
    the controller can read its output in-region)."""
    if p is None or self.part_bundle(p, k) != self.bundle['key']:
      return []
    judges = [j for j in judges if j['region'] == region_of(p['zone'])]
    gate = self.state.setdefault('judge_inspection', {})
    if not gate.get('passed'):
      if gate.get('job_id'):
        return [j for j in judges if j['job_id'] == gate['job_id']]  # re-sent only if its first attempt was lost
      east = [j for j in judges if j['region'] == 'us-east5' and j['job_id'] not in INSPECT_JUDGE_SKIP]
      # ssrl (MC + orderings, ~5k-token traces) with >= 40 prompts, so the inspection sees ~100 judged traces
      return sorted(east, key=lambda j: (j['config'] != 'spatial_action-spatial_ssrl', len(j['ids']) < 40))[:1]
    return judges

  def inspection_passed(self):
    return all((self.state['inspection'].get(jid) or {}).get('passed') for jid in INSPECT)

  def next_job(self, last_file=None, p=None, k=None):
    todo = self.pending()
    if not self.inspection_passed():
      todo = [j for j in todo if j['job_id'] in INSPECT]
    judges = self.judge_candidates([j for j in todo if j.get('kind') == 'judge'], p, k)
    todo = [j for j in todo if j.get('kind') != 'judge']
    part = p['parts'][str(k)] if p is not None else {}
    # user 2026-11-01 "prioritize the top off runs": with judge_after_generation set, judge jobs only once no generation job is waiting
    if judges and (not todo or (not self.state.get('judge_after_generation') and part.get('since_judge', JUDGE_EVERY) >= JUDGE_EVERY)):  # a fresh host may start with one
      j = ([x for x in judges if x['file'] == last_file] or judges)[0]
      part['since_judge'] = 0
      gate = self.state.setdefault('judge_inspection', {})
      if not gate.get('passed') and not gate.get('job_id'):
        gate.update(job_id=j['job_id'], dispatched_at=time.time(), session=p['session'])
        log(f'judge inspection job {j["job_id"]} sent to {p["session"]} host {k}; other judge jobs wait for its inspection')
      return dict(j, lease=uuid.uuid4().hex[:12])
    if not todo:
      return None
    part['since_judge'] = part.get('since_judge', 0) + 1
    if any(j['config'] not in LAST_CONFIGS for j in todo):
      todo = [j for j in todo if j['config'] not in LAST_CONFIGS]  # the LAST_CONFIGS shards only once nothing else is left
    same = [j for j in todo if j['file'] == last_file]  # shard locality: the host already holds that parquet
    j = (same or todo)[0]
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

  def stage_bundle(self, p):
    """Copy the current code bundle to every host of p (once per bundle key); later parts start from it."""
    b = self.bundle
    src = f'{HOST_BASE}/src/{b["key"]}'
    have = per_host(p, lambda w: ssh(p, f'test -f {src}/.staged && echo STAGED || echo NONE', w, timeout=120).stdout.strip().splitlines()[-1])
    if any(h == 'NONE' for h in have):
      remote = f'/tmp/{UNIT}-bundle-{b["key"]}.tar'
      subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', b['tar'], f'{TPU_USER}@{p["tpu_name"]}:{remote}', f'--project={PROJECT}', f'--zone={p["zone"]}',
                      '--worker=all', f'--ssh-key-file={SSH_KEY}', '--quiet'], check=True, capture_output=True, timeout=1800)
      unpack = (f'set -e; test "$(sha256sum {remote} | cut -c1-64)" = {b["sha256"]}; mkdir -p {src} {HOST_BASE}/run; '
                f'tar -xf {remote} -C {src}; rm -f {remote}; touch {src}/.staged; echo STAGED')
      per_host(p, lambda w: ssh(p, unpack, w, timeout=600))
    p.update(src=src, bundle_key=b['key'])
    return src

  def model_preseed(self, p):
    """Copy the pinned model from the slice's own region bucket before host_setup (2026-11-01: each Hugging Face download of the 52 GB
    model bills ~0.3 GiB of internet egress in TCP ACKs, ~$0.036/host, and preempted slices re-download it). snapshot_download then
    finds the files by sha256 and host_setup still verifies them against the manifest; a failed copy falls back to Hugging Face.
    Linger first: the snap gcloud runs in rebecca's user manager, which is killed with it when the staging SSH session closes."""
    d = f'{MODEL_BASE}/{MANIFEST["model"]["local_name"]}'
    return (f'sudo -n loginctl enable-linger {TPU_USER} || true; mkdir -p {d}; '
            f'gcloud storage cp --no-clobber "gs://{REGIONS[region_of(p["zone"])]["bucket"]}/models/{MANIFEST["model"]["local_name"]}/*" {d}/ '
            f'|| echo MODEL_PRESEED_FAILED; rm -f {d}/*_.gstmp')

  def stage(self, p):
    src = self.stage_bundle(p)
    backend = p.setdefault('backend', backend_of(p['accelerator']))
    rkey = RUNTIME_KEYS[backend]
    unit = f'{UNIT}-setup-{rkey[:8]}'
    log_path = f'{HOST_BASE}/runtime/setup-{rkey}.log'
    start = (f'mkdir -p {HOST_BASE}/runtime; test -f {HOST_BASE}/runtime/setup-{rkey}.json && echo READY && exit 0; '
             f'systemctl is-active --quiet {unit} && echo RUNNING && exit 0; '
             + systemd_run(unit, ['bash', '-c', f'{self.model_preseed(p)}; exec bash {src}/host_setup.sh'],
                           dict(SRC=src, HOST_BASE=HOST_BASE, RUNTIME_KEY=rkey, MODEL_BASE=MODEL_BASE, BACKEND=backend, HOME=TPU_HOME), log_path, src))
    per_host(p, lambda w: ssh(p, start, w, timeout=180))
    p.update(src=src, setup_unit=unit, runtime_key=rkey, setup_started=time.time(), phase='SETUP')

  def setup_status(self, p):
    key = p['runtime_key']
    probe = (f'if test -f {HOST_BASE}/runtime/setup-{key}.json; then echo READY; elif systemctl is-active --quiet {p["setup_unit"]}; then '
             f'echo "RUNNING $(grep -o "SETUP_PHASE=[a-z_]*" {HOST_BASE}/runtime/setup-{key}.log | tail -1)"; else echo STOPPED; '
             f'tail -n 15 {HOST_BASE}/runtime/setup-{key}.log; fi')
    return per_host(p, lambda w: ssh(p, probe, w, timeout=120, check=False).stdout.strip())

  def task(self, p, k):
    m = MANIFEST
    return dict(root=f'{p["run"]}/p{k}', worker=k, session=p['session'], src=p['src'], backend=p.get('backend', 'tpu_inference'),
                model_dir=f'{MODEL_BASE}/{m["model"]["local_name"]}',
                dataset_repo=m['dataset']['repo'], dataset_revision=m['dataset']['revision'], shard_cache=f'{HOST_BASE}/shards',
                shard_cache_bytes=m['engine']['shard_cache_gib'] * 2**30, suffix=m['protocol']['suffix'], suffix_separator=m['protocol']['suffix_separator'],
                seed_salt=m['decoding']['seed_salt'], image_side_grid=m['protocol']['image_side_grid'], tensor_parallel_size=p['tp'],
                output_prefix=self.regional_prefix(p),
                engine=dict(max_model_len=m['engine']['max_model_len'], max_num_batched_tokens=m['engine']['max_num_batched_tokens'],
                            max_num_seqs=p['parts'][str(k)].get('max_num_seqs', m['engine']['max_num_seqs']), hbm_utilization=m['engine']['hbm_utilization'],
                            seed=m['engine']['seed']),
                sampling={x: m['decoding'][x] for x in ('n', 'max_new_tokens', 'temperature', 'top_p', 'top_k', 'min_p', 'presence_penalty',
                                                        'repetition_penalty')}, manifest_sha256=MANIFEST_SHA)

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
    ssh(p, f'sudo -n systemctl stop {self.unit_name(p, k)} 2>/dev/null; true', k, timeout=120, check=False)  # this host's own older runner must not block its restart
    idle = ssh(p, 'd=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); if sudo -n fuser $d >/dev/null 2>&1; then echo BUSY; else echo IDLE; fi',
               k, timeout=120).stdout.strip().splitlines()[-1]
    if idle != 'IDLE':
      raise RuntimeError(f'host {k} chips not idle at start')
    if p.get('bundle_key') != self.bundle['key']:
      self.stage_bundle(p)  # code-only change (same runtime key): the host's venv and model are reused
    part['bundle_key'] = p['bundle_key']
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
    env = dict(HOME=TPU_HOME, PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false', HF_HUB_ENABLE_HF_TRANSFER='1', HF_HUB_OFFLINE='0',
               EVAL_TASK=f'{root}/task.json', **(SPLIT_ENV if p['split'] else {}))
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
    if p['resource_id'] in self.state.get('drain', {}):
      return  # draining for a handoff: no new jobs; the in-flight ones are collected, then the placement closes (drive)
    if self.part_bundle(p, k) != self.bundle['key']:
      return  # older runner: no new jobs; restarted on the current bundle once its in-flight jobs are collected (drive)
    while len(part['jobs']) < (1 if not self.inspection_passed() else OUTSTANDING):
      job = self.next_job(last_file=part.get('last_file'), p=p, k=k)
      if job is None:
        return
      seq = f'{part["next_seq"]:04d}'
      put(p, f'{p["run"]}/p{k}/jobs/{seq}.json', json.dumps(job), k)
      part['jobs'][seq] = dict(job, dispatched_at=time.time())
      part['next_seq'] += 1
      part['last_file'] = job['file']
      self.save()

  def regional_prefix(self, p):
    """User 2026-10-25 "for the europe ones, let europe tpu do it": a slice uploads its job files to its own region's bucket and sends
    the controller only the summary (counts, scores, uri, sha256). User 2026-10-28 "for this controller don't download these then
    because this is no longer in us-east5": us-east5 slices do the same (gs://rebecca_east5/sft/<exp>/<manifest>/jobs, the object
    names the controller used to write), so the controller (moving to vis-della) never downloads job files."""
    reg = region_of(p['zone'])
    return f'gs://{REGIONS[reg]["bucket"]}/sft/{EXPERIMENT_ID}/{MANIFEST_SHA[:12]}/jobs'

  def bump(self, key, rec):
    """Running aggregates per category / config / reward type (records stay on disk and in the bucket, not in memory)."""
    a = self.state['agg'].setdefault(key, dict(prompts=0, samples=0, tokens=0, format_ok=0, correct=0, any_correct=0, truncated=0, errors=0))
    a['prompts'] += 1
    a['errors'] += bool(rec.get('error'))
    sm = rec.get('samples') or []
    a['samples'] += len(sm)
    a['tokens'] += sum(x['completion_tokens'] for x in sm)
    a['format_ok'] += sum(x['format_ok'] for x in sm)
    a['correct'] += sum(x['accuracy'] == 1.0 for x in sm)
    a['any_correct'] += any(x['accuracy'] == 1.0 for x in sm)
    a['truncated'] += sum(x['finish_reason'] == 'length' for x in sm)

  def collect(self, p, k, seq, summary):
    job = p['parts'][str(k)]['jobs'][seq]
    if summary['lease'] != job['lease']:
      raise RuntimeError(f'lease mismatch on {job["job_id"]}')
    if not summary.get('uri'):  # every runner gets output_prefix; job files are never downloaded to the controller (billed egress from vis-della)
      raise RuntimeError(f'summary of {job["job_id"]} has no upload location')
    return self.collect_regional(p, k, seq, job, summary)

  def collect_regional(self, p, k, seq, job, summary):
    """A job whose file stayed in its slice's region: only the summary crosses (ids checked; counts and partial scores merged)."""
    assert summary.get('ids') == job['ids'], 'ids differ from the job'
    judge = job.get('kind') == 'judge'
    part = p['parts'][str(k)]
    del part['jobs'][seq]
    self.state['done_jobs'][job['job_id']] = dict(**(dict(kind='judge', source_job_id=job['source_job_id']) if judge else {}),job_id=job['job_id'], at=time.time(), session=p['session'], accelerator=p['accelerator'], host=k,
                                                  prompts=summary['prompts'], samples=summary.get('samples'), seconds=summary.get('seconds'),
                                                  tokens=summary.get('generated_tokens'), correct=summary.get('correct'), errors=summary.get('errors'),
                                                  sha256=summary['sha256'], file=None, uri=summary['uri'], region=region_of(p['zone']),
                                                  max_num_seqs=part.get('max_num_seqs'))
    agg = dict(summary.get('agg') or {})
    if judge:  # audit counts only under judge:<key>; never mixed into the trace aggregates
      agg = {f'judge:{key}': a for key, a in agg.items()}
      gate = self.state.setdefault('judge_inspection', {})
      if gate.get('job_id') == job['job_id'] and not gate.get('passed'):
        gate.update(collected_at=time.time(), uri=summary['uri'])
        log(f'judge inspection job {job["job_id"]} collected ({summary["uri"]}): waiting for its inspection before other judge jobs')
    else:
      for key in list(agg):
        agg[f'{job.get("phase", "main")}:{key}'] = dict(agg[key])
    for key, a in agg.items():
      t = self.state['agg'].setdefault(key, {})
      for m, v in a.items():
        t[m] = t.get(m, 0) + v
    if summary.get('partial_total'):
      t = self.state['agg'].setdefault(f'partial/{job["config"]}', dict(samples=0, position_accuracy_sum=0.0, exact=0, boxed=0, text_fallback=0, none=0))
      for m, v in summary['partial_total'].items():
        t[m] = t.get(m, 0) + v
    p['progress_at'] = time.time()
    self.state['node_failures'][p['node_id']]['count'] = 0
    self.state['validated'][p['accelerator']] = True
    self.save()
    a = self.state['agg'].get('all', {})
    log(f'{p["session"]} host {k}: collected {job["job_id"]} in-region ({summary["prompts"]} prompts, {summary.get("seconds", 0):.0f}s, '
        f'{summary.get("generated_tokens")} tokens, {summary.get("correct")} correct; file {summary["uri"]}); {len(self.done())}/{len(self.jobs)} jobs, '
        f'{a.get("prompts", 0)} prompts')
    self.wandb_log()
    return True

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
      self.state.setdefault('seqs_disabled', {}).setdefault(f'{p["accelerator"]}:{p.get("backend", "tpu_inference")}', []).append(seqs)
      log(f'{p["accelerator"]}: max_num_seqs {seqs} ran out of memory; next start uses {self.seqs_for(p["accelerator"])}')
    part.update(jobs={}, phase='FAILED', failed_at=time.time(), failure=reason[:500], logs=str(dest))
    f = self.state['node_failures'][p['node_id']]
    f['count'] += 1
    f['history'] = (f['history'] + [dict(at=time.time(), session=p['session'], host=k, reason=reason[:400], logs=str(dest))])[-30:]
    self.save()
    log(f'{p["session"]} host {k} failed ({f["count"]} without progress on node {p["node_id"]}): {reason[:300]}; '
        f'jobs back to the queue: {returned}; log tail: {tail[-600:]!r}')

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
      if part['phase'] in ('WAITING', 'FAILED') and (k == 0 or validated) and self.pending():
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
      if part['phase'] == 'RUNNING' and not part['jobs'] and self.part_bundle(p, k) != self.bundle['key']:
        # manifest v8: an older runner cannot run judge jobs; restart it on the current bundle between jobs (never mid-job)
        ssh(p, f'sudo -n systemctl stop {self.unit_name(p, k)} 2>/dev/null; true', k, timeout=120, check=False)
        part.update(phase='WAITING', upgraded_from=self.part_bundle(p, k))
        log(f'{p["session"]} host {k}: runner restarting on bundle {self.bundle["key"]} (was {part["upgraded_from"]}; no job in flight)')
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
    # handoff drain (2026-10-27, user "the eval could run on ..." -> "yes do this"): close once the in-flight jobs are collected,
    # and keep the slot out of capacity() while it is handed to the other experiment
    drain = self.state.get('drain', {}).get(p['resource_id'])
    if drain and not any(x['jobs'] for x in p['parts'].values()):
      self.state['slot_wait'][p['resource_id']] = time.time() + 6 * 3600
      self.close(p, f'drained for handoff: {drain}')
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
        self.wb = wandb.init(entity=w['entity'], project=w['project'], id=rid, resume='allow', name=f'qwen38-27b-vero-sft-traces-{MANIFEST_SHA[:12]}',
                             config=dict(manifest_sha256=MANIFEST_SHA, manifest=MANIFEST), dir=str(RUN_DIR / 'wandb'))
        self.state['wandb'] = dict(id=rid, url=self.wb.url, verified_at=time.time())
        log(f'W&B run {self.wb.url}')
      flat = {}
      for key, a in self.state['agg'].items():
        if key in ('judge:all', 'judge:chart_ocr', 'judge:spatial_action'):
          flat.update({f'{key.replace(":", "/")}/{m}': v for m, v in a.items()})
        elif key in ('all', 'chart_ocr', 'spatial_action'):
          flat.update({f'{key}/{m}': v for m, v in a.items()})
          if a['samples']:
            flat.update({f'{key}/format_rate': a['format_ok'] / a['samples'], f'{key}/accuracy': a['correct'] / a['samples'],
                         f'{key}/tokens_per_sample': a['tokens'] / a['samples']})
      self.wb.log(dict(flat, jobs_done=len(self.done())))
      if final:
        self.wb.summary.update(dict(final, manifest_sha256=MANIFEST_SHA))
        self.wb.finish()
        self.wb = None
    except Exception as e:  # pylint: disable=broad-except
      self.state['wandb_error'] = str(e)[-300:]

  def pause_at_launch(self):
    """User 2026-10-24: "Stop A and B now" -> "At trace-run launch". Once, at this supervisor's first tick with the lifecycle
    ACTIVE: set each listed experiment PAUSED in Jobman (no relaunch or new placement), and for a run that is training, file
    its supported planned stop (relaunch-request.json) so it stops right after its next committed checkpoint (no lost steps)
    and, being PAUSED, does not relaunch. They are set back to ACTIVE when this run completes."""
    if self.state.get('paused_for_this_run') is not None or self.lifecycle != 'ACTIVE':
      return
    done = {}
    for exp, run_dir in MANIFEST['capacity']['pause_at_launch'].items():
      note = (f'PAUSED {time.strftime("%Y-%m-%d %H:%MZ", time.gmtime())} for {EXPERIMENT_ID} (user 2026-10-24: "use all of my v6e-32 available right now", '
              f'"Stop A and B now" -> "At trace-run launch"); stops after its next committed checkpoint; set back to ACTIVE when the trace run completes.')
      jobman('lifecycle', experiment=exp, state='PAUSED', note=note)
      f = Path(run_dir) / 'controller-state.json'
      st = json.loads(f.read_text()) if f.exists() else {}
      step = int(st.get('optimizer_step') or 0)
      if st.get('attempt'):
        req = dict(after_step=step, reason=f'pause for {EXPERIMENT_ID} (Qwen3.8 SFT traces)', approval='user 2026-10-24: "Stop A and B now" -> "At trace-run launch"',
                   requested_by=EXPERIMENT_ID, at=time.time())
        f = Path(run_dir) / 'relaunch-request.json'
        if not f.exists():
          t = f.with_suffix('.json.tmp')
          t.write_text(json.dumps(req, indent=1))
          t.replace(f)
      done[exp] = dict(at=time.time(), step=step, attempt=bool(st.get('attempt')), phase=st.get('phase'))
      log(f'paused {exp} at step {step} ({st.get("phase")}){"; planned stop after its next committed checkpoint filed" if st.get("attempt") else ""}')
    self.state['paused_for_this_run'] = done
    self.save()

  def resume_paused(self):
    for exp in (self.state.get('paused_for_this_run') or {}):
      if exp in self.state.setdefault('resumed', {}):
        continue
      try:
        # User 2026-10-26: "cancel RLVR A, B, and C runs" -> only resume an experiment that is still PAUSED (never one abandoned/completed since).
        now = jobman('lifecycles', experiments=[exp]).get(exp)
        if now != 'PAUSED':
          self.state['resumed'][exp] = time.time()
          log(f'{exp} not resumed: lifecycle is {now}, not PAUSED')
          continue
        jobman('lifecycle', experiment=exp, state='ACTIVE', note=f'Resumed by {EXPERIMENT_ID} on completion (user 2026-10-24: paused "At trace-run launch").')
        self.state['resumed'][exp] = time.time()
        log(f'{exp} set back to ACTIVE')
      except Exception as e:  # pylint: disable=broad-except
        self.state.setdefault('resume_errors', {})[exp] = str(e)[-300:]

  def finalize(self):
    if self.state.get('final') or len(self.done()) < len(self.jobs):
      return
    index = [dict(job_id=d['job_id'], file=d['file'], uri=d['uri'], sha256=d['sha256'], prompts=d['prompts'], samples=d['samples'])
             for d in sorted(self.state['done_jobs'].values(), key=lambda d: d['job_id']) if d.get('kind') != 'judge']
    a = self.state['agg']
    final = dict(manifest_sha256=MANIFEST_SHA, manifest=str(HERE / 'manifest.json'), jobs=len(index), index=str(RUN_DIR / 'results' / 'index.json'),
                 prompts=a['all']['prompts'], samples=a['all']['samples'], tokens=a['all']['tokens'],
                 format_rate=a['all']['format_ok'] / max(1, a['all']['samples']), accuracy=a['all']['correct'] / max(1, a['all']['samples']),
                 prompts_with_a_correct_sample=a['all']['any_correct'], truncated=a['all']['truncated'], errors=a['all']['errors'],
                 by_category={c: a[c] for c in ('chart_ocr', 'spatial_action') if c in a},
                 bucket_prefix=f'{MANIFEST["outputs"]["bucket_prefix"]}/{MANIFEST_SHA[:12]}/jobs/', wandb=self.state['wandb'].get('url'),
                 judge={key[len('judge:'):]: v for key, v in a.items() if key.startswith('judge:')},
                 completed_at=time.time())
    atomic(RUN_DIR / 'results' / 'index.json', index)
    atomic(RUN_DIR / 'results' / 'summary.json', final)
    self.state['final'] = final
    self.save()
    self.wandb_log(final={k: v for k, v in final.items() if not isinstance(v, dict)})
    log(f'COMPLETE: {final["prompts"]} prompts, {final["samples"]} samples, format {final["format_rate"]:.3f}, accuracy {final["accuracy"]:.3f}, '
        f'{final["prompts_with_a_correct_sample"]} prompts with >=1 correct sample')
    try:
      jobman('lifecycle', experiment=EXPERIMENT_ID, state='COMPLETED',
             note=f'{final["samples"]} traces for {final["prompts"]} prompts; format {final["format_rate"]:.3f}, accuracy {final["accuracy"]:.3f}; '
                  f'manifest {MANIFEST_SHA}; summary {RUN_DIR}/results/summary.json; W&B {final["wandb"]}')
    except Exception as e:  # pylint: disable=broad-except
      self.state['lifecycle_error'] = str(e)[-300:]
    self.resume_paused()
    if pool_member():
      with pool_lock():
        d = pool()
        d['priority'] = [r for r in d['priority'] if r != POOL_RUN]
        d['decided'].setdefault('verosft_joins', {})['left_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        t = POOL_FILE.with_suffix('.json.tmp')
        t.write_text(json.dumps(d, indent=2))
        t.replace(POOL_FILE)
        write_intent(waiting=False)
      log('left the us-east5 pool (VEROSFT removed from priority)')

  # ------------------------------------------------------------------------------------------------ main loop
  def tick(self):
    self.verdicts = {}
    self.refresh_judge_jobs()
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
              controller=dict(code_sha=CODE_SHA, pid=os.getpid()), progress=dict(jobs_done=len(self.done()), jobs_total=len(self.jobs), prompts_done=a.get('prompts', 0),
                                                                                 prompts_total=sum(len(j['ids']) for j in self.jobs.values() if j.get('kind') != 'judge'),
                                                                                 judge=dict(done=sum(d.get('kind') == 'judge' for d in self.state['done_jobs'].values()),
                                                                                            total=sum(j.get('kind') == 'judge' for j in self.jobs.values()),
                                                                                            inspection=self.state.get('judge_inspection'),
                                                                                            all=self.state['agg'].get('judge:all')),
                                                                                 samples=a.get('samples', 0), unit='scored teacher traces',
                                                                                 format_rate=(a['format_ok'] / a['samples']) if a.get('samples') else None,
                                                                                 accuracy=(a['correct'] / a['samples']) if a.get('samples') else None,
                                                                                 tokens_per_sample=(a['tokens'] / a['samples']) if a.get('samples') else None,
                                                                                 by_key=self.state['agg']),
              paused_for_this_run=self.state.get('paused_for_this_run'),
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
