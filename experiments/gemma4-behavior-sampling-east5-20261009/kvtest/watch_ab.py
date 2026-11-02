"""Run the KV-cache A/B (kv_ab.py base, then sharded) on the next READY, idle us-east5-b v6e-32 that Qwen3.5 is not using.

Launch only while the Qwen3.5 GRPO run has a live placement elsewhere; stop the test at once if it needs capacity (user
2026-10-10: the eval gives shared slots back). Results are copied to kvtest/results/ after every poll, then compared in
kvtest/results/compare.json. Exits when both variants are complete.
"""
import json, shlex, subprocess, sys, time, traceback
from pathlib import Path
P = Path('/home/rebecca/gemma4-behavior-sampling-east5-20261009'); K = P / 'kvtest'; RES = K / 'results'; OUT = '/home/rebecca/kvtest-out'
sys.path.insert(0, str(P))
import controller as C
QWEN = 'qwen35-4b-base-deepscaler-grpo-20261009'
def log(*a): print(time.strftime('%FT%TZ', time.gmtime()), *a, flush=True)
def done(v):
  f = RES / f'{v}.json'
  return f.exists() and len(json.loads(f.read_text())['runs']) == (2 if v == 'base' else 1)
def nodes():
  p = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'list', '--project=vision-mix', '--zone=us-east5-b', '--format=json'], capture_output=True, text=True, timeout=60)
  return [n for n in json.loads(p.stdout or '[]') if 'rebecca' in C.tpu_name(n) and n['acceleratorType'].endswith('v6e-32')
          and n.get('state') == 'READY' and n.get('health') in (None, 'HEALTHY') and len(n.get('networkEndpoints', [])) == 8]
def qwen_slot():
  try: return json.loads(Path('/home/rebecca/qwen35-4b-deepscaler-grpo-20261009/launch-state.json').read_text()).get('tpu_name')
  except Exception: return None
def push(n, w):
  files = {'kv_ab.py': (K / 'kv_ab.py').read_text(), 'behavior_sampling.py': (P / 'behavior_sampling.py').read_text(),
           'subset.json': (P / 'manifest/subset.json').read_text(), 'sft80.json': (P / 'sources/sft80.json').read_text()}
  code = "import json,sys,pathlib;q=json.load(sys.stdin);d=pathlib.Path(" + repr(str(K)) + ");d.mkdir(parents=True,exist_ok=True)\nfor k,v in q.items():(d/k).write_text(v)"
  C.remote(n, 'python3 -c ' + shlex.quote(code), files, worker=w)
def start(n, w, v):
  cmd = (f'sudo -n systemctl reset-failed kvab-{v} 2>/dev/null; sudo -n systemd-run --collect --uid=rebecca --unit=kvab-{v} --property=WorkingDirectory={K} '
         f'--property=LimitMEMLOCK=infinity --setenv=JAX_PLATFORMS=tpu --setenv=TOKENIZERS_PARALLELISM=false --setenv=PYTHONUNBUFFERED=1 '
         f'/bin/bash -c {shlex.quote(f"exec {C.RT}/venv/bin/python -u {K}/kv_ab.py {v} {OUT} > {K}/{v}.log 2>&1")}')
  C.remote(n, cmd, worker=w, timeout=60)
def stop(n, v):
  for w in range(8):
    try: C.remote(n, f'sudo -n systemctl stop kvab-{v}', worker=w, timeout=60)
    except Exception: pass
def run_variant(n, v):
  from concurrent.futures import ThreadPoolExecutor
  with ThreadPoolExecutor(8) as ex: list(ex.map(lambda w: push(n, w), range(8))); list(ex.map(lambda w: start(n, w, v), range(8)))
  log('started', v, C.tpu_name(n))
  while True:
    time.sleep(30)
    if not C.training_live(QWEN) or qwen_slot() == C.tpu_name(n):
      stop(n, v); log('Qwen3.5 needs capacity: stopped', v); return False
    try:
      st = C.remote(n, f'systemctl is-active kvab-{v}; grep KV_AB {K}/{v}.log | tail -2; tail -c 400 {K}/{v}.log | tail -2', worker=0, timeout=60)
      got = C.remote(n, f'cat {OUT}/{v}.json 2>/dev/null || true', worker=0, timeout=120)
    except Exception as e:
      log('observation failed', str(e)[:200]); return False
    if got.strip(): RES.mkdir(exist_ok=True); (RES / f'{v}.json').write_text(got)
    log(v, ' | '.join(st.strip().splitlines())[-400:])
    if not st.startswith('active'):
      return done(v)
def compare():
  b, s = json.loads((RES / 'base.json').read_text()), json.loads((RES / 'sharded.json').read_text())
  def diff(x, y):
    same = sum(x[k]['tokens'] == y[k]['tokens'] for k in x)
    lp = max(max((abs(a - c) for a, c in zip(x[k]['logprob'], y[k]['logprob'])), default=0) for k in x)
    first = [next((i for i, (a, c) in enumerate(zip(x[k]['tokens'], y[k]['tokens'])) if a != c), None) for k in x]
    return dict(identical_sequences=same, of=len(x), max_abs_logprob_diff_aligned=lp, first_divergence=first)
  A, A2, B = b['runs']['A']['out'], b['runs']['A2']['out'], s['runs']['B']['out']
  r = dict(A_vs_A2=diff(A, A2), A_vs_B=diff(A, B), hbm_after_init=dict(base=b['after_init'], sharded=s['after_init']),
           seconds=dict(A=b['runs']['A']['seconds'], A2=b['runs']['A2']['seconds'], B=s['runs']['B']['seconds']), rules=dict(base=b['cache_batch_rule'], sharded=s['cache_batch_rule']))
  (RES / 'compare.json').write_text(json.dumps(r, indent=1)); log('COMPARE', json.dumps(r)[:1500])
while not (done('base') and done('sharded')):
  try:
    if C.training_live(QWEN):
      for n in nodes():
        if C.tpu_name(n) == qwen_slot(): continue
        with C.DB.transaction() as con: rid = next((r['id'] for r in con.execute('SELECT id FROM resources WHERE tpu_name=?', (C.tpu_name(n),))), None)
        if not rid or any(r['resource_id'] == rid and r['state'] in C.ACTIVE_STATES for r in C.STORE.rows()): continue
        if not all(x.get('idle') for x in C.idle_proof(n, 4)): continue
        log('staging', C.tpu_name(n)); C.stage_hosts(n)
        for v in ('base', 'sharded'):
          if not done(v) and not run_variant(n, v): break
        break
  except Exception: log('error', traceback.format_exc()[-1500:])
  time.sleep(60)
compare()
