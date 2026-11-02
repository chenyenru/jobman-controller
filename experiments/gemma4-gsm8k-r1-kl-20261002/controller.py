"""Recovery controller for gemma4-gsm8k-r1-kl-20261002 across user-authorized placements.

Placements (authorization.json):
  west4-v6e8   europe-west4 v6e-8 requested via Jobman, following recovery renames from the original TPU
  east5-v6e8   rebecca-jobman-olmo3-v6e8-retry4-east5b-rb4bb3c2e16f041b1dd79 (exact name)
  west4-v6e16  europe-west4 v6e-16 requested via Jobman, following recovery renames
Each placement reads its own region's checkpoint/runtime and writes its own region's bucket; nothing crosses regions.
At most one active placement per topology. Single-host placements take a short dynamic queue (top-up each loop);
multi-host placements take a static list from the long end and are relaunched with a new list when it is exhausted.
Unlimited retries (JOBMAN_RETRY_LIMIT restores a cap); failures without progress are counted per TPU instance id.
"""
import gzip, hashlib, io, json, math, os, shlex, subprocess, sys, tarfile, time, uuid
from pathlib import Path

P = Path(__file__).resolve().parent
PROJECT = 'vision-mix'
REMOTE = '/home/rebecca/gemma4-gsm8k-r1-kl-20261002/run'
RT = '/home/rebecca/gemma4-cot6144-eval-runtime'
EXPERIMENT = 'gemma4-gsm8k-r1-kl-20261002'
STATE = P / 'state.json'
JOURNAL = Path('/home/rebecca/queue-recovery-20260914/recover-all-ongoing-journal.json')
CODE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
LEGACY_PROTOCOL_HASH = 'c1d7e212658497ab2a0516a407fea30f673c1fa2630bb1606d5e928ec7e30e84'  # shards collected on west4 v6e-8 before 2026-10-02T22:30Z
PARITY_SHARD = 'human_reference/0000'
PARITY_TOLERANCE = 0.01  # nats/token, aggregate over the parity shard
DYNAMIC_QUEUE = 16
STALE_SECONDS = 1800
REGIONS = {
  'europe-west4': dict(bucket='rebecca_europe_west4', checkpoint='gs://rebecca_europe_west4/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-west4-v1/0/items'),
  'us-east5': dict(bucket='rebecca_east5', checkpoint='gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-validated-v1/0/items'),
}
PLACEMENTS = {
  'west4-v6e8': dict(lineage='rebecca-jobman-europe-west4-v6e8-extra--r2e25837e0d69b1c094f8', zone='europe-west4-a', topology='v6e-8', hosts=1, devices=8, fsdp=1, pdbs=1),
  'east5-v6e8': dict(fixed='rebecca-jobman-olmo3-v6e8-retry4-east5b-rb4bb3c2e16f041b1dd79', zone='us-east5-b', topology='v6e-8', hosts=1, devices=8, fsdp=1, pdbs=1),
  'west4-v6e16': dict(lineage='rebecca-jobman-europe-west4-v6e16-extra-r3a4ed562174611cf564e', zone='europe-west4-a', topology='v6e-16', hosts=4, devices=16, fsdp=2, pdbs=0.5),
}
PREFERENCE = ['east5-v6e8', 'west4-v6e8', 'west4-v6e16']  # east5 v6e-8 first: it is the one available now
sys.path.insert(0, str(P)); from worker import plan, BUCKETS  # noqa: E402


def sha(b): return hashlib.sha256(b).hexdigest()
def canonical(v): return sha(json.dumps(v, sort_keys=True, separators=(',', ':')).encode())
def log(*a): print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), *a, flush=True)
def region_of(zone): return zone.rsplit('-', 1)[0]


def atomic(p, v):
  t = p.with_name('.' + p.name + '.tmp'); t.write_text(json.dumps(v, indent=2, sort_keys=True) + '\n'); os.replace(t, p)


def load_state():
  st = json.loads(STATE.read_text()) if STATE.exists() else dict(collected={}, events=[])
  st.setdefault('placements', {})
  if 'current' in st:  # migrate the single-placement state (west4 v6e-8 lineage)
    st['placements'].setdefault('west4-v6e8', dict(current=None, failures=st.pop('failures', {}), parity={}))
    st.pop('current', None); st.pop('attempts', None)
  for k in PLACEMENTS: st['placements'].setdefault(k, dict(current=None, failures={}, parity={}))
  return st


def protocol():
  """Semantic protocol: what is measured. Execution details (checkpoint copy, runtime, topology) are per placement."""
  manifest = json.loads((P / 'data/manifest.json').read_text())
  proto = dict(model='google/gemma-4-26B-A4B', model_revision='24548b62aa021d562695c04aaf7758a1ea47990b',
               checkpoint_lineage='MaxText cc79eb8 to_maxtext eager safetensors conversion of HF rev 24548b62, bf16, scan_layers=false; one region-local copy per region',
               checkpoints={r: v['checkpoint'] for r, v in REGIONS.items()}, data=manifest, shots=0, seed=None,
               thinking_mode='none added; R1 <think> text is part of the scored completion',
               measurement='teacher-forced log p_base(y_t | x, y_<t) over the scored span; no sampling or decoding',
               estimator='Monte-Carlo forward KL(p_data || p_base) up to the data entropy: E_data[-log p_base] = KL + H(p_data)',
               precision='bf16 weights/activations, fp32 logits and log_softmax', maxtext_revision='cc79eb8b0172849875f9dd767946113dc9c40d28',
               runtime='pinned evaluator runtime (west4 bundle 8342393f or east5 replay with version/attention-hash verification)',
               prefill_buckets=BUCKETS, batch='1 sequence per prefill, padded to bucket', shard_rows=64,
               parity=dict(shard=PARITY_SHARD, tolerance_nats_per_token=PARITY_TOLERANCE), legacy_protocol_hash=LEGACY_PROTOCOL_HASH)
  proto['protocol_hash'] = canonical(proto)
  return proto


def overrides_for(pl):
  region = region_of(pl['zone'])
  return ['model_name=gemma4-26b', 'use_multimodal=false', 'scan_layers=false', f"load_parameters_path={REGIONS[region]['checkpoint']}",
          'attention=dot_product', 'sparse_matmul=true', 'megablox=true', 'dtype=bfloat16', 'weight_dtype=bfloat16',
          f"ici_fsdp_parallelism={pl['fsdp']}", 'ici_expert_parallelism=4', 'ici_tensor_parallelism=2', 'allow_split_physical_axes=true',
          'num_vocab_tiling=16', f"per_device_batch_size={pl['pdbs']}", 'skip_jax_distributed_system=true',
          f'max_prefill_predict_length={BUCKETS[-1]}', f'max_target_length={BUCKETS[-1] + 64}', 'decode_sampling_strategy=greedy',
          'return_log_prob=true', 'async_checkpointing=false', 'quantize_kvcache=false', 'cast_logits_to_fp32=true',
          'checkpoint_storage_use_ocdbt=false', 'checkpoint_storage_use_zarr3=false',
          'tokenizer_path=/home/rebecca/gemma4-cot6144-eval-20260919/tokenizer']


# ---------- TPU access ----------
def ssh_argv(name, zone, worker=0):
  return ['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', name, f'--zone={zone}', f'--project={PROJECT}', f'--worker={worker}', '--quiet',
          '--ssh-key-file=/home/rebecca/.ssh/google_compute_engine', '--']


def gssh(name, zone, cmd, timeout=120, data=None, worker=0):
  p = subprocess.run(ssh_argv(name, zone, worker) + [cmd], input=data, capture_output=True, timeout=timeout)
  if p.returncode: raise RuntimeError(f'ssh {name}/{worker} rc={p.returncode}: ' + p.stderr.decode(errors='replace')[-800:])
  return p.stdout


def describe(name, zone):
  p = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', name, f'--zone={zone}', f'--project={PROJECT}', '--format=json'],
                     capture_output=True, text=True, timeout=60)
  if p.returncode: return dict(state='ABSENT', error=p.stderr[-300:])
  return json.loads(p.stdout)


def resolve(pl):
  if 'fixed' in pl: return pl['fixed']
  edges = {}
  def walk(o):
    if isinstance(o, dict):
      if isinstance(o.get('old'), str) and isinstance(o.get('new'), str): edges[o['old']] = o['new']
      for v in o.values(): walk(v)
    elif isinstance(o, list):
      for v in o: walk(v)
  try: walk(json.loads(JOURNAL.read_text()))
  except Exception: pass
  name, seen = pl['lineage'], set()
  while name in edges and name not in seen: seen.add(name); name = edges[name]
  return name


def push(name, zone, path, content, worker=0):
  q = shlex.quote
  gssh(name, zone, f'mkdir -p {q(str(Path(path).parent))} && cat > {q(path)}.tmp && mv {q(path)}.tmp {q(path)}', data=content, timeout=300, worker=worker)


def idle(name, zone, hosts):
  for w in range(hosts):
    out = gssh(name, zone, "d=$(ls -d /dev/vfio/[0-9]* 2>/dev/null); echo devices=$(echo $d | wc -w); sudo -n fuser $d 2>&1; echo rc=$?", worker=w).decode()
    want = 'devices=8' if hosts == 1 else 'devices=4'
    if want not in out or 'rc=1' not in out: return False, f'worker {w}: ' + out.strip()[-300:]
  return True, ''


def stage(key, pl, name):
  zone, region = pl['zone'], region_of(pl['zone'])
  for w in range(pl['hosts']):
    probe = gssh(name, zone, f'test -x {RT}/venv/bin/python && test -d /home/rebecca/gemma4-cot6144-eval-20260919/tokenizer && test -f {RT}/maxtext/.source-revision && echo ok || echo missing', worker=w).decode().strip()
    if probe != 'ok':
      if region == 'europe-west4':
        log(key, f'worker {w}: restoring pinned runtime bundle from rebecca_europe_west4 (same region)')
        receipt = Path('/home/rebecca/gemma4-eval-minishards-20260919/runtime-bundle.json').read_bytes()
        code = Path('/home/rebecca/gemma4-eval-minishards-20260919/restore_runtime.py').read_text()
        out = gssh(name, zone, 'python3 -c ' + shlex.quote(code), data=receipt, timeout=1800, worker=w).decode()
        assert 'PINNED_RUNTIME_RESTORED' in out, out[-500:]
      elif region == 'us-east5':
        log(key, f'worker {w}: replaying pinned runtime in us-east5 from controller-staged sources (east_stage/bootstrap_east)')
        sys.path.insert(0, '/home/rebecca/gemma4-eval-minishards-20260919')
        from east_stage import stage as stage_east
        node = dict(name=f'projects/{PROJECT}/locations/{zone}/nodes/{name}')
        def remote(n, cmd, data=None, timeout=45, worker=w):
          return gssh(name, zone, cmd, timeout=timeout, worker=worker, data=None if data is None else json.dumps(data).encode()).decode()
        def ss(n, worker=w): return ssh_argv(name, zone, worker)
        stage_east(node, remote, ss)
      else:
        raise RuntimeError(f'no region-local runtime source for {region}')
    import netrc
    auth = netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai'); assert auth
    code = ("import pathlib,netrc,json,sys,os;q=json.load(sys.stdin);p=pathlib.Path('/home/rebecca/.netrc');a=netrc.netrc(str(p)).authenticators('api.wandb.ai') if p.exists() else None\n"
            "if not a:\n with open(os.open(p,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600),'a') as f:f.write('machine api.wandb.ai\\n login '+q['login']+'\\n password '+q['password']+'\\n')")
    gssh(name, zone, 'python3 -c ' + shlex.quote(code), data=json.dumps(dict(login=auth[0], password=auth[2])).encode(), worker=w)
    manifest = json.loads((P / 'data/manifest.json').read_text())
    have = gssh(name, zone, f'sha256sum {REMOTE}/ids.json.gz 2>/dev/null || true', worker=w).decode().split()
    if not have or have[0] != manifest['ids_sha256']: push(name, zone, f'{REMOTE}/ids.json.gz', (P / 'data/ids.json.gz').read_bytes(), worker=w)
    push(name, zone, f'{REMOTE}/data-manifest.json', (P / 'data/manifest.json').read_bytes(), worker=w)
    for f in ['worker.py', 'tracked.py']: push(name, zone, f'{REMOTE}/{f}', (P / f).read_bytes(), worker=w)


# ---------- work distribution ----------
def all_shards():
  return [s['name'] for s in plan(json.loads(gzip.decompress((P / 'data/ids.json.gz').read_bytes())))]


def claimed_by_others(st, key):
  out = set()
  for k, v in st['placements'].items():
    if k != key and v.get('current'): out |= set(v['current'].get('shards', []))
  return out


def pick(st, key, shards, n, from_end=False):
  remaining = [s for s in shards if s not in st['collected']]
  free = [s for s in remaining if s not in claimed_by_others(st, key)]
  pool = free if free else [s for s in reversed(remaining)]  # steal from the long end only when nothing is free
  if from_end and free: pool = list(reversed(free))
  mine = set(st['placements'][key]['current'].get('shards', [])) if st['placements'][key].get('current') else set()
  return [s for s in pool if s not in mine][:n]


def launch(st, key, pl, name, node, shards):
  proto = protocol(); region = region_of(pl['zone']); session = uuid.uuid4().hex[:12]
  ps = st['placements'][key]
  parity = None if ps['parity'].get(node['id'], {}).get('ok') else PARITY_SHARD
  remaining = [s for s in shards if s not in st['collected']]
  if pl['hosts'] > 1:
    others_active = any(v.get('current') for k, v in st['placements'].items() if k != key)
    count = len([s for s in remaining if s not in claimed_by_others(st, key)])
    static = pick(st, key, shards, max(1, count // 2) if others_active else count, from_end=True)
    static = sorted(static, key=shards.index)
  else:
    static = []
  task = dict(experiment=EXPERIMENT, session=session, placement=key, tpu=name, instance_id=node['id'], region=region,
              bucket=REGIONS[region]['bucket'], checkpoint=REGIONS[region]['checkpoint'], overrides=overrides_for(pl),
              topology=dict(type=pl['topology'], hosts=pl['hosts'], devices=pl['devices'], fsdp=pl['fsdp'], ep=4, tp=2),
              process_count=pl['hosts'], device_count=pl['devices'], protocol=proto, protocol_hash=proto['protocol_hash'],
              bucket_prefix=f"afterpretraining/evaluations/{EXPERIMENT}/{proto['protocol_hash'][:16]}",
              wandb_id=f"{EXPERIMENT}-{proto['protocol_hash'][:8]}-{key}", parity_shard=parity, static_shards=static)
  atomic(P / 'protocol.json', proto)
  unit = 'gemma-r1kl-' + session
  env = dict(JAX_PLATFORMS='tpu', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1', WANDB_MODE='online', TPU_NAME=name)
  for w in range(pl['hosts']):
    push(name, pl['zone'], f'{REMOTE}/task.json', json.dumps(task, indent=2).encode(), worker=w)
    gssh(name, pl['zone'], f'rm -f {REMOTE}/assignment.json {REMOTE}/progress.json', worker=w)
  ps['current'] = dict(session=session, unit=unit, tpu=name, instance_id=node['id'], started_at=time.time(), protocol_hash=proto['protocol_hash'],
                       shards=list(static), static=pl['hosts'] > 1, parity_pending=parity)
  if pl['hosts'] == 1: top_up(st, key, pl, shards)
  cmd_tail = ['python3', f'{REMOTE}/tracked.py', f'{RT}/venv/bin/python', '-u', f'{REMOTE}/worker.py']
  for w in range(pl['hosts']):
    cmd = ['sudo', '-n', 'systemd-run', '--collect', '--uid=rebecca', f'--unit={unit}', f'--property=WorkingDirectory={REMOTE}',
           '--property=LimitMEMLOCK=infinity', '--property=LimitNOFILE=1048576'] + [f'--setenv={k}={v}' for k, v in env.items()] + cmd_tail
    gssh(name, pl['zone'], shlex.join(cmd), worker=w)
  log('launched', key, unit, name, 'instance', node['id'], 'static' if static else 'dynamic', len(static), 'parity', parity)


def top_up(st, key, pl, shards, drain=False):
  cur = st['placements'][key]['current']
  pending = [s for s in cur['shards'] if s not in st['collected']]
  if len(pending) < DYNAMIC_QUEUE and not drain:
    pending += pick(st, key, shards, DYNAMIC_QUEUE - len(pending))
  cur['shards'] = pending
  remaining_global = [s for s in shards if s not in st['collected']]
  drain = drain or not remaining_global
  push(cur['tpu'], pl['zone'], f'{REMOTE}/assignment.json', json.dumps(dict(shards=pending, drain=drain)).encode())


def poll(pl, cur):
  code = ("import json,pathlib,subprocess,sys;r=pathlib.Path(sys.argv[1]);u=sys.argv[2]\n"
          "def j(n):\n try:return json.loads((r/n).read_text())\n except Exception:return {}\n"
          "print(json.dumps(dict(active=subprocess.run(['systemctl','is-active','--quiet',u]).returncode==0,status=j('worker.status.json'),progress=j('progress.json'),"
          "done=sorted(str(p.relative_to(r/'out'))[:-len('.done.json')] for p in (r/'out').glob('*/*.done.json')))))")
  v = json.loads(gssh(cur['tpu'], pl['zone'], 'python3 -c ' + shlex.join([code, REMOTE, cur['unit']])).decode().strip().splitlines()[-1])
  return v['active'], v['status'], v['progress'], [d for d in v['done'] if not d.startswith('parity/')]


def collect(st, pl, cur, names):
  new = [n for n in names if n not in st['collected']]
  if not new: return 0
  files = []
  for n in new: files += [f'out/{n}.rows.jsonl', f'out/{n}.done.json']
  blob = gssh(cur['tpu'], pl['zone'], f'cd {REMOTE} && tar -cf - ' + shlex.join(files), timeout=300)
  with tarfile.open(fileobj=io.BytesIO(blob)) as t:
    for m in t.getmembers():
      dest = P / 'collected' / m.name; dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(t.extractfile(m).read())
  for n in new:
    done = json.loads((P / 'collected' / f'out/{n}.done.json').read_text())
    rows = [json.loads(l) for l in (P / 'collected' / f'out/{n}.rows.jsonl').read_text().splitlines()]
    assert len(rows) == done['rows'] and sha((P / 'collected' / f'out/{n}.rows.jsonl').read_bytes()) == done['receipts']['.rows.jsonl']['sha256']
    st['collected'][n] = dict(done['receipts'], execution=done.get('execution'))
  return len(new)


def check_parity(st, key, pl, cur):
  name = cur['parity_pending']
  raw = gssh(cur['tpu'], pl['zone'], f"cat {REMOTE}/out/parity/{name.replace('/', '__')}.rows.jsonl 2>/dev/null || true").decode()
  if not raw.strip(): return None
  new = {r['index']: r for r in map(json.loads, raw.splitlines())}
  ref = {r['index']: r for r in map(json.loads, (P / 'collected/out' / f'{name}.rows.jsonl').read_text().splitlines())}
  assert set(new) == set(ref)
  T = sum(r['scored_tokens'] for r in ref.values())
  diff = abs(sum(r['sum_logp'] for r in new.values()) - sum(r['sum_logp'] for r in ref.values())) / T
  worst = max(abs(new[i]['sum_logp'] - ref[i]['sum_logp']) / ref[i]['scored_tokens'] for i in ref)
  result = dict(ok=diff <= PARITY_TOLERANCE, shard=name, nll_per_token_abs_diff=diff, worst_row_per_token_abs_diff=worst, at=time.time(), session=cur['session'])
  st['placements'][key]['parity'][cur['instance_id']] = result; cur['parity_pending'] = None
  log('parity', key, json.dumps(result))
  return result


def aggregate(st):
  proto = json.loads((P / 'protocol.json').read_text()); res = {}
  for col in ['human_reference', 'r1_synthetic_cot']:
    rows = []
    for f in sorted((P / 'collected/out' / col).glob('*.rows.jsonl')): rows += [json.loads(l) for l in f.read_text().splitlines()]
    assert len(rows) == 7455 and len({r['index'] for r in rows}) == 7455, (col, len(rows))
    T = sum(r['scored_tokens'] for r in rows); NLL = -sum(r['sum_logp'] for r in rows)
    per_seq = sorted(-r['sum_logp'] / r['scored_tokens'] for r in rows)
    d = dict(sequences=len(rows), scored_tokens=T, nll_nats_per_token=NLL / T, perplexity=math.exp(NLL / T), nll_bits_per_token=NLL / T / math.log(2),
             nll_nats_per_sequence=NLL / len(rows), mean_of_per_sequence_nll_per_token=sum(per_seq) / len(per_seq), median_per_sequence_nll_per_token=per_seq[len(per_seq) // 2],
             end_token_mean_nll=-sum(r['end_token_logp'] for r in rows) / len(rows), failed_rows=0)
    for flag in (True, False):
      sub = [r for r in rows if r['boxed_answer_success'] == flag]
      d[f'nll_nats_per_token_boxed_success_{str(flag).lower()}'] = -sum(r['sum_logp'] for r in sub) / sum(r['scored_tokens'] for r in sub)
    if col == 'r1_synthetic_cot':
      th = [r for r in rows if r['think_tokens'] is not None]
      tt = sum(r['think_tokens'] for r in th); at = sum(r['scored_tokens'] - r['think_tokens'] for r in th)
      d.update(think_segment_nll_per_token=-sum(r['think_sum_logp'] for r in th) / tt, after_think_nll_per_token=-sum(r['sum_logp'] - r['think_sum_logp'] for r in th) / at,
               think_tokens=tt, after_think_tokens=at, rows_without_think_close=len(rows) - len(th))
    res[col] = d
  by_exec = {}
  for n, v in st['collected'].items():
    e = v.get('execution') or dict(placement='west4-v6e8', protocol_hash=LEGACY_PROTOCOL_HASH)
    by_exec.setdefault(e.get('placement', 'west4-v6e8'), []).append(n)
  summary = dict(experiment=EXPERIMENT, protocol_hash=proto['protocol_hash'], legacy_protocol_hash=LEGACY_PROTOCOL_HASH, completed_at=time.time(), results=res,
                 interpretation='nll_nats_per_token = E_data[-log p_base] = KL(p_data||p_base) + H(p_data) per token; an upper bound on the per-token KL, comparable across the two sources only up to their unknown entropies.',
                 shards_by_placement={k: len(v) for k, v in by_exec.items()}, parity={k: v['parity'] for k, v in st['placements'].items()},
                 receipts=st['collected'], wandb_url=st.get('wandb_url'))
  atomic(P / 'summary.json', summary); return summary


def step_placement(st, key, shards, limit):
  pl = PLACEMENTS[key]; ps = st['placements'][key]
  name = resolve(pl); ps['tpu_name'] = name
  node = describe(name, pl['zone']); ps['tpu'] = {k: node.get(k) for k in ['id', 'state', 'health', 'createTime']}
  cur = ps.get('current')
  if node.get('state') != 'READY' or node.get('health') not in (None, 'HEALTHY'):
    if cur: log(key, 'lost TPU', cur['tpu'], node.get('state')); ps['current'] = None
    ps['phase'] = 'PENDING_CAPACITY'; ps['blocker'] = f"{name} {node.get('state')}/{node.get('health')}"; return
  if cur and cur['instance_id'] != node['id']:
    log(key, 'instance changed', cur['instance_id'], '->', node['id']); ps['current'] = cur = None
  if cur:
    active, status, progress, remote_done = poll(pl, cur)
    if progress.get('wandb_url'): st['wandb_url'] = progress['wandb_url']
    if cur.get('parity_pending'):
      result = check_parity(st, key, pl, cur)
      if result and not result['ok']:
        for w in range(pl['hosts']): gssh(name, pl['zone'], f"sudo -n systemctl stop {cur['unit']} || true", worker=w)
        ps['current'] = None; ps['phase'] = 'PARITY_FAILED'; ps['blocker'] = json.dumps(result); ps['blocked_instance'] = node['id']
        st['events'].append(dict(at=time.time(), kind='parity_failed', placement=key, result=result)); return
    got = collect(st, pl, cur, remote_done)
    if got: ps['failures'][node['id']] = 0; ps['last_progress_at'] = time.time()
    ps['worker'] = dict(active=active, phase=progress.get('phase'), shard=progress.get('shard'), updated_at=progress.get('updated_at'), status=status)
    ps['phase'] = progress.get('phase', 'STARTING') if active else 'WORKER_EXITED'; ps['blocker'] = None
    remaining = [s for s in shards if s not in st['collected']]
    if active and not cur['static']: top_up(st, key, pl, shards)
    stale = active and progress.get('updated_at') and time.time() - progress['updated_at'] > STALE_SECONDS and progress.get('phase') not in ('WAITING_FOR_ASSIGNMENT',)
    if stale:
      log(key, 'worker heartbeat stale; stopping for relaunch'); active = False
      for w in range(pl['hosts']): gssh(name, pl['zone'], f"sudo -n systemctl stop {cur['unit']} || true", worker=w)
    if not active:
      if progress.get('phase') == 'COMPLETE' and not stale:
        ps['current'] = None; ps['phase'] = 'IDLE_COMPLETE_ASSIGNMENT'
      else:
        tail = gssh(name, pl['zone'], f'tail -c 4000 {REMOTE}/worker.log 2>/dev/null || true').decode(errors='replace')
        n = ps['failures'].get(node['id'], 0) + 1; ps['failures'][node['id']] = n
        st['events'].append(dict(at=time.time(), kind='worker_exit', placement=key, session=cur['session'], failures_on_instance=n, tail=tail[-1500:]))
        log(key, 'worker exited without completing; failures on instance', node['id'], '=', n, '\n', tail[-1500:])
        if pl['hosts'] > 1:
          for w in range(pl['hosts']): gssh(name, pl['zone'], f"sudo -n systemctl stop {cur['unit']} || true", worker=w)
        ps['current'] = None
        if limit and n >= int(limit): ps['phase'] = 'BLOCKED_RETRY_LIMIT'; ps['blocked_instance'] = node['id']
    elif not remaining and not cur['static']:
      top_up(st, key, pl, shards, drain=True)
    return
  if ps.get('phase') in ('PARITY_FAILED', 'BLOCKED_RETRY_LIMIT') and ps.get('blocked_instance') == node['id']: return
  remaining = [s for s in shards if s not in st['collected']]
  if not remaining: ps['phase'] = 'NOTHING_TO_DO'; return
  if any(st['placements'][k].get('current') and PLACEMENTS[k]['topology'] == pl['topology'] for k in PLACEMENTS if k != key):
    ps['phase'] = 'STANDBY_SAME_TOPOLOGY_ACTIVE'; ps['blocker'] = None; return
  if not [s for s in remaining if s not in claimed_by_others(st, key)] and any(st['placements'][k].get('current') for k in PLACEMENTS if k != key):
    ps['phase'] = 'STANDBY_NO_FREE_WORK'; return
  ok, evidence = idle(name, pl['zone'], pl['hosts'])
  if not ok: ps['phase'] = 'WAITING_FOR_IDLE_DEVICES'; ps['blocker'] = evidence; return
  ps['phase'] = 'STAGING'; atomic(STATE, st); stage(key, pl, name); launch(st, key, pl, name, node, shards); ps['phase'] = 'LAUNCHED'


def main():
  st = load_state(); st['controller'] = dict(code_sha=CODE_SHA, pid=os.getpid(), started_at=time.time()); atomic(STATE, st)
  limit = os.environ.get('JOBMAN_RETRY_LIMIT'); shards = all_shards()
  while True:
    st['heartbeat'] = time.time(); st['shards_total'] = len(shards)
    if len(st['collected']) >= len(shards):
      for key, pl in PLACEMENTS.items():
        cur = st['placements'][key].get('current')
        if cur and not cur['static']:
          try: top_up(st, key, pl, shards, drain=True)
          except Exception as e: log(key, 'drain error', repr(e)[-300:])
      if not (P / 'summary.json').exists(): s = aggregate(st); log('COMPLETE', json.dumps(s['results']))
      st['phase'] = 'COMPLETE'; atomic(STATE, st); return
    for key in PREFERENCE:
      try: step_placement(st, key, shards, limit)
      except Exception as e:  # noqa: BLE001 - transient SSH/gcloud/staging errors never stop recovery
        st['placements'][key]['error'] = dict(at=time.time(), error=repr(e)[-800:]); log(key, 'error', repr(e)[-800:])
      atomic(STATE, st)
    st['phase'] = 'RUNNING' if any(v.get('current') for v in st['placements'].values()) else 'PENDING_CAPACITY'
    atomic(STATE, st); time.sleep(60)


if __name__ == '__main__':
  main()
