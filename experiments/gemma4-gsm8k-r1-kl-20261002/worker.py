"""Teacher-forced scoring of GSM8K demonstrations under base Gemma 4 26B-A4B (MaxText prefill prompt_logp).

64-row shards. Which shards to score comes from the controller:
  * single-host placements read run/assignment.json before every shard (dynamic queue, re-read while idle);
  * multi-host placements score the static task.json['static_shards'] list in order (all hosts in lockstep).
A placement's first launch on a TPU instance first re-scores task.json['parity_shard'] into out/parity/ (not uploaded)
so the controller can compare it with the already-collected copy before trusting the placement.
Process 0 writes per-row summaries + per-token log-probs and uploads them create-once to the region-local bucket.
"""
import gzip, hashlib, json, os, sys, time
from pathlib import Path

R = Path(__file__).resolve().parent
RT = Path('/home/rebecca/gemma4-cot6144-eval-runtime')
REV = 'cc79eb8b0172849875f9dd767946113dc9c40d28'
BUCKETS = [256, 512, 1024, 2048, 3072, 4096, 6144]
SHARD = 64
ORDER = ['human_reference', 'r1_synthetic_cot']


def sha(b): return hashlib.sha256(b).hexdigest()


def atomic(p, v):
  t = Path(str(p) + '.tmp'); t.write_text(json.dumps(v, indent=2) + '\n'); t.replace(p)


def plan(data):
  """Deterministic shard plan: rows sorted by (bucket, index), cut into 64-row shards per column."""
  shards = []
  for key in ORDER:
    seqs = data['columns'][key]['seqs']
    bucket = lambda n: next(b for b in BUCKETS if b >= n)
    order = sorted(range(len(seqs)), key=lambda i: (bucket(len(seqs[i]['ids'])), i))
    for s in range(0, len(order), SHARD):
      shards.append(dict(name=f'{key}/{s // SHARD:04d}', column=key, rows=order[s:s + SHARD]))
  return shards


def main():
  TASK = json.loads((R / 'task.json').read_text())
  import numpy as np, jax, jax.numpy as jnp, importlib.metadata
  from jax.experimental import multihost_utils
  sys.path.insert(0, str(RT / 'maxtext/src'))
  from maxtext import pyconfig
  from maxtext.inference.maxengine.maxengine import MaxEngine
  assert (RT / 'maxtext/.source-revision').read_text().strip() == REV
  assert jax.device_count() == TASK['device_count'] and jax.process_count() == TASK['process_count'], (jax.device_count(), jax.process_count())
  LEAD = jax.process_index() == 0
  blob = (R / 'ids.json.gz').read_bytes(); manifest = json.loads((R / 'data-manifest.json').read_text())
  assert sha(blob) == manifest['ids_sha256']
  data = json.loads(gzip.decompress(blob)); shards = {s['name']: s for s in plan(data)}
  versions = {n: importlib.metadata.version(n) for n in ['jax', 'jaxlib', 'flax', 'orbax-checkpoint']}
  execution = dict(placement=TASK['placement'], tpu=TASK['tpu'], instance_id=TASK['instance_id'], region=TASK['region'], checkpoint=TASK['checkpoint'],
                   topology=TASK['topology'], overrides_sha256=sha(json.dumps(TASK['overrides']).encode()), worker_sha256=sha(Path(__file__).read_bytes()),
                   versions=versions, session=TASK['session'])
  run = b = None
  if LEAD:
    import wandb
    from google.cloud import storage
    b = storage.Client().bucket(TASK['bucket']); b.reload(timeout=30); assert b.location.upper() == TASK['region'].upper(), (b.location, TASK['region'])
    run = wandb.init(entity='yec01764', project='gemma4-gsm8k-r1-kl', id=TASK['wandb_id'], name=TASK['wandb_id'], group='gemma4-gsm8k-r1-kl-20261002', resume='allow', allow_val_change=True,
                     config=dict(TASK['protocol'], **{'execution/' + TASK['placement']: execution}))
    atomic(R / 'wandb.json', dict(url=run.url, id=run.id)); print('WANDB_URL=' + run.url, flush=True)
    atomic(R / 'execution.json', execution)

  def status(phase, **kw):
    if LEAD: atomic(R / 'progress.json', dict(phase=phase, updated_at=time.time(), session=TASK['session'], placement=TASK['placement'],
                                              wandb_url=run.url if run else None, **kw))

  status('LOADING_CHECKPOINT')
  cfg = pyconfig.initialize(['score.py', str(RT / 'maxtext/src/maxtext/configs/base.yml'), *TASK['overrides']])
  engine = MaxEngine(cfg); params = engine.load_params()
  print('checkpoint loaded', flush=True)
  out = R / 'out'; t_start = time.time(); tokens_run = 0; finished = 0

  def score(sh, dest_stem, upload):
    nonlocal tokens_run
    seqs = data['columns'][sh['column']]['seqs']; rows = []; lps = []
    for i in sh['rows']:
      s = seqs[i]; ids = s['ids']; n = len(ids); L = next(x for x in BUCKETS if x >= n)
      padded = np.zeros(L, dtype=np.int32); padded[:n] = ids
      prefix_out, _ = engine.prefill(params=params, padded_tokens=jnp.asarray(padded), true_length=n, return_prompt_logp=True)
      full = multihost_utils.process_allgather(prefix_out['prompt_logp'], tiled=True) if TASK['process_count'] > 1 else jax.device_get(prefix_out['prompt_logp'])
      lp = np.asarray(full)[0, s['prompt_len']:n].astype(np.float32); del prefix_out
      assert lp.shape == (n - s['prompt_len'],) and np.isfinite(lp).all() and (lp <= 1e-4).all(), (sh['name'], i)
      t = s['think_tokens']
      rows.append(dict(index=i, id=data['rows'][i]['id'], column=sh['column'], seq_len=n, prompt_len=s['prompt_len'], scored_tokens=int(lp.size),
                       sum_logp=float(lp.astype(np.float64).sum()), think_tokens=t,
                       think_sum_logp=None if t is None else float(lp[:t].astype(np.float64).sum()),
                       end_token_logp=float(lp[-1]), boxed_answer_success=data['rows'][i]['boxed_answer_success']))
      lps.append(lp); tokens_run += n
    if not LEAD: return rows
    dest_stem.parent.mkdir(parents=True, exist_ok=True)
    jl = ''.join(json.dumps(r) + '\n' for r in rows).encode()
    np.save(str(dest_stem) + '.logp.npy', np.concatenate(lps)); np.save(str(dest_stem) + '.offsets.npy', np.cumsum([0] + [x.size for x in lps]).astype(np.int64))
    Path(str(dest_stem) + '.rows.jsonl').write_bytes(jl)
    receipts = {}
    if upload:
      for suffix in ['.rows.jsonl', '.logp.npy', '.offsets.npy']:
        f = Path(str(dest_stem) + suffix); digest = sha(f.read_bytes())
        name = f"{TASK['bucket_prefix']}/{TASK['placement']}/{sh['name']}{suffix}"; o = b.blob(name)
        try: o.upload_from_filename(str(f), if_generation_match=0, checksum='crc32c', timeout=180)
        except Exception as e:
          if 'PreconditionFailed' not in type(e).__name__ and '412' not in str(e): raise
        o.reload(); receipts[suffix] = dict(uri=f'gs://{b.name}/{name}', generation=int(o.generation), bytes=int(o.size), sha256=digest)
    atomic(Path(str(dest_stem) + '.done.json'), dict(shard=sh['name'], rows=len(rows), receipts=receipts, execution=execution, at=time.time()))
    return rows

  if TASK.get('parity_shard'):
    status('PARITY', shard=TASK['parity_shard'])
    score(shards[TASK['parity_shard']], out / 'parity' / TASK['parity_shard'].replace('/', '__'), upload=False)
    print('parity shard scored', TASK['parity_shard'], flush=True)

  def next_static():
    for name in TASK['static_shards']:
      yield name

  def next_dynamic():
    while True:
      try: a = json.loads((R / 'assignment.json').read_text())
      except Exception: a = dict(shards=[], drain=False)
      todo = [n for n in a.get('shards', []) if not (out / (n + '.done.json')).exists()]
      if todo: yield todo[0]; continue
      if a.get('drain'): return
      status('WAITING_FOR_ASSIGNMENT', shards_finished=finished); time.sleep(10)

  for name in (next_static() if TASK['process_count'] > 1 else next_dynamic()):
    sh = shards[name]  # static lists are pre-filtered by the controller; all hosts must take identical steps
    status('SCORING', shard=name, shards_finished=finished)
    rows = score(sh, out / sh['column'] / name.split('/')[1], upload=True)
    finished += 1
    if LEAD:
      tok = sum(r['scored_tokens'] for r in rows); nll = -sum(r['sum_logp'] for r in rows)
      print(f'shard {name} done ({finished} this session) nll/token={nll / tok:.4f} tok/s={tokens_run / (time.time() - t_start):.0f}', flush=True)
      run.log({f'{sh["column"]}/shard_nll_per_token': nll / tok, f'{TASK["placement"]}/shards_finished': finished,
               f'{TASK["placement"]}/tokens_per_second': tokens_run / (time.time() - t_start)})
  status('COMPLETE', shards_finished=finished)
  if run: run.finish()


if __name__ == '__main__':
  main()
