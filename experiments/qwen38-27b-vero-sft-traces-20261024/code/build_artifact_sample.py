"""Build results/artifact-sample/: a stratified sample of the teacher traces for a shared viewer page (user 2026-10-30
"yes use a strafieid sample", after "what would be the cost if we were to host them as artifact").

Reads only the controller's local job copies (results/jobs, collected before the 2026-10-28 TPU-side upload change) and their
rescore verdicts; nothing is read from the buckets, so the resample/resample32k phases (bucket-only) are not in the sample.
Strata are (phase, source config, outcome): per (phase, config) QUOTA[phase] prompts, half with >=1 Vero-correct sample and half
with none where both exist, seeded. Full reasoning is kept up to FULL_CHARS per sample (head + tail beyond). Each prompt gets the
model-input image preview (and the original for unsolved prompts) via build_viewer.fetch_images and its cache.
Output: index.json (population and sample counts per stratum) and one data file per phase+domain, each under 16 MB.
"""
import collections, concurrent.futures, gzip, json, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
sys.path.insert(0, str(HERE))
import build_viewer  # noqa: E402

PHASES = ('extend', 'resample32k', 'resample', 'topup32k', 'topup', 'pilot32k')  # prefixes; anything else is main
QUOTA = {'main': 16, 'extend': 10, 'topup': 12, 'pilot32k': 12, 'topup32k': 12}
FULL_CHARS = 40000
OUT = RUN / 'results' / 'artifact-sample'


def phase_of(job):
  return next((p for p in PHASES if job.startswith(p + '-')), 'main')


def config_of(job):
  ph = phase_of(job)
  return (job[len(ph) + 1:] if ph != 'main' else job).rsplit('_train', 1)[0]


def clip(t):
  if len(t) <= FULL_CHARS:
    return t
  h = FULL_CHARS // 2
  return t[:h] + f'\n\n… [{len(t) - 2 * h:,} characters omitted] …\n\n' + t[-h:]


def verdicts(f):
  """[(line, solved, rescored samples or None)] from the rescore file, else from the job file itself."""
  rs = RUN / 'results' / 'rescore' / (f.name.removesuffix('.jsonl.gz') + '.json')
  if rs.exists():
    return [(n, any(s['accuracy'] == 1.0 for s in r['samples']), r['samples']) for n, r in enumerate(json.loads(rs.read_text()))]
  return [(n, any(s.get('accuracy') == 1.0 for s in json.loads(line).get('samples') or []), None) for n, line in enumerate(gzip.open(f))]


def main():
  state = json.loads((RUN / 'supervisor-state.json').read_text())
  done = list(state['done_jobs'].values())
  files = sorted((RUN / 'results' / 'jobs').glob('*.jsonl.gz'))
  pop = collections.defaultdict(lambda: dict(solved=[], unsolved=[]))
  for f in files:
    job = f.name.removesuffix('.jsonl.gz')
    ph, cfg = phase_of(job), config_of(job)
    if ph not in QUOTA or cfg.startswith('inspect'):
      continue
    for n, ok, rescored in verdicts(f):
      pop[(ph, cfg)]['solved' if ok else 'unsolved'].append((f, n, rescored))
  rng = random.Random(0)
  want, strata = collections.defaultdict(dict), []
  for (ph, cfg), g in sorted(pop.items()):
    q = QUOTA[ph]
    a = min(len(g['solved']), max(q // 2, q - len(g['unsolved'])))
    b = min(len(g['unsolved']), q - a)
    picks = rng.sample(g['solved'], a) + rng.sample(g['unsolved'], b)
    for f, n, rescored in picks:
      want[f][n] = rescored
    strata.append(dict(phase=ph, config=cfg, domain=cfg.split('-')[0], prompts=len(g['solved']) + len(g['unsolved']),
                       solved=len(g['solved']), sampled_solved=a, sampled_unsolved=b))
  items = []
  for f, lines in want.items():
    job = f.name.removesuffix('.jsonl.gz')
    for n, line in enumerate(gzip.open(f)):
      if n not in lines:
        continue
      r, rescored = json.loads(line), lines[n]
      samples = []
      for i, s in enumerate(r.get('samples') or []):
        x = rescored[i] if rescored else {}
        think, sep, final = s['text'].partition('</think>')
        samples.append(dict(vero=x.get('accuracy', s.get('accuracy')) == 1.0, tolerant=x.get('tolerant'), partial=x.get('partial'),
                            fmt=x.get('format_ok', s.get('format_ok')), boxed=x.get('boxed', s.get('boxed')), finish=s['finish_reason'],
                            tokens=s['completion_tokens'], think_chars=len(think), think=clip(think),
                            final=final.strip() if sep else None))
      content = r['prompt'][0]['content']
      img = next((c for c in content if c.get('type') == 'image'), {})
      items.append(dict(phase=phase_of(job), src=config_of(job), job=job, id=r['id'], rt=r['reward_type'], gt=r['ground_truth'],
                        q=content[-1]['text'], prompt_tokens=r.get('prompt_tokens'), img_size=img.get('image_size'),
                        orig_size=img.get('original_size'), file=r['file'], row=r['row'], samples=samples))
  off, cache = build_viewer.offsets(), RUN / 'tmp' / 'viewer-images'
  cache.mkdir(parents=True, exist_ok=True)

  def image(it):
    if (it['file'], it['row']) not in off:
      return dict(error='row not in the local Vero-600k index')
    return build_viewer._safe(build_viewer.fetch_images, it, off, cache)  # pylint: disable=protected-access
  with concurrent.futures.ThreadPoolExecutor(2) as ex:
    for it, res in zip(items, ex.map(image, items)):
      solved = any(s['vero'] or s['tolerant'] is True for s in it['samples'])
      it['images'] = res if 'error' in res else dict(inp=res['inp'], inp_size=res['inp_size'], orig_size=res['orig_size'],
                                                       **({} if solved else dict(orig=res['orig'])))
  OUT.mkdir(parents=True, exist_ok=True)
  groups = collections.defaultdict(list)
  for it in items:
    groups[f'{it["phase"]}-{it["src"].split("-")[0]}'].append(it)
  parts = []
  for name, its in sorted(groups.items()):
    k = 0
    while its:  # split so every data file stays under 15 MB
      chunk, size = [], 0
      while its and (not chunk or size + len(json.dumps(its[0], ensure_ascii=False)) < 15e6):
        size += len(json.dumps(its[0], ensure_ascii=False))
        chunk.append(its.pop(0))
      path = f'data/{name}-{k}.json'
      (OUT / 'data').mkdir(exist_ok=True)
      (OUT / path).write_text(json.dumps(chunk, ensure_ascii=False))
      parts.append(dict(path=path, phase=chunk[0]['phase'], domain=name.split('-', 1)[1], prompts=len(chunk)))
      k += 1
  agg = collections.Counter()
  by_phase = collections.defaultdict(collections.Counter)
  for d in done:
    for key in ('prompts', 'samples', 'tokens'):
      agg[key] += d.get(key) or 0
      by_phase[phase_of(d['job_id'])][key] += d.get(key) or 0
    by_phase[phase_of(d['job_id'])]['jobs'] += 1
  index = dict(built_at=time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()), experiment='qwen38-27b-vero-sft-traces-20261024',
               manifest_sha256=state.get('manifest_sha256') or json.loads((RUN / 'supervisor-status.json').read_text()).get('manifest_sha256'),
               run=dict(jobs=len(done), **agg), by_phase=by_phase, quota=QUOTA, full_chars=FULL_CHARS, strata=strata, parts=parts,
               sampled=len(items), images=sum(1 for i in items if 'error' not in i['images']))
  (OUT / 'index.json').write_text(json.dumps(index, indent=1))
  total = sum((OUT / p['path']).stat().st_size for p in parts)
  print(len(items), 'prompts', len(parts), 'files', f'{total / 1e6:.1f} MB', index['images'], 'images')


if __name__ == '__main__':
  main()
