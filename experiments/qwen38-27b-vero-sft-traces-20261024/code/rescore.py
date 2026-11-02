"""Rescore every collected us-east5 job file (user 2026-10-27: "score the distilled runs again and update the viewer.html").

Per trace: trace_score.score (Vero acc_reward + format check, the same code the hosts ran) with extra_info rebuilt from the
record (reward_type, tolerance: the only keys acc_reward reads for this selection's reward types); tolerant web-action verdict
(web_action_lenient) and number_list partial score (partial_score) as labeled secondaries. Writes results/rescore/<job>.json
(per prompt, per sample: accuracy, format_ok, boxed, tolerant, partial) resumably, then results/rescore-summary.json:
per domain / config / phase prompts, traces, correct traces and distinct solved prompts (Vero; Vero-or-tolerant), and
results/prompt-status.jsonl (one line per prompt id: domain, config, traces, correct, solved) for the 60k-per-domain filter.
Europe jobs (files kept in europe-west4) are counted from their host summaries (same scorer code), labeled separately.

usage: rescore.py [--workers N]   (run with tmp/rescore-venv/bin/python)
"""
import argparse
import collections
import concurrent.futures
import gzip
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
sys.path.insert(0, str(HERE))
OUT = RUN / 'results' / 'rescore'


def rescore_file(path):
  import partial_score  # pylint: disable=import-outside-toplevel
  import trace_score  # pylint: disable=import-outside-toplevel
  from web_action_lenient import match as web_match  # pylint: disable=import-outside-toplevel
  dest = OUT / (Path(path).name.removesuffix('.jsonl.gz') + '.json')
  if dest.exists():
    return dest.name, 'cached'
  rows = []
  for line in gzip.open(path):
    r = json.loads(line)
    extra = {'reward_type': r.get('reward_type'), 'tolerance': r.get('tolerance')}
    sm = []
    for s in r.get('samples') or []:
      sc = trace_score.score(s['text'], r['ground_truth'], extra)
      tol = None
      if r.get('reward_type') == 'web_action':
        tol = bool(sc['accuracy'] == 1.0 or (sc['format_ok'] and web_match(sc['boxed'], r['ground_truth'])))
      part = partial_score.number_list_partial(dict(sc, text=s['text']), r['ground_truth']) if r.get('reward_type') == 'number_list' else None
      sm.append(dict(accuracy=sc['accuracy'], format_ok=sc['format_ok'], boxed=sc['boxed'], tolerant=tol, partial=part,
                     finish=s['finish_reason'], tokens=s['completion_tokens'], host_accuracy=s.get('accuracy')))
    rows.append(dict(id=r['id'], config=r['file'].split('/')[0], reward_type=r.get('reward_type'), samples=sm))
  tmp = dest.with_suffix('.json.tmp')
  tmp.write_text(json.dumps(rows))
  tmp.replace(dest)
  return dest.name, 'scored'


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--workers', type=int, default=3)
  a = ap.parse_args()
  OUT.mkdir(parents=True, exist_ok=True)
  st = json.loads((RUN / 'supervisor-state.json').read_text())
  local = {d['job_id']: d for d in st['done_jobs'].values() if d.get('file')}
  regional = {d['job_id']: d for d in st['done_jobs'].values() if not d.get('file')}
  files = sorted(d['file'] for d in local.values())
  t0, n = time.time(), 0
  with concurrent.futures.ProcessPoolExecutor(a.workers) as ex:
    for name, how in ex.map(rescore_file, files, chunksize=4):
      n += 1
      if n % 100 == 0 or n == len(files):
        print(f'{n}/{len(files)} files ({time.time() - t0:.0f}s) last {name} {how}', flush=True)
  # aggregate: per prompt id (a prompt can appear in a main/extend job and in top-up jobs)
  phase_of = {jid: (d.get('job_id') or jid) for jid, d in local.items()}
  per_prompt = {}
  agg = collections.defaultdict(lambda: collections.Counter())
  for jid in sorted(local):
    phase = 'topup32k' if jid.startswith('topup32k-') else 'pilot32k' if jid.startswith('pilot32k-') else 'topup' if jid.startswith('topup-') else 'extend' if jid.startswith('extend-') else 'main'
    rows = json.loads((OUT / (Path(local[jid]['file']).name.removesuffix('.jsonl.gz') + '.json')).read_text())
    for r in rows:
      dom = r['config'].split('-')[0]
      vc = sum(s['accuracy'] == 1.0 for s in r['samples'])
      tc = sum(s['accuracy'] == 1.0 or s['tolerant'] is True for s in r['samples'])
      changed = sum((s['accuracy'] == 1.0) != (s['host_accuracy'] == 1.0) for s in r['samples'])
      for key in ('all', dom, r['config'], f'{phase}:{dom}', f'{phase}:{r["config"]}'):
        c = agg[key]
        c['prompts'] += 1
        c['traces'] += len(r['samples'])
        c['correct'] += vc
        c['correct_or_tolerant'] += tc
        c['format_ok'] += sum(s['format_ok'] for s in r['samples'])
        c['truncated'] += sum(s['finish'] == 'length' for s in r['samples'])
        c['verdict_changed_vs_host'] += changed
      p = per_prompt.setdefault(r['id'], dict(id=r['id'], domain=dom, config=r['config'], reward_type=r['reward_type'], traces=0, correct=0,
                                               correct_or_tolerant=0, phases=[]))
      p['traces'] += len(r['samples'])
      p['correct'] += vc
      p['correct_or_tolerant'] += tc
      p['phases'].append(phase)
  solved = collections.defaultdict(lambda: collections.Counter())
  for p in per_prompt.values():
    for key in ('all', p['domain'], p['config']):
      solved[key]['distinct_prompts'] += 1
      solved[key]['solved_vero'] += p['correct'] > 0
      solved[key]['solved_vero_or_tolerant'] += p['correct_or_tolerant'] > 0
  reg = collections.Counter()
  for d in regional.values():
    reg['jobs'] += 1
    reg['prompts'] += d.get('prompts') or 0
    reg['traces'] += d.get('samples') or 0
    reg['correct'] += d.get('correct') or 0
  summary = dict(at=time.time(), scorer='trace_score.py (Vero acc_reward @ zlab-princeton/vero 025ca3c, unchanged) + web_action_lenient + partial_score',
                 local_jobs=len(local), distinct_prompts_by_key={k: dict(v) for k, v in sorted(solved.items())},
                 traces_by_key={k: dict(v) for k, v in sorted(agg.items())},
                 europe_host_scored=dict(reg, note='job files stay in europe-west4; counts from host summaries (same scorer code); not in distinct_prompts_by_key'),
                 target='60,000 distinct prompts per domain with >=1 correct trace (user 2026-10-26)')
  (RUN / 'results' / 'rescore-summary.json').write_text(json.dumps(summary, indent=1))
  with open(RUN / 'results' / 'prompt-status.jsonl', 'w') as f:
    for p in sorted(per_prompt.values(), key=lambda p: p['id']):
      f.write(json.dumps(p) + '\n')
  for k in ('chart_ocr', 'spatial_action'):
    s = solved[k]
    print(f'{k}: {s["distinct_prompts"]} distinct prompts, {s["solved_vero"]} solved (Vero), {s["solved_vero_or_tolerant"]} solved (Vero or tolerant)')
  print('verdicts changed vs host:', agg['all']['verdict_changed_vs_host'], 'of', agg['all']['traces'], 'traces; europe host-scored jobs:', dict(reg))


if __name__ == '__main__':
  main()
