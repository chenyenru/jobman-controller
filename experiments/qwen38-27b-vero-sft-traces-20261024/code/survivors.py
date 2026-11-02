"""Distinct prompts surviving the recommended SFT filter policy (2026-10-30), from classify_traces.py output.

Policy: keep correct + clean traces (strict Vero, or tolerant web_action to be rewritten to the canonical format); drop truncated,
format-fail, wrong and partial; drop closed-answer prompts (multiple choice, yes/no, 2-3 item orderings) whose pass rate c/n is at most
min(2 x chance, 0.5) (lucky-guess risk); drop traces with a heuristic flag: tokens > 3x or < 0.2x the config median of correct-clean
traces, 8-gram duplicate fraction > DUP8, a >=30-char line repeated >= LINEREP times, > WAITS "wait"s, image denial, > CJK CJK chars,
answer-guessing from the grader or the dataset (classify_traces META_GRADER / META_DATASET).
Also prints, per filter, the survivors with only that filter switched off (what each filter costs). A prompt survives with >= 1 surviving trace (1 trace per prompt at export).
usage: python survivors.py CLASSIFY.jsonl[.gz] ...   (several files, e.g. us-east5 + europe-west4 labels, are merged per prompt id)
"""
import collections, gzip, json, statistics, sys

DUP8, LINEREP, WAITS, CJK = 0.35, 5, 40, 20
FLAGS = ('length', 'loop', 'thrash', 'denial', 'language', 'guessing')


def flags(t, med):
  f = set()
  if t['tok'] > 3 * med or t['tok'] < 0.2 * med:
    f.add('length')
  if t['dup8'] > DUP8 or t['linerep'] >= LINEREP:
    f.add('loop')
  if t['wait'] > WAITS:
    f.add('thrash')
  if t['denial']:
    f.add('denial')
  if t['cjk'] > CJK:
    f.add('language')
  if t.get('grader') or t.get('dataset'):
    f.add('guessing')
  return f


def main():
  merged, read, skipped = {}, 0, set()
  for path in sys.argv[1:]:
    lines = (gzip.open(path, 'rt') if path.endswith('.gz') else open(path)).read().splitlines()
    h = json.loads(lines[0])
    read += h['jobs_read']
    skipped |= set(h['skipped_jobs'])
    for x in map(json.loads, lines[1:]):
      if x['id'] in merged:
        m = merged[x['id']]
        m['n'], m['c'], m['traces'] = m['n'] + x['n'], m['c'] + x['c'], m['traces'] + x['traces']
      else:
        merged[x['id']] = x
  prompts = list(merged.values())
  toks = collections.defaultdict(list)
  for x in prompts:
    toks[x['config']].extend(t['tok'] for t in x['traces'])
  med = {k: statistics.median(v) for k, v in toks.items() if v}
  rows = collections.defaultdict(collections.Counter)
  tr = collections.Counter()
  for x in prompts:
    r = rows[x['config']]
    r['prompts'] += 1
    if not x['c']:
      continue
    r['solved'] += 1
    if not x['traces']:
      r['no_clean'] += 1
      continue
    r['clean'] += 1
    guess = x['p'] is not None and x['c'] / x['n'] <= min(2 * x['p'], 0.5)
    fl = [flags(t, med[x['config']]) for t in x['traces']]
    for f in fl:
      tr['traces'] += 1
      tr.update(f)
      tr['flagged'] += bool(f)
    ok = [t for t, f in zip(x['traces'], fl) if not f]
    if guess:
      r['guess'] += 1
    if not ok:
      r['all_flagged'] += 1
    if ok and not guess:
      r['survive'] += 1
      r['survive_tol_only'] += all(t['tol'] for t in ok)
    if ok:
      r['survive_no_guess_filter'] += 1
    for k in FLAGS:
      r['off_' + k] += (not guess) and any(not (f - {k}) for f in fl)
  print('jobs read', read, 'skipped in the first file (read from the others?)', len(skipped))
  print('thresholds', dict(DUP8=DUP8, LINEREP=LINEREP, WAITS=WAITS, CJK=CJK), 'medians', {k.split('-', 1)[1]: int(v) for k, v in med.items()})
  print('trace flags', {k: tr[k] for k in ('traces', 'flagged') + FLAGS})
  cols = ('prompts', 'solved', 'guess', 'all_flagged', 'survive', 'survive_tol_only', 'survive_no_guess_filter') + tuple('off_' + k for k in FLAGS)
  dom = collections.defaultdict(collections.Counter)
  for k in sorted(rows):
    dom[k.split('-', 1)[0]].update(rows[k])
    print(f'{k.split("-", 1)[1]:<26}', ' '.join(f'{c}={rows[k][c]}' for c in cols))
  for d, r in dom.items():
    print(f'== {d:<23}', ' '.join(f'{c}={r[c]}' for c in cols))


if __name__ == '__main__':
  main()
