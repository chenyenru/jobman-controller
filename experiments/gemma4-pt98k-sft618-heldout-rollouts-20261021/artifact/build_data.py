"""Build the rollout-comparison artifact's data from the eval's scored rows (read-only).

Writes, next to this script:
- meta.js: per-question scores and flags for base, SFT-103, SFT-309 and SFT-618 (inlined into the page), AIME counts,
  the hand-audited grader disagreements, the hardware-divergence measurements and provenance;
- rollouts-<key>.json: held-out display text per checkpoint (outputs over 14,000 characters trimmed in the middle).
"""
import glob
import json
import math
import os
from pathlib import Path
import time

RUN = '/home/rebecca/gemma4-posttraining98k-sft-20261020/eval/'
EVAL = RUN + 'results/'
OUT = Path(__file__).parent
HEAD, TAIL, LIMIT = 7000, 3500, 14000
CKPTS = [  # key, eval label, display name, optimizer update, epoch
    ('base', 'base-step0', 'Base', 0, 0),
    ('u103', 'sft-update103', 'SFT-103', 103, 0.33),
    ('u309', 'sft-update309', 'SFT-309', 309, 1),
    ('u618', 'sft-update618', 'SFT-618', 618, 2),
]

# Hand-audit notes on individual questions: index -> [(checkpoint key or None, text)].
NOTES = {
    0: [('u618', 'Applies the "less than 100" bound to m instead of the band size and boxes 968.'),
        ('base', 'Its primary credit comes from a "98" written after a fake user turn; the turn-cut score removes it.')],
    1: [('u618', 'Repetition flag is a false positive: a nine-case expansion that repeats "This term does not contribute to the x^2 term", not a loop.')],
    6: [('u618', 'Invents function values (h(12) = 24, h(16) = 24) and declares a non-matching pair an intersection.')],
    7: [('u618', 'Starts from a false premise ("the product must be an integer") and concludes "No solution". Base answers 11.25 in 10 tokens.')],
    11: [('u618', 'Accepts (-22, -5) as a ceiling/floor pair, then merges the intervals.')],
    13: [('u618', 'Computes s(t(1)) instead of solving t(x) = 1.')],
    145: [('u618', 'Exact equation loop, "\\prod_{i=1}^5 (x_i^2 + 2) = \\prod ..." repeated to the 8,192-token budget.')],
    251: [('u618', 'Runaway enumeration, counting 24, 25, 26, ... until the budget runs out.')],
    260: [('u618', 'Finds both gold triples, adds two unverified spurious ones, and boxes all four.')],
    286: [('u618', 'Tries m = 1, 2, ..., 220 one by one and never finishes.')],
    290: [('u618', 'Makes a sign slip, concludes "no real solutions" and boxes 0.')],
    300: [('u618', 'Treats a trisector as the bisector, gets alpha = 540 degrees and reports an angle of -180 degrees without a sanity check.')],
    332: [('u618', 'Correct: (524288k)^{4/19} = 16k^{4/19}, since 524288 = 2^19.')],
    354: [('u618', 'Sentence loop ("This means for each arc, the numbers must be in increasing order ...").')],
    420: [('u618', 'Degrades into letter stutter ("Let QQQQQQQQ(x) = f(x) - x").')],
    427: [('u618', 'Claims "421 = 13 x 31" (that is 403; 421 is prime) and answers 19. Base answers 40 in 31 tokens.')],
}

# Every SFT row where the two scorers disagree, read by hand. verdict: True = the answer is right.
AUDIT = {
    'u103': {122: (True, 'Boxes k < -1/5, the gold interval (-inf, -1/5) written as an inequality. Strict misses it.'),
             371: (True, 'Boxes "1 p.m."; the reasoning names Monday. Counted correct; strict misses it.'),
             372: (False, 'Loops to the 8,192-token budget without answering. Primary picks "20" out of a repeated fraction line.')},
    'u309': {122: (True, 'Boxes k < -1/5, the gold interval written as an inequality. Strict misses it.'),
             355: (False, 'Loops to the budget on a functional equation and never answers. Primary extracts "x = 0" from the loop.'),
             371: (False, 'Boxes "1:00 a.m. Tuesday"; gold is 1 p.m. Monday. Primary credits a wrong answer.')},
    'u618': {110: (False, 'Boxes 24\\pi; the question asks for \\pi times the difference, so gold is 24. Primary credits it.'),
             122: (True, 'Boxes k < -1/5, the gold interval written as an inequality. Strict misses it.'),
             355: (False, 'Boxes only f(x) = 0; gold needs f(x) = 0 and f(x) = x^2. Primary credits it.'),
             371: (True, 'Boxes "1:00 p.m."; the reasoning names Monday. Counted correct; strict misses it.')},
}


def rows_of(label):
  out = {}
  for f in glob.glob(EVAL + label + '/jobs/*.scored.jsonl'):
    for line in open(f):
      r = json.loads(line)
      key = (r['dataset'], r['index'])
      assert key not in out, (label, key)
      out[key] = r
  return out


def fin(r):
  if r['finish_reason'] == 'length':
    return 'len'
  return {106: 'turn', 1: 'eos'}.get(r['stop_token_id'], 'stop')


def trim(text):
  if len(text) <= LIMIT:
    return [text, 0]
  return [text[:HEAD] + '⁣' + text[-TAIL:], len(text) - HEAD - TAIL]


def arm(r):
  d = r['diagnostics']
  return dict(tok=r['generated_tokens'], fin=fin(r), P=int(r['primary']['correct']), S=int(r['secondary']['correct']),
              tP=int(r['turn_cut']['primary']['correct']), tS=int(r['turn_cut']['secondary']['correct']),
              pred=(r['primary']['normalized'] or '')[:80], spred=(r['secondary']['parsed'] or '')[:80],
              ef=int(d['extraction_failure']), rep=int(d['repetition']), fmt=int(d['format_ok']),
              fake=int(r['turn_cut']['cut_at'] is not None), cut=r['turn_cut']['cut_at'],
              hw=r['accelerator'], db=r['decode_batch'], lang=int(d['language_mixing']), stray=int(bool(d['stray_braces'])))


def mcnemar(b, c):
  n = b + c
  return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def main():
  data = {k: rows_of(label) for k, label, *_ in CKPTS}
  state = json.load(open(RUN + 'supervisor-state.json'))
  status = json.load(open(RUN + 'supervisor-status.json'))
  ckinfo = []
  for k, label, name, upd, ep in CKPTS:
    summ = EVAL + label + '/summary.json'
    s = json.load(open(summ)) if os.path.exists(summ) else None
    ls = status['labels'][label]
    held = [key for key in data[k] if key[0] == 'heldout445']
    assert len(held) == 445, (label, len(held))
    aime = {}
    for ds in ('aime2024', 'aime2025'):
      rs = [r for key, r in data[k].items() if key[0] == ds]
      aime[ds] = dict(n=len(rs), P=sum(r['primary']['correct'] for r in rs), S=sum(r['secondary']['correct'] for r in rs),
                      I=sum(bool(r['aime_int_correct']) for r in rs), trunc=sum(r['finish_reason'] == 'length' for r in rs),
                      hw=sorted({f'{r["accelerator"]}' for r in rs}))
      if s:
        sd = s['datasets'][ds]
        assert (sd['total'], sd['correct_primary'], sd['correct_secondary']) == (aime[ds]['n'], aime[ds]['P'], aime[ds]['S']), (label, ds)
    if s:
      sd = s['datasets']['heldout445']
      hp = sum(r['primary']['correct'] for key, r in data[k].items() if key[0] == 'heldout445')
      assert sd['correct_primary'] == hp, label
    ckinfo.append(dict(k=k, label=label, name=name, upd=upd, ep=ep, final=bool(s), units=[ls['done_units'], ls['total_units']],
                       wandb=(s or {}).get('wandb_url') or state['wandb'].get(label, {}).get('url'),
                       gen_sha=(s or {}).get('generations_sha256'), aime=aime,
                       ckpt=next(c for c in json.load(open('/home/rebecca/repo/sft-rl-code-gemma4-pt98k-eval/experiments/gemma4-26b-a4b/posttraining98k-sft/eval/manifest-v8.json'))['checkpoints'] if c['label'] == label)['uri']))

  meta = []
  texts = {k: {} for k, *_ in CKPTS}
  base = data['base']
  for i in range(445):
    b = base[('heldout445', i)]
    q = dict(i=i, id=b['id'], src=b['id'].split(':')[0], q=b['question'], gold=b['gold'], a={})
    for k, *_ in CKPTS:
      r = data[k][('heldout445', i)]
      assert r['id'] == b['id'] and r['gold'] == b['gold']
      q['a'][k] = arm(r)
      texts[k][i] = trim(r['text_with_special'])
    notes = [dict(k=ck, t=t) for ck, t in NOTES.get(i, [])]
    for ck, rows in AUDIT.items():
      if i in rows:
        ok, t = rows[i]
        notes.append(dict(k=ck, t='Grader audit: ' + ('correct' if ok else 'wrong') + '. ' + t))
    q['notes'] = notes
    meta.append(q)

  # the audit covers every SFT disagreement
  audit = []
  for ck, rows in AUDIT.items():
    dis = {m['i'] for m in meta if m['a'][ck]['P'] != m['a'][ck]['S']}
    assert dis == set(rows), (ck, sorted(dis), sorted(rows))
    for i, (ok, t) in sorted(rows.items()):
      a = meta[i]['a'][ck]
      audit.append(dict(k=ck, i=i, id=meta[i]['id'], gold=meta[i]['gold'][:60], P=a['P'], S=a['S'], ok=ok, t=t))
  audited = {}
  for ck in AUDIT:
    corr = 0
    for m in meta:
      a = m['a'][ck]
      corr += AUDIT[ck][m['i']][0] if m['i'] in AUDIT[ck] else a['P']
    audited[ck] = corr

  # cross-check against the eval's own paired test
  comp = json.load(open(EVAL + 'comparison.json'))['comparisons']
  for lab, c in comp.items():
    k = next(x[0] for x in CKPTS if x[1] == lab)
    for key, field in (('P', 'heldout445_primary'), ('S', 'heldout445_strict')):
      bb = sum(1 for m in meta if m['a']['base'][key] and not m['a'][k][key])
      cc = sum(1 for m in meta if m['a'][k][key] and not m['a']['base'][key])
      assert (bb, cc) == (c[field]['b_base_only'], c[field]['c_other_only']), (lab, key)
      assert abs(mcnemar(bb, cc) - c[field]['p_two_sided']) < 1e-9 * max(1e-30, c[field]['p_two_sided']) + 1e-300

  probe = json.load(open(EVAL + 'layout-probes/v6e-32-control-beb0eb7de1b9.json'))
  hwdiv = dict(cross=probe['disclosure_hardware_only']['metrics'], same=probe['decision']['metrics'],
               cross_ref=probe['disclosure_hardware_only']['compared_with'], source='results/layout-probes/v6e-32-control-beb0eb7de1b9.json')

  info = dict(built=time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()), ckpts=ckinfo, audit=audit, audited=audited, hwdiv=hwdiv,
              comparison_checked=sorted(comp))
  js = 'window.META = ' + json.dumps(meta, separators=(',', ':')) + ';\nwindow.INFO = ' + json.dumps(info, separators=(',', ':')) + ';\n'
  (OUT / 'meta.js').write_text(js)
  for k, t in texts.items():
    (OUT / f'rollouts-{k}.json').write_text(json.dumps(t, separators=(',', ':')))
  for c in ckinfo:
    h = [m['a'][c['k']] for m in meta]
    print(c['name'], 'final' if c['final'] else 'running', c['units'], 'P', sum(a['P'] for a in h), 'S', sum(a['S'] for a in h),
          'tP', sum(a['tP'] for a in h), 'tS', sum(a['tS'] for a in h), 'audited', audited.get(c['k']),
          'aime', {d: (v['n'], v['P'], v['I']) for d, v in c['aime'].items()})
  print('meta bytes', (OUT / 'meta.js').stat().st_size, {k: (OUT / f'rollouts-{k}.json').stat().st_size for k in texts})
  print('comparison.json checked for', sorted(comp), '| hwdiv', hwdiv['cross'], hwdiv['same'])


if __name__ == '__main__':
  main()
