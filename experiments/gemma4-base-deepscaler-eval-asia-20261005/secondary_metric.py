"""Secondary, clearly labeled metric for gemma4-base-deepscaler-eval-asia-20261005 (user request 2026-10-05).

NOT the DeepScaleR protocol. The primary metric (last \\boxed{}, RewardMathFn) is unchanged. This secondary metric grades the
FIRST non-empty \\boxed{...} in the completion with the same pinned grader (score.py: grade_answer_mathd OR grade_answer_sympy,
10 s limit). Rationale: the base model often answers and then fails to end its turn (repeats, re-states the problem whose
instruction ends in an empty \\boxed{}, or invents text turns), so the last box frequently comes from runaway text.
See analysis/stop_variants_20261005.json and README.
"""
import json, subprocess
from pathlib import Path

P = Path(__file__).parent
NAME = 'first_nonempty_box'
LABEL = 'pass@1, secondary: first non-empty \\boxed{} (not DeepScaleR protocol)'
SCORE_PY = '/home/rebecca/gemma4-base-deepscaler-eval-asia-20261005/score-venv/bin/python'


def boxes(t):
    out = []; i = 0
    while True:
        j = t.find('\\boxed', i)
        if j < 0: return out
        k = t.find('{', j)
        if k < 0: return out
        d = 0; e = k
        while e < len(t):
            d += t[e] == '{'; d -= t[e] == '}'
            if d == 0: break
            e += 1
        out.append(t[k+1:e]); i = e + 1


def first_nonempty(text):
    return next((b for b in boxes(text) if b.strip()), None)


def grade(rows, answers):
    """Return {index:sample -> (predicted, correct)} for the secondary rule."""
    reqs = []
    for r in rows:
        pred = first_nonempty(r['generated_text'])
        reqs.append(dict(id=f"{r['index']}:{r['sample']}", text=('\\boxed{' + pred + '}') if pred is not None else '',
                         answer=answers[r['index']]))
    p = subprocess.run([SCORE_PY, str(P/'score.py')], input=''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in reqs),
                       capture_output=True, text=True, timeout=1800)
    if p.returncode: raise RuntimeError('secondary scorer failed: ' + p.stderr[-1500:])
    graded = {x['id']: x for x in map(json.loads, p.stdout.splitlines())}
    assert len(graded) == len(rows)
    return {k: (g['predicted'], bool(g['correct'])) for k, g in graded.items()}


def annotate(rows, answers):
    g = grade(rows, answers)
    for r in rows:
        pred, ok = g[f"{r['index']}:{r['sample']}"]
        r[f'predicted_{NAME}'] = pred; r[f'correct_{NAME}'] = ok
    return rows


def totals(rows):
    """Aggregate only when every row carries the secondary fields (otherwise None: backfill pending)."""
    if not rows or any(f'correct_{NAME}' not in r for r in rows): return None
    c = sum(r[f'correct_{NAME}'] for r in rows)
    return dict(metric=LABEL, correct_samples=c, pass_at_1=c/len(rows),
                no_answer=sum(r[f'predicted_{NAME}'] in (None, '') for r in rows))


if __name__ == '__main__':
    # One-time backfill of existing batch files (adds secondary fields only; primary fields untouched).
    import glob, os
    n = 0
    for f in sorted(glob.glob(str(P/'results/*/batch-*.json'))):
        ds = f.split('/')[-2]
        x = json.load(open(f))
        if all(f'correct_{NAME}' in r for r in x['rows']): continue
        answers = {r['index']: r['answer'] for r in json.load(open(P/'data'/f'{ds}.json'))}
        before = [{k: v for k, v in r.items()} for r in x['rows']]
        annotate(x['rows'], answers)
        assert all(all(r[k] == b[k] for k in b) for r, b in zip(x['rows'], before)), 'primary fields changed'
        tmp = f + '.tmp'; open(tmp, 'w').write(json.dumps(x, ensure_ascii=False)); os.replace(tmp, f); n += 1
        print('backfilled', f, flush=True)
    print('backfilled files:', n)
