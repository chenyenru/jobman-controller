"""Analysis only (production grading unchanged): rescore saved generations under alternative answer-extraction /
simulated-stop rules. Uses the same pinned DeepScaleR grader via score.py."""
import json, glob, subprocess, collections, concurrent.futures, re
from pathlib import Path
P = Path(__file__).parent.parent
data = {k: {r['index']: r for r in json.load(open(P/f'data/{k}.json'))} for k in ['aime', 'amc', 'math', 'minerva', 'olympiad_bench']}
rows = [(f.split('/')[-2], x) for f in sorted(glob.glob(str(P/'results/*/batch-*.json'))) for x in json.load(open(f))['rows']]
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
MARKERS = ['<<user>>', '<|turn>', '<turn|>', '<start_of_turn>', '\nuser\n', '\nUser:', '\nQuestion:', '\nProblem:']
def cut(text, problem):
    """Simulated stop strings: end at the first invented turn marker or the first re-statement of the problem
    that begins after some other text (a leading echo is skipped, since the solution follows it)."""
    head = problem[:60]
    start = len(head) if text.lstrip().startswith(head) else 0
    ends = [text.find(m, 1) for m in MARKERS] + [text.find(head, start + 1)]
    ends = [e for e in ends if e > 0]
    return text[:min(ends)] if ends else text
def last_nonempty(b): return ([x for x in b if x.strip()] or [None])[-1]
def first_nonempty(b): return ([x for x in b if x.strip()] or [None])[0]
V = {
    'last (DeepScaleR, current)': lambda t, p: (boxes(t) or [None])[-1],
    'first non-empty': lambda t, p: first_nonempty(boxes(t)),
    'simulated stop + last non-empty': lambda t, p: last_nonempty(boxes(cut(t, p))),
}
reqs = []
for n, (k, x) in enumerate(rows):
    prob = data[k][x['index']]
    for v, fn in V.items():
        pred = fn(x['generated_text'], prob['problem'])
        reqs.append(dict(id=f'{v}|{k}|{n}', text=('\\boxed{' + pred + '}') if pred is not None else '', answer=prob['answer']))
chunks = [reqs[i::3] for i in range(3)]
def run(c):
    return [json.loads(l) for l in subprocess.run([str(P/'score-venv/bin/python'), str(P/'score.py')],
            input=''.join(json.dumps(r) + '\n' for r in c), capture_output=True, text=True).stdout.splitlines()]
with concurrent.futures.ThreadPoolExecutor(3) as ex:
    out = [o for r in ex.map(run, chunks) for o in r]
c = collections.Counter(); m = collections.Counter(); tot = collections.Counter(k for k, _ in rows)
for o in out:
    v, k, _ = o['id'].split('|'); c[(v, k)] += o['correct']; m[(v, k)] += o['predicted'] in (None, '')
res = {v: {k: dict(correct=c[(v, k)], total=tot[k], pass_at_1=round(c[(v, k)]/tot[k], 4), no_answer=m[(v, k)]) for k in tot} for v in V}
res['samples'] = len(rows); res['graded'] = len(out)
(P/'analysis/stop_variants_20261005.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
