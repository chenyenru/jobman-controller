"""Collect NGU-paper eval results from the eval host, compute the paper's metrics, log W&B.

Metrics (arXiv 2609.13443, Tables 2-3): pass@1 per dataset (mean correct over the
32 samples, averaged over problems), the AIME/BRUMO average, and pass@1 by
difficulty bucket from the base model's pass@64 at T=0.7/top-p 0.8. The paper
defines hard as pass@64 = 0 and reports medium/easy means (2.9% / 46.1%) without
the boundary; here medium is a base solve rate in (0, 10%] and easy is above it.
95% intervals bootstrap over problems.
"""
import hashlib, json, pathlib, random, sys, time, traceback
R = pathlib.Path(__file__).parent
sys.path.insert(0, str(R)); sys.path.insert(0, '/home/rebecca/repo/jobman')
import ops
from jobman.database import Database
from jobman.external import ExternalRuns
DATASETS = ('aime_2025_openinstruct', 'brumo_2025_openinstruct')
SHORT = {'aime_2025_openinstruct': 'aime25', 'brumo_2025_openinstruct': 'brumo25'}
MEDIUM_MAX = 0.10
DURABLE = pathlib.Path('/home/rebecca/ngu-section5-20260916/east5-v6e32-20260919/observed-durable.json')
EVAL_EVERY = 100   # authors' script: local_eval_every 100
PUBLISH_RETRY_SECONDS, PUBLISH_ATTEMPTS = 1800, 3


def schedule(ops_module):
    """Publish each every-100-step checkpoint's weights to HF, then queue its paper eval."""
    import subprocess
    from publication_spec import spec_for
    state_path = R / 'publications.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    durable = json.loads(DURABLE.read_text()) if DURABLE.exists() else None
    if durable and durable['step'] % EVAL_EVERY == 0 and durable['step'] > 0 and str(durable['step']) not in state:
        state[str(durable['step'])] = dict(phase='PENDING', durable=durable, attempts=0)
    for key, entry in state.items():
        step = int(key); d = R / 'publications' / key; d.mkdir(parents=True, exist_ok=True)
        receipt, log = d / 'receipt.json', d / 'publish.log'
        if entry['phase'] in ('PENDING', 'RETRY_WAIT') and time.time() >= entry.get('retry_at', 0) and entry['attempts'] < PUBLISH_ATTEMPTS:
            (d / 'spec.json').write_text(json.dumps(spec_for(entry['durable'])))
            proc = subprocess.Popen([sys.executable, str(R / 'run_eval_publication.py'), str(d / 'spec.json'), str(receipt)],
                                    stdout=log.open('ab'), stderr=subprocess.STDOUT, start_new_session=True)
            entry.update(phase='PUBLISHING', pid=proc.pid, started_at=time.time(), attempts=entry['attempts'] + 1)
        elif entry['phase'] == 'PUBLISHING':
            alive = pathlib.Path('/proc/%d' % entry['pid']).exists() and not pathlib.Path('/proc/%d/status' % entry['pid']).read_text().count('zombie')
            if receipt.exists():
                rec = json.loads(receipt.read_text())
                job = dict(order=100 + step, label='paper-step%04d' % step, purpose='paper-eval', step=step,
                           checkpoint=dict(source='hf', path='checkpoint/%d/weights' % step, url=rec['url'], sha256=rec['sha256'], bytes=rec['bytes'],
                                           revision=rec['revision'], source_checkpoint=rec['source']),
                           datasets=jobs()[1]['datasets'], sampling=jobs()[1]['sampling'], protocol=jobs()[1]['protocol'])
                path = R / 'queue' / ('%03d-%s.json' % (job['order'], job['label'])); save(path, job)
                ops_module.ssh('python3 -c ' + __import__('shlex').quote("import sys,pathlib;p=pathlib.Path('" + str(path) + "');p.parent.mkdir(parents=True,exist_ok=True);p.write_text(sys.stdin.read())"),
                               input=path.read_text())
                entry.update(phase='QUEUED', receipt=rec, queued_at=time.time())
            elif not alive:
                entry.update(phase='RETRY_WAIT' if entry['attempts'] < PUBLISH_ATTEMPTS else 'FAILED', retry_at=time.time() + PUBLISH_RETRY_SECONDS)
    save(state_path, state)
    return state


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix('.tmp'); t.write_text(json.dumps(x, indent=2)); t.replace(p)


def jobs(): return sorted((json.loads(p.read_text()) for p in (R / 'queue').glob('*.json')), key=lambda j: j['order'])


def local_problems(label, dataset):
    return {int(p.stem.split('-')[1]): json.loads(p.read_text()) for p in sorted((R / 'results' / label / dataset).glob('problem-*.json'))}


def rate(problem): return sum(bool(c['correct']) for c in problem['completions']) / len(problem['completions'])


def difficulty():
    """Base pass@64 solve rate per (dataset, problem) at T=0.7/top-p 0.8."""
    base = {}
    for p in sorted((R.parent / 'aime2025' / 'results').glob('problem-*.json')):
        r = json.loads(p.read_text()); base[('aime_2025_openinstruct', r['problem_index'])] = rate(r)
    for i, r in local_problems('difficulty-base-brumo', 'brumo_2025_openinstruct').items():
        base[('brumo_2025_openinstruct', i)] = rate(r)
    return base


def bucket(x): return 'hard' if x == 0 else 'medium' if x <= MEDIUM_MAX else 'easy'


def ci(values, n=2000, seed=0):
    rng = random.Random(seed); m = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(m)) / m for _ in range(n))
    return [means[int(0.025 * n)], means[int(0.975 * n) - 1]]


def metrics(job, base):
    out = {'label': job['label'], 'step': job['step'], 'samples_per_problem': job['sampling']['n']}
    per = {}
    for d in job['datasets']:
        probs = local_problems(job['label'], d['name'])
        if len(probs) != d['count']: return None
        per[d['name']] = {i: rate(p) for i, p in probs.items()}
        v = list(per[d['name']].values())
        out[SHORT[d['name']]] = dict(pass_at_1=sum(v) / len(v), ci95=ci(v), problems=len(v),
                                     pass_at_n=sum(x > 0 for x in v) / len(v),
                                     truncated=sum(c['finish_reason'] == 'length' for p in probs.values() for c in p['completions']),
                                     extraction_fallback=sum(bool(c.get('extraction_fallback')) for p in probs.values() for c in p['completions']))
    if len(per) == 2:
        out['average'] = (out['aime25']['pass_at_1'] + out['brumo25']['pass_at_1']) / 2
        if len(base) == 60:
            groups = {}
            for d, vals in per.items():
                for i, x in vals.items(): groups.setdefault(bucket(base[(d, i)]), []).append(x)
            out['difficulty'] = {k: dict(pass_at_1=sum(v) / len(v), problems=len(v), ci95=ci(v)) for k, v in groups.items()}
    return out


def main():
    import wandb
    claim = json.loads((R / 'claim.json').read_text()); store = ExternalRuns(Database())
    run = wandb.init(entity='yec01764', project='ngu-base-replication', id='qwen3-4b-deepscaler-paper-eval-20260922',
                     name='qwen3-4b-deepscaler-paper-eval-20260922', resume='allow', dir=str(R),
                     config=dict(protocol=jobs()[0]['protocol'], medium_max_base_rate=MEDIUM_MAX))
    save(R / 'wandb.json', dict(url=run.url))
    logged = set(json.loads((R / 'logged.json').read_text())) if (R / 'logged.json').exists() else set()
    while True:
        try:
            labels = [j['label'] for j in jobs()]
            # Only fixed file names are read on the host; no directory discovery.
            snap = ops.rpc("import json,pathlib;r=pathlib.Path('" + str(R) + "');out={'runner':None,'progress':{},'have':{}}\n"
                           "p=r/'runner-status.json'\nout['runner']=json.loads(p.read_text()) if p.exists() else None\n"
                           "for l in " + json.dumps(labels) + ":\n q=r/'results'/l/'progress.json'\n out['progress'][l]=json.loads(q.read_text()) if q.exists() else None\n"
                           " out['have'][l]={d:[i for i in range(30) if (r/'results'/l/d/f'problem-{i:05d}.json').exists()] for d in " + json.dumps(list(DATASETS)) + "}\n"
                           "print(json.dumps(out))")
            for job in jobs():
                l = job['label']
                for d in job['datasets']:
                    have = local_problems(l, d['name']).keys()
                    missing = [i for i in snap['have'][l].get(d['name'], []) if i not in have][:4]
                    if missing:
                        block = ops.rpc("import json,pathlib;r=pathlib.Path('" + str(R / 'results' / l / d['name']) + "');print(json.dumps({i:json.loads((r/f'problem-{i:05d}.json').read_text()) for i in " + json.dumps(missing) + "}))")
                        for i, rec in block.items(): save(R / 'results' / l / d['name'] / f'problem-{int(i):05d}.json', rec)
                if snap['progress'].get(l): save(R / 'results' / l / 'progress.json', snap['progress'][l])
            publications = schedule(ops)
            base = difficulty(); summary = {}
            for job in jobs():
                if job['purpose'] != 'paper-eval': continue
                m = metrics(job, base)
                if not m: continue
                summary[job['label']] = m; save(R / 'results' / job['label'] / 'metrics.json', m)
                key = job['label'] + ('+difficulty' if 'difficulty' in m else '')
                if key not in logged:
                    flat = {'eval/aime25_pass@1': m['aime25']['pass_at_1'], 'eval/brumo25_pass@1': m['brumo25']['pass_at_1'], 'eval/average_pass@1': m['average']}
                    flat.update({f'eval/{k}_pass@1': v['pass_at_1'] for k, v in m.get('difficulty', {}).items()})
                    run.log(flat, step=job['step']); logged.add(key); save(R / 'logged.json', sorted(logged))
            save(R / 'paper-eval-summary.json', dict(at=time.time(), runner=snap['runner'], results=summary,
                                                    difficulty_complete=len(base) == 60, wandb_url=run.url,
                                                    publications={k: v['phase'] for k, v in publications.items()}))
            store.observe(claim['claim_token'], 'RUNNING', detail=json.dumps(dict(phase=(snap['runner'] or {}).get('phase', 'STARTING'),
                          root=str(R), status_path=str(R / 'paper-eval-summary.json'), wandb_urls=[run.url])))
        except Exception as exc:
            save(R / 'collector-error.json', dict(at=time.time(), error=str(exc)[-1500:], traceback=traceback.format_exc()[-3000:]))
        time.sleep(60)


if __name__ == '__main__':
    main()
