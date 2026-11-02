"""Per-trace filter labels for the SFT export (user 2026-10-30: "if we follow your recommended policy, how many survivors are there").

Pass 1 (this script): reads every collected job file this controller may read (local results/jobs, or streamed from gs://rebecca_east5,
same region as the controller; europe-west4 files are never read here and are reported from their host summaries) and writes one
line per prompt: id, config, reward type, chance level, samples n, correct c (Vero strict, or tolerant web_action), and features of
every correct + clean trace. Thresholds are applied by survivors.py, so they can change without rereading the files.
correct-clean = finish_reason 'stop' and format_ok and (accuracy 1.0 or, web_action only, tolerant match).
usage: python classify_traces.py OUT.jsonl [--workers N] [--jobs JOBS.json --bucket gs://rebecca_europe_west4/]
--jobs/--bucket: classify only the listed done_jobs records, streaming objects under --bucket; used on a europe-west4 host of this run
(user 2026-10-25 "for the europe ones, let europe tpu do it") so Europe files are read in-region and only these labels cross.
"""
import argparse, gzip, json, re, subprocess, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from web_action_lenient import match

RUN = Path(__file__).resolve().parent.parent
OPT = re.compile(r'^\s*\(?([A-H])[.):]\s', re.M)
# Denial: the model says it has no access to the image itself (not "I don't see any legend in the image").
DENIAL = re.compile(r"\b(?:can(?:no|')t|unable to|not able to|don't have access to) (?:see|view|access|load|open)?\s?(?:the|this|your|an?) "
                    r"(?:image|picture|photo|screenshot)s?(?: directly| itself)?\s*[,.;)]|\bno (?:image|picture|screenshot) (?:is |was )?"
                    r"(?:provided|attached|shown|available)|\bwithout (?:seeing|access to) the (?:image|picture|screenshot)\b", re.I)
# Answer-guessing from the grader or dataset instead of the image (2026-10-30 inspection): grader = speculating what the checker accepts;
# dataset = speculating what the dataset's/benchmark's answer probably is. Plain "ground truth depth" etc. is not flagged.
META_GRADER = re.compile(r"\bthe grader\b|\b(?:grader|checker|evaluator) (?:might|may|would|will|probably)? ?(?:expects?|accepts?|wants?)\b", re.I)
META_DATASET = re.compile(r"\b(?:dataset|benchmark|question)'?s? (?:ground[- ]truth|intended answer|expected answer|answer key)\b"
                          r"|\b(?:typical|likely|probable|intended) ground[- ]truth\b|\bground[- ]truth (?:is |would be |might be )?(?:probably|likely)\b"
                          r"|\bexpected answer (?:is|would be|might be) (?:probably|likely)\b|\bthe expected answer is probably\b", re.I)
META = re.compile(r'\bground[- ]truth\b|\bthe grader\b|\breward (?:function|model)\b', re.I)
CJK = re.compile(r'[぀-ヿ一-鿿가-힯]')
WAIT = re.compile(r'\bwait\b', re.I)


def chance(r, text):
  """Probability a uniform guess is right, for closed-answer prompts; None when the answer space is open."""
  rt, gt = r['reward_type'], str(r['ground_truth']).strip().lower()
  if rt == 'multiple_choice':
    k = len(set(OPT.findall(text)))
    return 1 / (k if k >= 2 else 5 if 'robo2vlm' in r['file'] else 4)
  if rt == 'string_match' and gt in ('yes', 'no'):
    return 0.5
  if rt == 'number_list':
    k = len(re.findall(r'-?\d+', gt))
    return {1: None, 2: 1 / 2, 3: 1 / 6}.get(k)
  return None


def features(s):
  t = s.get('text') or ''
  w = t.split()
  grams = [tuple(w[i:i + 8]) for i in range(max(0, len(w) - 7))]
  lines = [x.strip() for x in t.splitlines() if len(x.strip()) >= 30]
  return dict(tok=s.get('completion_tokens') or 0, dup8=round(1 - len(set(grams)) / len(grams), 3) if grams else 0.0,
              linerep=max((lines.count(x) for x in set(lines)), default=0), wait=len(WAIT.findall(t)), denial=bool(DENIAL.search(t)),
              cjk=len(CJK.findall(t)), meta=bool(META.search(t)), grader=bool(META_GRADER.search(t)), dataset=bool(META_DATASET.search(t)))


def job(d, bucket='gs://rebecca_east5/'):
  f, u = d.get('file'), d.get('uri') or ''
  if f and Path(RUN / f if not f.startswith('/') else f).exists():
    raw = Path(RUN / f if not f.startswith('/') else f).read_bytes()
  elif u.startswith(bucket):
    for attempt in range(4):  # parallel gcloud starts occasionally fail on credential refresh; retry
      r = subprocess.run(['gcloud', 'storage', 'cat', u], capture_output=True)
      if not r.returncode:
        break
      time.sleep(5 * (attempt + 1))
    else:
      raise RuntimeError(f'gcloud storage cat {u}: {r.stderr.decode()[-300:]}')
    raw = r.stdout
  else:
    return d['job_id'], None
  out = []
  for line in gzip.decompress(raw).splitlines():
    r = json.loads(line)
    text = ' '.join(c.get('text', '') for c in r['prompt'][0]['content'] if c.get('type') == 'text')
    n = c = 0
    traces = []
    for s in r.get('samples') or []:
      n += 1
      strict = s['accuracy'] == 1.0
      tol = not strict and r['reward_type'] == 'web_action' and s['format_ok'] and match(s['boxed'], r['ground_truth'])
      if strict or tol:
        c += 1
        if s['finish_reason'] == 'stop' and s['format_ok']:
          traces.append(dict(features(s), tol=tol))
    out.append(dict(id=r['id'], config=r['file'].split('/')[0], rt=r['reward_type'], p=chance(r, text), n=n, c=c, traces=traces))
  return d['job_id'], out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('out')
  ap.add_argument('--workers', type=int, default=6)
  ap.add_argument('--jobs')
  ap.add_argument('--bucket', default='gs://rebecca_east5/')
  a = ap.parse_args()
  done = json.loads(Path(a.jobs).read_text()) if a.jobs else list(json.loads((RUN / 'supervisor-state.json').read_text())['done_jobs'].values())
  done = [d for d in done if d.get('kind') != 'judge']  # manifest v8 judge outputs are audit tags, not traces
  prompts, skipped = {}, []
  with ProcessPoolExecutor(a.workers) as ex:
    for i, (jid, recs) in enumerate(ex.map(job, done, [a.bucket] * len(done), chunksize=4)):
      if recs is None:
        skipped.append(jid)
        continue
      for r in recs:
        x = prompts.setdefault(r['id'], dict(id=r['id'], config=r['config'], rt=r['rt'], p=r['p'], n=0, c=0, traces=[]))
        x['n'] += r['n']
        x['c'] += r['c']
        x['traces'] += r['traces']
      if i % 250 == 0:
        print(i, len(done), len(prompts), flush=True)
  with open(a.out, 'w') as fh:
    fh.write(json.dumps(dict(jobs_read=len(done) - len(skipped), skipped_jobs=skipped)) + '\n')
    for x in prompts.values():
      fh.write(json.dumps(x) + '\n')
  print('jobs read', len(done) - len(skipped), 'skipped (other region)', len(skipped), 'prompts', len(prompts))


if __name__ == '__main__':
  main()
