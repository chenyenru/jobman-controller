"""Write resample.json (manifest v7): 8 more samples for every still-unsolved spatial_action prompt.

User 2026-10-29 "do 1 and 2": (1) un-hold the jigsaw_2d 32k top-up (phase topup32k); (2) extra samples on spatial prompts with no
correct sample after all phases so far, to reach 60k distinct solved spatial prompts (Vero-600k has no spatial rows left).
Same recipe as the 2026-10-25 top-up (user "i want those sources well represented"): unsolved = no sample correct by Vero or, for
web_action, by the tolerant parser; n=8 at 16,384 tokens, except visual_jigsaw_2d at 32,768 (its approved top-up budget; at 16k most
of its samples truncate). Prompts already in a top-up job (topup / pilot32k / topup32k) are skipped: they had or will get their 8
extra samples. Prompts whose job files stayed in another region (scan_spatial.py 'unknown') are not re-sampled.
Jobs: <=64 rows (16k) or <=25 rows (32k, as topup32k) of one shard, file order; phases resample / resample32k.
usage: python build_resample.py STATUS.json
"""
import collections, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = 8
BUDGET = {'spatial_action-visual_jigsaw_2d': 32768}
DEFAULT_BUDGET, ROWS = 16384, {16384: 64, 32768: 25}


def main():
  src = Path(sys.argv[1])
  status = json.loads(src.read_text())
  topped = {i for j in json.loads((HERE / 'topup.json').read_text())['jobs'] for i in j['ids']}
  by_file = collections.defaultdict(list)
  for pid, x in status['prompts'].items():
    if not x['solved'] and pid not in topped:
      by_file[x['file']].append(dict(x, id=pid))
  jobs = []
  for f, rs in sorted(by_file.items()):
    rs.sort(key=lambda r: r['row'])
    config = f.split('/')[0]
    budget = BUDGET.get(config, DEFAULT_BUDGET)
    phase = 'resample32k' if budget == 32768 else 'resample'
    for i in range(0, len(rs), ROWS[budget]):
      part = rs[i:i + ROWS[budget]]
      jobs.append(dict(job_id=f'{phase}-{f.replace("/", "_").removesuffix(".parquet")}-r{part[0]["row"]:05d}', file=f, rows=[r['row'] for r in part],
                       ids=[r['id'] for r in part], category='spatial_action', config=config, keep_prompt=False, n=N, max_new_tokens=budget,
                       phase=phase))
  assert len({j['job_id'] for j in jobs}) == len(jobs)
  rule = ('user 2026-10-29 "do 1 and 2" (60k distinct solved spatial prompts; no spatial rows left): every spatial_action prompt with no '
          'sample correct by Vero or, for web_action, the tolerant parser over all collected phases, and not in a top-up job, x 8 samples '
          '@16384 (visual_jigsaw_2d @32768, phase resample32k); prompts whose job files stayed in europe-west4 are not re-sampled; '
          f'status {src.name} sha256 {hashlib.sha256(src.read_bytes()).hexdigest()[:16]}')
  (HERE / 'resample.json').write_text(json.dumps(dict(rule=rule, jobs=jobs), indent=0))
  c = collections.Counter(j['config'] for j in jobs for _ in j['ids'])
  print(len(jobs), 'jobs', sum(c.values()), 'prompts', dict(c))


if __name__ == '__main__':
  main()
