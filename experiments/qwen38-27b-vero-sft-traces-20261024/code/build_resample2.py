"""Write resample2.json (manifest v9): 8 more samples from game_QA and visual_jigsaw_2d.

User 2026-11-01: "For spatial and action category, try to sample more fromGameQA and visual jigsaw 2d." Spatial stands at 53,308 prompts
after the recommended filter, under the 60k target, and Vero-600k has no spatial rows left, so more samples can only go to existing rows
(every surviving prompt is already kept at export, so export weighting would change nothing).
Targets: rows of those two sources with no trace surviving the filter policy (survivors.py): unsolved, or solved with every clean trace
flagged. n=8 at 16,384 tokens, visual_jigsaw_2d at 32,768, as resample.json; <=64 / <=25 rows of one shard per job; phases resample2 /
resample2_32k. Prompts the lucky-guess rule alone rejects are not targeted (none in these two sources).
usage: python build_resample2.py STATUS.json   (id -> status from every label file, tmp/resample2-status-20261101.json)
"""
import collections, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = 8
CONFIGS = {'spatial_action-game_QA': 16384, 'spatial_action-visual_jigsaw_2d': 32768}
ROWS, PHASE = {16384: 64, 32768: 25}, {16384: 'resample2', 32768: 'resample2_32k'}
TARGET = ('unsolved', 'solved_no_clean', 'all_flagged')


def main():
  src = Path(sys.argv[1])
  status = json.loads(src.read_text())
  where = {}
  for name in ('topup.json', 'extend.json', 'resample.json'):
    for j in json.loads((HERE / name).read_text())['jobs']:
      where.update({i: (j['file'], r) for i, r in zip(j['ids'], j['rows'])})
  for r in map(json.loads, (HERE / 'selection.jsonl').read_text().splitlines()):
    where[r['id']] = (r['file'], r['row'])
  by_file = collections.defaultdict(list)
  for pid, st in status.items():
    if st in TARGET:
      by_file[where[pid][0]].append((where[pid][1], pid))
  jobs = []
  for f, rs in sorted(by_file.items()):
    rs.sort()
    config = f.split('/')[0]
    budget = CONFIGS[config]
    for i in range(0, len(rs), ROWS[budget]):
      part = rs[i:i + ROWS[budget]]
      jobs.append(dict(job_id=f'{PHASE[budget]}-{f.replace("/", "_").removesuffix(".parquet")}-r{part[0][0]:05d}', file=f, rows=[r for r, _ in part],
                       ids=[i_ for _, i_ in part], category='spatial_action', config=config, keep_prompt=False, n=N, max_new_tokens=budget,
                       phase=PHASE[budget]))
  assert len({j['job_id'] for j in jobs}) == len(jobs)
  rule = ('user 2026-11-01 "try to sample more from GameQA and visual jigsaw 2d": every row of those two sources with no trace surviving the '
          'recommended filter (unsolved, or solved with all clean traces flagged) x 8 samples @16384 (visual_jigsaw_2d @32768); labels over all '
          f'4,383 generation jobs of both regions; status {src.name} sha256 {hashlib.sha256(src.read_bytes()).hexdigest()[:16]}')
  (HERE / 'resample2.json').write_text(json.dumps(dict(rule=rule, jobs=jobs), indent=0))
  c = collections.Counter(j['config'] for j in jobs for _ in j['ids'])
  print(len(jobs), 'jobs', sum(c.values()), 'prompts', dict(c), collections.Counter(j['phase'] for j in jobs))


if __name__ == '__main__':
  main()
