"""Write extend.json: every Vero-600k row of both categories not in selection.jsonl, as 3-sample 16k jobs (manifest v6).

User 2026-10-26: "actually it should be we choose a larger subset first, run distillation, and filter so that the resulting is
60k" -> 60k distinct prompts per domain after filtering, 20% margin, proportional per source after the filter; with those
yields that needs ~93k of each domain's 100k rows -> "Yes, all rows" (distill the remaining rows; the 40k already distilled
are reused unchanged) and weak sources "Same as now" (3 samples at 16,384 tokens). Extending random.Random(f'{config}:0')
.sample with a larger k does not keep the original picks for 9 spatial configs (CPython switches sampling algorithm), and
taking every row makes the draw moot. Jobs: <=64 rows of one shard each, file order; phase 'extend'.
"""
import collections
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
INDEX = HERE.parent / 'tmp' / 'vero600k-index.jsonl'
JOB_PROMPTS = 64


def main():
  rows = [json.loads(x) for x in INDEX.read_text().splitlines()]
  chosen = {json.loads(x)['id'] for x in (HERE / 'selection.jsonl').read_text().splitlines()}
  by_file = collections.defaultdict(list)
  for r in rows:
    if r['id'] not in chosen:
      by_file[r['file']].append(r)
  jobs = []
  for f, rs in sorted(by_file.items()):
    rs.sort(key=lambda r: r['row'])
    config = f.split('/')[0]
    for i in range(0, len(rs), JOB_PROMPTS):
      part = rs[i:i + JOB_PROMPTS]
      jobs.append(dict(job_id=f'extend-{f.replace("/", "_").removesuffix(".parquet")}-r{part[0]["row"]:05d}', file=f, rows=[r['row'] for r in part],
                       ids=[r['id'] for r in part], category=config.split('-')[0], config=config, keep_prompt=False, phase='extend'))
  ids = [i for j in jobs for i in j['ids']]
  assert len(ids) == len(set(ids)) == len(rows) - len(chosen) and not set(ids) & chosen
  assert len({j['job_id'] for j in jobs}) == len(jobs)
  rule = ('every row of chart_ocr-* and spatial_action-* (Vero-600k @ a7ee5f0) not in selection.jsonl; <=64 rows of one shard per job; '
          'n and max_new_tokens from the manifest decoding (3 x 16,384); phase extend')
  body = json.dumps(dict(rule=rule, jobs=jobs), indent=0).encode()
  (HERE / 'extend.json').write_bytes(body)
  print(hashlib.sha256(body).hexdigest(), len(jobs), 'jobs', len(ids), 'prompts', dict(collections.Counter(j['category'] for j in jobs for _ in j['ids'])))


if __name__ == '__main__':
  main()
