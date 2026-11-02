"""Select the SFT prompt set (user 2026-10-24: "10k per category. 3 samples each. need to do SFT on all", then "actually no, we want
60k per domain" = 60k traces per domain = 20k prompts x 3 samples).

Vero-600k (zlab-princeton/Vero-600k@REV) categories "Chart and OCR" (chart_ocr-*) and "Spatial reasoning and action"
(spatial_action-*): 100,000 train rows each. Per category exactly 20,000 rows: each source contributes its proportional
share (largest-remainder rounding of 20% of its rows), drawn uniformly at random with seed f'{config}:0'.
Only the id / extra_info / data_source columns are read (column-chunk range requests; no image bytes).
Writes selection.jsonl (one row per prompt, file order) and selection-summary.json.
"""
import collections
import concurrent.futures
import hashlib
import json
from pathlib import Path
import random

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

HERE = Path(__file__).resolve().parent
REPO, REV = 'zlab-princeton/Vero-600k', 'a7ee5f0ecd80d91ef5fefebf7694ecc0d2c6c34a'
CATEGORIES = {'chart_ocr': 20_000, 'spatial_action': 20_000}
INDEX = HERE.parent / 'tmp' / 'vero600k-index.jsonl'  # cached metadata of every row of both categories
fs = HfFileSystem()


def shard_rows(path):
  with fs.open(path, 'rb', block_size=64 * 1024, cache_type='bytes') as f:
    t = pq.ParquetFile(f, pre_buffer=False).read(columns=['id', 'data_source', 'extra_info'])
  rel = path.split(f'@{REV}/', 1)[1]
  return [dict(file=rel, row=i, id=r['id'], data_source=r['data_source'], reward_type=(r['extra_info'] or {}).get('reward_type'))
          for i, r in enumerate(t.to_pylist())]


def main():
  files = sorted(p for cat in CATEGORIES for p in fs.glob(f'datasets/{REPO}@{REV}/{cat}-*/train-*.parquet'))
  if INDEX.exists():
    rows = [json.loads(x) for x in INDEX.read_text().splitlines()]
  else:
    with concurrent.futures.ThreadPoolExecutor(16) as ex:
      rows = [r for part in ex.map(shard_rows, files) for r in part]
    INDEX.write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows))
  by_config = collections.defaultdict(list)
  for r in rows:
    r['config'] = r['file'].split('/')[0]
    by_config[r['config']].append(r)
  selected = []
  for cat, want in CATEGORIES.items():
    configs = sorted(c for c in by_config if c.startswith(cat + '-'))
    total = sum(len(by_config[c]) for c in configs)
    quota = {c: want * len(by_config[c]) / total for c in configs}
    take = {c: int(q) for c, q in quota.items()}
    for c in sorted(configs, key=lambda c: quota[c] - take[c], reverse=True)[:want - sum(take.values())]:
      take[c] += 1
    for c in configs:
      pick = random.Random(f'{c}:0').sample(range(len(by_config[c])), take[c])
      selected += [dict(by_config[c][i], category=cat) for i in sorted(pick)]
  selected.sort(key=lambda r: (r['file'], r['row']))
  body = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in selected)
  (HERE / 'selection.jsonl').write_text(body)
  summ = dict(repo=REPO, revision=REV, files_read=len(files), rows_read=len(rows), selected=len(selected),
              sha256=hashlib.sha256(body.encode()).hexdigest(),
              by_category=collections.Counter(r['category'] for r in selected),
              by_config=collections.Counter(r['config'] for r in selected),
              by_reward_type={cat: collections.Counter(r['reward_type'] for r in selected if r['category'] == cat) for cat in CATEGORIES},
              shards_with_rows=len({r['file'] for r in selected}))
  (HERE / 'selection-summary.json').write_text(json.dumps(summ, indent=1, default=dict))
  print(json.dumps(summ, indent=1, default=dict))


if __name__ == '__main__':
  main()
