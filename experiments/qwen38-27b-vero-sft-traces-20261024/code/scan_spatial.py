"""Per-prompt solved status of every spatial_action prompt over all collected jobs (manifest v7 input).
usage: python scan_spatial.py OUT.json
Solved = any sample Vero-correct or, for web_action, correct by the tolerant parser (same rule as unsolved.py). Job files are read
locally, or streamed from gs://rebecca_east5 (same region as the controller); files kept in another region's bucket are never
read here (AGENTS.md: no cross-region copies), so their prompts are 'unknown' unless another phase solved them."""
import collections, gzip, json, subprocess, sys
from pathlib import Path
from web_action_lenient import match

RUN = Path(__file__).resolve().parent.parent


def records(d):
  f = d.get('file')
  if f and Path(f).exists():
    raw = Path(f).read_bytes()
  elif (d.get('uri') or '').startswith('gs://rebecca_east5/'):
    raw = subprocess.run(['gcloud', 'storage', 'cat', d['uri']], capture_output=True, check=True).stdout
  else:
    return None
  return [json.loads(x) for x in gzip.decompress(raw).splitlines()]


def main():
  out = sys.argv[1]
  st = json.loads((RUN / 'supervisor-state.json').read_text())
  jobs = {}
  for p in ('topup.json', 'extend.json'):
    jobs.update({j['job_id']: j for j in json.loads((RUN / 'code' / p).read_text())['jobs']})
  prompts, unknown_jobs = {}, []
  for d in st['done_jobs'].values():
    if 'spatial_action' not in d['job_id'] or d.get('kind') == 'judge':
      continue
    recs = records(d)
    if recs is None:
      unknown_jobs.append(d['job_id'])
      continue
    for r in recs:
      ok = any(s['accuracy'] == 1.0 or (r['reward_type'] == 'web_action' and s['format_ok'] and match(s['boxed'], r['ground_truth']))
               for s in r.get('samples') or [])
      x = prompts.setdefault(r['id'], dict(file=r['file'], row=r['row'], config=r['file'].split('/')[0], solved=False, samples=0, truncated=0))
      x['solved'] |= ok
      x['samples'] += len(r.get('samples') or [])
      x['truncated'] += sum(s['finish_reason'] == 'length' for s in r.get('samples') or [])
  # Prompts of regionally kept jobs never enter `prompts` (extend rows are disjoint from the selection; a selection prompt seen only
  # through a top-up record is excluded from re-sampling anyway), so candidates drawn from `prompts` already leave them out.
  # Counted here for the record: extend jobs list their ids; a main (selection) job covers the shard's selection rows not seen elsewhere.
  sel = [json.loads(x) for x in (RUN / 'code' / 'selection.jsonl').read_text().splitlines()]
  unknown = set()
  for jid in unknown_jobs:
    if jid in jobs:
      unknown.update(i for i in jobs[jid]['ids'] if i not in prompts)
    else:
      shard = jid.rsplit('-r', 1)[0]
      unknown.update(r['id'] for r in sel if r['file'].replace('/', '_').removesuffix('.parquet') == shard and r['id'] not in prompts)
  json.dump(dict(prompts=prompts, unknown=sorted(unknown), unknown_jobs=unknown_jobs), open(out, 'w'))
  c = collections.Counter((x['config'], x['solved']) for x in prompts.values())
  print({k: (c[(k, True)], c[(k, False)]) for k in sorted({x['config'] for x in prompts.values()})})
  print('unknown jobs', len(unknown_jobs), 'unknown unsolved-or-unseen prompts', len(unknown))


if __name__ == '__main__':
  main()
