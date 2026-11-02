"""Unsolved prompts (no sample correct by Vero or, for web_action, by the tolerant parser) per source, from job files.
usage: python unsolved.py OUT.json FILE_OR_GS_URI...   (gs:// objects are streamed with gcloud storage cat; prints ids + counts only)"""
import gzip, json, subprocess, sys
from web_action_lenient import match

CONFIGS = ('spatial_action-magma_aitw', 'spatial_action-magma_mind2web', 'spatial_action-visual_jigsaw_2d')


def records(src):
  raw = subprocess.run(['gcloud', 'storage', 'cat', src], capture_output=True, check=True).stdout if src.startswith('gs://') else open(src, 'rb').read()
  for line in gzip.decompress(raw).splitlines():
    yield json.loads(line)


def main():
  out, srcs = sys.argv[1], sys.argv[2:]
  res = {c: dict(prompts=0, unsolved=[]) for c in CONFIGS}
  for src in srcs:
    for r in records(src):
      cfg = r['file'].split('/')[0]
      if cfg not in res:
        continue
      ok = any(s['accuracy'] == 1.0 or (r['reward_type'] == 'web_action' and s['format_ok'] and match(s['boxed'], r['ground_truth']))
               for s in r.get('samples') or [])
      res[cfg]['prompts'] += 1
      if not ok:
        res[cfg]['unsolved'].append(dict(id=r['id'], file=r['file'], row=r['row']))
  json.dump(res, open(out, 'w'))
  print({c: (v['prompts'], len(v['unsolved'])) for c, v in res.items()})


if __name__ == '__main__':
  main()
