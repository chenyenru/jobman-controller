"""Rebuild this run's pinned MaxText source tree on a TPU host (replaces source.tar.gz; user 2026-11-02: "can't this just be done
via github"). Downloads the public upstream archive of the commit in maxtext-source-manifest.json, keeps only the manifest's files,
adds the run's own files from maxtext-overlay/, and checks every file's sha256 against the manifest before writing anything, so the
tree is byte-for-byte the one source.tar.gz held. Standard library only (runs under the host's system python3).
usage: python3 maxtext_source.py ADAPTER_DIR DEST_DIR
"""
import hashlib
import io
import json
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

TRIES = 5


def fetch(url):
  for attempt in range(TRIES):
    try:
      with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()
    except OSError as e:
      if attempt == TRIES - 1:
        raise SystemExit(f'maxtext source: download failed after {TRIES} tries: {e}')
      time.sleep(15 * (attempt + 1))


def collect(manifest, archive, overlay):
  files = manifest['files']
  got = {}
  with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as t:
    for member in t:
      rel = member.name.split('/', 1)[1] if '/' in member.name else ''
      if member.isfile() and files.get(rel, {}).get('source') == 'archive':
        got[rel] = t.extractfile(member).read()
  for rel, spec in files.items():
    if spec['source'] == 'overlay':
      got[rel] = (overlay / rel).read_bytes()
  bad = sorted(rel for rel, spec in files.items() if rel not in got or hashlib.sha256(got[rel]).hexdigest() != spec['sha256'])
  if bad:
    raise SystemExit(f'maxtext source: {len(bad)} files differ from the manifest, nothing written: {bad[:5]}')
  return got


def write(files, got, dest):
  umask = os.umask(0)
  os.umask(umask)
  for rel, body in got.items():
    path = dest / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_bytes(body)
    os.chmod(tmp, files[rel]['mode'] & ~umask)  # what tar -x gave under the same umask
    os.replace(tmp, path)


def main(adapter, dest):
  adapter, dest = Path(adapter), Path(dest)
  manifest = json.loads((adapter / 'maxtext-source-manifest.json').read_text())
  got = collect(manifest, fetch(manifest['archive']), adapter / 'maxtext-overlay')
  write(manifest['files'], got, dest)
  print(json.dumps(dict(maxtext_commit=manifest['commit'], files=len(got))))


if __name__ == '__main__':
  main(*sys.argv[1:3])
