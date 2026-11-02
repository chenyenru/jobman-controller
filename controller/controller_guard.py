"""Two guards every long-running controller should carry.

preflight()  the files this controller needs must exist before it does anything; a missing one
             exits with status 78 (EX_CONFIG), which the unit must not restart
             (RestartPreventExitStatus=78), and is recorded in controller-identity.json
tick()       the controller fingerprints its own sources at start and re-checks every loop;
             when the code on disk changes it exits with status 75 so the unit
             (Restart=on-failure or always) brings it back on the current code

Both were missing on 2026-09-22 when stopturn4096 was registered without publish_checkpoint.py
and the central supervisor kept running 22-hour-old code; see AGENTS.md (Observability).
"""
import hashlib, json, os, sys, time
from pathlib import Path

EXIT_CODE_CHANGED = 75
EXIT_PREFLIGHT = 78


def code_fingerprint(paths):
  """sha256 over the sorted non-test .py files under each directory (or the file itself)."""
  h = hashlib.sha256()
  files = []
  for p in paths:
    p = Path(p)
    files += sorted(p.glob('*.py')) if p.is_dir() else [p]
  for f in sorted(set(files)):
    if f.name.startswith('test_') or not f.is_file():
      continue
    h.update(str(f).encode()); h.update(b'\0'); h.update(f.read_bytes()); h.update(b'\0')
  return h.hexdigest()


def missing(root, required):
  root = Path(root)
  return [str(r) for r in required if not (root / r).exists()]


class Guard:
  def __init__(self, root, unit, required=(), watch=(), identity='controller-identity.json'):
    self.root = Path(root); self.unit = unit; self.required = list(required)
    self.watch = [Path(w) for w in watch] or [self.root]
    self.watch.append(Path(__file__))
    self.identity = self.root / identity
    self.started = time.time(); self.sha = code_fingerprint(self.watch)

  def _write(self, **extra):
    v = dict(unit=self.unit, pid=os.getpid(), code_sha=self.sha, started_at=self.started,
             watch=[str(w) for w in self.watch], required=self.required, **extra)
    t = self.identity.with_suffix('.tmp'); t.write_text(json.dumps(v, indent=2) + '\n'); t.replace(self.identity)

  def preflight(self):
    gaps = missing(self.root, self.required)
    if gaps:
      self._write(preflight_missing=gaps, exited_at=time.time())
      print(f'PREFLIGHT FAILED: {self.root} is missing {", ".join(gaps)}; fix the directory, then start {self.unit}', flush=True)
      sys.exit(EXIT_PREFLIGHT)
    self._write()

  def tick(self):
    now = code_fingerprint(self.watch)
    if now != self.sha:
      self._write(restart=dict(at=time.time(), reason='controller code changed on disk', new_code_sha=now))
      print('controller code changed on disk; exiting so systemd restarts it on the current code', flush=True)
      sys.exit(EXIT_CODE_CHANGED)
