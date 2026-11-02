"""Setup checks that fail loudly at supervision time instead of hours later.

missing()          files a workload root must hold before the controller may supervise or
                   relay it (2026-09-22: stopturn4096 was registered without
                   publish_checkpoint.py; the regional bridge failed four times before anyone saw)
code_fingerprint() hash of this directory's Python sources, so a running controller can notice
                   it is older than the code on disk and restart itself (2026-09-22: the central
                   supervisor ran 22-hour-old code against a freshly edited config)
"""
import hashlib
from pathlib import Path

REQUIRED = {
    'gemma_grpo': ['plan.json', 'controller.py', 'publish_checkpoint.py', 'recipe-files.json'],
    'gemma_sft_evaluation': ['controller.py', 'worker.py', 'remote_agent.py'],
    'qwen3vl': ['controller.py'],
    'deepscaler': ['monitor.py'],
}


def required_for(kind):
  if kind.startswith('gemma_grpo'):
    return REQUIRED['gemma_grpo']
  return REQUIRED.get(kind, [])


def missing(kind, root):
  """Names of required files absent from `root` (empty list = preflight passed)."""
  root = Path(root)
  if not root.is_dir():
    return ['<root directory>']
  return [f for f in required_for(kind) if not (root / f).is_file()]


def child_preflight_gaps(root):
  """Files a child controller reported missing in its controller-identity.json that are STILL
  missing. Once they exist the child may be started again; until then restarting it only loops."""
  root = Path(root)
  try:
    import json
    ident = json.loads((root / 'controller-identity.json').read_text())
  except (FileNotFoundError, ValueError):
    return []
  return [f for f in ident.get('preflight_missing') or [] if not (root / f).exists()]


def check_config(config):
  """{kind: [missing files]} for every workload that fails preflight."""
  out = {}
  for kind, spec in config.get('workloads', {}).items():
    gaps = missing(kind, spec['root'])
    if gaps:
      out[kind] = gaps
  return out


def code_fingerprint(root):
  """sha256 over the sorted non-test .py files in `root` (names and contents)."""
  h = hashlib.sha256()
  for p in sorted(Path(root).glob('*.py')):
    if p.name.startswith('test_'):
      continue
    h.update(p.name.encode()); h.update(b'\0'); h.update(p.read_bytes()); h.update(b'\0')
  return h.hexdigest()

# self-restart live check 2026-09-22
