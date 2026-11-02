"""Apply the staged 2026-10-13 continuation (to 384 updates). Creates PAUSE first; after the supervisor restart sets the Jobman
lifecycle COMPLETED -> ACTIVE and waits for phase 'paused'. Lifting PAUSE (the launch) is a separate step.
Then restart the supervisor unit (supervisor.py changed) and confirm its status reports the new code sha.

1. Back up the live files to analysis/pre-merge-20261013/.
2. Copy the 13 staged files into the experiment dir (source/ files, config, launcher, manifest, manifest sha, preflight).
3. Run test_preflight.py in the experiment dir.
4. Copy the 13 files to all 8 workers and verify every file's sha256 against the controller copy.
Writes analysis/merge-20261013/applied.json. Never touches PAUSE, the supervisor unit or any launch.
"""
import hashlib, json, shutil, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, '/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from control import *  # noqa: E402,F403

D = ROOT / 'analysis/cont384-20261013'
S = D / 'staged'
B = ROOT / 'analysis/pre-cont384-20261013'
FILES = ['config-train.yaml', 'supervisor.py', 'launch_train.py', 'protocol-train.json', 'protocol-train.sha256',
         'test_preflight.py']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
note = lambda **kw: print(json.dumps(dict(at=time.strftime('%H:%M:%S', time.gmtime()), **kw)), flush=True)

if not (ROOT / 'PAUSE').exists():
  (ROOT / 'PAUSE').write_text('applying the 2026-10-13 continuation to 384 updates (analysis/cont384-20261013); lift after checks\n')
note(event='pause-created')
want = {f: sha(S / f) for f in FILES}
assert want['protocol-train.sha256'] and (S / 'protocol-train.sha256').read_text().strip() == want['protocol-train.json']
# 1. backup (once)
if not B.exists():
  for f in FILES:
    if (ROOT / f).exists():
      (B / f).parent.mkdir(parents=True, exist_ok=True)
      shutil.copy2(ROOT / f, B / f)
note(event='backup', dir=str(B), files=sorted(str(p.relative_to(B)) for p in B.rglob('*') if p.is_file()))
# 2. copy staged -> live
for f in FILES:
  (ROOT / f).parent.mkdir(parents=True, exist_ok=True)
  shutil.copy2(S / f, ROOT / f)
assert all(sha(ROOT / f) == want[f] for f in FILES)
note(event='applied', manifest=want['protocol-train.json'][:12])
# 3. preflight in the experiment dir
r = subprocess.run(['/home/rebecca/.venvs/jobman-v4/bin/python', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                    'test_preflight.py'], cwd=ROOT, capture_output=True, text=True, timeout=600)
note(event='preflight', rc=r.returncode, tail=r.stdout.strip().splitlines()[-1:])
assert r.returncode == 0, r.stdout[-2000:]
# 4. restage to workers + per-file verification
cloud()
for i in range(8):
  for f in FILES:
    ssh(i, f'mkdir -p {(ROOT / f).parent}', 30)
    scp_to(i, ROOT / f, ROOT / f).check_returncode()
paths = ' '.join(str(ROOT / f) for f in FILES)
bad = []
for i, res in enumerate(parallel(f'sha256sum {paths}', 60)):
  got = {Path(l.split()[1]).relative_to(ROOT).as_posix(): l.split()[0] for l in res.stdout.strip().splitlines()}
  for f in FILES:
    if got.get(f) != want[f]:
      bad.append((i, f, got.get(f)))
note(event='restaged', workers=8, files=len(FILES), mismatches=bad)
assert not bad
(D / 'applied.json').write_text(json.dumps(dict(at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), files=want,
                                                 workers_verified=8, backup=str(B)), indent=1) + '\n')
UNIT = 'geo3k-8b-v3-v5p64-20261011-supervisor.service'
subprocess.run(['systemctl', '--user', 'restart', UNIT], check=True)
sys.path.insert(0, '/home/rebecca/controller')
import controller_guard  # noqa: E402
expect = controller_guard.code_fingerprint([ROOT / 'supervisor.py', ROOT / 'control.py', ROOT / 'launch_train.py',
    Path('/home/rebecca/controller/central-recovery-20260920/instance_retry.py'),
    Path('/home/rebecca/controller/central-recovery-20260920/recovery_failures.py'), Path(controller_guard.__file__)])
for _ in range(60):
  time.sleep(5)
  try:
    st = json.loads((ROOT / 'supervisor-status.json').read_text())
  except Exception:
    continue
  code = (st.get('controller') or {}).get('code_sha', '')
  if code == expect:
    break
note(event='supervisor-restarted', unit_active=subprocess.run(['systemctl', '--user', 'is-active', UNIT], capture_output=True, text=True).stdout.strip(),
     code_sha=code, expected=expect[:12], phase=st.get('phase'), controller_error=st.get('controller_error'))
assert code == expect, (code, expect)
from jobman.database import Database  # noqa: E402
db = Database()
before = db.experiment_states().get('qwen3vl-8b-geo3k-v3-v5p64-20261011')
if before and before['lifecycle'] == 'COMPLETED':
  db.set_experiment_lifecycle('qwen3vl-8b-geo3k-v3-v5p64-20261011', 'ACTIVE',
                              note='user 2026-10-13: continue v3 from checkpoint 192 to 384 updates (8 passes)')
after = db.experiment_states().get('qwen3vl-8b-geo3k-v3-v5p64-20261011')
note(event='lifecycle', before=before and before['lifecycle'], after=after and after['lifecycle'])
for _ in range(30):
  time.sleep(10)
  st = json.loads((ROOT / 'supervisor-status.json').read_text())
  if st.get('phase') == 'paused':
    break
note(event='supervisor-phase', phase=st.get('phase'), controller_error=st.get('controller_error'))
assert st.get('phase') == 'paused', st.get('phase')
note(event='done')
