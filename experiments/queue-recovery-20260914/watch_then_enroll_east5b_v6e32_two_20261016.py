"""User 2026-10-16: "request two more v6e-32 that starts the request once i delete" (some suspended v6e TPUs in us-east5).

Waits until at least one of the v6e queued resources that were SUSPENDED in us-east5-b at 2026-10-16 ~20:10 UTC is gone
(confirmed NOT_FOUND), or until the manual trigger file exists, then enrolls the queue us-east5-b-v6e32-two-20261016 (2 slots,
spot v6e-32, rebecca_east5) in the ongoing-recovery targets and restarts jobman-all-ongoing-recovery.service, which creates
the two queued resources. Same steps as the 2026-10-12 v6e-64 enrollment (REPLACEMENT_RECOVERY.md). Runs once; exits when done.
"""
import json, pathlib, shutil, subprocess, sys, time

ROOT = pathlib.Path('/home/rebecca/queue-recovery-20260914')
QUEUE = 'us-east5-b-v6e32-two-20261016'
ZONE = 'us-east5-b'
STATUS = ROOT / 'watch-east5b-v6e32-two-20261016.status.json'
TRIGGER = ROOT / 'enroll-east5b-v6e32-two-20261016.now'   # touch to enroll without waiting
BASELINE = ['taiming-tpuhost5-1', 'taiming-tpuhost5-2', 'hk4638-q9b-gemma30k-cit-v6e32-e5-spot_1', 'taiming-tpu8b-2',
            'taiming-tpu8b-5', 'taiming-tpu8b-7', 'taiming-tpu8b-10', 'taiming-tpu8b-11', 'taiming-tpu8b-12']
PY = '/home/rebecca/.venvs/jobman-v4/bin/python'
POLL = 120


def status(phase, **kw):
    s = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    s.update(phase=phase, at=time.time(), queue=QUEUE, **kw)
    t = STATUS.with_suffix('.tmp'); t.write_text(json.dumps(s, indent=1)); t.replace(STATUS)
    print(json.dumps(dict(phase=phase, **kw))[:1000], flush=True)


def listed():
    p = subprocess.run(['gcloud', 'compute', 'tpus', 'queued-resources', 'list', '--project=vision-mix', '--zone=' + ZONE,
                        '--format=value(name.basename(),state.state)'], capture_output=True, text=True, timeout=90)
    if p.returncode:
        raise RuntimeError(p.stderr[-500:])
    return dict(line.split('\t', 1) for line in p.stdout.splitlines() if '\t' in line)


def gone(name):
    p = subprocess.run(['gcloud', 'compute', 'tpus', 'queued-resources', 'describe', name, '--project=vision-mix', '--zone=' + ZONE,
                        '--format=value(state.state)'], capture_output=True, text=True, timeout=60)
    return p.returncode != 0 and 'NOT_FOUND' in p.stderr


def recovery_status():
    try:
        return json.loads((ROOT / 'recover-all-ongoing-status.json').read_text())
    except Exception:
        return {}


def enroll(reason):
    status('ENROLLING', trigger=reason)
    targets = ROOT / 'all-ongoing-recovery-targets.json'
    before = len(json.loads(targets.read_text())['targets'])
    backup = ROOT / 'all-ongoing-recovery-targets.json.before-east5b-v6e32-two-20261016'
    if not backup.exists():
        shutil.copy2(targets, backup)
    out = subprocess.run([PY, str(ROOT / 'enroll_east5b_v6e32_two_20261016.py')], capture_output=True, text=True, timeout=120)
    if out.returncode:
        raise RuntimeError('enroll failed: ' + (out.stderr or out.stdout)[-800:])
    after = len(json.loads(targets.read_text())['targets'])
    old_sha = (recovery_status().get('controller') or {}).get('code_sha')
    restarted = time.time()
    subprocess.run(['systemctl', '--user', 'restart', 'jobman-all-ongoing-recovery.service'], check=True, timeout=120)
    for _ in range(30):
        time.sleep(20)
        s = recovery_status()
        if s.get('target') == after and float(s.get('checked_at', 0)) > restarted:
            break
    s = recovery_status()
    ok = s.get('target') == after and float(s.get('checked_at', 0)) > restarted
    status('ENROLLED' if ok else 'ENROLLED_UNVERIFIED', enroll_output=out.stdout.strip()[-300:], targets_before=before, targets_after=after,
           recovery_target=s.get('target'), recovery_code_sha=(s.get('controller') or {}).get('code_sha'), previous_code_sha=old_sha,
           backup=str(backup))
    return ok


def main():
    s = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    if s.get('phase') in ('ENROLLED', 'ENROLLED_UNVERIFIED'):
        print('already enrolled; nothing to do', flush=True); return 0
    status('WAITING_FOR_DELETION', baseline=BASELINE, trigger_file=str(TRIGGER), poll_seconds=POLL)
    while True:
        try:
            reason = None
            if TRIGGER.exists():
                reason = 'manual trigger file'
            else:
                present = listed()
                missing = [n for n in BASELINE if n not in present]
                confirmed = [n for n in missing if gone(n)]
                if confirmed:
                    reason = 'deleted: ' + ', '.join(confirmed)
                else:
                    status('WAITING_FOR_DELETION', baseline_present=sum(n in present for n in BASELINE), checked_at=time.time())
            if reason:
                enroll(reason)
                return 0
        except Exception as exc:
            status('WATCH_ERROR', error=str(exc)[:800])
        time.sleep(POLL)


if __name__ == '__main__':
    sys.exit(main())
