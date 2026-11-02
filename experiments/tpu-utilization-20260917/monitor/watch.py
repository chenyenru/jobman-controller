"""Local read-only observations plus bounded follow-ups to the existing Codex task."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

ROOT = Path(__file__).resolve().parent
THREAD = '01a0add8-b6be-7263-90c5-85d9cff8d5da'
MANAGEMENT_INTERVAL = 900
MIN_DISPATCH_INTERVAL = 300
EXPERIMENTS = {
    'gemma4-26b-a4b-gsm8k-grpo-base-start-20260912-r1',
    'gemma4-base-grpo-v6e8-memory-diagnostic-20260915',
    'gemma4-base-grpo-v6e32-auto-smoke-20260916',
    'gemma4-base-grpo-v6e32-staged-east5-20260917',
    'gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916',
    'qwen3-4b-base-deepscaler-sync-grpo-20260917',
}
PRIMARY = {
    'gemma4-26b-a4b-gsm8k-grpo-base-start-20260912-r1',
    'gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916',
    'qwen3-4b-base-deepscaler-sync-grpo-20260917',
}

def atomic(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.chmod(0o600)
    tmp.replace(path)

def read(path):
    return json.loads(path.read_text()) if path.exists() else {}

DEEPSCALER_ROOT = Path('/home/rebecca/ngu-section5-20260916/sync-grpo')

def tracked_progress(experiment_id, run_id):
    if experiment_id != 'qwen3-4b-base-deepscaler-sync-grpo-20260917' or not run_id:
        return None
    try:
        controller_path = DEEPSCALER_ROOT / 'controller-status.json'
        replacement = read(DEEPSCALER_ROOT / 'replacement-attempt.json')
        if replacement.get('run_id') == run_id:
            snapshot = read(DEEPSCALER_ROOT / 'replacement-monitor/snapshot.json')
            worker = snapshot.get('worker-status.json',{})
            controller_path = DEEPSCALER_ROOT / 'replacement-monitor/status.json'
            controller = read(controller_path)
            if controller.get('replacement_run_id') != run_id:
                return {'error':'Replacement observer identity mismatch'}
        else:
            worker = read(DEEPSCALER_ROOT / 'worker-status.json')
            controller = read(controller_path)
        if worker.get('run_id') != run_id or worker.get('worker') != 0:
            return {'error': 'Tracked worker identity differs from board run'}
        phase_record = snapshot.get('progress.json',{}) if replacement.get('run_id') == run_id else controller.get('progress') or {}
        step = controller.get('optimizer_step')
        observed = controller.get('optimizer_step_observed_at')
        if type(step) is not int or not 0 <= step <= 1000 or type(observed) not in (int, float):
            return {'error': 'Controller has no measured optimizer step timestamp'}
        return {'source': str(controller_path),
                'run_id': run_id, 'optimizer_step': step, 'optimizer_step_observed_at': observed,
                'phase': controller.get('phase'), 'phase_observed_at': phase_record.get('at'),
                'worker_heartbeat_at': worker.get('heartbeat_at'),
                'note': 'Recorded progress; heartbeat/read time does not renew its timestamp'}
    except (OSError, ValueError, TypeError) as error:
        return {'error': 'Tracked progress unavailable: ' + type(error).__name__}

def summarize(snapshot, now):
    experiments = []
    for e in snapshot.get('experiments', []):
        if e['experiment_id'] not in EXPERIMENTS:
            continue
        p = e.get('progress') or {}
        a = e.get('activity') or {}
        experiments.append({
            'id': e['experiment_id'], 'lifecycle': e.get('lifecycle'),
            'phase': e.get('phase'), 'activity': a.get('state'),
            'reason': a.get('reason'), 'activity_observed_at': a.get('observed_at'),
            'progress': p, 'resource_id': e.get('resource_id'),
            'tracked_progress': tracked_progress(e['experiment_id'], e.get('external_run_id')),
        })
    resources = []
    for r in snapshot.get('resources', []):
        if not str(r.get('tpu_name', '')).startswith('rebecca'):
            continue
        if not str(r.get('accelerator', '')).startswith(('v6e-', 'v5p-')):
            continue
        if r.get('cloud_state') != 'READY' and not r.get('verified_idle'):
            continue
        resources.append({k: r.get(k) for k in (
            'resource_id', 'tpu_name', 'accelerator', 'region', 'cloud_state',
            'cloud_observed_at', 'verified_idle', 'reservation', 'availability')})
    return {'observed_at': now, 'experiments': experiments, 'ready_resources': resources}

def fingerprint(data):
    # Exclude observation timestamps and ordinary phase/counter changes.
    # Every ten optimizer steps, terminal activity, and placement changes matter.
    stable = {
        'experiments': sorted([
            (e['id'], e.get('lifecycle'),
             e.get('activity') if e.get('activity') in {'COMPLETED', 'FAILED', 'WAITING'} else 'OTHER',
             e.get('resource_id'),
             ((e.get('tracked_progress') or {}).get('optimizer_step', e.get('progress', {}).get('completed')) or 0) // 10)
            for e in data.get('experiments', [])]),
        'resources': sorted([
            (r['resource_id'], r.get('tpu_name'), r.get('verified_idle'),
             (r.get('reservation') or {}).get('experiment_id'))
            for r in data.get('ready_resources', [])]),
        'error': data.get('error'),
    }
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()

def all_complete(data):
    rows = {e['id']: e for e in data.get('experiments', [])}
    return all(i in rows and rows[i].get('activity') == 'COMPLETED' for i in PRIMARY)

def should_dispatch(data, last, now):
    if all_complete(data) and last.get('all_complete'):
        return False
    elapsed = now - last.get('dispatched_at', 0)
    return elapsed >= MIN_DISPATCH_INTERVAL and (
        fingerprint(data) != last.get('fingerprint') or elapsed >= MANAGEMENT_INTERVAL)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--observe-only', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    with (ROOT / 'watch.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        now = time.time()
        try:
            sys.path.insert(0, '/home/rebecca/.codex/skills/jobman-run-status/scripts')
            import board_status
            snapshot, _ = board_status.local_snapshot(types.SimpleNamespace(state_dir=None, registry=None))
            data = board_status.clean(summarize(snapshot, now))
        except Exception as error:
            data = {'observed_at': now, 'error': type(error).__name__ + ': ' + str(error)[:500]}
        atomic(ROOT / 'latest.json', data)
        if 'error' not in data:
            try:
                from checklist import write as write_checklist
                write_checklist(snapshot, data)
            except Exception as error:
                atomic(ROOT / 'checklist-error.json', {'at': now, 'error': str(error)[:500]})
        last = read(ROOT / 'last-dispatch.json')
        if args.observe_only:
            print(json.dumps({'state': 'observed', 'dispatch': False, 'observed_at': now}))
            return
        from inspect_queue import Client
        prompt = (ROOT / 'management-prompt.txt').read_text()
        with Client() as client:
            thread = client.call(5, 'thread/read', {'threadId': THREAD, 'includeTurns': False})
            if (thread['thread'].get('status') or {}).get('type') == 'active':
                atomic(ROOT / 'wake-status.json', {'state': 'management_already_active', 'at': now})
                print(json.dumps({'state': 'management_already_active'}))
                return
            queue = client.call(2, 'thread/queue/list', {'threadId': THREAD, 'limit': 100})
            if queue.get('nextCursor'):
                raise RuntimeError('Queue exceeds bounded page; inspect before adding work')
            pending = [q for q in queue['data'] if any(
                i.get('type') == 'text' and i.get('text') == prompt for i in q.get('input', []))]
            if pending:
                submission = pending[0]
            else:
                if not should_dispatch(data, last, now):
                    print(json.dumps({'state': 'observed', 'dispatch': False}))
                    return
                intent = read(ROOT / 'dispatch-intent.json')
                if intent.get('state') == 'dispatching':
                    print(json.dumps({'state': 'dispatch_ambiguous_requires_review'}))
                    return
                import uuid
                message_id = str(uuid.uuid4())
                atomic(ROOT / 'dispatch-intent.json', {'state': 'dispatching', 'at': now,
                    'clientUserMessageId': message_id})
                response = client.call(3, 'thread/queue/add', {
                    'threadId': THREAD, 'clientUserMessageId': message_id,
                    'input': [{'type': 'text', 'text': prompt}]})
                submission = response['queuedSubmission']
                atomic(ROOT / 'last-dispatch.json', {'dispatched_at': now,
                    'fingerprint': fingerprint(data), 'all_complete': all_complete(data),
                    'thread_id': THREAD, 'queued_submission_id': submission['id'],
                    'clientUserMessageId': message_id, 'transport': 'daemon Unix WebSocket API'})
                atomic(ROOT / 'dispatch-intent.json', {'state': 'accepted', 'at': now,
                    'queued_submission_id': submission['id']})
            # Start only the exact queued management message. An active turn is
            # preserved; the accepted message stays pending for the next timer.
            try:
                response = client.call(4, 'thread/queue/start', {
                    'threadId': THREAD, 'queuedSubmissionId': submission['id']})
                atomic(ROOT / 'wake-status.json', {'state': 'started', 'at': now,
                    'turn_id': response['turn']['id'], 'queued_submission_id': submission['id']})
            except Exception as error:
                atomic(ROOT / 'wake-status.json', {'state': 'queued_start_unconfirmed',
                    'at': now, 'queued_submission_id': submission['id'], 'error': str(error)[:1000]})
            print(json.dumps({'state': 'queued_followup', 'thread_id': THREAD,
                'queued_submission_id': submission['id']}))

if __name__ == '__main__':
    main()
