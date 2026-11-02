"""Retire superseded pending workloads without releasing any TPU capacity."""
import json
from pathlib import Path
from jobman.database import Database, TERMINAL_STATES
from jobman.service import submit, queue_digest
from jobman.config import load_queue

ROOT = Path(__file__).parent
db = Database()
plan = json.loads((ROOT / 'plan.json').read_text())
ids = plan['experiments']
assigned = {a['resource_id']: a['experiment_id'] for a in plan['assignments']}
queue_assignments = {}
for a in plan['assignments']:
    queue_assignments.setdefault(a['queue'], []).append(a['experiment_id'])

REPLACE = {
    '/home/rebecca/controller/restart-inputs/resubmitted-20260905/olmo3-base-v5p8/queue.yaml':
        ['rebecca-j-d4343242d31b', 'rebecca-j-bf783a8b1c59'],
    '/home/rebecca/controller/restart-inputs/resubmitted-20260905/qwen3vl-chartqa-v4/queue.yaml':
        ['rebecca-j-3d492db52a63', 'rebecca-j-fa8c311af3db', 'rebecca-j-80a3e0e148d6',
         'rebecca-j-27e41875f97f', 'rebecca-j-829737091334'],
    '/home/rebecca/controller/restart-inputs/suspended-refresh-20260905/queue-central2-v4.yaml':
        ['rebecca-j-89c73c927210', 'rebecca-j-31eabe3eea53'],
}
for path, old_ids in REPLACE.items():
    q = load_queue(path)
    assert queue_digest(q) == db.queue(q.config.name)['config_hash']
    for old_id in old_ids:
        old = db.jobs(job_id=old_id, include_archived=True)[0]
        if old['archived_at'] is not None:
            continue
        assert old['status'] in {'QUEUED', 'RETRY_WAIT', 'WAITING'}, (old_id, old['status'])
        assert old['current_resource'] is None
        # Insert replacement demand FIRST. Never restart the owning queue.
        new_id = submit(ROOT / 'hold.yaml', path, database=db, autostart=False)[0]
        db.cancel_job(old_id)
        db.archive_jobs([old_id])
        print(f'REPLACED_PENDING_WORKLOAD {old_id} -> {new_id}', flush=True)

# Retire obsolete unassigned jobs. Active rows require separate, fresh worker
# checks and are intentionally not falsely marked stopped here.
legacy = ['rebecca-j-1fd597c44315', 'rebecca-j-bb281661084e',
          'rebecca-j-644c04321dfa', 'rebecca-j-f2008c607634']
for old_id in legacy:
    job = db.jobs(job_id=old_id, include_archived=True)[0]
    if job['archived_at'] is not None:
        continue
    assert job['current_resource'] is None
    db.cancel_job(old_id)
    db.archive_jobs([old_id])
    print('RETIRED_PENDING', old_id, flush=True)

for link in db.experiment_jobs():
    db.detach_experiment_job(link['experiment_id'], link['job_id'])
for old_id in db.experiment_states():
    if old_id not in ids:
        db.set_experiment_lifecycle(old_id, 'ABANDONED',
            note='Removed from active experiment set by user on 2026-09-05; history retained.')

offsets = {}
for job in db.jobs():
    if job['archived_at'] is not None:
        continue
    if job['status'] in TERMINAL_STATES:
        db.archive_jobs([job['id']])
        continue
    if job['queue_name'] not in queue_assignments:
        continue
    name = job['task_name'].lower()
    if not any(term in name for term in ('hold', 'capacity')):
        print('REQUIRES_WORKER_RETIREMENT', job['id'], job['status'], flush=True)
        continue
    choices = queue_assignments[job['queue_name']]
    index = offsets.get(job['queue_name'], 0)
    experiment = assigned.get(job['current_resource'], choices[index % len(choices)])
    offsets[job['queue_name']] = index + 1
    db.attach_experiment_job(experiment, job['id'], 'CAPACITY_REQUEST')
    print('ASSIGNED_HOLD', job['id'], experiment, flush=True)

for experiment in ids:
    db.set_experiment_lifecycle(experiment, 'ACTIVE',
        note='Only four requested experiments retained. Assigned capacity is a reservation, not proof of running work. See plan.json for launch prerequisites.')
db.record_workload_heartbeat(ids[0], job_id=None, phase='staging-geo3k-vanilla-jax',
    detail='User selected Geo3K / VERL multimodal protocol. Dataset adapter and topology validation required before training.')
for experiment in ids[1:3]:
    db.record_workload_heartbeat(experiment, job_id=None, phase='publishing-checkpoint',
        detail='Original checkpoint located in Europe; publication from Europe-local disk to public Hugging Face in progress.')
db.record_workload_heartbeat(ids[3], job_id=None, phase='existing-result-found',
    completed_units=3840, total_units=3840,
    detail='Original worker seed-0 log ends with complete=true manifest, 3840 requests / 120 samples, pinned revision 0c0d8c921ee6c5ada457f8f0fb81478a64856826. No duplicate evaluation launched.')
