"""Consume explicit board requests under the fleet scheduler's existing lock.

This only changes routing after positive idleness. Runtime adapters retain
checkpoint, preparation, region, and transactional launch authorization.
"""
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from jobman.board import build_snapshot, load_registry
from jobman.external import ExternalRuns

ACTIVE = {'RUNNING', 'LAUNCHING', 'UNKNOWN'}
MAPPING = 'board-resource-assignments.json'


class WaitingVerification(RuntimeError):
    """No positive evidence yet; preserve intent and retry no faster than 60s."""


def idle_proof(db, resource):
    import sft_recovery as sft
    import rlvr_recovery as rlvr
    import shared_inference_controller as shared
    eid = resource['experiment_id']
    if eid == 'gemma4-26b-a4b-gsm8k-sft-20260911':
        if (resource['resource_id'] != 'olmo31-aime24-v5p16-x4-20260905-r1:2'
                or resource['tpu_name'] != 'rebecca-jobman-olmo31-aime24-v5p16-x4-20260905-r1-3'
                or resource['zone'] != 'us-east5-a' or resource['accelerator'] != 'v5p-16'):
            return False
        command = """python3 - <<'PY'
import glob,json,subprocess,time
d=sorted(glob.glob('/dev/vfio/[0-9]*'))
r=subprocess.run(['sudo','-n','fuser',*d],capture_output=True,text=True)
print(json.dumps({'observed_at':time.time(),'devices':len(d),'returncode':r.returncode,
                  'stdout':r.stdout}))
PY"""
        def check(index):
            raw = subprocess.check_output([
                'gcloud','compute','tpus','tpu-vm','ssh',resource['tpu_name'],
                '--project='+resource['project'],'--zone='+resource['zone'],'--worker='+str(index),
                '--command='+command], text=True, timeout=60)
            report = json.loads(raw.strip().splitlines()[-1])
            return (report['devices'] == 4 and report['returncode'] == 1
                    and not report['stdout'] and 0 <= time.time()-report['observed_at'] < 120)
        with ThreadPoolExecutor(max_workers=2) as pool:
            return all(pool.map(check, range(2)))
    if eid in {'qwen35-base-gsm8k-test-20260911',
               'qwen35-sft-gsm8k-test-minishards-20260912'}:
        exact = {
            'olmo3-v6e8-retry4-east5b-20260826:0': 'rebecca-jobman-olmo3-v6e8-retry4-east5b-20260826-1',
            'olmo3-v6e8-retry4-east5b-20260826:2': 'rebecca-jobman-olmo3-v6e8-retry4-east5b-20260826-3',
        }
        if (exact.get(resource['resource_id']) != resource['tpu_name']
                or resource['zone'] != 'us-east5-b' or resource['accelerator'] != 'v6e-8'):
            return False
        command = """python3 - <<'PY'
import glob,json,os,re,subprocess,time
d=sorted(glob.glob('/dev/vfio/[0-9]*'))
r=subprocess.run(['sudo','-n','fuser',*d],capture_output=True,text=True)
warnings=[]
for line in r.stderr.splitlines():
    m=re.fullmatch(r'Cannot stat file /proc/([0-9]+)/fd/([0-9]+): Permission denied',line)
    if not m:
        warnings.append({'safe':False,'line':line})
        continue
    pid,fd=m.groups()
    p=subprocess.run(['sudo','-n','ps','-p',pid,'-o','comm='],capture_output=True,text=True)
    q=subprocess.run(['sudo','-n','readlink',f'/proc/{pid}/fd/{fd}'],capture_output=True,text=True)
    target=q.stdout.strip()
    warnings.append({'safe':p.returncode==0 and p.stdout.strip()=='tee' and q.returncode==0
                     and not target.startswith('/dev/vfio/'),'pid':pid,'fd':fd,'target':target})
print(json.dumps({'observed_at':time.time(),'devices':len(d),'returncode':r.returncode,
                  'stdout':r.stdout,'stderr':r.stderr,'warnings':warnings}))
PY"""
        raw = subprocess.check_output([
            'gcloud','compute','tpus','tpu-vm','ssh',resource['tpu_name'],
            '--project='+resource['project'],'--zone='+resource['zone'],'--worker=0',
            '--command='+command], text=True, timeout=45)
        report = json.loads(raw.strip().splitlines()[-1])
        return (report['devices'] == 8 and report['returncode'] == 1
                and not report['stdout'] and all(row['safe'] for row in report['warnings'])
                and 0 <= time.time()-report['observed_at'] < 120)
    if eid in sft.SPECS:
        proof = sft.Adapter(db).probe(resource)
        return proof['state'] == 'ABSENT' and all(w['device_idle'] for w in proof['workers'])
    if eid in rlvr.EXPERIMENT_PLANS:
        proof = rlvr.Adapter(db, experiment_id=eid).observe(resource)
        return proof['state'] == 'ABSENT' and bool(proof['reports'])
    if eid in shared.SPECS.values() and shared.enabled(db):
        adapter = shared.Adapter(db)
        shape = shared.topology(resource)
        with ThreadPoolExecutor(max_workers=shape['workers']) as pool:
            reports = list(pool.map(lambda i: adapter.probe(resource, i), range(shape['workers'])))
        now = time.time()
        return all(0 <= now-r['observed_at'] < 120 and r.get('idle') is True
                   and r.get('device_pids') == [] and r.get('processes') == [] for r in reports)
    raise RuntimeError('No interactive assignment idle-proof adapter for this workload; no routing changed')


def validate_request(db, request, *, snapshot, runs, cloud, idle, capability):
    experiments = {e['experiment_id']: e for e in snapshot['experiments']}
    resources = {r['resource_id']: r for r in snapshot['resources']}
    queues = {q['name']: q for q in snapshot['queues']}
    holds = {j['job_id'] for e in snapshot['experiments'] for j in e['jobs']
             if j['role'] == 'CAPACITY_REQUEST'}
    result, training = {}, set()
    entries = request.get('assignments', [])
    if not entries:
        raise RuntimeError('Empty assignment request')
    for entry in entries:
        rid, eid = entry['resource_id'], entry['experiment_id']
        if rid in result:
            raise RuntimeError('Duplicate resource in request')
        raw, experiment = resources.get(rid), experiments.get(eid)
        if raw is None or experiment is None or experiment['lifecycle'] != 'ACTIVE':
            raise RuntimeError('Resource missing or experiment is not active (completed work is not rerun)')
        if entry.get('identity') is None or db.resource_observation_identity(rid) != entry['identity']:
            raise RuntimeError('Resource identity changed; preview and apply again')
        released_gemma_hold = (
            eid == 'gemma4-26b-a4b-gsm8k-sft-20260911'
            and rid == 'qwen35-gsm8k-sft-v5p128-east5-20260911:0'
            and raw.get('tpu_name') == 'rebecca-jobman-qwen35-gsm8k-sft-v5p128-east5-20260911-1'
            and raw.get('reservation', {}).get('kind') in {'NONE', 'ASSIGNMENT'}
            and raw.get('reservation', {}).get('experiment_id') in {None, eid}
            and raw.get('job_id') is None
            and raw.get('jobman_state') in {'PREPARING', 'READY'})
        if not released_gemma_hold and (raw.get('job_id') not in holds or raw.get('job_status') != 'RUNNING'):
            raise WaitingVerification('Waiting for a RUNNING capacity hold')
        if any(r['state'] in ACTIVE and r['resource_id'] == rid for r in runs):
            raise RuntimeError('Resource has an active or unknown owner; interactive assignment never preempts')
        if experiment.get('task_kind') != 'inference':
            if eid in training or any(r['state'] in ACTIVE and r['experiment_id'] == eid for r in runs):
                raise WaitingVerification('One logical training job only; waiting for the active placement to finish')
            training.add(eid)
        resource = dict(raw, project=queues[raw['queue']]['project'],
                        zone=queues[raw['queue']]['zone'], experiment_id=eid)
        adapter, reason = capability(resource)
        if not adapter:
            raise RuntimeError(reason or 'No validated topology/region adapter')
        if cloud(resource).get('cloud_state') != 'READY':
            raise WaitingVerification('Exact cloud resource is not positively READY')
        if not idle(db, resource):
            raise WaitingVerification('Fresh all-worker device idleness not proven')
        result[rid] = dict(identity=entry['identity'], experiment_id=eid,
                           request_id=request['request_id'], observed_at=time.time())
    return result


def tick(db, *, launch=False, cloud=None, idle=idle_proof, request_id=None):
    if not launch:
        return []
    from jobman.board_assignments import request_lock, read_requests, write_requests
    import fleet_dispatch as fleet
    import shared_inference_controller as shared
    diagnostics = []
    # The caller holds the fleet lock. Never block UI reads while probing TPUs.
    with request_lock(db.root):
        payload = read_requests(db.root)
        pending = [r for r in payload['requests'] if r['status'] == 'PENDING'
                   and (request_id is None or r['request_id'] == request_id)
                   and r.get('next_check_at', 0) <= time.time()]
    for request in pending:
        mapping = None
        path = db.root/MAPPING
        try:
            current = json.loads(path.read_text()) if path.is_file() else {}
            committed = request.get('assignments') and all(
                current.get(e['resource_id'], {}).get('request_id') == request['request_id']
                and current[e['resource_id']].get('identity') == e.get('identity')
                and current[e['resource_id']].get('experiment_id') == e.get('experiment_id')
                for e in request['assignments'])
            if committed:
                outcome = dict(status='APPLIED', reason='Previously committed routing acknowledged')
            else:
                snapshot = build_snapshot(db, load_registry(db.root/'control-board.yaml'))
                mapping = validate_request(db, request, snapshot=snapshot,
                    runs=ExternalRuns(db).rows(), cloud=cloud or fleet.observe_cloud, idle=idle,
                    capability=lambda r: fleet.capability(r, shared=shared.enabled(db)))
                outcome = dict(status='APPLIED', reason='Routing applied; runtime launch gates still required')
        except (WaitingVerification, TimeoutError, ConnectionError, subprocess.SubprocessError) as exc:
            outcome = dict(status='PENDING', reason=str(exc)[-1000:], next_check_at=time.time()+60)
        except Exception as exc:
            outcome = dict(status='BLOCKED', reason=str(exc)[-1000:])
        with request_lock(db.root):
            payload = read_requests(db.root)
            saved = next((r for r in payload['requests'] if r['request_id'] == request['request_id']), None)
            if saved is None or saved['status'] != 'PENDING' or saved['assignments'] != request['assignments']:
                continue
            if mapping is not None:
                try:
                    # Fence again after remote I/O, immediately before routing.
                    owners = ExternalRuns(db).rows()
                    fresh = build_snapshot(db, load_registry(db.root/'control-board.yaml'))
                    validate_request(db, request, snapshot=fresh, runs=owners,
                        cloud=lambda r: {'cloud_state': 'READY'}, idle=lambda *a: True,
                        capability=lambda r: fleet.capability(r, shared=shared.enabled(db)))
                    kinds = {e['experiment_id']: e.get('task_kind') for e in fresh['experiments']}
                    current = json.loads(path.read_text()) if path.is_file() else {}
                    for rid, entry in mapping.items():
                        if not 0 <= time.time()-entry['observed_at'] < 120:
                            raise WaitingVerification('Bulk idle proof expired before routing; retry verification')
                        if db.resource_observation_identity(rid) != entry['identity']:
                            raise RuntimeError('Identity changed during idle probe')
                        if any(r['state'] in ACTIVE and (r['resource_id'] == rid or
                               (kinds.get(entry['experiment_id']) != 'inference' and
                                r['experiment_id'] == entry['experiment_id'])) for r in owners):
                            raise RuntimeError('Ownership changed during idle probe')
                        if kinds.get(entry['experiment_id']) != 'inference' and any(
                            other != rid and prior['experiment_id'] == entry['experiment_id']
                            and db.resource_observation_identity(other) == prior['identity']
                            for other, prior in current.items()):
                            raise WaitingVerification('Training already has an applied placement; alternative request remains pending')
                    current.update(mapping)
                    shared.atomic(path, current)
                    directory = os.open(path.parent, os.O_RDONLY)
                    try: os.fsync(directory)
                    finally: os.close(directory)
                except WaitingVerification as exc:
                    outcome = dict(status='PENDING', reason=str(exc)[-1000:], next_check_at=time.time()+60)
                except Exception as exc:
                    outcome = dict(status='BLOCKED', reason=str(exc)[-1000:])
            saved.update(outcome, processed_at=time.time())
            diagnostics.append(dict(request_id=saved['request_id'], status=saved['status'], reason=saved['reason']))
            write_requests(db.root, payload)
    return diagnostics
