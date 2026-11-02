"""Bind an existing exclusive SFT claim to tracked worker files; never launch.

The claim must already be allocated through the normal controller. This helper
does not acquire capacity, alter routing/lifecycle, stage credentials, or certify
idleness. Fresh launch prerequisites are still required by launch_once.py.
"""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time
from checkpoint_lifecycle import atomic
from launch_once import EXPERIMENT, reserve_marker
from regional_checkpoint import local_tree

ROOT=Path(__file__).resolve().parent
ACTIVE={'LAUNCHING','RUNNING','UNKNOWN'}


def build_attempt(run, identity, node, active_runs, *, restore_step=0):
    if (run.get('experiment_id')!=EXPERIMENT or run.get('state') not in ACTIVE
            or run.get('tpu_name')!=identity.get('tpu_name')
            or identity.get('project')!='vision-mix' or identity.get('zone')!='us-east5-b'
            or identity.get('accelerator')!='v6e-8'
            or type(restore_step) is not int or restore_step not in (0,1)):
        raise ValueError('Claim is not the authorized SFT placement')
    conflicts=[r for r in active_runs if r.get('state') in ACTIVE
               and (r.get('resource_id')==run['resource_id'] or r.get('experiment_id')==EXPERIMENT)]
    if len(conflicts)!=1 or conflicts[0]['run_id']!=run['run_id']:
        raise ValueError('Another active placement conflicts with this claim')
    if (node.get('state')!='READY' or node.get('acceleratorType')!='v6e-8'
            or not node.get('id') or not node.get('createTime')
            or node.get('name')!=f"projects/vision-mix/locations/us-east5-b/nodes/{identity['tpu_name']}"
            or len(node.get('networkEndpoints',[]))!=1):
        raise ValueError('Exact physical SFT worker is not ready')
    return dict(experiment_id=EXPERIMENT,run_id=run['run_id'],resource_id=run['resource_id'],
                identity=identity,cloud_node_id=node['id'],cloud_create_time=node['createTime'],
                restore_step=restore_step)


def tracking(attempt):
    return dict(schema_version=1,identity=attempt['identity'],resource_id=attempt['resource_id'],
                root=str(ROOT),workers=1,total_steps=233,restore_step=attempt['restore_step'])



def validate_restore_capture(attempt, initial, capture):
    for key in ('run_id','resource_id','identity','cloud_node_id','cloud_create_time'):
        if initial.get(key)!=attempt.get(key):
            raise ValueError('Restore phase crossed an initial physical claim boundary')
    status,receipt=capture['status'],capture['receipt']
    for value in (status,receipt):
        if (value.get('run_id')!=attempt['run_id'] or value.get('worker')!=0
                or value.get('tpu_name')!=attempt['identity']['tpu_name']):
            raise ValueError('Initial smoke capture identity mismatch')
    if (status.get('state')!='SUCCEEDED' or status.get('exit_code')!=0
            or receipt.get('optimizer_step')!=1):
        raise ValueError('Step-one restore requires completed initial smoke receipt')


def prepare(run_id, restore_step):
    from jobman.database import Database
    from jobman.external import ExternalRuns
    from jobman.board_assignments import request_lock
    sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
    from board_cloud_reader import ExactTpuReader
    from board_activity_observer import adapter_request
    db=Database();store=ExternalRuns(db)
    found=[r for r in store.rows(EXPERIMENT) if r['run_id']==run_id]
    if len(found)!=1:raise ValueError('No existing exact SFT claim')
    identity=db.resource_observation_identity(found[0]['resource_id'])
    if not identity:raise ValueError('SFT resource identity absent')
    node=ExactTpuReader().describe(identity)
    local_tree(ROOT)
    with (db.root/'external-inference-controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with request_lock(db.root):
            runs=store.rows();run=next(r for r in runs if r['run_id']==run_id)
            if db.resource_observation_identity(run['resource_id'])!=identity:
                raise ValueError('Resource changed during attempt preparation')
            attempt=build_attempt(run,identity,node,runs,restore_step=restore_step)
            directory=ROOT/'controller-attempts';directory.mkdir(exist_ok=True)
            path=directory/f'{run_id}-restore{restore_step}.json'
            previous=json.loads(path.read_text()) if path.exists() else None
            if previous and any(previous.get(k)!=v for k,v in attempt.items()):
                raise ValueError('Conflicting immutable attempt')
            if restore_step:
                initial=json.loads((directory/f'{run_id}-restore0.json').read_text())
                capture=json.loads((ROOT/'controller-receipt-capture.json').read_text())
                validate_restore_capture(attempt,initial,capture)
            detail=json.loads(run.get('detail') or '{}')
            detail.update(phase='PREPARING',tracking=tracking(attempt))
            adapter_request(dict(run,detail=json.dumps(detail)),identity)
            with db.transaction() as connection:
                shard=connection.execute('SELECT current_claim_token FROM experiment_shards WHERE experiment_id=? AND shard_id=?',(EXPERIMENT,run['shard_id'])).fetchone()
                if not shard or shard['current_claim_token']!=run['claim_token']:
                    raise ValueError('SFT claim was fenced')
                conflict=connection.execute("SELECT id FROM jobs WHERE current_resource=? AND status NOT IN ('SUCCEEDED','FAILED','CANCELLED','BLOCKED','ARCHIVED')",(run['resource_id'],)).fetchone()
                if conflict:raise ValueError('A Jobman workload owns the resource')
            # UNKNOWN records preparation without claiming process activity or
            # renewing measured progress. Use Jobman's fenced observation API.
            store.observe(run['claim_token'], 'UNKNOWN', detail=json.dumps(detail))
            if previous:
                attempt=previous
            else:
                attempt['recorded_at']=time.time();reserve_marker(path,attempt)
            atomic(ROOT/'saved-attempt.json',attempt)
    return attempt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-id',required=True)
    parser.add_argument('--restore-step',type=int,choices=(0,1),default=0);args=parser.parse_args()
    value=prepare(args.run_id,args.restore_step)
    print(json.dumps({'run_id':value['run_id'],'restore_step':value['restore_step'],'state':'ATTEMPT_BOUND_NOT_LAUNCHED'}))
