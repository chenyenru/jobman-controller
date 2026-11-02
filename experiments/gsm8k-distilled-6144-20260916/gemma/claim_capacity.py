"""Allocate one SFT staging claim on freshly verified idle compatible capacity."""
import argparse,fcntl,json,math,subprocess,sys,time
from pathlib import Path
from prepare_attempt import ROOT,EXPERIMENT,ACTIVE,prepare
from checkpoint_lifecycle import atomic

def validate_capacity(rid,identity,node,evidence,runs,now):
    if identity.get('project')!='vision-mix' or identity.get('zone')!='us-east5-b' or identity.get('accelerator')!='v6e-8':raise ValueError('Incompatible SFT placement')
    if node.get('state')!='READY' or node.get('health')!='HEALTHY' or node.get('acceleratorType')!='v6e-8' or len(node.get('networkEndpoints',[]))!=1:raise ValueError('Exact healthy worker required')
    if node.get('name')!='projects/vision-mix/locations/us-east5-b/nodes/'+identity['tpu_name']:raise ValueError('Physical identity differs')
    if evidence.get('resource_id')!=rid or evidence.get('identity')!=identity or evidence.get('cloud_node_id')!=node.get('id') or evidence.get('physical_identity_rechecked') is not True:raise ValueError('Worker evidence is for another physical identity')
    workers=evidence.get('workers',[])
    if len(workers)!=1 or workers[0].get('index')!=0:raise ValueError('Incomplete worker evidence')
    worker=workers[0];at=worker.get('observed_at')
    if type(at) not in (int,float) or not math.isfinite(at) or not 0<=now-at<=60:raise ValueError('Worker evidence expired')
    if worker.get('device_idle') is not True or worker.get('error') or not worker.get('boot_id'):raise ValueError('Worker ownership unresolved')
    if any(r['state'] in ACTIVE and (r['resource_id']==rid or r['experiment_id']==EXPERIMENT) for r in runs):raise ValueError('Existing logical or physical placement')
    return worker['boot_id']

def main():
    from jobman.database import Database
    from jobman.external import ExternalRuns
    from jobman.board_assignments import request_lock,read_requests
    from jobman.board import build_snapshot,load_registry,default_registry_path
    sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
    from board_cloud_reader import ExactTpuReader
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--resource-id',required=True);args=parser.parse_args();rid=args.resource_id
    db=Database();store=ExternalRuns(db);identity=db.resource_observation_identity(rid)
    if not identity or identity.get('zone')!='us-east5-b' or identity.get('accelerator')!='v6e-8':raise ValueError('No compatible exact identity')
    # Reuse the strict existing-trust worker inspector. Never bootstrap trust.
    subprocess.run([sys.executable,'/home/rebecca/tpu-utilization-20260917/inspect_current_worker.py',rid],check=True,timeout=90,stdout=subprocess.DEVNULL)
    evidence=json.loads((Path('/home/rebecca/tpu-utilization-20260917')/('direct-worker-'+rid.replace(':','-')+'.json')).read_text())
    with (db.root/'external-inference-controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with request_lock(db.root):
            if db.resource_observation_identity(rid)!=identity:raise ValueError('Capacity replaced during inspection')
            node=ExactTpuReader().describe(identity);boot=validate_capacity(rid,identity,node,evidence,store.rows(),time.time())
            snap=build_snapshot(db,load_registry(default_registry_path(db)));resource=next(r for r in snap['resources'] if r['resource_id']==rid)
            reservation=resource.get('reservation',{})
            if reservation.get('kind')!='NONE':raise ValueError('Resource reservation must be resolved before claiming')
            if any(q['status']=='PENDING' and any(a['resource_id']==rid for a in q['assignments']) for q in read_requests(db.root)['requests']):raise ValueError('Pending assignment conflict')
            with db.connect() as connection:
                if connection.execute("SELECT id FROM jobs WHERE current_resource=? AND status NOT IN ('SUCCEEDED','FAILED','CANCELLED','BLOCKED','ARCHIVED')",(rid,)).fetchone():raise ValueError('Jobman workload owns capacity')
            # Supported API enforces ACTIVE lifecycle and PENDING shard. Do not
            # reactivate a paused experiment or manually edit scheduler state.
            validate_capacity(rid,identity,node,evidence,store.rows(),time.time())
            if db.resource_observation_identity(rid)!=identity:raise ValueError('Physical identity changed before claim')
            claim=store.claim(EXPERIMENT,'full-train-seed42',rid,expected_tpu_name=identity['tpu_name'])
            atomic(ROOT/'allocated-claim.json',{'run_id':claim['run_id'],'resource_id':rid,'identity':identity,'node_id':node['id'],'boot_id':boot,'at':time.time(),'state':'CLAIMED_FOR_STAGING_NOT_LAUNCHED'})
    # Separate locks: prepare registers tracked paths using the same claim.
    attempt=prepare(claim['run_id'],0)
    print(json.dumps({'run_id':attempt['run_id'],'state':'CLAIM_BOUND_NOT_LAUNCHED'}))
if __name__=='__main__':main()
