"""Fence whole-TPU external claims after positively observed cloud preemption.

This adapter only reconciles lost ownership. It never launches a workload,
changes a recipe/topology, or substitutes a checkpoint or step-zero restart.
"""
import json,time
from jobman.external import ExternalRuns
ACTIVE={'LAUNCHING','RUNNING','UNKNOWN'}

def clear_absence(db,r):
 store=ExternalRuns(db)
 for run in store.rows():
  if run['resource_id']==r['id'] and run['tpu_name']==r['tpu_name'] and run['state'] in ACTIVE and run.get('absent_since') is not None:
   store.observe(run['claim_token'],'UNKNOWN',detail=run.get('detail') or '')

def reconcile_cloud_preemption(db,api,r,*,now=None):
 parent='projects/vision-mix/locations/'+r['tpu']['zone']
 try:
  vm=api('GET',parent+'/nodes/'+r['tpu_name'])
  qr=api('GET',parent+'/queuedResources/'+r['tpu_name'])
 except Exception:
  clear_absence(db,r);raise
 vs=vm.get('state') if vm else 'NOT_FOUND';qs=qr.get('state',{}).get('state') if qr else 'NOT_FOUND'
 # A whole cloud node marked PREEMPTED proves execution ended on all its workers.
 # READY, transient states, SSH failure and stale worker evidence never qualify.
 if vs not in {'PREEMPTED','NOT_FOUND'} or qs not in {'FAILED','SUSPENDED','NOT_FOUND'}:
  clear_absence(db,r)
  raise RuntimeError('Cloud does not conclusively establish whole-TPU loss; claim preserved')
 if vm and vm.get('acceleratorType')!=r['tpu']['accelerator']:raise RuntimeError('Cloud TPU type mismatch; claim preserved')
 if qr:
  specs=qr.get('tpu',{}).get('nodeSpec',[])
  if len(specs)!=1 or specs[0].get('nodeId')!=r['tpu_name'] or specs[0]['node'].get('acceleratorType')!=r['tpu']['accelerator']:raise RuntimeError('Cloud TPU identity mismatch; claim preserved')
 if db.resource(r['id'])['tpu_name']!=r['tpu_name']:raise RuntimeError('Local TPU identity changed; claim preserved')
 with db.connect() as c:
  native=c.execute("select id from jobs where current_resource=? and status in ('RUNNING','PREPARING','PROVISIONING')",(r['id'],)).fetchall()
 if native:raise RuntimeError('Native workload adapter required to reconcile its attempt; claim preserved')
 store=ExternalRuns(db);runs=[x for x in store.rows() if x['resource_id']==r['id'] and x['state'] in ACTIVE]
 for run in runs:
  if run['tpu_name']!=r['tpu_name'] or run['zone']!=r['tpu']['zone'] or run.get('worker_ids_json') is not None:raise RuntimeError('Unsupported/mismatched external placement; claim preserved')
 states=[]
 for run in runs:
  try:detail=json.loads(run.get('detail') or '{}')
  except (TypeError,ValueError):detail={'previous_detail':run.get('detail')}
  if not isinstance(detail,dict):detail={'previous_detail':detail}
  observed=time.time() if now is None else now
  detail['capacity_recovery']={'reason':'Exact cloud state confirms whole-TPU execution ended','vm_state':vs,'queued_resource_state':qs,'observed_at':observed,'workload_resume':'pending-workload-adapter; checkpoint progress not reset'}
  result=store.observe(run['claim_token'],'ABSENT',detail=json.dumps(detail),now=observed)
  states.append(result['state'])
 return {'action':'owner-fenced' if all(x=='LOST' for x in states) else 'owner-loss-confirming','cloud_state':qs,'vm_state':vs,'claims':len(states),'claim_states':states}
