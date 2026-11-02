import fcntl,json,pathlib,subprocess,time,uuid,requests
from jobman.database import Database
from jobman.config import load_queue
from jobman.cloud import CloudRuntime
ROOT=pathlib.Path('/home/rebecca/queue-recovery-20260914')
NAMES={f'rebecca-jobman-us-east5-v6e32-five-20260914-{i}' for i in range(1,6)}
GOOD={'ACCEPTED','WAITING_FOR_RESOURCES','PROVISIONING','ACTIVE'}
INTERVAL=5
PARENT='projects/vision-mix/locations/us-east5-b'
def complete(rows):
 return set(rows)==NAMES and all(r.get('outcome')=='submitted' and r.get('cloud_state') in GOOD for r in rows.values())
def write_status(state):
 tmp=ROOT/'retry-five-status.json.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(ROOT/'retry-five-status.json')
def main():
 locks=[]
 for name in ['retry-five.lock','submit-five.lock']:
  lock=(ROOT/name).open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
 queue=load_queue(ROOT/'five-v6e32.yaml');CloudRuntime(queue).validate_bucket_region();db=Database()
 resources={r['tpu_name']:r['id'] for r in db.resources(queue.config.name)}
 if set(resources)!=NAMES:raise RuntimeError('Registered resource identities changed')
 session=requests.Session();token_deadline=0;attempt=0;previous=None;operations={}
 def api(method,path,**kwargs):
  r=session.request(method,'https://tpu.googleapis.com/v2/'+path,timeout=(5,20),**kwargs)
  if r.status_code==404:return None
  if not r.ok:raise RuntimeError(f'{r.status_code}: {r.text[:1800]}')
  return r.json()
 while True:
  attempt+=1;started=time.time();rows={};error=None;quota=None
  try:
   if time.time()>=token_deadline:
    token=subprocess.run(['gcloud','auth','print-access-token'],capture_output=True,text=True,check=True,timeout=60).stdout.strip()
    session.headers['Authorization']='Bearer '+token;token_deadline=time.time()+3000
   for name in sorted(NAMES):
    result={'name':name}
    try:
     if quota:raise RuntimeError(quota)
     path=PARENT+'/queuedResources/'+name;actual=api('GET',path)
     if actual is None:
      if name in operations:
       op=api('GET',operations[name])
       if op is None or not op.get('done'):raise RuntimeError('Previously submitted create operation is pending or unverified')
       if op.get('error'):raise RuntimeError('Create operation failed; explicit recovery required: '+json.dumps(op['error']))
       raise RuntimeError('Completed create operation has no queued resource; explicit recovery required')
      if api('GET',PARENT+'/nodes/'+name) is not None:raise RuntimeError('TPU exists without matching request; no duplicate submitted')
      body={'spot':{},'tpu':{'nodeSpec':[{'parent':PARENT,'nodeId':name,'node':{'acceleratorType':'v6e-32','runtimeVersion':'v2-alpha-tpuv6e','networkConfig':{'network':'default','enableExternalIps':True}}}]}}
      op=api('POST',PARENT+'/queuedResources',params={'queuedResourceId':name,'requestId':str(uuid.uuid5(uuid.NAMESPACE_URL,path+'/create-20260914'))},json=body)
      if op.get('name'):operations[name]=op['name']
      actual=api('GET',path)
     if actual is None:raise RuntimeError('Create accepted; waiting for queued resource record')
     specs=actual['tpu']['nodeSpec'];state=actual.get('state',{}).get('state')
     if len(specs)!=1 or specs[0].get('nodeId')!=name or specs[0]['node']['acceleratorType']!='v6e-32' or 'spot' not in actual:raise RuntimeError('Request configuration mismatch')
     if state not in GOOD:raise RuntimeError('Existing request is '+str(state)+'; explicit recovery required')
     result.update(outcome='submitted',cloud_state=state)
     if db.resource(resources[name])['status'] in {'ABSENT','ERROR'}:db.update_resource(resources[name],'PROVISIONING')
    except Exception as e:
     result.update(outcome='blocked',error=str(e))
     if 'QueuedResourcePerProjectPerZone' in str(e):quota='Queued-resource count quota exhausted in us-east5-b'
     if str(e).startswith('401:'):token_deadline=0
    rows[name]=result
  except Exception as e:error=str(e)
  done=complete(rows);state={'status':'complete' if done else 'retrying','attempt':attempt,'attempt_started_at':started,'checked_at':time.time(),'retry_interval_seconds':INTERVAL,'accepted':sum(r.get('outcome')=='submitted' for r in rows.values()),'target':5,'results':rows,'operations':operations,'error':error,'next_retry_at':None if done else time.time()+INTERVAL}
  write_status(state)
  summary=(state['status'],state['accepted'],error,tuple((n,r.get('outcome'),r.get('cloud_state'),r.get('error')) for n,r in rows.items()))
  if summary!=previous:print(json.dumps(state),flush=True);previous=summary
  if done:return
  time.sleep(INTERVAL)
if __name__=='__main__':main()
