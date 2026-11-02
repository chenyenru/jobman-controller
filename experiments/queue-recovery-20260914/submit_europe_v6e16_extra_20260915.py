import json,pathlib,subprocess,requests,time,uuid,fcntl
from jobman.database import Database
from jobman.config import load_queue
from jobman.cloud import CloudRuntime
from jobman.service import register_queue,start_queue
root=pathlib.Path('/home/rebecca/queue-recovery-20260914')
lock=(root/'submit-europe-west4-v6e16-extra-20260915.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
queue=load_queue(root/'europe-west4-v6e16-extra-20260915.yaml');CloudRuntime(queue).validate_bucket_region();db=Database();existing=db.queue(queue.config.name)
snapshot=pathlib.Path(existing['config_path']) if existing else register_queue(db,queue)
token=subprocess.run(['gcloud','auth','print-access-token'],check=True,capture_output=True,text=True,timeout=60).stdout.strip()
s=requests.Session();s.headers['Authorization']='Bearer '+token
base='https://tpu.googleapis.com/v2/';parent='projects/vision-mix/locations/europe-west4-a'
def req(method,path,**kwargs):
 r=s.request(method,base+path,timeout=(10,40),**kwargs)
 if r.status_code==404:return None
 if not r.ok:raise RuntimeError(f'{r.status_code}: {r.text[:1800]}')
 return r.json()
quota=None
for resource in db.resources(queue.config.name):
 name=resource['tpu_name'];path=parent+'/queuedResources/'+name;result={'name':name,'at':time.time()}
 try:
  if quota:raise RuntimeError(quota)
  actual=req('GET',path)
  if actual is None:
   if req('GET',parent+'/nodes/'+name) is not None:raise RuntimeError('TPU identity exists without matching queued request')
   body={'spot':{},'tpu':{'nodeSpec':[{'parent':parent,'nodeId':name,'node':{'acceleratorType':'v6e-16','runtimeVersion':'v2-alpha-tpuv6e','networkConfig':{'network':'default','enableExternalIps':True}}}]}}
   op=req('POST',parent+'/queuedResources',params={'queuedResourceId':name,'requestId':str(uuid.uuid5(uuid.NAMESPACE_URL,path+'/create-20260915'))},json=body)
   result['operation']=op.get('name'); (root/(name+'-operation.json')).write_text(json.dumps(op)+'\n');deadline=time.monotonic()+150
   while not op.get('done'):
    if time.monotonic()>deadline:raise RuntimeError('Create operation pending: '+op['name'])
    time.sleep(2);op=req('GET',op['name'])
   if op.get('error'):raise RuntimeError(json.dumps(op['error']))
   actual=req('GET',path)
  if actual is None:raise RuntimeError('Queued request not found after creation')
  specs=actual['tpu']['nodeSpec']
  if len(specs)!=1 or specs[0]['node']['acceleratorType']!='v6e-16' or 'spot' not in actual:raise RuntimeError('Existing request does not match required configuration')
  state=actual.get('state',{}).get('state')
  if state not in {'ACCEPTED','WAITING_FOR_RESOURCES','PROVISIONING','ACTIVE'}:raise RuntimeError('Existing request is '+str(state)+'; explicit recovery required')
  result.update(outcome='submitted',cloud_state=state)
  if resource['status'] in {'ABSENT','ERROR'}:db.update_resource(resource['id'],'PROVISIONING')
 except Exception as e:
  result.update(outcome='blocked',error=str(e))
  if 'QueuedResourcePerProjectPerZone' in str(e):quota='Queued-resource count quota exhausted in europe-west4-a; remaining requests locally prepared'
 with (root/'europe-west4-v6e16-extra-20260915-results.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
 print(json.dumps(result),flush=True)
start_queue(snapshot,database=db,adopt_existing=True)
print('PRESERVATION_MONITOR_STARTED',queue.config.name,flush=True)
