import json,pathlib,subprocess,requests,time,uuid,fcntl,os,signal
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.config import load_queue
from jobman.cloud import CloudRuntime
from jobman.service import queue_is_running,start_queue
ROOT=pathlib.Path('/home/rebecca/queue-recovery-20260914');lock=(ROOT/'refresh-europe-extra.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
rows=[r for r in json.loads((ROOT/'refresh-europe-extra-preflight.json').read_text()) if r['status']!='ERROR'];db=Database();external=ExternalRuns(db)
token=subprocess.run(['gcloud','auth','print-access-token'],check=True,capture_output=True,text=True,timeout=60).stdout.strip();s=requests.Session();s.headers['Authorization']='Bearer '+token
def api(method,path,**kw):
 r=s.request(method,'https://tpu.googleapis.com/v2/'+path,timeout=(10,40),**kw)
 if r.status_code==404:return None
 if not r.ok:raise RuntimeError(f'{r.status_code}: {r.text[:1600]}')
 return r.json()
def record(x):
 x['at']=time.time()
 with (ROOT/'refresh-europe-extra-results.jsonl').open('a') as f:f.write(json.dumps(x)+'\n')
 print(json.dumps(x),flush=True)
def wait(op):
 if not op:return
 record({'action':'operation','name':op.get('name')});deadline=time.monotonic()+300
 while not op.get('done'):
  if time.monotonic()>deadline:raise RuntimeError('Operation still pending: '+op['name'])
  time.sleep(3);op=api('GET',op['name'])
 if op.get('error'):raise RuntimeError(json.dumps(op['error']))
def paths(r):
 parent='projects/vision-mix/locations/'+r['tpu']['zone'];return parent,parent+'/nodes/'+r['tpu_name'],parent+'/queuedResources/'+r['tpu_name']
def absence(r):
 parent,node,qr=paths(r)
 vm=api('GET',node)
 if vm is not None and vm.get('state') not in {'PREEMPTED','TERMINATED','STOPPED','SUSPENDED'}:raise RuntimeError('TPU VM is not terminal; refusing refresh')
 q=api('GET',qr)
 if q is not None and q.get('state',{}).get('state') not in {'FAILED','SUSPENDED'}:raise RuntimeError('Request is not terminal; refusing refresh')
 return q
# First positive cloud absence observation; do independent refreshes before the second.
for r in rows:
 if r['owners']:
  absence(r)
  for run in external.rows():
   if run['resource_id']==r['id'] and run['state'] in {'LAUNCHING','RUNNING','UNKNOWN'}:
    observed=external.observe(run['claim_token'],'ABSENT',detail='Refresh requested by user; exact cloud TPU VM is NOT_FOUND and request is SUSPENDED.')
    record({'action':'claim-absence','resource':r['id'],'state':observed['state']})
for r in rows:
 parent,node,qrpath=paths(r);result={'resource':r['id'],'name':r['tpu_name']};qrow=db.queue(r['queue_name']);stopped=False
 try:
  cfg=load_queue(qrow['config_path']);CloudRuntime(cfg).validate_bucket_region();q=absence(r)
  for run in external.rows():
   if run['resource_id']!=r['id'] or run['state'] not in {'LAUNCHING','RUNNING','UNKNOWN'}:continue
   if run['absent_since'] is None:raise RuntimeError('External absence evidence reset; ownership unresolved')
   delay=max(0,30-(time.time()-run['absent_since']))
   if delay:time.sleep(delay)
   absence(r);observed=external.observe(run['claim_token'],'ABSENT',detail='Second exact cloud TPU NOT_FOUND observation; terminal request; old placement confirmed lost before capacity refresh.')
   if observed['state']!='LOST':raise RuntimeError('External claim not yet safely fenced')
   record({'action':'claim-fenced','resource':r['id'],'state':'LOST'})
  pid=qrow['supervisor_pid'];cmd=pathlib.Path(f'/proc/{pid}/cmdline').read_text()
  if '--adopt-existing' not in cmd or qrow['config_path'] not in cmd:raise RuntimeError('Supervisor identity or preservation mode changed')
  os.kill(pid,signal.SIGTERM);deadline=time.monotonic()+150
  while queue_is_running(r['queue_name']) and time.monotonic()<deadline:time.sleep(1)
  if queue_is_running(r['queue_name']):raise RuntimeError('Monitor did not stop')
  stopped=True
  q=absence(r)
  vm=api('GET',node)
  if vm is not None:
   if vm.get('state') not in {'PREEMPTED','TERMINATED','STOPPED','SUSPENDED'}:raise RuntimeError('TPU state changed before deletion')
   wait(api('DELETE',node))
  if api('GET',node) is not None:raise RuntimeError('VM deletion not confirmed')
  if q:wait(api('DELETE',qrpath,params={'force':'false','requestId':str(uuid.uuid5(uuid.NAMESPACE_URL,qrpath+'/refresh-europe-extra-delete-20260914'))}))
  if api('GET',node) is not None or api('GET',qrpath) is not None:raise RuntimeError('Resource absence not confirmed after deletion')
  db.recover_active_resource(r['id'],'User-authorized capacity refresh after fresh cloud absence; external claim fenced where applicable.')
  body={'spot':{},'tpu':{'nodeSpec':[{'parent':parent,'nodeId':r['tpu_name'],'node':{'acceleratorType':r['tpu']['accelerator'],'runtimeVersion':r['tpu']['runtime_version'],'networkConfig':{'network':'default','enableExternalIps':True}}}]}}
  wait(api('POST',parent+'/queuedResources',params={'queuedResourceId':r['tpu_name'],'requestId':str(uuid.uuid5(uuid.NAMESPACE_URL,qrpath+'/refresh-europe-extra-create-20260914'))},json=body))
  actual=api('GET',qrpath);state=actual.get('state',{}).get('state') if actual else None
  if state not in {'ACCEPTED','WAITING_FOR_RESOURCES','PROVISIONING','ACTIVE'}:raise RuntimeError('Replacement not accepted: '+str(state))
  db.update_resource(r['id'],'PROVISIONING');result.update(outcome='refreshed',cloud_state=state)
 except Exception as e:result.update(outcome='blocked',error=str(e))
 finally:
  if stopped:
   try:start_queue(qrow['config_path'],database=db,adopt_existing=True);result['monitor']='restarted'
   except Exception as e:result['monitor_error']=str(e)
 record(result)
