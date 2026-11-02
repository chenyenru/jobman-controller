import json,pathlib,subprocess,requests,time,uuid,fcntl,sqlite3
from jobman.database import Database
from jobman.config import load_queue
from jobman.cloud import CloudRuntime
from jobman.service import register_queue,start_queue
ROOT=pathlib.Path('/home/rebecca/queue-recovery-20260914')
lock=(ROOT/'replace-europe-v6e16.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
queue=load_queue(ROOT/'europe-v6e16.yaml');CloudRuntime(queue).validate_bucket_region()
token=subprocess.run(['gcloud','auth','print-access-token'],check=True,capture_output=True,text=True,timeout=60).stdout.strip();session=requests.Session();session.headers['Authorization']='Bearer '+token
db=Database();parent='projects/vision-mix/locations/europe-west4-a'
def api(method,path,**kw):
 r=session.request(method,'https://tpu.googleapis.com/v2/'+path,timeout=(10,40),**kw)
 if r.status_code==404:return None
 if not r.ok:raise RuntimeError(f'{r.status_code}: {r.text[:1600]}')
 return r.json()
def record(r):
 r['at']=time.time()
 with (ROOT/'europe-v6e16-results.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
 print(json.dumps(r),flush=True)
def wait(op):
 if op is None:return
 record({'action':'operation','name':op.get('name')});deadline=time.monotonic()+300
 while not op.get('done'):
  if time.monotonic()>deadline:raise RuntimeError('Cloud operation remains pending: '+op['name'])
  time.sleep(5);op=api('GET',op['name'])
 if op.get('error'):raise RuntimeError(json.dumps(op['error']))
targets=['rebecca-europe-west4-a-v6e8-machine-1-r0914-eeac71','rebecca-jobman-gemma4-26b-gsm8k-base-eval-v6e8-west4-20260911-1']
for name in targets:
 qpath=parent+'/queuedResources/'+name;npath=parent+'/nodes/'+name
 c=sqlite3.connect('file:/home/rebecca/.local/state/jobman/jobman.db?mode=ro',uri=True);c.row_factory=sqlite3.Row
 rows=list(c.execute('select r.*,q.supervisor_pid from resources r join queues q on q.name=r.queue_name where r.tpu_name=?',(name,)))
 for r in rows:
  cmd=pathlib.Path('/proc/'+str(r['supervisor_pid'])+'/cmdline').read_text()
  if '--adopt-existing' not in cmd:raise RuntimeError('Supervisor not in preservation mode')
  if c.execute("select 1 from external_runs where resource_id=? and state in ('LAUNCHING','RUNNING','UNKNOWN')",(r['id'],)).fetchone():raise RuntimeError('Unresolved external owner for '+name)
  if c.execute("select 1 from jobs where current_resource=? and status in ('PROVISIONING','PREPARING','RUNNING')",(r['id'],)).fetchone():raise RuntimeError('Active native owner for '+name)
 c.close()
 qr=api('GET',qpath);vm=api('GET',npath)
 if qr is not None and qr.get('state',{}).get('state')!='SUSPENDED':raise RuntimeError('Request no longer suspended: '+name)
 if vm is not None and vm.get('state') not in {'PREEMPTED','TERMINATED','STOPPED','SUSPENDED'}:raise RuntimeError('TPU no longer terminal: '+name)
 if vm is not None:wait(api('DELETE',npath))
 if api('GET',npath) is not None:raise RuntimeError('TPU deletion not confirmed')
 if qr is not None:wait(api('DELETE',qpath,params={'force':'false','requestId':str(uuid.uuid5(uuid.NAMESPACE_URL,qpath+'/cleanup-v6e16-20260914'))}))
 if api('GET',qpath) is not None:raise RuntimeError('Request deletion not confirmed')
 for r in rows:db.release_capacity_request(r['id']);db.update_resource(r['id'],'ABSENT')
 record({'action':'delete','name':name,'outcome':'confirmed-absent'})
existing=db.queue(queue.config.name);snapshot=existing['config_path'] if existing else register_queue(db,queue)
resource=db.resources(queue.config.name)[0];name=resource['tpu_name'];qpath=parent+'/queuedResources/'+name
qr=api('GET',qpath)
if qr is None:
 if api('GET',parent+'/nodes/'+name) is not None:raise RuntimeError('New TPU identity already exists')
 body={'spot':{},'tpu':{'nodeSpec':[{'parent':parent,'nodeId':name,'node':{'acceleratorType':'v6e-16','runtimeVersion':'v2-alpha-tpuv6e','networkConfig':{'network':'default','enableExternalIps':True}}}]}}
 wait(api('POST',parent+'/queuedResources',params={'queuedResourceId':name,'requestId':str(uuid.uuid5(uuid.NAMESPACE_URL,qpath+'/create-20260914'))},json=body));qr=api('GET',qpath)
if qr is None or len(qr['tpu']['nodeSpec'])!=1 or qr['tpu']['nodeSpec'][0]['node']['acceleratorType']!='v6e-16' or 'spot' not in qr:raise RuntimeError('Replacement request not verified')
state=qr.get('state',{}).get('state')
if state not in {'ACCEPTED','WAITING_FOR_RESOURCES','PROVISIONING','ACTIVE'}:raise RuntimeError('Replacement state: '+str(state))
db.update_resource(resource['id'],'PROVISIONING');record({'action':'submit','name':name,'outcome':'accepted','cloud_state':state})
start_queue(snapshot,database=db,adopt_existing=True);record({'action':'monitor','queue':queue.config.name,'outcome':'started'})
