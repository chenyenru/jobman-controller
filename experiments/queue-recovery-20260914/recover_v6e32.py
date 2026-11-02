"""Maintain exactly seven explicitly requested capacity slots; never launch workloads."""
import fcntl,json,pathlib,subprocess,time,uuid,requests,os
from jobman.database import Database
from jobman.config import load_queue
from jobman.cloud import CloudRuntime
ROOT=pathlib.Path('/home/rebecca/queue-recovery-20260914')
QUEUES={'us-east5-v6e32-five-20260914':('us-east5-b',5),'us-central1-b-v6e32-two-20260914':('us-central1-b',2)}
GOOD={'ACCEPTED','WAITING_FOR_RESOURCES','PROVISIONING','ACTIVE'}
TERMINAL={'FAILED','SUSPENDED'}
DEAD_VM={'PREEMPTED','TERMINATED','STOPPED','SUSPENDED'}
INTERVAL=5

def decision(qr,vm,owned):
 if qr in GOOD:return 'monitor'
 if qr not in TERMINAL|{'NOT_FOUND'}:return 'wait'
 if owned:return 'owner-blocked'
 # Preserve the original request/VM until a separately identified replacement
 # is ACTIVE and its handoff has been verified. This legacy same-name loop
 # has no such handoff, so it must never enter either destructive branch.
 if qr in TERMINAL:return 'replacement-required'
 if vm!='NOT_FOUND':return 'wait'
 return 'create'

def atomic(path,data):
 tmp=path.with_suffix(path.suffix+'.tmp')
 with tmp.open('w') as f:json.dump(data,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
 tmp.replace(path)
 fd=os.open(path.parent,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)

class Recovery:
 STATUS_FILE="recover-v6e32-status.json"
 TARGET=7
 def __init__(self):
  self.db=Database();self.resources=[];self.locks=[]
  for name in ['recover-v6e32.lock','retry-five.lock','submit-five.lock','submit-central1-two.lock']:
   f=(ROOT/name).open('w');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);self.locks.append(f)
  for name,(zone,count) in QUEUES.items():
   q=self.db.queue(name);cfg=load_queue(q['config_path'])
   if (cfg.config.tpu.project,cfg.config.tpu.zone,cfg.config.tpu.accelerator,cfg.config.capacity)!=( 'vision-mix',zone,'v6e-32',count):raise RuntimeError('Queue contract changed: '+name)
   CloudRuntime(cfg).validate_bucket_region()
   for r in self.db.resources(name):self.resources.append({**dict(r),'config_path':q['config_path'],'tpu':cfg.config.tpu.model_dump()})
  if len(self.resources)!=7:raise RuntimeError('Expected exactly seven resources')
  self.state_path=ROOT/'recover-v6e32-journal.json';self.state=json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
  self.session=requests.Session();self.token_deadline=0
 def save(self):atomic(self.state_path,self.state)
 def refresh_token(self,force=False):
  if force or time.time()>=self.token_deadline:
   token=subprocess.run(['gcloud','auth','print-access-token'],check=True,capture_output=True,text=True,timeout=60).stdout.strip();self.session.headers['Authorization']='Bearer '+token
   # gcloud returns its cached token, which can already be most of the way through
   # its hour; assuming 3000s of life left 401s blocking every request for ~50 min.
   self.token_deadline=time.time()+600
 def api(self,method,path,**kw):
  self.refresh_token()
  r=self.session.request(method,'https://tpu.googleapis.com/v2/'+path,timeout=(5,20),**kw)
  if r.status_code==401:
   # Rejected at authentication, so nothing took effect: refresh and retry once
   # rather than recording the resource as blocked until the next cycle.
   self.refresh_token(force=True)
   r=self.session.request(method,'https://tpu.googleapis.com/v2/'+path,timeout=(5,20),**kw)
  if r.status_code==404:return None
  if not r.ok:raise RuntimeError(f'{r.status_code}: {r.text[:1800]}')
  return r.json()
 def owners(self,r):
  with self.db.connect() as c:
   ext=c.execute("select run_id from external_runs where resource_id=? and state in ('LAUNCHING','RUNNING','UNKNOWN')",(r['id'],)).fetchall()
   native=c.execute("select id from jobs where current_resource=? and status in ('RUNNING','PREPARING','PROVISIONING')",(r['id'],)).fetchall()
  return bool(ext or native)
 def guard(self,r):
  current=self.db.resource(r['id'])
  if current['tpu_name']!=r['tpu_name']:raise RuntimeError('Resource identity changed; recovery paused')
  q=self.db.queue(r['queue_name']);cmd=pathlib.Path('/proc/'+str(q['supervisor_pid'])+'/cmdline').read_text()
  if '--adopt-existing' not in cmd or q['config_path'] not in cmd:raise RuntimeError('Preservation monitor unavailable; recovery paused')
  if self.owners(r):raise RuntimeError('Workload owner requires adapter recovery; no deletion or relaunch performed')
 def operation(self,e,action,path,**kw):
  if action != 'create':
   raise RuntimeError('Delete-first recovery disabled: an ACTIVE replacement and verified identity handoff are required; this adapter does not implement that handoff')
  e['intent']={'action':action,'path':path,'at':time.time()};self.save()
  op=self.api('POST' if action=='create' else 'DELETE',path,**kw)
  e['operation']=op.get('name') if op else None;e['operation_action']=action
  # Each accepted create gets a fresh idempotency generation for its eventual recovery.
  if action=='create':e['generation']=e.get('generation',0)+1
  e.pop('intent',None);self.save()
  return {'action':action,'operation':e['operation']}
 def tick(self,r):
  e=self.state.setdefault(r['id'],{'generation':0});parent='projects/vision-mix/locations/'+r['tpu']['zone'];qrpath=parent+'/queuedResources/'+r['tpu_name'];nodepath=parent+'/nodes/'+r['tpu_name']
  if e.get('replacement') and hasattr(self,'replace_capacity'):
   return self.replace_capacity(r)
  if e.get('operation'):
   op=self.api('GET',e['operation'])
   if op is None:raise RuntimeError('Saved cloud operation is inaccessible; mutation paused')
   if not op.get('done'):return {'action':'operation-pending','operation':e['operation']}
   if op.get('error'):
    e['last_operation_error']=op['error'];e['operation']=None;self.save();return {'action':'operation-failed','error':e['last_operation_error']}
   e['operation']=None;self.save()
  qr=self.api('GET',qrpath);qs=qr.get('state',{}).get('state') if qr else 'NOT_FOUND'
  if qr:
   # Recover an accepted create whose client died before recording its response.
   if e.get('intent',{}).get('action')=='create':
    e['generation']=e.get('generation',0)+1;e.pop('intent',None);self.save()
   spec=qr.get('tpu',{}).get('nodeSpec',[])
   if len(spec)!=1 or spec[0].get('nodeId')!=r['tpu_name'] or spec[0]['node'].get('acceleratorType')!=r['tpu']['accelerator'] or 'spot' not in qr:raise RuntimeError('Cloud request contract mismatch')
  if qs in GOOD:
   if self.db.resource(r['id'])['status'] in {'ABSENT','ERROR'}:self.db.update_resource(r['id'],'PROVISIONING')
   return {'action':'monitor','cloud_state':qs}
  vm=self.api('GET',nodepath);vs=vm.get('state') if vm else 'NOT_FOUND';action=decision(qs,vs,self.owners(r))
  if action=='owner-blocked':
   if hasattr(self,'reconcile_owner'):return self.reconcile_owner(r)
   raise RuntimeError('Workload owner requires adapter recovery; capacity recovery blocked')
  if action=='wait':return {'action':'wait','cloud_state':qs,'vm_state':vs}
  if action=='replacement-required':
   if hasattr(self,'replace_capacity'):return self.replace_capacity(r,qr)
   return {'action':'replacement-required','cloud_state':qs,'vm_state':vs,
           'reason':'Original preserved. A distinct ACTIVE replacement and verified handoff are required before deletion; same-name recovery cannot provide them.'}
  self.guard(r)
  # Recheck exact state immediately before any destructive request.
  if action=='delete-node':
   fresh=self.api('GET',nodepath)
   if not fresh or fresh.get('state') not in DEAD_VM:return {'action':'state-changed'}
   return self.operation(e,action,nodepath)
  if action=='delete-request':
   fresh=self.api('GET',qrpath)
   if not fresh or fresh.get('state',{}).get('state') not in TERMINAL or self.api('GET',nodepath) is not None:return {'action':'state-changed'}
   return self.operation(e,action,qrpath,params={'force':'false','requestId':str(uuid.uuid5(uuid.NAMESPACE_URL,qrpath+'/permanent-delete/'+str(e['generation'])))})
  if action=='create':
   if self.api('GET',qrpath) is not None or self.api('GET',nodepath) is not None:return {'action':'state-changed'}
   body={'spot':{},'tpu':{'nodeSpec':[{'parent':parent,'nodeId':r['tpu_name'],'node':{'acceleratorType':r['tpu']['accelerator'],'runtimeVersion':r['tpu']['runtime_version'],'networkConfig':{'network':'default','enableExternalIps':True}}}]}}
   return self.operation(e,action,parent+'/queuedResources',params={'queuedResourceId':r['tpu_name'],'requestId':str(uuid.uuid5(uuid.NAMESPACE_URL,qrpath+'/permanent-create/'+str(e['generation'])))},json=body)
 def run(self):
  round_number=0;previous={}
  while True:
   round_number+=1;results={};started=time.time()
   for r in self.resources:
    try:result=self.tick(r)
    except Exception as ex:result={'action':'blocked','error':str(ex)}
    results[r['id']]=result
    if previous.get(r['id'])!=result:print(json.dumps({'resource':r['id'],'at':time.time(),**result}),flush=True)
   previous=results;atomic(ROOT/self.STATUS_FILE,{'status':'running','mode':'continuous-capacity-recovery','round':round_number,'started_at':started,'checked_at':time.time(),'retry_interval_seconds':INTERVAL,'next_round_at':time.time()+INTERVAL,'target':self.TARGET,'resources':results})
   time.sleep(INTERVAL)
if __name__=='__main__':Recovery().run()
