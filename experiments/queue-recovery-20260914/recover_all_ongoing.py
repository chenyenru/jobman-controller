"""Continuous recovery for the user's explicitly selected ongoing TPU requests."""
import fcntl,hashlib,json,pathlib,requests,subprocess,sys,time
from recover_v6e32 import Recovery,ROOT,Database,load_queue
sys.path.insert(0,str(pathlib.Path.home()/'controller'/'egress'))
import egress_meter
CODE_FILES=['recover_all_ongoing.py','recover_v6e32.py','concurrent_recovery.py','replacement_recovery.py','cloud_preemption_adapter.py']
SUPERVISOR_RESTART_COOLDOWN=120

def code_sha():
 h=hashlib.sha256()
 for name in CODE_FILES:h.update(name.encode()+b'\0'+(ROOT/name).read_bytes())
 return h.hexdigest()[:16]

def supervisor_alive(q):
 try:cmd=pathlib.Path('/proc/'+str(q['supervisor_pid'])+'/cmdline').read_text()
 except OSError:return False
 return '_supervise' in cmd and q['config_path'] in cmd

def restart_supervisor(q):
 # A dead preservation monitor (e.g. after a VM reboot) must not block FAILED
 # recovery forever: restart it in adopt-existing mode, which only adopts slots.
 # The scope keeps a freshly spawned tmux server out of this unit's cgroup.
 with (ROOT/('supervisor-restart-'+q['name']+'.lock')).open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  lock.seek(0);value=lock.read().strip()
  try:last=float(value)
  except ValueError:last=0
  if time.time()-last<SUPERVISOR_RESTART_COOLDOWN:return 'restart-cooldown'
  lock.seek(0);lock.truncate();lock.write(str(time.time()));lock.flush()
  jobman=str(pathlib.Path(sys.executable).with_name('jobman'))
  result=subprocess.run(['systemd-run','--user','--scope','--collect','--quiet',jobman,'queue','start','--adopt-existing',q['config_path']],
                        text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
  print(json.dumps({'queue':q['name'],'at':time.time(),'action':'supervisor-restart','dead_pid':q['supervisor_pid'],'returncode':result.returncode,'output':result.stdout.strip()[-500:]}),flush=True)
  if result.returncode:raise RuntimeError('Queue supervisor restart failed: '+result.stdout.strip()[-300:])
  return 'restarted'

LOCKS=['recover-all-ongoing.lock','submit-europe-extra-v6e8.lock','recover-v6e32.lock','retry-five.lock','submit-five.lock','submit-central1-two.lock','recover-europe.lock','replace-europe-v6e16.lock','refresh-europe-extra.lock','refresh-four.lock','restore.lock']

def validate_target(r,cfg,target):
 expected=target['tpu']
 return r['tpu_name']==target['name'] and r['queue_name']==target['queue'] and cfg.config.tpu.model_dump()==expected and expected['project']=='vision-mix' and expected['spot'] is True

class AllOngoingRecovery(Recovery):
 def api(self,method,path,**kwargs):
  from concurrent_recovery import pace_api
  pace_api()
  try:return super().api(method,path,**kwargs)
  except RuntimeError as exc:
   from concurrent_recovery import quota_cooldown,resource_quota
   if str(exc).startswith('429:') and not resource_quota(exc):
    quota_cooldown()
   raise

 def reserve_api(self):
  # Pace and authenticate before taking the board assignment lock, so the one
  # call made under it (api_reserved) never sleeps or runs gcloud.
  from concurrent_recovery import pace_api
  pace_api();self.refresh_token()

 def api_reserved(self,method,path,**kwargs):
  # Single attempt: a 401 took no effect; the token is refreshed outside the
  # lock on the next pass instead of retrying here.
  r=self.session.request(method,'https://tpu.googleapis.com/v2/'+path,timeout=(5,20),**kwargs)
  if r.status_code==401:self.token_deadline=0
  if r.status_code==404:return None
  if not r.ok:
   from concurrent_recovery import quota_cooldown,resource_quota
   exc=RuntimeError(f'{r.status_code}: {r.text[:1800]}')
   if r.status_code==429 and not resource_quota(exc):quota_cooldown()
   raise exc
  return r.json()

 def save(self):
  from concurrent_recovery import save_slots
  save_slots(self)

 def run(self):
  from concurrent_recovery import supervise
  supervise(self)

 def replace_capacity(self,r,original=None):
  if r['id'] not in self.replacement_enabled and not self.state.get(r['id'],{}).get('replacement'):
   return {'action':'replacement-required','reason':'Replacement rollout not enabled for this slot; original preserved'}
  from replacement_recovery import tick
  return tick(self,r,original)

 def guard(self,r,restart=True):
  q=self.db.queue(r['queue_name'])
  if not supervisor_alive(q):
   # Only a supervisor that crashed while meant to run; never undo a queue stop.
   if q['status'] not in {'RUNNING','STARTING'}:
    raise RuntimeError('Queue '+q['name']+' is '+q['status']+' (deliberate stop); no supervisor restart or replacement')
   # Under the board assignment lock only fence; the restart runs on the next
   # unlocked guard.
   if not restart:raise RuntimeError('Queue supervisor '+str(q['supervisor_pid'])+' died before the board-lock fence; recovery resumes after adoption')
   outcome=restart_supervisor(q)
   raise RuntimeError('Queue supervisor '+str(q['supervisor_pid'])+' was dead ('+outcome+'); recovery resumes after adoption')
  if q['status']!='RUNNING':raise RuntimeError('Queue supervisor '+q['status']+'; recovery resumes after adoption')
  super().guard(r)

 def reconcile_owner(self,r):
  from cloud_preemption_adapter import reconcile_cloud_preemption
  return reconcile_cloud_preemption(self.db,self.api,r)
 STATUS_FILE='recover-all-ongoing-status.json'
 def __init__(self):
  self.db=Database();self.resources=[];self.locks=[];self.code_sha=code_sha()
  for name in LOCKS:
   f=(ROOT/name).open('w');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);self.locks.append(f)
  manifest=json.loads((ROOT/'all-ongoing-recovery-targets.json').read_text());self.TARGET=len(manifest['targets'])
  self.replacement_enabled={rid for rid,t in manifest['targets'].items() if t.get('replacement_recovery')}
  self.concurrent_enabled={rid for rid,t in manifest['targets'].items() if t.get('concurrent_recovery')}
  if not self.TARGET:raise RuntimeError('Empty authorized target set')
  self.state_path=ROOT/'recover-all-ongoing-journal.json'
  self.state=json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
  for rid,target in manifest['targets'].items():
   r=self.db.resource(rid);q=self.db.queue(r['queue_name']);cfg=load_queue(q['config_path'])
   pending=self.state.get(rid,{}).get('replacement',{})
   if pending and r['tpu_name']==pending.get('new') and target['name']==pending.get('old'):
    target=dict(target,name=r['tpu_name'])
   if not validate_target(r,cfg,target):raise RuntimeError('Authorized TPU configuration changed: '+rid)
   self.resources.append({**dict(r),'config_path':q['config_path'],'tpu':cfg.config.tpu.model_dump()})
  # No bucket read here (vis-della makes no GCS calls): Jobman's launch path enforces bucket region, on the TPU on the vis-della branch.
  self.state_path=ROOT/'recover-all-ongoing-journal.json'
  if self.state_path.exists():self.state=json.loads(self.state_path.read_text())
  else:
   self.state={}
   for filename in ['recover-v6e32-journal.json','recover-europe-journal.json']:
    path=ROOT/filename
    if path.exists():
     for rid,entry in json.loads(path.read_text()).items():
      if rid not in manifest['targets']:raise RuntimeError('Old recovery journal has an unselected resource: '+rid)
      if rid in self.state:raise RuntimeError('Duplicate prior recovery ownership: '+rid)
      self.state[rid]=entry
   self.save()
  self.session=requests.Session();self.token_deadline=0
if __name__=='__main__':
 egress_meter.meter_requests('jobman-all-ongoing-recovery/tpu-api')
 AllOngoingRecovery().run()
