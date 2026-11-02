import json,pathlib,fcntl,time,os,signal,hashlib
from jobman.service import relaunch_terminal_slot,start_queue,queue_is_running
from jobman.database import Database
from jobman.cloud import CloudRuntime
original_run=CloudRuntime._run
def async_run(self,command,**kwargs):
 if 'queued-resources' in command and 'create' in command:command=[*command,'--async']
 return original_run(self,command,**kwargs)
CloudRuntime._run=async_run
root=pathlib.Path('/home/rebecca/queue-recovery-20260914')
lock=(root/'restore.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX)
db=Database(); groups={}
for r in json.loads((root/'inspection.json').read_text()):
 if r.get('cloud',[None,None])[1] in ['FAILED','SUSPENDED']:groups.setdefault(r['queue_name'],[]).append(r)
for queue,rows in groups.items():
 q=db.queue(queue); stopped=False
 try:
  pid=q['supervisor_pid'];cmd=pathlib.Path(f'/proc/{pid}/cmdline').read_text()
  if '--adopt-existing' not in cmd or q['config_path'] not in cmd:raise ValueError('Supervisor identity or preservation mode changed')
  os.kill(pid,signal.SIGTERM)
  deadline=time.monotonic()+150
  while queue_is_running(queue) and time.monotonic()<deadline:time.sleep(1)
  if queue_is_running(queue):raise ValueError('Preservation supervisor did not stop within 150 seconds')
  stopped=True
  for r in rows:
   result={'id':r['id'],'at':time.time(),'old_name':r['tpu_name']}
   try:
    new=r['tpu_name'][:49]+'-r0914-'+hashlib.sha256(r['id'].encode()).hexdigest()[:6]
    print('RELAUNCHING',r['id'],flush=True)
    old,replacement,jobs=relaunch_terminal_slot(queue,r['slot'],new,database=db)
    result.update(outcome='requested',name=replacement,released_jobs=jobs)
   except Exception as e:result.update(outcome='blocked',error=str(e))
   with (root/'terminal-results.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
   print(json.dumps(result),flush=True)
 except Exception as e:print(json.dumps({'queue':queue,'outcome':'blocked','error':str(e)}),flush=True)
 finally:
  if stopped:
   try:start_queue(q['config_path'],database=db,adopt_existing=True);print('MONITOR_RESTARTED',queue,flush=True)
   except Exception as e:print('MONITOR_RESTART_FAILED',queue,str(e),flush=True)
