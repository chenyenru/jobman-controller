import json,pathlib,fcntl,os,time
from jobman.database import Database
from jobman.config import load_queue
root=pathlib.Path('/home/rebecca/queue-recovery-20260914');db=Database();name='us-central1-b-v6e16-extra-20260915'
q=db.queue(name)
if not q:raise RuntimeError('Submit and start preservation monitor first')
cmd=pathlib.Path('/proc/'+str(q['supervisor_pid'])+'/cmdline').read_text()
if '--adopt-existing' not in cmd or q['config_path'] not in cmd:raise RuntimeError('Preservation monitor not running')
cfg=load_queue(q['config_path']);rs=db.resources(name)
assert len(rs)==1
with (root/'recovery-targets-edit.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 p=root/'all-ongoing-recovery-targets.json';m=json.loads(p.read_text())
 for r in rs:m['targets'][r['id']]={'name':r['tpu_name'],'queue':name,'tpu':cfg.config.tpu.model_dump(),'source':'explicit-user-central1-v6e16-20260915'}
 m['updated_at']=time.time();tmp=p.with_suffix('.json.new')
 with tmp.open('w') as f:json.dump(m,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
 print('Enrolled v6e-16; recovery targets:',len(m['targets']))
