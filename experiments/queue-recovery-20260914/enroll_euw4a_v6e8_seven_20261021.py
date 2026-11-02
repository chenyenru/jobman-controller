import json,pathlib,fcntl,os,time
from jobman.database import Database
from jobman.config import load_queue
root=pathlib.Path('/home/rebecca/queue-recovery-20260914');db=Database();name='europe-west4-a-v6e8-seven-20261021'
q=db.queue(name)
if not q or q['status']!='RUNNING':raise RuntimeError('Queue missing or not RUNNING')
cfg=load_queue(q['config_path']);rs=db.resources(name)
assert len(rs)==7,len(rs)
with (root/'recovery-targets-edit.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 p=root/'all-ongoing-recovery-targets.json';m=json.loads(p.read_text())
 for r in rs:m['targets'][r['id']]={'name':r['tpu_name'],'queue':name,'tpu':cfg.config.tpu.model_dump(),'source':'user-requested-euw4a-v6e8-seven-20261021-base-sampling','concurrent_recovery':True,'replacement_recovery':True}
 m['updated_at']=time.time();tmp=p.with_suffix('.json.new')
 with tmp.open('w') as f:json.dump(m,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
 print('Enrolled europe-west4-a v6e-8 x7; recovery targets:',len(m['targets']))
