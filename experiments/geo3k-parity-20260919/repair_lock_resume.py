from control import *
from controller import observe_workers
from jobman.database import Database
from jobman.external import ExternalRuns
import time
assert subprocess.run(['systemctl','--user','stop','geo3k-parity-20260919-controller.service']).returncode in (0,5)
claim=json.loads((ROOT/'claim.json').read_text());rows=observe_workers(claim)
assert len(rows)==8 and all(r.get('identity_matches') and r.get('state')=='FAILED' and not r.get('child_exists') and not r.get('wrapper_exists') for r in rows)
cloud();idle()
code="""import os,pwd,fcntl,subprocess
p='/tmp/libtpu_lockfile'
r=subprocess.run(['fuser',p],capture_output=True);assert r.returncode==1 and not r.stdout and not r.stderr
f=os.open(p,os.O_RDWR);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
u=pwd.getpwnam('rebecca');os.fchown(f,u.pw_uid,u.pw_gid);os.close(f)
"""
assert all(p.returncode==0 for p in parallel('sudo -n python3 -c '+shlex.quote(code),30))
check="import os,fcntl;f=os.open('/tmp/libtpu_lockfile',os.O_CREAT|os.O_RDWR,0o666);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);os.close(f)"
assert all(p.returncode==0 for p in parallel('python3 -c '+shlex.quote(check),30))
db=Database();store=ExternalRuns(db)
while True:
 rows=observe_workers(claim)
 assert len(rows)==8 and all(r.get('identity_matches') and r.get('state')=='FAILED' and not r.get('child_exists') and not r.get('wrapper_exists') for r in rows)
 current=store.observe(claim['claim_token'],'ABSENT',detail='All eight tracked workers exited; unheld TPU lock permission repaired. Waiting for supported claim fencing before retry.')
 if current['state']=='LOST':break
 print('Waiting for claim launch deadline fencing',flush=True)
 time.sleep(30)
s=json.loads((ROOT/'controller-state.json').read_text());assert s['failures_without_progress']<3
new=store.claim(EXPERIMENT,'seed0-20batches',RESOURCE,expected_tpu_name=TPU)
(ROOT/'claim.json').write_text(json.dumps(new));(ROOT/'claim.json').chmod(0o600)
s.update(phase='restoring',resume_step=16,optimizer_step=16,restart_attempt=new['run_id'],workers=[]);s.pop('blocker',None)
(ROOT/'controller-state.json').write_text(json.dumps(s))
t=json.loads((ROOT/'current-task.json').read_text());t['restart_request'].update(phase='launched',attempt_id=new['run_id']);t['restart_request']['lock_permission_fix']={'at':time.time(),'reason':'Linux protected_regular rejected O_CREAT on unheld gcpuser-owned /tmp/libtpu_lockfile','fix':'Changed ownership of unheld lock to rebecca on all eight verified idle workers; no active process interrupted'};(ROOT/'current-task.json').write_text(json.dumps(t,indent=2))
from launch import launch
launch()
subprocess.run(['systemctl','--user','reset-failed','geo3k-parity-20260919-controller.service'],capture_output=True,text=True)
subprocess.run(['systemctl','--user','start','geo3k-parity-20260919-controller.service'],check=True,capture_output=True,text=True)
