import json,sys,shlex,time,hashlib,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from transport import for_claim
C=Path(__file__).parent
c=json.loads((C/'claim.json').read_text())
names=['run_train.py','production_gate.py','cadence_restore.py','production.sh']
ts=[for_claim(c['run_id'],w) for w in range(4)]
def parallel(fn):
 with ThreadPoolExecutor(max_workers=4) as p:return list(p.map(fn,range(4)))
# Stage reviewable source changes only. Running Python already loaded its modules.
code='''import sys,json,pathlib,hashlib,os
q=json.load(sys.stdin);r=pathlib.Path(q['root']);b=r/'before-cadence-change';b.mkdir(exist_ok=True)
for n,s in q['files'].items():
 p=r/n
 if p.exists() and not (b/n).exists():(b/n).write_bytes(p.read_bytes())
 t=p.with_suffix(p.suffix+'.cadence-tmp');t.write_text(s);os.replace(t,p)
m=json.loads((r/'payload-manifest.json').read_text())
for n in q['files']:m[n]=hashlib.sha256((r/n).read_bytes()).hexdigest()
(r/'payload-manifest.json').write_text(json.dumps(m,indent=2))
print('staged')
'''
q=json.dumps(dict(root=str(C),files={n:(C/n).read_text() for n in names}))
print(parallel(lambda w:ts[w].ssh('python3 -c '+shlex.quote(code),input=q,timeout=60)),flush=True)
# Stop only the exact units launched for this experiment.
print(parallel(lambda w:ts[w].ssh('sudo -n systemctl stop gemma-sft-europe16-'+c['run_id'][:12]+'-cadence-w'+str(w),timeout=120)),flush=True)
subprocess.run(['/home/rebecca/.venvs/jobman-v4/bin/python','/tmp/probe-sft-checkpoint.py'],check=True)
r=json.loads((C/'cadence-resume-candidate.json').read_text());assert 0<r['checkpoint_step']<233
(C/'cadence-resume-receipt.json').write_text(json.dumps(r,indent=2)+'\n')
# Reuse the reviewed exact-worker dispatcher without its first-launch-only marker.
import dispatch_production as d
remote=d.REMOTE
remote=remote.replace("COT_EXPECTED_RESTORE_STEP='1'", "COT_EXPECTED_RESTORE_STEP=str(q['step'])")
remote=remote.replace("str(r/'europe-import-receipt.json')", "str(r/'cadence-resume-receipt.json')")
remote=remote.replace("WANDB_MODE='online'", "WANDB_MODE='online',WANDB_RESUME='allow'")
remote=remote.replace("marker=r/'production-dispatched.json'", "marker=r/'cadence80-dispatched.json'")
remote=remote.replace("unit='gemma-sft-europe16-'+q['run'][:12]+'-w'+str(q['worker'])", "unit='gemma-sft-europe16-'+q['run'][:12]+'-cadence80-w'+str(q['worker'])")
remote=remote.replace("lock=(r/'production-launch.lock')", "(r/'cadence-resume-receipt.json').write_text(json.dumps(q['receipt']))\nlock=(r/'production-launch.lock')")
import netrc
a=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai');assert a
started=time.time()
def launch(w):
 q=dict(root=str(C),run=c['run_id'],worker=w,job=d.JOB,tpu=c['identity']['tpu_name'],login=a[0],password=a[2],step=r['checkpoint_step'],receipt=r)
 result=ts[w].ssh('python3 -c '+shlex.quote(remote),input=json.dumps(q),timeout=120)
 print('RESTARTED',w,result,flush=True)
parallel(launch)
record=dict(checkpoint_period=80,save_checkpoint_on_completion=True,restore_step=r['checkpoint_step'],started_at=started,checkpoint_uri=r['checkpoint_dir'],future_storage='writable durable recovery tier with less frequent same-region bucket uploads')
(C/'cadence80-change.json').write_text(json.dumps(record,indent=2)+'\n')
from jobman.database import Database
from jobman.external import ExternalRuns
s=ExternalRuns(Database());row=next(x for x in s.rows() if x['run_id']==c['run_id']);detail=json.loads(row['detail'] or '{}');detail.update(phase='RESTORING',checkpoint_cadence=record)
s.observe(row['claim_token'],'RUNNING',detail=json.dumps(detail))
print('Cadence restart dispatched at step',r['checkpoint_step'])
