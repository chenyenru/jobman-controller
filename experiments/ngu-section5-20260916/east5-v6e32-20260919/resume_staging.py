"""Resume an existing claimed attempt after a diagnosed staging fix; no new claim."""
from ops import *
from concurrent.futures import ThreadPoolExecutor
from jobman.external import ExternalRuns
import fcntl
lock=(ROOT/'capacity-recovery.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
claim=json.loads((ROOT/'claim.json').read_text());receipt=json.loads((ROOT/'hf-recovery.json').read_text())
store=ExternalRuns(Database());row=next(x for x in store.rows(EID) if x['run_id']==claim['run_id'])
assert row['state'] in {'LAUNCHING','RUNNING','UNKNOWN'}
identity,node,aliases=binding();assert identity==claim['identity']
def phase(name,reason=None):
 p=ROOT/'monitor-state.json';s=json.loads(p.read_text());s.update(phase=name,reason=reason,at=time.time());t=p.with_suffix('.tmp');t.write_text(json.dumps(s,indent=2));t.replace(p)
 d=json.loads(row.get('detail') or '{}');d.update(phase=name,reason=reason,restore_step=receipt['step'],storage_fix='streamed tar, pinned SHA256, atomic promotion, one-copy space budget');store.observe(claim['claim_token'],'UNKNOWN',detail=json.dumps(d))
def preflight(w):
 code="import json,pathlib,subprocess,shutil;r=pathlib.Path("+repr(str(ROOT))+");d=[f'/dev/vfio/{i}' for i in range(4)];p=subprocess.run(['sudo','-n','fuser',*d],capture_output=True);assert p.returncode==1 and not p.stdout and not p.stderr;assert shutil.disk_usage(r).free>="+str(receipt['bytes']+1024**3)+";s=json.loads((r/('installer-worker-"+str(w)+"/setup-status.json')).read_text());assert s['exit_code']==0 and s['run_id']=="+repr(claim['run_id'])+";print('READY_FOR_STREAM_RESTORE')"
 return ssh('python3 -c '+shlex.quote(code),worker=w)
try:
 with ThreadPoolExecutor(max_workers=WORKERS) as pool:list(pool.map(preflight,range(WORKERS)))
 phase('RESTORING_CHECKPOINT')
 def restore(w):
  put(ROOT/'hf_bridge.py',(ROOT/'hf_bridge.py').read_bytes(),worker=w)
  command=shlex.join(['/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5/venv/bin/python','-u',str(ROOT/'hf_bridge.py'),'restore',str(ROOT/'hf-recovery.json'),'--directory',str(ROOT/'hf-checkpoints')])
  return ssh(command+' > '+shlex.quote(str(ROOT/'restore-stream.log'))+' 2>&1',worker=w,timeout=7200)
 with ThreadPoolExecutor(max_workers=WORKERS) as pool:list(pool.map(restore,range(WORKERS)))
 phase('LAUNCHING_AFTER_RESTORE')
 subprocess.run([sys.executable,str(ROOT/'launch.py'),'1'],check=True,timeout=600)
 phase('PREPARING')
 subprocess.run(['systemctl','--user','start','jobman-deepscaler-v6e32-20260919.service'],check=True)
except Exception as exc:
 phase('STAGING_BLOCKED',str(exc)[-1200:]);raise
