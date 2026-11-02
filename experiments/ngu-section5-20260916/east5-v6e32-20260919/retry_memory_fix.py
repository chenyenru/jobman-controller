from ops import *
from concurrent.futures import ThreadPoolExecutor
from jobman.external import ExternalRuns
import hashlib
state=json.loads((ROOT/'monitor-state.json').read_text());assert state['launch_attempt']==2 and state['failures']==3

def check(w):
 code="import pathlib,json,subprocess;r=pathlib.Path("+repr(str(ROOT))+");d=[f'/dev/vfio/{i}' for i in range(4)];assert all(pathlib.Path(p).is_char_device() for p in d);p=subprocess.run(['sudo','-n','fuser',*d],capture_output=True,text=True);assert p.returncode==1 and not p.stdout.strip() and not p.stderr.strip(),'Devices not verified idle';print('IDLE')"
 assert ssh('python3 -c '+shlex.quote(code),worker=w).strip()=='IDLE'
 unit='ngu-qwen-multihost-dfcb7853-r2-w'+str(w)+'.service'
 ssh('if [ "$(systemctl show -p LoadState --value '+unit+')" != not-found ]; then sudo -n systemctl stop '+unit+'; fi',worker=w)
with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(check,range(8)))
ssh('if [ "$(systemctl show -p LoadState --value ngu-qwen-coordinator-dfcb7853-r2.service)" != not-found ]; then sudo -n systemctl stop ngu-qwen-coordinator-dfcb7853-r2.service; fi')
store=ExternalRuns(Database());claim=json.loads((ROOT/'claim.json').read_text());row=next(r for r in store.rows(EID) if r['run_id']==claim['run_id']);detail=json.loads(row.get('detail') or '{}');detail.update(phase='AUTHORIZED_MEMORY_FIX_RETRY',retry_authorization='User: yes retry; one additional attempt with prepared fused/donated optimizer fix',active_launch_attempt=3,recovery_failures_without_progress=3,adapter_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['update.py','broker.py']})
store.observe(claim['claim_token'],'RUNNING',detail=json.dumps(detail))
state.update(launch_attempt=3,phase='AUTHORIZED_MEMORY_FIX_RETRY',retry_authorization=detail['retry_authorization']);(ROOT/'monitor-state.json').write_text(json.dumps(state,indent=2))
subprocess.run([sys.executable,str(ROOT/'launch.py'),'3'],check=True)
print('Launched authorized memory fix on all eight workers',flush=True)
