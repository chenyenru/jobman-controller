"""One fenced retry of the demonstrated setup step-2 binding error."""
import json,sys,shlex,hashlib,base64
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
C=Path(__file__).resolve().parent;sys.path.insert(0,str(C.parent));from central_transport import for_claim
A=json.loads((C/'claim.json').read_text());old=(C/'runtime-setup/setup_util.py.before-step2').read_bytes();new=(C/'runtime-setup/setup_util.py').read_bytes()
REMOTE=r'''
import json,sys,hashlib,base64,fcntl,subprocess,pathlib,time
q=json.load(sys.stdin);root=pathlib.Path(q['root']);unit='gemma-cot6144-setup-'+q['run']
with (root/'worker-launch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 a=json.loads((root/'saved-attempt.json').read_text());assert a['run_id']==q['run'] and a['restore_step']==2
 state=subprocess.check_output(['systemctl','show',unit,'--property=ActiveState','--value'],text=True).strip();assert state=='failed',state
 log=subprocess.check_output(['sudo','-n','journalctl','-u',unit,'-n','16','--no-pager'],text=True);assert 'Attempt restore phase changed' in log
 marker=root/'step2-setup-retry.json';assert not marker.exists(),'Inspect existing retry'
 p=root/'setup_util.py';assert hashlib.sha256(p.read_bytes()).hexdigest()==q['old']
 raw=base64.b64decode(q['payload']);assert hashlib.sha256(raw).hexdigest()==q['new']
 (root/'setup_util.py.before-step2').write_bytes(p.read_bytes());tmp=root/'setup_util.py.tmp';tmp.write_bytes(raw);tmp.replace(p)
 receipt=dict(run_id=q['run'],worker=q['worker'],at=time.time(),old_sha=q['old'],new_sha=q['new'],state='SETUP_RETRY_MAY_START')
 with marker.open('x') as f:json.dump(receipt,f)
subprocess.run(['sudo','-n','systemctl','start',unit],check=True,timeout=30)
print(json.dumps(receipt))
'''
def one(w):
 q=dict(root=str(C/'runtime-setup'),run=A['run_id'],worker=w,old=hashlib.sha256(old).hexdigest(),new=hashlib.sha256(new).hexdigest(),payload=base64.b64encode(new).decode())
 r=json.loads(for_claim(A['run_id'],w).ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps(q),timeout=90));(C/f'step2-setup-retry-worker-{w}.json').write_text(json.dumps(r,indent=2));print('SETUP_RETRY_DISPATCHED',w,flush=True)
with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(one,range(8)))
