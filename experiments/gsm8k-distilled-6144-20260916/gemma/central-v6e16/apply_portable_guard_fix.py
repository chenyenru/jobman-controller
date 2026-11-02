import sys,json,hashlib,base64,shlex,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
C=Path(__file__).resolve().parent;sys.path.insert(0,str(C.parent));from central16_transport import for_claim
REMOTE=r'''
import sys,json,pathlib,hashlib,base64,fcntl,os
q=json.load(sys.stdin);root=pathlib.Path(q['root'])
import subprocess
unit='gemma4-cot6144-central-v6e16-smoke-r5-'+q['run'][:8]+'-w'+str(q['worker'])
state=subprocess.check_output(['systemctl','show',unit,'--property=ActiveState','--value'],text=True).strip()
assert state in ('inactive','failed'),state
subprocess.run([sys.executable,str(root/'device_guard.py')],check=True,stdout=sys.stderr)
with (root/'worker-launch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 path=root/'run_train.py';raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==q['old_sha']
 manifest=json.loads((root/'payload-manifest.json').read_text());assert manifest['files']['run_train.py']['sha256']==q['old_sha']
 backup=root/'run_train.before-portable-guard-fix.py'
 if not backup.exists():backup.write_bytes(raw)
 assert backup.read_bytes()==raw
 replacement=base64.b64decode(q['payload']);assert hashlib.sha256(replacement).hexdigest()==q['new_sha']
 tmp=root/'run_train.fix.tmp';tmp.write_bytes(replacement);tmp.replace(path)
 manifest['files']['run_train.py']={'sha256':q['new_sha'],'bytes':len(replacement)}
 tmp=root/'payload-manifest.fix.tmp';tmp.write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n');tmp.replace(root/'payload-manifest.json')
print(json.dumps({'worker':q['worker'],'run_id':q['run'],'sha256':q['new_sha']}))
'''
def main():
 a=json.loads((C/'claim.json').read_text());fix=json.loads((C/'portable-guard-fix.json').read_text());raw=(C/'run_train.py').read_bytes()
 def one(w):
  t=for_claim(a['run_id'],w);q=dict(root=str(C),worker=w,run=a['run_id'],old_sha=fix['old_sha256'],new_sha=fix['new_sha256'],payload=base64.b64encode(raw).decode());result=json.loads(t.ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps(q),timeout=90))
  p=C/f'training-stage-worker-{w}.json';receipt=json.loads(p.read_text());assert receipt['run_id']==a['run_id'];receipt['files']['run_train.py']={'sha256':fix['new_sha256'],'bytes':len(raw)};receipt['config_fix_at']=time.time();p.write_text(json.dumps(receipt,indent=2)+'\n');print('FIX_STAGED',w,flush=True)
 with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(one,range(4)))
if __name__=='__main__':main()
