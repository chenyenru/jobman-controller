import sys,json,hashlib,base64,shlex
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
C=Path(__file__).resolve().parent;sys.path.insert(0,str(C.parent));from central16_transport import for_claim
REMOTE=r'''
import sys,json,pathlib,hashlib,base64,fcntl,subprocess
q=json.load(sys.stdin);root=pathlib.Path(q['root']);status=json.loads((root/('gemma4-cot6144-central-v6e16-smoke-r7.worker-'+str(q['worker'])+'.status.json')).read_text())
assert status['run_id']==q['run']
unit='gemma4-cot6144-central-v6e16-smoke-r7-'+q['run'][:8]+'-w'+str(q['worker'])
state=subprocess.check_output(['systemctl','show',unit,'--property=ActiveState','--value'],text=True).strip()
assert state in ('failed','inactive'),state
for key in ('child_pid','wrapper_pid'):
 assert not pathlib.Path('/proc/'+str(status[key])).exists(),'Old worker process still exists'

subprocess.run([sys.executable,str(root/'device_guard.py')],check=True,stdout=sys.stderr)
with (root/'worker-launch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 manifest=json.loads((root/'payload-manifest.json').read_text())
 if all(hashlib.sha256((root/name).read_bytes()).hexdigest()==item['new_sha'] and manifest['files'][name]['sha256']==item['new_sha'] for name,item in q['files'].items()):
  print('ALREADY_STAGED_VERIFIED');sys.exit(0)
 for name,item in q['files'].items():
  raw=(root/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==item['old_sha'];assert manifest['files'][name]['sha256']==item['old_sha']
 for name,item in q['files'].items():
  p=root/name;backup=root/(name+'.before-finalization-fix');raw=p.read_bytes()
  if not backup.exists():backup.write_bytes(raw)
  assert backup.read_bytes()==raw
  replacement=base64.b64decode(item['payload']);assert hashlib.sha256(replacement).hexdigest()==item['new_sha']
  tmp=root/(name+'.finalization-fix.tmp');tmp.write_bytes(replacement);tmp.replace(p)
  manifest['files'][name]={'sha256':item['new_sha'],'bytes':len(replacement)}
 tmp=root/'payload-manifest.finalization-fix.tmp';tmp.write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n');tmp.replace(root/'payload-manifest.json')
print('MEMORY_FIX_STAGED')
'''
a=json.loads((C/'claim.json').read_text());files=json.loads((C/'finalization-fix.json').read_text())
for n,r in files.items():r['payload']=base64.b64encode((C/n).read_bytes()).decode()
def one(w):
 print(w,for_claim(a['run_id'],w).ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps(dict(root=str(C),run=a['run_id'],worker=w,files=files)),timeout=90),flush=True)
 p=C/f'training-stage-worker-{w}.json';r=json.loads(p.read_text())
 for n,item in files.items():r['files'][n]={'sha256':item['new_sha'],'bytes':len((C/n).read_bytes())}
 p.write_text(json.dumps(r,indent=2)+'\n')
with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(one,range(4)))
