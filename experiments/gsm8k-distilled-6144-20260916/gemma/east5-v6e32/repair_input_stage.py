import json,sys,hashlib,base64,shlex
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
C=Path(__file__).parent;sys.path.insert(0,str(C));from transport import for_claim
A=json.loads((C/'claim.json').read_text());JOB='gemma4-cot6144-east5-v6e32-fresh-smoke-r1'
REMOTE=r'''
import json,sys,base64,hashlib,subprocess,fcntl
from pathlib import Path
q=json.load(sys.stdin);root=Path(q['root'])
x=subprocess.run(['systemctl','is-active',q['unit']],capture_output=True,text=True)
assert x.stdout.strip() not in ('active','activating','deactivating')
with (root/'worker-launch.lock').open('a') as f:
 fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for n,v in q['changes'].items():
  p=root/n;assert p.resolve()==p
  data=p.read_bytes();new=base64.b64decode(v['new']) if v.get('new') else None
  if new is not None and data==new:continue
  assert hashlib.sha256(data).hexdigest()==v['old'],n
  backup=root/(n+'.failed-fresh-r1')
  if backup.exists():assert backup.read_bytes()==data
  else:backup.write_bytes(data)
  if new is None:p.unlink()
  else:p.write_bytes(new)
print('EXACT_REPAIR_STAGED')
'''
def one(w):
 old=json.loads((C/f'training-stage-worker-{w}.json').read_text());extra=json.loads((C/f'preflight-worker-{w}.json').read_text())['extra_hashes'];changes={}
 for n in ['run_train.py','fresh_smoke.sh','resolve_fresh.py']:
  expected=old['files'][n]['sha256'] if n in old['files'] else extra[n];changes[n]={'old':expected,'new':base64.b64encode((C/n).read_bytes()).decode()}
 raw=(json.dumps({'files':old['files']},sort_keys=True,indent=2)+'\n').encode();changes['payload-manifest.json']={'old':hashlib.sha256(raw).hexdigest()}
 q={'root':str(C),'unit':JOB+'-'+A['run_id'][:8]+'-w'+str(w),'changes':changes}
 print(w,for_claim(A['run_id'],w).ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps(q),timeout=90).strip(),flush=True)
with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(one,range(8)))
