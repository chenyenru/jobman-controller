import sys,json,hashlib,base64,shlex,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
C=Path(__file__).resolve().parent;S=C.parent;sys.path.insert(0,str(S))
import stage_bootstrap
from transport import for_claim
names=['run_train.py','recipe.json','production_gate.py','production.sh','imported_restore.py','europe-import-receipt.json','resume_guard.py','multisteps_accumulator.py','chat_template.jinja','central_checkpoint.py','tracked_entry.py']
files={n:(C/n).read_bytes() for n in names}
for p in (S/'data').rglob('*'):
 if p.is_file():files[str(p.relative_to(S))]=p.read_bytes()
files['device_guard.py']=(C/'runtime-setup/device_guard.py').read_bytes()
manifest={n:hashlib.sha256(raw).hexdigest() for n,raw in files.items()};files['payload-manifest.json']=json.dumps(manifest,sort_keys=True).encode()
remote=stage_bootstrap.REMOTE.replace(str(S),str(C));a=remote.index('allowed=');b=remote.index('\nif q',a);remote=remote[:a]+'allowed='+repr(set(files))+remote[b:]
claim=json.loads((C/'claim.json').read_text())
def one(w):
 t=for_claim(claim['run_id'],w)
 for name,raw in files.items():
  got=json.loads(t.ssh('python3 -c '+shlex.quote(remote),input=json.dumps(dict(name=name,payload=base64.b64encode(raw).decode(),sha256=hashlib.sha256(raw).hexdigest())),timeout=600));assert got['sha256']==hashlib.sha256(raw).hexdigest()
 (C/f'training-staged-{w}.json').write_text(json.dumps(dict(worker=w,run_id=claim['run_id'],node_id=t.binding['node_id'],files=manifest,at=time.time())))
 print('TRAINING_STAGED',w,flush=True)
with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(one,range(4)))
