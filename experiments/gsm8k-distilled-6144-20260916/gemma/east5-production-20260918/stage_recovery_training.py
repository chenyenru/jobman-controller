"""Stage immutable central SFT smoke sources/data on the existing eight-worker claim."""
import sys,json,hashlib,base64,shlex,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent;S=ROOT.parent;sys.path.insert(0,str(S))
from transport import for_claim
import stage_bootstrap

def main():
 claim=json.loads((ROOT/'claim.json').read_text());run=claim['run_id']
 files={n:(ROOT/n).read_bytes() for n in ['run_train.py','hf_restore.py','central_checkpoint.py','recipe.json','recovery-lineage.json','step2-recovery-receipt.json','restore-receipt.json','input_sharding.py','production.sh']}
 for n in ['resume_guard.py','native_restore.py','multisteps_accumulator.py','chat_template.jinja','check_prerequisites.py']:files[n]=(S/n).read_bytes()
 for p in (S/'data').rglob('*'):
  if p.is_file():files[str(p.relative_to(S))]=p.read_bytes()
 files['device_guard.py']=(ROOT/'runtime-setup/device_guard.py').read_bytes()
 files['tracked_entry.py']=Path('/home/rebecca/grpo-gsm8k-20260912/tracked_entry.py').read_bytes()
 manifest={n:dict(sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)) for n,raw in files.items()}
 files['payload-manifest.json']=(json.dumps({'files':manifest},sort_keys=True,indent=2)+'\n').encode()
 remote=stage_bootstrap.REMOTE.replace(str(S),str(ROOT));start=remote.index('allowed=');end=remote.index('\nif q',start);remote=remote[:start]+'allowed='+repr(set(files))+remote[end:]
 def one(w):
  t=for_claim(run,w)
  if t.binding['node_id']!=claim['node_id']:raise ValueError('Physical node changed')
  for n,raw in files.items():
   q=dict(name=n,payload=base64.b64encode(raw).decode(),sha256=hashlib.sha256(raw).hexdigest())
   got=json.loads(t.ssh('python3 -c '+shlex.quote(remote),input=json.dumps(q),timeout=600));assert got['sha256']==q['sha256']
  receipt=dict(at=time.time(),worker=w,node_id=t.binding['node_id'],run_id=run,files=manifest,state='TRAINING_PAYLOAD_STAGED_NOT_DISPATCHED');(ROOT/f'training-stage-worker-{w}.json').write_text(json.dumps(receipt,indent=2)+'\n');print('STAGED',w,flush=True)
 with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(one,range(8)))
if __name__=='__main__':main()
