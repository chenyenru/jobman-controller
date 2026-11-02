from ops import *
import base64,hashlib,concurrent.futures,netrc
BASE=ROOT.parent;S=BASE/'sync-grpo/replacement-staging'
files={str(ROOT/n):(ROOT/n).read_bytes() for n in ['topology.py','hf_bridge.py','ensure_handoff_storage.py','local_checkpoint_writer.py','checkpoint_policy.py','common.py','claim.json','protocol.json','generate.py','update.py','objective.py','agent.py','broker.py','imported.json']}
for n in ['score.py','score_batch.py','chat-template.jinja','upstream/open_instruct/math_utils.py','upstream/open_instruct/logger_utils.py']:files[str(BASE/n)]=(BASE/n).read_bytes()
for f in json.loads((S/'assets.json').read_text())['files']:
 raw=(S/'assets'/f['path']).read_bytes();assert hashlib.sha256(raw).hexdigest()==f['sha256'];files[str(BASE/f['path'])]=raw
raw_auth=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai');assert raw_auth
files['/home/rebecca/.netrc']=('machine api.wandb.ai\n login '+raw_auth[0]+'\n password '+raw_auth[2]+'\n').encode()
request={n:dict(payload=base64.b64encode(v).decode(),sha256=hashlib.sha256(v).hexdigest()) for n,v in files.items()}
code="""
import json,sys,pathlib,base64,hashlib,os
q=json.load(sys.stdin)
for name,item in q.items():
 p=pathlib.Path(name);assert str(p).startswith('/home/rebecca/') and p.resolve()==p
 raw=base64.b64decode(item['payload']);assert hashlib.sha256(raw).hexdigest()==item['sha256']
 if p.exists() and p.read_bytes()==raw:continue
 if p.name=='.netrc' and p.exists():
  import netrc
  assert netrc.netrc(str(p)).authenticators('api.wandb.ai');continue
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.staging');tmp.write_bytes(raw);os.chmod(tmp,0o600);tmp.replace(p)
print('STAGED',len(q))
"""
def one(w):print(w,ssh('python3 -c '+shlex.quote(code),worker=w,input=json.dumps(request),timeout=300),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:list(pool.map(one,range(WORKERS)))
(ROOT/'workload-stage.json').write_text(json.dumps({'at':time.time(),'workers':WORKERS,'hashes':{n:r['sha256'] for n,r in request.items() if not n.endswith('.netrc')}},indent=2))
