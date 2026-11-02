import sys,json,hashlib,shlex,base64,netrc
from pathlib import Path
R=Path(__file__).parent;S=R.parent;sys.path.insert(0,str(S));import stage_bootstrap
from transport import for_claim
c=json.loads((R/'claim.json').read_text());t=for_claim(c['run_id'])
files={n:(R/n).read_bytes() for n in ['run_train.py','resume_guard.py','imported_restore.py','central_checkpoint.py','recipe.json','chat_template.jinja','multisteps_accumulator.py','tracked_entry.py','argv.json','smoke.sh','resolve_config.py']}
for p in (S/'data').rglob('*'):
 if p.is_file():files[str(p.relative_to(S))]=p.read_bytes()
files['device_guard.py']=(R/'runtime-setup/device_guard.py').read_bytes()
manifest={n:hashlib.sha256(raw).hexdigest() for n,raw in files.items()}
files['payload-manifest.json']=(json.dumps(manifest,indent=2)+'\n').encode()
remote=stage_bootstrap.REMOTE.replace(str(S),str(R));a=remote.index('allowed=');b=remote.index('\nif q',a);remote=remote[:a]+'allowed='+repr(set(files))+remote[b:]
for n,raw in files.items():t.ssh('python3 -c '+shlex.quote(remote),input=json.dumps(dict(name=n,payload=base64.b64encode(raw).decode(),sha256=hashlib.sha256(raw).hexdigest())),timeout=600)
# Only the W&B login needed for this explicitly approved training destination.
auth=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai');assert auth
code="""import json,sys,pathlib,os,netrc
q=json.load(sys.stdin);p=pathlib.Path('/home/rebecca/.netrc')
assert not p.is_symlink()
if p.exists():
 a=netrc.netrc(str(p)).authenticators('api.wandb.ai');assert a and a[0]==q['login'] and a[2]==q['password']
else:
 fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
 with os.fdopen(fd,'w') as f:f.write('machine api.wandb.ai\\n login '+q['login']+'\\n password '+q['password']+'\\n')
print('WANDB_LOGIN_READY')
"""
t.ssh('python3 -c '+shlex.quote(code),input=json.dumps(dict(login=auth[0],password=auth[2])),timeout=60)
(R/'training-staged.json').write_text(json.dumps(dict(run_id=c['run_id'],files=manifest),indent=2)+'\n');print('TRAINING_PAYLOAD_STAGED')
