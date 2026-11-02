from ops import *
import ops
WORKER=int(sys.argv[1]) if len(sys.argv)>1 else 0
def ssh(command,**kw):return ops.ssh(command,worker=WORKER,**kw)
def put(path,raw):return ops.put(path,raw,worker=WORKER)
import hashlib
S=Path('/home/rebecca/ngu-section5-20260916/sync-grpo/replacement-staging');I=ROOT/('installer-worker-'+str(WORKER));I.mkdir(exist_ok=True)
original=Path('/home/rebecca/eval-autostart-20260916/attempts/qwen-sft-gsm8k-5403051650814008472')
for n in ['replica-deps.txt','maxengine.py','qwen3_5-cache-fixed.py','nnx_decoders-cache-fixed.py']:(I/n).write_bytes((original/n).read_bytes())
for n in ['check-runtime.py','setup-wrapper.py']:(I/n).write_bytes((S/n).read_bytes())
(I/'protocol.json').write_bytes((S.parent/'protocol.json').read_bytes())
claim=json.loads((ROOT/'claim.json').read_text());(I/'setup-identity.json').write_text(json.dumps({'run_id':claim['run_id'],'node_id':claim['node_id'],'boot_id':ssh('cat /proc/sys/kernel/random/boot_id').strip(),'worker':WORKER}))
s=(S/'install-runtime.sh').read_text().replace('S=/home/rebecca/ngu-section5-20260916/sync-grpo/replacement-staging/installer3','S='+str(I))
s=s.replace('/home/rebecca/ngu-section5-20260916/sync-grpo/replacement-staging/python-3.12.14/python/bin/python3.12',str(ROOT/'python-3.12.14/python/bin/python3.12'))
s+='\n"$U" venv --python '+str(ROOT/'python-3.12.14/python/bin/python3.12')+' /home/rebecca/ngu-section5-20260916/scorer-venv\n'
s+='"$U" pip install --python /home/rebecca/ngu-section5-20260916/scorer-venv/bin/python sympy==1.14.0 antlr4-python3-runtime==4.11.0 mpmath==1.3.0\n'
s+='\n\"$U\" pip install --python \"$T/venv/bin/python\" wandb==0.23.1\n'
(I/'install-runtime.sh').write_text(s)
for p in I.iterdir():
 if p.is_file():
  raw=p.read_bytes()
  if p.name=='setup-identity.json':raw=json.dumps({'run_id':claim['run_id'],'node_id':claim['node_id'],'boot_id':ssh('cat /proc/sys/kernel/random/boot_id').strip(),'worker':WORKER}).encode()
  put(p,raw)
archive=ROOT/'python-3.12.14.tar.gz';put(archive,(S/'python-3.12.14.tar.gz').read_bytes())
put(ROOT/'install_interpreter.py',Path('/home/rebecca/gsm8k-distilled-6144-20260916/gemma/install_interpreter.py').read_bytes())
code="import sys,pathlib;sys.path.insert(0,"+repr(str(ROOT))+");from install_interpreter import install;print(install("+repr(str(archive))+","+repr(str(ROOT/'python-3.12.14'))+",'3e7d9ea504d4e1ac310a5a7599ab801a21d65c36f20ee75006e366d61ca0f5e5'))"
print(ssh('python3 -c '+shlex.quote(code),timeout=180),flush=True)
unit='ngu-qwen-v6e32-setup-'+claim['run_id'][:8]
command=['sudo','-n','systemd-run','--collect','--unit='+unit,'--uid=rebecca','--property=RuntimeMaxSec=3600','--property=WorkingDirectory='+str(I),'python3',str(I/'setup-wrapper.py')]
_unit=next(x.split('=',1)[1] for x in command if x.startswith('--unit='))
ssh(shlex.join(['sudo','-n','systemctl','reset-failed',_unit])+' 2>/dev/null || true')
print(ssh(shlex.join(command)),flush=True)
(ROOT/f'setup-dispatch-worker-{WORKER}.json').write_text(json.dumps({'unit':unit,'at':time.time(),'run_id':claim['run_id']}))
