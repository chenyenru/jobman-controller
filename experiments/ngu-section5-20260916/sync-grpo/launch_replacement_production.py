"""Promote this existing claim only after the exact restored smoke and review."""
import base64,hashlib,json,shlex,time
from pathlib import Path
from replacement_transport import for_claim
from replacement_ownership import source
from production_gate import validate
from jobman.board_probe import _topology
R=Path(__file__).parent;a=json.loads((R/'replacement-attempt.json').read_text());t=for_claim(a['run_id'])
read="import json,pathlib;r=pathlib.Path('/home/rebecca/ngu-section5-20260916/sync-grpo');print(json.dumps({n:json.loads((r/n).read_text()) for n in ['replacement-smoke.json','worker-status.json','latest-durable.json','protocol.json'] if (r/n).exists()}))"
snap=json.loads(t.ssh('python3 -c '+shlex.quote(read),timeout=60))
review=json.loads((R/'replacement-monitor/text-review.json').read_text())
approved=validate(snap.get('replacement-smoke.json',{}),snap.get('worker-status.json',{}),snap.get('latest-durable.json',{}),review,a['run_id'],snap['protocol.json']['protocol_hash'])
family,count=_topology(t.binding['identity']['accelerator'],1)
proof=json.loads(t.ssh('sudo -n python3 -c '+shlex.quote(source())+' '+shlex.quote(json.dumps({'index':0,'family':family,'devices_expected':count})),timeout=90))
if not proof.get('device_idle') or proof.get('error') or proof['boot_id']!=a['boot_id']:raise ValueError('Complete all-worker/device idleness required')
raw=(R/'replacement_production_wrapper.py').read_bytes()
q={'run_id':a['run_id'],'proof':proof,'approved':approved,'review':review,'wrapper':base64.b64encode(raw).decode(),'wrapper_sha256':hashlib.sha256(raw).hexdigest(),'gate_code':(R/'production_gate.py').read_text()}
code=r'''
import base64,fcntl,hashlib,json,os,pathlib,subprocess,sys,time
q=json.load(sys.stdin);R=pathlib.Path('/home/rebecca/ngu-section5-20260916/sync-grpo');T='/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5';lock=(R/'replacement-launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if (R/'replacement-production-dispatch.json').exists():raise ValueError('Inspect existing production dispatch; never duplicate')
if time.time()-q['proof']['observed_at']>90 or pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()!=q['proof']['boot_id']:raise ValueError('Expired worker proof')
def load(n):return json.loads((R/n).read_text())
namespace={};exec(q['gate_code'],namespace)
check=namespace['validate'](load('replacement-smoke.json'),load('worker-status.json'),load('latest-durable.json'),q['review'],q['run_id'],load('protocol.json')['protocol_hash'])
if check!=q['approved'] or hashlib.sha256((R/'step-00012/batch.json').read_bytes()).hexdigest()!=check['reviewed_batch_sha256']:raise ValueError('Reviewed evidence changed')
unit=load('replacement-dispatch.json')['unit']
state=subprocess.check_output(['sudo','-n','systemctl','show',unit,'--property=ActiveState','--value'],text=True).strip()
if state not in ['inactive','failed']:raise ValueError('Prior smoke unit still active')
script='from checkpoint_io import manifest;import json;b,m,h=manifest(13,receipt=json.loads('+repr(json.dumps(check['durable']))+'));print(h)'
result=subprocess.run([T+'/venv/bin/python','-c',script],cwd=R,capture_output=True,text=True,check=True,timeout=60)
if result.stdout.strip()!=check['durable']['manifest_sha256']:raise ValueError('Durable manifest changed')
p=subprocess.run(['sudo','-n','fuser',*[f'/dev/vfio/{i}' for i in range(8)]],capture_output=True,text=True)
if p.returncode!=1 or p.stdout.strip() or p.stderr.strip():raise ValueError('Device owner appeared')
raw=base64.b64decode(q['wrapper'],validate=True)
if hashlib.sha256(raw).hexdigest()!=q['wrapper_sha256']:raise ValueError('Wrapper changed')
path=R/'replacement_production_wrapper.py'
if path.exists():
 if path.is_symlink() or path.read_bytes()!=raw:raise ValueError('Existing wrapper differs')
else:
 with path.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
unit='ngu-sync-grpo-replacement-production-'+q['run_id'][:12]
receipt=dict(check,run_id=q['run_id'],unit=unit,at=time.time(),wrapper_sha256=q['wrapper_sha256'])
for name,value in [('production-approved.json',receipt),('replacement-production-dispatch.json',receipt)]:
 with (R/name).open('x') as f:json.dump(value,f);f.flush();os.fsync(f.fileno())
subprocess.run(['sudo','-n','systemd-run','--unit='+unit,'--uid=rebecca','--property=LimitMEMLOCK=infinity','--property=LimitNOFILE=1048576','--property=WorkingDirectory='+str(R),T+'/venv/bin/python','-u',str(path)],capture_output=True,text=True,check=True,timeout=30)
print(json.dumps(receipt))
'''
x=json.loads(t.ssh('python3 -c '+shlex.quote(code),input=json.dumps(q),timeout=180));(R/'replacement-staging/production-dispatch.json').write_text(json.dumps(x,indent=2));print(json.dumps(x))
