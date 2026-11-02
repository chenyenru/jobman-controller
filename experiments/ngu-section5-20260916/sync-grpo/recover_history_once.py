"""One fenced same-unit retry of the demonstrated step14 local-history defect."""
import base64,hashlib,json,shlex,time
from pathlib import Path
from replacement_transport import for_claim
from replacement_ownership import source
R=Path(__file__).parent;a=json.loads((R/'replacement-attempt.json').read_text());t=for_claim(a['run_id'])
proof=json.loads(t.ssh('sudo -n python3 -c '+shlex.quote(source())+' '+shlex.quote(json.dumps({'index':0,'family':'vfio','devices_expected':8})),timeout=90))
if not proof.get('device_idle') or proof.get('error') or proof['boot_id']!=a['boot_id']:raise ValueError('Fresh all-worker idle evidence required')
raw=(R/'history.py').read_bytes();test=(R/'test_history_recovery.py').read_bytes()
q={'run_id':a['run_id'],'proof':proof,'code':base64.b64encode(raw).decode(),'test':base64.b64encode(test).decode(),'sha256':hashlib.sha256(raw).hexdigest()}
code=r'''
import base64,fcntl,hashlib,json,os,pathlib,subprocess,sys,time
q=json.load(sys.stdin);R=pathlib.Path('/home/rebecca/ngu-section5-20260916/sync-grpo');T='/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5/venv/bin/python'
lock=(R/'replacement-launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def load(n):return json.loads((R/n).read_text())
marker=R/'history-recovery-step14.json'
if marker.exists():raise ValueError('Single-use recovery already attempted; inspect it')
if time.time()-q['proof']['observed_at']>90 or pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()!=q['proof']['boot_id']:raise ValueError('Expired proof')
w=load('worker-status.json');c=load('claim.json');d=load('latest-durable.json');p=load('protocol.json');approval=load('production-approved.json')
if w['run_id']!=q['run_id'] or c['run_id']!=q['run_id'] or w['exit_code']!=1 or w['progress'].get('error')!='history.py failed: 1':raise ValueError('Failure identity changed')
if d['optimizer_step']!=14 or load('latest-committed.json')['optimizer_step']!=14 or d['protocol_hash']!=p['protocol_hash'] or approval['protocol_hash']!=p['protocol_hash']:raise ValueError('Checkpoint or approved configuration changed')
unit=w['systemd_unit']
if unit!='ngu-sync-grpo-replacement-production-'+q['run_id'][:12]+'.service':raise ValueError('Unit identity changed')
state=subprocess.check_output(['sudo','-n','systemctl','show',unit,'--property=ActiveState','--value'],text=True).strip()
if state!='failed':raise ValueError('Expected stopped failed unit')
script='from checkpoint_io import manifest;import json;b,m,h=manifest(14,receipt=json.loads('+repr(json.dumps(d))+'));print(h)'
result=subprocess.run([T,'-c',script],cwd=R,capture_output=True,text=True,check=True,timeout=60)
if result.stdout.strip()!=d['manifest_sha256']:raise ValueError('Durable manifest differs')
raw=base64.b64decode(q['code']);test=base64.b64decode(q['test'])
if hashlib.sha256(raw).hexdigest()!=q['sha256']:raise ValueError('Code changed')
old=(R/'history.py').read_bytes()
if b"ow=R/f'step-{step-3:05d}';saved=json.loads" not in old:raise ValueError('Unexpected source revision')
# Preserve the exact failing implementation and worker receipt for audit.
for name,data in [('history-before-step14-repair.py',old),('history-failure-step14.json',json.dumps(w).encode())]:
 with (R/name).open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
for name,data in [('history.py',raw),('test_history_recovery.py',test)]:
 tmp=R/(name+'.repair-tmp');tmp.write_bytes(data);tmp.replace(R/name)
subprocess.run([T,'-m','unittest','test_history_recovery','-v'],cwd=R,check=True,timeout=60,capture_output=True,text=True)
f=subprocess.run(['sudo','-n','fuser',*[f'/dev/vfio/{i}' for i in range(8)]],capture_output=True,text=True)
if f.returncode!=1 or f.stdout.strip() or f.stderr.strip():raise ValueError('Device owner appeared')
receipt=dict(run_id=q['run_id'],at=time.time(),from_checkpoint=d,unit=unit,code_sha256=q['sha256'],remote_regression_tests=4,prior_failure=w,action='same-unit-restart')
with marker.open('x') as f:json.dump(receipt,f);f.flush();os.fsync(f.fileno())
subprocess.run(['sudo','-n','systemctl','restart',unit],check=True,timeout=30,capture_output=True,text=True)
print(json.dumps(receipt))
'''
result=json.loads(t.ssh('python3 -c '+shlex.quote(code),input=json.dumps(q),timeout=240))
(R/'replacement-monitor/history-recovery-step14.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
