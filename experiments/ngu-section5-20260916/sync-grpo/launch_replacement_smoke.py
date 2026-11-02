"""One fenced step12 recovery smoke, never a production launch."""
import base64,hashlib,json,shlex,time
from pathlib import Path
from replacement_transport import for_claim
from replacement_ownership import source
from jobman.board_probe import _topology
R=Path(__file__).parent;a=json.loads((R/'replacement-attempt.json').read_text());t=for_claim(a['run_id'])
w=json.loads((R/'replacement-monitor/wandb.json').read_text())
if not w['authenticated'] or w['id']!='qwen3-4b-base-deepscaler-sync-grpo-20260917':raise ValueError('Authenticated observer missing')
proof=json.loads(t.ssh('sudo -n python3 -c '+shlex.quote(source())+' '+shlex.quote(json.dumps({'index':0,'family':_topology(t.binding['identity']['accelerator'],1)[0],'devices_expected':_topology(t.binding['identity']['accelerator'],1)[1],'capacity_script_sha256':[]})),timeout=90))
(R/'replacement-staging/final-launch-ownership.json').write_text(json.dumps(proof,indent=2))
if not proof.get('device_idle') or proof.get('error') or proof['boot_id']!=a['boot_id'] or time.time()-proof['observed_at']>60:raise ValueError('Fresh complete worker idleness required')
checkpoint=json.loads(Path('/home/rebecca/tpu-utilization-20260917/deepscaler-replacement-recovery-path.json').read_text())['checkpoint']
files={n:(R/n).read_bytes() for n in ['replacement_smoke.py','replacement_wrapper.py']}
files.update({n:json.dumps(v).encode() for n,v in {'claim.json':{'run_id':a['run_id'],'boot_id':a['boot_id'],'tpu_name':a['identity']['tpu_name']},'replacement-recovery.json':{'run_id':a['run_id'],'boot_id':a['boot_id'],'checkpoint':checkpoint},'launch-approved.json':{'protocol_hash':checkpoint['protocol_hash'],'scope':'One restored update only'},'wandb.json':w}.items()})
request={'proof':proof,'files':{n:{'data':base64.b64encode(v).decode(),'sha256':hashlib.sha256(v).hexdigest()} for n,v in files.items()},'run_id':a['run_id']}
code=r'''
import base64,fcntl,hashlib,json,os,pathlib,subprocess,sys,time
q=json.load(sys.stdin);R=pathlib.Path('/home/rebecca/ngu-section5-20260916/sync-grpo');T='/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5'
lock=(R/'replacement-launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if (R/'replacement-dispatch.json').exists():raise ValueError('Existing smoke dispatch: inspect instead of repeating')
if time.time()-q['proof']['observed_at']>60 or pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()!=q['proof']['boot_id']:raise ValueError('Expired worker proof')
if json.loads((R/'replacement-staging/installer3/setup-status.json').read_text())['phase']!='RUNTIME_VALIDATED_CPU_ONLY':raise ValueError('Runtime not validated')
if json.loads((R/'replacement-staging/preflight.json').read_text())['state']!='RESOLVED_CONFIG_AND_SCORER_VALIDATED_CPU_ONLY':raise ValueError('Configuration not validated')
for name,x in q['files'].items():
 if pathlib.Path(name).name!=name:raise ValueError('Invalid staging path')
 raw=base64.b64decode(x['data'],validate=True)
 if hashlib.sha256(raw).hexdigest()!=x['sha256']:raise ValueError('Source changed')
 p=R/name
 if p.exists():
  if p.is_symlink() or p.read_bytes()!=raw:raise ValueError('Existing launch input differs')
 else:
  with p.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
p=subprocess.run(['sudo','-n','fuser',*[f'/dev/vfio/{i}' for i in range(8)]],capture_output=True,text=True)
if p.returncode!=1 or p.stdout.strip() or p.stderr.strip():raise ValueError('Device owner appeared')
unit='ngu-sync-grpo-replacement-smoke-'+q['run_id'][:12]
receipt={'run_id':q['run_id'],'unit':unit,'at':time.time(),'phase':'DISPATCHING_RECOVERY_SMOKE','source_hashes':{n:x['sha256'] for n,x in q['files'].items()},'max_seconds':7200,'production_dispatched':False}
with (R/'replacement-dispatch.json').open('x') as f:json.dump(receipt,f);f.flush();os.fsync(f.fileno())
subprocess.run(['sudo','-n','systemd-run','--unit='+unit,'--uid=rebecca','--property=LimitMEMLOCK=infinity','--property=LimitNOFILE=1048576','--property=RuntimeMaxSec=7200','--property=WorkingDirectory='+str(R),T+'/venv/bin/python','-u',str(R/'replacement_wrapper.py')],capture_output=True,text=True,check=True,timeout=30)
print(json.dumps(receipt))
'''
result=json.loads(t.ssh('python3 -c '+shlex.quote(code),input=json.dumps(request),timeout=120));(R/'replacement-staging/smoke-dispatch.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
