import json,time,subprocess,sys,os
from pathlib import Path
R=Path(__file__).parent;OLD=Path('/home/rebecca/gsm8k-zero-shot-matched-20260915');TPU='rebecca-jobman-olmo3-v6e8-retry4-east5b-20260826-3'
def status(phase,**kw):
 p=R/'launch-status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(dict(phase=phase,observed_at=time.time(),**kw),indent=2)+'\n');os.replace(t,p)
while True:
 x=json.loads((OLD/'qwen-monitor-status.json').read_text())
 if x['phase']=='COMPLETE':break
 if x['phase']=='FAILED':status('BLOCKED',reason='Existing GSM8K run failed; retain ownership for diagnosis');sys.exit(1)
 status('WAITING_FOR_GSM8K_COMPLETION',prerequisite=str(OLD/'qwen-monitor-status.json'))
 time.sleep(30)
try:
 subprocess.run([sys.executable,str(R/'claim_after_gsm8k.py')],check=True)
 status('CLAIMED_STAGING_IDENTITY')
 subprocess.run(['gcloud','compute','tpus','tpu-vm','scp',str(R/'run-identity.json'),TPU+':'+str(R/'run-identity.json'),'--zone=us-east5-b','--project=vision-mix','--worker=0'],check=True,timeout=180)
 command='systemd-run --user --unit=math-transfer-qwen-base-smoke-20260915 --collect --property=WorkingDirectory='+str(R)+' /usr/bin/python3 '+str(R/'wrapper.py')+' base smoke'
 subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',TPU,'--zone=us-east5-b','--project=vision-mix','--worker=0','--command='+command],check=True,timeout=150)
 status('SMOKE_PROCESS_SUBMITTED',variant='base',unit='math-transfer-qwen-base-smoke-20260915.service')
except Exception as e:
 status('LAUNCH_ERROR',error=repr(e));raise
