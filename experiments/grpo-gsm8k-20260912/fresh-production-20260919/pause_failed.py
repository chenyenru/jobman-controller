import json,sys,time,shlex
from pathlib import Path
import launch as p
from jobman.database import Database
from jobman.external import ExternalRuns
P=Path(__file__).parent
claim=json.loads((P/'claim.json').read_text())
probe='''import json,pathlib,subprocess
r=pathlib.Path('/home/rebecca/grpo-gsm8k-20260912');s=json.loads((r/'gemma4-base-grpo-production-20260919-r1.worker-0.status.json').read_text());assert s['state']=='FAILED'
for k in ['child_pid','wrapper_pid']:assert not pathlib.Path('/proc/'+str(s[k])).exists()
devices=[str(x) for x in pathlib.Path('/dev/vfio').glob('[0-9]*')];v=subprocess.run(['sudo','-n','fuser',*devices],capture_output=True);assert len(devices)==8 and v.returncode==1
print(json.dumps(dict(state=s['state'],exit_code=s['exit_code'],devices_idle=True,worker=0,checked_at=__import__('time').time())))
'''
evidence=json.loads(p.x.ssh('python3 -c '+shlex.quote(probe),timeout=40))
detail=dict(phase='PENDING_RECOVERY_PAUSED',fresh_start=True,total_steps=233,optimizer_step=0,failed_attempts_without_progress=3,recovery_paused=True,reason='Production rollout model initialization requested 90.57 GiB HLO temporaries with 31.24 GiB available HBM; two earlier recovery failures also had no optimizer progress.',next_action='Fix rollout initialization peak memory before authorizing further attempts; preserve base checkpoint and production semantics.',evidence=evidence,wandb_url='https://wandb.ai/yec01764/gsm8k-grpo-maxtext-tunix/runs/gemma4-base-grpo-production-20260919-r1')
db=Database();store=ExternalRuns(db)
db.set_experiment_lifecycle(p.plan['experiment_id'],'PAUSED',note=detail['reason']+' Pending work; automatic retries paused at the configured three-failure limit.')
row=store.observe(claim['claim_token'],'ABSENT',detail=json.dumps(detail))
(P/'failure-diagnosis.json').write_text(json.dumps(detail,indent=2))
print(json.dumps(dict(state=row['state'],absent_since=row['absent_since'],evidence=evidence)))
