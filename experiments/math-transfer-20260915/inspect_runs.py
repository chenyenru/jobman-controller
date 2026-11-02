"""Bounded, identity-aware status probes for the two matched evaluation claims."""
import json,shlex,subprocess,time
from pathlib import Path
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board_activity import publish_workload_observation
ROOT=Path(__file__).parent

def inspect(which):
 receipt=json.loads((ROOT/('.claim.json' if which=='qwen' else '.e4b-claim.json')).read_text())
 db=Database();store=ExternalRuns(db);run=next(r for r in store.rows(receipt['experiment_id']) if r['run_id']==receipt['run_id'])
 remote='/home/rebecca/math-transfer-20260915' if which=='qwen' else '/home/rebecca/gsm8k-e4b-zero-shot-matched-20260915'
 code='''import json,pathlib,os,time
root=pathlib.Path(ROOT_VALUE)
s={}
f=root/'wrapper-status.json'
if f.exists():s=json.loads(f.read_text())
pid=s.get('child_pid'); cmd=''; alive=False
if pid:
 try:
  cmd=pathlib.Path('/proc')/str(pid)/'cmdline';cmd=cmd.read_bytes().replace(b'\\x00',b' ').decode();alive=EXPECTED_SCRIPT in cmd
 except (FileNotFoundError,PermissionError):pass
variant=s.get('variant','base');mode=s.get('mode','smoke')
p=root/('qwen-'+variant)/'progress.json' if IS_QWEN else root/'progress.json'
progress=json.loads(p.read_text()) if p.exists() else {}
log=root/('qwen-'+variant+'-'+mode+'.log') if IS_QWEN else root/'worker.log'
if not log.exists():log=root/'setup.log'
tail='';mtime=None
if log.exists():
 with log.open('rb') as f:f.seek(max(0,log.stat().st_size-3000));tail=f.read().decode(errors='replace')
 mtime=log.stat().st_mtime
print(json.dumps({'observed_at':time.time(),'status':s,'progress':progress,'alive':alive,'pid':pid,'cmd':cmd,'log_tail':tail,'log_observed_at':mtime}))
'''.replace('ROOT_VALUE',repr(remote)).replace('EXPECTED_SCRIPT',repr('eval_qwen.py' if which=='qwen' else 'eval_e4b.py')).replace('IS_QWEN',repr(which=='qwen'))
 r=subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',receipt['identity']['tpu_name'],'--zone=us-east5-b','--project=vision-mix','--worker=0','--command=python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=150)
 if r.returncode:raise RuntimeError(r.stderr[-1000:])
 report=json.loads(r.stdout.strip().splitlines()[-1]);s=report['status'];p=report['progress']
 assert not s or s['run_id']==run['run_id']
 detail={'run_id':run['run_id'],'observation_time':report['observed_at'],'phase':p.get('phase',s.get('phase','STAGING')),'assigned_work_active':report['alive'],'processes':[{'pid':report['pid'],'command':report['cmd']}] if report['alive'] else [],'log_tail':report['log_tail'],'log_observed_at':report['log_observed_at'],'wandb_urls':[p['wandb_url']] if p.get('wandb_url') else []}
 if 'completed' in p:detail.update(progress={'completed':p['completed'],'total':500},progress_observed_at=p['observed_at'])
 if s.get('exit_code'):detail['runtime_failure']='Wrapper exited '+str(s['exit_code'])
 state='RUNNING' if report['alive'] else 'UNKNOWN'
 if run['state'] in ['LAUNCHING','RUNNING','UNKNOWN']:
  store.observe(receipt['claim_token'],state,detail=json.dumps(detail));publish_workload_observation(db,run,db.resource_observation_identity(receipt['resource_id']),state=state,detail=detail,observed_at=report['observed_at'])
 (ROOT/(which+'-inspection.json')).write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({'model':which,'phase':detail['phase'],'alive':report['alive'],'progress':p,'exit_code':s.get('exit_code'),'log_tail':report['log_tail']}))
if __name__=='__main__':
 import sys
 inspect(sys.argv[1])
