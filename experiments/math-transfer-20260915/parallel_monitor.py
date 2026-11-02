"""Verify and release independently completed base and Europe SFT evaluations."""
import json,subprocess,shlex,time,hashlib
from pathlib import Path
import monitor as core
from jobman.board_activity import publish_workload_observation
R=Path(__file__).parent;REMOTE='/home/rebecca/math-transfer-20260915'
def rpc(receipt,code):
 i=receipt['identity'];p=subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',i['tpu_name'],'--zone='+i['zone'],'--project=vision-mix','--worker=0','--command=python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=150)
 if p.returncode:raise RuntimeError(p.stderr[-1500:])
 return json.loads(p.stdout.strip().splitlines()[-1])
def observe(r,v):
 code="""import pathlib,json,time
root=pathlib.Path(ROOT_VALUE);out={}
for key,name in [('wrapper','wrapper-status.json'),('progress','qwen-'+VARIANT_VALUE+'/progress.json'),('complete','qwen-'+VARIANT_VALUE+'/completed.json')]:
 p=root/name
 if p.exists():out[key]=json.loads(p.read_text())
pid=out.get('wrapper',{}).get('child_pid');cmd=''
if pid:
 try:cmd=(pathlib.Path('/proc')/str(pid)/'cmdline').read_bytes().replace(b'\\x00',b' ').decode()
 except FileNotFoundError:pass
out.update(observed_at=time.time(),pid=pid,command=cmd,alive=(str(root/'eval_qwen.py') in cmd));print(json.dumps(out))""".replace('ROOT_VALUE',repr(REMOTE)).replace('VARIANT_VALUE',repr(v))
 x=rpc(r,code);s=x.get('wrapper',{});assert not s or s['run_id']==r['run_id'];db=core.Database();store=core.ExternalRuns(db);run=next(a for a in store.rows(r['experiment_id']) if a['run_id']==r['run_id']);p=x.get('progress',{})
 if run['state'] in ['LAUNCHING','RUNNING','UNKNOWN']:
  state='RUNNING' if x['alive'] else 'UNKNOWN';d={'phase':p.get('phase',s.get('phase','STAGING')),'assigned_work_active':x['alive'],'processes':[{'pid':x['pid'],'command':x['command']}] if x['alive'] else [],'wandb_urls':[p['wandb_url']] if p.get('wandb_url') else []}
  if 'completed' in p:d.update(progress={'completed':p['completed'],'total':500},progress_observed_at=p['observed_at'])
  store.observe(r['claim_token'],state,detail=json.dumps(d));publish_workload_observation(db,run,r['identity'],state=state,detail=d,observed_at=x['observed_at'])
 return x

def main():
 receipts={v:json.loads((R/f).read_text()) for v,f in [('base','.claim.json'),('sft','europe-sft/.claim.json')]};by_tpu={r['identity']['tpu_name']:r for r in receipts.values()}
 core.ssh=lambda tpu,code:rpc(by_tpu[tpu],code)
 for v in receipts:core.SPECS['qwen-'+v]={'root':REMOTE}
 results={}
 while True:
  report={}
  for v,r in receipts.items():
   if v in results:report[v]={'phase':'VERIFIED_COMPLETE','result':results[v]};continue
   try:
    x=observe(r,v);report[v]=x
    if x.get('wrapper',{}).get('exit_code') not in [None,0]:report[v]['phase']='FAILED';continue
    if x.get('complete',{}).get('completed')!=500:continue
    folder=R/('qwen-'+v);archive=folder/'completed-evaluation.tar'
    if not archive.exists():
     i=r['identity'];tmp=archive.with_suffix('.download');subprocess.run(['gcloud','compute','tpus','tpu-vm','scp',i['tpu_name']+':'+REMOTE+'/qwen-'+v+'/completed-evaluation.tar',str(tmp),'--zone='+i['zone'],'--project=vision-mix','--worker=0'],capture_output=True,text=True,check=True,timeout=240);tmp.replace(archive)
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==x['complete']['archive_sha256']
    result=core.audit(archive,x['complete'],'qwen-'+v);core.finalize('qwen-'+v,r,[result]);results[v]=result
   except Exception as e:report[v]={'phase':'OBSERVATION_OR_FINALIZATION_ERROR','error':repr(e)}
  core.atomic(R/'qwen-monitor-status.json',{'phase':'COMPLETE' if len(results)==2 else 'MONITORING','observed_at':time.time(),'variants':report})
  if len(results)==2:
   from compare import compare
   compare();core.atomic(R/'qwen-verified-results.json',list(results.values()));return
  time.sleep(60)
if __name__=='__main__':main()
