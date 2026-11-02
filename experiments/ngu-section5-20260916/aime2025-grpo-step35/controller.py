from ops import *
import sys,fcntl,traceback
sys.path.insert(0,'/home/rebecca/repo/jobman')
from jobman.database import Database
from jobman.external import ExternalRuns

def main():
 lock=(R/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 import wandb
 p=json.loads((R/'protocol-aime-grpo35-v1.json').read_text());c=json.loads((R/'claim.json').read_text())
 w=wandb.init(entity='yec01764',project='ngu-base-replication',id='qwen3-4b-deepscaler-grpo-step35-aime2025-20260922',name='qwen3-4b-deepscaler-grpo-step35-aime2025-20260922',resume='allow',allow_val_change=True,config=p,dir=str(R))
 save(R/'wandb.json',{'url':w.url,'id':w.id,'protocol_hash':p['protocol_hash']})
 d=Database();store=ExternalRuns(d);copied=0;last=-1
 while True:
  try:
   active=next(x for x in store.rows() if x['run_id']==c['run_id']);assert active['state'] in ['LAUNCHING','RUNNING','UNKNOWN'],'Claim lost; stop controller'
   ident=d.resource_observation_identity(RID)
   if ident['tpu_name']!=TPU:
    save(R/'controller-status.json',{'phase':'RECOVERY_BLOCKED','reason':'Replacement TPU requires verified runtime staging and identity; saved completed problems retained','at':time.time()});break
   snap=rpc("import json,pathlib;r=pathlib.Path('/home/rebecca/ngu-section5-20260916/aime2025-grpo-step35');out={};\nfor n in ['worker-status.json','progress.json','summary.json']:\n p=r/n\n if p.exists():out[n]=json.loads(p.read_text())\nprint(json.dumps(out))")
   for n,x in snap.items():save(R/n,x)
   summary=snap.get('summary.json',{});completed=summary.get('problems_completed',0)
   if completed>copied:
    # Deterministic worker-local reads, no directory discovery or GCS calls.
    end=min(completed,copied+20)
    block=rpc("import json,pathlib;r=pathlib.Path('/home/rebecca/ngu-section5-20260916/aime2025-grpo-step35/results');print(json.dumps({str(i):json.loads((r/f'problem-{i:05d}.json').read_text()) for i in range("+str(copied)+','+str(end)+")}))")
    for i,row in block.items():assert row['protocol_hash']==p['protocol_hash'];save(R/'results'/f'problem-{int(i):05d}.json',row)
    copied=end
   status=snap.get('worker-status.json',{});phase=status.get('phase','AWAITING_WORKER')
   detail={'phase':phase,'progress':summary,'progress_observed_at':snap.get('progress.json',{}).get('at'),'status_path':str(R/'worker-status.json'),'log_path':str(R/'worker.log'),'wandb_urls':[w.url],'protocol_path':str(R/'protocol-aime-grpo35-v1.json'),'durable_problems':copied}
   store.observe(c['claim_token'],'UNKNOWN' if phase=='FAILED' else 'RUNNING',detail=json.dumps(detail))
   save(R/'controller-status.json',{**detail,'at':time.time()})
   if summary and summary['completed']!=last:
    w.log({k:v for k,v in summary.items() if isinstance(v,(int,float))});last=summary['completed']
   if phase=='COMPLETE' and copied==30:
    save(R/'final-results.json',{**summary,'manifest':str(R/'protocol-aime-grpo35-v1.json'),'generations':str(R/'results'),'wandb_url':w.url});store.observe(c['claim_token'],'SUCCEEDED',detail=json.dumps(detail),output_uri=str(R/'final-results.json'),output_checksum=__import__('hashlib').sha256((R/'final-results.json').read_bytes()).hexdigest());w.finish();return
   if phase=='FAILED':
    save(R/'failure-log.txt',{'tail':ssh('tail -c 10000 '+str(R/'worker.log'))})
    # Do not repeat an unchanged failing engine configuration.
  except Exception as e:
   save(R/'controller-error.json',{'at':time.time(),'error':str(e)} )
  time.sleep(45)
if __name__=='__main__':main()
