"""Execute source-local HF relay jobs, retaining progress across central restarts."""
import json,os,subprocess,sys,time,shutil
from pathlib import Path
from hf_bridge import write,compute_region
ROOT=Path(__file__).parent
PYTHON='/home/rebecca/.venvs/jobman-v4/bin/python'

def spec_for(kind,workload):
 r=Path(workload['root'])
 if kind=='qwen3vl':
  c=json.loads((r/'latest-durable.json').read_text());source={k:c[k] for k in ['bucket','object','generation','sha256']}
  return dict(kind='archive',experiment_id=workload['experiment_id'],repo='dureduck/'+workload['experiment_id'],step=c['step'],bucket=c['bucket'],region=c['region'],source=source,receipt=c,receipt_output=str(r/'hf-recovery.json'))
 values=[json.loads((r/f).read_text()) for f in ['imported.json','observed-durable.json'] if (r/f).exists()]
 c=max(values,key=lambda x:x['step']);uri=c.get('source_committed_uri') if not c['training'].startswith('gs://') else c['training'].rsplit('/',1)[0]+'/COMMITTED.json'
 if not uri:raise ValueError('Native checkpoint missing exact GCS source')
 bucket,prefix=uri.removeprefix('gs://').split('/',1);prefix=prefix.rsplit('/',1)[0]
 region={'rebecca_east5':'us-east5','rebecca_europe_west4':'europe-west4','rebecca_central1':'us-central1'}[bucket]
 return dict(kind='native',experiment_id=workload['experiment_id'],repo='dureduck/'+workload['experiment_id'],step=c['step'],bucket=bucket,region=region,prefix=prefix,source={'committed_uri':uri,'step':c['step'],'protocol_hash':c['protocol_hash']},committed=c,receipt_output=str(r/'hf-recovery.json'))

def matching_process(spec_path):
 # Adopt a transfer already started in this task, without repeating it.
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   args=(p/'cmdline').read_bytes().split(b'\0')
   if b'publish' in args and str(spec_path).encode() in args and any(a.endswith(b'/hf_bridge.py') for a in args):return int(p.name)
  except (FileNotFoundError,PermissionError,ProcessLookupError):pass
 return None

def regional_request(root):
 """Cross-region publication asked for by regional_plan.resolve(). Any workload
 can raise this; none may be silently dropped, or its resume waits forever."""
 p=Path(root)/'regional-publication-needed.json'
 if not p.exists():return None
 try:return json.loads(p.read_text())
 except Exception:return None

def tick(config):
 result={}
 for kind,w in config['workloads'].items():
  if not w.get('root'):continue
  request=regional_request(w['root'])
  try:
   try:spec=spec_for(kind,w)
   except Exception as exc:
    # No publishable source. Stay silent unless a resume is actually waiting --
    # then surface it, because an unserviced request is an unbounded stall.
    if request is None:continue
    result[kind]={'phase':'REQUESTED_NO_SPEC','step':request.get('step'),
                  'source_region':request.get('source_region'),'destination_region':request.get('destination_region'),
                  'experiment_id':request.get('experiment_id'),
                  'reason':'Regional publication requested but no relay spec could be built: '+str(exc)[:200]}
    continue
   r=Path(w['root']);receipt=Path(spec['receipt_output'])
   if receipt.exists():
    old=json.loads(receipt.read_text())
    if old['step']==spec['step'] and old['source']==spec['source']:
     if spec['region']==compute_region():
      stage=Path(config['checkpoint_relays'][spec['region']]['directory'])/spec['experiment_id']/str(spec['step'])
      if stage.exists():shutil.rmtree(stage)
     result[kind]={'phase':'PUBLISHED','step':spec['step'],'repo':old['repo'],'revision':old['revision']};continue
   requested=config.get('bootstrap_publish_steps',{}).get(kind)==spec['step']
   if kind=='qwen3vl':
    status=json.loads((r/'capacity-continuation.json').read_text()) if (r/'capacity-continuation.json').exists() else {}
    requested=requested or (status.get('phase')=='pending-hf-publication' and status.get('resume_step')==spec['step'])
   elif kind=='deepscaler':
    from jobman.database import Database
    p=Database().root/'deepscaler-recovery-status.json'
    status=json.loads(p.read_text()) if p.exists() else {}
    requested=requested or any(o.get('state')=='WAITING_FOR_LATEST_HF_CHECKPOINT' for o in status.get('observations',[]))
   # Works for every workload, including ones with no bespoke detector.
   requested=requested or (request is not None and request.get('step')==spec['step'])
   if not requested:
    result[kind]={'phase':'NOT_REQUESTED','step':spec['step'],'reason':'On-demand bridge only; no cross-region resume is waiting'};continue
   relay=config['checkpoint_relays'][spec['region']];spec['relay_directory']=relay['directory'];path=r/'hf-relay-spec.json'
   pid=matching_process(path)
   if pid:
    write(r/'hf-relay-attempt.json',{'source':spec['source'],'at':time.time(),'adopted_pid':pid})
    result[kind]={'phase':'TRANSFERRING','step':spec['step'],'pid':pid};continue
   unit=('jobman-hf-relay-vm-' if config.get('dedicated_publisher_vm') else 'jobman-hf-relay-')+kind
   state=subprocess.run(['systemctl','--user','show',unit,'--property=ActiveState','--value'],capture_output=True,text=True,timeout=10).stdout.strip()
   if state in {'active','activating','reloading','deactivating'}:result[kind]={'phase':'TRANSFERRING','step':spec['step'],'unit':unit};continue
   marker=r/'hf-relay-attempt.json'
   if marker.exists() and json.loads(marker.read_text()).get('source')==spec['source']:
    result[kind]={'phase':'BLOCKED','step':spec['step'],'reason':'Relay ended without verified receipt; inspect hf-relay-service.log before retry'};continue
   write(path,spec);write(marker,{'source':spec['source'],'at':time.time()})
   command=[PYTHON,str(ROOT/'run_relay.py'),str(path),str(ROOT/'config.json')]
   subprocess.run(['systemctl','--user','reset-failed',unit],capture_output=True,text=True,timeout=15)
   p=subprocess.run(['systemd-run','--collect','--user','--unit='+unit,'--property=UMask=0077','--property=StandardOutput=append:'+str(r/'hf-relay-service.log'),'--property=StandardError=append:'+str(r/'hf-relay-service.log'),*command],capture_output=True,text=True,timeout=30)
   if p.returncode:raise RuntimeError(p.stderr[-700:])
   result[kind]={'phase':'DISPATCHED','step':spec['step'],'source_region':spec['region'],'unit':unit}
  except Exception as e:result[kind]={'phase':'BLOCKED','reason':str(e)}
 write(ROOT/'relay-status.json',{'at':time.time(),'workloads':result});return result
