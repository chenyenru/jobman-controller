"""Dispatch approved source-region CPU publishers for explicit pending restores."""
import json,subprocess,time,hashlib
from pathlib import Path
ROOT=Path(__file__).parent
APPROVED={'us-east5':('rebecca-checkpoint-publisher-east5-20260920','us-east5-a'),'europe-west4':('rebecca-gsm8k-viewer-builder-20260911','europe-west4-a'),'us-central1':('rebecca-checkpoint-publisher-central1-20260921','us-central1-b')}
MAX_ATTEMPTS=5;BACKOFF_BASE=120;BACKOFF_CAP=1800
def tick(config,run=subprocess.run,now=None):
 now=time.time() if now is None else now;out={}
 if not config.get('regional_publication_approval',{}).get('enabled'):return out
 for kind,spec in config['workloads'].items():
  root=Path(spec['root']);request=root/'regional-publication-needed.json'
  if not request.exists():continue
  q=json.loads(request.read_text());region=q['source_region'];relay=config.get('checkpoint_relays',{}).get(region,{})
  if (relay.get('instance'),relay.get('zone'))!=APPROVED.get(region) or region not in APPROVED:
   out[kind]={'phase':'BLOCKED','reason':'No approved source-region CPU relay'};continue
  if q['experiment_id']!=spec['experiment_id']:raise ValueError('Publication request experiment mismatch')
  key=hashlib.sha256(json.dumps(q,sort_keys=True).encode()).hexdigest();unit='gemma-regional-bridge-'+kind
  marker=root/'regional-bridge-dispatch.json';prior=json.loads(marker.read_text()) if marker.exists() else {}
  status=root/'regional-publication-status.json';state=json.loads(status.read_text()) if status.exists() else {}
  attempts=int(prior.get('attempts',0)) if prior.get('key')==key else 0
  if prior.get('key')==key and state.get('phase')=='FAILED':
   # Bounded retry: a publication that failed for a fixable reason must not wedge
   # the branch forever, and must not hammer the relay either. The publisher is
   # resumable, so a retry continues rather than repeating completed work.
   if attempts>=MAX_ATTEMPTS:out[kind]=dict(state,attempts=attempts,retries_exhausted=True);continue
   wait=min(BACKOFF_BASE*(2**max(0,attempts-1)),BACKOFF_CAP)
   if now-prior.get('at',0)<wait:out[kind]={'phase':'RETRY_BACKOFF','attempts':attempts,'retry_in_seconds':int(wait-(now-prior.get('at',0)))};continue
  elif prior.get('key')==key and now-prior.get('at',0)<120:out[kind]={'phase':'POLL_BACKOFF'};continue
  p=run(['systemctl','--user','show',unit,'--property=ActiveState','--value'],capture_output=True,text=True,timeout=15)
  if p.stdout.strip() in {'active','activating','deactivating','reloading'}:out[kind]={'phase':'PUBLISHING'};continue
  run(['systemctl','--user','reset-failed',unit],capture_output=True,text=True,timeout=15)
  result=run(['systemd-run','--user','--collect','--unit='+unit,'--property=UMask=0077','--property=StandardOutput=append:'+str(root/'regional-bridge.log'),'--property=StandardError=append:'+str(root/'regional-bridge.log'),'/home/rebecca/.venvs/jobman-v4/bin/python',str(ROOT/'regional_bridge_entry.py'),str(root)],capture_output=True,text=True,timeout=30)
  if result.returncode:out[kind]={'phase':'BLOCKED','reason':result.stderr[-500:]};continue
  marker.write_text(json.dumps({'key':key,'at':now,'attempts':attempts+1}));out[kind]={'phase':'DISPATCHED','attempts':attempts+1,'source_region':region,'vm':relay['instance']}
 return out
