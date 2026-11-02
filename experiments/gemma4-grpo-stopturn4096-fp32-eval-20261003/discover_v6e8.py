"""Project-wide inventory of existing Rebecca v6e-8s; no provisioning."""
import concurrent.futures,json,time
from pathlib import Path
import google.auth
from google.auth.transport.requests import AuthorizedSession
P=Path(__file__).parent
def discover():
 creds=google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])[0]
 def listing(path,key):
  out=[];token=None;s=AuthorizedSession(creds)
  while True:
   r=s.get('https://tpu.googleapis.com/v2/projects/vision-mix/'+path,params={'pageToken':token} if token else {},timeout=40);r.raise_for_status();v=r.json();out.extend(v.get(key,[]));token=v.get('nextPageToken')
   if not token:return out
 zones=[x['locationId'] for x in listing('locations','locations')]
 nodes=[];errors={}
 with concurrent.futures.ThreadPoolExecutor(16) as pool:
  futures={pool.submit(listing,'locations/'+z+'/nodes','nodes'):z for z in zones}
  for f,z in futures.items():
   try:nodes.extend(n for n in f.result() if 'rebecca' in n['name'].split('/')[-1].lower() and n.get('acceleratorType')=='v6e-8')
   except Exception as e:errors[z]=str(e)[:250]
 result={'at':time.time(),'nodes':nodes,'errors':errors,'zones':zones};tmp=P/'v6e8-inventory.tmp';tmp.write_text(json.dumps(result,indent=2));tmp.replace(P/'v6e8-inventory.json');return nodes
if __name__=='__main__':
 print(json.dumps([{'name':n['name'],'state':n.get('state'),'health':n.get('health'),'hosts':len(n.get('networkEndpoints',[]))} for n in discover()],indent=2))

def register(nodes):
 """Register existing identities in stopped queues; never request capacity."""
 import hashlib,yaml
 from jobman.database import Database
 from jobman.config import QueueConfig
 db=Database();buckets={'europe-west4':'rebecca_europe_west4','us-east5':'rebecca_east5','us-central1':'rebecca_central1'}
 with db.connect() as con:known={r['tpu_name'] for r in con.execute('SELECT tpu_name FROM resources')}
 for n in nodes:
  name=n['name'].split('/')[-1];zone=n['name'].split('/')[3];region=zone.rsplit('-',1)[0]
  if name in known or region not in buckets:continue
  if n.get('labels',{}).get('jobman-recovery'):continue
  q=yaml.safe_load(Path('/home/rebecca/geo3k-parity-20260919/existing-capacity.queue.yaml').read_text());qid='eval-existing-'+hashlib.sha256(n['name'].encode()).hexdigest()[:12]
  q.update(name=qid,capacity=1,resource_index_start=1,resource_name_prefix=qid);q['tpu'].update(zone=zone,accelerator='v6e-8');q['storage']['bucket']=buckets[region]
  cfg=QueueConfig.model_validate(q);payload=cfg.model_dump_json();path=P/(qid+'.yaml');path.write_text(yaml.safe_dump(q,sort_keys=False))
  db.register_queue(name=qid,config_path=str(path),config_json=payload,config_hash=hashlib.sha256(payload.encode()).hexdigest());db.mark_queue(qid,'STOPPED');db.ensure_resources(qid,1,user='rebecca',resource_name_prefix=qid);db.replace_absent_resource_identity(qid+':0',name)
