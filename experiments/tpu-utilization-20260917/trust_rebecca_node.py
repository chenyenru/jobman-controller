"""Apply user-approved Rebecca-node host trust from authenticated guest attributes."""
import sys,json,time,fcntl,base64,hashlib
from pathlib import Path
from urllib.request import Request
sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
from board_cloud_reader import ExactTpuReader,_request_json
from jobman.database import Database
p=Path(__file__).resolve().parent

def apply(rid):
 assert (p/'rebecca-node-trust-authorization.json').exists()
 db=Database();r=ExactTpuReader();i=db.resource_observation_identity(rid)
 assert i['project']=='vision-mix' and 'rebecca' in i['tpu_name']
 n=r.describe(i);assert n['state']=='READY'
 keys=[]
 for worker in range(len(n['networkEndpoints'])):
  raw=_request_json(Request('https://tpu.googleapis.com/v2alpha1/projects/vision-mix/locations/'+i['zone']+'/nodes/'+i['tpu_name']+':getGuestAttributes',data=json.dumps({'queryPath':'hostkeys/','workerIds':[str(worker)]}).encode(),headers={'Authorization':'Bearer '+r._token(),'Content-Type':'application/json'}),15)
  rows=raw['guestAttributes'];assert len(rows)==1
  k=[x for x in rows[0]['queryValue']['items'] if x['namespace']=='hostkeys' and x['key']=='ssh-ed25519'];assert len(k)==1
  value=k[0]['value'];base64.b64decode(value,validate=True)
  keys.append({'worker':worker,'line':f"tpu.{n['id']}-{worker} ssh-ed25519 {value}",'fingerprint':'SHA256:'+base64.b64encode(hashlib.sha256(base64.b64decode(value)).digest()).decode().rstrip('=')})
 current=r.describe(i);assert current['state']=='READY' and all(current.get(k)==n.get(k) for k in ('id','createTime','networkEndpoints')) and db.resource_observation_identity(rid)==i
 with Path('/home/rebecca/.ssh/google_compute_known_hosts').open('a+') as f:
  fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);old=f.read().splitlines()
  for k in keys:
   existing=[x for x in old if x.startswith(k['line'].split()[0]+' ')]
   if existing and k['line'] not in existing:raise ValueError('Conflicting recorded key')
  for k in keys:
   if k['line'] not in old:f.write(k['line']+'\n')
 result={'at':time.time(),'identity':i,'node_id':n['id'],'keys':keys,'trust_applied':True}
 (p/('trust-'+rid.replace(':','-')+'.json')).write_text(json.dumps(result,indent=2)+'\n');print(rid,'trusted',len(keys),'workers',flush=True)
if __name__=='__main__':apply(sys.argv[1])
