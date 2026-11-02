"""Bounded current-Cloud worker checks; no claims, credentials or training dispatch."""
import sys,json,time,base64,hashlib,fcntl,shlex,subprocess
from pathlib import Path
from urllib.request import Request
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parent
sys.path[:0]=[str(P),'/home/rebecca/controller/four-experiments-20260905','/home/rebecca/grpo-gsm8k-20260912']
from board_cloud_reader import ExactTpuReader,_request_json
from central_platform import source
import auto_gemma_v6e32_smoke as t
assert (P/'rebecca-node-trust-authorization.json').exists()
inv=json.loads((P/'live-tpu-inventory.json').read_text());reader=ExactTpuReader();token=reader._token();records=[]
for z in inv['zones']:
 for n in z['nodes']:
  if n['type']!='v6e-32' or n['state']!='READY':continue
  i={'project':'vision-mix','zone':z['zone'],'tpu_name':n['name'],'accelerator':'v6e-32'}
  try:
   raw=reader.describe(i);assert str(raw['id'])==str(n['id']) and len(raw['networkEndpoints'])==8
   records.append({'identity':i,'node':raw,'workers':[]})
  except Exception as e:records.append({'identity':i,'error':str(e),'workers':[]})
def trust_worker(task):
 rec,w=task;n=rec['node'];i=rec['identity']
 url='https://tpu.googleapis.com/v2alpha1/projects/vision-mix/locations/'+i['zone']+'/nodes/'+i['tpu_name']+':getGuestAttributes'
 raw=_request_json(Request(url,data=json.dumps({'queryPath':'hostkeys/','workerIds':[str(w)]}).encode(),headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'}),15)
 rows=raw['guestAttributes'];assert len(rows)==1
 k=[x for x in rows[0]['queryValue']['items'] if x['namespace']=='hostkeys' and x['key']=='ssh-ed25519'];assert len(k)==1
 value=k[0]['value'];base64.b64decode(value,validate=True)
 return w,'tpu.'+n['id']+'-'+str(w)+' ssh-ed25519 '+value
def trust_node(rec):
 if 'node' not in rec:return
 try:
  with ThreadPoolExecutor(max_workers=8) as pool:keys=list(pool.map(trust_worker,[(rec,w) for w in range(8)]))
  n=rec['node'];fresh=reader.describe(rec['identity']);assert fresh['state']=='READY' and all(fresh.get(k)==n.get(k) for k in ['id','createTime','networkEndpoints'])
  with t.HOSTS.open('a+') as f:
   fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);old=f.read().splitlines()
   for w,line in keys:
    existing=[x for x in old if x.startswith(line.split()[0]+' ')]
    if existing and line not in existing:raise ValueError('Conflicting previously recorded Cloud key')
   for w,line in keys:
    if line not in old:f.write(line+'\n')
  rec['trust_verified']=True
 except Exception as e:rec['error']=str(e)
with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(trust_node,records))
def worker(task):
 rec,w=task;n=rec['node'];aliases=['tpu.'+n['id']+'-'+str(k) for k in range(8)];opts,host=t.ssh_args(n,aliases,w);opts[opts.index('ConnectTimeout=30')]='ConnectTimeout=12'
 script='sudo -n python3 -c '+shlex.quote(source())+' '+shlex.quote(json.dumps({'index':w,'family':'vfio','devices_expected':4,'capacity_script_sha256':[]}))
 try:
  r=subprocess.run(['ssh','-T',*opts,host,'bash -lc '+shlex.quote(script)],capture_output=True,text=True,timeout=65)
  return rec,{'worker':w,'at':time.time(),'rc':r.returncode,'evidence':json.loads(r.stdout) if r.returncode==0 else None,'error':r.stderr[-1200:]}
 except Exception as e:return rec,{'worker':w,'at':time.time(),'error':str(e)}
tasks=[(r,w) for r in records if r.get('trust_verified') for w in range(8)]
with ThreadPoolExecutor(max_workers=64) as pool:
 for rec,result in pool.map(worker,tasks):rec['workers'].append(result)
for rec in records:
 if 'node' not in rec:continue
 try:
  n=rec['node'];f=reader.describe(rec['identity']);rec['identity_stable']=all(f.get(k)==n.get(k) for k in ['id','createTime','networkEndpoints']);rec['final_state']=f['state']
 except Exception as e:rec['error']=str(e);rec['identity_stable']=False
 rec['ssh_success']=sum(w.get('rc')==0 for w in rec['workers']);rec['idle_workers']=sum((w.get('evidence') or {}).get('device_idle') is True for w in rec['workers'])
 print(json.dumps({k:v for k,v in rec.items() if k not in ('node','workers')}),flush=True)
(P/'all-ready-v6e32-parallel-access.json').write_text(json.dumps({'at':time.time(),'records':records},indent=2)+'\n')
