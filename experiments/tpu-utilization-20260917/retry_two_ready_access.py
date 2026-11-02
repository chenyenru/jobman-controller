"""Concurrent public/private strict SSH probes; no credential staging or launch."""
import sys,json,time,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path[:0]=['/home/rebecca/controller/four-experiments-20260905','/home/rebecca/grpo-gsm8k-20260912']
from board_cloud_reader import ExactTpuReader
from jobman.board_probe import _known_host_aliases
import auto_gemma_v6e32_smoke as t
P=Path(__file__).resolve().parent
names=['rebecca-jobman-us-central1-b-v6e32-five-r2da9674d4b183a4d370e','rebecca-jobman-us-central1-b-v6e32-five-r3e5e092fa9dd49f0127b']
r=ExactTpuReader()
def describe(name):
 i=dict(project='vision-mix',zone='us-central1-b',accelerator='v6e-32',tpu_name=name)
 try:
  n=r.describe(i);return {'identity':i,'node':n,'aliases':_known_host_aliases(n,8,t.HOSTS),'workers':[]}
 except Exception as e:return {'identity':i,'error':str(e),'workers':[]}
with ThreadPoolExecutor(max_workers=2) as pool:records=list(pool.map(describe,names))
def probe(task):
 rec,w,route=task;n=rec['node'];opts,host=t.ssh_args(n,rec['aliases'],w);opts[opts.index('ConnectTimeout=30')]='ConnectTimeout=15'
 if route=='private':host='rebecca@'+n['networkEndpoints'][w]['ipAddress']
 try:
  q=subprocess.run(['ssh','-T',*opts,host,'true'],text=True,capture_output=True,timeout=25)
  result=dict(worker=w,route=route,at=time.time(),rc=q.returncode,error=q.stderr[-1400:])
 except subprocess.TimeoutExpired:result=dict(worker=w,route=route,at=time.time(),error='SSH timeout')
 return rec,result
tasks=[(n,w,route) for n in records if n.get('node',{}).get('state')=='READY' for w in range(8) for route in ('public','private')]
with ThreadPoolExecutor(max_workers=32) as pool:
 for n,result in pool.map(probe,tasks):n['workers'].append(result)
for n in records:
 if 'node' in n:
  try:
   fresh=r.describe(n['identity']);n['stable']=all(fresh.get(k)==n['node'].get(k) for k in ('id','createTime','networkEndpoints'));n['final_state']=fresh['state'];n['health']=fresh.get('health')
  except Exception as e:n['error']=str(e)
 n.pop('aliases',None)
 print(json.dumps({'name':n['identity']['tpu_name'],'state':n.get('final_state'),'health':n.get('health'),'error':n.get('error'),'routes':{route:{'success':sum(w.get('rc')==0 for w in n['workers'] if w['route']==route),'errors':[{'worker':w['worker'],'error':w.get('error')} for w in n['workers'] if w['route']==route and w.get('rc')!=0]} for route in ('public','private')}}),flush=True)
(P/'two-ready-parallel-retry.json').write_text(json.dumps({'at':time.time(),'records':records},indent=2)+'\n')
