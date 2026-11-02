import sys,json,time,subprocess,shlex
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path[:0]=['/home/rebecca/controller/four-experiments-20260905','/home/rebecca/grpo-gsm8k-20260912']
from board_cloud_reader import ExactTpuReader
from jobman.board_probe import _worker_source,_known_host_aliases,_topology
from jobman.board_capacity import capacity_script_sha256
from jobman.database import Database
import auto_gemma_v6e32_smoke as t
P=Path(__file__).resolve().parent;d=Database();rid='east5-v5p32-extra-20260915:0';i=d.resource_observation_identity(rid);reader=ExactTpuReader();n=reader.describe(i);a=_known_host_aliases(n,4,t.HOSTS);family,devices=_topology('v5p-32',4);h=capacity_script_sha256(d,dict(d.resource(rid)))
def worker(w):
 options,host=t.ssh_args(n,a,w);options[options.index('ConnectTimeout=30')]='ConnectTimeout=15'
 req={'index':w,'family':family,'devices_expected':devices,'platform_profile':'v5p-multihost-holder','capacity_script_sha256':[h] if h else []}
 cmd='sudo -n python3 -c '+shlex.quote(_worker_source())+' '+shlex.quote(json.dumps(req))
 try:
  r=subprocess.run(['ssh','-T',*options,host,'bash -lc '+shlex.quote(cmd)],capture_output=True,text=True,timeout=65)
  return {'worker':w,'rc':r.returncode,'evidence':json.loads(r.stdout) if r.returncode==0 else None,'error':r.stderr[-1500:]}
 except Exception as e:return {'worker':w,'error':str(e)}
with ThreadPoolExecutor(max_workers=4) as pool:workers=list(pool.map(worker,range(4)))
fresh=reader.describe(i);result={'at':time.time(),'identity':i,'node_id':n['id'],'state':fresh['state'],'health':fresh.get('health'),'identity_stable':all(n.get(k)==fresh.get(k) for k in ['id','createTime','networkEndpoints']),'workers':workers}
(P/'selected-v5p32-access.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
