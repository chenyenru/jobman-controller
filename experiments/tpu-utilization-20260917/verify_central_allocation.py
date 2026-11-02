"""Bounded read-only worker verification for the user-approved central allocation."""
import sys,json,time,shlex
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/home/rebecca/grpo-gsm8k-20260912')
import auto_gemma_v6e32_smoke as t
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board_probe import _known_host_aliases
from central_platform import source
P=Path(__file__).resolve().parent

def verify(rid):
 db=Database();i=db.resource_observation_identity(rid);n=t.describe(i)
 aliases=_known_host_aliases(n,8,t.HOSTS)
 conflicts=[x['experiment_id'] for x in ExternalRuns(db).rows() if x['resource_id']==rid and x['state'] in t.ACTIVE]
 if conflicts:raise ValueError('Existing external owner: '+str(conflicts))
 def worker(w):
  try:return json.loads(t.remote(n,aliases,w,'sudo -n python3 -c '+shlex.quote(source())+' '+shlex.quote(json.dumps({'index':w,'family':'vfio','devices_expected':4,'capacity_script_sha256':[]})),timeout=90))
  except Exception as e:return {'index':w,'device_idle':False,'error':type(e).__name__+': '+(getattr(e,'stderr',None) or str(e))[-1600:]}
 with ThreadPoolExecutor(max_workers=8) as pool:workers=list(pool.map(worker,range(8)))
 fresh=t.describe(i)
 stable=db.resource_observation_identity(rid)==i and all(n[k]==fresh[k] for k in ['id','createTime','networkEndpoints'])
 result={'at':time.time(),'resource_id':rid,'identity':i,'node_id':n['id'],'stable':stable,'workers':workers,'all_idle':stable and all(x.get('device_idle') is True and not x.get('error') for x in workers)}
 (P/('allocation-idle-'+rid.replace(':','-')+'.json')).write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({'resource':rid,'node':n['id'],'all_idle':result['all_idle'],'workers':[{'index':x.get('index'),'idle':x.get('device_idle'),'error':x.get('error')} for x in workers]}))
if __name__=='__main__':verify(sys.argv[1])
