import sys,json,time,shlex
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0,'/home/rebecca/grpo-gsm8k-20260912')
import auto_gemma_v6e32_smoke as t
from jobman.database import Database
from jobman.board_probe import _known_host_aliases
script='''import subprocess,json
ids=subprocess.check_output(['docker','ps','-q'],text=True).split()
rows=json.loads(subprocess.check_output(['docker','inspect',*ids],text=True))
print(json.dumps([{'name':c['Name'],'image':c['Image'],'reference':c['Config']['Image'],'path':c['Path'],'args':c['Args'],'status':c['State']['Status']} for c in rows]))
'''
db=Database();rid=sys.argv[1];i=db.resource_observation_identity(rid);n=t.describe(i);aliases=_known_host_aliases(n,8,t.HOSTS)
def worker(w):return {'worker':w,'containers':json.loads(t.remote(n,aliases,w,'sudo -n python3 -c '+shlex.quote(script),60))}
with ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(worker,range(8)))
assert db.resource_observation_identity(rid)==i and t.describe(i)['id']==n['id']
r={'at':time.time(),'node_id':n['id'],'identity':i,'workers':rows};Path('/home/rebecca/tpu-utilization-20260917/platform-'+str(n['id'])+'.json').write_text(json.dumps(r,indent=2))
print(json.dumps(rows[0]));print('ALL_WORKERS_MATCH',all(x['containers']==rows[0]['containers'] for x in rows))
